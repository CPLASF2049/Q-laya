"""Extract frozen per-option trunk features from the base Laya checkpoint.

For Stage A the encoder, Decision Transformer, type embedding and the original
scorer trunk are frozen.  We cache the output of that trunk for every option so
the new quantum/classical heads can be trained quickly and on exactly the same
features.  The cache also stores the base model's zero-shot logits and the
original final-layer weights (for the Native final-linear baseline).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYA_SOURCE = Path(os.environ.get("LAYA_SOURCE", "/home/ms26/q-laya-v0/source"))
sys.path.insert(0, str(LAYA_SOURCE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from laya.train import (  # noqa: E402
    collate_items,
    encode_item,
    items_from_rows,
    load_checkpoint,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _make_items(tok, rows: list[dict], max_len: int, head_max_len: int) -> tuple[list[dict], dict]:
    items: list[dict] = []
    skipped: dict[str, int] = {}
    for row in rows:
        row_items, row_skipped = items_from_rows(tok, [row], max_len, head_max_len)
        for reason, count in row_skipped.items():
            skipped[reason] = skipped.get(reason, 0) + count
        for qi, item in enumerate(row_items):
            item["_case_id"] = str(row["id"])
            item["_workflow"] = str(row.get("workflow", ""))
            item["_row_index"] = qi
            items.append(item)
    return items, skipped


def extract_split(model, tok, rows: list[dict], device: torch.device, max_len: int,
                  head_max_len: int, batch_size: int) -> dict[str, Any]:
    items, skipped = _make_items(tok, rows, max_len, head_max_len)
    if not items:
        raise ValueError("no usable items in split")
    print(f"items={len(items)} skipped={skipped}", flush=True)

    features: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    native_logits: list[torch.Tensor] = []
    offsets = [0]
    qtype: list[int] = []
    case_ids: list[str] = []
    workflows: list[str] = []
    klist: list[int] = []
    row_indices: list[int] = []
    started = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            encoded = [encode_item(tok, it, max_len, head_max_len) for it in chunk]
            batch = collate_items([encoded], tok.pad_token_id)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            marker_pos = batch["marker_pos"].to(device, non_blocking=True)
            marker_mask = batch["marker_mask"].to(device, non_blocking=True).bool()
            qtypes = batch["qtype"].to(device, non_blocking=True)

            h = model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = h + model.type_emb(qtypes)[:, None, :]
            pad = ~attention_mask.bool()
            for layer in model.head.layers:
                h = layer(h, src_key_padding_mask=pad)

            idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
            markers = torch.gather(h, 1, idx)

            # Trunk of Laya's native scorer: LayerNorm -> Linear(d,d) -> GELU.
            trunk = model.scorer[0](markers)
            trunk = model.scorer[1](trunk)
            trunk = model.scorer[2](trunk)

            # Native full scorer output, for the zero-shot reference.
            native = model.scorer(markers).squeeze(-1)

            features.append(trunk[marker_mask].detach().float().cpu())
            targets.append(batch["target"].to(device)[marker_mask].detach().float().cpu())
            native_logits.append(native[marker_mask].detach().float().cpu())

            for i, it in enumerate(chunk):
                k = int(it["k"])
                if k != int(marker_mask[i].sum().item()):
                    raise RuntimeError(f"marker count mismatch: item {i} k={k}")
                offsets.append(offsets[-1] + k)
                qtype.append(int(it["qtype"]))
                case_ids.append(str(it["_case_id"]))
                workflows.append(str(it["_workflow"]))
                row_indices.append(int(it["_row_index"]))
                klist.append(k)

            if start % (batch_size * 20) == 0:
                print(f"  {min(start + batch_size, len(items))}/{len(items)} "
                      f"elapsed={time.perf_counter() - started:.1f}s", flush=True)

    result = {
        "features": torch.cat(features, dim=0).contiguous(),
        "targets": torch.cat(targets, dim=0).contiguous(),
        "native_logits": torch.cat(native_logits, dim=0).contiguous(),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "qtype": torch.tensor(qtype, dtype=torch.int64),
        "case_id": case_ids,
        "workflow": workflows,
        "k": torch.tensor(klist, dtype=torch.int64),
        "row_index": torch.tensor(row_indices, dtype=torch.int64),
        "skipped": skipped,
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(f"DONE items={len(items)} options={result['features'].shape[0]} "
          f"elapsed={result['elapsed_seconds']:.1f}s", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,dev,calib,test")
    ap.add_argument("--model-dir", default="/home/ms26/models/laya")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "typed_decisions_jsonl")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "cache" / "trunk_features")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--head-max-len", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N cases of each split")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    device = torch.device(args.device)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    model, tok, cfg = load_checkpoint(args.model_dir)
    model = model.to(device).eval()
    max_len = int(args.max_len or cfg.get("max_len", 512))
    head_max_len = int(args.head_max_len or cfg.get("head_max_len", 192))
    print(f"model={args.model_dir} device={device} max_len={max_len} "
          f"head_max_len={head_max_len} head_layers={len(model.head.layers)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_main = Path(args.model_dir) / "model.safetensors"
    model_sha = _sha256(model_main) if model_main.exists() else None
    manifest_path = args.out_dir / "manifest.json"
    manifest = {
        "base_model": args.model_dir,
        "base_model_sha256": model_sha,
        "laya_source": str(LAYA_SOURCE),
        "max_len": max_len,
        "head_max_len": head_max_len,
        "feature": "scorer trunk output: GELU(W_t LayerNorm(marker) + b_t)",
        "dtype": "float32",
        "splits": {},
    }
    if manifest_path.exists():
        manifest.update(json.loads(manifest_path.read_text(encoding="utf-8")))

    for split in [x.strip() for x in args.splits.split(",") if x.strip()]:
        out = args.out_dir / f"{split}.pt"
        if out.exists() and not args.force:
            print(f"SKIP {split} (exists: {out})", flush=True)
            continue
        rows = [json.loads(line) for line in (args.data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        if args.limit > 0:
            rows = rows[:args.limit]
        print(f"\n=== {split}: {len(rows)} cases ===", flush=True)
        result = extract_split(model, tok, rows, device, max_len, head_max_len, args.batch_size)
        # Keep one copy of the final-layer weights (needed by the native baseline).
        result["native_final_weight"] = model.scorer[3].weight.detach().float().cpu().contiguous()
        result["native_final_bias"] = model.scorer[3].bias.detach().float().cpu().contiguous()
        torch.save(result, out)
        manifest["splits"][split] = {
            "items": len(result["k"]),
            "options": int(result["features"].shape[0]),
            "feature_dim": int(result["features"].shape[1]),
            "elapsed_seconds": result["elapsed_seconds"],
            "bytes": out.stat().st_size,
            "sha256": _sha256(out),
            "skipped": result["skipped"],
            "workflows": sorted(set(result["workflow"])),
            "qtype_counts": {str(k): int((result["qtype"] == k).sum().item()) for k in (0, 1, 2)},
        }
        print(f"SAVED {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")

    print("\nFEATURE_EXTRACTION_DONE", flush=True)


if __name__ == "__main__":
    main()
