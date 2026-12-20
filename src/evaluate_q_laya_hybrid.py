"""Evaluate saved Q-Laya hybrid checkpoints on dev/test with saved dev temperatures."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYA_SOURCE = Path(os.environ.get("LAYA_SOURCE", "/home/ms26/q-laya-v0/source"))
sys.path.insert(0, str(LAYA_SOURCE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from laya.train import (  # noqa: E402
    calibration_records,
    items_from_rows,
    read_data,
    resolve_device,
)
from integrated import build_q_laya_model  # noqa: E402
from metrics import metrics_for_records  # noqa: E402
from eval_records import load_split_metadata, write_per_item_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", default="test", choices=["train", "dev", "calib", "test"])
    ap.add_argument("--base-model", default="/home/ms26/models/laya")
    ap.add_argument("--stage-a-dir", type=Path, default=PROJECT_ROOT / "results" / "stage_a")
    ap.add_argument("--stage-b-native-dir", type=Path, default=PROJECT_ROOT / "results" / "stage_b")
    ap.add_argument("--hybrid-dir", type=Path, default=PROJECT_ROOT / "results" / "q_laya_hybrid")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "typed_decisions_jsonl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gate-zero", action="store_true", default=False,
                    help="Set the scalar residual gate to exactly zero before evaluation")
    args = ap.parse_args()

    run_dir = args.hybrid_dir / "hybrid_q8" / f"seed_{args.seed}"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    model, tok, cfg = build_q_laya_model(
        args.stage_b_native_dir, args.seed, args.stage_a_dir
    )
    state = load_file(str(run_dir / "checkpoint" / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    if args.gate_zero:
        if not hasattr(model.scorer, "gate"):
            raise RuntimeError("hybrid model has no scalar gate")
        model.scorer.gate.data.fill_(0.0)
    device = resolve_device(args.device)
    model.to(device).eval()
    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 192))

    rows = read_data(str(args.data_dir / f"{args.split}.jsonl"))
    items, skipped = items_from_rows(tok, rows, max_len, head_max_len)
    if args.max_items > 0:
        items = items[:args.max_items]
    records = calibration_records(model, tok, items, device, max_len, head_max_len,
                                  batch_size=args.batch_size)
    case_ids, workflows = load_split_metadata(PROJECT_ROOT, args.split)
    if args.max_items > 0:
        case_ids, workflows = case_ids[:args.max_items], workflows[:args.max_items]
    temps = summary["temperatures"]
    raw = metrics_for_records(records, [1.0, 1.0, 1.0], workflows=workflows)
    cal = metrics_for_records(records, temps, workflows=workflows)
    suffix = "_gate0" if args.gate_zero else ""
    records_path = run_dir / f"eval_{args.split}{suffix}_records.jsonl.gz"
    write_per_item_records(records_path, records, case_ids, workflows,
                           args.head if hasattr(args, "head") else "hybrid_q8",
                           args.seed, args.split)
    out = {
        "head": "hybrid_q8", "seed": args.seed, "split": args.split,
        "items": len(items), "skipped": skipped,
        "temperatures": temps,
        "records_file": records_path.name,
        "gate_zero": bool(args.gate_zero),
        "raw": raw, "calibrated": cal,
    }
    out_path = run_dir / f"eval_{args.split}{suffix}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print("WROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
