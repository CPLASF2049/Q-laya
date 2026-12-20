"""Stage-B full-model fine-tuning of the SQDH/MLP/native decision arms.

Stage A trained the new projection + VQC/MLP + readout on frozen trunk
features.  Stage B puts those Stage-A head weights back behind the base Laya
scorer trunk, unfreezes encoder/head/type_embedding/trunk/projection/VQC and
continues with Laya's RLCD objective.  The action/confidence head is frozen.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYA_SOURCE = Path(os.environ.get("LAYA_SOURCE", "/home/ms26/q-laya-v0/source"))
sys.path.insert(0, str(LAYA_SOURCE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from laya.calibrate import fit_temperature_map  # noqa: E402
from laya.train import (  # noqa: E402
    TrainConfig,
    _forward,
    calibration_records,
    collate_items,
    encode_item,
    items_from_rows,
    load_checkpoint,
    optimizer_updates,
    read_data,
    resolve_device,
    rlcd_loss,
    save_checkpoint,
    sigma_at,
    soft_ce_loss,
)

from integrated import build_q_laya_model, build_stage_b_model, parameter_counts  # noqa: E402
from metrics import metrics_for_records  # noqa: E402
from eval_records import load_split_metadata, write_per_item_records  # noqa: E402


def _cap(items: list[dict], n: int) -> list[dict]:
    return items[:n] if n and n > 0 else items


def _balanced_epoch_items(items: list[dict], rng: np.random.Generator) -> list[dict]:
    """An epoch whose item counts are equal across choice/score/noul.

    The official split is 1,500 / 2,000 / 1,500 decisions.  We draw an equal
    number from each type, using a fresh permutation each cycle so repeated
    choice/noul items are spread across the epoch rather than duplicated
    consecutively.
    """
    per_type = len(items) // 3
    if per_type < 1:
        raise ValueError("not enough items for three types")
    pools: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for item in items:
        pools[int(item["qtype"])].append(item)
    for t in (0, 1, 2):
        if not pools[t]:
            raise ValueError(f"no training items for qtype {t}")
    selected: list[dict] = []
    for t in (0, 1, 2):
        pool = pools[t]
        need = per_type
        while need > 0:
            perm = rng.permutation(len(pool))
            take = min(need, len(pool))
            selected.extend(pool[int(i)] for i in perm[:take])
            need -= take
    rng.shuffle(selected)
    return selected


def _evaluate(model, tok, items: Sequence[dict], device: torch.device, max_len: int,
              head_max_len: int, parallel: bool, batch_size: int = 16):
    return calibration_records(model, tok, items, device, max_len, head_max_len,
                               batch_size=batch_size, parallel=parallel)


def train_one(head_name: str, seed: int, args, device: torch.device,
              train_items: list[dict], dev_items: list[dict], calib_items: list[dict],
              tok, cfg: dict[str, Any], test_items: list[dict] | None = None) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    if head_name == "native_continued":
        ckpt = args.stage_b_native_dir / "native" / f"seed_{seed}" / "checkpoint"
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        model, tok, cfg = load_checkpoint(str(ckpt))
    elif head_name in ("hybrid_q8", "hybrid_mlp", "hybrid_linear",
                       "hybrid_full_linear", "hybrid_full_mlp"):
        model, tok, cfg = build_q_laya_model(
            args.stage_b_native_dir, seed, args.stage_a_dir, args.hybrid_gate_init,
            head_name=head_name)
    else:
        model, tok, cfg = build_stage_b_model(args.base_model, head_name, seed, args.stage_a_dir)
    model = model.to(device)
    # The QNode and the integrated head run fp32; the encoder/head may use AMP.
    model.train()
    if hasattr(model.encoder, "gradient_checkpointing_enable") and args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = bool(args.gradient_checkpointing and args.amp)

    encoder_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and n.startswith("encoder.")]
    other_params = [p for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith("encoder.")]
    groups = [{"params": other_params, "lr": args.head_lr}]
    if encoder_params:
        groups.insert(0, {"params": encoder_params, "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None

    max_len = int(args.max_len or cfg.get("max_len", 512))
    head_max_len = int(args.head_max_len or cfg.get("head_max_len", 192))
    parallel = False
    epoch_len = 3 * (len(train_items) // 3)
    steps_per_epoch = math.ceil(epoch_len / args.micro_batch)
    n_batches = steps_per_epoch if args.max_batches <= 0 else min(steps_per_epoch, args.max_batches)
    updates_per_epoch = math.ceil(n_batches / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, updates_per_epoch * args.epochs), eta_min=args.min_lr)

    print(f"\n=== StageB {head_name} seed={seed} params={parameter_counts(model)} "
          f"train_items={len(train_items)} epoch_len={epoch_len} "
          f"micro={args.micro_batch} accum={args.grad_accum} batches/epoch={n_batches} ===", flush=True)

    started = time.perf_counter()
    epoch_losses: list[float] = []
    all_params = [p for g in groups for p in g["params"]]
    for epoch in range(args.epochs):
        rng = np.random.default_rng(seed * 1000 + epoch)
        epoch_items = _balanced_epoch_items(train_items, rng)
        if len(epoch_items) != epoch_len:
            raise RuntimeError("balanced epoch length changed")
        sigma = sigma_at(epoch, args.epochs, args.sigma_start, args.sigma_end)
        model.train()
        # Frozen modules must stay in eval mode; the action head and any
        # non-trainable component is not part of the decision loss.
        if hasattr(model, "act_head"):
            model.act_head.eval()
        optimizer.zero_grad(set_to_none=True)
        total, n_steps = 0.0, 0
        for batch_i in range(n_batches):
            start = batch_i * args.micro_batch
            chunk = epoch_items[start:start + args.micro_batch]
            if not chunk:
                break
            encoded = [encode_item(tok, it, max_len, head_max_len,
                                   option_order=None, parallel=parallel) for it in chunk]
            batch = collate_items([encoded], tok.pad_token_id)
            logits = _forward(model, batch, device, args.amp, detach_encoder=False)
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            qtype = batch["qtype"].to(device)
            if args.loss == "rlcd":
                loss = rlcd_loss(logits, target, mask, qtype, sigma,
                                 args.rl_samples, args.w_sph, args.w_rps)
            else:
                loss = soft_ce_loss(logits, target, mask)
            window_start = (n_steps // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, n_batches - window_start)
            scaled = loss / max(1, window_size)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            n_steps += 1
            if n_steps % args.grad_accum == 0 or batch_i + 1 >= n_batches:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.item())
        epoch_losses.append(total / max(1, n_batches))
        print(f"EPOCH {epoch + 1}/{args.epochs} loss={epoch_losses[-1]:.5f} "
              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)

    model.eval()
    eval_dev = _cap(dev_items, args.eval_max_items)
    eval_calib = _cap(calib_items, args.eval_max_items)
    dev_records = _evaluate(model, tok, eval_dev, device, max_len, head_max_len, parallel,
                            args.eval_batch_size)
    calib_records = _evaluate(model, tok, eval_calib, device, max_len, head_max_len, parallel,
                              args.eval_batch_size)
    fitted = fit_temperature_map(calib_records)
    temps = [float(x) for x in fitted["temperature"]]
    dev_raw = metrics_for_records(dev_records, [1.0, 1.0, 1.0])
    dev_cal = metrics_for_records(dev_records, temps)
    calib_cal = metrics_for_records(calib_records, temps)
    print("DEV_RAW", json.dumps(dev_raw, ensure_ascii=False), flush=True)
    print("DEV_CAL", json.dumps(dev_cal, ensure_ascii=False), flush=True)
    print("TEMPS", temps, flush=True)

    run_dir = args.out_dir / head_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "B",
        "model": head_name,
        "seed": seed,
        "params": parameter_counts(model),
        "epochs": args.epochs,
        "epoch_len": epoch_len,
        "batches_per_epoch": n_batches,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "head_lr": args.head_lr,
        "encoder_lr": args.encoder_lr,
        "loss": args.loss,
        "epoch_losses": epoch_losses,
        "train_seconds": time.perf_counter() - started,
        "temperatures": temps,
        "dev_raw": dev_raw,
        "dev_calibrated": dev_cal,
        "calib_calibrated": calib_cal,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    torch.save({"dev_records": dev_records, "calib_records": calib_records}, run_dir / "records.pt")
    if test_items is not None:
        test_records = _evaluate(model, tok, test_items, device, max_len, head_max_len,
                                 parallel, args.eval_batch_size)
        case_ids, workflows = load_split_metadata(PROJECT_ROOT, "test")
        test_raw = metrics_for_records(test_records, [1.0, 1.0, 1.0], workflows=workflows)
        test_cal = metrics_for_records(test_records, temps, workflows=workflows)
        records_path = run_dir / "eval_test_records.jsonl.gz"
        write_per_item_records(records_path, test_records, case_ids, workflows,
                               head_name, seed, "test")
        test_out = {
            "head": head_name, "seed": seed, "split": "test",
            "items": len(test_items), "skipped": {},
            "temperatures": temps, "records_file": records_path.name,
            "raw": test_raw, "calibrated": test_cal,
        }
        (run_dir / "eval_test.json").write_text(
            json.dumps(test_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary["test_raw"] = test_raw
        summary["test_calibrated"] = test_cal
        (run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.save_model:
        cfg_out = dict(cfg)
        cfg_out["model_name"] = f"qvqc-laya-{head_name}-stageb-seed{seed}"
        cfg_out["temperature"] = temps
        cfg_out["stage_b"] = {
            "head": head_name, "seed": seed, "epochs": args.epochs,
            "base_model": args.base_model, "stage_a_dir": str(args.stage_a_dir),
        }
        save_checkpoint(model, tok, cfg_out, str(run_dir / "checkpoint"))
    print(f"SAVED {run_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="vqc_q8,mlp_q8,native")
    ap.add_argument("--seeds", default="17")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--encoder-lr", type=float, default=2.5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--loss", choices=["rlcd", "soft-ce"], default="rlcd")
    ap.add_argument("--sigma-start", type=float, default=0.4)
    ap.add_argument("--sigma-end", type=float, default=0.1)
    ap.add_argument("--rl-samples", type=int, default=4)
    ap.add_argument("--w-sph", type=float, default=0.75)
    ap.add_argument("--w-rps", type=float, default=1.0)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--gradient-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--eval-max-items", type=int, default=0)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--head-max-len", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base-model", default="/home/ms26/models/laya")
    ap.add_argument("--stage-a-dir", type=Path, default=PROJECT_ROOT / "results" / "stage_a")
    ap.add_argument("--stage-b-native-dir", type=Path, default=PROJECT_ROOT / "results" / "stage_b")
    ap.add_argument("--hybrid-gate-init", type=float, default=0.05)
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "typed_decisions_jsonl")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "stage_b")
    ap.add_argument("--eval-test", action="store_true", default=False)
    ap.add_argument("--save-model", action="store_true", default=True)
    ap.add_argument("--no-save-model", dest="save_model", action="store_false")
    args = ap.parse_args()

    device = resolve_device(args.device)
    print(f"device={device} amp={args.amp} checkpointing={args.gradient_checkpointing}", flush=True)
    # Load the tokenizer/model config once for item construction; model loaded per seed.
    # Reuse the base tokenizer through the same path as Stage A.
    from laya.train import load_checkpoint
    _, tok, cfg = load_checkpoint(args.base_model)
    max_len = int(args.max_len or cfg.get("max_len", 512))
    head_max_len = int(args.head_max_len or cfg.get("head_max_len", 192))
    print(f"max_len={max_len} head_max_len={head_max_len}", flush=True)

    def read_items(name: str) -> list[dict]:
        rows = read_data(str(args.data_dir / f"{name}.jsonl"))
        items, skipped = items_from_rows(tok, rows, max_len, head_max_len)
        print(f"{name}: items={len(items)} skipped={skipped}", flush=True)
        if not items:
            raise ValueError(f"no usable items in {name}")
        return items

    train_items = read_items("train")
    dev_items = read_items("dev")
    calib_items = read_items("calib")
    test_items = read_items("test") if args.eval_test else None

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    # Seed-outer: finish Q8/MLP/native at the same seed first, so the controlled
    # comparison is available before spending time on the next seed.
    for seed in seeds:
        for head_name in models:
            summary = train_one(head_name, seed, args, device, train_items, dev_items,
                                calib_items, tok, cfg, test_items=test_items)
            print("DONE", head_name, seed, "macro", summary["dev_calibrated"]["macro_primary"], flush=True)
    print("STAGE_B_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
