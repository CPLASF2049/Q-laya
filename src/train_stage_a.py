"""Stage-A head-only training on frozen Laya trunk features.

The backbone and the original scorer trunk are frozen.  We train only the new
shared projection, the VQC/classical readout.  The label objective and the
type-balanced sampling follow the design plan.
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

from laya.calibrate import fit_temperature_map  # noqa: E402
from laya.train import rlcd_loss, sigma_at, soft_ce_loss  # noqa: E402

from metrics import metrics_for_records  # noqa: E402
from vqc import build_head, parameter_count  # noqa: E402


def total_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_cache(path: Path, device: torch.device, need_native_init: bool = False) -> dict[str, Any]:
    raw = torch.load(path, map_location="cpu")
    out = {
        "features": raw["features"].to(device),
        "targets": raw["targets"].to(device),
        "qtype": raw["qtype"].to(device),
        "k": raw["k"].cpu().numpy().astype(np.int64),
        "offsets": raw["offsets"].cpu().numpy().astype(np.int64),
        "case_id": raw["case_id"],
        "workflow": raw["workflow"],
    }
    group_path = path.parent / "group_index.pt"
    if group_path.exists():
        groups = torch.load(group_path, map_location="cpu", weights_only=False).get(path.stem)
        if groups is not None:
            out["question_id"] = groups["question_id"]
            out["case_group"] = groups["case_group"]
            out["question_group"] = groups["question_group"]
            out["group_index"] = groups["group_index"]
    if need_native_init:
        out["native_final_weight"] = raw["native_final_weight"]
        out["native_final_bias"] = raw["native_final_bias"]
    return out


def make_epoch_batches(labels: np.ndarray, n_batches: int, batch_size: int,
                       rng: np.random.Generator) -> list[np.ndarray]:
    """Type-balanced batches: exactly one third of each batch per question type."""
    per_type = batch_size // 3
    if per_type < 1:
        raise ValueError("batch_size must be >= 3 for three balanced types")
    need = n_batches * per_type
    pools: list[np.ndarray] = []
    for t in (0, 1, 2):
        idx = np.flatnonzero(labels == t)
        if len(idx) == 0:
            raise ValueError(f"training split has no items of type {t}")
        chunks = []
        while sum(len(x) for x in chunks) < need:
            chunks.append(rng.permutation(idx))
        pool = np.concatenate(chunks)[:need].reshape(n_batches, per_type)
        pools.append(pool)
    batches = []
    for b in range(n_batches):
        batch = np.concatenate([pools[t][b] for t in range(3)])
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def collate_batch(cache: dict[str, Any], indices: Sequence[int], device: torch.device,
                  head: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits [B,kmax], target [B,kmax], mask [B,kmax], qtype [B])."""
    indices = np.asarray(indices, dtype=np.int64)
    ks = cache["k"][indices]
    maxk = int(ks.max())
    bsz = len(indices)
    flat_features = []
    target = torch.zeros((bsz, maxk), dtype=torch.float32, device=device)
    mask = torch.zeros((bsz, maxk), dtype=torch.bool, device=device)
    for row, item in enumerate(indices):
        start = int(cache["offsets"][item])
        end = int(cache["offsets"][item + 1])
        k = int(cache["k"][item])
        flat_features.append(cache["features"][start:end])
        target[row, :k] = cache["targets"][start:end]
        mask[row, :k] = True
    flat = torch.cat(flat_features, dim=0)
    flat_logits = head(flat)
    logits = torch.zeros((bsz, maxk), dtype=torch.float32, device=device)
    logits[mask] = flat_logits
    qtype = cache["qtype"][torch.as_tensor(indices, device=device)]
    return logits, target, mask, qtype


def predict_records(head: torch.nn.Module, cache: dict[str, Any], device: torch.device,
                    batch_size: int = 128) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
    head.eval()
    records: list[tuple[int, np.ndarray, np.ndarray, int]] = []
    n = len(cache["k"])
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            indices = np.arange(start, stop, dtype=np.int64)
            logits, target, _mask, qtype = collate_batch(cache, indices, device, head)
            for j, item in enumerate(indices):
                k = int(cache["k"][item])
                records.append((
                    int(qtype[j].item()),
                    logits[j, :k].detach().float().cpu().numpy(),
                    target[j, :k].detach().float().cpu().numpy(),
                    k,
                ))
    return records


def fit_temperatures(calib_records: Sequence[tuple[int, Any, Any, int]]) -> list[float]:
    fitted = fit_temperature_map(calib_records)
    temps = fitted.get("temperature") if isinstance(fitted, dict) else fitted
    if temps is None or len(temps) != 3:
        raise RuntimeError(f"unexpected temperature fit output: {fitted!r}")
    return [float(x) for x in temps]


def train_one(model_name: str, seed: int, args, train_cache: dict[str, Any],
              dev_cache: dict[str, Any], calib_cache: dict[str, Any],
              out_dir: Path) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

    d = int(train_cache["features"].shape[1])
    head = build_head(model_name, d).to(args.device)
    if model_name == "native":
        head.readout.weight.data.copy_(train_cache["native_final_weight"].to(args.device))
        head.readout.bias.data.copy_(train_cache["native_final_bias"].to(args.device))

    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n_batches = len(train_cache["k"]) // args.batch_size
    if args.max_batches > 0:
        n_batches = min(n_batches, args.max_batches)
    if n_batches < 1:
        raise ValueError("no training batches")
    epochs = args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, n_batches * epochs), eta_min=args.min_lr)
    labels = train_cache["qtype"].detach().cpu().numpy()
    device = args.device
    print(f"\n=== model={model_name} seed={seed} params_total={total_parameters(head)} "
          f"params_trainable={parameter_count(head)} batches={n_batches} x {epochs} ===", flush=True)

    epoch_losses = []
    started = time.perf_counter()
    for epoch in range(epochs):
        rng = np.random.default_rng(seed * 1000 + epoch)
        batches = make_epoch_batches(labels, n_batches, args.batch_size, rng)
        sigma = sigma_at(epoch, epochs, args.sigma_start, args.sigma_end)
        head.train()
        total, n_seen = 0.0, 0
        for batch_i, indices in enumerate(batches):
            logits, target, mask, qtype = collate_batch(train_cache, indices, device, head)
            if args.loss == "rlcd":
                loss = rlcd_loss(logits, target, mask, qtype, sigma, args.rl_samples,
                                 args.w_sph, args.w_rps)
            else:
                loss = soft_ce_loss(logits, target, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            if args.max_batches == 0 or batch_i + 1 >= n_batches:
                pass
            scheduler.step()
            total += float(loss.item())
            n_seen += 1
        epoch_losses.append(total / max(n_seen, 1))
        print(f"EPOCH {epoch + 1}/{epochs} loss={epoch_losses[-1]:.5f} "
              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
        if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch + 1 == epochs):
            dev_records = predict_records(head, dev_cache, device, args.eval_batch_size)
            raw = metrics_for_records(dev_records, [1.0, 1.0, 1.0])
            print("  DEV", json.dumps({"macro_primary": raw["macro_primary"],
                                         "by_type": raw["by_type"]}, ensure_ascii=False), flush=True)

    train_seconds = time.perf_counter() - started
    dev_records = predict_records(head, dev_cache, device, args.eval_batch_size)
    calib_records = predict_records(head, calib_cache, device, args.eval_batch_size)
    temps = fit_temperatures(calib_records)
    dev_raw = metrics_for_records(dev_records, [1.0, 1.0, 1.0])
    dev_cal = metrics_for_records(dev_records, temps)
    calib_cal = metrics_for_records(calib_records, temps)
    print("DEV_RAW", json.dumps(dev_raw, ensure_ascii=False), flush=True)
    print("DEV_CAL", json.dumps(dev_cal, ensure_ascii=False), flush=True)
    print("TEMPS", temps, flush=True)

    run_dir = out_dir / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": model_name,
        "seed": seed,
        "params_total": total_parameters(head),
        "params_trainable": parameter_count(head),
        "epochs": epochs,
        "batches_per_epoch": n_batches,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "loss": args.loss,
        "epoch_losses": epoch_losses,
        "train_seconds": train_seconds,
        "temperatures": temps,
        "dev_raw": dev_raw,
        "dev_calibrated": dev_cal,
        "calib_calibrated": calib_cal,
        "config": {
            "sigma_start": args.sigma_start, "sigma_end": args.sigma_end,
            "rl_samples": args.rl_samples, "w_sph": args.w_sph, "w_rps": args.w_rps,
            "max_batches": args.max_batches,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    torch.save(head.state_dict(), run_dir / "head.pt")
    torch.save({"dev_records": dev_records, "calib_records": calib_records}, run_dir / "records.pt")
    print(f"SAVED {run_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="vqc_q8,mlp_q8,native")
    ap.add_argument("--seeds", default="17")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=63)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--loss", choices=["rlcd", "soft-ce"], default="rlcd")
    ap.add_argument("--sigma-start", type=float, default=0.4)
    ap.add_argument("--sigma-end", type=float, default=0.1)
    ap.add_argument("--rl-samples", type=int, default=4)
    ap.add_argument("--w-sph", type=float, default=0.75)
    ap.add_argument("--w-rps", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache" / "trunk_features")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "stage_a")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.set_num_threads(4)
    print(f"device={device} cuda={torch.cuda.is_available()} "
          f"name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}", flush=True)

    train_cache = load_cache(args.cache_dir / "train.pt", device, need_native_init=True)
    dev_cache = load_cache(args.cache_dir / "dev.pt", device)
    calib_cache = load_cache(args.cache_dir / "calib.pt", device)
    print(f"train_items={len(train_cache['k'])} dev_items={len(dev_cache['k'])} "
          f"calib_items={len(calib_cache['k'])} d={train_cache['features'].shape[1]}", flush=True)

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    for model_name in models:
        for seed in seeds:
            summary = train_one(model_name, seed, args, train_cache, dev_cache, calib_cache, args.out_dir)
            print("DONE", model_name, seed, "macro", summary["dev_calibrated"]["macro_primary"], flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
