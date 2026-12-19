"""Stage-A residual attribution: Native + low-rank Linear/MLP/Q8 residuals.

The full-dimensional Native final readout is trained first and then frozen.  Every
residual head is added on top of that exact Native branch through a zero-initialized
scalar gate, so the start point of all four rows is the Native baseline.

Residual heads use the same d->8 projection architecture and the same projection
initialization; the projection is then trained with its own head under the same
budget.  The Native branch, trunk features, data, seeds, RLCD objective and
calibration are shared.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from train_stage_a import (  # noqa: E402
    fit_temperatures,
    load_cache,
    make_epoch_batches,
    collate_batch,
    parameter_count,
    predict_records,
    total_parameters,
)
from metrics import metrics_for_records  # noqa: E402
from residual_models import ResidualModel, shared_projection_state  # noqa: E402
from vqc import NativeFinalLinear, build_head  # noqa: E402


def train_cached_model(model: nn.Module, model_name: str, seed: int, args,
                       train_cache: dict[str, Any], dev_cache: dict[str, Any],
                       calib_cache: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

    params = [p for p in model.parameters() if p.requires_grad]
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
    print(f"\n=== model={model_name} seed={seed} params_total={total_parameters(model)} "
          f"params_trainable={parameter_count(model)} batches={n_batches} x {epochs} ===", flush=True)

    epoch_losses = []
    started = time.perf_counter()
    for epoch in range(epochs):
        rng = np.random.default_rng(seed * 1000 + epoch)
        batches = make_epoch_batches(labels, n_batches, args.batch_size, rng)
        sigma = None
        if args.loss == "rlcd":
            from laya.train import sigma_at
            sigma = sigma_at(epoch, epochs, args.sigma_start, args.sigma_end)
        model.train()
        total, n_seen = 0.0, 0
        for batch_i, indices in enumerate(batches):
            logits, target, mask, qtype = collate_batch(train_cache, indices, device, model)
            if args.loss == "rlcd":
                from laya.train import rlcd_loss
                loss = rlcd_loss(logits, target, mask, qtype, sigma, args.rl_samples,
                                 args.w_sph, args.w_rps)
            else:
                from laya.train import soft_ce_loss
                loss = soft_ce_loss(logits, target, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            scheduler.step()
            total += float(loss.item())
            n_seen += 1
        epoch_losses.append(total / max(n_seen, 1))
        print(f"EPOCH {epoch + 1}/{epochs} loss={epoch_losses[-1]:.5f} "
              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
        if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch + 1 == epochs):
            dev_records = predict_records(model, dev_cache, device, args.eval_batch_size)
            raw = metrics_for_records(dev_records, [1.0, 1.0, 1.0])
            print("  DEV", json.dumps({"macro_primary": raw["macro_primary"],
                                         "by_type": raw["by_type"]}, ensure_ascii=False), flush=True)

    train_seconds = time.perf_counter() - started
    dev_records = predict_records(model, dev_cache, device, args.eval_batch_size)
    calib_records = predict_records(model, calib_cache, device, args.eval_batch_size)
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
        "params_total": total_parameters(model),
        "params_trainable": parameter_count(model),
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
    if hasattr(model, "gate"):
        summary["gate_after"] = float(model.gate.detach().cpu())
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    torch.save(model.state_dict(), run_dir / "head.pt")
    torch.save({"dev_records": dev_records, "calib_records": calib_records}, run_dir / "records.pt")
    print(f"SAVED {run_dir}", flush=True)
    return summary


def build_residual_head(kind: str, d: int, seed: int, proj_state: dict[str, torch.Tensor]) -> nn.Module:
    aliases = {
        "linear": "linear_q8", "linear8": "linear_q8",
        "mlp": "mlp_q8", "mlp8": "mlp_q8",
        "q8": "vqc_q8", "full_linear": "full_linear", "full_mlp": "full_mlp",
    }
    name = aliases[kind]
    # Seed the non-projection rest differently.  Low-rank heads receive the
    # common 8D projection state; full-dimensional heads have no proj at all.
    torch.manual_seed(seed + 1000)
    head = build_head(name, d)
    if hasattr(head, "proj"):
        head.proj.load_state_dict(proj_state)
    return head


def zero_residual_readout(kind: str, head: nn.Module) -> None:
    """Give every residual head an exactly-zero output at initialization.

    With a trainable gate=1, this keeps the initial prediction at Native while
    still giving the last residual layer a nonzero gradient (unlike gate=0).
    """
    if kind in ("linear", "linear8", "full_linear"):
        head.readout.weight.data.zero_()
        head.readout.bias.data.zero_()
    elif kind in ("mlp", "mlp8", "full_mlp"):
        last = head.mlp[-1]
        last.weight.data.zero_()
        last.bias.data.zero_()
    elif kind == "q8":
        head.readout.weight.data.zero_()
    else:
        raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,29,43,59,71,89,101,127,149,173")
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
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "residual_a")
    ap.add_argument("--gate-init", type=float, default=0.0)
    ap.add_argument("--zero-readout", action="store_true",
                    help="zero-initialize each residual head's final readout; use with --gate-init 1.0")
    ap.add_argument("--joint-native", action="store_true",
                    help="derive Native from the base final layer fresh for every residual model and train it jointly")
    ap.add_argument("--heads", default="linear,mlp,q8",
                    help="comma-separated residual kinds: linear8, full_linear, mlp8, full_mlp, q8")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.set_num_threads(4)
    print(f"device={device} cuda={torch.cuda.is_available()}", flush=True)

    train_cache = load_cache(args.cache_dir / "train.pt", device, need_native_init=True)
    dev_cache = load_cache(args.cache_dir / "dev.pt", device)
    calib_cache = load_cache(args.cache_dir / "calib.pt", device)
    d = int(train_cache["features"].shape[1])
    print(f"train_items={len(train_cache['k'])} dev_items={len(dev_cache['k'])} "
          f"calib_items={len(calib_cache['k'])} d={d}", flush=True)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    for seed in seeds:
        # 1) Train the full-dimensional Native branch once, then freeze it.
        torch.manual_seed(seed)
        native = NativeFinalLinear(d).to(device)
        native.readout.weight.data.copy_(train_cache["native_final_weight"].to(device))
        native.readout.bias.data.copy_(train_cache["native_final_bias"].to(device))
        native_summary = train_cached_model(native, "native", seed, args,
                                            train_cache, dev_cache, calib_cache, args.out_dir)
        for p in native.parameters():
            p.requires_grad_(False)
        native.eval()
        native_summary["native_branch_frozen"] = True
        (args.out_dir / "native" / f"seed_{seed}" / "summary.json").write_text(
            json.dumps(native_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # 2) Train each residual head.  In joint mode the residual model gets a
        # fresh Native branch from the base final layer and both parts train;
        # this avoids starting exactly at a stationary point of a frozen Native.
        proj_state = shared_projection_state(d, 8, seed)
        heads = [x.strip() for x in args.heads.split(",") if x.strip()]
        for kind in heads:
            head = build_residual_head(kind, d, seed, proj_state).to(device)
            if args.zero_readout:
                zero_residual_readout(kind, head)
            if args.joint_native:
                native_for_res = NativeFinalLinear(d).to(device)
                native_for_res.readout.weight.data.copy_(train_cache["native_final_weight"].to(device))
                native_for_res.readout.bias.data.copy_(train_cache["native_final_bias"].to(device))
            else:
                native_for_res = native
            model = ResidualModel(native_for_res, head, gate_init=args.gate_init,
                                  freeze_native=not args.joint_native).to(device)
            model_name = f"native_res_{kind}"
            summary = train_cached_model(model, model_name, seed, args,
                                         train_cache, dev_cache, calib_cache, args.out_dir)
            summary["native_branch_frozen"] = not args.joint_native
            summary["native_branch_joint"] = bool(args.joint_native)
            summary["shared_projection_initialization"] = seed
            summary["residual_kind"] = kind
            summary["gate_init"] = args.gate_init
            summary["zero_residual_readout"] = bool(args.zero_readout)
            (args.out_dir / model_name / f"seed_{seed}" / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("DONE", model_name, seed, "macro", summary["dev_calibrated"]["macro_primary"],
                  "gate", summary.get("gate_after"), flush=True)
        print("SEED_DONE", seed, flush=True)
    print("RESIDUAL_A_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
