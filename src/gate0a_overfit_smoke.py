"""Gate 0a 64-decision cached-feature overfit smoke for v1/v2/MLP."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vqc import build_head  # noqa: E402
from src.vqc_v2 import SIRVQCv2Block  # noqa: E402


class V2Head(nn.Module):
    def __init__(self, d: int, input_norm: str = "rmsnorm", n_qubits: int = 8, n_layers: int = 2):
        super().__init__()
        self.input_norm = input_norm
        self.proj = nn.Linear(d, n_qubits)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.block = SIRVQCv2Block(
            n_qubits=n_qubits,
            n_layers=n_layers,
            use_iqp=True,
            input_norm=input_norm,  # rmsnorm is done in the block; zscore by wrapper
            use_meas_rot=True,
        )
        self.register_buffer("v_mean", torch.zeros(n_qubits))
        self.register_buffer("v_std", torch.ones(n_qubits))

    def set_zscore_stats(self, features: torch.Tensor) -> None:
        with torch.no_grad():
            v = self.proj(features)
            self.v_mean.copy_(v.mean(dim=0))
            self.v_std.copy_(v.std(dim=0).clamp_min(1e-6))

    def no_weight_decay_params(self):
        return self.block.no_weight_decay_params()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        v = self.proj(z)
        if self.input_norm == "zscore":
            v = (v - self.v_mean) / self.v_std
        return self.block(v)


def select_decisions(cache, n: int = 64, seed: int = 17):
    rng = np.random.default_rng(seed)
    qtype = cache["qtype"].detach().cpu().numpy()
    counts = {0: 22, 1: 20, 2: 22}
    selected = []
    for t, count in counts.items():
        idx = np.flatnonzero(qtype == t)
        take = min(count, len(idx))
        selected.extend(rng.choice(idx, size=take, replace=False).tolist())
    if len(selected) < n:
        rest = np.setdiff1d(np.arange(len(qtype)), np.asarray(selected))
        selected.extend(rng.choice(rest, size=n - len(selected), replace=False).tolist())
    return sorted(selected[:n])


def build_batch(cache, selected):
    features = cache["features"].float()
    targets = cache["targets"].float()
    k = cache["k"].numpy()
    offsets = cache["offsets"].numpy()
    max_k = int(max(k[i] for i in selected))
    all_opts = []
    slices = []
    for b, i in enumerate(selected):
        start, end = int(offsets[i]), int(offsets[i + 1])
        if end - start != int(k[i]):
            raise RuntimeError("cache offsets/k mismatch")
        all_opts.append(features[start:end])
        slices.append((b, int(k[i]), start, end))
    flat = torch.cat(all_opts, dim=0)
    max_opts = flat.size(0)
    target_pad = torch.zeros(len(selected), max_k)
    mask = torch.zeros(len(selected), max_k, dtype=torch.bool)
    for b, ki, start, end in slices:
        target_pad[b, :ki] = targets[start:end]
        mask[b, :ki] = True
        total = float(target_pad[b, :ki].sum())
        if abs(total - 1.0) > 1e-4:
            raise RuntimeError(f"target does not sum to 1: decision={selected[b]} sum={total}")
        if end - start != ki or len(features[start:end]) != ki:
            raise RuntimeError("feature/target/k alignment failure")
    return flat, target_pad, mask, max_k


def forward_logits(model, flat, mask, max_k, device):
    flat_logits = model(flat)
    logits = torch.full((mask.size(0), max_k), -1e4, device=device)
    for b in range(mask.size(0)):
        ki = int(mask[b].sum())
        # all options of a decision are contiguous in flat in selected order
        start = 0
        if b:
            start = int(mask[:b].sum())
        logits[b, :ki] = flat_logits[start:start + ki]
    return logits


def loss_for(logits, target_pad, mask):
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target_pad * log_probs * mask).sum(dim=-1).mean()


def mean_logit_std(logits, mask):
    vals = []
    for b in range(mask.size(0)):
        vals.append(float(logits[b, :int(mask[b].sum())].std(unbiased=False)))
    return float(np.mean(vals))


def argmax_accuracy(logits, target_pad, mask):
    pred = logits.argmax(dim=-1)
    gold = target_pad.argmax(dim=-1)
    active = mask.any(dim=-1)
    return float((pred == gold)[active].sum().item()) / float(active.sum().item())


def train_model(name, model, flat, target_pad, mask, max_k, device, steps=2000, lr=1e-3):
    model = model.to(device)
    flat = flat.to(device)
    target_pad = target_pad.to(device)
    mask = mask.to(device)
    special = set()
    if hasattr(model, "no_weight_decay_params"):
        special = {id(p) for p in model.no_weight_decay_params()}
    decay = [p for p in model.parameters() if id(p) not in special]
    groups = [{"params": decay, "weight_decay": 0.01}] if decay else []
    special_params = [p for p in model.parameters() if id(p) in special]
    if special_params:
        groups.append({"params": special_params, "weight_decay": 0.0})
    opt = AdamW(groups, lr=lr)
    model.train()
    history = []
    with torch.no_grad():
        logits = forward_logits(model, flat, mask, max_k, device)
        initial = float(loss_for(logits, target_pad, mask).item())
        history.append({
            "step": 0,
            "loss": initial,
            "grad_norm": None,
            "logit_std": mean_logit_std(logits, mask),
        })
    final = initial
    final_acc = 0.0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = forward_logits(model, flat, mask, max_k, device)
        loss = loss_for(logits, target_pad, mask)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norm = float(grad_norm)
        opt.step()
        value = float(loss.item())
        if step in (1, 50, 100, 200, 300, 400, 500, 1000, 1500, 2000):
            with torch.no_grad():
                hist_logits = forward_logits(model, flat, mask, max_k, device)
            history.append({
                "step": step,
                "loss": float(loss_for(hist_logits, target_pad, mask).item()),
                "grad_norm": grad_norm,
                "logit_std": mean_logit_std(hist_logits, mask),
            })
        final = value
    model.eval()
    with torch.no_grad():
        final_logits = forward_logits(model, flat, mask, max_k, device)
        final = float(loss_for(final_logits, target_pad, mask).item())
        final_acc = argmax_accuracy(final_logits, target_pad, mask)
    return {
        "name": name,
        "params": sum(p.numel() for p in model.parameters()),
        "initial_loss": initial,
        "final_loss": final,
        "final_argmax_accuracy": final_acc,
        "final_logit_std": mean_logit_std(final_logits, mask),
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/root/autodl-tmp/QML-laya/cache/trunk_features/train.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="/root/autodl-tmp/QML-laya/results/gate0a_overfit.json")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    print("cache keys", list(cache.keys()))
    d = int(cache["features"].shape[1])
    selected = select_decisions(cache, seed=17)
    flat, target_pad, mask, max_k = build_batch(cache, selected)
    print(f"selected={len(selected)} max_k={max_k} options={flat.size(0)} d={d} device={device}")

    target_entropy = []
    for b in range(target_pad.size(0)):
        t = target_pad[b, :int(mask[b].sum())]
        t = t / t.sum()
        target_entropy.append(float(-(t * torch.log(t.clamp_min(1e-12))).sum()))
    target_entropy_mean = float(np.mean(target_entropy))
    print("target_entropy_mean", target_entropy_mean)

    torch.manual_seed(17)
    v1 = build_head("vqc_q8", d)
    torch.manual_seed(17)
    mlp = build_head("mlp_q8", d)
    torch.manual_seed(17)
    full_linear = build_head("full_linear", d)
    torch.manual_seed(17)
    full_mlp = build_head("full_mlp", d)
    torch.manual_seed(17)
    v2_rms = V2Head(d, "rmsnorm")
    torch.manual_seed(17)
    v2_z = V2Head(d, "zscore")
    v2_z.load_state_dict(v2_rms.state_dict())
    v2_z.set_zscore_stats(flat.cpu())

    results = []
    for name, model in (
        ("full_linear", full_linear),
        ("full_mlp", full_mlp),
        ("v1_q8", v1),
        ("v2_q8_rmsnorm", v2_rms),
        ("v2_q8_zscore", v2_z),
        ("mlp_q8", mlp),
    ):
        print("TRAIN", name, flush=True)
        results.append(train_model(name, model, flat, target_pad, mask, max_k, device, steps=args.steps, lr=args.lr))
        print("RESULT", results[-1], flush=True)
    out = {
        "n_decisions": len(selected),
        "max_k": max_k,
        "n_options": int(flat.size(0)),
        "d": d,
        "device": str(device),
        "steps_max": args.steps,
        "lr": args.lr,
        "target_entropy_mean": target_entropy_mean,
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
