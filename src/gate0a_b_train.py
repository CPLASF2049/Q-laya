"""Gate 0a-B / PE-QSet set-level training entry (prepared, not part of Gate 0b/0c).

This is the reusable entry point for the *later* Gate 0a-B / Gate 1 comparison.
It groups options by decision using the case_id/question_id cache supplement,
trains a PE-QSet residual head (or the matched DeepSets / Set-LogitNorm controls)
on top of the frozen Native/T_base logits, and writes case-level 5-fold OOF npz.

The delta feature is intentionally explicit: the frozen shared projection /
orthogonal-delta definition is not finalized by Gate 0b/0c, so this entry accepts
either ``--delta-mode zero`` (interface smoke) or ``--delta-file`` with a
precomputed ``[N_decisions, K]`` tensor named ``peqset_delta``.  The data builder
and the training loop are complete; the delta provider is the only open wire.

Example (interface smoke, CPU):
  python src/gate0a_b_train.py --head peqset --seeds 17 --folds 0 \
      --epochs 1 --max-train 64 --max-val 64 --delta-mode zero \
      --device cpu --out-dir results/gate0a_b_smoke
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import load_all, pad_all, assign_folds, fit_temp_by_qtype  # noqa: E402
from src.pqk import group_masked_softmax_ce  # noqa: E402
from src.pe_qset import PEQSetResidualHead  # noqa: E402


class DeepSetsResidualHead(nn.Module):
    """Pointwise dual-feature head with masked set pooling (classical control)."""

    def __init__(self, n_ctx: int = 2, max_k: int = 5, hidden: int = 16):
        super().__init__()
        self.max_k = max_k
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, ctx_x, opt_u0, opt_u1, mask=None, marker_mask=None):
        if mask is None:
            mask = marker_mask
        if mask is None:
            raise ValueError("mask required")
        m = mask.to(opt_u0.dtype)
        den = m.sum(-1, keepdim=True).clamp(min=1.0)
        mean0 = (opt_u0 * m).sum(-1, keepdim=True) / den
        mean1 = (opt_u1 * m).sum(-1, keepdim=True) / den
        feats = torch.stack([
            opt_u0, opt_u1,
            mean0.expand_as(opt_u0), mean1.expand_as(opt_u0),
            ctx_x[..., :1].expand_as(opt_u0), ctx_x[..., 1:2].expand_as(opt_u0),
        ], dim=-1)
        return self.net(feats).squeeze(-1) * m


class SetLogitNormMLPResidualHead(nn.Module):
    """Minimal per-option MLP after option-wise centering (second control)."""

    def __init__(self, n_ctx: int = 2, max_k: int = 5, hidden: int = 16):
        super().__init__()
        self.max_k = max_k
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, ctx_x, opt_u0, opt_u1, mask=None, marker_mask=None):
        if mask is None:
            mask = marker_mask
        if mask is None:
            raise ValueError("mask required")
        m = mask.to(opt_u0.dtype)
        den = m.sum(-1, keepdim=True).clamp(min=1.0)
        u0 = opt_u0 - (opt_u0 * m).sum(-1, keepdim=True) / den
        u1 = opt_u1 - (opt_u1 * m).sum(-1, keepdim=True) / den
        feats = torch.stack([u0, u1], dim=-1)
        return self.net(feats).squeeze(-1) * m


def build_head(kind: str, max_k: int, device: torch.device) -> nn.Module:
    if kind == "peqset":
        head = PEQSetResidualHead(n_ctx=2, max_k=max_k, n_layers=2)
    elif kind == "deepsets":
        head = DeepSetsResidualHead(n_ctx=2, max_k=max_k)
    elif kind == "setmlp":
        head = SetLogitNormMLPResidualHead(n_ctx=2, max_k=max_k)
    else:
        raise ValueError(kind)
    return head.to(device)


def load_set_dataset(delta_file: str | None, delta_mode: str):
    data = load_all()
    feat, tgt, nat, mask, max_k = pad_all(data)
    groups = torch.load(ROOT / "cache/trunk_features/group_index.pt", map_location="cpu", weights_only=False)
    question_id = list(groups["train"]["question_id"]) + list(groups["dev"]["question_id"])
    if len(question_id) != len(data["case_id"]):
        raise RuntimeError(f"question_id mismatch {len(question_id)} != {len(data['case_id'])}")
    if delta_mode == "field":
        if not delta_file:
            raise ValueError("--delta-mode field requires --delta-file")
        payload = torch.load(delta_file, map_location="cpu", weights_only=False)
        delta = payload["peqset_delta"] if isinstance(payload, dict) else payload
        delta = torch.as_tensor(delta, dtype=torch.float32)
        if delta.shape != nat.shape:
            raise RuntimeError(f"delta shape {tuple(delta.shape)} != native shape {tuple(nat.shape)}")
    else:
        delta = torch.zeros_like(nat)
    return {
        "features": feat.float(), "target": tgt.float(), "native": nat.float(),
        "delta": delta.float(), "mask": mask.bool(), "max_k": max_k,
        "case_id": list(data["case_id"]), "question_id": question_id,
        "qtype": data["qtype"].long(), "workflow": list(data["workflow"]),
        "folds": assign_folds(list(data["case_id"]), list(data["workflow"]), 5, 20261220),
    }


def masked_context(u0: torch.Tensor, u1: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(u0.dtype)
    den = m.sum(-1, keepdim=True).clamp(min=1.0)
    return torch.cat([(u0 * m).sum(-1, keepdim=True) / den,
                      (u1 * m).sum(-1, keepdim=True) / den], dim=-1)


def train_fold(ds, args, head: nn.Module, seed: int, fold: int, device: torch.device):
    tr = torch.as_tensor(np.flatnonzero(ds["folds"] != fold), device=device)
    va = torch.as_tensor(np.flatnonzero(ds["folds"] == fold), device=device)
    if args.max_train and len(tr) > args.max_train:
        tr = tr[torch.randperm(len(tr), device=device)[: args.max_train]]
    if args.max_val and len(va) > args.max_val:
        va = va[: args.max_val]
    nat = ds["native"].to(device)
    tgt = ds["target"].to(device)
    mask = ds["mask"].to(device)
    delta = ds["delta"].to(device)
    qtype = ds["qtype"].to(device)
    if args.base_temp_mode == "perqtype":
        T = fit_temp_by_qtype(nat[tr], tgt[tr], mask[tr], qtype[tr], max_temp=100.0)
        base = nat / T[qtype].unsqueeze(1)
    else:
        from src.gate0b_ceiling import fit_temp
        T = torch.tensor([fit_temp(nat[tr], tgt[tr], mask[tr], hi=math.log(100.0))], device=device)
        base = nat / T[0]
    # Freeze the base; the residual head sees calibrated native logits and delta.
    def logits_of(idx):
        b = base[idx]
        u0 = b.detach()
        u1 = delta[idx]
        ctx = masked_context(u0, u1, mask[idx])
        return b + args.alpha * head(ctx, u0, u1, marker_mask=mask[idx])

    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    head.train()
    idx = tr
    for epoch in range(args.epochs):
        perm = tr[torch.randperm(len(tr), device=device)]
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            out = logits_of(b)
            loss = group_masked_softmax_ce(out, tgt[b], mask[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
            opt.step()
        if args.verbose:
            print(f"seed={seed} fold={fold} epoch={epoch} loss={float(loss):.4f}", flush=True)
    head.eval()
    with torch.no_grad():
        raw_va = logits_of(va).detach().cpu().numpy()
        # Recalibration temperature is fitted on fold-train predictions only.
        raw_tr_parts = []
        for s in range(0, len(tr), args.eval_batch_size):
            raw_tr_parts.append(logits_of(tr[s:s + args.eval_batch_size]).detach().cpu())
        raw_tr = torch.cat(raw_tr_parts, dim=0)
        Tcal = None
        if args.cal_temp_mode == "perqtype":
            Tcal = fit_temp_by_qtype(raw_tr.to(device), tgt[tr], mask[tr], qtype[tr], max_temp=100.0)
            cal_va = torch.as_tensor(raw_va, device=device) / Tcal[qtype[va]].unsqueeze(1).to(device)
        elif args.cal_temp_mode == "global":
            from src.gate0b_ceiling import fit_temp
            Tcal = torch.tensor([fit_temp(raw_tr.to(device), tgt[tr], mask[tr], hi=math.log(100.0))], device=device)
            cal_va = torch.as_tensor(raw_va, device=device) / Tcal[0]
        else:
            cal_va = torch.as_tensor(raw_va, device=device)
        cal_va = cal_va.detach().cpu().numpy()
    return {
        "decision_index": va.detach().cpu().numpy().astype(np.int64),
        "raw": raw_va.astype(np.float32),
        "cal": cal_va.astype(np.float32),
        "base": base[va].detach().cpu().numpy().astype(np.float32),
        "delta": delta[va].detach().cpu().numpy().astype(np.float32),
        "target": tgt[va].detach().cpu().numpy().astype(np.float32),
        "mask": mask[va].detach().cpu().numpy(),
        "qtype": qtype[va].detach().cpu().numpy().astype(np.int64),
        "case_id": [ds["case_id"][int(i)] for i in va.detach().cpu().numpy()],
        "question_id": [ds["question_id"][int(i)] for i in va.detach().cpu().numpy()],
        "Tbase": T.detach().cpu().numpy(),
        "Tcal": Tcal.detach().cpu().numpy() if Tcal is not None else np.ones(3, dtype=np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=["peqset", "deepsets", "setmlp"], default="peqset")
    ap.add_argument("--seeds", default="17")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--base-temp-mode", choices=["perqtype", "global"], default="perqtype")
    ap.add_argument("--cal-temp-mode", choices=["none", "perqtype", "global"], default="perqtype")
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--delta-mode", choices=["zero", "field"], default="zero")
    ap.add_argument("--delta-file", default="")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/QML-laya/results/gate0a_b")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    ds = load_set_dataset(args.delta_file or None, args.delta_mode)
    seeds = [int(x) for x in args.seeds.split(",")]
    folds = [int(x) for x in args.folds.split(",")]
    out_dir = Path(args.out_dir)
    print(f"set decisions={len(ds['case_id'])} max_k={ds['max_k']} head={args.head} "
          f"delta_mode={args.delta_mode} device={device}", flush=True)
    for seed in seeds:
        torch.manual_seed(seed)
        for fold in folds:
            head = build_head(args.head, ds["max_k"], device)
            rec = train_fold(ds, args, head, seed, fold, device)
            run_dir = out_dir / args.head / f"seed{seed}" / f"fold{fold}"
            run_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(run_dir / "oof.npz", **rec)
            (run_dir / "summary.json").write_text(json.dumps({
                "head": args.head, "seed": seed, "fold": fold,
                "delta_mode": args.delta_mode, "base_temp_mode": args.base_temp_mode,
                "alpha": args.alpha, "epochs": args.epochs,
                "param_count": sum(p.numel() for p in head.parameters()),
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("SAVED", run_dir, flush=True)
    print("GATE0A_B_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
