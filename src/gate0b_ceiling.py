"""Gate 0b: classical ceiling probe on base zero-shot features, 5-fold case-level OOF."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.metrics import metrics_for_records  # noqa: E402
from src.pqk import fit_nystrom_group_kernel_residual, group_masked_softmax_ce  # noqa: E402

SEEDS = [20261220]


def load_split(name):
    return torch.load(ROOT / "cache" / "trunk_features" / f"{name}.pt", map_location="cpu", weights_only=False)


def load_all():
    tr, dv = load_split("train"), load_split("dev")
    features = torch.cat([tr["features"], dv["features"]], 0).float()
    targets = torch.cat([tr["targets"], dv["targets"]], 0).float()
    native = torch.cat([tr["native_logits"], dv["native_logits"]], 0).float()
    qtype = torch.cat([tr["qtype"], dv["qtype"]], 0).long()
    k = torch.cat([tr["k"], dv["k"]], 0).long()
    case_id = list(tr["case_id"]) + list(dv["case_id"])
    workflow = list(tr["workflow"]) + list(dv["workflow"])
    if features.size(0) != targets.size(0) or features.size(0) != native.size(0):
        raise RuntimeError("cache alignment mismatch")
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(k, 0)])
    if int(offsets[-1]) != features.size(0):
        raise RuntimeError("offset/k mismatch")
    return {
        "features": features, "targets": targets, "native": native,
        "qtype": qtype, "k": k, "case_id": case_id, "workflow": workflow,
        "offsets": offsets,
    }


def assign_folds(case_id, workflow, n_folds=5, seed=20261220):
    rng = np.random.default_rng(seed)
    fold = {}
    wf = np.asarray(workflow)
    for name in sorted(set(workflow)):
        cases = sorted(set(case_id[i] for i in np.flatnonzero(wf == name)))
        rng.shuffle(cases)
        for j, c in enumerate(cases):
            fold[c] = j % n_folds
    return np.asarray([fold[c] for c in case_id], dtype=np.int64)


def pad_all(data):
    N = len(data["k"])
    max_k = int(data["k"].max())
    d = data["features"].size(1)
    feat = torch.zeros(N, max_k, d)
    tgt = torch.zeros(N, max_k)
    nat = torch.zeros(N, max_k)
    mask = torch.zeros(N, max_k, dtype=torch.bool)
    for i in range(N):
        s, e = int(data["offsets"][i]), int(data["offsets"][i + 1])
        ki = int(data["k"][i])
        feat[i, :ki] = data["features"][s:e]
        tgt[i, :ki] = data["targets"][s:e]
        nat[i, :ki] = data["native"][s:e]
        mask[i, :ki] = True
        if abs(float(tgt[i, :ki].sum()) - 1.0) > 1e-4:
            raise RuntimeError(f"target sum failure at {i}")
    return feat, tgt, nat, mask, max_k


def fit_temp(logits, target, mask):
    logits = logits.detach()
    target = target.detach()
    mask = mask.detach()

    def loss(logt):
        T = math.exp(float(logt))
        z = (logits / T).masked_fill(~mask.bool(), -1e9)
        lp = torch.log_softmax(z, dim=-1)
        terms = torch.where(mask.bool(), target * lp, torch.zeros_like(lp))
        return float((-terms.sum(dim=-1)).mean().item())

    res = minimize_scalar(loss, bounds=(-4.0, 4.0), method="bounded", options={"xatol": 1e-4})
    return math.exp(float(res.x))


def standardize(feat_tr, mask_tr, feat_va):
    flat = feat_tr[mask_tr]
    mu = flat.mean(0, keepdim=True)
    sd = flat.std(0, keepdim=True).clamp_min(1e-6)
    return (feat_tr - mu) / sd, (feat_va - mu) / sd, mu, sd


def fit_linear_lbfgs(feat, base, target, mask, lam=1e-4, max_iter=50):
    d = feat.size(-1)
    w = nn.Parameter(torch.zeros(d, device=feat.device))
    b = nn.Parameter(torch.zeros((), device=feat.device))
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = base + torch.matmul(feat, w) + b
        loss = group_masked_softmax_ce(logits, target, mask) + 0.5 * lam * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def fit_mlp(feat, base, target, mask, steps=300, lr=3e-3):
    d = feat.size(-1)
    model = nn.Sequential(
        nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
    ).to(feat.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = base + model(feat).squeeze(-1)
        loss = group_masked_softmax_ce(logits, target, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


class DeepSetsHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, mask):
        h = self.phi(x)
        m = mask.unsqueeze(-1).to(h.dtype)
        ctx = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1.0)
        out = self.rho(torch.cat([h, ctx.expand_as(h)], dim=-1)).squeeze(-1)
        return out * mask.to(out.dtype)


def fit_deepsets(feat, base, target, mask, steps=300, lr=3e-3):
    model = DeepSetsHead(feat.size(-1)).to(feat.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = base + model(feat, mask)
        loss = group_masked_softmax_ce(logits, target, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


def evaluate_records(model, base, feat, target, mask, k, case_id, workflow, qtype, indices):
    rows = []
    with torch.no_grad():
        residual = model(base, feat) if isinstance(model, tuple) else None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/autodl-tmp/QML-laya/results/gate0b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mlp-steps", type=int, default=300)
    ap.add_argument("--landmarks", type=int, default=512)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    data = load_all()
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    qtype_all = data["qtype"]
    case_id_all = data["case_id"]
    wf_all = data["workflow"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = ["native_tstar", "full_linear", "full_mlp", "rbf", "deepsets"]
    oof = {m: {} for m in models}
    temps = {m: [] for m in models}
    for fold in range(5):
        tr_idx = np.flatnonzero(folds != fold)
        va_idx = np.flatnonzero(folds == fold)
        feat_tr = feat_all[tr_idx].to(device)
        feat_va = feat_all[va_idx].to(device)
        tgt_tr = tgt_all[tr_idx].to(device)
        tgt_va = tgt_all[va_idx].to(device)
        nat_tr = nat_all[tr_idx].to(device)
        nat_va = nat_all[va_idx].to(device)
        mask_tr = mask_all[tr_idx].to(device)
        mask_va = mask_all[va_idx].to(device)
        feat_tr, feat_va, mu, sd = standardize(feat_tr, mask_tr, feat_va)
        T_base = fit_temp(nat_tr, tgt_tr, mask_tr)
        base_tr = nat_tr / T_base
        base_va = nat_va / T_base
        print(f"FOLD {fold} tr={len(tr_idx)} va={len(va_idx)} T_base={T_base:.4f}", flush=True)

        def record(model, raw_va, T, name):
            with torch.no_grad():
                cal = raw_va / T
            for j, i in enumerate(va_idx):
                ki = int(mask_va[j].sum().item())
                oof[name][int(i)] = {
                    "case_id": case_id_all[int(i)], "workflow": wf_all[int(i)],
                    "qtype": int(qtype_all[int(i)]), "k": ki,
                    "target": tgt_va[j, :ki].detach().cpu().tolist(),
                    "logits_raw": raw_va[j, :ki].detach().cpu().tolist(),
                    "logits_cal": cal[j, :ki].detach().cpu().tolist(),
                }
            temps[name].append(T)

        # Native + T*
        record(None, base_va, 1.0, "native_tstar")

        # Full-dimensional linear residual (L-BFGS)
        w, b = fit_linear_lbfgs(feat_tr, base_tr, tgt_tr, mask_tr)
        with torch.no_grad():
            raw_tr = base_tr + torch.matmul(feat_tr, w) + b
            raw_va = base_va + torch.matmul(feat_va, w) + b
        T = fit_temp(raw_tr, tgt_tr, mask_tr)
        record(None, raw_va, T, "full_linear")

        # Full MLP 1024->128->64->1
        mlp = fit_mlp(feat_tr, base_tr, tgt_tr, mask_tr, steps=args.mlp_steps)
        with torch.no_grad():
            raw_tr = base_tr + mlp(feat_tr).squeeze(-1)
            raw_va = base_va + mlp(feat_va).squeeze(-1)
        T = fit_temp(raw_tr, tgt_tr, mask_tr)
        record(None, raw_va, T, "full_mlp")

        # Classical RBF kernel with group-masked softmax residual fit
        w_rbf, featurize = fit_nystrom_group_kernel_residual(
            feat_tr, base_tr, tgt_tr, mask_tr, gamma_mult=1.0, reg_lambda=1e-3,
            n_landmarks=args.landmarks, seed=17, max_iter=50,
        )
        with torch.no_grad():
            raw_tr = base_tr + featurize(feat_tr) @ w_rbf
            raw_va = base_va + featurize(feat_va) @ w_rbf
        T = fit_temp(raw_tr, tgt_tr, mask_tr)
        record(None, raw_va, T, "rbf")

        # DeepSets
        ds = fit_deepsets(feat_tr, base_tr, tgt_tr, mask_tr, steps=args.mlp_steps)
        with torch.no_grad():
            raw_tr = base_tr + ds(feat_tr, mask_tr)
            raw_va = base_va + ds(feat_va, mask_va)
        T = fit_temp(raw_tr, tgt_tr, mask_tr)
        record(None, raw_va, T, "deepsets")

    metrics = {}
    for name in models:
        rows = [oof[name][i] for i in sorted(oof[name])]
        records = [(r["qtype"], r["logits_cal"], r["target"], r["k"]) for r in rows]
        raw_records = [(r["qtype"], r["logits_raw"], r["target"], r["k"]) for r in rows]
        m_cal = metrics_for_records(records, [1.0, 1.0, 1.0])
        m_raw = metrics_for_records(raw_records, [1.0, 1.0, 1.0])
        metrics[name] = {
            "n": len(rows),
            "temperatures_mean": float(np.mean(temps[name])) if temps[name] else None,
            "calibrated": {k: m_cal[k] for k in ("macro_primary", "overall", "by_type")},
            "raw": {k: m_raw[k] for k in ("macro_primary", "overall", "by_type")},
        }
        print(name, "macro", m_cal["macro_primary"], "acc", m_cal["overall"]["accuracy"],
              "T", metrics[name]["temperatures_mean"], flush=True)
    (out_dir / "gate0b_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with gzip.open(out_dir / "gate0b_oof.jsonl.gz", "wt", encoding="utf-8") as f:
        for name in models:
            for i in sorted(oof[name]):
                f.write(json.dumps({"model": name, "decision_index": i, **oof[name][i]}, ensure_ascii=False) + "\n")
    print("WROTE", out_dir, flush=True)


if __name__ == "__main__":
    main()
