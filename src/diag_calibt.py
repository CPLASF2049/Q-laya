"""Diagnose CalibT hitting the log-T bound (e^4) on fold 0."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import assign_folds, fit_linear_lbfgs, fit_temp, load_all, pad_all, standardize  # noqa: E402
from src.pqk import fit_nystrom_group_kernel_residual, group_masked_softmax_ce, median_gamma  # noqa: E402


def fit_temp_ref(logits, target, mask, masked=True, bounds=(-4.0, 4.0)):
    logits, target, mask = logits.detach(), target.detach(), mask.detach()

    def loss(logt):
        T = math.exp(float(logt))
        z = logits / T
        if masked:
            z = z.masked_fill(~mask.bool(), -1e9)
            lp = torch.log_softmax(z, dim=-1)
            return float((-(target * lp * mask).sum(dim=-1)).mean().item())
        return float(group_masked_softmax_ce(logits / T, target, mask).item())

    # masked=True uses the proper group mask in both fit and loss;
    # masked=False reproduces the old fit_temp's unmasked log_softmax.
    def loss_unmasked(logt):
        T = math.exp(float(logt))
        lp = torch.log_softmax(logits / T, dim=-1)
        return float((-(target * lp * mask).sum(dim=-1)).mean().item())

    from scipy.optimize import minimize_scalar
    f = loss if masked else loss_unmasked
    res = minimize_scalar(f, bounds=bounds, method="bounded", options={"xatol": 1e-4})
    return math.exp(float(res.x))


def stats(logits, mask):
    v = logits[mask]
    per_std = []
    for i in range(mask.size(0)):
        ki = int(mask[i].sum())
        per_std.append(float(logits[i, :ki].std(unbiased=False)))
    return {
        "n_valid": int(mask.sum()),
        "mean": float(v.mean()),
        "std": float(v.std(unbiased=False)),
        "mean_decision_std": float(np.mean(per_std)),
        "max_abs": float(v.abs().max()),
    }


def nll(logits, target, mask, T):
    return float(group_masked_softmax_ce(logits / T, target, mask).item())


def fit_nystrom_trunc(phi_tr, base_tr, target, mask, gamma, landmarks, reg_lambda, rel_eig, max_iter=50):
    m = landmarks.size(0)
    kmm = torch.exp(-gamma * torch.cdist(landmarks, landmarks, p=2).pow(2))
    evals, evecs = torch.linalg.eigh(kmm + 1e-6 * torch.eye(m, device=phi_tr.device))
    keep = evals >= rel_eig * evals.max()
    retained = int(keep.sum().item())
    inv_sqrt = evecs[:, keep] @ torch.diag(evals[keep].clamp_min(1e-12).rsqrt()) @ evecs[:, keep].T

    def featurize(phi_batch):
        n, k, d = phi_batch.shape
        knm = torch.exp(-gamma * torch.cdist(phi_batch.reshape(-1, d), landmarks, p=2).pow(2))
        return (knm @ inv_sqrt).view(n, k, m)

    z_tr = featurize(phi_tr)
    w = torch.zeros(m, device=phi_tr.device, dtype=phi_tr.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = group_masked_softmax_ce(base_tr + z_tr @ w, target, mask) + 0.5 * reg_lambda * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), featurize, {"m": m, "retained_rank": retained, "eig_max": float(evals.max()),
                                   "eig_min": float(evals.min())}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)
    data = load_all()
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    fold = 0
    tr = np.flatnonzero(folds != fold)
    va = np.flatnonzero(folds == fold)
    ftr = feat_all[tr].to(device); fva = feat_all[va].to(device)
    ttr = tgt_all[tr].to(device); tva = tgt_all[va].to(device)
    ntr = nat_all[tr].to(device); nva = nat_all[va].to(device)
    mtr = mask_all[tr].to(device); mva = mask_all[va].to(device)
    ftr, fva, mu, sd = standardize(ftr, mtr, fva)
    T_base = fit_temp(ntr, ttr, mtr)
    btr, bva = ntr / T_base, nva / T_base
    flat = ftr[mtr]
    flat = flat - flat.mean(0, keepdim=True)
    nw = torch.load(ROOT / "cache/trunk_features/train.pt", map_location="cpu", weights_only=False)["native_final_weight"].view(-1).to(device)
    wn = nw * sd.squeeze(0); wn = wn / wn.norm().clamp_min(1e-6)
    flat = flat - (flat @ wn).unsqueeze(1) * wn
    torch.manual_seed(17)
    _, _, V = torch.pca_lowrank(flat, q=64, center=False, niter=4)
    out = {"fold": fold, "T_base": T_base, "configs": {}}

    for r in (16, 64):
        ztr = torch.matmul(ftr, V[:, :r]); zva = torch.matmul(fva, V[:, :r])
        valid = ztr[mtr]
        gamma = median_gamma(valid, seed=17)
        # RFF configs
        g = torch.Generator(device=device).manual_seed(17)
        D = 256
        W = torch.randn(r, D, device=device, generator=g) * math.sqrt(2.0 * gamma)
        bb = torch.rand(D, device=device, generator=g) * (2.0 * math.pi)
        rff_tr = math.sqrt(2.0 / D) * torch.cos(ztr @ W + bb)
        rff_va = math.sqrt(2.0 / D) * torch.cos(zva @ W + bb)
        for lam in (1e-4, 1e-3):
            w, b = fit_linear_lbfgs(rff_tr, btr, ttr, mtr, lam=lam, max_iter=50)
            with torch.no_grad():
                rtr = btr + rff_tr @ w + b
                rva = bva + rff_va @ w + b
            T_un = fit_temp_ref(rtr, ttr, mtr, masked=False)
            T_m = fit_temp_ref(rtr, ttr, mtr, masked=True)
            out["configs"][f"r{r}_rff_lam{lam:g}"] = {
                "T_unmasked_fit": T_un, "T_masked_fit": T_m,
                "raw_val_nll": nll(rva, tva, mva, 1.0),
                "cal_val_nll_unmasked": nll(rva, tva, mva, T_un),
                "cal_val_nll_masked": nll(rva, tva, mva, T_m),
                "train_stats": stats(rtr, mtr), "val_stats": stats(rva, mva),
            }
        # RBF lm=1024 variants (current no truncation, then relative truncations)
        lm = min(1024, valid.size(0))
        gg = torch.Generator(device=device).manual_seed(17)
        landmarks = valid[torch.randperm(valid.size(0), device=device, generator=gg)[:lm]]
        gamma_lm = median_gamma(valid, seed=17)
        for rel in (None, 1e-6, 1e-5):
            if rel is None:
                w, featurize = fit_nystrom_group_kernel_residual(
                    ztr, btr, ttr, mtr, gamma_mult=1.0, reg_lambda=1e-4,
                    n_landmarks=lm, seed=17, max_iter=50,
                )
                info = {"m": lm, "retained_rank": lm}
            else:
                w, featurize, info = fit_nystrom_trunc(ztr, btr, ttr, mtr, gamma_lm, landmarks, 1e-4, rel, max_iter=50)
            with torch.no_grad():
                rtr = btr + featurize(ztr) @ w
                rva = bva + featurize(zva) @ w
            T_un = fit_temp_ref(rtr, ttr, mtr, masked=False)
            T_m = fit_temp_ref(rtr, ttr, mtr, masked=True)
            key = f"r{r}_rbf_lm{lm}_lam1e-4_" + ("no_trunc" if rel is None else f"rel{rel:g}")
            out["configs"][key] = {
                "info": info, "T_unmasked_fit": T_un, "T_masked_fit": T_m,
                "raw_val_nll": nll(rva, tva, mva, 1.0),
                "cal_val_nll_unmasked": nll(rva, tva, mva, T_un),
                "cal_val_nll_masked": nll(rva, tva, mva, T_m),
                "train_stats": stats(rtr, mtr), "val_stats": stats(rva, mva),
            }
        print("done r", r, flush=True)

    # Explicit NLL(T) scan for the r=16 RFF lambda=1e-3 case.
    r, lam = 16, 1e-3
    ztr = torch.matmul(ftr, V[:, :r]); zva = torch.matmul(fva, V[:, :r])
    valid = ztr[mtr]; gamma = median_gamma(valid, seed=17)
    g = torch.Generator(device=device).manual_seed(17); D = 256
    W = torch.randn(r, D, device=device, generator=g) * math.sqrt(2.0 * gamma)
    bb = torch.rand(D, device=device, generator=g) * (2.0 * math.pi)
    rff_tr = math.sqrt(2.0 / D) * torch.cos(ztr @ W + bb)
    rff_va = math.sqrt(2.0 / D) * torch.cos(zva @ W + bb)
    w, b = fit_linear_lbfgs(rff_tr, btr, ttr, mtr, lam=lam, max_iter=50)
    with torch.no_grad():
        rtr = btr + rff_tr @ w + b; rva = bva + rff_va @ w + b
    scan = {}
    for T in (0.5, 1.0, 2.0, 5.0, 10.0, 54.598150033144236):
        scan[str(T)] = {"val_nll": nll(rva, tva, mva, T), "train_nll": nll(rtr, ttr, mtr, T)}
    out["r16_rff_lam1e-3_scan"] = scan
    # also validation-optimal temperature (diagnostic only; not used for reporting)
    from scipy.optimize import minimize_scalar
    def f(logt):
        return nll(rva, tva, mva, math.exp(float(logt)))
    res = minimize_scalar(f, bounds=(-4.0, 4.0), method="bounded", options={"xatol": 1e-4})
    out["r16_rff_lam1e-3_val_optimal_T"] = math.exp(float(res.x))

    path = ROOT / "results/gate0c/calibt_diag.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
