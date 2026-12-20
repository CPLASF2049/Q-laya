"""Diagnostics for RBF vs RFF scaling, landmarks and L-BFGS gradient."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import assign_folds, fit_linear_lbfgs, fit_temp, load_all, pad_all, standardize  # noqa: E402
from src.metrics import metrics_for_records  # noqa: E402
from src.pqk import fit_nystrom_group_kernel_residual, group_masked_softmax_ce, median_gamma  # noqa: E402


def eval_val(raw_tr, raw_va, ttr, tva, mtr, mva, va_idx, qtype_all, r):
    T = fit_temp(raw_tr, ttr, mtr)
    recs = []
    for j, i in enumerate(va_idx):
        ki = int(mva[j].sum().item())
        recs.append((int(qtype_all[int(i)]), (raw_va[j, :ki] / T).detach().cpu().tolist(),
                     tva[j, :ki].detach().cpu().tolist(), ki))
    m = metrics_for_records(recs, [1.0, 1.0, 1.0])
    return {"macro": m["macro_primary"], "acc": m["overall"]["accuracy"], "T": T}


def rff_feats(x, W, b):
    return math.sqrt(2.0 / W.size(1)) * torch.cos(torch.matmul(x, W) + b)


def main():
    torch.manual_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_all()
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    qtype_all = data["qtype"]
    tr_idx, va_idx = None, None
    out = {}
    # fold 0 and two r values
    fold = 0
    tr_idx = __import__("numpy").flatnonzero(folds != fold)
    va_idx = __import__("numpy").flatnonzero(folds == fold)
    ftr = feat_all[tr_idx].to(device)
    fva = feat_all[va_idx].to(device)
    ttr = tgt_all[tr_idx].to(device)
    tva = tgt_all[va_idx].to(device)
    ntr = nat_all[tr_idx].to(device)
    nva = nat_all[va_idx].to(device)
    mtr = mask_all[tr_idx].to(device)
    mva = mask_all[va_idx].to(device)
    ftr, fva, mu, sd = standardize(ftr, mtr, fva)
    T_base = fit_temp(ntr, ttr, mtr)
    btr, bva = ntr / T_base, nva / T_base
    flat = ftr[mtr]
    flat = flat - flat.mean(0, keepdim=True)
    nw = __import__("torch").load(ROOT / "cache/trunk_features/train.pt", map_location="cpu", weights_only=False)["native_final_weight"].view(-1).to(device)
    wn = nw * sd.squeeze(0)
    wn = wn / wn.norm().clamp_min(1e-6)
    flat = flat - (flat @ wn).unsqueeze(1) * wn
    torch.manual_seed(17)
    _, _, V = torch.pca_lowrank(flat, q=64, center=False, niter=4)

    for r in (16, 64):
        ztr = torch.matmul(ftr, V[:, :r])
        zva = torch.matmul(fva, V[:, :r])
        valid = ztr[mtr]
        gamma = median_gamma(valid, seed=17)
        res = {"r": r, "gamma": gamma, "n_valid": valid.size(0)}
        # eigen/condition of current landmark kernel
        lm = min(256, valid.size(0))
        g = torch.Generator(device=device).manual_seed(17)
        landmarks = valid[torch.randperm(valid.size(0), device=device, generator=g)[:lm]]
        kmm = torch.exp(-gamma * torch.cdist(landmarks, landmarks, p=2).pow(2))
        ev = torch.linalg.eigvalsh(kmm + 1e-6 * torch.eye(lm, device=device))
        res["kmm_eig_min"] = float(ev.min()); res["kmm_eig_max"] = float(ev.max())
        res["kmm_eig_med"] = float(ev.median())
        res["landmark_feature_norm"] = float(torch.exp(-gamma * torch.cdist(valid, landmarks, p=2).pow(2)).norm(dim=1).mean())
        configs = {
            "rbf_lm256_lam1e-3": (256, 1e-3), "rbf_lm512_lam1e-3": (512, 1e-3),
            "rbf_lm256_lam1e-4": (256, 1e-4), "rbf_lm1024_lam1e-4": (1024, 1e-4),
        }
        for name, (lm, lam) in configs.items():
            w, featurize = fit_nystrom_group_kernel_residual(
                ztr, btr, ttr, mtr, gamma_mult=1.0, reg_lambda=lam,
                n_landmarks=lm, seed=17, max_iter=50,
            )
            # L-BFGS endpoint gradient norm in feature space
            z = featurize(ztr)
            w2 = w.detach().clone().requires_grad_(True)
            loss = group_masked_softmax_ce(btr + z @ w2, ttr, mtr) + 0.5 * lam * w2.pow(2).sum()
            loss.backward()
            with torch.no_grad():
                raw_tr = btr + z @ w
                raw_va = bva + featurize(zva) @ w
            met = eval_val(raw_tr, raw_va, ttr, tva, mtr, mva, va_idx, qtype_all, r)
            res[name] = {"landmarks": lm, "lam": lam, "grad_norm": float(w2.grad.norm()),
                         "feat_norm_mean": float(z[mtr].norm(dim=1).mean()), **met}
        # RFF current and stronger/weaker lambda
        g2 = torch.Generator(device=device).manual_seed(17)
        D = 256
        W = torch.randn(r, D, device=device, generator=g2) * math.sqrt(2.0 * gamma)
        bb = torch.rand(D, device=device, generator=g2) * (2.0 * math.pi)
        rff_tr, rff_va = rff_feats(ztr, W, bb), rff_feats(zva, W, bb)
        res["rff_current_feat_norm"] = float(rff_tr[mtr].norm(dim=1).mean())
        for name, lam in (("rff_lam1e-4", 1e-4), ("rff_lam1e-3", 1e-3)):
            w, b = fit_linear_lbfgs(rff_tr, btr, ttr, mtr, lam=lam, max_iter=50)
            w2 = w.detach().clone().requires_grad_(True); b2 = b.detach().clone().requires_grad_(True)
            loss = group_masked_softmax_ce(btr + torch.matmul(rff_tr, w2) + b2, ttr, mtr) + 0.5 * lam * w2.pow(2).sum()
            loss.backward()
            with torch.no_grad():
                raw_tr = btr + torch.matmul(rff_tr, w) + b
                raw_va = bva + torch.matmul(rff_va, w) + b
            met = eval_val(raw_tr, raw_va, ttr, tva, mtr, mva, va_idx, qtype_all, r)
            res[name] = {"D": D, "lam": lam, "grad_norm": float(w2.grad.norm()), **met}
        out[f"r{r}"] = res
        print("R", r, json.dumps(res, indent=2), flush=True)
    path = ROOT / "results/gate0c/rbf_rff_diag.json"
    path.write_text(json.dumps({"fold": 0, "T_base": T_base, "results": out}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
