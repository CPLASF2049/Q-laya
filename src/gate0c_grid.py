"""Full nested-CV Gate 0c runner (7-model 2x2 attribution, quantum and classical)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_grid import (  # noqa: E402
    SEEDS, balanced_nll, calibrate_from_inner, fit_base_temps, fit_linear_eval,
    inner_case_folds, qtype_tensor, sample_train_idx, apply_base,
)
from src.gate0b_ceiling import (  # noqa: E402
    assign_folds, fit_temp, group_masked_softmax_ce, load_all, load_split, pad_all,
)
from src.gate0c_pqk import IQPBlockFeatures, rff_features  # noqa: E402
from src.pqk import fit_nystrom_group_kernel_residual, median_gamma  # noqa: E402

MODELS = ("linear_raw", "linear_phi_noent", "linear_phi", "rbf_raw", "pqk_noent", "pqk", "rff_raw")
DETERMINISTIC = {"linear_raw", "linear_phi_noent", "linear_phi"}


def fit_rbf_eval(feat_tr, base_tr, tgt_tr, mask_tr, feat_va, base_va, gamma_mult, lam, n_landmarks, seed):
    w, featurize = fit_nystrom_group_kernel_residual(
        feat_tr, base_tr, tgt_tr, mask_tr, gamma_mult=gamma_mult, reg_lambda=lam,
        n_landmarks=n_landmarks, seed=seed, max_iter=50, rel_eig=1e-6,
    )
    with torch.no_grad():
        return base_tr + featurize(feat_tr) @ w, base_va + featurize(feat_va) @ w


def fit_rff_eval(feat_tr, base_tr, tgt_tr, mask_tr, feat_va, base_va, gamma_mult, lam, D, seed):
    gamma = median_gamma(feat_tr[mask_tr], seed=seed) * gamma_mult
    g = torch.Generator(device=feat_tr.device).manual_seed(seed)
    W = torch.randn(feat_tr.size(-1), D, device=feat_tr.device, generator=g) * math.sqrt(2.0 * gamma)
    b = torch.rand(D, device=feat_tr.device, generator=g) * (2.0 * math.pi)
    ftr, fva = rff_features(feat_tr, W, b), rff_features(feat_va, W, b)
    w, bias = fit_linear_lbfgs(ftr, base_tr, tgt_tr, mask_tr, lam=lam, max_iter=50)
    with torch.no_grad():
        return base_tr + ftr @ w + bias, base_va + fva @ w + bias


def fit_linear_lbfgs(feat_tr, base_tr, tgt_tr, mask_tr, lam, max_iter=50):
    from src.gate0b_ceiling import fit_linear_lbfgs as _fit
    return _fit(feat_tr, base_tr, tgt_tr, mask_tr, lam=lam, max_iter=max_iter)


def fit_linear_eval_full(feat_tr, base_tr, tgt_tr, mask_tr, feat_va, base_va, lam):
    _, _, w, b = fit_linear_eval(feat_tr, base_tr, tgt_tr, mask_tr, feat_va, base_va, lam)
    with torch.no_grad():
        return base_tr + feat_tr @ w + b, base_va + feat_va @ w + b


def bloch_stats(phi, mask, n_blocks, block, entangle):
    """phi [N,K,3r] -> Bloch norm and feature variance statistics."""
    v = phi[mask]
    if v.size(0) == 0:
        return {}
    x = v.view(v.size(0), n_blocks, 3, block)
    norms = x.norm(dim=2).reshape(v.size(0), -1)
    return {"rows": int(v.size(0)), "norm_mean": float(norms.mean()), "norm_min": float(norms.min()),
            "norm_max": float(norms.max()), "feature_var_mean": float(v.var(dim=0).mean()),
            "entangle": bool(entangle)}


def retained_rank(valid, gamma_mult, n_landmarks, seed, rel_eig=1e-6):
    gamma = median_gamma(valid, seed=seed) * gamma_mult
    g = torch.Generator(device=valid.device).manual_seed(seed)
    m = min(n_landmarks, valid.size(0))
    lm = valid[torch.randperm(valid.size(0), device=valid.device, generator=g)[:m]]
    kmm = torch.exp(-gamma * torch.cdist(lm, lm, p=2).pow(2))
    ev = torch.linalg.eigvalsh(kmm + 1e-6 * torch.eye(m, device=valid.device))
    keep = ev >= rel_eig * ev.max()
    return int(keep.sum().item()), int(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry", "full"], default="dry")
    ap.add_argument("--out-root", default="/root/autodl-tmp/QML-laya/results/gate0c_grid")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--folds", default="")
    ap.add_argument("--rs", default="")
    ap.add_argument("--gamma", default="")
    ap.add_argument("--lam", default="")
    ap.add_argument("--only-models", default="")
    ap.add_argument("--rff-dim", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_root = Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "dry":
        seeds = [17]; scenarios = ["full", "10"]; outer_folds = [0]; rs = [8, 64]
        gamma_grid = [0.3, 3.0]; lam_grid = [1e-4, 1e-2]; D_rff = 128
    else:
        seeds = SEEDS; scenarios = ["full", "10", "25"]; outer_folds = [0, 1, 2, 3, 4]; rs = [8, 16, 32, 64]
        gamma_grid = [0.1, 0.3, 1.0, 3.0, 10.0]
        lam_grid = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1]; D_rff = 512
    if args.seeds: seeds = [int(x) for x in args.seeds.split(",")]
    if args.scenarios: scenarios = args.scenarios.split(",")
    if args.folds: outer_folds = [int(x) for x in args.folds.split(",")]
    if args.rs: rs = [int(x) for x in args.rs.split(",")]
    if args.gamma: gamma_grid = [float(x) for x in args.gamma.split(",")]
    if args.lam: lam_grid = [float(x) for x in args.lam.split(",")]
    if args.rff_dim: D_rff = args.rff_dim
    only = set(args.only_models.split(",")) if args.only_models else None
    models = [m for m in MODELS if (only is None or m in only)]
    data = load_all()
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    feat_all = feat_all.to(device); tgt_all = tgt_all.to(device); nat_all = nat_all.to(device); mask_all = mask_all.to(device)
    qtype_all = data["qtype"]
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    nw = load_split("train")["native_final_weight"].view(-1).to(device)
    for scenario in scenarios:
        frac = {"full": 1.0, "10": 0.10, "25": 0.25}[scenario]
        for seed in seeds:
            for outer in outer_folds:
                tr_outer = np.flatnonzero(folds != outer); va = np.flatnonzero(folds == outer)
                sample = sample_train_idx(data, tr_outer, frac, seed)
                s_t = torch.as_tensor(sample, device=device); v_t = torch.as_tensor(va, device=device)
                mu = feat_all[s_t][mask_all[s_t]].mean(0, keepdim=True)
                sd = feat_all[s_t][mask_all[s_t]].std(0, keepdim=True).clamp_min(1e-6)
                ftr = (feat_all[s_t] - mu) / sd
                fva = (feat_all[v_t] - mu) / sd
                ttr, tva = tgt_all[s_t], tgt_all[v_t]
                mtr, mva = mask_all[s_t], mask_all[v_t]
                qtr = qtype_tensor(data, sample, device); qva = qtype_tensor(data, va, device)
                ntr, nva = nat_all[s_t], nat_all[v_t]
                # orthogonal SVD basis on fold-train, replacing native direction in standardized coords
                flat = ftr[mtr]; flat = flat - flat.mean(0, keepdim=True)
                wn = nw * sd.squeeze(0); wn = wn / wn.norm().clamp_min(1e-6)
                flat = flat - (flat @ wn).unsqueeze(1) * wn
                torch.manual_seed(17)
                _, _, V = torch.pca_lowrank(flat, q=max(rs), center=False, niter=4)
                inner = inner_case_folds(data, sample, 3, seed=20261220)
                inner_base_rows = []
                Tbase_outer = fit_base_temps(ntr, ttr, mtr, qtr, max_temp=100.0)
                btr = apply_base(ntr, qtr, Tbase_outer); bva = apply_base(nva, qva, Tbase_outer)
                for f in range(3):
                    itr = torch.as_tensor(np.flatnonzero(inner != f), device=device)
                    iva = torch.as_tensor(np.flatnonzero(inner == f), device=device)
                    tin = fit_base_temps(ntr[itr], ttr[itr], mtr[itr], qtr[itr], max_temp=100.0)
                    inner_base_rows.append((itr, iva, apply_base(ntr[itr], qtr[itr], tin),
                                            apply_base(ntr[iva], qtr[iva], tin), tin))
                print(f"RUN scenario={scenario} seed={seed} fold={outer} n_train={len(sample)} "
                      f"Tbase_outer={Tbase_outer.detach().cpu().tolist()}", flush=True)
                for r in rs:
                    ztr = torch.matmul(ftr, V[:, :r]); zva = torch.matmul(fva, V[:, :r])
                    phi_tr = {}; phi_va = {}
                    for name, ent in (("pqk", True), ("pqk_noent", False)):
                        fm = IQPBlockFeatures(r, entangle=ent).to(device)
                        with torch.no_grad():
                            phi_tr[name] = fm(ztr.reshape(-1, r)).view(ztr.size(0), max_k, -1)
                            phi_va[name] = fm(zva.reshape(-1, r)).view(zva.size(0), max_k, -1)
                    # Bloch diagnostics on outer training options
                    nb = r // 4; stats = {}
                    for name, ent in (("pqk", True), ("pqk_noent", False)):
                        stats[name] = bloch_stats(phi_tr[name], mtr, nb, 4, ent)
                        stats[name]["retained_rank_by_gamma"] = {
                            str(gm): retained_rank(phi_tr[name][mtr], gm,
                                                   min(512, phi_tr[name][mtr].size(0)), seed + 17)
                            for gm in gamma_grid
                        }
                    stats["rbf_raw"] = {
                        "retained_rank_by_gamma": {
                            str(gm): retained_rank(ftr[mtr], gm, min(512, ftr[mtr].size(0)), seed + 17)
                            for gm in gamma_grid
                        }
                    }
                    stat_dir = out_root / scenario / f"seed{seed}" / f"fold{outer}"
                    stat_dir.mkdir(parents=True, exist_ok=True)
                    (stat_dir / f"r{r}_quantum_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print("STATS", scenario, seed, outer, r, stats, flush=True)
                    for model_name in models:
                        if scenario == "full" and seed != 17 and model_name in DETERMINISTIC:
                            continue
                        t0 = time.time()
                        chosen = None; inner_best = None
                        if model_name in ("linear_raw", "linear_phi_noent", "linear_phi"):
                            feat_map = ztr if model_name == "linear_raw" else (phi_tr["pqk"] if model_name == "linear_phi" else phi_tr["pqk_noent"])
                            feat_map_va = zva if model_name == "linear_raw" else (phi_va["pqk"] if model_name == "linear_phi" else phi_va["pqk_noent"])
                            best = None
                            for lam in lam_grid:
                                oof = torch.zeros((len(sample), max_k), device=device)
                                for itr, iva, ibtr, ibva, _ in inner_base_rows:
                                    _, rv = fit_linear_eval_full(feat_map[itr], ibtr, ttr[itr], mtr[itr],
                                                                 feat_map[iva], ibva, lam)
                                    oof[iva] = rv
                                nll = balanced_nll(oof, ttr, mtr, qtr)
                                if best is None or nll < best[0]:
                                    best = (nll, lam, oof)
                            inner_best = best[2]; chosen = {"lam": best[1]}
                            _, raw_va = fit_linear_eval_full(feat_map, btr, ttr, mtr, feat_map_va, bva, chosen["lam"])
                        elif model_name in ("rbf_raw", "pqk_noent", "pqk"):
                            feat_map = ztr if model_name == "rbf_raw" else (phi_tr["pqk"] if model_name == "pqk" else phi_tr["pqk_noent"])
                            feat_map_va = zva if model_name == "rbf_raw" else (phi_va["pqk"] if model_name == "pqk" else phi_va["pqk_noent"])
                            best = None
                            for gm in gamma_grid:
                                for lam in lam_grid:
                                    oof = torch.zeros((len(sample), max_k), device=device)
                                    for itr, iva, ibtr, ibva, _ in inner_base_rows:
                                        nlm = min(512, feat_map[itr][mtr[itr]].size(0))
                                        _, rv = fit_rbf_eval(feat_map[itr], ibtr, ttr[itr], mtr[itr],
                                                              feat_map[iva], ibva, gm, lam, nlm, seed + 17)
                                        oof[iva] = rv
                                    nll = balanced_nll(oof, ttr, mtr, qtr)
                                    if best is None or nll < best[0]:
                                        best = (nll, gm, lam, oof)
                            inner_best = best[3]; chosen = {"gamma_mult": best[1], "lam": best[2]}
                            nlm = min(512, feat_map[mtr].size(0))
                            _, raw_va = fit_rbf_eval(feat_map, btr, ttr, mtr, feat_map_va, bva,
                                                     chosen["gamma_mult"], chosen["lam"], nlm, seed + 17)
                        else:  # rff_raw
                            best = None
                            for gm in gamma_grid:
                                for lam in lam_grid:
                                    oof = torch.zeros((len(sample), max_k), device=device)
                                    for itr, iva, ibtr, ibva, _ in inner_base_rows:
                                        _, rv = fit_rff_eval(ztr[itr], ibtr, ttr[itr], mtr[itr],
                                                             ztr[iva], ibva, gm, lam, D_rff, seed + 17)
                                        oof[iva] = rv
                                    nll = balanced_nll(oof, ttr, mtr, qtr)
                                    if best is None or nll < best[0]:
                                        best = (nll, gm, lam, oof)
                            inner_best = best[3]; chosen = {"gamma_mult": best[1], "lam": best[2]}
                            _, raw_va = fit_rff_eval(ztr, btr, ttr, mtr, zva, bva,
                                                     chosen["gamma_mult"], chosen["lam"], D_rff, seed + 17)
                        Tg, Tq = calibrate_from_inner(inner_best, ttr, mtr, qtr)
                        gcal = raw_va / Tg
                        qcal = raw_va / Tq.to(device)[qva].unsqueeze(1)
                        fold_dir = out_root / scenario / f"seed{seed}" / f"fold{outer}" / f"r{r}"
                        fold_dir.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(fold_dir / f"{model_name}.npz",
                            decision_index=np.asarray(va, dtype=np.int64),
                            raw=raw_va.detach().cpu().numpy(), global_cal=gcal.detach().cpu().numpy(),
                            perqtype_cal=qcal.detach().cpu().numpy(),
                            Tg=np.asarray([Tg]), Tq=Tq.numpy(), chosen=json.dumps(chosen).encode(),
                            qtype=qva.detach().cpu().numpy(), target=tva.detach().cpu().numpy(),
                            mask=mva.detach().cpu().numpy())
                        meta = {"scenario": scenario, "seed": seed, "fold": outer, "r": r, "model": model_name,
                                "n_train": len(sample), "n_val": len(va),
                                "Tbase_outer": Tbase_outer.detach().cpu().tolist(),
                                "Tg_inner": Tg, "Tq_inner": Tq.tolist(), "chosen": chosen,
                                "elapsed_seconds": time.time() - t0}
                        (fold_dir / f"{model_name}_meta.json").write_text(
                            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        print("DONE", meta, flush=True)
    print("GATE0C_GRID_DONE", flush=True)


if __name__ == "__main__":
    main()
