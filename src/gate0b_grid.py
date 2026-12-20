"""Full nested-CV Gate 0b runner (base zero-shot features, per-qtype T_base)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import (  # noqa: E402
    assign_folds, DeepSetsHead, fit_linear_lbfgs, fit_temp, fit_temp_by_qtype,
    group_masked_softmax_ce, load_all, pad_all,
)
from src.pqk import fit_nystrom_group_kernel_residual  # noqa: E402
from src.metrics import metrics_for_records  # noqa: E402

SEEDS = [17, 29, 43, 59, 71, 89, 101, 127, 149, 173]
DETERMINISTIC_FULL = {"native_tstar", "full_linear", "full_linear_nobase"}


def qtype_tensor(data, idx, device):
    return torch.as_tensor(data["qtype"][torch.as_tensor(idx, dtype=torch.long)], dtype=torch.long, device=device)


def sample_train_idx(data, outer_train, frac, seed):
    if frac >= 1.0:
        return np.asarray(outer_train, dtype=np.int64)
    case_id = data["case_id"]
    wf = data["workflow"]
    rng = np.random.default_rng(seed)
    selected = set()
    for w in sorted(set(wf[i] for i in outer_train)):
        cases = sorted({case_id[i] for i in outer_train if wf[i] == w})
        n = max(1, int(round(frac * len(cases))))
        selected.update(rng.choice(cases, size=min(n, len(cases)), replace=False).tolist())
    return np.asarray([i for i in outer_train if case_id[i] in selected], dtype=np.int64)


def inner_case_folds(data, train_idx, n_folds=3, seed=20261220):
    case_id, wf = data["case_id"], data["workflow"]
    rng = np.random.default_rng(seed)
    fold = {}
    for w in sorted(set(wf[i] for i in train_idx)):
        cases = sorted({case_id[i] for i in train_idx if wf[i] == w})
        rng.shuffle(cases)
        for j, c in enumerate(cases):
            fold[c] = j % n_folds
    return np.asarray([fold[case_id[i]] for i in train_idx], dtype=np.int64)


def fit_base_temps(nat_tr, tgt_tr, mask_tr, qtr, max_temp=100.0):
    temps = fit_temp_by_qtype(nat_tr, tgt_tr, mask_tr, qtr, max_temp=max_temp)
    return temps


def apply_base(nat, qty, temps):
    return nat / temps[qty].unsqueeze(1)


def balanced_nll(logits, tgt, mask, qty):
    z = logits.masked_fill(~mask.bool(), -1e9)
    lp = torch.log_softmax(z, dim=-1)
    terms = torch.where(mask.bool(), tgt * lp, torch.zeros_like(lp))
    per_dec = -terms.sum(-1)
    vals = [per_dec[qty == q].mean() for q in (0, 1, 2) if bool((qty == q).any())]
    return float(torch.stack(vals).mean().item())


def calibrate_from_inner(logits, tgt, mask, qty):
    # global single T and per-qtype T; both fitted on inner-CV OOF logits
    hi = math.log(100.0)
    Tg = fit_temp(logits, tgt, mask, hi=hi)
    Tq = fit_temp_by_qtype(logits, tgt, mask, qty, max_temp=100.0)
    return float(Tg), Tq.detach().cpu()


def _class_full_mlp(d):
    return nn.Sequential(
        nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
    )


def _zeros_like_base(base):
    return torch.zeros_like(base)


def train_neural(feat, base, tgt, mask, qty, *, model_kind="mlp", wd=0.0, lr=3e-3,
                 steps=300, eval_every=25, patience=3, feat_val=None, base_val=None,
                 tgt_val=None, mask_val=None, qty_val=None, seed=17):
    torch.manual_seed(seed)
    d = feat.size(-1)
    model = _class_full_mlp(d) if model_kind == "mlp" else DeepSetsHead(d)
    model = model.to(feat.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_state = None
    best_logits = None
    best_step = 0
    best_nll = float("inf")
    bad = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        if model_kind == "mlp":
            logits = base + model(feat).squeeze(-1)
        else:
            logits = base + model(feat, mask)
        loss = group_masked_softmax_ce(logits, tgt, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if feat_val is not None and step % eval_every == 0:
            with torch.no_grad():
                if model_kind == "mlp":
                    vlog = base_val + model(feat_val).squeeze(-1)
                else:
                    vlog = base_val + model(feat_val, mask_val)
            vnll = balanced_nll(vlog, tgt_val, mask_val, qty_val)
            if vnll < best_nll - 1e-4:
                best_nll = vnll
                best_step = step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_logits = vlog.detach()
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    with torch.no_grad():
        if feat_val is not None:
            if model_kind == "mlp":
                out = base_val + model(feat_val).squeeze(-1)
            else:
                out = base_val + model(feat_val, mask_val)
            if best_logits is None:
                best_logits = out
            best_step = best_step or steps
        else:
            if model_kind == "mlp":
                out = base + model(feat).squeeze(-1)
            else:
                out = base + model(feat, mask)
    return model, best_logits, best_step, best_nll


def fit_linear_eval(feat_tr, base_tr, tgt_tr, mask_tr, feat_va, base_va, lam, max_iter=50):
    w, b = fit_linear_lbfgs(feat_tr, base_tr, tgt_tr, mask_tr, lam=lam, max_iter=max_iter)
    with torch.no_grad():
        return torch.matmul(feat_tr, w) + b, torch.matmul(feat_va, w) + b, w, b


def fit_rbf_eval(feat_tr, base_tr, tgt_tr, mask_tr, feat_va, base_va, gamma_mult, lam, n_landmarks, seed):
    w, featurize = fit_nystrom_group_kernel_residual(
        feat_tr, base_tr, tgt_tr, mask_tr, gamma_mult=gamma_mult, reg_lambda=lam,
        n_landmarks=n_landmarks, seed=seed, max_iter=50, rel_eig=1e-6,
    )
    with torch.no_grad():
        raw_tr = base_tr + featurize(feat_tr) @ w
        raw_va = base_va + featurize(feat_va) @ w
    return raw_tr, raw_va, w, featurize


def records_from_oof(raw, tgt, mask, qty, decision_index):
    recs = []
    for i in decision_index:
        ki = int(mask[i].sum().item())
        recs.append((int(qty[i]), raw[i, :ki].detach().cpu().tolist(),
                     tgt[i, :ki].detach().cpu().tolist(), ki))
    return recs


def metrics_from_oof(raw, tgt, mask, qty, decision_index):
    m = metrics_for_records(records_from_oof(raw, tgt, mask, qty, decision_index), [1.0, 1.0, 1.0])
    return {"macro_primary": m["macro_primary"],
            "overall": m["overall"],
            "by_type": m["by_type"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry", "full"], default="dry")
    ap.add_argument("--out-root", default="/root/autodl-tmp/QML-laya/results/gate0b_grid")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--folds", default="")
    ap.add_argument("--rbf-gamma", default="")
    ap.add_argument("--rbf-lam", default="")
    ap.add_argument("--lin-lam", default="")
    ap.add_argument("--neural-wd", default="")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--only-models", default="")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_root = Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "dry":
        seeds = [17]; scenarios = ["full", "10"]; outer_folds = [0]
        gamma_grid = [0.3, 3.0]; rbf_lam_grid = [1e-4, 1e-2]
        lin_grid = [1e-4, 1e-2]; wd_grid = [0.0, 1e-2]
    else:
        seeds = SEEDS; scenarios = ["full", "10", "25"]; outer_folds = [0, 1, 2, 3, 4]
        gamma_grid = [0.1, 0.3, 1.0, 3.0, 10.0]
        rbf_lam_grid = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1]
        lin_grid = [1e-4, 1e-3, 1e-2]; wd_grid = [0.0, 1e-4, 1e-2]
    if args.seeds: seeds = [int(x) for x in args.seeds.split(",")]
    if args.scenarios: scenarios = args.scenarios.split(",")
    if args.folds: outer_folds = [int(x) for x in args.folds.split(",")]
    if args.rbf_gamma: gamma_grid = [float(x) for x in args.rbf_gamma.split(",")]
    if args.rbf_lam: rbf_lam_grid = [float(x) for x in args.rbf_lam.split(",")]
    if args.lin_lam: lin_grid = [float(x) for x in args.lin_grid.split(",")]
    if args.neural_wd: wd_grid = [float(x) for x in args.neural_wd.split(",")]
    only = set(args.only_models.split(",")) if args.only_models else None
    data = load_all()
    feat_all, tgt_all, mask_all, max_k = None, None, None, None
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    qtype_all = data["qtype"]
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    all_models = ["native_tstar", "full_linear", "full_linear_nobase", "rbf", "full_mlp", "deepsets"]
    models = [m for m in all_models if (only is None or m in only)]
    feat_all = feat_all.to(device); tgt_all = tgt_all.to(device); nat_all = nat_all.to(device)
    mask_all = mask_all.to(device)

    for scenario in scenarios:
        frac = {"full": 1.0, "10": 0.10, "25": 0.25}[scenario]
        for seed in seeds:
            for outer in outer_folds:
                tr_outer = np.flatnonzero(folds != outer)
                va = np.flatnonzero(folds == outer)
                sample = sample_train_idx(data, tr_outer, frac, seed)
                # outer preprocessing: fit mean/std only on sampled outer-train
                mu = feat_all[torch.as_tensor(sample, device=device)][mask_all[torch.as_tensor(sample, device=device)]].mean(0, keepdim=True)
                sd = feat_all[torch.as_tensor(sample, device=device)][mask_all[torch.as_tensor(sample, device=device)]].std(0, keepdim=True).clamp_min(1e-6)
                feat_sample = (feat_all[torch.as_tensor(sample, device=device)] - mu) / sd
                feat_val = (feat_all[torch.as_tensor(va, device=device)] - mu) / sd
                tgt_sample = tgt_all[torch.as_tensor(sample, device=device)]
                tgt_val = tgt_all[torch.as_tensor(va, device=device)]
                mask_sample = mask_all[torch.as_tensor(sample, device=device)]
                mask_val = mask_all[torch.as_tensor(va, device=device)]
                qty_sample = qtype_tensor(data, sample, device)
                qty_val = qtype_tensor(data, va, device)
                n_sample = len(sample)
                if n_sample == 0:
                    continue
                inner = inner_case_folds(data, sample, 3, seed=20261220)
                inner_splits = []
                for f in range(3):
                    itr = np.flatnonzero(inner != f); iva = np.flatnonzero(inner == f)
                    inner_splits.append((torch.as_tensor(itr, device=device), torch.as_tensor(iva, device=device)))
                # outer base temps
                temps_outer = fit_base_temps(nat_all[torch.as_tensor(sample, device=device)],
                                             tgt_sample, mask_sample, qty_sample, max_temp=100.0)
                nat_outer_val = nat_all[torch.as_tensor(va, device=device)]
                base_outer_tr = apply_base(nat_all[torch.as_tensor(sample, device=device)], qty_sample, temps_outer)
                base_outer_va = apply_base(nat_outer_val, qty_val, temps_outer)
                # collect inner base temps and bases for all three inner folds
                inner_bases = []
                inner_feat = []
                for itr, iva in inner_splits:
                    t_in = fit_base_temps(nat_all[torch.as_tensor(sample, device=device)][itr],
                                          tgt_sample[itr], mask_sample[itr], qty_sample[itr], max_temp=100.0)
                    btr = apply_base(nat_all[torch.as_tensor(sample, device=device)][itr], qty_sample[itr], t_in)
                    bva = apply_base(nat_all[torch.as_tensor(sample, device=device)][iva], qty_sample[iva], t_in)
                    inner_bases.append((itr, iva, btr, bva, t_in))
                    inner_feat.append((feat_sample[itr], feat_sample[iva]))
                print(f"RUN scenario={scenario} seed={seed} fold={outer} n_train={n_sample} n_val={len(va)} "
                      f"Tbase_outer={temps_outer.detach().cpu().tolist()}", flush=True)
                # OOF buffers for this outer fold; filled per model
                for model_name in models:
                    if scenario == "full" and seed != 17 and model_name in DETERMINISTIC_FULL:
                        continue
                    t0 = time.time()
                    # Inner OOF + hyperparameter search
                    def inner_eval_fit(fit_fn, params, collect=None):
                        ofs = []
                        for k, (itr, iva, btr, bva, _) in enumerate(inner_bases):
                            log_tr = None
                            log_va = fit_fn(k, itr, iva, btr, bva, params)
                            ofs.append(log_va)
                        # concatenate inner-val logits in inner-index order
                        order = torch.argsort(torch.cat([iva for _, iva, _, _, _ in inner_bases]))
                        # easier: create full arrays by index
                        oof = torch.zeros((n_sample, max_k), device=device)
                        for (itr, iva, _, _, _), log_va in zip(inner_bases, ofs):
                            oof[iva] = log_va
                        return oof
                    chosen = None
                    inner_oof_best = None
                    best_steps = []
                    if model_name == "native_tstar":
                        oof = torch.zeros((n_sample, max_k), device=device)
                        for itr, iva, btr, bva, _ in inner_bases:
                            oof[iva] = bva
                        inner_oof_best = oof
                        chosen = {}
                    elif model_name in ("full_linear", "full_linear_nobase"):
                        best = None
                        for lam in lin_grid:
                            oof = torch.zeros((n_sample, max_k), device=device)
                            for (itr, iva, btr, bva, _), (f_tr, f_va) in zip(inner_bases, inner_feat):
                                base_use = torch.zeros_like(btr) if model_name == "full_linear_nobase" else btr
                                base_use_va = torch.zeros_like(bva) if model_name == "full_linear_nobase" else bva
                                rtr, rva, _, _ = fit_linear_eval(f_tr, base_use, tgt_sample[itr], mask_sample[itr],
                                                                 f_va, base_use_va, lam)
                                oof[iva] = rva if model_name == "full_linear" else rva
                            # balanced NLL on final logits (base + residual); for nobase base is zero and rva is residual
                            # fit_linear_eval returns residual only
                            full_oof = oof if model_name == "full_linear_nobase" else oof
                            if model_name == "full_linear":
                                # add inner base per decision
                                tmp = torch.zeros_like(oof)
                                for itr, iva, btr, bva, _ in inner_bases:
                                    tmp[iva] = bva
                                full_oof = tmp + oof
                            nll = balanced_nll(full_oof, tgt_sample, mask_sample, qty_sample)
                            if best is None or nll < best[0]:
                                best = (nll, lam, full_oof, oof)
                        inner_oof_best = best[2]
                        chosen = {"lam": best[1]}
                    elif model_name == "rbf":
                        best = None
                        for gm in gamma_grid:
                            for lam in rbf_lam_grid:
                                oof = torch.zeros((n_sample, max_k), device=device)
                                for (itr, iva, btr, bva, _), (f_tr, f_va) in zip(inner_bases, inner_feat):
                                    nlm = min(512, f_tr[mask_sample[itr]].size(0))
                                    _, rva, _, _ = fit_rbf_eval(f_tr, btr, tgt_sample[itr], mask_sample[itr],
                                                                 f_va, bva, gm, lam, nlm, seed=seed + 17)
                                    oof[iva] = rva
                                nll = balanced_nll(oof, tgt_sample, mask_sample, qty_sample)
                                if best is None or nll < best[0]:
                                    best = (nll, gm, lam, oof)
                        inner_oof_best = best[3]; chosen = {"gamma_mult": best[1], "lam": best[2]}
                    else:  # full_mlp / deepsets
                        best = None
                        for wd in wd_grid:
                            oof = torch.zeros((n_sample, max_k), device=device)
                            bsteps = []
                            for (itr, iva, btr, bva, _), (f_tr, f_va) in zip(inner_bases, inner_feat):
                                model, vlog, bstep, vnll = train_neural(
                                    f_tr, btr, tgt_sample[itr], mask_sample[itr], qty_sample[itr],
                                    model_kind=("mlp" if model_name == "full_mlp" else "deepsets"),
                                    wd=wd, lr=3e-3, steps=args.steps, eval_every=25, patience=3,
                                    feat_val=f_va, base_val=bva, tgt_val=tgt_sample[iva],
                                    mask_val=mask_sample[iva], qty_val=qty_sample[iva], seed=seed + 17,
                                )
                                oof[iva] = vlog; bsteps.append(bstep)
                            nll = balanced_nll(oof, tgt_sample, mask_sample, qty_sample)
                            if best is None or nll < best[0]:
                                best = (nll, wd, oof, bsteps)
                        inner_oof_best = best[2]; chosen = {"wd": best[1]}; best_steps = best[3]
                    # temperature calibration from inner OOF logits
                    Tg, Tq = calibrate_from_inner(inner_oof_best, tgt_sample, mask_sample, qty_sample)
                    # final outer model
                    if model_name == "native_tstar":
                        raw_va = base_outer_va
                    elif model_name in ("full_linear", "full_linear_nobase"):
                        base_use = torch.zeros_like(base_outer_tr) if model_name == "full_linear_nobase" else base_outer_tr
                        base_use_va = torch.zeros_like(base_outer_va) if model_name == "full_linear_nobase" else base_outer_va
                        rtr, rva, _, _ = fit_linear_eval(feat_sample, base_use, tgt_sample, mask_sample,
                                                         feat_val, base_use_va, chosen["lam"])
                        raw_va = rva + (0 if model_name == "full_linear_nobase" else base_outer_va)
                    elif model_name == "rbf":
                        nlm = min(512, feat_sample[mask_sample].size(0))
                        _, rva, _, _ = fit_rbf_eval(feat_sample, base_outer_tr, tgt_sample, mask_sample,
                                                    feat_val, base_outer_va, chosen["gamma_mult"], chosen["lam"], nlm, seed=seed + 17)
                        raw_va = rva
                    else:
                        steps_final = int(np.median(best_steps)) if best_steps else args.steps
                        model, _, _, _ = train_neural(
                            feat_sample, base_outer_tr, tgt_sample, mask_sample, qty_sample,
                            model_kind=("mlp" if model_name == "full_mlp" else "deepsets"),
                            wd=chosen["wd"], lr=3e-3, steps=steps_final, eval_every=25, patience=3,
                            feat_val=None, base_val=None, tgt_val=None, mask_val=None, qty_val=None, seed=seed + 17,
                        )
                        with torch.no_grad():
                            if model_name == "full_mlp":
                                raw_va = base_outer_va + model(feat_val).squeeze(-1)
                            else:
                                raw_va = base_outer_va + model(feat_val, mask_val)
                    # apply inner-CV global and per-qtype temps to final raw outer-val logits
                    gcal = raw_va / Tg
                    qcal = raw_va / Tq.to(device)[qty_val].unsqueeze(1)
                    # Save fold arrays
                    fold_dir = out_root / scenario / f"seed{seed}" / f"fold{outer}"
                    fold_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(fold_dir / f"{model_name}.npz",
                        decision_index=np.asarray(va, dtype=np.int64),
                        raw=raw_va.detach().cpu().numpy(), global_cal=gcal.detach().cpu().numpy(),
                        perqtype_cal=qcal.detach().cpu().numpy(),
                        Tg=np.asarray([Tg]), Tq=Tq.numpy(),
                        chosen=json.dumps(chosen).encode(), elapsed=np.asarray([time.time() - t0]),
                        qtype=qty_val.detach().cpu().numpy(),
                        target=tgt_val.detach().cpu().numpy(),
                        mask=mask_val.detach().cpu().numpy())
                    meta = {"scenario": scenario, "seed": seed, "fold": outer, "model": model_name,
                            "n_train": n_sample, "n_val": len(va), "Tbase_outer": temps_outer.detach().cpu().tolist(),
                            "Tg_inner": Tg, "Tq_inner": Tq.tolist(), "chosen": chosen,
                            "steps_final": (int(np.median(best_steps)) if best_steps else None),
                            "elapsed_seconds": time.time() - t0}
                    (fold_dir / f"{model_name}.json").write_text(
                        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print("DONE", meta, flush=True)
    print("GATE0B_GRID_DONE", flush=True)


if __name__ == "__main__":
    main()
