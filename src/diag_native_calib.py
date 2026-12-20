"""Sanity-check the base Native temperature and per-qtype calibration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import assign_folds, fit_temp, load_all, pad_all  # noqa: E402
from src.pqk import group_masked_softmax_ce  # noqa: E402


def stats(logits, mask):
    v = logits[mask]
    return {"mean": float(v.mean()), "std": float(v.std(unbiased=False)),
            "max_abs": float(v.abs().max())}


def nll(logits, target, mask, T):
    return float(group_masked_softmax_ce(logits / T, target, mask).item())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_all()
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    qtype = data["qtype"]
    qnames = {0: "choice", 1: "score", 2: "noul"}
    per_fold = []
    T_curve = {str(T): [] for T in (1.0, 4.0, 10.0, 15.0, 25.0)}
    T_global = []
    T_q = {q: [] for q in (0, 1, 2)}
    raw_nlls = []
    cal_nlls = []
    raw_stats = []
    for f in range(5):
        tr = np.flatnonzero(folds != f); va = np.flatnonzero(folds == f)
        ntr = nat_all[tr].to(device); nva = nat_all[va].to(device)
        ttr = tgt_all[tr].to(device); tva = tgt_all[va].to(device)
        mtr = mask_all[tr].to(device); mva = mask_all[va].to(device)
        T = fit_temp(ntr, ttr, mtr)
        T_global.append(T)
        raw_nlls.append(nll(nva, tva, mva, 1.0))
        cal_nlls.append(nll(nva, tva, mva, T))
        raw_stats.append(stats(nva, mva))
        for Tval in T_curve:
            T_curve[Tval].append(nll(nva, tva, mva, float(Tval)))
        for q in (0, 1, 2):
            qmask = qtype[tr] == q
            Tq = fit_temp(ntr[qmask], ttr[qmask], mtr[qmask])
            T_q[q].append(Tq)
        per_fold.append({"fold": f, "T_global": T, "raw_nll": raw_nlls[-1], "cal_nll": cal_nlls[-1]})
    out = {
        "T_global_mean": float(np.mean(T_global)), "T_global_min": float(np.min(T_global)),
        "T_global_max": float(np.max(T_global)),
        "raw_nll_mean": float(np.mean(raw_nlls)), "cal_nll_mean": float(np.mean(cal_nlls)),
        "raw_logit_stats_mean": {k: float(np.mean([x[k] for x in raw_stats])) for k in ("mean", "std", "max_abs")},
        "T_by_qtype_mean": {qnames[q]: float(np.mean(T_q[q])) for q in (0, 1, 2)},
        "T_by_qtype_minmax": {qnames[q]: [float(np.min(T_q[q])), float(np.max(T_q[q]))] for q in (0, 1, 2)},
        "val_nll_curve_mean": {T: float(np.mean(v)) for T, v in T_curve.items()},
        "per_fold": per_fold,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    path = ROOT / "results/gate0b/native_calib_sanity.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
