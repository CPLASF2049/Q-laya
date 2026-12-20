"""Per-qtype Native temperature diagnostics, including noul upper-bound check."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import assign_folds, fit_temp, load_all, pad_all  # noqa: E402
from src.pqk import group_masked_softmax_ce  # noqa: E402

NAMES = {0: "choice", 1: "score", 2: "noul"}


def fit_temp_bounds(logits, target, mask, hi=6.0):
    logits, target, mask = logits.detach(), target.detach(), mask.detach()

    def loss(logt):
        T = math.exp(float(logt))
        z = (logits / T).masked_fill(~mask.bool(), -1e9)
        lp = torch.log_softmax(z, dim=-1)
        terms = torch.where(mask.bool(), target * lp, torch.zeros_like(lp))
        return float((-terms.sum(dim=-1)).mean().item())

    res = minimize_scalar(loss, bounds=(-4.0, hi), method="bounded", options={"xatol": 1e-4})
    return math.exp(float(res.x))


def nll(logits, target, mask, T):
    return float(group_masked_softmax_ce(logits / T, target, mask).item())


def stats(logits, mask):
    v = logits[mask]
    return {"mean": float(v.mean()), "std": float(v.std(unbiased=False)), "max_abs": float(v.abs().max())}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_all(); folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    _, tgt_all, nat_all, mask_all, _ = pad_all(data)
    qtype = data["qtype"]
    out = {NAMES[q]: {"T_global": [], "T_q": [], "T_q_expanded": [], "raw_nll": [], "cal_global_nll": [],
                      "cal_q_nll": [], "stats": [], "nll_curve": {str(T): [] for T in (1, 4, 10, 15, 25, 54.6, 100, 200, 400)}} for q in (0, 1, 2)}
    for f in range(5):
        tr = np.flatnonzero(folds != f); va = np.flatnonzero(folds == f)
        ntr = nat_all[tr].to(device); nva = nat_all[va].to(device)
        ttr = tgt_all[tr].to(device); tva = tgt_all[va].to(device)
        mtr = mask_all[tr].to(device); mva = mask_all[va].to(device)
        T_global = fit_temp(ntr, ttr, mtr)
        for q in (0, 1, 2):
            trq = torch.as_tensor(qtype[tr] == q, device=device)
            vaq = torch.as_tensor(qtype[va] == q, device=device)
            Tq = fit_temp(ntr[trq], ttr[trq], mtr[trq])
            Tq_exp = fit_temp_bounds(ntr[trq], ttr[trq], mtr[trq], hi=6.0)
            nq = nva[vaq]; tq = tva[vaq]; mq = mva[vaq]
            d = out[NAMES[q]]
            d["T_global"].append(T_global); d["T_q"].append(Tq); d["T_q_expanded"].append(Tq_exp)
            d["raw_nll"].append(nll(nq, tq, mq, 1.0))
            d["cal_global_nll"].append(nll(nq, tq, mq, T_global))
            d["cal_q_nll"].append(nll(nq, tq, mq, Tq))
            d["stats"].append(stats(nq, mq))
            for T in d["nll_curve"]:
                d["nll_curve"][T].append(nll(nq, tq, mq, float(T)))
    for q, d in out.items():
        d["T_global_mean"] = float(np.mean(d["T_global"]))
        d["T_q_mean"] = float(np.mean(d["T_q"]))
        d["T_q_expanded_mean"] = float(np.mean(d["T_q_expanded"]))
        d["raw_nll_mean"] = float(np.mean(d["raw_nll"]))
        d["cal_global_nll_mean"] = float(np.mean(d["cal_global_nll"]))
        d["cal_q_nll_mean"] = float(np.mean(d["cal_q_nll"]))
        d["stats_mean"] = {k: float(np.mean([x[k] for x in d["stats"]])) for k in ("mean", "std", "max_abs")}
        d["nll_curve_mean"] = {T: float(np.mean(v)) for T, v in d["nll_curve"].items()}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    path = ROOT / "results/gate0b/native_pertype_calib.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
