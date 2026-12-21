"""Step A-2 calibration pilot (q_casev2.4 section 2.2.3).

Zero retraining. Re-runs the 4-epoch Native Step A-2 OOF arms and saves their
joint distributions, then fits per-qtype temperatures on calib and evaluates
dev.  No old 400-case test is touched.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from step_a_respmi import (  # noqa: E402
    build_case_tensors, compute_train_gold_pmi, compute_fold_residual_energy,
    fit_fold_model, forward_crf_tensor, joint_to_marginals, load_jsonl,
    precompute_mixer_eig, compute_entropy_norm, predict_fold_model,
)
from metrics import metrics_for_records  # noqa: E402


def run_oof(logits, targets, mask, qtypes, E_marg, wfs, gold_pmi_by_wf, ks_by_wf,
            obj_type="marg_nll", steps=80, lr=0.05, n_folds=5):
    B = logits.shape[0]
    evals, evecs = precompute_mixer_eig(mask, qtypes)
    h_norm = compute_entropy_norm(logits, mask)
    wf_idxs = {}
    for i, wf in enumerate(wfs):
        wf_idxs.setdefault(wf, []).append(i)
    fold_id = np.zeros(B, dtype=int)
    for wf, idxs in wf_idxs.items():
        for r, i in enumerate(idxs):
            fold_id[i] = r % n_folds
    jp_base = forward_crf_tensor(logits, mask, E_marg, torch.tensor(0.0, device=logits.device))
    arms = [
        ("CRF_ResPMI", "crf"),
        ("QCase_L1_ResPMI", "q_l1"),
        ("QCase_NoEnt", "q_noent_soft"),
    ]
    oof = {name: torch.zeros_like(jp_base) for name, _ in arms}
    for f in range(n_folds):
        tr_list = [i for i in range(B) if fold_id[i] != f]
        va_list = [i for i in range(B) if fold_id[i] == f]
        tr = torch.tensor(tr_list, device=logits.device)
        va = torch.tensor(va_list, device=logits.device)
        E_res, _ = compute_fold_residual_energy(
            logits, mask, wfs, tr_list, gold_pmi_by_wf, ks_by_wf)
        for name, mode in arms:
            best_p = fit_fold_model(
                mode, logits[tr], targets[tr], mask[tr], qtypes[tr],
                evals[tr], evecs[tr], h_norm[tr], E_res[tr],
                obj_type=obj_type, steps=steps, lr=lr)
            oof[name][va] = predict_fold_model(
                mode, best_p, logits[va], mask[va], qtypes[va],
                evals[va], evecs[va], h_norm[va], E_res[va])
    return {"Base": jp_base, **oof}


def log_marginals(jp, mask):
    marg = joint_to_marginals(jp, mask)
    return torch.log(marg.clamp_min(1e-12)).masked_fill(~mask, -1e9)


def map_preds(jp):
    B = jp.shape[0]
    conf, idx = jp.reshape(B, -1).max(dim=-1)
    preds = torch.zeros((B, 5), dtype=torch.long, device=jp.device)
    for m in range(4, -1, -1):
        preds[:, m] = idx % 5
        idx = idx // 5
    return preds, conf


def case_auc(conf, correct):
    order = np.argsort(-conf, kind="mergesort")
    c = correct[order].astype(np.float64)
    return float(np.mean(1.0 - np.cumsum(c) / np.arange(1, len(c) + 1)))


def case_metrics(jp, targets, mask, qtypes):
    preds, conf = map_preds(jp)
    gold = targets.argmax(dim=-1)
    corr = (preds == gold).float()
    exact = (corr.sum(dim=1) == 5).float()
    return float(exact.mean()), float(case_auc(conf.cpu().numpy(), exact.cpu().numpy()))


def fit_temps(logits, targets, mask, qtypes, steps=60, lr=0.05):
    log_T = torch.zeros(3, device=logits.device, requires_grad=True)
    opt = torch.optim.Adam([log_T], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        T = torch.exp(log_T.clamp(-1.5, 1.5))[qtypes].unsqueeze(-1)
        scaled = (logits / T).masked_fill(~mask, -1e9)
        lp = torch.log_softmax(scaled, dim=-1)
        loss = torch.where(mask, -targets * lp, torch.zeros_like(targets)).sum(dim=-1).mean()
        loss.backward()
        opt.step()
    return torch.exp(log_T.detach().clamp(-1.5, 1.5))


def bias(logits, targets, mask, qtypes, temps):
    T = temps[qtypes].unsqueeze(-1)
    p = torch.softmax((logits / T).masked_fill(~mask, -1e9), dim=-1)
    conf = p.max(dim=-1).values
    hit = (p.argmax(dim=-1) == targets.argmax(dim=-1)).float()
    return float((conf - hit).mean())


def make_records(logits, targets, mask, qtypes):
    recs = []
    for b in range(logits.shape[0]):
        for m in range(5):
            k = int(mask[b, m].sum())
            recs.append((int(qtypes[b, m]), logits[b, m, :k].cpu().numpy(),
                         targets[b, m, :k].cpu().numpy(), k))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--calib-jsonl", required=True)
    ap.add_argument("--records-glob", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--max-seeds", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    gold_pmi_by_wf, gold_ejoint_by_wf, ks_by_wf = compute_train_gold_pmi(load_jsonl(args.train_jsonl))
    meta = load_jsonl(args.dev_jsonl) + load_jsonl(args.calib_jsonl)
    paths = sorted(glob.glob(args.records_glob))
    if args.max_seeds:
        paths = paths[:args.max_seeds]
    arms = ["Base", "CRF_ResPMI", "QCase_L1_ResPMI", "QCase_NoEnt"]
    rows = {a: [] for a in arms}
    for p in paths:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        recs = list(obj["dev_records"]) + list(obj["calib_records"])
        logits, targets, mask, qtypes, E_marg, wfs = build_case_tensors(
            recs, meta, gold_ejoint_by_wf, device)
        jp_by_arm = run_oof(logits, targets, mask, qtypes, E_marg, wfs,
                            gold_pmi_by_wf, ks_by_wf, steps=args.steps, lr=args.lr)
        for arm in arms:
            jp = jp_by_arm[arm]
            # dev = first 100 cases, calib = last 100, both OOF
            for split_name, sl in [("dev", slice(0, 100)), ("calib", slice(100, 200))]:
                lg = log_marginals(jp[sl], mask[sl])
                tgt = targets[sl]
                msk = mask[sl]
                qt = qtypes[sl]
                if split_name == "calib":
                    if arm not in rows:
                        pass
                    rows[arm].append((sl.start, lg.detach(), tgt.detach(), msk.detach(), qt.detach()))
            # Evaluate dev with temps fit on calib.
            cal = rows[arm][-1]
            _, cal_lg, cal_tgt, cal_mask, cal_qt = cal
            T = fit_temps(cal_lg, cal_tgt, cal_mask, cal_qt)
            lg_dev = log_marginals(jp[:100], mask[:100])
            tgt_dev, mask_dev, qt_dev = targets[:100], mask[:100], qtypes[:100]
            rec_raw = make_records(lg_dev, tgt_dev, mask_dev, qt_dev)
            rec_cal = make_records((lg_dev / T[qt_dev].unsqueeze(-1)), tgt_dev, mask_dev, qt_dev)
            raw = metrics_for_records(rec_raw, [1.0, 1.0, 1.0])
            cal_m = metrics_for_records(rec_cal, [1.0, 1.0, 1.0])
            cem, aurc = case_metrics(jp[:100], tgt_dev, mask_dev, qt_dev)
            rows[arm].append({
                "seed": p, "temps": T.detach().cpu().tolist(),
                "raw": raw, "cal": cal_m, "case_exact": cem, "case_aurc": aurc,
                "bias_raw": bias(lg_dev, tgt_dev, mask_dev, qt_dev, torch.ones(3, device=device)),
                "bias_cal": bias(lg_dev, tgt_dev, mask_dev, qt_dev, T),
            })
    print("CALIB_PILOT_DONE")
    for arm in arms:
        vals = [r for r in rows[arm] if isinstance(r, dict)]
        print("\n===", arm, "n", len(vals))
        for key in ["bias_raw", "bias_cal", "case_exact", "case_aurc"]:
            print(key, round(float(np.mean([r[key] for r in vals])), 6))
        for split in ["raw", "cal"]:
            for metric in ["macro_primary", "overall"]:
                if metric == "macro_primary":
                    print(split, "macro", round(float(np.mean([r[split]["macro_primary"] for r in vals])), 6))
                else:
                    print(split, "acc", round(float(np.mean([r[split]["overall"]["accuracy"] for r in vals])), 6))
                    print(split, "nll", round(float(np.mean([r[split]["overall"]["nll"] for r in vals])), 6))
                    print(split, "ece", round(float(np.mean([r[split]["overall"]["ece"] for r in vals])), 6))


if __name__ == "__main__":
    main()
