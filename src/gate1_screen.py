"""Gate 1 screening entry: case-level paired bootstrap for PE-QSet vs controls.

Expected OOF layout (written by gate0a_b_train.py):
  <root>/<head>/seed{seed}/fold{fold}/oof.npz
Each npz is expected to contain decision_index, cal/raw, target, mask, qtype.
The screening entry compares two heads on exactly the same decisions and writes
per-seed metrics, paired case-bootstrap 95% CIs, and the preregistered Go check
(CI lower > 0 on >=1 primary metric plus same-direction across all seeds).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import load_all  # noqa: E402
from src.gate0_bootstrap import case_stats, metrics_from_stats, avg_stats  # noqa: E402


HIGHER_BETTER = {"macro_primary", "choice_accuracy", "score_qwk", "noul_accuracy", "overall_accuracy"}
LOWER_BETTER = {"overall_nll", "overall_brier_soft", "score_rps", "nll_choice", "nll_score", "nll_noul"}
PRIMARY = ["macro_primary", "choice_accuracy", "score_qwk", "noul_accuracy",
           "overall_nll", "overall_brier_soft", "score_rps"]


def discover_head(root: Path, head: str, variant: str):
    runs = defaultdict(list)
    for p in sorted((root / head).glob("seed*/fold*/oof.npz")):
        seed = int(p.parts[-3].replace("seed", ""))
        fold = int(p.parts[-2].replace("fold", ""))
        d = np.load(p, allow_pickle=True)
        runs[seed].append({k: d[k] for k in d.files})
    return runs


def combine_folds(folds, variant):
    idx = np.concatenate([a["decision_index"] for a in folds])
    raw = np.concatenate([a[variant] for a in folds], axis=0)
    tgt = np.concatenate([a["target"] for a in folds], axis=0)
    mask = np.concatenate([a["mask"] for a in folds], axis=0)
    qty = np.concatenate([a["qtype"] for a in folds], axis=0)
    order = np.argsort(idx)
    return idx[order], raw[order], tgt[order], mask[order], qty[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results/gate0a_b"))
    ap.add_argument("--candidate", default="peqset")
    ap.add_argument("--baseline", default="deepsets")
    ap.add_argument("--variant", choices=["raw", "cal"], default="cal")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.root)
    data = load_all()
    decision_cases = list(data["case_id"])
    cases = sorted(set(decision_cases))
    case_lookup = {c: i for i, c in enumerate(cases)}
    decision_case = np.asarray([case_lookup[c] for c in decision_cases], dtype=np.int64)
    n_cases = len(cases)
    K = int(data["k"].max())
    rng = np.random.default_rng(args.seed)
    W = np.zeros((args.boot, n_cases), dtype=np.float32)
    for b in range(args.boot):
        idx = rng.integers(0, n_cases, size=n_cases)
        W[b] = np.bincount(idx, minlength=n_cases)
    heads = {}
    for head in (args.candidate, args.baseline):
        runs = discover_head(root, head, args.variant)
        per_seed = {}
        for seed, folds in sorted(runs.items()):
            if len(folds) != 5:
                print("SKIP incomplete", head, seed, len(folds), flush=True)
                continue
            idx, raw, tgt, mask, qty = combine_folds(folds, args.variant)
            if len(idx) != len(decision_case):
                print("SKIP incomplete-decisions", head, seed, len(idx), flush=True)
                continue
            st = case_stats(idx, raw, tgt, mask, qty, decision_case, n_cases, K)
            per_seed[seed] = st
        if not per_seed:
            raise RuntimeError(f"no complete 5-fold seeds for head={head}")
        avg = avg_stats(list(per_seed.values()))
        boot = metrics_from_stats(avg, W)
        heads[head] = {"per_seed": per_seed, "avg": avg, "boot": boot}
        print(head, "seeds", sorted(per_seed), "n_decisions", len(decision_case), flush=True)
    common = sorted(set(heads[args.candidate]["per_seed"]) & set(heads[args.baseline]["per_seed"]))
    cand, base = heads[args.candidate], heads[args.baseline]
    # Paired differences on the common seeds.
    seed_diffs = defaultdict(list)
    for seed in common:
        mc = metrics_from_stats(cand["per_seed"][seed], W[:1])
        mb = metrics_from_stats(base["per_seed"][seed], W[:1])
        for k in PRIMARY:
            seed_diffs[k].append(float(mc[k][0] - mb[k][0]))
    diffs = {k: cand["boot"][k] - base["boot"][k] for k in cand["boot"]}
    ci = {k: [float(np.percentile(diffs[k], 2.5)), float(np.percentile(diffs[k], 97.5))] for k in diffs}
    point = {k: float(cand["boot"][k].mean() - base["boot"][k].mean()) for k in diffs}
    go = {}
    for k in PRIMARY:
        if k in HIGHER_BETTER:
            direction = 1.0
        elif k in LOWER_BETTER:
            direction = -1.0
        else:
            continue
        improvement = direction * np.asarray(seed_diffs[k])
        consistent = bool(len(improvement) > 0 and np.all(improvement > 0))
        imp_lo, imp_hi = sorted([direction * ci[k][0], direction * ci[k][1]])
        go[k] = {"point_improvement": float(direction * point[k]),
                 "ci95_improvement": [float(imp_lo), float(imp_hi)],
                 "seed_consistent": consistent,
                 "n_seeds": len(improvement),
                 "ci_lower_gt_zero": bool(imp_lo > 0)}
    go_ok = any(v["ci_lower_gt_zero"] and v["seed_consistent"] for v in go.values()) and len(common) >= 10
    out = {"candidate": args.candidate, "baseline": args.baseline, "variant": args.variant,
           "common_seeds": common, "n_cases": n_cases,
           "models": {h: {"point": {k: float(np.asarray(v).reshape(-1)[0])
                                    for k, v in metrics_from_stats(heads[h]["avg"], W[:1]).items()},
                            "ci": {k: [float(np.percentile(heads[h]["boot"][k], 2.5)),
                                       float(np.percentile(heads[h]["boot"][k], 97.5))] for k in heads[h]["boot"]}}
                      for h in heads},
           "paired_diff": {k: {"point": point[k], "ci95": ci[k]} for k in diffs},
           "go_metrics": go, "go": go_ok}
    path = Path(args.out) if args.out else ROOT / f"results/gate1_screen_{args.candidate}_vs_{args.baseline}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", path, "GO", go_ok, flush=True)


if __name__ == "__main__":
    main()
