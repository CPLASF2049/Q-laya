"""P1 case bootstrap for full-dimensional linear/MLP residual controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from case_bootstrap import METRICS, SEEDS, CaseStats, ci, load_records, make_weights, write_csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/QML-laya"))
    ap.add_argument("--native-root", type=Path, default=Path("/root/QML-laya-native"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/QML-laya/results/p1"))
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    models = ["hybrid_q8", "native", "native_continued", "gate0",
              "hybrid_full_linear", "hybrid_full_mlp"]

    def run_file(model: str, seed: int):
        if model == "hybrid_q8":
            run = args.root / "results" / "q_laya_hybrid" / "hybrid_q8" / f"seed_{seed}"
            meta = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
            return run / "eval_test_records.jsonl.gz", {"temperatures": meta["temperatures"]}
        if model == "native":
            run = args.native_root / "results" / "stage_b" / "native" / f"seed_{seed}"
            meta = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
            return run / "eval_test_records.jsonl.gz", {"temperatures": meta["temperatures"]}
        if model == "native_continued":
            run = args.root / "results" / "stage_b_native_continued" / "native_continued" / f"seed_{seed}"
            meta = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
            return run / "eval_test_records.jsonl.gz", {"temperatures": meta["temperatures"]}
        if model == "gate0":
            run = args.root / "results" / "q_laya_hybrid" / "hybrid_q8" / f"seed_{seed}"
            meta = json.loads((run / "eval_test_gate0.json").read_text(encoding="utf-8"))
            return run / "eval_test_gate0_records.jsonl.gz", {"temperatures": meta["temperatures"]}
        run = args.root / "results" / "stage_b_full_controls" / model / f"seed_{seed}"
        meta = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
        return run / "eval_test_records.jsonl.gz", {"temperatures": meta["temperatures"]}

    stats = {}
    for model in models:
        for seed in SEEDS:
            path, config = run_file(model, seed)
            stats[(model, seed)] = CaseStats(load_records(path), config)
    C = next(iter(stats.values())).n_cases
    W = make_weights(C, args.B)
    pointW = np.ones((1, C))
    points = {k: v.evaluate(pointW) for k, v in stats.items()}
    draws = {k: v.evaluate(W) for k, v in stats.items()}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    mean_rows = []
    per_seed_rows = []
    for model in models:
        for metric in METRICS:
            p = float(np.mean([float(points[(model, s)][metric][0]) for s in SEEDS]))
            md = np.mean(np.stack([draws[(model, s)][metric] for s in SEEDS], axis=0), axis=0)
            pp, lo, hi = ci(md, p)
            mean_rows.append({"model": model, "metric": metric, "point_mean": pp,
                              "ci_low": lo, "ci_high": hi, "n_seeds": len(SEEDS)})
            for s in SEEDS:
                pp2, lo2, hi2 = ci(draws[(model, s)][metric], float(points[(model, s)][metric][0]))
                per_seed_rows.append({"model": model, "seed": s, "metric": metric,
                                      "point": pp2, "ci_low": lo2, "ci_high": hi2})
    write_csv(out / "p1_mean.csv", mean_rows)
    write_csv(out / "p1_per_seed.csv", per_seed_rows)

    comparisons = [
        ("hybrid_q8", "native"),
        ("hybrid_q8", "native_continued"),
        ("hybrid_q8", "gate0"),
        ("hybrid_q8", "hybrid_full_linear"),
        ("hybrid_q8", "hybrid_full_mlp"),
        ("hybrid_full_linear", "hybrid_full_mlp"),
        ("hybrid_full_linear", "native"),
        ("hybrid_full_mlp", "native"),
        ("hybrid_full_linear", "native_continued"),
        ("hybrid_full_mlp", "native_continued"),
    ]
    rows = []
    for a, b in comparisons:
        for metric in METRICS:
            p = float(np.mean([float(points[(a, s)][metric][0]) - float(points[(b, s)][metric][0]) for s in SEEDS]))
            md = np.mean(np.stack([draws[(a, s)][metric] - draws[(b, s)][metric] for s in SEEDS], axis=0), axis=0)
            pp, lo, hi = ci(md, p)
            rows.append({"comparison": f"{a}-{b}", "seed": "mean", "metric": metric,
                         "point_mean_diff": pp, "ci_low": lo, "ci_high": hi})
            for s in SEEDS:
                d = draws[(a, s)][metric] - draws[(b, s)][metric]
                pp2, lo2, hi2 = ci(d, float(points[(a, s)][metric][0]) - float(points[(b, s)][metric][0]))
                rows.append({"comparison": f"{a}-{b}", "seed": s, "metric": metric,
                             "point_mean_diff": pp2, "ci_low": lo2, "ci_high": hi2})
    write_csv(out / "p1_paired.csv", rows)
    print("P1_BOOTSTRAP_DONE", args.B, C, flush=True)


if __name__ == "__main__":
    main()
