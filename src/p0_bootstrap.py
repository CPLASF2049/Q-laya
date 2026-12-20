"""P0 case-level bootstrap: hybrid Q8 vs gate-zero vs native vs native-continued."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from case_bootstrap import (
    BOOTSTRAP_SEED,
    METRICS,
    SEEDS,
    CaseStats,
    ci,
    load_records,
    make_weights,
    write_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/QML-laya"))
    ap.add_argument("--native-root", type=Path, default=Path("/root/QML-laya-native"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/QML-laya/results/p0"))
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()

    def hybrid_dir(seed: int) -> Path:
        return args.root / "results" / "q_laya_hybrid" / "hybrid_q8" / f"seed_{seed}"

    def native_dir(seed: int) -> Path:
        return args.native_root / "results" / "stage_b" / "native" / f"seed_{seed}"

    def continued_dir(seed: int) -> Path:
        return args.root / "results" / "stage_b_native_continued" / "native_continued" / f"seed_{seed}"

    def config_and_file(model: str, seed: int):
        if model == "gate0":
            run = hybrid_dir(seed)
            meta = json.loads((run / "eval_test_gate0.json").read_text(encoding="utf-8"))
            return run / "eval_test_gate0_records.jsonl.gz", {"temperatures": meta["temperatures"]}
        if model == "native_continued":
            run = continued_dir(seed)
        elif model == "native":
            run = native_dir(seed)
        else:
            run = hybrid_dir(seed)
        meta = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
        return run / "eval_test_records.jsonl.gz", {"temperatures": meta["temperatures"]}

    models = ["hybrid_q8", "native", "native_continued", "gate0"]
    stats = {}
    for model in models:
        for seed in SEEDS:
            path, config = config_and_file(model, seed)
            stats[(model, seed)] = CaseStats(load_records(path), config)
    n_cases = next(iter(stats.values())).n_cases
    W = make_weights(n_cases, args.B)
    pointW = np.ones((1, n_cases))
    points = {}
    draws = {}
    for key, st in stats.items():
        points[key] = st.evaluate(pointW)
        draws[key] = st.evaluate(W)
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
    write_csv(out / "p0_mean.csv", mean_rows)
    write_csv(out / "p0_per_seed.csv", per_seed_rows)

    comparisons = [
        ("hybrid_q8", "gate0"), ("hybrid_q8", "native"),
        ("hybrid_q8", "native_continued"), ("native_continued", "native"),
        ("gate0", "native"), ("native_continued", "gate0"),
    ]
    paired_rows = []
    for a, b in comparisons:
        for metric in METRICS:
            p = float(np.mean([float(points[(a, s)][metric][0]) - float(points[(b, s)][metric][0]) for s in SEEDS]))
            md = np.mean(np.stack([draws[(a, s)][metric] - draws[(b, s)][metric] for s in SEEDS], axis=0), axis=0)
            pp, lo, hi = ci(md, p)
            paired_rows.append({"comparison": f"{a}-{b}", "seed": "mean", "metric": metric,
                                "point_mean_diff": pp, "ci_low": lo, "ci_high": hi})
            for s in SEEDS:
                d = draws[(a, s)][metric] - draws[(b, s)][metric]
                pp2, lo2, hi2 = ci(d, float(points[(a, s)][metric][0]) - float(points[(b, s)][metric][0]))
                paired_rows.append({"comparison": f"{a}-{b}", "seed": s, "metric": metric,
                                    "point_mean_diff": pp2, "ci_low": lo2, "ci_high": hi2})
    write_csv(out / "p0_paired.csv", paired_rows)
    print("P0_BOOTSTRAP_DONE", args.B, n_cases, flush=True)


if __name__ == "__main__":
    main()
