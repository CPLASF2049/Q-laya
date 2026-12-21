"""Case-level paired bootstrap for the Step B-1 10-seed confirmation runs.

Reads the per-case sufficient statistics produced by ``--per-case`` and reports:
  - 10-seed mean and 95% case-level bootstrap CI
  - paired QW-Lite vs baselines differences and 95% CI
  - per-seed win counts / seed SD / worst-seed improvement
  - two-sided bootstrap p-values with Holm-Bonferroni correction
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS_DEFAULT = "native,native_clamped_joint,classical_diff_joint,qcase_noent,classical_diff_matched_joint"
BASELINES_DEFAULT = "native,native_clamped_joint,classical_diff_joint,classical_diff_matched_joint"
PRIMARY_DEFAULT = "qcase_noent"
SEEDS_DEFAULT = "17,29,43,59,71,89,101,127,149,173"
METRICS = ["macro", "nll", "overall_acc", "case_exact", "case_aurc"]
LOWER_IS_BETTER = {"nll": True, "case_aurc": True}
BOOTSTRAP_SEED = 20261219


def case_auc(conf: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(-conf, kind="mergesort")
    c = correct[order].astype(np.float64)
    return float(np.mean(1.0 - np.cumsum(c) / np.arange(1, len(c) + 1)))


def qwk(conf: np.ndarray, k: int) -> float:
    if k <= 1:
        return float("nan")
    m = np.asarray(conf, dtype=np.float64)[:k, :k]
    n = m.sum()
    if n <= 0:
        return float("nan")
    idx = np.arange(k)
    w = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)
    observed = float((m * w).sum() / n)
    row = m.sum(axis=1)
    col = m.sum(axis=0)
    expected = float((row[:, None] * col[None, :] * w).sum() / (n * n))
    if expected <= 0:
        return float("nan")
    return float(1.0 - observed / expected)


def metrics_from_cases(cases: list[dict], idx: np.ndarray) -> dict[str, np.ndarray]:
    """idx: [B, n] case indices. Returns arrays of length B."""
    choice_n = np.array([c["choice_n"] for c in cases], dtype=np.float64)
    choice_ok = np.array([c["choice_correct"] for c in cases], dtype=np.float64)
    noul_n = np.array([c["noul_n"] for c in cases], dtype=np.float64)
    noul_ok = np.array([c["noul_correct"] for c in cases], dtype=np.float64)
    overall_n = np.array([c["overall_n"] for c in cases], dtype=np.float64)
    overall_ok = np.array([c["overall_correct"] for c in cases], dtype=np.float64)
    nll_sum = np.array([c["nll_sum"] for c in cases], dtype=np.float64)
    case_exact = np.array([c["case_exact"] for c in cases], dtype=np.float64)
    case_conf = np.array([c["case_conf"] for c in cases], dtype=np.float64)
    score_conf = np.array([c["score_conf"] for c in cases], dtype=np.float64)
    k = max(int(c["score_k"]) for c in cases)

    cn = choice_n[idx].sum(axis=1)
    co = choice_ok[idx].sum(axis=1)
    nn = noul_n[idx].sum(axis=1)
    no = noul_ok[idx].sum(axis=1)
    on = overall_n[idx].sum(axis=1)
    oo = overall_ok[idx].sum(axis=1)
    ns = nll_sum[idx].sum(axis=1)
    ce = case_exact[idx]
    cc = case_conf[idx]

    choice_acc = np.divide(co, cn, out=np.full_like(co, np.nan), where=cn > 0)
    noul_acc = np.divide(no, nn, out=np.full_like(no, np.nan), where=nn > 0)
    score_qwk = np.array([qwk(score_conf[i].sum(axis=0), k) for i in idx], dtype=np.float64)
    macro = (choice_acc + score_qwk + noul_acc) / 3.0
    nll = np.divide(ns, on, out=np.full_like(ns, np.nan), where=on > 0)
    overall_acc = np.divide(oo, on, out=np.full_like(oo, np.nan), where=on > 0)
    exact = ce.mean(axis=1)
    aurc = np.array([case_auc(cc[i], ce[i]) for i in range(idx.shape[0])], dtype=np.float64)
    return {
        "macro": macro, "nll": nll, "overall_acc": overall_acc,
        "case_exact": exact, "case_aurc": aurc,
    }


def load_cases(roots: list[Path], n_cases: int, seed: int, arm: str) -> list[dict] | None:
    for root in roots:
        path = root / "per_case" / f"n{n_cases}_seed{seed}_{arm}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return sorted(data["cases"], key=lambda c: c["case_index"])
    return None


def bootstrap_p(diff: np.ndarray) -> float:
    """Two-sided bootstrap p for a paired mean difference."""
    b = len(diff)
    left = (np.sum(diff <= 0) + 1) / (b + 1)
    right = (np.sum(diff >= 0) + 1) / (b + 1)
    return float(min(1.0, 2.0 * min(left, right)))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(np.asarray(pvals, dtype=np.float64), kind="mergesort")
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, float(pvals[idx]) * (m - rank))
        running = max(running, value)
        adjusted[idx] = running
    return adjusted.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, action="append", required=True,
                    help="directory containing per_case/; repeat for the matched-control run")
    ap.add_argument("--n-cases", type=int, required=True)
    ap.add_argument("--seeds", default=SEEDS_DEFAULT)
    ap.add_argument("--arms", default=ARMS_DEFAULT)
    ap.add_argument("--primary", default=PRIMARY_DEFAULT)
    ap.add_argument("--baselines", default=BASELINES_DEFAULT)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    baselines = [a.strip() for a in args.baselines.split(",") if a.strip()]
    primary = args.primary.strip()
    n = args.n_cases
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_test = None
    idx = None
    point_idx = None

    arm_results: dict[str, dict] = {}
    draws: dict[str, dict[str, np.ndarray]] = {}
    seed_metrics: dict[str, dict[str, list[float]]] = {}
    for arm in arms:
        seed_cases = []
        for seed in seeds:
            cases = load_cases(args.root, n, seed, arm)
            if cases is None:
                print(f"missing arm {arm} seed {seed}; skipping arm")
                seed_cases = []
                break
            seed_cases.append(cases)
        if not seed_cases:
            continue
        if n_test is None:
            n_test = len(seed_cases[0])
            idx = rng.integers(0, n_test, size=(args.B, n_test))
            point_idx = np.arange(n_test)[None, :]
            print(f"bootstrap unit: {n_test} test cases per seed")
        for cases in seed_cases:
            if len(cases) != n_test:
                raise ValueError(f"test-case count mismatch: {len(cases)} vs {n_test}")

        seed_points = []
        seed_draws = []
        for cases in seed_cases:
            point = metrics_from_cases(cases, point_idx)
            seed_points.append({m: float(point[m][0]) for m in METRICS})
            seed_draws.append(metrics_from_cases(cases, idx))
        mean_draw = {
            m: np.mean([d[m] for d in seed_draws], axis=0) for m in METRICS
        }
        draws[arm] = mean_draw
        seed_metrics[arm] = {
            m: [float(p[m]) for p in seed_points] for m in METRICS
        }
        arm_results[arm] = {}
        for m in METRICS:
            values = np.asarray(seed_metrics[arm][m], dtype=np.float64)
            point = float(values.mean())
            lo, hi = np.quantile(mean_draw[m], [0.025, 0.975])
            worst_idx = int(np.argmin(values)) if not LOWER_IS_BETTER.get(m, False) else int(np.argmax(values))
            arm_results[arm][m] = {
                "point": point,
                "ci_low": float(lo), "ci_high": float(hi),
                "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "seed_min": float(values.min()), "seed_max": float(values.max()),
                "worst_seed": seeds[worst_idx],
                "worst_seed_value": float(values[worst_idx]),
                "per_seed": {str(seed): float(v) for seed, v in zip(seeds, values)},
            }

    comparisons: dict[str, dict] = {}
    family_entries = []
    for base in baselines:
        if primary not in arm_results or base not in arm_results:
            continue
        name = f"{primary}-{base}"
        comparisons[name] = {}
        for m in METRICS:
            qw_values = np.asarray(seed_metrics[primary][m], dtype=np.float64)
            base_values = np.asarray(seed_metrics[base][m], dtype=np.float64)
            diff = draws[primary][m] - draws[base][m]
            raw_diff = qw_values - base_values
            improvement = -raw_diff if LOWER_IS_BETTER.get(m, False) else raw_diff
            wins = int(np.sum(improvement > 0))
            lo, hi = np.quantile(diff, [0.025, 0.975])
            p = bootstrap_p(diff)
            comparisons[name][m] = {
                "diff_point": float(raw_diff.mean()),
                "diff_ci_low": float(lo), "diff_ci_high": float(hi),
                "improvement_point": float(improvement.mean()),
                "worst_seed_improvement": float(improvement.min()),
                "seed_sd_diff": float(np.std(raw_diff, ddof=1)) if len(raw_diff) > 1 else 0.0,
                "wins": wins, "n_seeds": len(seeds),
                "win_rate": float(wins / len(seeds)),
                "raw_p": p,
                "lower_is_better": bool(LOWER_IS_BETTER.get(m, False)),
                "per_seed_diff": {str(seed): float(v) for seed, v in zip(seeds, raw_diff)},
            }
            family_entries.append((name, m))

    if family_entries:
        raw_ps = [comparisons[name][metric]["raw_p"] for name, metric in family_entries]
        adjusted = holm_adjust(raw_ps)
        for (name, metric), p_adj in zip(family_entries, adjusted):
            comparisons[name][metric]["holm_p"] = float(p_adj)
        family_size = len(family_entries)
    else:
        family_size = 0

    out = {
        "n_train_cases": n, "n_test_cases": n_test, "seeds": seeds, "B": args.B,
        "primary": primary, "family_size": family_size,
        "arms": arm_results, "comparisons": comparisons,
    }
    out_path = args.out or (args.root[0] / f"bootstrap_n{n}.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows = []
    for arm, values in arm_results.items():
        for metric, value in values.items():
            rows.append({"kind": "arm", "name": arm, "metric": metric, **value})
    for name, values in comparisons.items():
        for metric, value in values.items():
            rows.append({"kind": "paired", "name": name, "metric": metric, **value})
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["kind", "name", "metric", "point", "ci_low", "ci_high",
                      "diff_point", "diff_ci_low", "diff_ci_high", "seed_sd",
                      "seed_min", "seed_max", "worst_seed", "worst_seed_value",
                      "improvement_point", "worst_seed_improvement", "seed_sd_diff",
                      "wins", "n_seeds", "win_rate", "raw_p", "holm_p",
                      "lower_is_better", "per_seed", "per_seed_diff"]
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
