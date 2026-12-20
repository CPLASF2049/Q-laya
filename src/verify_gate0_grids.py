"""Fast expected-file coverage check for the pre-registered Gate 0b/0c grids."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/root/autodl-tmp/QML-laya")
SEEDS = [17, 29, 43, 59, 71, 89, 101, 127, 149, 173]
SCENARIOS = ["full", "10", "25"]
G0B_MODELS = ["native_tstar", "full_linear", "full_linear_nobase", "rbf", "full_mlp", "deepsets"]
G0B_DET = {"native_tstar", "full_linear", "full_linear_nobase"}
G0C_MODELS = ["linear_raw", "linear_phi_noent", "linear_phi", "rbf_raw", "pqk_noent", "pqk", "rff_raw"]
G0C_DET = {"linear_raw", "linear_phi_noent", "linear_phi"}
RS = [8, 16, 32, 64]


def expected_g0b():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for fold in range(5):
                for model in G0B_MODELS:
                    if scenario == "full" and seed != 17 and model in G0B_DET:
                        continue
                    yield scenario, seed, fold, model


def expected_g0c():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for fold in range(5):
                for r in RS:
                    for model in G0C_MODELS:
                        if scenario == "full" and seed != 17 and model in G0C_DET:
                            continue
                        yield scenario, seed, fold, r, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true", help="also load each npz and check 1100 decisions")
    args = ap.parse_args()
    results = {}
    for gate, it, path_fn in (
        ("gate0b", expected_g0b(), lambda x: ROOT / "results/gate0b_grid" / x[0] / f"seed{x[1]}" / f"fold{x[2]}" / f"{x[3]}.npz"),
        ("gate0c", expected_g0c(), lambda x: ROOT / "results/gate0c_grid" / x[0] / f"seed{x[1]}" / f"fold{x[2]}" / f"r{x[3]}" / f"{x[4]}.npz"),
    ):
        expected = list(it)
        missing = [x for x in expected if not path_fn(x).is_file()]
        rec = {"expected": len(expected), "present": len(expected) - len(missing), "missing": len(missing),
               "missing_by_scenario": dict(Counter(x[0] for x in missing)),
               "missing_by_model": dict(Counter(x[-1] for x in missing))}
        if args.deep:
            bad = []
            import numpy as np
            for i, x in enumerate(expected):
                p = path_fn(x)
                if not p.is_file():
                    continue
                with np.load(p, allow_pickle=True) as z:
                    if len(z["decision_index"]) != 1100:
                        bad.append((x, int(len(z["decision_index"]))))
            rec["bad_decision_count"] = bad[:20]
            rec["n_bad_decision_count"] = len(bad)
        results[gate] = rec
        print(gate, json.dumps(rec, ensure_ascii=False), flush=True)
    out = ROOT / "results/gate0_coverage.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
