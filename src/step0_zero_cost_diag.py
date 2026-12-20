"""Step 0 zero-retraining diagnostics for P0/P1 control records."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
SEEDS = [
    17, 29, 43, 59, 71, 89, 101, 127, 149, 173, 191, 211, 233, 257, 281, 307,
    331, 359, 389, 419, 449, 479, 509, 541, 577, 613, 653, 691, 733, 773,
]
MODELS = {
    "native_continued": ROOT / "results/stage_b_native_continued/native_continued",
    "hybrid_linear": ROOT / "results/stage_b_controls/hybrid_linear",
    "hybrid_mlp": ROOT / "results/stage_b_controls/hybrid_mlp",
    "hybrid_full_linear": ROOT / "results/stage_b_full_controls/hybrid_full_linear",
    "hybrid_full_mlp": ROOT / "results/stage_b_full_controls/hybrid_full_mlp",
    "hybrid_q8": ROOT / "results/q_laya_hybrid/hybrid_q8",
}


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def read_json(path):
    for p in (path / "eval_test.json", path / "summary.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def load_records(run_dir):
    path = run_dir / "eval_test_records.jsonl.gz"
    if not path.exists():
        return None
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def metrics_for_rows(rows, temps):
    vals = {"nll": [], "brier_soft": [], "logit_std": [], "correct": []}
    by_type = {str(t): {"nll": [], "brier_soft": [], "logit_std": [], "correct": []}
               for t in (0, 1, 2)}
    for r in rows:
        logits = np.asarray(r["logits"], dtype=np.float64)
        target = np.asarray(r["target"], dtype=np.float64)
        qtype = int(r["qtype"])
        p = softmax(logits / float(temps[qtype]))
        nll = -float(np.sum(target * np.log(np.clip(p, 1e-12, 1.0))))
        brier = float(np.sum((p - target) ** 2))
        lstd = float(np.std(logits))
        correct = float(int(np.argmax(logits)) == int(r["gold"]))
        for dst in (vals, by_type[str(qtype)]):
            dst["nll"].append(nll)
            dst["brier_soft"].append(brier)
            dst["logit_std"].append(lstd)
            dst["correct"].append(correct)
    def agg(d):
        return {k: float(np.mean(v)) if v else None for k, v in d.items()}
    return agg(vals), {k: agg(v) for k, v in by_type.items()}


def metrics_for_tuples(records, temps):
    rows = []
    for qtype, logits, target, k in records:
        k = int(k)
        t = np.asarray(target[:k], dtype=np.float64)
        l = np.asarray(logits[:k], dtype=np.float64)
        rows.append({
            "qtype": int(qtype),
            "logits": l.tolist(),
            "target": t.tolist(),
            "gold": int(np.argmax(t)),
            "k": k,
        })
    return metrics_for_rows(rows, temps)


def load_dev_calib(run_dir):
    path = run_dir / "records.pt"
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def corr(xs, ys):
    if len(xs) < 2:
        return None
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def main():
    per_seed = {}
    predictions = {}
    temps_by_model = {}
    missing = []
    for model, base in MODELS.items():
        per_seed[model] = []
        for seed in SEEDS:
            run = base / f"seed_{seed}"
            rows = load_records(run)
            if rows is None:
                missing.append(f"{model}:{seed}:records")
                continue
            meta = read_json(run)
            temps = meta.get("temperatures") or [1.0, 1.0, 1.0]
            raw, raw_t = metrics_for_rows(rows, [1.0, 1.0, 1.0])
            cal, cal_t = metrics_for_rows(rows, temps)
            per_seed[model].append({
                "seed": seed, "n": len(rows), "temperatures": temps,
                "raw": raw, "calibrated": cal,
                "raw_by_type": raw_t, "calibrated_by_type": cal_t,
            })
            pt = load_dev_calib(run)
            if pt is not None:
                for split_name in ("dev", "calib"):
                    key = f"{split_name}_records"
                    if key not in pt:
                        continue
                    raw_s, raw_st = metrics_for_tuples(pt[key], [1.0, 1.0, 1.0])
                    cal_s, cal_st = metrics_for_tuples(pt[key], temps)
                    per_seed[model][-1].setdefault(split_name, {})
                    per_seed[model][-1][split_name] = {
                        "raw": raw_s,
                        "calibrated": cal_s,
                        "raw_by_type": raw_st,
                        "calibrated_by_type": cal_st,
                    }
            temps_by_model.setdefault(model, []).append(temps)
            predictions[(model, seed)] = {
                int(r["record_index"]): int(r["pred"])
                for r in rows
            }
    out = {
        "models": list(MODELS),
        "seeds": SEEDS,
        "missing": missing,
        "per_model": {},
        "flip_overlap": {},
        "seed_difference_correlations": {},
    }
    for model, rows in per_seed.items():
        if not rows:
            continue
        out["per_model"][model] = {
            "n_seeds": len(rows),
            "mean_temperatures": [float(x) for x in np.mean([r["temperatures"] for r in rows], axis=0)],
            "raw": {k: float(np.mean([r["raw"][k] for r in rows]))
                    for k in ("nll", "brier_soft", "logit_std", "correct")},
            "calibrated": {k: float(np.mean([r["calibrated"][k] for r in rows]))
                           for k in ("nll", "brier_soft", "logit_std", "correct")},
            "raw_by_type": {t: {k: float(np.mean([r["raw_by_type"][t][k] for r in rows]))
                                for k in ("nll", "brier_soft", "logit_std", "correct")}
                            for t in ("0", "1", "2")},
            "calibrated_by_type": {t: {k: float(np.mean([r["calibrated_by_type"][t][k] for r in rows]))
                                       for k in ("nll", "brier_soft", "logit_std", "correct")}
                                   for t in ("0", "1", "2")},
        }
        for split_name in ("dev", "calib"):
            present = [r[split_name] for r in rows if split_name in r]
            if not present:
                continue
            out["per_model"][model][split_name] = {
                "n_seeds": len(present),
                "raw": {k: float(np.mean([r["raw"][k] for r in present]))
                        for k in ("nll", "brier_soft", "logit_std", "correct")},
                "calibrated": {k: float(np.mean([r["calibrated"][k] for r in present]))
                               for k in ("nll", "brier_soft", "logit_std", "correct")},
                "raw_by_type": {t: {k: float(np.mean([r["raw_by_type"][t][k] for r in present]))
                                    for k in ("nll", "brier_soft", "logit_std", "correct")}
                                for t in ("0", "1", "2")},
                "calibrated_by_type": {t: {k: float(np.mean([r["calibrated_by_type"][t][k] for r in present]))
                                           for k in ("nll", "brier_soft", "logit_std", "correct")}
                                       for t in ("0", "1", "2")},
            }
    # Prediction flip overlap between the residual controls and Native-continued.
    native = "native_continued"
    for other in ("hybrid_linear", "hybrid_full_linear", "hybrid_mlp", "hybrid_full_mlp", "hybrid_q8"):
        overlaps = []
        for seed in SEEDS:
            a = predictions.get((native, seed))
            b = predictions.get((other, seed))
            if not a or not b:
                continue
            common = sorted(set(a) & set(b))
            flips_a = {i for i in common if a[i] != b[i]}  # native vs other
            if other == "hybrid_full_linear":
                base = predictions.get(("hybrid_linear", seed))
            else:
                base = None
            if base:
                flips_lin = {i for i in common if a[i] != base[i]}
                inter = len(flips_lin & flips_a)
                union = len(flips_lin | flips_a)
                overlaps.append({
                    "seed": seed,
                    "flips_linear": len(flips_lin),
                    "flips_full_linear": len(flips_a),
                    "intersection": inter,
                    "linear_also_full": inter / len(flips_lin) if flips_lin else None,
                    "jaccard": inter / union if union else None,
                })
        if overlaps:
            jac = [o["jaccard"] for o in overlaps if o["jaccard"] is not None]
            rec = [o["linear_also_full"] for o in overlaps if o["linear_also_full"] is not None]
            out["flip_overlap"][f"{other}_vs_native"] = {
                "n_seeds": len(overlaps),
                "mean_jaccard": float(np.mean(jac)) if jac else None,
                "mean_linear_also_full": float(np.mean(rec)) if rec else None,
                "per_seed": overlaps,
            }
    # Correlations of per-seed metric differences.
    if "hybrid_linear" in per_seed and "hybrid_full_linear" in per_seed:
        for metric, calibrate in (("nll", False), ("brier_soft", False), ("correct", False),
                                  ("nll", True), ("brier_soft", True)):
            key = "calibrated" if calibrate else "raw"
            # Align seeds by seed value.
            a = {r["seed"]: r[key][metric] for r in per_seed["hybrid_linear"]}
            b = {r["seed"]: r[key][metric] for r in per_seed["hybrid_full_linear"]}
            n = {r["seed"]: r[key][metric] for r in per_seed.get("native_continued", [])}
            common = sorted(set(a) & set(b) & set(n))
            if len(common) >= 2:
                name = f"{'cal_' if calibrate else 'raw_'}{metric}"
                out["seed_difference_correlations"][name] = {
                    "linear_minus_native_vs_full_linear_minus_native": corr(
                        [a[s] - n[s] for s in common],
                        [b[s] - n[s] for s in common],
                    ),
                    "n_seeds": len(common),
                }
    out_dir = ROOT / "results" / "p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "step0_zero_cost_diag.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", path)
    for model, d in out["per_model"].items():
        print(model, "raw_nll", d["raw"]["nll"], "cal_nll", d["calibrated"]["nll"],
              "raw_brier", d["raw"]["brier_soft"], "cal_brier", d["calibrated"]["brier_soft"],
              "logit_std", d["raw"]["logit_std"])
    print("flip_overlap", {k: {kk: vv for kk, vv in v.items() if kk != "per_seed"}
                           for k, v in out["flip_overlap"].items()})
    print("seed_diff_corr", out["seed_difference_correlations"])


if __name__ == "__main__":
    main()
