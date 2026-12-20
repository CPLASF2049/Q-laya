"""Post-fix raw/calibrated NLL and logit diagnostics for DeepSets and Linear(Phi)."""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/QML-laya")
sys.path.insert(0, str(ROOT))
from src.metrics import metrics_for_records  # noqa: E402


def load_oof(path):
    grouped = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            grouped[(r.get("r"), r["model"])].append(r)
    return grouped


def nll_masked(logits, target):
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    m = np.isfinite(t) & (np.asarray(target) != 0)  # not used for mask
    # all stored arrays are already truncated to k; softmax over k only
    z = z - z.max()
    p = np.exp(z) / np.exp(z).sum()
    return float(-np.sum(t * np.log(np.clip(p, 1e-12, 1.0))))


def stats(rows, key):
    vals = []
    per_std = []
    for r in rows:
        z = np.asarray(r[key], dtype=np.float64)
        vals.extend(z.tolist())
        per_std.append(float(np.std(z)))
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
            "mean_decision_std": float(np.mean(per_std)),
            "max_abs": float(np.max(np.abs(vals)))}


def summarize(rows, name):
    raw = [nll_masked(r["logits_raw"], r["target"]) for r in rows]
    cal = [nll_masked(r["logits_cal"] if "logits_cal" in r else r["logits"], r["target"]) for r in rows]
    recs = [(r["qtype"], r["logits_cal"] if "logits_cal" in r else r["logits"], r["target"], r["k"]) for r in rows]
    m = metrics_for_records(recs, [1.0, 1.0, 1.0])
    print(name, "n", len(rows),
          "raw_nll", round(float(np.mean(raw)), 6),
          "cal_nll", round(float(np.mean(cal)), 6),
          "raw_by_type", {t: round(float(np.mean([nll_masked(r["logits_raw"], r["target"]) for r in rows if r["qtype"] == qt])), 6) for qt, t in ((0, "choice"), (1, "score"), (2, "noul"))},
          "cal_by_type", {t: round(m["by_type"][t]["nll"], 6) for t in ("choice", "score", "noul")},
          "raw_stats", stats(rows, "logits_raw"),
          "cal_stats", stats(rows, "logits_cal" if "logits_cal" in rows[0] else "logits"))


def main():
    gb = load_oof(ROOT / "results/gate0b/gate0b_oof.jsonl.gz")
    # keyed by (r, model) where r is absent for gate0b
    for (_, name), rows in sorted(gb.items()):
        if name in ("deepsets", "full_mlp", "full_linear", "native_tstar", "rbf"):
            summarize(rows, "G0B " + name)
    gc = load_oof(ROOT / "results/gate0c/gate0c_oof.jsonl.gz")
    for (r, name), rows in sorted(gc.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if name == "linear_phi" and r == 64:
            summarize(rows, "G0C r64_linear_phi")
        if name in ("rbf_raw", "rff_raw") and r == 64:
            summarize(rows, f"G0C r64_{name}")

    # metrics mean T from updated metrics files
    for path in (ROOT / "results/gate0b/gate0b_metrics.json", ROOT / "results/gate0c/gate0c_metrics.json"):
        if path.exists():
            print("METRICS_FILE", path)
            print(path.read_text(encoding="utf-8")[:1000])


if __name__ == "__main__":
    main()
