"""Aggregate Stage-B dev summaries into per-model means and paired seed checks."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "stage_b"


def load_rows():
    rows = []
    for path in sorted(BASE.glob("*/seed_*/summary.json")):
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print("WARN", path, exc)
            continue
        by = s.get("dev_calibrated", {}).get("by_type", {})
        rows.append({
            "model": s["model"], "seed": int(s["seed"]),
            "macro": s["dev_calibrated"].get("macro_primary"),
            "choice": by.get("choice", {}).get("accuracy"),
            "score_qwk": by.get("score", {}).get("qwk"),
            "score_mae": by.get("score", {}).get("mae"),
            "noul": by.get("noul", {}).get("accuracy"),
            "ece": statistics.mean([by.get(k, {}).get("ece") or 0.0 for k in ("choice", "score", "noul")]),
            "train_seconds": s.get("train_seconds"),
            "temperatures": s.get("temperatures"),
        })
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(statistics.mean(xs)) if xs else None


def sign_test(wins: int, losses: int) -> float | None:
    n = wins + losses
    if n == 0:
        return None
    # exact two-sided sign test, ties excluded
    tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    rows = load_rows()
    models = sorted({r["model"] for r in rows})
    summary = {"by_model": {}, "paired_by_seed": []}
    print("model n macro choice score_qwk noul ece")
    for m in models:
        sub = [r for r in rows if r["model"] == m]
        summary["by_model"][m] = {
            "n": len(sub),
            "macro": mean(r["macro"] for r in sub),
            "choice": mean(r["choice"] for r in sub),
            "score_qwk": mean(r["score_qwk"] for r in sub),
            "score_mae": mean(r["score_mae"] for r in sub),
            "noul": mean(r["noul"] for r in sub),
            "ece": mean(r["ece"] for r in sub),
            "train_seconds": mean(r["train_seconds"] for r in sub),
        }
        print(m, len(sub),
              *[round(summary["by_model"][m][k], 4) if summary["by_model"][m][k] is not None else None
                for k in ("macro", "choice", "score_qwk", "noul", "ece")])

    # Same-seed comparisons only.
    by = {}
    for r in rows:
        by.setdefault(r["seed"], {})[r["model"]] = r
    pair_stats = {}
    for a, b in (("vqc_q8", "mlp_q8"), ("vqc_q8", "native"), ("mlp_q8", "native")):
        diffs, wins, losses, ties = [], 0, 0, 0
        for seed in sorted(by):
            d = by[seed]
            if a not in d or b not in d:
                continue
            va, vb = d[a]["macro"], d[b]["macro"]
            if va is None or vb is None:
                continue
            diffs.append(va - vb)
            if va > vb:
                wins += 1
            elif va < vb:
                losses += 1
            else:
                ties += 1
        pair_stats[f"{a}_minus_{b}"] = {
            "n": len(diffs),
            "mean": mean(diffs),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "sign_test_p": sign_test(wins, losses),
        }
    summary["paired"] = pair_stats
    for seed in sorted(by):
        d = by[seed]
        entry = {"seed": seed, "models": sorted(d)}
        for a, b in (("vqc_q8", "mlp_q8"), ("vqc_q8", "native"), ("mlp_q8", "native")):
            if a in d and b in d and d[a]["macro"] is not None and d[b]["macro"] is not None:
                entry[f"{a}_minus_{b}"] = round(d[a]["macro"] - d[b]["macro"], 6)
        summary["paired_by_seed"].append(entry)
    print("PAIRED", json.dumps(pair_stats, ensure_ascii=False, indent=2))
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print("WROTE", BASE / "summary.json")


if __name__ == "__main__":
    main()
