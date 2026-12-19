"""Paired Stage-A comparison across seeds (dev MacroPrimary)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "stage_a"
PAIRS = [
    ("vqc_q8", "mlp_q8"),
    ("vqc_q8", "native"),
    ("mlp_q8", "native"),
    ("vqc_q8", "vqc_q8_1local"),
    ("vqc_q8", "vqc_q8_noent"),
    ("vqc_q8", "vqc_q8_random"),
    ("vqc_q8", "vqc_q4"),
    ("vqc_q8_l2", "mlp_q8_l2"),
    ("vqc_q8_1local", "mlp_q8_1local"),
]


def sign_p(wins, losses):
    n = wins + losses
    if not n:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def main():
    by = {}
    for p in sorted(BASE.glob("*/seed_*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        by.setdefault(s["seed"], {})[s["model"]] = s["dev_calibrated"]["macro_primary"]
    out = {}
    for a, b in PAIRS:
        diffs = [d[a] - d[b] for d in by.values() if a in d and b in d]
        wins = sum(x > 0 for x in diffs)
        losses = sum(x < 0 for x in diffs)
        ties = sum(x == 0 for x in diffs)
        out[f"{a}_minus_{b}"] = {
            "n": len(diffs),
            "mean": sum(diffs) / len(diffs) if diffs else None,
            "wins": wins, "losses": losses, "ties": ties,
            "sign_p": sign_p(wins, losses),
            "per_seed": {str(k): round(v[a] - v[b], 6) for k, v in by.items() if a in v and b in v},
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    (BASE / "paired_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
