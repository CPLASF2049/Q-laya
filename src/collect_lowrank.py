"""Aggregate the classical low-rank dimension diagnostic (r=8/16/32/64)."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "lowrank_diag"
NATIVE = ROOT / "results" / "residual_a"
MODELS = ["linear_r8", "linear_r16", "linear_r32", "linear_r64",
          "mlp_r8", "mlp_r16", "mlp_r32", "mlp_r64"]


def sign_p(wins, losses):
    n = wins + losses
    if not n:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(statistics.mean(xs)) if xs else None


def main():
    native = {}
    for p in sorted(NATIVE.glob("native/seed_*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        native[s["seed"]] = s["dev_calibrated"]["macro_primary"]
    out = {"native_reference": {"n": len(native), "macro": mean(native.values())}, "by_model": {}}
    for m in MODELS:
        d = {}
        for p in sorted((BASE / m).glob("seed_*/summary.json")):
            s = json.loads(p.read_text(encoding="utf-8"))
            d[s["seed"]] = s
        if not d:
            continue
        vals = [d[k]["dev_calibrated"]["macro_primary"] for k in sorted(d)]
        keys = sorted(set(d) & set(native))
        diffs = [d[k]["dev_calibrated"]["macro_primary"] - native[k] for k in keys]
        wins = sum(x > 0 for x in diffs)
        losses = sum(x < 0 for x in diffs)
        out["by_model"][m] = {
            "n": len(vals), "macro": mean(vals),
            "macro_sd": statistics.stdev(vals) if len(vals) > 1 else None,
            "choice": mean(d[k]["dev_calibrated"]["by_type"].get("choice", {}).get("accuracy") for k in keys),
            "score_qwk": mean(d[k]["dev_calibrated"]["by_type"].get("score", {}).get("qwk") for k in keys),
            "noul": mean(d[k]["dev_calibrated"]["by_type"].get("noul", {}).get("accuracy") for k in keys),
            "vs_native_mean": mean(diffs),
            "vs_native_wins": wins, "vs_native_losses": losses,
            "vs_native_sign_p": sign_p(wins, losses),
            "params_head": d[keys[0]]["params_trainable"] if keys else None,
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
