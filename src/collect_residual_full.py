"""Aggregate the full-dimensional residual comparison."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "residual_full"
MODELS = ["native", "native_res_linear8", "native_res_full_linear",
          "native_res_mlp8", "native_res_full_mlp", "native_res_q8"]
PAIRS = [
    ("native_res_linear8", "native"),
    ("native_res_full_linear", "native"),
    ("native_res_mlp8", "native"),
    ("native_res_full_mlp", "native"),
    ("native_res_q8", "native"),
    ("native_res_q8", "native_res_full_linear"),
    ("native_res_q8", "native_res_full_mlp"),
    ("native_res_q8", "native_res_mlp8"),
    ("native_res_full_linear", "native_res_linear8"),
    ("native_res_full_mlp", "native_res_mlp8"),
]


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
    rows = {m: {} for m in MODELS}
    for p in sorted(BASE.glob("*/seed_*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if s["model"] in rows:
            rows[s["model"]][s["seed"]] = s
    out = {"by_model": {}, "paired": {}}
    for m in MODELS:
        d = rows[m]
        if not d:
            continue
        keys = sorted(d)
        out["by_model"][m] = {
            "n": len(keys),
            "macro": mean(d[k]["dev_calibrated"]["macro_primary"] for k in keys),
            "macro_sd": statistics.stdev(d[k]["dev_calibrated"]["macro_primary"] for k in keys),
            "choice": mean(d[k]["dev_calibrated"]["by_type"].get("choice", {}).get("accuracy") for k in keys),
            "score_qwk": mean(d[k]["dev_calibrated"]["by_type"].get("score", {}).get("qwk") for k in keys),
            "noul": mean(d[k]["dev_calibrated"]["by_type"].get("noul", {}).get("accuracy") for k in keys),
            "final_train_loss": mean(d[k]["epoch_losses"][-1] for k in keys),
            "gate_min": min((d[k]["gate_after"] for k in keys if d[k].get("gate_after") is not None), default=None),
            "gate_max": max((d[k]["gate_after"] for k in keys if d[k].get("gate_after") is not None), default=None),
            "params_total": d[keys[0]]["params_total"],
            "params_trainable": d[keys[0]]["params_trainable"],
        }
    for a, b in PAIRS:
        if a not in rows or b not in rows:
            continue
        diffs, wins, losses, ties = [], 0, 0, 0
        for seed in sorted(set(rows[a]) & set(rows[b])):
            va = rows[a][seed]["dev_calibrated"]["macro_primary"]
            vb = rows[b][seed]["dev_calibrated"]["macro_primary"]
            diffs.append(va - vb)
            if va > vb:
                wins += 1
            elif va < vb:
                losses += 1
            else:
                ties += 1
        out["paired"][f"{a}_minus_{b}"] = {
            "n": len(diffs), "mean": mean(diffs), "wins": wins, "losses": losses,
            "ties": ties, "sign_p": sign_p(wins, losses),
        }
    print(json.dumps(out["by_model"], indent=2, ensure_ascii=False))
    print("PAIRED", json.dumps(out["paired"], indent=2, ensure_ascii=False))
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
