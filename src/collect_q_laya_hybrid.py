"""Aggregate Q-Laya hybrid vs original-Laya Stage-B Native results."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
HYB = ROOT / "results" / "q_laya_hybrid" / "hybrid_q8"
NAT = ROOT / "results" / "stage_b" / "native"
Q8 = ROOT / "results" / "stage_b" / "vqc_q8"


def mean(xs):
    return float(statistics.mean(xs)) if xs else None


def main():
    rows = []
    for seed in (17, 29, 43):
        h = json.loads((HYB / f"seed_{seed}" / "summary.json").read_text(encoding="utf-8"))
        n = json.loads((NAT / f"seed_{seed}" / "summary.json").read_text(encoding="utf-8"))
        q = json.loads((Q8 / f"seed_{seed}" / "summary.json").read_text(encoding="utf-8"))
        ckpt_dir = HYB / f"seed_{seed}" / "checkpoint"
        st_path = ckpt_dir / "model.safetensors"
        bin_path = ckpt_dir / "pytorch_model.bin"
        if st_path.exists():
            state = load_file(str(st_path))
        elif bin_path.exists():
            state = torch.load(bin_path, map_location="cpu", weights_only=False)
        else:
            state = {}
        gate = None
        for k, v in state.items():
            if k.endswith(".gate") or k == "gate":
                gate = float(v.float().reshape(-1)[0])
        rows.append({
            "seed": seed,
            "hybrid_macro": h["dev_calibrated"]["macro_primary"],
            "native_macro": n["dev_calibrated"]["macro_primary"],
            "q8_macro": q["dev_calibrated"]["macro_primary"],
            "delta_vs_native": h["dev_calibrated"]["macro_primary"] - n["dev_calibrated"]["macro_primary"],
            "delta_vs_q8": h["dev_calibrated"]["macro_primary"] - q["dev_calibrated"]["macro_primary"],
            "gate": gate,
            "params": h["params"],
        })
    summary = {
        "n": len(rows),
        "hybrid_macro_mean": mean(r["hybrid_macro"] for r in rows),
        "native_macro_mean": mean(r["native_macro"] for r in rows),
        "q8_macro_mean": mean(r["q8_macro"] for r in rows),
        "delta_vs_native_mean": mean(r["delta_vs_native"] for r in rows),
        "delta_vs_q8_mean": mean(r["delta_vs_q8"] for r in rows),
        "per_seed": rows,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (ROOT / "results" / "q_laya_hybrid" / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
