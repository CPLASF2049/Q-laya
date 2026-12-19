"""Quick dev/calib diagnostic: can an original-Laya + Q8 logit ensemble beat Native?"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/home/ms26/q-laya-v0/source")

import torch  # noqa: E402
from laya.calibrate import fit_temperature_map  # noqa: E402
from metrics import metrics_for_records  # noqa: E402


def load(records_path: Path):
    d = torch.load(records_path, map_location="cpu", weights_only=False)
    return d["dev_records"], d["calib_records"]


def blend(native, other, alpha):
    out = []
    for a, b in zip(native, other):
        qt, la, ta, ka = a
        qt2, lb, tb, kb = b
        if qt != qt2 or ka != kb:
            raise RuntimeError("record alignment mismatch")
        out.append((qt, (1.0 - alpha) * la + alpha * lb, ta, ka))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-b-dir", type=Path, default=ROOT / "results" / "stage_b")
    ap.add_argument("--other", default="vqc_q8")
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--alphas", default="0,0.02,0.05,0.1,0.15,0.2,0.3,0.5")
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",")]
    rows = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        nd, nc = load(args.stage_b_dir / "native" / f"seed_{seed}" / "records.pt")
        qd, qc = load(args.stage_b_dir / args.other / f"seed_{seed}" / "records.pt")
        for alpha in alphas:
            dev = blend(nd, qd, alpha)
            calib = blend(nc, qc, alpha)
            fitted = fit_temperature_map(calib)
            temps = [float(x) for x in fitted["temperature"]]
            dev_cal = metrics_for_records(dev, temps)
            calib_cal = metrics_for_records(calib, temps)
            rows.append({
                "seed": seed, "alpha": alpha,
                "dev_macro": dev_cal["macro_primary"],
                "dev_choice": dev_cal["by_type"]["choice"]["accuracy"],
                "dev_qwk": dev_cal["by_type"]["score"]["qwk"],
                "dev_noul": dev_cal["by_type"]["noul"]["accuracy"],
                "calib_macro": calib_cal["macro_primary"],
                "temperatures": temps,
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    out = ROOT / "results" / f"ensemble_native_{args.other}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
