"""QW-v2.1 Epoch-4 ablation: NoZ vs ActiveZ vs parameter-matched classical heads."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/root/autodl-tmp/QML-laya")

from metrics import metrics_for_records  # noqa: E402
from qw_v21_heads import ClassicalMatchHead, QWv21XYDetuningHead  # noqa: E402
from qwv21_step2b import evaluate, head_forward, recs_from_logits, train_head  # noqa: E402
from step_b1_case import reset_arm_seed, set_deterministic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="/root/autodl-tmp/QML-laya/results/qwv21_features")
    ap.add_argument("--out", default="/root/autodl-tmp/QML-laya/results/qwv21_probe/qwv21_step2b_ablate.json")
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--epoch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-cases", type=int, default=25)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_deterministic()
    device = torch.device(args.device)
    feature_dir = Path(args.feature_dir)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    results = {}

    for seed in seeds:
        feats = {}
        for split in ("train", "dev", "calib"):
            feats[split] = torch.load(
                feature_dir / f"seed{seed}_epoch{args.epoch}_{split}.pt", map_location="cpu")
        train_raw = metrics_for_records(
            recs_from_logits(feats["train"]["native"], feats["train"]), [1.0, 1.0, 1.0])
        frozen = evaluate(feats["dev"]["native"], feats["calib"]["native"],
                          feats["dev"], feats["calib"])
        entry = {
            "backbone": {
                "train_acc": float(train_raw["overall"]["accuracy"]),
                "train_nll": float(train_raw["overall"]["nll"]),
                "dev_macro": float(frozen["raw_macro"]),
            },
            "arms": {"frozen_native": {"metrics": frozen}},
        }
        specs = [
            ("qw_noz", lambda: QWv21XYDetuningHead(d_model=1024, use_detuning=False)),
            ("qw_activez", lambda: QWv21XYDetuningHead(
                d_model=1024, use_detuning=True, detuning_scale=5.0,
                detuning_lr=2e-3, detuning_wd=0.0)),
            ("classical_4103", lambda: ClassicalMatchHead(d_model=1024, single_linear=False)),
            ("classical_3078", lambda: ClassicalMatchHead(d_model=1024, single_linear=True)),
        ]
        for name, factory in specs:
            reset_arm_seed(seed)
            head = factory()
            n_params = sum(p.numel() for p in head.parameters())
            head, stats = train_head(head, feats["train"], seed, device,
                                     args.epochs, args.batch_cases)
            with torch.no_grad():
                dev_logits = head_forward(head, feats["dev"], device).cpu()
                calib_logits = head_forward(head, feats["calib"], device).cpu()
            metrics = evaluate(dev_logits, calib_logits, feats["dev"], feats["calib"])
            entry["arms"][name] = {"metrics": metrics, "stats": stats,
                                   "n_params": int(n_params)}
        results[str(seed)] = entry
        print("ABLATE", json.dumps({
            "seed": seed, "epoch": args.epoch, "backbone": entry["backbone"],
            "arms": {k: {"raw_macro": v["metrics"]["raw_macro"],
                         "raw_nll": v["metrics"]["raw_nll"],
                         "case_exact": v["metrics"]["case_exact"],
                         "case_aurc": v["metrics"]["case_aurc"],
                         "hard_ece": v["metrics"]["hard_ece"],
                         "choice_acc": v["metrics"]["choice_acc"],
                         "score_qwk": v["metrics"]["score_qwk"],
                         "noul_acc": v["metrics"]["noul_acc"],
                         "n_params": v.get("n_params"), "stats": v.get("stats")}
                     for k, v in entry["arms"].items()},
        }), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("ABLATE_DONE", flush=True)


if __name__ == "__main__":
    main()
