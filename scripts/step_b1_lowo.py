"""Step B-1 4-fold leave-one-workflow-out (LOWO) execution script.

For each fold:
  - hold out one workflow entirely as the new OOD test set;
  - train from 25% of each of the other three workflows (the same workflow-
    stratified 25% selection protocol as the 25% low-data run);
  - evaluate Native, Native+clamped, Classical-Diff, QW-Lite, and (optionally)
    the capacity-matched Classical-Diff on the held-out workflow;
  - save metrics and per-case sufficient statistics for bootstrap analysis.

The old 400-case test set is never used.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/root/autodl-tmp/QML-laya")

from laya.train import items_from_rows, load_checkpoint, read_data  # noqa: E402
from cd_qcase import fit_temperature_matched  # noqa: E402
from step_b1_case import (  # noqa: E402
    build_model, eval_model, per_case_sufficient, reset_arm_seed,
    summarize_arm, train_one,
)

DEFAULT_ARMS = (
    "native,native_clamped_joint,classical_diff_joint,qcase_noent,"
    "classical_diff_matched_joint"
)
ARM_KIND = {
    "native": "native",
    "native_clamped_joint": "native",
    "classical_diff_joint": "classical_diff",
    "qcase_noent": "qcase_noent",
    "classical_diff_matched_joint": "classical_diff_matched",
}
ARM_LOSS = {
    "native": "joint",
    "native_clamped_joint": "joint_native",
    "classical_diff_joint": "joint",
    "qcase_noent": "joint",
    "classical_diff_matched_joint": "joint",
}


def select_low_data(rows, n_cases, workflow_list):
    """Same workflow-stratified selection as step_b1_case.py."""
    by_wf = {wf: [i for i, r in enumerate(rows) if r["workflow"] == wf] for wf in workflow_list}
    rng = np.random.default_rng(20261221)
    selected = []
    base_n, rem = n_cases // len(workflow_list), n_cases % len(workflow_list)
    for wi, wf in enumerate(workflow_list):
        idxs = by_wf[wf]
        take = base_n + (1 if wi < rem else 0)
        perm = rng.permutation(len(idxs))[:take]
        selected.extend(idxs[int(i)] for i in perm)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--select-cases", type=int, default=250)
    ap.add_argument("--base-model", default="/root/autodl-tmp/QML-laya/model")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/QML-laya/data/typed_decisions_jsonl")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/QML-laya/results/step_b1_lowo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device(args.device)
    rows = read_data(str(Path(args.data_dir) / "train.jsonl"))
    calib_rows = read_data(str(Path(args.data_dir) / "calib.jsonl"))
    workflows = sorted({r["workflow"] for r in rows})
    selected = select_low_data(rows, args.select_cases, workflows)
    fold_ids = [int(x) for x in args.folds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "step_b1_lowo.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    case_dir = out_dir / "per_case"
    case_dir.mkdir(parents=True, exist_ok=True)

    _, tok, _ = load_checkpoint(args.base_model)
    calib_items, _ = items_from_rows(tok, calib_rows, args.max_len, args.head_max_len)
    print("selected_pool", len(selected), "workflows", workflows, "calib", len(calib_rows), flush=True)

    for fold in fold_ids:
        if fold < 1 or fold > len(workflows):
            raise ValueError(f"fold {fold} out of range 1..{len(workflows)}")
        heldout = workflows[fold - 1]
        train_rows = [rows[i] for i in selected if rows[i]["workflow"] != heldout]
        test_rows = [r for r in rows if r["workflow"] == heldout]
        fold_key = f"fold{fold}_{heldout}"
        print(f"FOLD {fold} heldout={heldout} train={len(train_rows)} test={len(test_rows)}", flush=True)
        if args.dry_run:
            continue
        train_items, _ = items_from_rows(tok, train_rows, args.max_len, args.head_max_len)
        test_items, _ = items_from_rows(tok, test_rows, args.max_len, args.head_max_len)
        assert len(train_items) == len(train_rows) * 5
        assert len(test_items) == len(test_rows) * 5
        out.setdefault(fold_key, {
            "heldout_workflow": heldout,
            "n_train_cases": len(train_rows),
            "n_test_cases": len(test_rows),
            "seeds": {},
        })
        for seed in seeds:
            out[fold_key]["seeds"].setdefault(str(seed), {})
            for arm in arms:
                reset_arm_seed(seed)
                model, _, _ = build_model(args.base_model, ARM_KIND[arm], seed, device)
                reset_arm_seed(seed)
                model = train_one(
                    model, tok, train_items, list(range(len(train_rows))), seed,
                    args.epochs, device, args.max_len, args.head_max_len,
                    loss_mode=ARM_LOSS[arm],
                )
                test_recs, test_joints, _ = eval_model(
                    model, tok, test_items, device, args.max_len, args.head_max_len)
                calib_recs, calib_joints, calib_m = eval_model(
                    model, tok, calib_items, device, args.max_len, args.head_max_len)
                targets_cal = torch.tensor([
                    [np.pad(np.asarray(r[2]), (0, 5 - len(r[2]))) for r in calib_recs[i * 5:(i + 1) * 5]]
                    for i in range(100)
                ])
                mask_cal = torch.tensor([
                    [np.arange(5) < r[3] for r in calib_recs[i * 5:(i + 1) * 5]]
                    for i in range(100)
                ])
                qt_cal = torch.tensor([
                    [r[0] for r in calib_recs[i * 5:(i + 1) * 5]]
                    for i in range(100)
                ])
                T_soft = fit_temperature_matched(calib_m, targets_cal, mask_cal, qt_cal, mode="soft")
                T_hard = fit_temperature_matched(calib_m, targets_cal, mask_cal, qt_cal, mode="hard")
                metrics = summarize_arm(test_recs, calib_recs, test_joints, T_soft, T_hard)
                out[fold_key]["seeds"][str(seed)][arm] = metrics
                case_path = case_dir / f"fold{fold}_{heldout}_seed{seed}_{arm}.json"
                case_path.write_text(json.dumps({
                    "fold": fold, "heldout_workflow": heldout, "seed": seed, "arm": arm,
                    "n_test_cases": len(test_rows),
                    "cases": per_case_sufficient(test_recs, test_joints),
                }), encoding="utf-8")
                out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
                print("DONE", fold, heldout, seed, arm, json.dumps(metrics, ensure_ascii=False), flush=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("LOWO_DONE", flush=True)


if __name__ == "__main__":
    main()
