"""QW-v2.1 Step 3: end-to-end 3-arm x 3-seed 8-epoch run.

Arms: Native, Classical-Match-3078 (CRN anchor + 1-epoch warmup), QW-v2.1-NoZ
(CRN anchor + 1-epoch warmup, t_max=0.20). Evaluates full metrics at Epoch 4/6/8.
"""
from __future__ import annotations

import argparse
import json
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
    build_model, eval_model, reset_arm_seed, set_deterministic, summarize_arm, train_one,
)


def select_low_data(rows, n_cases, workflow_list):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--arms", default="native,classical_3078,qw_v21_noz")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval-epochs", default="4,6,8")
    ap.add_argument("--base-model", default="/root/autodl-tmp/QML-laya/model")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/QML-laya/data/typed_decisions_jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/QML-laya/results/qwv21_step3/qwv21_step3.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--n-cases", type=int, default=250)
    ap.add_argument("--anchor-mu", type=float, default=0.25)
    ap.add_argument("--other-lr", type=float, default=1e-4)
    ap.add_argument("--enc-lr", type=float, default=2.5e-5)
    ap.add_argument("--freeze-encoder", choices=("none", "all", "last2"), default="none")
    args = ap.parse_args()

    set_deterministic()
    reset_arm_seed(0)
    device = torch.device(args.device)
    rows = read_data(str(Path(args.data_dir) / "train.jsonl"))
    dev_rows = read_data(str(Path(args.data_dir) / "dev.jsonl"))
    calib_rows = read_data(str(Path(args.data_dir) / "calib.jsonl"))
    wfs = sorted({r["workflow"] for r in rows})
    selected = select_low_data(rows, args.n_cases, wfs)
    selected_rows = [rows[i] for i in selected]
    _, tok, _ = load_checkpoint(args.base_model)
    train_items, _ = items_from_rows(tok, selected_rows, args.max_len, args.head_max_len)
    dev_items, _ = items_from_rows(tok, dev_rows, args.max_len, args.head_max_len)
    calib_items, _ = items_from_rows(tok, calib_rows, args.max_len, args.head_max_len)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = tuple(x for x in args.arms.split(",") if x.strip())
    eval_epochs = tuple(int(x) for x in args.eval_epochs.split(",") if x.strip())
    results = []
    print("selected", len(selected_rows), "dev", len(dev_rows), "calib", len(calib_rows), flush=True)

    for seed in seeds:
        for arm, kind, loss_mode in (
            ("native", "native", "joint"),
            ("classical_3078", "classical_match_3078", "qw_v21"),
            ("qw_v21_noz", "qw_v21_noz", "qw_v21"),
        ):
            if arm not in arms:
                continue
            def callback(epoch, model, seed=seed, arm=arm):
                dev_recs, dev_joints, dev_marg = eval_model(
                    model, tok, dev_items, device, args.max_len, args.head_max_len)
                calib_recs, calib_joints, calib_m = eval_model(
                    model, tok, calib_items, device, args.max_len, args.head_max_len)
                targets_cal = torch.tensor([
                    [np.pad(np.asarray(r[2]), (0, 5 - len(r[2])))
                     for r in calib_recs[i * 5:(i + 1) * 5]] for i in range(100)])
                mask_cal = torch.tensor([
                    [np.arange(5) < r[3] for r in calib_recs[i * 5:(i + 1) * 5]]
                    for i in range(100)])
                qt_cal = torch.tensor([
                    [r[0] for r in calib_recs[i * 5:(i + 1) * 5]] for i in range(100)])
                T_soft = fit_temperature_matched(calib_m, targets_cal, mask_cal, qt_cal, mode="soft")
                T_hard = fit_temperature_matched(calib_m, targets_cal, mask_cal, qt_cal, mode="hard")
                m = summarize_arm(dev_recs, calib_recs, dev_joints, T_soft, T_hard)
                head = getattr(model.scorer, "head", None)
                stats = dict(head._last_stats) if head is not None and hasattr(head, "_last_stats") else {}
                rec = {"seed": seed, "arm": arm, "epoch": epoch, "metrics": m, "stats": stats}
                results.append(rec)
                print("STEP3_EVAL", json.dumps({
                    "seed": seed, "arm": arm, "epoch": epoch,
                    "raw_macro": m["raw_macro"], "raw_nll": m["raw_nll"],
                    "raw_acc": m["raw_acc"], "choice_acc": m["choice_acc"],
                    "score_qwk": m["score_qwk"], "noul_acc": m["noul_acc"],
                    "hard_ece": m["hard_ece"], "case_exact": m["case_exact"],
                    "case_aurc": m["case_aurc"], "stats": stats,
                }), flush=True)
                model.train()
                if hasattr(model, "act_head"):
                    model.act_head.eval()

            reset_arm_seed(seed)
            model, tok, _ = build_model(args.base_model, kind, seed, device)
            if args.freeze_encoder != "none":
                for p in model.encoder.parameters():
                    p.requires_grad = False
                if args.freeze_encoder == "last2":
                    for layer in model.encoder.layers[-2:]:
                        for p in layer.parameters():
                            p.requires_grad = True
                    if hasattr(model.encoder, "final_norm"):
                        for p in model.encoder.final_norm.parameters():
                            p.requires_grad = True
                print("FROZEN", seed, arm, args.freeze_encoder, flush=True)
            reset_arm_seed(seed)
            model = train_one(
                model, tok, train_items, list(range(len(selected_rows))), seed, args.epochs,
                device, args.max_len, args.head_max_len, lr=args.enc_lr, loss_mode=loss_mode,
                epoch_callback=callback, eval_epochs=eval_epochs,
                anchor_mu=args.anchor_mu,
                other_lr=args.other_lr,
            )
            print("SEED_ARM_DONE", seed, arm, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("STEP3_DONE", flush=True)


if __name__ == "__main__":
    main()
