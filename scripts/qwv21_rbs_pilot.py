"""Quantum-RBS pre-logit adapter pilot (frozen/partial ModernBERT encoder).

Arms: Base (no adapter), Classical d16 (unconstrained Linear), Quantum RBS d16
(butterfly SingleExcitation/Givens), and the two cross-question d=5 variants.
All arms use pure RLCD (no anchor), the same frozen/partial encoder, DT lr 3e-4,
and Epoch 4/6/8 full evaluation.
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
from rbs_adapter import (  # noqa: E402
    AdapterScorer, ClassicalAdapter, CrossQuestionClassicalAdapter,
    CrossQuestionRBSAdapter, RBSAdapter, adapter_stats, count_params, freeze_encoder,
)
from qwv21_step3 import select_low_data  # noqa: E402
from step_b1_case import (  # noqa: E402
    build_model, eval_model, reset_arm_seed, set_deterministic, summarize_arm, train_one,
)


def make_adapter(name, d_model):
    if name == "classical_d16":
        return ClassicalAdapter(d_model, d=16)
    if name == "rbs_d16":
        return RBSAdapter(d_model, d=16, kind="butterfly")
    if name == "classical_cross5":
        return CrossQuestionClassicalAdapter(d=5)
    if name == "rbs_cross5":
        return CrossQuestionRBSAdapter(d=5)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--arms", default="classical_d16,rbs_d16,classical_cross5,rbs_cross5")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval-epochs", default="4,6,8")
    ap.add_argument("--base-model", default="/root/autodl-tmp/QML-laya/model")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/QML-laya/data/typed_decisions_jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/QML-laya/results/qwv21_rbs/rbs_pilot.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--n-cases", type=int, default=250)
    ap.add_argument("--freeze-encoder", choices=("none", "all", "last2"), default="all")
    ap.add_argument("--other-lr", type=float, default=3e-4)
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
    print("selected", len(selected_rows), "dev", len(dev_rows), "calib", len(calib_rows),
          "freeze", args.freeze_encoder, "other_lr", args.other_lr, flush=True)

    for seed in seeds:
        for arm in arms:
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
                stats = adapter_stats(model)
                adapter = getattr(getattr(model, "scorer", None), "adapter", None)
                stats["n_adapter_params"] = int(count_params(adapter)) if adapter is not None else 0
                stats["n_trainable"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
                rec = {"seed": seed, "arm": arm, "epoch": epoch, "metrics": m, "stats": stats}
                results.append(rec)
                print("RBS_EVAL", json.dumps({
                    "seed": seed, "arm": arm, "epoch": epoch,
                    "raw_macro": m["raw_macro"], "raw_nll": m["raw_nll"],
                    "choice_acc": m["choice_acc"], "score_qwk": m["score_qwk"],
                    "noul_acc": m["noul_acc"], "hard_ece": m["hard_ece"],
                    "case_exact": m["case_exact"], "case_aurc": m["case_aurc"],
                    "stats": stats,
                }), flush=True)
                model.train()
                if hasattr(model, "act_head"):
                    model.act_head.eval()

            reset_arm_seed(seed)
            model, tok, _ = build_model(args.base_model, "native", seed, device)
            if args.freeze_encoder != "none":
                freeze_encoder(model, args.freeze_encoder)
            adapter = make_adapter(arm, int(model.encoder.config.hidden_size))
            if adapter is not None:
                model.scorer = AdapterScorer(model.scorer, adapter)
            reset_arm_seed(seed)
            print("ARM_START", seed, arm, "freeze", args.freeze_encoder,
                  "adapter_params", int(count_params(adapter)) if adapter is not None else 0,
                  flush=True)
            model = train_one(
                model, tok, train_items, list(range(len(selected_rows))), seed, args.epochs,
                device, args.max_len, args.head_max_len, loss_mode="joint",
                epoch_callback=callback, eval_epochs=eval_epochs, other_lr=args.other_lr,
            )
            print("SEED_ARM_DONE", seed, arm, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("RBS_DONE", flush=True)


if __name__ == "__main__":
    main()
