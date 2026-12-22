"""Clean-CRN QW-v2 rerun (2080Ti-friendly).

Arms: QW-v2 NoPhase, QW-v2 Full (init_t 0.04, sigmoid t_max 0.15, scalar_lr 1e-3,
warmup 2, mu 0.5) and QW-v2-HighSNR (t in [0.02,0.08], choice t_max 0.05,
score/noul t_max 0.08, phase_lr 2e-3, phase_wd 0, mu 0.10).
Pure CRN anchor, full metrics at Epoch 4/6/8.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from laya.train import items_from_rows, load_checkpoint, read_data  # noqa: E402
from cd_qcase import fit_temperature_matched  # noqa: E402
from step_b1_case import (  # noqa: E402
    build_model, eval_model, phase_std, reset_arm_seed, set_deterministic,
    summarize_arm, train_one,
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
    ap.add_argument("--arms", default="qw_v2_nophase,qw_v2_full,qw_v2_highsnr")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval-epochs", default="4,6,8")
    ap.add_argument("--base-model", default="/mnt/data/lisiyuan/QML-laya/model")
    ap.add_argument("--data-dir", default="/mnt/data/lisiyuan/QML-laya/data/typed_decisions_jsonl")
    ap.add_argument("--out", default="/mnt/data/lisiyuan/QML-laya/results/qwv2_crn/qwv2_crn.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--n-cases", type=int, default=250)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--eval-batch-cases", type=int, default=1)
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
    loss_modes = {"qw_v2_nophase": "qw_v2", "qw_v2_full": "qw_v2",
                  "qw_v2_highsnr": "qw_v2_highsnr", "native": "joint",
                  "qw_v2_highsnr_nophase": "qw_v2_highsnr",
                  "qw_v2_highsnr_scoreonly": "qw_v2_highsnr",
                  "classical_diff_highsnr": "classical_highsnr"}
    results = []
    print("selected", len(selected_rows), "dev", len(dev_rows), "calib", len(calib_rows),
          "amp", args.amp, "grad_checkpoint", args.grad_checkpoint, flush=True)

    for seed in seeds:
        for arm in arms:
            def callback(epoch, model, seed=seed, arm=arm):
                dev_recs, dev_joints, dev_marg = eval_model(
                    model, tok, dev_items, device, args.max_len, args.head_max_len,
                    batch_cases=args.eval_batch_cases)
                calib_recs, calib_joints, calib_m = eval_model(
                    model, tok, calib_items, device, args.max_len, args.head_max_len,
                    batch_cases=args.eval_batch_cases)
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
                if head is not None and hasattr(head, "effective_t"):
                    with torch.no_grad():
                        t_eff = head.effective_t(1.0).detach().cpu().tolist()
                        beta = (0.9 * torch.tanh(head.beta_sem_raw)).detach().cpu().item() \
                            if hasattr(head, "beta_sem_raw") else None
                        slope = float(head.score_chiral_slope.detach().cpu()) \
                            if hasattr(head, "score_chiral_slope") else None
                    sp = phase_std(model, tok, dev_items, device, args.max_len,
                                   args.head_max_len, batch_cases=args.eval_batch_cases)
                    stats = {"t_eff": t_eff, "std_phi": sp, "beta_sem": beta,
                             "score_chiral_slope": slope}
                elif head is not None:
                    stats = dict(getattr(head, "_last_stats", {}) or {})
                else:
                    stats = {}
                results.append({"seed": seed, "arm": arm, "epoch": epoch,
                                "metrics": m, "stats": stats})
                print("QW_V2_EVAL", json.dumps({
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
            model, tok, _ = build_model(args.base_model, arm, seed, device)
            reset_arm_seed(seed)
            model = train_one(
                model, tok, train_items, list(range(len(selected_rows))), seed, args.epochs,
                device, args.max_len, args.head_max_len, loss_mode=loss_modes[arm],
                dev_items=None, epoch_callback=callback, eval_epochs=eval_epochs,
                amp=args.amp, grad_checkpoint=args.grad_checkpoint,
            )
            print("SEED_ARM_DONE", seed, arm, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("QW_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
