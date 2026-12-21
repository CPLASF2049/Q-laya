"""QW-v2.1 Step 2B: frozen-backbone probe on cached Epoch-4/8 Native features."""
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

from laya.train import soft_ce_loss  # noqa: E402
from metrics import metrics_for_records  # noqa: E402
from cd_qcase import fit_temperature_matched  # noqa: E402
from qw_v21_heads import ClassicalMatchHead, QWv21XYDetuningHead  # noqa: E402
from step_b1_case import reset_arm_seed, set_deterministic, summarize_arm  # noqa: E402


def recs_from_logits(logits, feats):
    target, mask, qtype = feats["target"], feats["mask"], feats["qtype"]
    recs = []
    for i in range(logits.shape[0]):
        for m in range(5):
            k = int(mask[i, m].sum())
            recs.append((int(qtype[i, m]), logits[i, m].numpy(),
                         target[i, m].numpy(), k))
    return recs


def product_joint(logits, mask):
    p = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
    jp = torch.einsum("za,zb,zc,zd,ze->zabcde",
                      p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 4])
    return jp.reshape(jp.shape[0], -1)


def evaluate(logits_dev, logits_calib, dev_feats, calib_feats):
    dev_recs = recs_from_logits(logits_dev, dev_feats)
    calib_recs = recs_from_logits(logits_calib, calib_feats)
    dev_joints = [product_joint(logits_dev, dev_feats["mask"])]
    calib_m = torch.softmax(logits_calib.masked_fill(~calib_feats["mask"], -1e9), dim=-1)
    T_soft = fit_temperature_matched(calib_m, calib_feats["target"], calib_feats["mask"],
                                     calib_feats["qtype"], mode="soft")
    T_hard = fit_temperature_matched(calib_m, calib_feats["target"], calib_feats["mask"],
                                     calib_feats["qtype"], mode="hard")
    return summarize_arm(dev_recs, calib_recs, dev_joints, T_soft, T_hard)


def head_forward(head, feats, device):
    z = feats["z"].to(device)
    nat = feats["native"].to(device)
    mask = feats["mask"].to(device)
    qt = feats["qtype"].to(device)
    logits, _ = head(z, nat, mask, qt, warmup_scale=1.0)
    return logits


def train_head(head, train_feats, seed, device, epochs, batch_cases):
    head = head.to(device)
    opt = torch.optim.AdamW(
        head.optimizer_param_groups(head_lr=1e-3, scalar_lr=5e-3, head_wd=0.1),
        weight_decay=0.0)
    z = train_feats["z"].to(device)
    nat = train_feats["native"].to(device)
    mask = train_feats["mask"].to(device)
    qt = train_feats["qtype"].to(device)
    target = train_feats["target"].to(device)
    n = z.shape[0]
    for epoch in range(epochs):
        order = np.random.default_rng(seed * 1000 + epoch).permutation(n)
        for start in range(0, n, batch_cases):
            idx = torch.as_tensor(order[start:start + batch_cases], device=device, dtype=torch.long)
            logits, _ = head(z[idx], nat[idx], mask[idx], qt[idx], warmup_scale=1.0)
            loss = soft_ce_loss(logits.reshape(-1, 5), target[idx].reshape(-1, 5),
                                mask[idx].reshape(-1, 5))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in head.parameters() if p.requires_grad], 1.0)
            opt.step()
    head.eval()
    with torch.no_grad():
        head(z, nat, mask, qt, warmup_scale=1.0)
        stats = dict(head._last_stats)
    return head, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="/root/autodl-tmp/QML-laya/results/qwv21_features")
    ap.add_argument("--out", default="/root/autodl-tmp/QML-laya/results/qwv21_probe/qwv21_step2b.json")
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--feature-epochs", default="4,8")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-cases", type=int, default=25)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_deterministic()
    device = torch.device(args.device)
    feature_dir = Path(args.feature_dir)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    feature_epochs = [int(x) for x in args.feature_epochs.split(",") if x.strip()]
    results = {}

    for seed in seeds:
        results[str(seed)] = {}
        for epoch in feature_epochs:
            feats = {}
            for split in ("train", "dev", "calib"):
                feats[split] = torch.load(feature_dir / f"seed{seed}_epoch{epoch}_{split}.pt",
                                          map_location="cpu")
            train_raw = metrics_for_records(recs_from_logits(feats["train"]["native"], feats["train"]),
                                            [1.0, 1.0, 1.0])
            dev_native_metrics = evaluate(feats["dev"]["native"], feats["calib"]["native"],
                                          feats["dev"], feats["calib"])
            entry = {
                "backbone": {
                    "train_acc": float(train_raw["overall"]["accuracy"]),
                    "train_nll": float(train_raw["overall"]["nll"]),
                    "dev_macro": float(dev_native_metrics["raw_macro"]),
                },
                "arms": {"frozen_native": {"metrics": dev_native_metrics}},
            }
            for name in ("classical_match", "qw_v21"):
                reset_arm_seed(seed)
                # re-create after seeding so head initialization is reproducible
                head = (ClassicalMatchHead(d_model=1024) if name == "classical_match"
                        else QWv21XYDetuningHead(d_model=1024))
                n_params = sum(p.numel() for p in head.parameters())
                head, stats = train_head(head, feats["train"], seed, device,
                                         args.epochs, args.batch_cases)
                with torch.no_grad():
                    dev_logits = head_forward(head, feats["dev"], device).cpu()
                    calib_logits = head_forward(head, feats["calib"], device).cpu()
                metrics = evaluate(dev_logits, calib_logits, feats["dev"], feats["calib"])
                entry["arms"][name] = {"metrics": metrics, "stats": stats,
                                       "n_params": int(n_params)}
            results[str(seed)][str(epoch)] = entry
            print("PROBE", json.dumps({"seed": seed, "epoch": epoch,
                                       "backbone": entry["backbone"],
                                       "arms": {k: {"raw_macro": v["metrics"]["raw_macro"],
                                                    "raw_nll": v["metrics"]["raw_nll"],
                                                    "case_exact": v["metrics"]["case_exact"],
                                                    "case_aurc": v["metrics"]["case_aurc"],
                                                    "stats": v.get("stats")}
                                                for k, v in entry["arms"].items()}}),
                  flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("STEP2B_DONE", flush=True)


if __name__ == "__main__":
    main()
