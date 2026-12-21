"""QW-v2.1 Step 2A: one-time Native feature regeneration at Epoch 4 and 8.

Trains Native on the standard 25% (250-case) split for seeds 17/29/43 under
strict deterministic settings, and saves frozen features for train/dev/calib at
Epoch 4 and Epoch 8.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/root/autodl-tmp/QML-laya")

from laya.train import collate_items, encode_item, items_from_rows, load_checkpoint, read_data  # noqa: E402
from metrics import metrics_for_records  # noqa: E402
from step_b1_case import (  # noqa: E402
    _forward, build_model, reset_arm_seed, set_deterministic, train_one,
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


def extract_native_features(model, tok, items, device, max_len, head_max_len, batch_cases=2):
    model.eval()
    captured = {}

    def hook(module, args, output):
        captured["z"] = args[0].detach()
        captured["native"] = output.detach()

    handle = model.scorer[3].register_forward_hook(hook)
    zs, ns, ms, qts, tgs = [], [], [], [], []
    with torch.no_grad():
        for start in range(0, len(items), batch_cases * 5):
            chunk = items[start:start + batch_cases * 5]
            batch = collate_items([[encode_item(tok, it, max_len, head_max_len) for it in chunk]],
                                  tok.pad_token_id)
            _forward(model, batch, device, amp=False, detach_encoder=False)
            z = captured["z"]
            nat = captured["native"]
            if nat.ndim == 3:
                nat = nat.squeeze(-1)
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            qtype = batch["qtype"].to(device)
            B, K, _ = z.shape
            if K < 5:
                pad = 5 - K
                z = torch.cat([z, torch.zeros(B, pad, z.shape[-1], device=z.device, dtype=z.dtype)], dim=1)
                nat = torch.cat([nat, torch.full((B, pad), -1e9, device=nat.device, dtype=nat.dtype)], dim=1)
                mask = torch.cat([mask, torch.zeros(B, pad, dtype=torch.bool, device=mask.device)], dim=1)
                target = torch.cat([target, torch.zeros(B, pad, device=target.device, dtype=target.dtype)], dim=1)
            cases = B // 5
            zs.append(z.view(cases, 5, 5, -1).cpu())
            ns.append(nat.view(cases, 5, 5).cpu())
            ms.append(mask.view(cases, 5, 5).cpu())
            qts.append(qtype.view(cases, 5).cpu())
            tgs.append(target.view(cases, 5, 5).cpu())
    handle.remove()
    model.train()
    if hasattr(model, "act_head"):
        model.act_head.eval()
    return {
        "z": torch.cat(zs), "native": torch.cat(ns), "mask": torch.cat(ms),
        "qtype": torch.cat(qts), "target": torch.cat(tgs),
    }


def recs_from_features(feats, key="native"):
    logits = feats[key]
    target = feats["target"]
    mask = feats["mask"]
    qtype = feats["qtype"]
    recs = []
    for i in range(logits.shape[0]):
        for m in range(5):
            k = int(mask[i, m].sum())
            recs.append((int(qtype[i, m]), logits[i, m].numpy(),
                         target[i, m].numpy(), k))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--base-model", default="/root/autodl-tmp/QML-laya/model")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/QML-laya/data/typed_decisions_jsonl")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/QML-laya/results/qwv21_features")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--n-cases", type=int, default=250)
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    print("selected", len(selected_rows), "train", len(train_items), "dev", len(dev_items), "calib", len(calib_items), flush=True)

    for seed in seeds:
        def callback(epoch, model, seed=seed):
            feats_by_split = {}
            for split, items in (("train", train_items), ("dev", dev_items), ("calib", calib_items)):
                feats = extract_native_features(model, tok, items, device, args.max_len, args.head_max_len)
                torch.save(feats, out_dir / f"seed{seed}_epoch{epoch}_{split}.pt")
                feats_by_split[split] = feats
            tr = metrics_for_records(recs_from_features(feats_by_split["train"]), [1.0, 1.0, 1.0])
            dv = metrics_for_records(recs_from_features(feats_by_split["dev"]), [1.0, 1.0, 1.0])
            print("FEATURE", json.dumps({
                "seed": seed, "epoch": epoch,
                "train_acc": float(tr["overall"]["accuracy"]),
                "train_nll": float(tr["overall"]["nll"]),
                "dev_macro": float(dv["macro_primary"]),
            }), flush=True)

        reset_arm_seed(seed)
        model, tok, _ = build_model(args.base_model, "native", seed, device)
        reset_arm_seed(seed)
        model = train_one(
            model, tok, train_items, list(range(len(selected_rows))),
            seed, args.epochs, device, args.max_len, args.head_max_len,
            loss_mode="joint", feature_callback=callback,
        )
        print("SEED_DONE", seed, flush=True)
    print("STEP2A_DONE", flush=True)


if __name__ == "__main__":
    main()
