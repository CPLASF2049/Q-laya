"""Step B-1: 25% case-grouped end-to-end pilot for Q-Case v2.3 / CD-QCase.

Variants:
  v24: Native, Classical-CRF, QCase v2.3, QCase v2.3 NoEnt
  v25: Native, Classical-CRF, CD-QCase, QCase-L1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/root/autodl-tmp/QML-laya")

from laya.train import (  # noqa: E402
    _forward, collate_items, encode_item, items_from_rows, load_checkpoint,
    read_data, rlcd_loss, sigma_at, soft_ce_loss,
)
from metrics import metrics_for_records  # noqa: E402
from qcase_v23 import (  # noqa: E402
    QCaseV23EntangledHead, ClassicalTopologyDiffusionHead,
    ClassicalCRFv23Head, joint_born_nll_loss,
)
from qw_v2_chiral import ChiralSemanticQWHead  # noqa: E402
from qw_v21_heads import QWv21XYDetuningHead, ClassicalMatchHead  # noqa: E402
from cd_qcase import CDQCaseEntangledHead, fit_temperature_matched  # noqa: E402


def reset_arm_seed(seed: int) -> None:
    """Call at every (seed, arm) entry to isolate arm RNG state."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_epoch_case_order(n_cases: int, seed: int, epoch: int):
    """Arm-independent per-epoch case order (same for Native and QW at a seed)."""
    rng = np.random.default_rng(seed * 1000 + epoch)
    return rng.permutation(n_cases).tolist()


def seed_everything(seed: int) -> None:
    """Backward-compatible alias for older diagnostic commands."""
    reset_arm_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def force_math_sdp() -> None:
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def set_deterministic() -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    force_math_sdp()
    torch.use_deterministic_algorithms(True)


class CaseScorer(nn.Module):
    def __init__(self, old_scorer, d_model, kind, no_ent=False):
        super().__init__()
        self.ln = old_scorer[0]
        self.trunk = old_scorer[1]
        self.native = old_scorer[3]
        self.kind = kind
        if kind == "qcase":
            self.head = QCaseV23EntangledHead(d_model=d_model, d_proj=16, init_t=0.05,
                                              init_scale=0.05, no_ent=no_ent)
        elif kind == "cd":
            self.head = CDQCaseEntangledHead(d_model=d_model, d_proj=16, init_beta=0.05,
                                             init_scale=0.05)
        elif kind == "classical_diff":
            self.head = ClassicalTopologyDiffusionHead(init_eps=0.05)
        elif kind == "classical_diff_rawinit":
            self.head = ClassicalTopologyDiffusionHead(init_eps=0.05, raw_init=True)
        elif kind == "classical_diff_matched":
            self.head = ClassicalTopologyDiffusionHead(
                init_eps=0.05, use_tau=True, use_topo_scale=True)
        elif kind == "crf":
            self.head = ClassicalCRFv23Head(d_model=d_model, d_proj=16, init_scale=0.05)
        else:
            raise ValueError(kind)
        self._qtype = None
        self._mask = None
        self.last_joint_probs = None

    def set_context(self, qtype, marker_mask):
        self._qtype = qtype
        self._mask = marker_mask

    def forward(self, markers):
        z = F.gelu(self.trunk(self.ln(markers)))
        native = self.native(z).squeeze(-1)
        B, K = markers.shape[0], markers.shape[1]
        if B % 5 != 0:
            raise ValueError(f"case-grouped batch requires B multiple of 5, got {B}")
        Bc = B // 5
        if K < 5:
            pad = 5 - K
            z = F.pad(z, (0, 0, 0, pad))
            native = F.pad(native, (0, pad), value=-1e4)
            mask_ctx = torch.cat(
                [self._mask, torch.zeros(B, pad, dtype=torch.bool, device=self._mask.device)], dim=1)
        else:
            mask_ctx = self._mask
        zz = z.view(Bc, 5, 5, -1)
        nat = native.view(Bc, 5, 5)
        mm = mask_ctx.view(Bc, 5, 5)
        qt = self._qtype.view(Bc, 5)
        marg, joint = self.head(zz, nat, mm, qt)
        self.last_joint_probs = joint
        return marg[:, :, :K].reshape(B, K, 1)


class QWv2Scorer(nn.Module):
    """Wrapper for ChiralSemanticQWHead with anchor-loss bookkeeping."""

    def __init__(self, old_scorer, d_model, use_phase=True, use_sem_graph=True,
                 init_t=0.04, t_max=0.15, t_min=0.0, detach_phase=False):
        super().__init__()
        self.ln = old_scorer[0]
        self.trunk = old_scorer[1]
        self.native = old_scorer[3]
        self.head = ChiralSemanticQWHead(
            d_model=d_model, init_t=init_t, t_max=t_max, t_min=t_min,
            use_phase=use_phase, use_sem_graph=use_sem_graph,
            detach_phase=detach_phase)
        self._qtype = None
        self._mask = None
        self.last_joint_probs = None
        self.last_native_log_probs = None
        self.warmup_scale = 1.0

    def set_context(self, qtype, marker_mask):
        self._qtype = qtype
        self._mask = marker_mask

    def set_warmup_scale(self, scale):
        self.warmup_scale = float(scale)

    def forward(self, markers):
        z = F.gelu(self.trunk(self.ln(markers)))
        native = self.native(z).squeeze(-1)
        B, K = markers.shape[0], markers.shape[1]
        if B % 5 != 0:
            raise ValueError(f"case-grouped batch requires B multiple of 5, got {B}")
        Bc = B // 5
        if K < 5:
            pad = 5 - K
            z = F.pad(z, (0, 0, 0, pad))
            native = F.pad(native, (0, pad), value=-1e4)
            mask_ctx = torch.cat(
                [self._mask, torch.zeros(B, pad, dtype=torch.bool, device=self._mask.device)], dim=1)
        else:
            mask_ctx = self._mask
        zz = z.view(Bc, 5, 5, -1)
        nat = native.view(Bc, 5, 5)
        mm = mask_ctx.view(Bc, 5, 5)
        qt = self._qtype.view(Bc, 5)
        qw_logp, nat_logp = self.head(zz, nat, mm, qt, warmup_scale=self.warmup_scale)
        self.last_native_log_probs = nat_logp[:, :, :K].reshape(B, K).float()
        self.last_joint_probs = None
        if self.warmup_scale <= 0.0:
            # Match Native's raw logits exactly while the QW head is inactive.
            return native[:, :K].reshape(B, K, 1)
        return qw_logp[:, :, :K].reshape(B, K, 1).float()


class HeadScorer(nn.Module):
    """Generic scorer for the QW-v2.1 / Classical-Match heads."""

    def __init__(self, old_scorer, head):
        super().__init__()
        self.ln = old_scorer[0]
        self.trunk = old_scorer[1]
        self.native = old_scorer[3]
        self.head = head
        self._qtype = None
        self._mask = None
        self.last_joint_probs = None
        self.last_native_log_probs = None
        self.warmup_scale = 1.0

    def set_context(self, qtype, marker_mask):
        self._qtype = qtype
        self._mask = marker_mask

    def set_warmup_scale(self, scale):
        self.warmup_scale = float(scale)

    def forward(self, markers):
        z = F.gelu(self.trunk(self.ln(markers)))
        native = self.native(z).squeeze(-1)
        B, K = markers.shape[0], markers.shape[1]
        if B % 5 != 0:
            raise ValueError(f"case-grouped batch requires B multiple of 5, got {B}")
        if K < 5:
            pad = 5 - K
            z = F.pad(z, (0, 0, 0, pad))
            native = F.pad(native, (0, pad), value=-1e4)
            mask_ctx = torch.cat(
                [self._mask, torch.zeros(B, pad, dtype=torch.bool, device=self._mask.device)], dim=1)
        else:
            mask_ctx = self._mask
        if self.warmup_scale <= 0.0:
            self.last_joint_probs = None
            self.last_native_log_probs = None
            return native[:, :K].reshape(B, K, 1)
        Bc = B // 5
        zz = z.view(Bc, 5, 5, -1)
        nat = native.view(Bc, 5, 5)
        mm = mask_ctx.view(Bc, 5, 5)
        qt = self._qtype.view(Bc, 5)
        logp, nat_logp = self.head(zz, nat, mm, qt, warmup_scale=self.warmup_scale)
        self.last_native_log_probs = nat_logp[:, :, :K].reshape(B, K).float()
        self.last_joint_probs = None
        return logp[:, :, :K].reshape(B, K, 1).float()


def _hook(module, args, kwargs):
    qtype = kwargs.get("qtype")
    mask = kwargs.get("marker_mask")
    if qtype is None and len(args) > 4:
        qtype = args[4]
    if mask is None and len(args) > 3:
        mask = args[3]
    if qtype is not None and hasattr(module.scorer, "set_context"):
        module.scorer.set_context(qtype, mask)


def build_model(base_model, kind, seed, device):
    model, tok, cfg = load_checkpoint(str(base_model))
    if kind in ("qw_v21_noz", "classical_match_3078", "classical_match_4103",
                "classical_diff_highsnr"):
        old = model.scorer
        d_model = int(model.encoder.config.hidden_size)
        if kind == "qw_v21_noz":
            head = QWv21XYDetuningHead(
                d_model=d_model, init_t=0.08, t_max=0.20, use_detuning=False)
        elif kind in ("classical_match_3078", "classical_diff_highsnr"):
            head = ClassicalMatchHead(d_model=d_model, single_linear=True)
        else:
            head = ClassicalMatchHead(d_model=d_model, single_linear=False)
        model.scorer = HeadScorer(old, head)
        model.register_forward_pre_hook(_hook, with_kwargs=True)
    elif kind in ("qw_v2_nophase", "qw_v2_full", "qw_v2_highsnr",
                  "qw_v2_highsnr_nophase", "qw_v2_highsnr_scoreonly"):
        old = model.scorer
        highsnr = kind in ("qw_v2_highsnr", "qw_v2_highsnr_nophase")
        if kind == "qw_v2_highsnr_scoreonly":
            highsnr = True
            t_max = [0.0, 0.08, 0.0]
            t_min = [0.0, 0.02, 0.0]
        else:
            t_max = ([0.05, 0.08, 0.08] if highsnr else 0.15)
            t_min = (0.02 if highsnr else 0.0)
        model.scorer = QWv2Scorer(
            old, d_model=int(model.encoder.config.hidden_size),
            use_phase=(kind in ("qw_v2_full", "qw_v2_highsnr",
                                "qw_v2_highsnr_scoreonly")), use_sem_graph=True,
            init_t=0.04,
            t_max=t_max, t_min=t_min)
        model.register_forward_pre_hook(_hook, with_kwargs=True)
    elif kind != "native":
        old = model.scorer
        no_ent = kind == "qcase_noent"
        head_kind = "qcase" if kind == "qcase_noent" else kind
        model.scorer = CaseScorer(old, d_model=int(model.encoder.config.hidden_size),
                                  kind=head_kind, no_ent=no_ent)
        model.register_forward_pre_hook(_hook, with_kwargs=True)
    model = model.to(device)
    model.train()
    if hasattr(model, "act_head"):
        for p in model.act_head.parameters():
            p.requires_grad_(False)
        model.act_head.eval()
    return model, tok, cfg


def case_auc(conf, correct):
    order = np.argsort(-conf, kind="mergesort")
    c = correct[order].astype(np.float64)
    return float(np.mean(1.0 - np.cumsum(c) / np.arange(1, len(c) + 1)))


def case_auc_expected(conf, correct):
    """Tie-aware expected case AURC under uniformly random within-tie order."""
    order = np.argsort(-conf, kind="mergesort")
    c_sorted = correct[order].astype(np.float64)
    conf_sorted = np.asarray(conf)[order]
    total = 0.0
    prev = 0
    prev_correct = 0.0
    n = len(c_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and conf_sorted[j] == conf_sorted[i]:
            j += 1
        m = j - i
        c = float(c_sorted[i:j].sum())
        for r in range(prev + 1, prev + m + 1):
            exp = prev_correct + (r - prev) * c / m
            total += 1.0 - exp / r
        prev_correct += c
        prev = j
        i = j
    return float(total / n) if n else float("nan")


def eval_model(model, tok, items, device, max_len, head_max_len, batch_cases=2):
    model.eval()
    recs = []
    joint_list = []
    marg_list = []
    with torch.no_grad():
        for start in range(0, len(items), batch_cases * 5):
            chunk = items[start:start + batch_cases * 5]
            batch = collate_items([[encode_item(tok, it, max_len, head_max_len) for it in chunk]],
                                  tok.pad_token_id)
            logits = _forward(model, batch, device, amp=False, detach_encoder=False).float()
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            qtype = batch["qtype"].to(device)
            # joint distribution
            jp = getattr(model.scorer, "last_joint_probs", None)
            if jp is None:
                p = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
                Kcur = p.shape[-1]
                if Kcur < 5:
                    p = F.pad(p, (0, 5 - Kcur))
                Bc = logits.shape[0] // 5
                pc = p.view(Bc, 5, 5)
                jp = torch.einsum("za,zb,zc,zd,ze->zabcde",
                                  pc[:, 0], pc[:, 1], pc[:, 2], pc[:, 3], pc[:, 4])
            p_model = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
            if p_model.shape[-1] < 5:
                p_model = F.pad(p_model, (0, 5 - p_model.shape[-1]))
            marg_list.append(p_model.reshape(-1, 5, 5).detach().cpu())
            joint_list.append(jp.detach().cpu())
            for b in range(logits.shape[0]):
                recs.append((int(qtype[b].item()), logits[b].cpu().numpy(),
                             target[b].cpu().numpy(), int(mask[b].sum().item())))
    return recs, joint_list, torch.cat(marg_list, dim=0)


def phase_std(model, tok, items, device, max_len, head_max_len, batch_cases=2):
    """Standard deviation of learned phases over valid question-option slots."""
    head = getattr(model.scorer, "head", None)
    if head is None or not hasattr(head, "last_phi"):
        return None
    was_training = model.training
    model.eval()
    vals = []
    with torch.no_grad():
        for start in range(0, len(items), batch_cases * 5):
            chunk = items[start:start + batch_cases * 5]
            batch = collate_items([[encode_item(tok, it, max_len, head_max_len) for it in chunk]],
                                  tok.pad_token_id)
            _forward(model, batch, device, amp=False, detach_encoder=False)
            phi = getattr(head, "last_phi", None)
            pmask = getattr(head, "last_phi_mask", None)
            if phi is not None and pmask is not None:
                vals.append(phi[pmask].detach().cpu().flatten())
    if was_training:
        model.train()
        if hasattr(model, "act_head"):
            model.act_head.eval()
    return float(torch.cat(vals).std()) if vals else None


def summarize_arm(dev_recs, calib_recs, dev_joints, T_soft, T_hard):
    raw = metrics_for_records(dev_recs, [1.0, 1.0, 1.0])
    soft_recs = [(q, np.asarray(z) / float(T_soft[int(q)]), t, k) for q, z, t, k in dev_recs]
    hard_recs = [(q, np.asarray(z) / float(T_hard[int(q)]), t, k) for q, z, t, k in dev_recs]
    soft = metrics_for_records(soft_recs, [1.0, 1.0, 1.0])
    hard = metrics_for_records(hard_recs, [1.0, 1.0, 1.0])
    jp = torch.cat(dev_joints, dim=0)
    preds = torch.zeros((jp.shape[0], 5), dtype=torch.long)
    conf = torch.zeros(jp.shape[0])
    for i in range(jp.shape[0]):
        c, idx = jp[i].reshape(-1).max(dim=0)
        conf[i] = c
        for m in range(4, -1, -1):
            preds[i, m] = int(idx) % 5
            idx = int(idx) // 5
    gold = torch.tensor([[int(np.argmax(r[2])) for r in dev_recs[i * 5:(i + 1) * 5]]
                         for i in range(jp.shape[0])])
    exact = (preds == gold).all(dim=1).float()
    bias = None
    # signed bias on hard-calibrated marginal probs
    confs, hits = [], []
    for q, z, t, k in hard_recs:
        p = np.exp(np.asarray(z[:k]) - np.max(np.asarray(z[:k])))
        p = p / p.sum()
        confs.append(float(p.max()))
        hits.append(float(p.argmax() == np.argmax(t[:k])))
    bias = float(np.mean(confs) - np.mean(hits))
    conf_np = conf.numpy()
    conf_counts = np.unique(conf_np, return_counts=True)[1]
    tie_frac = float(conf_counts[conf_counts > 1].sum() / len(conf_np)) if len(conf_np) else 0.0
    return {
        "raw_macro": float(raw["macro_primary"]), "raw_acc": float(raw["overall"]["accuracy"]),
        "raw_nll": float(raw["overall"]["nll"]), "raw_ece": float(raw["overall"]["ece"]),
        "soft_nll": float(soft["overall"]["nll"]), "soft_brier": float(soft["overall"]["brier_soft"]),
        "soft_rps": float(soft["by_type"]["score"]["rps"]),
        "hard_nll": float(hard["overall"]["nll"]), "hard_ece": float(hard["overall"]["ece"]),
        "hard_bias": bias, "case_exact": float(exact.mean()),
        "case_aurc": float(case_auc(conf.numpy(), exact.numpy())),
        "case_aurc_expected": float(case_auc_expected(conf_np, exact.numpy())),
        "case_conf_nunique": int(len(np.unique(conf_np))),
        "case_conf_tie_frac": tie_frac,
        "choice_acc": float(raw["by_type"]["choice"]["accuracy"]),
        "score_qwk": float(raw["by_type"]["score"]["qwk"]),
        "noul_acc": float(raw["by_type"]["noul"]["accuracy"]),
    }


def per_case_sufficient(dev_recs, dev_joints):
    """Per-case sufficient statistics for case-level bootstrap CIs."""
    jp = torch.cat(dev_joints, dim=0)
    cases = []
    score_k = max([int(r[3]) for r in dev_recs if int(r[0]) == 1] or [5])
    for i in range(jp.shape[0]):
        rows = dev_recs[i * 5:(i + 1) * 5]
        choice_n = choice_ok = noul_n = noul_ok = 0
        overall_n = overall_ok = 0
        nll_sum = 0.0
        score_conf = np.zeros((5, 5), dtype=int)
        for q, z, t, k in rows:
            zz = np.asarray(z, dtype=np.float64)[:k]
            tt = np.asarray(t, dtype=np.float64)[:k]
            pred = int(np.argmax(zz))
            gold = int(np.argmax(tt))
            logits = zz - zz.max()
            p = np.exp(logits) / np.exp(logits).sum()
            nll_sum += float(-np.sum(tt * np.log(np.clip(p, 1e-12, 1.0))))
            overall_n += 1
            overall_ok += int(pred == gold)
            if int(q) == 0:
                choice_n += 1
                choice_ok += int(pred == gold)
            elif int(q) == 2:
                noul_n += 1
                noul_ok += int(pred == gold)
            elif int(q) == 1:
                score_conf[gold, pred] += 1
        conf, idx = jp[i].reshape(-1).max(dim=0)
        preds = []
        idx = int(idx)
        for _ in range(5):
            preds.append(idx % 5)
            idx //= 5
        preds = preds[::-1]
        gold = [int(np.argmax(np.asarray(r[2]))) for r in rows]
        cases.append({
            "case_index": i,
            "overall_n": overall_n,
            "overall_correct": overall_ok,
            "nll_sum": nll_sum,
            "choice_n": choice_n,
            "choice_correct": choice_ok,
            "noul_n": noul_n,
            "noul_correct": noul_ok,
            "score_conf": score_conf.tolist(),
            "score_k": int(score_k),
            "case_exact": float(all(p == g for p, g in zip(preds, gold))),
            "case_conf": float(conf),
        })
    return cases


def train_one(model, tok, items, cases, seed, epochs, device, max_len, head_max_len, lr=2.5e-5,
              loss_mode="joint", dev_items=None, feature_callback=None,
              epoch_callback=None, eval_epochs=(4, 6, 8), anchor_mu=0.25, other_lr=1e-4,
              amp=False, grad_checkpoint=False):
    if grad_checkpoint:
        if hasattr(model.encoder, "gradient_checkpointing_enable"):
            model.encoder.gradient_checkpointing_enable()
        if hasattr(model, "head_checkpointing"):
            model.head_checkpointing = True
    # optimizer groups
    if loss_mode in ("qw_v2", "qw_v21", "qw_v2_highsnr", "classical_highsnr"):
        head = model.scorer.head
        head_ids = {id(p) for p in head.parameters()}
        enc, other = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad or id(p) in head_ids:
                continue
            if n.startswith("encoder."):
                enc.append(p)
            else:
                other.append(p)
        groups = [{"params": other, "lr": other_lr}]
        if enc:
            groups.insert(0, {"params": enc, "lr": lr})
        if loss_mode == "qw_v2":
            groups += head.optimizer_param_groups(phase_lr=2e-4, scalar_lr=1e-3, phase_wd=0.1)
        elif loss_mode == "qw_v2_highsnr":
            groups += head.optimizer_param_groups(phase_lr=2e-3, scalar_lr=1e-3, phase_wd=0.0,
                                                  beta_lr=2e-3)
        else:
            groups += head.optimizer_param_groups(head_lr=1e-3, scalar_lr=5e-3, head_wd=0.1)
    else:
        enc, other, special = [], [], []
        adapter = getattr(getattr(model, "scorer", None), "adapter", None)
        adapter_nodecay = []
        if adapter is not None:
            for n, p in adapter.named_parameters():
                if p.requires_grad and (n == "alpha" or n.endswith(".theta") or n == "mix"
                                       or n.endswith("mid.weight")):
                    adapter_nodecay.append(p)
        nodecay_ids = {id(p) for p in adapter_nodecay}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in nodecay_ids:
                continue
            if n.startswith("encoder."):
                enc.append(p)
            elif any(s in n for s in ("t_param", "alpha_topo", "j_scale", "log_tau", "beta_param",
                                      "eps", "topo_scale")):
                special.append(p)
            else:
                other.append(p)
        groups = [{"params": other, "lr": other_lr}]
        if enc:
            groups.insert(0, {"params": enc, "lr": lr})
        if special:
            groups.append({"params": special, "lr": 1e-2, "weight_decay": 0.0})
        if adapter_nodecay:
            groups.append({"params": adapter_nodecay, "lr": other_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler() if (amp and device.type == "cuda") else None
    updates_per_epoch = math.ceil(len(cases) / 2 / 6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, updates_per_epoch * epochs), eta_min=1e-6)
    n_cases = len(cases)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def _val_nll():
        if dev_items is None:
            return None
        recs, _, _ = eval_model(model, tok, dev_items, device, max_len, head_max_len)
        raw = metrics_for_records(recs, [1.0, 1.0, 1.0])
        return float(raw["overall"]["nll"])

    def _trace(label, epoch, warmup):
        if loss_mode not in ("qw_v2", "qw_v2_highsnr"):
            return
        head = model.scorer.head
        with torch.no_grad():
            t_eff = head.effective_t(warmup).detach().cpu().tolist()
            t_eff_unit = head.effective_t(1.0).detach().cpu().tolist()
            beta_sem = (0.9 * torch.tanh(head.beta_sem_raw)).detach().cpu().item() if hasattr(head, "beta_sem_raw") else None
            slope = float(head.score_chiral_slope.detach().cpu()) if hasattr(head, "score_chiral_slope") else None
            slope_tanh = float(torch.tanh(head.score_chiral_slope).detach().cpu()) if hasattr(head, "score_chiral_slope") else None
        val_nll = _val_nll()
        std_phi = phase_std(model, tok, dev_items, device, max_len, head_max_len) if dev_items is not None else None
        print("TRACE", json.dumps({
            "label": label, "seed": seed, "epoch": epoch, "warmup_scale": warmup,
            "t_eff": t_eff, "t_eff_unit": t_eff_unit, "beta_sem": beta_sem,
            "score_chiral_slope": slope, "score_chiral_slope_tanh": slope_tanh,
            "val_nll": val_nll, "std_phi": std_phi,
        }, ensure_ascii=False), flush=True)
        model.train()
        if hasattr(model, "act_head"):
            model.act_head.eval()

    for epoch in range(epochs):
        if loss_mode == "qw_v21":
            warmup = 0.0 if epoch < 1 else 1.0
        else:
            warmup = 0.0 if epoch < 2 else min(1.0, (epoch - 1) / 2.0)
        if loss_mode in ("qw_v2", "qw_v21", "qw_v2_highsnr", "classical_highsnr"):
            model.scorer.set_warmup_scale(warmup)
            if loss_mode in ("qw_v2", "qw_v2_highsnr") and epoch in (0, 2, 5):
                _trace(f"Epoch {epoch}", epoch, warmup)
        order = make_epoch_case_order(n_cases, seed, epoch)
        model.train()
        if hasattr(model, "act_head"):
            model.act_head.eval()
        epoch_t0 = time.time()
        opt.zero_grad(set_to_none=True)
        sigma = sigma_at(epoch, epochs, 0.4, 0.1)
        total, steps = 0.0, 0
        for start in range(0, n_cases, 2):
            ids = order[start:start + 2]
            chunk = []
            for ci in ids:
                chunk.extend(items[int(ci) * 5:int(ci) * 5 + 5])
            batch = collate_items([[encode_item(tok, it, max_len, head_max_len) for it in chunk]],
                                  tok.pad_token_id)
            logits = _forward(model, batch, device, amp=amp, detach_encoder=False).float()
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            qtype = batch["qtype"].to(device)
            rng_cpu = torch.get_rng_state() if (loss_mode in ("qw_v2", "qw_v21", "qw_v2_highsnr", "classical_highsnr") and warmup > 0.0) else None
            rng_cuda = (torch.cuda.get_rng_state() if (loss_mode in ("qw_v2", "qw_v21", "qw_v2_highsnr", "classical_highsnr") and warmup > 0.0
                                                        and torch.cuda.is_available()) else None)
            loss = rlcd_loss(logits, target, mask, qtype, sigma, 4, 0.75, 1.0)
            jp = getattr(model.scorer, "last_joint_probs", None)
            if loss_mode in ("qw_v2", "qw_v21", "qw_v2_highsnr", "classical_highsnr"):
                nat_logp = getattr(model.scorer, "last_native_log_probs", None)
                # During warmup the QW head is inactive; use the single native
                # RLCD. During the active phase use common random numbers for
                # the QW and native branches so the anchor does not buy a
                # free 2x Monte-Carlo variance reduction.
                if warmup > 0.0:
                    if nat_logp is None:
                        raise RuntimeError("QW anchor loss requires last_native_log_probs")
                    torch.set_rng_state(rng_cpu)
                    if rng_cuda is not None:
                        torch.cuda.set_rng_state(rng_cuda)
                    loss_nat = rlcd_loss(nat_logp, target, mask, qtype, sigma, 4, 0.75, 1.0)
                    if loss_mode == "qw_v2":
                        mu = 0.5
                    elif loss_mode in ("qw_v2_highsnr", "classical_highsnr"):
                        mu = 0.10
                    else:
                        mu = anchor_mu
                    loss = (1.0 - mu) * loss + mu * loss_nat
            elif loss_mode == "joint_native":
                p = torch.softmax(logits, dim=-1)
                if p.shape[-1] < 5:
                    p = F.pad(p, (0, 5 - p.shape[-1]))
                Bc = p.shape[0] // 5
                pc = p.view(Bc, 5, 5)
                jn = torch.einsum("za,zb,zc,zd,ze->zabcde",
                                  pc[:, 0], pc[:, 1], pc[:, 2], pc[:, 3], pc[:, 4])
                t5 = target
                if t5.shape[-1] < 5:
                    t5 = F.pad(t5, (0, 5 - t5.shape[-1]))
                loss = loss + 0.15 * joint_born_nll_loss(jn, t5.view(-1, 5, 5))
            elif loss_mode == "softce075":
                loss = loss + 0.75 * soft_ce_loss(logits, target, mask)
            elif loss_mode == "joint" and jp is not None:
                t5 = target
                if t5.shape[-1] < 5:
                    t5 = F.pad(t5, (0, 5 - t5.shape[-1]))
                loss = loss + 0.15 * joint_born_nll_loss(jp, t5.view(-1, 5, 5))
            loss = loss / min(6, max(1, n_cases // 2 - start))
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            steps += 1
            if steps % 6 == 0 or start + 2 >= n_cases:
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            total += float(loss.item()) * min(6, max(1, n_cases // 2 - start))
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"EPOCH {epoch+1}/{epochs} loss={total/max(1,n_cases//2):.5f} "
              f"time={time.time()-epoch_t0:.2f}s peak_vram={peak:.2f}GB", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if feature_callback is not None and (epoch + 1) in (4, 8):
            feature_callback(epoch + 1, model)
        if epoch_callback is not None and (epoch + 1) in eval_epochs:
            epoch_callback(epoch + 1, model)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if loss_mode in ("qw_v2", "qw_v2_highsnr"):
        _trace(f"Epoch {epochs}", epochs, model.scorer.warmup_scale)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["v24", "v25"], required=True)
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--base-model", default="/root/autodl-tmp/QML-laya/model")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/QML-laya/data/typed_decisions_jsonl")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/QML-laya/results/step_b1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--attribution", action="store_true")
    ap.add_argument("--clampcheck", action="store_true")
    ap.add_argument("--classicaldiff", action="store_true")
    ap.add_argument("--classicalmatched", action="store_true")
    ap.add_argument("--classicalraw", action="store_true")
    ap.add_argument("--qwprobe", action="store_true")
    ap.add_argument("--qwv2stage1", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--n-cases", type=int, default=250)
    ap.add_argument("--per-case", action="store_true")
    ap.add_argument("--arms", default=None, help="comma-separated arm override for repro checks")
    ap.add_argument("--legacy-rng", action="store_true", help="do not reseed at each (seed, arm) entry")
    ap.add_argument("--deterministic", action="store_true", help="enable deterministic CUDA kernels")
    ap.add_argument("--force-math-sdp", action="store_true", help="force math SDPA without strict determinism")
    args = ap.parse_args()
    if args.deterministic:
        set_deterministic()
    elif args.force_math_sdp:
        force_math_sdp()
    if args.legacy_rng:
        # Exact pre-fix global seed block (no per-arm reset, no CUDA manual seed call).
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
    else:
        reset_arm_seed(0)
    device = torch.device(args.device)
    rows = read_data(str(Path(args.data_dir) / "train.jsonl"))
    dev_rows = read_data(str(Path(args.data_dir) / "dev.jsonl"))
    calib_rows = read_data(str(Path(args.data_dir) / "calib.jsonl"))
    by_wf = {}
    for i, r in enumerate(rows):
        by_wf.setdefault(r["workflow"], []).append(i)
    rng = np.random.default_rng(20261221)
    selected = []
    wfs = sorted(by_wf)
    base_n, rem = args.n_cases // len(wfs), args.n_cases % len(wfs)
    for wi, wf in enumerate(wfs):
        idxs = by_wf[wf]
        take = base_n + (1 if wi < rem else 0)
        perm = rng.permutation(len(idxs))[:take]
        selected.extend(idxs[int(i)] for i in perm)
    selected_rows = [rows[i] for i in selected]
    print("selected cases", len(selected_rows), "workflows", {w: sum(1 for r in selected_rows if r["workflow"] == w) for w in wfs}, flush=True)
    # Load tokenizer/config once from base.
    _, tok, cfg = load_checkpoint(args.base_model)
    train_items, skipped = items_from_rows(tok, selected_rows, args.max_len, args.head_max_len)
    dev_items, _ = items_from_rows(tok, dev_rows, args.max_len, args.head_max_len)
    calib_items, _ = items_from_rows(tok, calib_rows, args.max_len, args.head_max_len)
    assert len(train_items) == len(selected_rows) * 5, (len(train_items), len(selected_rows))
    print("train items", len(train_items), "dev", len(dev_items), "calib", len(calib_items), flush=True)
    if args.confirm:
        arms = ["native", "native_clamped_joint", "classical_diff_joint", "qcase_noent"]
    elif args.qwv2stage1:
        arms = ["native", "qcase_noent", "qw_v2_nophase", "qw_v2_full"]
    elif args.qwprobe:
        arms = ["qcase_noent"]
    elif args.classicalmatched:
        arms = ["classical_diff_matched_joint"]
    elif args.classicalraw:
        arms = ["classical_diff_rawinit_joint"]
    elif args.classicaldiff:
        arms = ["classical_diff_joint", "classical_diff_exactsoftce"]
    elif args.clampcheck:
        arms = ["native_clamped_joint", "qcase_noent_exactsoftce"]
    elif args.attribution:
        arms = ["native_softce", "qcase_noent_l0"]
    else:
        arms = (["native", "crf", "qcase", "qcase_noent"] if args.variant == "v24"
                else ["native", "crf", "cd", "qcase"])
    if args.arms:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out = {}
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        out[str(seed)] = {}
        for arm in arms:
            if not args.legacy_rng:
                reset_arm_seed(seed)
            kind = {"native_softce": "native", "qcase_noent_l0": "qcase_noent"}.get(arm, arm)
            kind = {"native_clamped_joint": "native", "qcase_noent_exactsoftce": "qcase_noent"}.get(arm, kind)
            kind = {
                "classical_diff_joint": "classical_diff",
                "classical_diff_exactsoftce": "classical_diff",
                "classical_diff_matched_joint": "classical_diff_matched",
                "classical_diff_matched_exactsoftce": "classical_diff_matched",
                "classical_diff_rawinit_joint": "classical_diff_rawinit",
            }.get(arm, kind)
            loss_mode = {"native_softce": "softce075", "qcase_noent_l0": "rlcd_only",
                         "native_clamped_joint": "joint_native",
                         "qcase_noent_exactsoftce": "softce075",
                         "classical_diff_exactsoftce": "softce075",
                         "classical_diff_matched_exactsoftce": "softce075",
                         "qw_v2_nophase": "qw_v2",
                         "qw_v2_full": "qw_v2",
                         "qw_v2_highsnr": "qw_v2_highsnr"}.get(arm, "joint")
            model, tok, cfg = build_model(args.base_model, kind, seed, device)
            # Head construction consumes the global torch RNG; reset again so
            # every arm enters training with the same dropout/noise stream.
            if not args.legacy_rng:
                reset_arm_seed(seed)
            model = train_one(model, tok, train_items, list(range(len(selected_rows))),
                              seed, args.epochs, device, args.max_len, args.head_max_len,
                              loss_mode=loss_mode, dev_items=dev_items)
            # probability tensors for calibration
            dev_recs, dev_joints, dev_marg = eval_model(
                model, tok, dev_items, device, args.max_len, args.head_max_len)
            calib_recs, calib_joints, calib_m = eval_model(
                model, tok, calib_items, device, args.max_len, args.head_max_len)
            # pad probs to 5 options; targets are 100x5x5
            targets_cal = torch.tensor([[np.pad(np.asarray(r[2]), (0, 5 - len(r[2]))) for r in calib_recs[i*5:(i+1)*5]] for i in range(100)])
            mask_cal = torch.tensor([[np.arange(5) < r[3] for r in calib_recs[i*5:(i+1)*5]] for i in range(100)])
            qt_cal = torch.tensor([[r[0] for r in calib_recs[i*5:(i+1)*5]] for i in range(100)])
            T_soft = fit_temperature_matched(calib_m, targets_cal, mask_cal, qt_cal, mode="soft")
            T_hard = fit_temperature_matched(calib_m, targets_cal, mask_cal, qt_cal, mode="hard")
            metrics = summarize_arm(dev_recs, calib_recs, dev_joints, T_soft, T_hard)
            if hasattr(model.scorer, "head"):
                head = model.scorer.head
                diag = {}
                for pname in ("t_param", "alpha_topo", "eps", "topo_scale"):
                    if hasattr(head, pname):
                        diag[pname] = float(getattr(head, pname).detach().cpu())
                if hasattr(head, "log_tau"):
                    diag["log_tau"] = [float(x) for x in head.log_tau.detach().cpu()]
                if "eps" in diag:
                    diag["eps_eff"] = float(F.softplus(head.eps).detach().cpu())
                if "topo_scale" in diag:
                    diag["topo_scale_eff"] = float(F.softplus(head.topo_scale).detach().cpu())
                if "eps_eff" in diag and "topo_scale_eff" in diag:
                    diag["diffusion_rate"] = diag["eps_eff"] * diag["topo_scale_eff"]
                if diag:
                    print("PARAMS", seed, arm, json.dumps(diag, ensure_ascii=False), flush=True)
            if args.per_case:
                case_dir = Path(args.out_dir) / "per_case"
                case_dir.mkdir(parents=True, exist_ok=True)
                case_path = case_dir / f"n{args.n_cases}_seed{seed}_{arm}.json"
                case_path.write_text(json.dumps({
                    "seed": seed, "arm": arm, "n_cases": args.n_cases,
                    "cases": per_case_sufficient(dev_recs, dev_joints),
                }), encoding="utf-8")
            out[str(seed)][arm] = metrics
            print("DONE", args.variant, seed, arm, json.dumps(metrics, ensure_ascii=False), flush=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    name = (f"step_b1_confirm_{args.n_cases}.json" if args.confirm else
            "step_b1_qwv2_stage1.json" if args.qwv2stage1 else
            f"step_b1_classicalmatched_{args.n_cases}.json" if args.classicalmatched else
            "step_b1_classicalraw.json" if args.classicalraw else
            "step_b1_qwprobe.json" if args.qwprobe else
            "step_b1_classicaldiff.json" if args.classicaldiff else
            "step_b1_clampcheck.json" if args.clampcheck else
            "step_b1_attr.json" if args.attribution else f"step_b1_{args.variant}.json")
    (Path(args.out_dir) / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("STEP_B1_DONE", args.variant,
          "confirm" if args.confirm else
          "qwv2stage1" if args.qwv2stage1 else
          "qwprobe" if args.qwprobe else
          "classicalmatched" if args.classicalmatched else
          "classicalraw" if args.classicalraw else
          "classicaldiff" if args.classicaldiff else
          "clampcheck" if args.clampcheck else "attribution" if args.attribution else "", flush=True)


if __name__ == "__main__":
    main()
