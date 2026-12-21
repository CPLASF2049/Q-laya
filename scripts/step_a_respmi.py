"""
Step A-2 受控实验：残差耦合能量 (ΔPMI)、软保底线性熵门控、分题型演化角与双层 Q-Case。
- 严格零泄漏：PMI_gold 仅由 1,000 train cases 统计；PMI_nat 与全局标量仅在折内训练集 (160 OOS cases) 拟合。
- 零主干重训：直接读取已有 30-seed Native-continued 或 4-epoch Native 的 records.pt。
- 同时报告 Marginal 解码与 Joint MAP 解码指标，并输出残差结构诊断统计。
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score

QTYPE_MAP = {"choice": 0, "score": 1, "noul": 2}


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_qtype(qt):
    if isinstance(qt, (int, np.integer)):
        return int(qt)
    return QTYPE_MAP[str(qt)]


def extract_canonical_probs(q_meta, gold_probs):
    qtype = q_meta["type"]
    if qtype == "choice":
        vals = [float(gold_probs[k]) for k in q_meta["criteria"]]
    elif qtype == "score":
        n = len(q_meta["criteria"])
        if "0" in gold_probs:
            vals = [float(gold_probs[str(i)]) for i in range(n)]
        else:
            vals = [float(gold_probs[k]) for k in q_meta["criteria"]]
    elif qtype == "noul":
        vals = [float(gold_probs["false"]), float(gold_probs["true"])]
    else:
        raise ValueError(f"Unknown qtype: {qtype}")
    s = sum(vals)
    return [v / s for v in vals] if s > 0 else vals


def compute_pmi_matrix_from_soft_probs(Y_wf, ks, smooth_lam=0.02, clip_val=3.0):
    """
    从形状 [N, 5, 5] 的软概率数组按同比例均匀先验平滑计算每对题的 PMI 矩阵 [5, 5, 5, 5]。
    使用与样本量无关的混合权重 smooth_lam，消除 train 与 fold-train 样本量差异造成的平滑偏差。
    """
    N = Y_wf.shape[0]
    pmi_mat = np.zeros((5, 5, 5, 5), dtype=np.float32)
    for m in range(5):
        km = ks[m]
        pm_raw = Y_wf[:, m, :km].mean(axis=0)
        pm = (1.0 - smooth_lam) * pm_raw + smooth_lam / km
        for n in range(m + 1, 5):
            kn = ks[n]
            pn_raw = Y_wf[:, n, :kn].mean(axis=0)
            pn = (1.0 - smooth_lam) * pn_raw + smooth_lam / kn
            pmn_raw = np.einsum("za,zc->ac", Y_wf[:, m, :km], Y_wf[:, n, :kn]) / float(N)
            pmn = (1.0 - smooth_lam) * pmn_raw + smooth_lam / (km * kn)
            pmi = np.clip(np.log(pmn / np.outer(pm, pn)), -clip_val, clip_val)
            pmi_mat[m, n, :km, :kn] = pmi
            pmi_mat[n, m, :kn, :km] = pmi.T
    return pmi_mat


def pmi_mat_to_joint_tensor(pmi_mat):
    """将 [5, 5, 5, 5] 成对表展开为 [5, 5, 5, 5, 5] 联合能量张量。"""
    E = np.zeros((5, 5, 5, 5, 5), dtype=np.float32)
    for m in range(5):
        for n in range(m + 1, 5):
            shape = [1, 1, 1, 1, 1]
            shape[m], shape[n] = 5, 5
            E += pmi_mat[m, n].reshape(*shape)
    return E


def compute_train_gold_pmi(train_rows, smooth_lam=0.02, clip_val=3.0):
    by_wf = defaultdict(list)
    ks_by_wf = {}
    for row in train_rows:
        wf = row.get("meta", {}).get("workflow", row.get("workflow", "default"))
        qnames = list(row["questions"].keys())
        if len(qnames) != 5:
            continue
        ys = np.zeros((5, 5), dtype=np.float64)
        ks = []
        for m, qn in enumerate(qnames):
            vals = extract_canonical_probs(row["questions"][qn], row["gold"][qn]["probabilities"])
            ys[m, :len(vals)] = vals
            ks.append(len(vals))
        by_wf[wf].append(ys)
        ks_by_wf[wf] = ks

    gold_pmi_by_wf = {}
    gold_ejoint_by_wf = {}
    for wf, arr_list in by_wf.items():
        Y = np.stack(arr_list, axis=0)
        pmi_mat = compute_pmi_matrix_from_soft_probs(Y, ks_by_wf[wf], smooth_lam=smooth_lam, clip_val=clip_val)
        gold_pmi_by_wf[wf] = pmi_mat
        gold_ejoint_by_wf[wf] = pmi_mat_to_joint_tensor(pmi_mat)
    return gold_pmi_by_wf, gold_ejoint_by_wf, ks_by_wf


def build_case_tensors(records, meta_rows, gold_ejoint_by_wf, device):
    assert len(records) == len(meta_rows) * 5
    B = len(meta_rows)
    logits = torch.full((B, 5, 5), -1e9, dtype=torch.float32)
    targets = torch.zeros((B, 5, 5), dtype=torch.float32)
    mask = torch.zeros((B, 5, 5), dtype=torch.bool)
    qtypes = torch.zeros((B, 5), dtype=torch.long)
    E_marg = torch.zeros((B, 5, 5, 5, 5, 5), dtype=torch.float32)
    wfs = []

    for c_idx, row in enumerate(meta_rows):
        wf = row.get("meta", {}).get("workflow", row.get("workflow", "default"))
        wfs.append(wf)
        E_marg[c_idx] = torch.from_numpy(gold_ejoint_by_wf[wf])
        qnames = list(row["questions"].keys())
        for m in range(5):
            qt, lg, tgt, k = records[c_idx * 5 + m]
            lg = np.asarray(lg[:k], dtype=np.float32)
            tgt = np.asarray(tgt[:k], dtype=np.float32)
            canon = np.asarray(
                extract_canonical_probs(row["questions"][qnames[m]], row["gold"][qnames[m]]["probabilities"]),
                dtype=np.float32,
            )
            assert len(canon) == k and np.allclose(canon, tgt, atol=1e-3), (
                f"Option order mismatch at case {c_idx}, q {m}"
            )
            logits[c_idx, m, :k] = torch.from_numpy(lg)
            targets[c_idx, m, :k] = torch.from_numpy(tgt)
            mask[c_idx, m, :k] = True
            qtypes[c_idx, m] = normalize_qtype(qt)

    return (
        logits.to(device),
        targets.to(device),
        mask.to(device),
        qtypes.to(device),
        E_marg.to(device),
        wfs,
    )


def compute_fold_residual_energy(logits, mask, wfs, tr_indices, gold_pmi_by_wf, ks_by_wf,
                                 smooth_lam=0.02, clip_val=3.0):
    """
    严格仅在当前折训练集 tr_indices 上估计 Native 诱导的 PMI_nat，
    构造 ΔPMI = clip(PMI_gold - PMI_nat)，并映射回全部 B 个 case（验证折零泄漏）。
    """
    probs_np = torch.where(mask, torch.softmax(logits, dim=-1), torch.zeros_like(logits)).cpu().numpy()
    wf_tr_idx = defaultdict(list)
    for i in tr_indices:
        wf_tr_idx[wfs[i]].append(i)

    res_ejoint_by_wf = {}
    ratios = []
    for wf, idxs in wf_tr_idx.items():
        Y_nat = probs_np[idxs].astype(np.float64)
        pmi_nat = compute_pmi_matrix_from_soft_probs(Y_nat, ks_by_wf[wf], smooth_lam=smooth_lam, clip_val=clip_val)
        pmi_gold = gold_pmi_by_wf[wf]
        res_pmi = np.clip(pmi_gold - pmi_nat, -clip_val, clip_val)
        res_ejoint_by_wf[wf] = pmi_mat_to_joint_tensor(res_pmi)
        g_norm = float(np.linalg.norm(pmi_gold))
        if g_norm > 1e-8:
            ratios.append(float(np.linalg.norm(res_pmi)) / g_norm)

    E_res = torch.stack([torch.from_numpy(res_ejoint_by_wf[wf]) for wf in wfs], dim=0).to(logits.device)
    return E_res, float(np.mean(ratios)) if ratios else 0.0


def precompute_mixer_eig(mask, qtypes):
    """预计算度归一化混合器 H_m 的特征分解（float64 求解保证块对角与数值精度）。"""
    B, M, K = mask.shape
    device = mask.device
    idx = torch.arange(K, device=device)
    chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).double()
    complete = (~torch.eye(K, dtype=torch.bool, device=device)).double()
    topo = torch.where((qtypes == 1).view(B, M, 1, 1), chain.view(1, 1, K, K), complete.view(1, 1, K, K))
    valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).double()
    H = topo * valid_pair
    deg = H.sum(dim=-1, keepdim=True).clamp_min(1.0)
    H = H / torch.sqrt(deg * deg.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(H)  # [B, 5, 5], [B, 5, 5, 5]
    return evals.float(), evecs.to(torch.complex64)


def compute_entropy_norm(logits, mask):
    log_p0 = torch.log_softmax(logits, dim=-1)
    p0 = torch.where(mask, torch.exp(log_p0), torch.zeros_like(log_p0))
    ent = -torch.where(mask, p0 * log_p0, torch.zeros_like(log_p0)).sum(dim=-1)
    k_eff = mask.sum(dim=-1).clamp_min(2).float()
    return (ent / torch.log(k_eff)).clamp(0.0, 1.0)  # [B, 5]


def forward_crf_tensor(logits, mask, E_batch, gamma):
    B, _, K = logits.shape
    log_p0 = torch.where(mask, torch.log_softmax(logits, dim=-1), torch.full_like(logits, -1e9))
    log_joint = (
        log_p0[:, 0].view(B, K, 1, 1, 1, 1)
        + log_p0[:, 1].view(B, 1, K, 1, 1, 1)
        + log_p0[:, 2].view(B, 1, 1, K, 1, 1)
        + log_p0[:, 3].view(B, 1, 1, 1, K, 1)
        + log_p0[:, 4].view(B, 1, 1, 1, 1, K)
        + gamma * E_batch
    )
    log_Z = torch.logsumexp(log_joint.reshape(B, -1), dim=-1).view(B, 1, 1, 1, 1, 1)
    return torch.exp(log_joint - log_Z)


def forward_qcase_tensor(amp0, evals, evecs, E_batch, gammas, t_eff_layers):
    """
    支持 L=1 或 L=2 层的精确单激发子空间 Q-Case 前向，完全可微。
    gammas: list of scalar tensors (length L)
    t_eff_layers: list of [B, 5] tensors (length L)
    """
    B, _, K = amp0.shape
    psi = torch.einsum(
        "za,zb,zc,zd,ze->zabcde",
        amp0[:, 0], amp0[:, 1], amp0[:, 2], amp0[:, 3], amp0[:, 4]
    ).to(torch.complex64)

    E_c = E_batch.to(torch.complex64)
    for g, t_eff in zip(gammas, t_eff_layers):
        psi = psi * torch.exp(-1j * g * E_c)
        phase = torch.exp(-1j * t_eff.unsqueeze(-1) * evals)  # [B, 5, 5] complex64
        U_all = torch.einsum("bmij,bmj,bmkj->bmik", evecs, phase, evecs)  # [B, 5, 5, 5]
        for m in range(5):
            x = psi.movedim(m + 1, -1).reshape(B, -1, K)
            x = torch.bmm(x, U_all[:, m].transpose(1, 2))
            psi = x.reshape(B, K, K, K, K, K).movedim(-1, m + 1)

    return psi.real.pow(2) + psi.imag.pow(2)


def joint_to_marginals(joint_probs, mask):
    margs = []
    for m in range(5):
        dims = tuple(d for d in range(1, 6) if d != m + 1)
        p_m = joint_probs.sum(dim=dims)
        p_m = torch.where(mask[:, m], p_m, torch.zeros_like(p_m))
        p_m = p_m / p_m.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        margs.append(p_m)
    return torch.stack(margs, dim=1)


def selection_loss(joint_probs, targets, mask, obj_type="marg_nll", lambda_joint=0.2):
    marg_probs = joint_to_marginals(joint_probs, mask)
    log_pm = torch.log(marg_probs.clamp_min(1e-12))
    marg_nll = torch.where(mask, -targets * log_pm, torch.zeros_like(targets)).sum(dim=-1).mean()
    if obj_type == "marg_nll":
        return marg_nll

    q_joint = torch.einsum(
        "za,zb,zc,zd,ze->zabcde",
        targets[:, 0], targets[:, 1], targets[:, 2], targets[:, 3], targets[:, 4]
    )
    log_pj = torch.log(joint_probs.clamp_min(1e-12))
    joint_nll = torch.where(q_joint > 1e-12, -q_joint * log_pj, torch.zeros_like(q_joint)).sum(
        dim=(1, 2, 3, 4, 5)
    ).mean()
    if obj_type == "joint_nll":
        return joint_nll
    return marg_nll + lambda_joint * joint_nll


def fit_fold_model(mode, logits_tr, targets_tr, mask_tr, qtypes_tr, evals_tr, evecs_tr, h_tr,
                   E_tr, obj_type="marg_nll", steps=80, lr=0.05, soft_beta=0.35):
    """在折内训练集上拟合 1-4 个标量参数，并与零参数基线比较，防止退化。"""
    device = logits_tr.device
    log_p0 = torch.log_softmax(logits_tr, dim=-1)
    amp0 = torch.where(mask_tr, torch.exp(0.5 * log_p0), torch.zeros_like(log_p0))

    with torch.no_grad():
        jp_zero = forward_crf_tensor(logits_tr, mask_tr, E_tr, torch.tensor(0.0, device=device))
        base_loss = float(selection_loss(jp_zero, targets_tr, mask_tr, obj_type).item())

    if mode == "crf":
        params = [torch.tensor(0.05, device=device, requires_grad=True)]
    elif mode in ("q_l1", "q_l1_soft"):
        params = [
            torch.tensor(0.15, device=device, requires_grad=True),
            torch.tensor(0.08, device=device, requires_grad=True),
        ]
    elif mode == "q_l1_pertype":
        params = [
            torch.tensor(0.15, device=device, requires_grad=True),
            torch.tensor([0.08, 0.08, 0.08], device=device, requires_grad=True),
        ]
    elif mode == "q_l2_soft":
        params = [
            torch.tensor(0.15, device=device, requires_grad=True),
            torch.tensor(0.06, device=device, requires_grad=True),
            torch.tensor(0.10, device=device, requires_grad=True),
            torch.tensor(0.06, device=device, requires_grad=True),
        ]
    elif mode == "q_noent_soft":
        params = [torch.tensor(0.05, device=device, requires_grad=True)]
    else:
        raise ValueError(mode)

    def _run(p_list):
        gate = soft_beta + (1.0 - soft_beta) * h_tr
        if mode == "crf":
            return forward_crf_tensor(logits_tr, mask_tr, E_tr, p_list[0])
        if mode == "q_l1":
            t_eff = p_list[1].expand_as(h_tr)
            return forward_qcase_tensor(amp0, evals_tr, evecs_tr, E_tr, [p_list[0]], [t_eff])
        if mode == "q_l1_soft":
            t_eff = p_list[1] * gate
            return forward_qcase_tensor(amp0, evals_tr, evecs_tr, E_tr, [p_list[0]], [t_eff])
        if mode == "q_l1_pertype":
            t_eff = p_list[1][qtypes_tr] * gate
            return forward_qcase_tensor(amp0, evals_tr, evecs_tr, E_tr, [p_list[0]], [t_eff])
        if mode == "q_l2_soft":
            return forward_qcase_tensor(
                amp0, evals_tr, evecs_tr, E_tr,
                [p_list[0], p_list[2]],
                [p_list[1] * gate, p_list[3] * gate],
            )
        if mode == "q_noent_soft":
            zero_g = torch.tensor(0.0, device=device)
            return forward_qcase_tensor(amp0, evals_tr, evecs_tr, E_tr, [zero_g], [p_list[0] * gate])

    opt = torch.optim.Adam(params, lr=lr)
    best_loss = base_loss
    best_params = [torch.zeros_like(p) for p in params]

    for _ in range(steps):
        opt.zero_grad()
        jp = _run(params)
        loss = selection_loss(jp, targets_tr, mask_tr, obj_type)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p in params:
                p.clamp_(-2.0, 2.0)
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_params = [p.detach().clone() for p in params]

    return best_params


@torch.no_grad()
def predict_fold_model(mode, params, logits_va, mask_va, qtypes_va, evals_va, evecs_va, h_va, E_va, soft_beta=0.35):
    device = logits_va.device
    log_p0 = torch.log_softmax(logits_va, dim=-1)
    amp0 = torch.where(mask_va, torch.exp(0.5 * log_p0), torch.zeros_like(log_p0))
    gate = soft_beta + (1.0 - soft_beta) * h_va

    if mode == "crf":
        return forward_crf_tensor(logits_va, mask_va, E_va, params[0])
    if mode == "q_l1":
        return forward_qcase_tensor(amp0, evals_va, evecs_va, E_va, [params[0]], [params[1].expand_as(h_va)])
    if mode == "q_l1_soft":
        return forward_qcase_tensor(amp0, evals_va, evecs_va, E_va, [params[0]], [params[1] * gate])
    if mode == "q_l1_pertype":
        return forward_qcase_tensor(amp0, evals_va, evecs_va, E_va, [params[0]], [params[1][qtypes_va] * gate])
    if mode == "q_l2_soft":
        return forward_qcase_tensor(
            amp0, evals_va, evecs_va, E_va,
            [params[0], params[2]],
            [params[1] * gate, params[3] * gate],
        )
    if mode == "q_noent_soft":
        zero_g = torch.tensor(0.0, device=device)
        return forward_qcase_tensor(amp0, evals_va, evecs_va, E_va, [zero_g], [params[0] * gate])
    raise ValueError(mode)


def compute_ece(confs, correct, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        sel = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(sel):
            ece += np.mean(sel) * abs(np.mean(correct[sel]) - np.mean(confs[sel]))
    return float(ece)


def compute_aurc(confs, correct):
    order = np.argsort(-confs, kind="mergesort")
    c_sorted = correct[order].astype(np.float64)
    ranks = np.arange(1, len(c_sorted) + 1, dtype=np.float64)
    return float(np.mean(1.0 - np.cumsum(c_sorted) / ranks))


def eval_joint_probs(joint_probs, targets, mask, qtypes, decode="marg"):
    B = joint_probs.shape[0]
    marg_probs = joint_to_marginals(joint_probs, mask)
    joint_conf, flat_idx = joint_probs.reshape(B, -1).max(dim=-1)

    if decode == "marg":
        preds = marg_probs.argmax(dim=-1)
    else:
        preds = torch.zeros((B, 5), dtype=torch.long, device=joint_probs.device)
        idx = flat_idx
        for m in range(4, -1, -1):
            preds[:, m] = idx % 5
            idx = idx // 5

    mp = marg_probs.cpu().numpy()
    pr = preds.cpu().numpy()
    jc = joint_conf.cpu().numpy()
    tg = targets.cpu().numpy()
    mk = mask.cpu().numpy()
    qt = qtypes.cpu().numpy()

    gold_idx = np.argmax(tg, axis=-1)
    correct_mat = (pr == gold_idx)
    case_exact = correct_mat.all(axis=1).astype(np.float64)

    nlls, dec_confs, dec_hits = [], [], []
    choice_hits, noul_hits, score_y, score_p = [], [], [], []
    for b in range(B):
        for m in range(5):
            k = int(mk[b, m].sum())
            p = np.clip(mp[b, m, :k], 1e-12, 1.0)
            y = tg[b, m, :k]
            nlls.append(float(-np.sum(y * np.log(p))))
            dec_confs.append(float(np.max(p)))
            dec_hits.append(float(correct_mat[b, m]))
            if qt[b, m] == 0:
                choice_hits.append(float(correct_mat[b, m]))
            elif qt[b, m] == 1:
                score_y.append(int(gold_idx[b, m]))
                score_p.append(int(pr[b, m]))
            else:
                noul_hits.append(float(correct_mat[b, m]))

    c_acc = float(np.mean(choice_hits))
    s_qwk = float(cohen_kappa_score(score_y, score_p, weights="quadratic"))
    n_acc = float(np.mean(noul_hits))
    return {
        "macro": (c_acc + s_qwk + n_acc) / 3.0,
        "overall": float(np.mean(correct_mat)),
        "qwk": s_qwk,
        "cem": float(np.mean(case_exact)),
        "nll": float(np.mean(nlls)),
        "ece": compute_ece(np.array(dec_confs), np.array(dec_hits)),
        "case_aurc": compute_aurc(jc, case_exact),
    }


def run_one_seed(logits, targets, mask, qtypes, E_marg, wfs, gold_pmi_by_wf, ks_by_wf,
                 obj_type="marg_nll", steps=80, lr=0.05, n_folds=5):
    B = logits.shape[0]
    evals, evecs = precompute_mixer_eig(mask, qtypes)
    h_norm = compute_entropy_norm(logits, mask)

    wf_idxs = defaultdict(list)
    for i, wf in enumerate(wfs):
        wf_idxs[wf].append(i)
    fold_id = np.zeros(B, dtype=int)
    for wf, idxs in wf_idxs.items():
        for r, i in enumerate(idxs):
            fold_id[i] = r % n_folds

    arm_specs = [
        ("CRF_MargPMI", "crf", "marg"),
        ("CRF_ResPMI", "crf", "res"),
        ("QCase_L1_ResPMI", "q_l1", "res"),
        ("QCase_L1_SoftGate", "q_l1_soft", "res"),
        ("QCase_L1_PerType", "q_l1_pertype", "res"),
        ("QCase_L2_ResPMI", "q_l2_soft", "res"),
        ("QCase_NoEnt", "q_noent_soft", "res"),
    ]

    with torch.no_grad():
        jp_base = forward_crf_tensor(logits, mask, E_marg, torch.tensor(0.0, device=logits.device))
    oof_jp = {name: torch.zeros_like(jp_base) for name, _, _ in arm_specs}
    res_ratios = []

    for f in range(n_folds):
        tr_list = [i for i in range(B) if fold_id[i] != f]
        va_list = [i for i in range(B) if fold_id[i] == f]
        tr = torch.tensor(tr_list, device=logits.device)
        va = torch.tensor(va_list, device=logits.device)

        E_res, r_ratio = compute_fold_residual_energy(
            logits, mask, wfs, tr_list, gold_pmi_by_wf, ks_by_wf
        )
        res_ratios.append(r_ratio)

        for name, mode, e_src in arm_specs:
            E_use = E_marg if e_src == "marg" else E_res
            best_p = fit_fold_model(
                mode, logits[tr], targets[tr], mask[tr], qtypes[tr],
                evals[tr], evecs[tr], h_norm[tr], E_use[tr],
                obj_type=obj_type, steps=steps, lr=lr,
            )
            oof_jp[name][va] = predict_fold_model(
                mode, best_p, logits[va], mask[va], qtypes[va],
                evals[va], evecs[va], h_norm[va], E_use[va],
            )

    out = {"Base": {
        "marg": eval_joint_probs(jp_base, targets, mask, qtypes, decode="marg"),
        "map": eval_joint_probs(jp_base, targets, mask, qtypes, decode="map"),
    }}
    for name, _, _ in arm_specs:
        out[name] = {
            "marg": eval_joint_probs(oof_jp[name], targets, mask, qtypes, decode="marg"),
            "map": eval_joint_probs(oof_jp[name], targets, mask, qtypes, decode="map"),
        }
    return out, float(np.mean(res_ratios))


def print_summary_table(agg, decode_key, title):
    print(f"\n=== {title} (decode={decode_key}) ===")
    header = f"{'Model':<19} {'Macro':>8} {'Overall':>8} {'QWK':>8} {'CaseEx':>8} {'NLL':>8} {'ECE':>8} {'CaseAURC':>9}"
    print(header)
    print("-" * len(header))
    arms = ["Base", "CRF_MargPMI", "CRF_ResPMI", "QCase_L1_ResPMI",
            "QCase_L1_SoftGate", "QCase_L1_PerType", "QCase_L2_ResPMI", "QCase_NoEnt"]
    for name in arms:
        d = agg[name][decode_key]
        print(
            f"{name:<19} {np.mean(d['macro']):8.4f} {np.mean(d['overall']):8.4f} "
            f"{np.mean(d['qwk']):8.4f} {np.mean(d['cem']):8.4f} {np.mean(d['nll']):8.4f} "
            f"{np.mean(d['ece']):8.4f} {np.mean(d['case_aurc']):9.4f}"
        )

    print(f"\nPaired Deltas vs Base (decode={decode_key}, mean +/- seed SD):")
    for name in arms[1:]:
        dm = np.array(agg[name][decode_key]["macro"]) - np.array(agg["Base"][decode_key]["macro"])
        dc = np.array(agg[name][decode_key]["cem"]) - np.array(agg["Base"][decode_key]["cem"])
        dn = np.array(agg[name][decode_key]["nll"]) - np.array(agg["Base"][decode_key]["nll"])
        de = np.array(agg[name][decode_key]["ece"]) - np.array(agg["Base"][decode_key]["ece"])
        da = np.array(agg[name][decode_key]["case_aurc"]) - np.array(agg["Base"][decode_key]["case_aurc"])
        print(
            f"  {name:<18}: dMacro={dm.mean()*100:+.3f}pp (+/-{dm.std()*100:.3f}) | "
            f"dCaseEx={dc.mean()*100:+.3f}pp (+/-{dc.std()*100:.3f}) | "
            f"dNLL={dn.mean():+.5f} | dECE={de.mean():+.5f} | dCaseAURC={da.mean():+.5f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--calib-jsonl", required=True)
    ap.add_argument("--records-glob", required=True)
    ap.add_argument("--select-obj", default="marg_nll", choices=["marg_nll", "hybrid_nll", "joint_nll"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    gold_pmi_by_wf, gold_ejoint_by_wf, ks_by_wf = compute_train_gold_pmi(load_jsonl(args.train_jsonl))
    meta_200 = load_jsonl(args.dev_jsonl) + load_jsonl(args.calib_jsonl)
    paths = sorted(glob.glob(args.records_glob))
    assert paths, f"No records found: {args.records_glob}"

    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    all_ratios = []
    for idx, p in enumerate(paths):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        recs = list(obj["dev_records"]) + list(obj["calib_records"])
        logits, targets, mask, qtypes, E_marg, wfs = build_case_tensors(recs, meta_200, gold_ejoint_by_wf, device)
        res, ratio = run_one_seed(
            logits, targets, mask, qtypes, E_marg, wfs, gold_pmi_by_wf, ks_by_wf,
            obj_type=args.select_obj, steps=args.steps, lr=args.lr,
        )
        all_ratios.append(ratio)
        for name, d_dec in res.items():
            for dec_k, mdict in d_dec.items():
                for mk, mv in mdict.items():
                    agg[name][dec_k][mk].append(mv)
        if (idx + 1) % 5 == 0 or (idx + 1) == len(paths):
            print(f"[{idx + 1}/{len(paths)}] processed {p}")

    print(f"\nDiagnostic: mean ||dPMI||_F / ||PMI_gold||_F = {np.mean(all_ratios):.4f} "
          f"(select_obj={args.select_obj}, seeds={len(paths)})")
    print_summary_table(agg, "marg", "Step A-2 Results")
    print_summary_table(agg, "map", "Step A-2 Results")


if __name__ == "__main__":
    main()
