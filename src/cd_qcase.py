import math
import numpy as np
import torch
import torch.nn as nn


class ContextualResidualEnergyV23(nn.Module):
    """
    精简版上下文条件语义残差能量（Step B-1 / 25% 低数据防过拟合版）。
    - 保留 LayerNorm(d_model)，消除原始特征范数 ~69.4 导致的双线性塌缩；
    - 降维至 d_proj=16，移除 ctx_gate，大幅减少小样本参数量。
    """
    def __init__(self, d_model=1024, d_proj=16, init_scale=0.05):
        super().__init__()
        self.z_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_proj, bias=False)
        self.k_proj = nn.Linear(d_model, d_proj, bias=False)
        self.j_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.inv_sqrt_d = 1.0 / math.sqrt(d_proj)

        nn.init.normal_(self.q_proj.weight, std=0.05)
        nn.init.normal_(self.k_proj.weight, std=0.05)

    def forward(self, z, mask):
        """
        z: [B, 5, 5, d_model], mask: [B, 5, 5] bool
        返回 E_joint: [B, 5, 5, 5, 5, 5]
        """
        B, M, K, _ = z.shape
        assert M == 5 and K == 5
        z_n = self.z_norm(z) * mask.to(z.dtype).unsqueeze(-1)
        q = self.q_proj(z_n)  # [B, 5, K, d_proj]
        k = self.k_proj(z_n)  # [B, 5, K, d_proj]

        E_joint = z.new_zeros((B, K, K, K, K, K))
        for m in range(5):
            for n in range(m + 1, 5):
                j_mn = 0.5 * (
                    torch.bmm(q[:, m], k[:, n].transpose(1, 2))
                    + torch.bmm(q[:, n], k[:, m].transpose(1, 2)).transpose(1, 2)
                ) * self.inv_sqrt_d
                valid_mn = (mask[:, m].unsqueeze(2) & mask[:, n].unsqueeze(1)).to(z.dtype)
                j_mn = self.j_scale * j_mn * valid_mn

                shape = [B, 1, 1, 1, 1, 1]
                shape[m + 1] = K
                shape[n + 1] = K
                E_joint = E_joint + j_mn.view(*shape)
        return E_joint


class CDQCaseEntangledHead(nn.Module):
    """
    Digitized-Counterdiabatic Q-Case (CD-QCase) 端到端决策头：
    - 生成元 (-i * beta * G_m)_{ij} = beta * H_{ij} * (E_i - E_j) 严格实反对称；
    - 经对称 2 阶 Strang-Trotter 扫描施加严格实正交酉演化 exp(A_m)；
    - 消除 O(t^2) 盲目压平与 sin(gamma * dE) 相位折叠，且仅 1 个全局演化标量 beta。
    """
    def __init__(self, d_model=1024, d_proj=16, init_beta=0.05, init_scale=0.05, symmetric=True):
        super().__init__()
        self.symmetric = symmetric
        self.energy = ContextualResidualEnergyV23(d_model, d_proj, init_scale=init_scale)
        self.beta_param = nn.Parameter(torch.tensor(float(init_beta)))

    def optimizer_param_groups(self, base_lr=1e-4, q_lr=1e-2, weight_decay=1e-2):
        special_names = ("beta_param", "j_scale")
        q_special, decay, no_decay = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(s in name for s in special_names):
                q_special.append(p)
            elif name.endswith(".bias") or p.ndim == 1:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "lr": base_lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": base_lr, "weight_decay": 0.0},
            {"params": q_special, "lr": q_lr, "weight_decay": 0.0},
        ]

    @staticmethod
    def _build_mixer_matrix(mask, qtype_ids):
        """构建度归一化实对称混合器 H_m: [B, 5, 5, 5]。"""
        B, M, K = mask.shape
        device = mask.device
        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).float()
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).float()

        topo = torch.where((qtype_ids == 1).view(B, M, 1, 1), chain.view(1, 1, K, K), complete.view(1, 1, K, K))
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).float()
        H = topo * valid_pair
        deg = H.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return H / torch.sqrt(deg * deg.transpose(-1, -2))

    def forward(self, z, native_logits, mask, qtype_ids):
        """
        返回:
          marg_logits: [B, 5, 5] 精确偏迹边缘 log-prob（用于 RLCD 与校准指标）
          joint_probs: [B, 5, 5, 5, 5, 5] 联合玻恩分布（用于 JointBornNLL 与 Joint MAP）
        """
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e9)
        log_p0 = torch.log_softmax(masked_logits, dim=-1)
        amp0 = torch.where(mask, torch.exp(0.5 * log_p0), torch.zeros_like(log_p0))

        psi = torch.einsum(
            "za,zb,zc,zd,ze->zabcde",
            amp0[:, 0], amp0[:, 1], amp0[:, 2], amp0[:, 3], amp0[:, 4],
        )  # [B, 5, 5, 5, 5, 5] float32

        E_joint = self.energy(z, mask)  # [B, 5, 5, 5, 5, 5]
        H_mix = self._build_mixer_matrix(mask, qtype_ids)  # [B, 5, 5, 5]

        if self.symmetric:
            schedule = [(0, 0.5), (1, 0.5), (2, 0.5), (3, 0.5), (4, 1.0),
                        (3, 0.5), (2, 0.5), (1, 0.5), (0, 0.5)]
        else:
            schedule = [(m, 1.0) for m in range(5)]

        for m, w in schedule:
            step_beta = self.beta_param * w
            E_m = E_joint.movedim(m + 1, -1).reshape(B, 625, K)
            dE = E_m.unsqueeze(-1) - E_m.unsqueeze(-2)  # [B, 625, K, K]
            A = step_beta * H_mix[:, m].unsqueeze(1) * dE  # 严格反对称且 padding 行列为 0
            U_m = torch.linalg.matrix_exp(A)  # 严格实正交酉矩阵

            psi_m = psi.movedim(m + 1, -1).reshape(B, 625, K)
            psi_m = torch.matmul(U_m, psi_m.unsqueeze(-1)).squeeze(-1)
            psi = psi_m.reshape(B, K, K, K, K, K).movedim(-1, m + 1)

        joint_probs = psi.pow(2)
        marg_logits = []
        for m in range(5):
            sum_dims = tuple(d for d in range(1, 6) if d != m + 1)
            p_m = joint_probs.sum(dim=sum_dims).clamp_min(1e-8)
            marg_logits.append(torch.where(mask[:, m], torch.log(p_m), torch.full_like(p_m, -1e9)))
        return torch.stack(marg_logits, dim=1), joint_probs


class ClassicalCRFv23Head(nn.Module):
    """与 CD-QCase 共享完全相同 ContextualResidualEnergyV23 的精确联合经典 CRF 对照。"""
    def __init__(self, d_model=1024, d_proj=16, init_scale=0.05):
        super().__init__()
        self.energy = ContextualResidualEnergyV23(d_model, d_proj, init_scale=init_scale)

    def forward(self, z, native_logits, mask, qtype_ids):
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e9)
        log_p0 = torch.where(
            mask, torch.log_softmax(masked_logits, dim=-1), torch.full_like(masked_logits, -1e9)
        )
        log_joint = (
            log_p0[:, 0].view(B, K, 1, 1, 1, 1)
            + log_p0[:, 1].view(B, 1, K, 1, 1, 1)
            + log_p0[:, 2].view(B, 1, 1, K, 1, 1)
            + log_p0[:, 3].view(B, 1, 1, 1, K, 1)
            + log_p0[:, 4].view(B, 1, 1, 1, 1, K)
            + self.energy(z, mask)
        )
        log_Z = torch.logsumexp(log_joint.reshape(B, -1), dim=-1, keepdim=True)
        joint_probs = torch.exp(log_joint - log_Z.view(B, 1, 1, 1, 1, 1))
        marg_logits = []
        for m in range(5):
            sum_dims = tuple(d for d in range(1, 6) if d != m + 1)
            lm = torch.logsumexp(log_joint, dim=sum_dims) - log_Z
            marg_logits.append(torch.where(mask[:, m], lm, torch.full_like(lm, -1e9)))
        return torch.stack(marg_logits, dim=1), joint_probs


def joint_born_nll_loss(joint_probs, y_soft):
    """5 题联合玻恩 NLL 损失（与逐题 RLCD/soft-CE 按 lambda_joint=0.15 组合）。"""
    q_joint = torch.einsum(
        "za,zb,zc,zd,ze->zabcde",
        y_soft[:, 0], y_soft[:, 1], y_soft[:, 2], y_soft[:, 3], y_soft[:, 4],
    )
    log_p = torch.log(joint_probs.clamp_min(1e-8))
    terms = torch.where(q_joint > 1e-12, -q_joint * log_p, torch.zeros_like(q_joint))
    return terms.sum(dim=(1, 2, 3, 4, 5)).mean()


@torch.no_grad()
def joint_map_decode(joint_probs):
    """联合 MAP 玻恩解码，返回每题离散预测 [B, 5] 与 case 级联合置信度 [B]。"""
    B = joint_probs.shape[0]
    joint_conf, idx = joint_probs.reshape(B, -1).max(dim=-1)
    preds = torch.zeros((B, 5), dtype=torch.long, device=joint_probs.device)
    for m in range(4, -1, -1):
        preds[:, m] = idx % 5
        idx = idx // 5
    return preds, joint_conf


def fit_temperature_matched(marg_probs_cal, targets_cal, mask_cal, qtypes_cal, mode="hard",
                            steps=80, lr=0.05):
    """
    双口径温度校准：
      mode='soft': 最小化软标签 NLL（仅用于评估 Cal Soft NLL / Brier_soft）
      mode='hard': 最小化硬标签 NLL（仅用于评估 Cal Hard ECE / Bias）
    """
    device = marg_probs_cal.device
    log_p = torch.log(marg_probs_cal.clamp_min(1e-12)).masked_fill(~mask_cal, -1e9)
    if mode == "hard":
        hard_idx = targets_cal.argmax(dim=-1)
        y_obj = torch.nn.functional.one_hot(hard_idx, num_classes=targets_cal.shape[-1]).float() * mask_cal.float()
    else:
        y_obj = targets_cal

    temps = torch.ones(3, device=device)
    for qt in range(3):
        sel = (qtypes_cal == qt)
        if not sel.any():
            continue
        log_t = torch.tensor(0.0, device=device, requires_grad=True)
        opt = torch.optim.Adam([log_t], lr=lr)
        lp_q, y_q, mk_q = log_p[sel], y_obj[sel], mask_cal[sel]
        for _ in range(steps):
            opt.zero_grad()
            t = torch.exp(log_t).clamp(0.1, 10.0)
            scaled = (lp_q / t).masked_fill(~mk_q, -1e9)
            lsm = torch.log_softmax(scaled, dim=-1)
            loss = torch.where(mk_q, -y_q * lsm, torch.zeros_like(y_q)).sum(dim=-1).mean()
            loss.backward()
            opt.step()
        temps[qt] = float(torch.exp(log_t).clamp(0.1, 10.0).item())
    return temps


def signed_calibration_bias(probs_list, targets_list):
    """计算符号化校准偏差 mean(conf) - mean(acc)：<0 表示低置信压平，>0 表示过自信。"""
    confs, hits = [], []
    for p, y in zip(probs_list, targets_list):
        p = np.asarray(p, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        confs.append(float(np.max(p)))
        hits.append(float(np.argmax(p) == np.argmax(y)))
    return float(np.mean(confs) - np.mean(hits))
