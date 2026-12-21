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


class QCaseV23EntangledHead(nn.Module):
    """
    Q-Case v2.3 精简主架构：
    - 单层 L=1、纯实初态、无熵门控、统一演化时间 t（按 Step A-2 剪枝）；
    - 新增 3 标量后置锐化 log_tau，补偿酉混合器 O(t^2) 压平导致的 Raw ECE 偏移。
    """
    def __init__(self, d_model=1024, d_proj=16, init_t=0.05, init_scale=0.05, no_ent=False):
        super().__init__()
        self.no_ent = no_ent
        self.energy = ContextualResidualEnergyV23(d_model, d_proj, init_scale=init_scale)
        self.t_param = nn.Parameter(torch.tensor(float(init_t)))
        self.alpha_topo = nn.Parameter(torch.tensor(1.0))
        # 按题型 (0=choice, 1=score, 2=noul) 补偿 O(t^2) 压平的后置锐化标量
        self.log_tau = nn.Parameter(torch.zeros(3))

    def optimizer_param_groups(self, base_lr=1e-4, q_lr=1e-2, weight_decay=1e-2):
        special_names = ("t_param", "alpha_topo", "j_scale", "log_tau")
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

    def _build_mixer_unitaries(self, mask, qtype_ids):
        B, M, K = mask.shape
        device = mask.device
        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).float()
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).float()

        topo = torch.where((qtype_ids == 1).view(B, M, 1, 1), chain.view(1, 1, K, K), complete.view(1, 1, K, K))
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).float()
        M_mat = topo * valid_pair
        deg = M_mat.sum(dim=-1, keepdim=True).clamp_min(1.0)
        M_norm = M_mat / torch.sqrt(deg * deg.transpose(-1, -2))

        H_real = self.alpha_topo * M_norm
        return torch.linalg.matrix_exp(-1j * self.t_param * H_real.to(torch.complex64))

    def forward(self, z, native_logits, mask, qtype_ids):
        """
        返回:
          scaled_marg_logits: [B, 5, 5] 经后置锐化 tau 补偿后的边缘 logits（用于 RLCD 与 ECE/NLL）
          joint_probs:        [B, 5, 5, 5, 5, 5] 原始严格玻恩联合分布（用于 JointBornNLL 与 Joint MAP）
        """
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e9)
        log_p0 = torch.log_softmax(masked_logits, dim=-1)
        amp0 = torch.where(mask, torch.exp(0.5 * log_p0), torch.zeros_like(log_p0))

        psi = torch.einsum(
            "za,zb,zc,zd,ze->zabcde",
            amp0[:, 0], amp0[:, 1], amp0[:, 2], amp0[:, 3], amp0[:, 4],
        ).to(torch.complex64)

        if not self.no_ent:
            E_joint = self.energy(z, mask)
            psi = psi * torch.exp(-1j * E_joint.to(torch.complex64))

        U_all = self._build_mixer_unitaries(mask, qtype_ids)  # [B, 5, K, K]
        for m in range(5):
            x = psi.movedim(m + 1, -1).reshape(B, -1, K)
            x = torch.bmm(x, U_all[:, m].transpose(1, 2))
            psi = x.reshape(B, K, K, K, K, K).movedim(-1, m + 1)

        joint_probs = psi.real.pow(2) + psi.imag.pow(2)
        tau = torch.exp(self.log_tau.clamp(-0.7, 0.7))[qtype_ids]  # [B, 5]

        marg_logits = []
        for m in range(5):
            sum_dims = tuple(d for d in range(1, 6) if d != m + 1)
            p_m = joint_probs.sum(dim=sum_dims).clamp_min(1e-8)
            raw_lm = torch.log(p_m)
            scaled_lm = raw_lm * tau[:, m].unsqueeze(-1)
            marg_logits.append(torch.where(mask[:, m], scaled_lm, torch.full_like(scaled_lm, -1e9)))
        return torch.stack(marg_logits, dim=1), joint_probs


class ClassicalTopologyDiffusionHead(nn.Module):
    """
    与 QW-Lite (QCase NoEnt) 对齐的 1 参数经典连续时间马尔可夫扩散对照。

    - 使用完全相同的题型拓扑：score 为三对角近邻链，choice/noul 为全连接；
    - 生成元 G = A D^{-1} - I（列随机，零泄漏），p_diff = exp(eps * G) p0；
    - 默认唯一可训练参数为 eps（非负，独立 lr=1e-2、无 weight decay）。
    - ``use_tau`` / ``use_topo_scale`` 打开后，额外加入与 QW-Lite 对齐的
      3 个 ``log_tau`` 与 1 个拓扑尺度标量，仅用于“容量匹配”诊断对照。
    """
    def __init__(self, init_eps=0.05, use_tau=False, use_topo_scale=False, raw_init=False):
        super().__init__()
        self.use_tau = use_tau
        self.use_topo_scale = use_topo_scale
        # 用 softplus 保证 eps >= 0。默认将 raw 初始化为 inverse-softplus(init_eps)，
        # 使有效初始扩散率等于 init_eps（与 QW-Lite 的 init_t=0.05 对齐）；
        # raw_init=True 时严格按用户给定代码，直接令 raw=init_eps。
        raw = float(init_eps) if raw_init else math.log(math.expm1(float(init_eps)))
        self.eps = nn.Parameter(torch.tensor(raw))
        if use_topo_scale:
            self.topo_scale = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        if use_tau:
            self.log_tau = nn.Parameter(torch.zeros(3))

    def forward(self, z, native_logits, mask, qtype_ids):
        B, M, K = native_logits.shape
        device, dtype = native_logits.device, native_logits.dtype
        masked = native_logits.masked_fill(~mask, -1e9)
        p0 = torch.where(mask, torch.softmax(masked, dim=-1), torch.zeros_like(masked))

        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).to(dtype)
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).to(dtype)
        topo = torch.where(
            (qtype_ids == 1).view(B, M, 1, 1),
            chain.view(1, 1, K, K),
            complete.view(1, 1, K, K),
        )
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).to(dtype)
        A = topo * valid_pair
        row_deg = A.sum(dim=-1, keepdim=True)
        col_deg = A.sum(dim=-2, keepdim=True).clamp_min(1.0)
        has_edge = (row_deg > 0).to(dtype)
        eye = torch.eye(K, device=device, dtype=dtype).view(1, 1, K, K)
        G = (A / col_deg) - eye * has_edge

        eps_pos = torch.nn.functional.softplus(self.eps)
        if self.use_topo_scale:
            eps_pos = eps_pos * torch.nn.functional.softplus(self.topo_scale)
        T = torch.linalg.matrix_exp(eps_pos * G)
        p_diff = torch.matmul(T, p0.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
        p_diff = torch.where(mask, p_diff, torch.zeros_like(p_diff))
        p_diff = p_diff / p_diff.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        joint_probs = torch.einsum(
            "za,zb,zc,zd,ze->zabcde",
            p_diff[:, 0], p_diff[:, 1], p_diff[:, 2], p_diff[:, 3], p_diff[:, 4],
        )
        marg_logits = torch.log(p_diff.clamp_min(1e-8))
        if self.use_tau:
            tau = torch.exp(self.log_tau.clamp(-0.7, 0.7))[qtype_ids]
            marg_logits = marg_logits * tau.unsqueeze(-1)
        marg_logits = torch.where(mask, marg_logits, torch.full_like(marg_logits, -1e9))
        return marg_logits, joint_probs


class ClassicalCRFv23Head(nn.Module):
    """与 Q-Case v2.3 共享完全相同 ContextualResidualEnergyV23 的精确联合经典 CRF 对照。"""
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


def fit_per_qtype_temperature(calib_logits, calib_targets, calib_mask, calib_qtypes, steps=60, lr=0.05):
    """
    在 calib 集 (100 cases) 上按题型拟合温度 T*（最小化软交叉熵 NLL），
    用于所有模型的公平后验校准评估（Raw vs Cal ECE / NLL）。
    """
    log_T = torch.zeros(3, device=calib_logits.device, requires_grad=True)
    opt = torch.optim.Adam([log_T], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        T = torch.exp(log_T.clamp(-1.5, 1.5))[calib_qtypes].unsqueeze(-1)
        scaled = (calib_logits / T).masked_fill(~calib_mask, -1e9)
        log_p = torch.log_softmax(scaled, dim=-1)
        loss = torch.where(calib_mask, -calib_targets * log_p, torch.zeros_like(calib_targets)).sum(dim=-1).mean()
        loss.backward()
        opt.step()
    return torch.exp(log_T.detach().clamp(-1.5, 1.5))


def signed_calibration_bias(probs_list, targets_list):
    """计算符号化校准偏差 mean(conf) - mean(acc)：<0 表示低置信压平，>0 表示过自信。"""
    confs, hits = [], []
    for p, y in zip(probs_list, targets_list):
        p = np.asarray(p, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        confs.append(float(np.max(p)))
        hits.append(float(np.argmax(p) == np.argmax(y)))
    return float(np.mean(confs) - np.mean(hits))
