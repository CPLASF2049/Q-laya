# QW-v2.1：面向低资源 Laya 的 XY+Z 失谐相位量子游走实验方案

> **状态（2026-12-22）：本路线已停止，不再执行。**
> Step 3 的 `QW-v2.1-NoZ` 为 No-Go：$t$ 上界拉大导致 $O(t^2)$ 坏项压过 $O(t)$ 相位项，
> `std(phi)` 在端到端训练中坍缩，且健康 seed17/43 低于 Native。当前主线回到
> **QW-v2 原版 CRN 复核 + QW-v2-HighSNR**，见 `docs/qw_v2.md` §0。

> 版本：2.0（Step 1 CRN 对齐验收通过 $\to$ Step 2 特征缓存与冻结探针 $\to$ Step 3 端到端升级版）
>
> 日期：2026-12-22
>
> 适用范围：Laya System 1 决策引擎低资源微调（25% / 250 cases 优先验证）
>
> 核心原则：**所有实验臂均锁定在 Strict deterministic + CRN 共享随机噪声底座上运行；绝不触碰已消费的旧 400-case test。**

---

## 1. 前置验收与核心诊断结论

### 1.1 Step 1 验收通过（零混杂底座正式闭环）

* **CRN 锚定与 Warmup 对齐（`3c03fb9`）**：`rlcd_loss(qw)` 与 `rlcd_loss(nat)` 共享同一份 CPU/CUDA RNG 状态，离开 step 后全局 RNG 状态与单次 `Native` 严格一致；warmup 阶段未激活时直接返回 raw `Native` logits；`build_model` 之后再执行一次 `reset_arm_seed(seed)`。
* **逐位对齐验证**：在 `seed29` 1-epoch 验证中，`Native`、`QW-v2 NoPhase`、`QW-v2 Full` 的 Epoch-1 loss 均为 `0.89236`，全部 15 项指标逐位一致。

### 1.2 从 `QW-v2.0` 到 `QW-v2.1` 的两大升级动因

Stage 1 参数轨迹显示 `QW-v2.0` 的 `t_eff` 被锁死在 `0.0398–0.0405`，量子头几乎未启动，原因在于：
1. **梯度窒息**：`t_max * sigmoid(t_raw)` 在 `t=0.04` 处局部导数仅 `0.0293`（衰减 $34\times$），叠加 `μ=0.5`、`2-epoch warmup` 和 `scalar_lr=1e-3` 导致参数冻死；
2. **缺少对角失谐势能**：零对角哈密顿量 $H = \alpha \tilde{M}$ 使所有选项能级简并，高置信清晰选项也会向无关选项漏水，导致健康种子（`seed17 / seed43`）的 `choice_acc` 略微掉点。

---

## 2. `QW-v2.1` 架构升级与严格同参数经典对照

### 2.1 `QW-v2.1`：带局域纵场失谐势能的 XY+Z 量子游走

将单激发哈密顿量升级为标准带局域纵场 $Z_k$ 的 XY 模型：
$$H_{\text{XY+Z}}(z) = \sum_{k=0}^{K-1} v_k(z)\,|e_k\rangle\langle e_k| + \alpha \sum_{j \neq k} \tilde{M}_{jk}(z)\,|e_j\rangle\langle e_k|$$
其中：
* **对角失谐势能 $v_k(z)$**：由 `LayerNorm(1024)` + `Linear(1024, 1)` 生成（与 `phase_head` 共享 `z_norm`，仅增加 $1,025$ 参数）。当清晰选项与干扰项势能差 $|v_j - v_k|$ 较大时，量子隧穿被自动抑制（安德森局域化，防止漏水）；仅在势能接近的语义混淆对间发生强共振，由一阶相位差 $\sin(\phi_j - \phi_k)$ 定向分出胜负。
* **线性截断演化时间**：彻底移除 `sigmoid` 压缩，改为直接线性参数化 + 步后硬截断 $t \in [0.0, 0.30]$（导数恒为 $1.0$），设 `init_t = 0.08`、`scalar_lr = 5e-3`。
* **电路合法性**：对角势能 $v_k(z)$ 在 $K$-qubit PennyLane 电路中严格对应局域 Pauli-$Z_k$ 项，依然严格与总激发数算符 $\hat{N}$ 对易、零子空间泄漏。

### 2.2 严格同参数经典对照（`Classical-Match`）

为彻底堵死“额外 2,050 个参数导致增益”的质疑，构造与 `QW-v2.1` **严格同参数量、同输入特征**的经典对照头：
* 共享 `LayerNorm(1024)`；
* `Linear(1024, 1)` 生成逐选项经典 logit 残差 $\Delta \ell_k(z)$；
* 第二个 `Linear(1024, 1)` 生成逐选项门控权重 $g_k(z) = \sigma(\cdot)$；
* 叠加按题型分设的 3 标量经典连续时间马尔可夫扩散 $\exp(\epsilon_{\text{type}} G)$（采用精确反 `softplus` 初始化至 `0.08`）。

---

## 3. 接下来三步执行流水线（Step 2A $\to$ Step 2B $\to$ Step 3）

### 3.1 Step 2A：一次性 Native 特征重生成（约 15 分钟，**立即启动**）

由于 Stage 1 未保存 checkpoint 或中间特征，先执行一次干净的 3-seed Native 缓存：
* **配置**：Strict deterministic 底座，25% 分层数据（250 cases），seeds = `17, 29, 43`，8 epochs。
* **保存节点**：在 **Epoch-4（未完全记忆、残差信号最真实）** 与 **Epoch-8（收敛末端）** 两个节点，分别提取并保存 `train (250)`、`dev (100)`、`calib (100)` 的 `z`（`[N, 5, 5, 1024]` fp16/fp32）、`native_logits`（`[N, 5, 5]`）、`mask`、`qtype`、`target`。
* **必打日志**：记录每个 seed 在 Epoch-4 和 Epoch-8 的 `train_acc`、`train_nll` 与 `dev_macro`，用于判断训练集过拟合程度。

### 3.2 Step 2B：零主干噪声冻结探针（约 3 分钟，**特征就绪后立刻执行**）

在 Step 2A 缓存的 Epoch-4 和 Epoch-8 特征上，冻结主干特征 `z` 与 `native_logits`，仅训练轻量化读出头（使用干净确定性软标签损失 `soft-CE + RPS` 或纯 `soft-CE`，关闭 RLCD 随机噪声）：
* **3 个对照臂**：`Frozen Native`、`Classical-Match`、`QW-v2.1`。
* **训练预算**：AdamW 40–60 epochs（全量或 mini-batch 确定性训练，250 cases 耗时仅秒级），`phase_head / detuning_head` 设 `lr=1e-3, wd=0.1`，标量 `t / eps` 设 `lr=5e-3, wd=0.0`。
* **必报指标**：
  * 核心表现：`Macro`、`choice_acc`、`score_qwk`、`noul_acc`、`raw_nll`、`hard_ece`、`case_exact`、`case_aurc`；
  * 活跃度诊断：`t_eff[0..2]`、`std(phi)`、`std(V)`、`beta_sem`、`score_chiral_slope`（以及 `Classical-Match` 的 `eps_eff[0..2]`）。
* **Step 2B $\to$ Step 3 放行门槛（Go / No-Go）**：
  * **Go**：在健康种子 **`seed17` 与 `seed43`** 上（尤其在 Epoch-4 节点），`QW-v2.1` 稳定压过 `Frozen Native`，且在 `Macro / NLL / CaseEx / CaseAURC` 上优于或至少不逊于同参数 `Classical-Match`，同时 `t_eff`、`std(phi)`、`std(V)` 呈现清晰活跃演化；
  * **No-Go**：若冻结态在 Epoch-4 和 Epoch-8 上均无法在 `seed17/43` 上战胜 `Frozen Native` 或明显输给 `Classical-Match`，先停在冻结态快速定位原因（如单独消融 `V_k`、`phi_k` 或 `wd`），不盲目启动端到端训练。

### 3.3 Step 3：端到端 `QW-v2.1` 验证与 10-Seed 扩展（仅 Step 2B 过线后启动）

1. **端到端 3-seed 验真（seeds `17, 29, 43`）**：
   * 3 个严格对齐臂：`Native`、`Classical-Match (End-to-End)`、`QW-v2.1 (End-to-End)`；
   * 统一配置：**CRN 共享噪声 Anchor Loss（`μ = 0.25`）** + **1-epoch warmup** + 线性 `t ∈ [0, 0.30]` + `scalar_lr = 5e-3`。
2. **确认流水线（3-seed 过线后）**：扩展至 10 seeds（25% & 10% 低数据，含 10,000 次 paired case-level bootstrap + Holm-Bonferroni）+ 4 折跨工作流 LOWO + 带局域 $Z_k$ 与 `RZ` 门的 PennyLane 等价单测。

---

## 4. 附录：核心模块代码（`src/qw_v21_heads.py`）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class QWv21XYDetuningHead(nn.Module):
    """
    QW-v2.1: 带局域对角失谐势能 V_k(z) + O(t) 相位定向干涉 + 线性截断 t 的 XY+Z 量子游走头。
    - 物理等价于 K-qubit 带局域纵场 Z_k 的 XY 模型 CTQW + 局域 RZ 相位门（严格单激发零泄漏）
    - 移除 sigmoid 34x 梯度衰减，改用线性参数 + 硬截断 clamp(0.0, t_max)
    """
    def __init__(self, d_model=1024, init_t=0.08, t_max=0.30,
                 use_phase=True, use_detuning=True, use_sem_graph=True):
        super().__init__()
        self.t_max = float(t_max)
        self.use_phase = use_phase
        self.use_detuning = use_detuning
        self.use_sem_graph = use_sem_graph

        # 线性演化时间，导数恒为 1.0，在 forward 中 clamp 至 [0, t_max]
        self.t_param = nn.Parameter(torch.full((3,), float(init_t)))
        self.z_norm = nn.LayerNorm(d_model)

        if use_phase:
            self.phase_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.phase_head.weight, std=0.01)
            nn.init.zeros_(self.phase_head.bias)
            self.score_chiral_slope = nn.Parameter(torch.tensor(0.0))

        if use_detuning:
            self.detuning_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.detuning_head.weight, std=0.01)
            nn.init.zeros_(self.detuning_head.bias)

        if use_sem_graph:
            self.beta_sem_raw = nn.Parameter(torch.tensor(0.0))

        self._last_stats = {}

    def optimizer_param_groups(self, head_lr=1e-3, scalar_lr=5e-3, head_wd=0.1):
        head_decay, head_no_decay, scalars = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".weight") and ("phase_head" in name or "detuning_head" in name):
                head_decay.append(p)
            elif "phase_head" in name or "detuning_head" in name or "z_norm" in name:
                head_no_decay.append(p)
            else:
                scalars.append(p)
        groups = []
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": head_wd})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})
        if scalars:
            groups.append({"params": scalars, "lr": scalar_lr, "weight_decay": 0.0})
        return groups

    def effective_t(self, warmup_scale=1.0):
        return self.t_param.clamp(0.0, self.t_max) * float(warmup_scale)

    def _build_hamiltonian(self, z_n, mask, qtype_ids):
        B, M, K, _ = z_n.shape
        device, dtype = z_n.device, z_n.dtype

        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).to(dtype)
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).to(dtype)
        topo = torch.where((qtype_ids == 1).view(B, M, 1, 1), chain.view(1, 1, K, K), complete.view(1, 1, K, K))
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).to(dtype)
        W = topo * valid_pair

        if self.use_sem_graph:
            z_unit = F.normalize(z_n, p=2, dim=-1, eps=1e-6)
            cos_sim = torch.matmul(z_unit, z_unit.transpose(-1, -2)).clamp_min(0.0)
            beta = 0.9 * torch.tanh(self.beta_sem_raw)
            is_non_score = (qtype_ids != 1).to(dtype).view(B, M, 1, 1)
            W = W * (1.0 + is_non_score * beta * cos_sim)

        deg = W.sum(dim=-1, keepdim=True).clamp_min(1.0)
        H = W / torch.sqrt(deg * deg.transpose(-1, -2))

        v_std = 0.0
        if self.use_detuning:
            # 局域对角势能 V_k(z) 限幅至 [-2.0, 2.0]，仅作用于有效选项槽位
            v = 2.0 * torch.tanh(self.detuning_head(z_n).squeeze(-1)) * mask.to(dtype)
            H = H + torch.diag_embed(v)
            if mask.any():
                v_std = float(v[mask].detach().std().item())
        return H, v_std

    def forward(self, z, native_logits, mask, qtype_ids, warmup_scale=1.0):
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e9)
        native_log_probs = torch.log_softmax(masked_logits, dim=-1)

        if warmup_scale <= 0.0:
            return native_log_probs, native_log_probs

        amp0 = torch.where(mask, torch.exp(0.5 * native_log_probs), torch.zeros_like(native_log_probs))
        z_n = self.z_norm(z) * mask.to(z.dtype).unsqueeze(-1)

        phi_std = 0.0
        if self.use_phase:
            phi = 0.5 * math.pi * torch.tanh(self.phase_head(z_n).squeeze(-1))
            k_pos = torch.arange(K, device=z.device, dtype=z.dtype).view(1, 1, K)
            is_score = (qtype_ids == 1).to(z.dtype).unsqueeze(-1)
            phi = (phi + is_score * torch.tanh(self.score_chiral_slope) * 0.5 * k_pos) * mask.to(z.dtype)
            if mask.any():
                phi_std = float(phi[mask].detach().std().item())
            psi0 = torch.complex(amp0 * torch.cos(phi), amp0 * torch.sin(phi))
        else:
            psi0 = torch.complex(amp0, torch.zeros_like(amp0))

        H, v_std = self._build_hamiltonian(z_n, mask, qtype_ids)
        t_vec = self.effective_t(warmup_scale)
        t_eff = t_vec[qtype_ids].view(B, M, 1, 1)
        U = torch.linalg.matrix_exp(-1j * t_eff * H.to(torch.complex64))

        psi = torch.matmul(U, psi0.unsqueeze(-1)).squeeze(-1)
        probs = (psi.real.pow(2) + psi.imag.pow(2)).clamp_min(1e-8)
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        qw_log_probs = torch.where(mask, torch.log(probs), torch.full_like(probs, -1e9))

        self._last_stats = {
            "t_eff": [round(float(x), 5) for x in t_vec.detach().cpu().tolist()],
            "std_phi": round(phi_std, 5),
            "std_v": round(v_std, 5),
            "beta_sem": round(float(0.9 * torch.tanh(self.beta_sem_raw).item()), 5) if self.use_sem_graph else 0.0,
            "score_chiral_slope": round(float(self.score_chiral_slope.item()), 5) if self.use_phase else 0.0,
        }
        return qw_log_probs, native_log_probs


class ClassicalMatchHead(nn.Module):
    """
    与 QW-v2.1 严格同参数量的经典对照头：
    LayerNorm(1024) + 两个 Linear(1024, 1)（门控 logit 残差）+ 3 标量经典连续时间马尔可夫扩散。
    """
    def __init__(self, d_model=1024, init_eps=0.08, eps_max=0.30):
        super().__init__()
        self.eps_max = float(eps_max)
        self.eps_param = nn.Parameter(torch.full((3,), float(init_eps)))
        self.z_norm = nn.LayerNorm(d_model)
        self.res_head = nn.Linear(d_model, 1)
        self.gate_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.res_head.weight, std=0.01)
        nn.init.zeros_(self.res_head.bias)
        nn.init.normal_(self.gate_head.weight, std=0.01)
        nn.init.zeros_(self.gate_head.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.1))
        self._last_stats = {}

    def optimizer_param_groups(self, head_lr=1e-3, scalar_lr=5e-3, head_wd=0.1):
        head_decay, head_no_decay, scalars = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".weight") and ("res_head" in name or "gate_head" in name):
                head_decay.append(p)
            elif "res_head" in name or "gate_head" in name or "z_norm" in name:
                head_no_decay.append(p)
            else:
                scalars.append(p)
        return [
            {"params": head_decay, "lr": head_lr, "weight_decay": head_wd},
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
            {"params": scalars, "lr": scalar_lr, "weight_decay": 0.0},
        ]

    def forward(self, z, native_logits, mask, qtype_ids, warmup_scale=1.0):
        B, M, K, _ = z.shape
        device, dtype = z.device, z.dtype
        masked_logits = native_logits.masked_fill(~mask, -1e9)
        native_log_probs = torch.log_softmax(masked_logits, dim=-1)

        if warmup_scale <= 0.0:
            return native_log_probs, native_log_probs

        z_n = self.z_norm(z) * mask.to(dtype).unsqueeze(-1)
        delta = self.res_scale * torch.sigmoid(self.gate_head(z_n).squeeze(-1)) * torch.tanh(self.res_head(z_n).squeeze(-1))
        adj_logits = (native_logits + float(warmup_scale) * delta).masked_fill(~mask, -1e9)
        p0 = torch.where(mask, torch.softmax(adj_logits, dim=-1), torch.zeros_like(adj_logits))

        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).to(dtype)
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).to(dtype)
        topo = torch.where((qtype_ids == 1).view(B, M, 1, 1), chain.view(1, 1, K, K), complete.view(1, 1, K, K))
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).to(dtype)
        A = topo * valid_pair
        deg = A.sum(dim=-1, keepdim=True)
        col_deg = A.sum(dim=-2, keepdim=True).clamp_min(1.0)
        eye = torch.eye(K, device=device, dtype=dtype).view(1, 1, K, K)
        G = (A / col_deg) - eye * (deg > 0).to(dtype)

        eps_vec = self.eps_param.clamp(0.0, self.eps_max) * float(warmup_scale)
        eps_eff = eps_vec[qtype_ids].view(B, M, 1, 1)
        T = torch.linalg.matrix_exp(eps_eff * G)
        p_diff = torch.matmul(T, p0.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
        p_diff = torch.where(mask, p_diff, torch.zeros_like(p_diff))
        p_diff = p_diff / p_diff.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        cl_log_probs = torch.where(mask, torch.log(p_diff), torch.full_like(p_diff, -1e9))

        self._last_stats = {
            "eps_eff": [round(float(x), 5) for x in eps_vec.detach().cpu().tolist()],
            "res_scale": round(float(self.res_scale.item()), 5),
        }
        return cl_log_probs, native_log_probs
```
