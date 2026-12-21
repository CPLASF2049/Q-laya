# QW-v2：面向低资源 Laya 的相位定向干涉与防坍缩量子游走实验方案

> 版本：1.0（严格确定性底座版）
>
> 日期：2026-12-21
>
> 适用范围：Laya System 1 决策引擎低资源微调（25% / 250 cases 优先验证）
>
> 核心原则：**所有实验臂均在严格确定性底座（`--deterministic` + 每 arm 独立播种 + 固定 `make_epoch_case_order`）下运行；绝不触碰已消费的旧 400-case test。**

---

## 1. 工程底座锁定与前置诊断结论

### 1.1 已验证的严格确定性底座（零混杂基准）

前期排查已彻底消除跨 arm RNG 状态污染与 CUDA 非确定性漂移：
* **确定性算子**：`torch.use_deterministic_algorithms(True)`、`cudnn.deterministic=True`、`benchmark=False`、强制 `math` SDPA、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，以及 `laya/common.py` 中逐元素确定性 prefix sum（与 `torch.cumsum` 最大 fp32 误差 $4.77 \times 10^{-7}$，fp64 与梯度误差均为 $0$）。
* **严格隔离**：每个 `(seed, arm)` 入口在 `build_model` 前调用 `reset_arm_seed(seed)`；每轮 batch 顺序由局部 RNG `make_epoch_case_order(seed * 1000 + epoch)` 生成，保证所有臂在同一 seed 下看到 100% 相同的 batch 序列。
* **逐位复现验证**：`Native` seed17 连跑两遍 8 epochs，epoch-1 loss（$0.92930$）与最终 Macro（$0.7859251769464105$）完全逐位一致；`QW-Lite` 独立跑与跟在 `Native` 后跑逐位一致。

### 1.2 旧版 `QW-Lite` 在低资源下失稳的四大数学根因

在干净 seed17（8 epochs）上，旧版 `QW-Lite`（$0.7320$）仍大幅落后 `Native`（$0.7859$，差 $-5.39\text{pp}$）。对其二阶泰勒展开求导可定位 4 个结构性缺陷：

1. **实初态 $O(t^2)$ 反向梯度陷阱**：
   在实初态 $a_k = \sqrt{p_{0,k}}$ 与非负实对称混合器 $H$ 下：
   $$p_{\text{qw},\, y^*} = p_{0,\, y^*} + t^2 (H a)_{y^*}^2 - t^2 \sqrt{p_{0,\, y^*}}\,(H^2 a)_{y^*} + O(t^4)$$
   对原版 logit $z_{y^*}$ 求偏导，当难例上 $p_{0, y^*}$ 很小时：
   $$\frac{\partial p_{\text{qw},\, y^*}}{\partial z_{y^*}} \approx +p_{0,\, y^*} - \frac{t^2}{2}\sqrt{p_{0,\, y^*}}\,(H^2 a)_{y^*}$$
   由于 $p_{0,y^*} \ll \sqrt{p_{0,y^*}}$，一旦 $p_{0,y^*}$ 过小，导数直接变为**负数**，优化器反而把正确答案的 logit 往下压，引发种子坍缩。
2. **早期 `t` 过冲**：旧版为 `t_param` 分配了 $100\times$ 大学习率（`1e-2`），在 Epoch 0–1 主干尚未收敛时就冲到 $t \in [0.15, 0.21]$，放大了 $O(t^2)$ 反向梯度陷阱。
3. **`clamped joint` 死梯度副作用**：联合概率乘积跌破 $10^{-8}$ 即截断为零梯度，在弱 seed 上与反向梯度叠加加速坍缩。
4. **关闭相位导致缺乏 $O(t)$ 定向干涉**：`no_phase=True` 阉割了量子游走最核心的一阶相长/相消干涉项，使其只能依赖 $O(t^2)$ 向四周盲目扩散。

---

## 2. `QW-v2` 架构设计与 4 项核心改进

针对上述根因，构建 **`QW-v2`（`ChiralSemanticQWHead`）**，在严格保持单激发子空间酉演化与低参数容量的前提下，从根本上解决稳定性并解锁定向干涉：

### 改进 1：回归纯 `RLCD` + 主干锚定损失（Anchor Loss）
彻底移除 `clamped joint`，采用原生 `RLCD` 叠加主干直连锚定损失：
$$\mathcal{L} = (1 - \mu)\,\mathcal{L}_{\text{RLCD}}(p_{\text{qw}}) + \mu\,\mathcal{L}_{\text{RLCD}}(p_{\text{native}}), \qquad \mu = 0.5$$
$\mu\,\mathcal{L}_{\text{RLCD}}(p_{\text{native}})$ 为 ModernBERT 提供严格正向的强纠正梯度，从数学上杜绝 $p_{0,y^*} \to 0$ 时的梯度反转。

### 改进 2：前 2 轮 `t=0` 预热 + 演化上界限幅 + 克制标量学习率
* **Warmup**：Epoch 0–1 锁定 `warmup_scale = 0.0`（等价于 `Native` 先稳住表示），Epoch 2 起线性升至 $1.0$；
* **限幅与反 Sigmoid 精确初始化**：使用 $t_{\text{eff}} = t_{\max}\,\sigma(t_{\text{raw}})$，锁定 $t_{\max} = 0.15$、有效初值精确等于 `init_t = 0.04`，按题型（`choice / score / noul`）独立学习 3 个演化角；
* **克制学习率**：标量参数学习率从 `1e-2` 下调至 **`1e-3`**，防止早期作弊冲高。

### 改进 3：解锁 $O(t)$ 一阶相位定向干涉（Chiral CTQW）
为初态引入上下文相位 $|\psi_0\rangle = \sum_k \sqrt{p_{0,k}} e^{i\phi_k} |e_k\rangle$，其玻恩概率一阶展开立即激活定向干涉：
$$p_{\text{qw},\, j}(t) = p_{0,\, j} + 2 t \sum_{k \neq j} H_{jk}\sqrt{p_{0,\, j} p_{0,\, k}}\,\sin(\phi_j - \phi_k) + O(t^2)$$
* **极低容量相位头**：`LayerNorm(1024)` + `Linear(1024, 1)`（仅 $1,025$ 参数，配强权重衰减 `wd = 0.1`、近零初始化 `std = 0.01`，输出经 $\frac{\pi}{2}\tanh(\cdot)$ 限幅）；
* **序数手性斜率**：为 `score` 题额外引入 1 个可学习线性相位斜率，实现一维序数链上的定向手性传输；
* **量子电路等价性**：在 $K$-qubit PennyLane 电路中，初态相位 $\phi_k$ 严格对应在 `SingleExcitation` 制备后于每个比特施加 1 个局域 `RZ(-2 * phi_k)` 门，依然严格保单激发子空间、零泄漏。

### 改进 4：零投影参数的语义加权图
针对 `choice / noul` 名义题，用零额外投影参数的余弦相似度对全连接图边权加权，使振幅仅在语义相近的混淆选项间发生干涉（`score` 题保持严格一维序数链）：
$$W_{jk} = M_{jk} \cdot \Big(1 + \beta_{\text{sem}}\,\operatorname{ReLU}\big(\cos(\hat{z}_j, \hat{z}_k)\big)\Big), \qquad \beta_{\text{sem}} = 0.9 \tanh(\beta_{\text{raw}})$$

---

## 3. 分阶段实验协议

### 3.1 Stage 1（当前立即执行）：4 臂 × 3-seed 干净验真

暂不提前消耗 GPU 跑旧配置的经典对照，先用 **4 臂 × 3 seeds（12 runs）** 同时完成旧线封档与 `QW-v2` 首轮验证：

* **数据与预算**：25% 分层抽样（250 cases，`63/63/62/62`），8 epochs，Case-Grouped micro-batch = 2 cases，梯度累积 6 步；seeds = `17, 29, 43`；仅评 `dev`（100 cases）与 `calib`（100 cases）。
* **4 个实验臂**：

| 臂 | 配置 | 验证目标 |
| :--- | :--- | :--- |
| **1. `Native`** | 纯 `RLCD`（严格确定性） | 永久可复用的干净基线锚点 |
| **2. `QW-Lite (old)`** | 原版 `lr=1e-2`、`no_phase`、`clamped joint` | 在干净底座下正式归档旧版 3-seed 表现 |
| **3. `QW-v2 NoPhase`** | 纯 `RLCD` + `Anchor (0.5)` + Warmup + `t_max=0.15` + 语义图 | 单独验证修掉反向梯度陷阱能否消除崩塌与大幅追回 `Macro / NLL` |
| **4. `QW-v2 Full`** | 同上 + 1,025 参数相位头 + `score` 手性斜率 | 验证 $O(t)$ 一阶定向干涉能否在干净 3-seed 上稳压 `Native` |

### 3.2 必打诊断日志字段

每跑完 1 个 seed，除汇总 `MacroPrimary`、`Overall`、`Raw NLL`、`Raw ECE`、`CaseEx`、`CaseAURC` 外，必须同时记录：
1. **分题型拆解**：`choice Acc`、`score QWK`、`noul Acc`（定位究竟是哪类题型在提分或拖分）；
2. **参数轨迹**：Epoch 0 / 2 / 5 / 8 的 `t_eff[0..2]`、`beta_sem`、`score_chiral_slope` 及 `val loss`；
3. **开销监控**：记录 seed17 第 1 轮在 `math` SDPA 下的单 epoch 耗时与峰值 VRAM。

### 3.3 Go / No-Go 放行门槛

* **放行进入 Stage 2**：`QW-v2 Full`（或 `NoPhase`）在干净 3-seed 上同时满足：① 3-seed `MacroPrimary` 均值领先 `Native` $\ge +0.6\text{pp}$ 且至少 `2/3`（理想 `3/3`）seed 胜出；② `Raw NLL` 不劣于 `Native`；③ seed 方差与最差 seed 表现不逊于 `Native`（不再出现崩塌）。
* **Stage 2 动作（仅过线后启动）**：补齐**同 Anchor/Warmup 条件对齐的经典对照**（`Classical-Diff` + 1,025 参数经典残差门控对照），随后扩至 10 seeds（25% & 10%）、4 折跨工作流 LOWO 与带 `RZ` 相位门的 PennyLane 等价单测。
* **No-Go 止损线**：若修掉反向梯度陷阱并引入 $O(t)$ 相位干涉后，在干净 3-seed 上仍无法稳定压过 `Native`，则停止端到端微调路线，评估是否改试**二阶段冻结主干版 `QW-v2`** 或直接收口。

---

## 4. 附录：核心模块代码与训练步补丁（`src/qw_v2_chiral.py`）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChiralSemanticQWHead(nn.Module):
    """
    QW-v2: 语义加权图 + O(t) 相位定向干涉 + 严控演化上界的单激发量子游走读出头。
    - 物理等价于 K-qubit XY 模型 CTQW + 局域 RZ 相位门（单激发子空间严格零泄漏）
    - 配合外部 Anchor Loss: (1 - mu) * RLCD(qw_logp) + mu * RLCD(native_logp)
    """
    def __init__(self, d_model=1024, init_t=0.04, t_max=0.15, use_phase=True, use_sem_graph=True):
        super().__init__()
        self.t_max = float(t_max)
        self.use_phase = use_phase
        self.use_sem_graph = use_sem_graph

        # 严格使用反 sigmoid 初始化，保证有效初值精确等于 init_t
        init_ratio = min(max(init_t / self.t_max, 1e-4), 1.0 - 1e-4)
        raw_t_val = math.log(init_ratio / (1.0 - init_ratio))
        self.t_raw = nn.Parameter(torch.full((3,), raw_t_val))

        self.z_norm = nn.LayerNorm(d_model)
        if use_phase:
            self.phase_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.phase_head.weight, std=0.01)
            nn.init.zeros_(self.phase_head.bias)
            self.score_chiral_slope = nn.Parameter(torch.tensor(0.0))

        if use_sem_graph:
            self.beta_sem_raw = nn.Parameter(torch.tensor(0.0))

    def optimizer_param_groups(self, phase_lr=2e-4, scalar_lr=1e-3, phase_wd=0.1):
        phase_decay, phase_no_decay, scalars = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "phase_head.weight" in name:
                phase_decay.append(p)
            elif "phase_head.bias" in name or "z_norm" in name:
                phase_no_decay.append(p)
            else:
                scalars.append(p)
        groups = []
        if phase_decay:
            groups.append({"params": phase_decay, "lr": phase_lr, "weight_decay": phase_wd})
        if phase_no_decay:
            groups.append({"params": phase_no_decay, "lr": phase_lr, "weight_decay": 0.0})
        if scalars:
            groups.append({"params": scalars, "lr": scalar_lr, "weight_decay": 0.0})
        return groups

    def effective_t(self, warmup_scale=1.0):
        return (self.t_max * torch.sigmoid(self.t_raw)) * float(warmup_scale)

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
        return W / torch.sqrt(deg * deg.transpose(-1, -2))

    def forward(self, z, native_logits, mask, qtype_ids, warmup_scale=1.0):
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e9)
        native_log_probs = torch.log_softmax(masked_logits, dim=-1)

        if warmup_scale <= 0.0:
            return native_log_probs, native_log_probs

        amp0 = torch.where(mask, torch.exp(0.5 * native_log_probs), torch.zeros_like(native_log_probs))
        z_n = self.z_norm(z) * mask.to(z.dtype).unsqueeze(-1)

        if self.use_phase:
            phi = 0.5 * math.pi * torch.tanh(self.phase_head(z_n).squeeze(-1))
            k_pos = torch.arange(K, device=z.device, dtype=z.dtype).view(1, 1, K)
            is_score = (qtype_ids == 1).to(z.dtype).unsqueeze(-1)
            phi = (phi + is_score * torch.tanh(self.score_chiral_slope) * 0.5 * k_pos) * mask.to(z.dtype)
            psi0 = torch.complex(amp0 * torch.cos(phi), amp0 * torch.sin(phi))
        else:
            psi0 = torch.complex(amp0, torch.zeros_like(amp0))

        H = self._build_hamiltonian(z_n, mask, qtype_ids)
        t_eff = self.effective_t(warmup_scale)[qtype_ids].view(B, M, 1, 1)
        U = torch.linalg.matrix_exp(-1j * t_eff * H.to(torch.complex64))

        psi = torch.matmul(U, psi0.unsqueeze(-1)).squeeze(-1)
        probs = (psi.real.pow(2) + psi.imag.pow(2)).clamp_min(1e-8)
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        qw_log_probs = torch.where(mask, torch.log(probs), torch.full_like(probs, -1e9))
        return qw_log_probs, native_log_probs
```

**训练步接入示例（Anchor Loss + 前 2 轮 Warmup）**：
```python
warmup_scale = 0.0 if epoch < 2 else min(1.0, (epoch - 1) / 2.0)
qw_logp, nat_logp = qw_head(z, native_logits, mask, qtype_ids, warmup_scale=warmup_scale)
loss = 0.5 * rlcd_loss_from_logp(qw_logp, targets, mask, qtype_ids) + \
       0.5 * rlcd_loss_from_logp(nat_logp, targets, mask, qtype_ids)
```

---

**Implementation note (2026-12-21):** in the code block above, masked
probabilities are zeroed before `torch.log`. The forward value is finite because
`torch.where` selects `-1e9`, but `LogBackward0` produces `0/0 = NaN` at the
masked positions, which poisons all parameter gradients. The implemented
`src/qw_v2_chiral.py` therefore adds `probs = probs.clamp_min(1e-8)` after
normalization and before `torch.log`. The failed Stage-1 run and the gradient
diagnosis are recorded in `results_4090_30seed/QW_V2_STAGE1_STATUS.md`.

**Implementation note 2 (2026-12-22):** at `warmup_scale=0`, the stated
`0.5*RLCD(qw)+0.5*RLCD(nat)` does not equal Native when `rlcd_loss` is
stochastic: the two calls draw independent exploration noise. The implemented
`step_b1_case.py` uses a single native RLCD during warmup, and calls
`reset_arm_seed(seed)` again after `build_model` so head-construction RNG
consumption cannot shift the training dropout/noise stream.

**Implementation note 3 (2026-12-22):** for the active QW phase the two RLCD
calls use common random numbers (save/reset/restore the CPU and CUDA RNG state).
The anchor branch therefore cannot buy a free 2x Monte-Carlo variance reduction
relative to Native. The global RNG state after the step is the state after one
RLCD call. See `QW_V2_STAGE1_REPORT.md` Section 9.
