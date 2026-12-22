# QW-v2：面向低资源 Laya 的相位定向干涉与防坍缩量子游走实验方案

> 版本：1.2（2026-12-22 后验归因：HighSNR-NoPhase / Score-Only / Classical-Diff；手性相位 No-Go）
>
> 日期：2026-12-22
>
> 适用范围：Laya System 1 决策引擎低资源微调（25% / 250 cases 优先验证）
>
> 核心原则：**所有实验臂均在严格确定性底座（`--deterministic` + 每 arm 独立播种 + 固定 `make_epoch_case_order`）下运行；绝不触碰已消费的旧 400-case test。**

> **当前执行入口：`scripts/qwv2_crn_pilot.py`（原 9 runs：6 个原版 QW-v2 CRN 复核 + 3 个 QW-v2-HighSNR；后验新增 HighSNR-NoPhase、Score-Only、Classical-Diff，见 §0.7）。**
>
> **当前状态：QW-v2.1-NoZ Step 3 已判定 No-Go，不再作为主线；详见 §0。**
>
> **2026-12-22 收尾及后验归因：同配置 2080Ti Native 已补跑；HighSNR 均值 +0.48pp（2/3 seeds）但相位头在 E4–E8 近似为零；HighSNR-NoPhase 均值 0.756395，去掉相位分支后增益消失；Score-Only seed17 0.755760；Classical-Diff 3-seed 均值 0.752201，未复现 HighSNR。手性相位判 No-Go；不扩 10-seed；HighSNR +0.48pp 的活跃成分（score_chiral_slope/优化）仍未定，下一步另议。详见 §0.7 与 `results_2080/QW_V2_CRN_2080_REPORT.md`。**

---

## 0. 2026-12-22 修订：回到 QW-v2

### 0.1 结论先行

回到 **QW-v2** 是对的。`QW-v2.1-NoZ` 把演化时间从 `init_t=0.04` 推到
`init_t=0.08`、`t_max=0.20`，把 $O(t^2)$ 坏项放大了约 $25\times$，等于把
QW-v2 最关键的 SNR 结构改坏。它同时改了 CRN、$t$ 上界、`init_t`、学习率、
warmup 和 anchor $\mu$ 六个变量，因此从未在干净 CRN 下真正复测过**原版 QW-v2**。

当前路线是 **QW-v2 原版 CRN 复核 + QW-v2-HighSNR 精修**，不是继续
QW-v2.1-NoZ，也不是直接上 10-seed。

### 0.2 为什么 v2.1-NoZ 走歪：SNR 一阶/二阶分解

单激发量子游走的玻恩概率展开为

$$
p_j(t)=p_{0,j}
+\underbrace{2t\sum_{k\neq j}H_{jk}\sqrt{p_{0,j}p_{0,k}}\sin(\phi_j-\phi_k)}_{\text{好项：}O(t)\text{ 定向相长/相消干涉}}
+\underbrace{t^2\left((Ha)_j^2-a_j(H^2a)_j\right)}_{\text{坏项：}O(t^2)\text{ 盲目压平与负梯度陷阱}}
+O(t^3).
$$

因此有效信噪比为

$$
\mathrm{SNR}_{\mathrm{QW-v2}}
=\frac{\text{好项 }O(t)}{\text{坏项 }O(t^2)}
\propto \frac{2\sin(\Delta\phi)}{t}.
$$

`QW-v2.1-NoZ` 的改动方向与 SNR 相反：

| 维度 | QW-v2（Stage 1 / 原版） | QW-v2.1-NoZ（Step 3） | 后果 |
|---|---|---|---|
| 演化时间 $t$ | 稳在 `init_t=0.04`、`t_max=0.15` | `init_t=0.08`、`t_max=0.20` | $t$ 放大 2–5 倍，$t^2$ 坏项最多放大 25 倍 |
| 健康种子 17 / 43 | Full `0.7839 / 0.7724`；NLL `0.8742 / 0.8751` | `0.7727 / 0.7482` | 分别掉 `-1.12pp` / `-2.42pp`，把旧版退化重新请回来 |
| 相位头 | `phase_lr=2e-4`、`phase_wd=0.1` | 沿用 `2e-4`、`wd=0.1` | 梯度被 $2t$ 缩小，再被重衰减压死，`std(phi)` 端到端只剩 `0.0002–0.022` |
| 变量控制 | 原版 + double-RLCD 噪声 | 同时改 CRN / $t$ 上界 / `init_t` / lr / warmup / $\mu$ | 从未在干净 CRN 下测过原版 QW-v2；无法归因 |

关键对照：

- Native（CRN，3 seeds）：`0.785925 / 0.666063 / 0.778512`；
- QW-v2.1-NoZ（Step 3，3-seed mean）：Epoch 8 Macro `0.7313`，只赢 seed29，健康 seed17/43 都低于 Native；
- QW-v2.1-NoZ 的 `std(phi)` 已坍缩，说明 intended chiral phase 在端到端训练中没有工作；
- Anchor $\mu$ 扫描中，`mu=0.10` 在 seed17 Epoch 8 得到 `Macro=0.786755`（Native `0.785925`）、NLL `0.8723`、CaseAURC `0.5213`，说明低 $\mu$ 值得保留；
- 但仅降 $\mu$ 不能救回 `std(phi)`（mu=0 也只有约 0.02）；因此 HighSNR 必须同时压 $t$、解放相位头。

### 0.3 当前 9-run 计划（合并执行，约 25 分钟）

Native 的三条 4090 fp32 CRN 基线已锁定为 `0.785925 / 0.666063 / 0.778512`，当时判断无需重跑。2026-12-22 发现该基线与 2080Ti fp16-AMP 的 QW-v2 跨精度，已补跑 3 个同配置 2080Ti Native（§0.6），最终判定改用同配置对照。
只需补跑 **6 + 3 = 9 个 run**，seeds 固定 `17, 29, 43`，8 epochs，25% 250-case
分层 split，严格 `--deterministic`，CRN 共享噪声，评估 Epoch 4 / 6 / 8。

**Step 1：6 runs，先把干净 CRN 下的原版 QW-v2 钉住**

| arm | 关键配置 | 目的 |
|---|---|---|
| `QW-v2 NoPhase` | 原版：`init_t=0.04`、`t_max=0.15`、`t_min=0`、`scalar_lr=1e-3`、`phase` 关闭、`mu=0.5`、2-epoch warmup | 在 CRN 下确认无相位残差臂的真实底座 |
| `QW-v2 Full` | 同上 + `phase_head`、`score_chiral_slope`、`phase_lr=2e-4`、`phase_wd=0.1` | 确认原版 chiral phase 在干净 CRN 下到底有没有贡献 |

Step 1 只回答一个问题：**原版 QW-v2 自身在严格 CRN 下还剩多少优势？**
不要再用旧 Stage 1 的 double-RLCD 噪声结果替代这一步。

**Step 2：3 runs，QW-v2-HighSNR（只改三处）**

| 项 | 设置 |
|---|---|
| $t$ 上界 | `t_max=[0.05, 0.08, 0.08]`（choice / score / noul），`init_t=0.04`，`t_min=0.02`；$t^2\le 0.0064$ |
| 相位头 | `phase_lr=2e-3`、`phase_wd=0.0`；`beta_sem` 与 `score_chiral_slope` 也 `lr=2e-3`、`wd=0` |
| Anchor $\mu$ | `mu=0.10`（原版为 0.5），配现有 2-epoch warmup |

如果 HighSNR 后 `std(phi)` 仍被主干压到 0.02 量级，再单独做**一个**变量消融：
对 `phase_head` 输入使用 `z.detach()`，其余全部不变；不要把 `detach` 和别的改动一起上。

**Step 2 的验收重点是“健康种子 17 和 43 同时跑赢 Native”，不是 seed29-only 的均值。**

### 0.4 Go / No-Go（当前路线）

HighSNR 必须同时满足：

1. 健康种子 **seed17 与 seed43** 的 MacroPrimary 都高于同 CRN 的 Native；
2. 至少 2/3 seeds 的 MacroPrimary 高于 Native，且均值领先不是由 seed29 的 Native 崩塌单独驱动；
3. Raw NLL 不劣于 Native，seed 方差和最差 seed 不出现新的崩塌；
4. 相对同 CRN 的 `QW-v2 NoPhase` 有可解释的相位/残差增量，而不能只靠 $t$ 路径或 anchor 的额外训练；
5. 报告 `t_eff`、`std(phi)`、`beta_sem`、`score_chiral_slope`；相位必须明显高于已坍缩的 0.02 量级。

若 HighSNR 仍不满足上述条件：**停止端到端 10-seed 扩增**，回到冻结主干的二阶段
QW-v2 验证，或按原计划封档；不要用增加 seed 数来掩盖健康种子失败。

### 0.5 代码现状与执行对齐

当前代码已经支持该计划：

- `src/qw_v2_chiral.py`：支持标量或长度 3 的 `t_max` / `t_min`、`detach_phase`；
  并保留 masked-log 的 `clamp_min(1e-8)` 修复；
- `scripts/step_b1_case.py`：已接入 `qw_v2_highsnr`、逐题型 $t$ 上界、HighSNR
  优化器分组、CRN anchor 以及单次 RLCD warmup；
- `scripts/qwv2_crn_pilot.py`：默认一次跑 `qw_v2_nophase`、`qw_v2_full`、`qw_v2_highsnr`
  三臂 × 3 seeds = 9 runs，正好对应 §0.3；
- `QW-v2.1-NoZ` 的 Step 3 结论是 No-Go；它的 t 上界、NoZ 配置和旧 10-seed
  扩增计划不再作为当前主线。

> 重要：Step 1 使用 **mu=0.5** 的原版 QW-v2；Step 2 使用 **mu=0.10** 的 HighSNR。
> CRN 与 warmup 的随机数协议必须保持当前实现，不要回退到 double-RLCD。

### 0.6 最终补跑结果（2026-12-22）

原 `4090 fp32 Native` 与 `2080Ti fp16-AMP QW-v2` 跨精度，不能直接比较。补跑
3 个同配置 2080Ti Native（seeds 17/29/43，同样 `--amp --grad-checkpoint`）后，
E8 Macro 为 `0.762202 / 0.756983 / 0.752287`，3-seed 均值 `0.757157`；
QW-v2 NoPhase / Full / HighSNR 的 3-seed 均值为
`0.754643 / 0.748066 / 0.761936`，相对同配置 Native 分别为
`-0.25pp / -0.91pp / +0.48pp`。

HighSNR 只赢 seed29 和 seed43（`+1.07pp / +0.77pp`），健康种子 seed17 仍为
`-0.41pp`；`std(phi)=0.0018-0.0056 < 0.02`；E8 均值 `+0.48pp` 也低于 §3.3 的
`+0.6pp` 门槛。§0.4 的条件 1 与 5 失败。手性相位结论为 **No-Go**；不扩 10-seed，不回 4090 调参。
2026-12-22 后验归因（HighSNR-NoPhase / Score-Only / Classical-Diff）见 §0.7：
HighSNR +0.48pp 是相位分支依赖的，Classical-Diff 未复现；25% 线是否封档另议。详见
`results_2080/QW_V2_CRN_2080_REPORT.md`。

### 0.7 后验归因：HighSNR-NoPhase、Score-Only、Classical-Diff（2026-12-22）

三组后验都沿用同配置 2080Ti fp16-AMP/checkpoint、同一 25% split、CRN、2-epoch
warmup，在 GPU1 顺序运行；GPU0/2 当时被其他用户占用，未做三卡并行。

**HighSNR-NoPhase（3 seeds，去掉相位分支）**

配置：HighSNR 设 `use_phase=False`，保留 `mu=0.10`、HighSNR t 范围
（`t_max=[0.05,0.08,0.08]`、`t_min=0.02`）和 HighSNR 优化器分组；`use_phase=False`
同时去掉 `phase_head` 与 `score_chiral_slope`，保留 `z_norm`。

| Seed | Macro | Raw NLL | choice_acc | score_qwk | noul_acc |
|---:|---:|---:|---:|---:|---:|
| 17 | 0.748850 | 0.890267 | 0.7533 | 0.7466 | 0.7467 |
| 29 | 0.769625 | 0.892022 | 0.7600 | 0.7689 | 0.7800 |
| 43 | 0.750710 | 0.891400 | 0.7600 | 0.7521 | 0.7400 |
| mean | **0.756395** | **0.891230** | 0.7578 | 0.7559 | 0.7556 |

- 对 HighSNR −0.554pp，对 Native −0.076pp，对 NoPhase +0.175pp；HighSNR 对 NoPhase
  的 +0.729pp 在去掉相位分支后只剩 +0.175pp。去掉相位分支后 HighSNR 均值增益消失，
  所以 +0.48pp 是相位分支依赖的，不是低 anchor/t 范围的单独效应。
- 该消融不能单独区分 `phase_head` 与 `score_chiral_slope`；两者都被移除。E4–E8 的
  相位诊断（见下）表明活跃的是 `score_chiral_slope`，不是 1,025 参数的
  `phase_head`。

**相位头诊断**

- HighSNR E4–E8 的 `std(phi)` 约 0.0015–0.0063；`std(phi)/score_chiral_slope` 在
  3 seeds × 3 epochs 的 9 个点为 0.5627–0.5628，几乎恒定。
- `score_chiral_slope` 在 E4/E6/E8 为 0.0027–0.0111，E5 seed29 最高 0.01256；它确实
  在参与。`std(phi)` 几乎完全由 score 斜坡解释，`phase_head` 贡献可忽略。
- 代码检查：`phase_head` 初始化（std=0.01）和 HighSNR 优化器参数组均存在，无遗漏；
  其坍缩是优化/AMP 轨迹结果。E2/E3 的 `std(phi)` 当时未记录（`dev_items=None`），
  严格说不能排除早期短暂活跃；E4 已回到 0.0063 以下（最高 0.00626）。
- 结论：没有证据支持物理手性相位；旧“相位头和 slope 都很小、都没参与”的判断错误。

**Score-Only（仅 seed17）**

- 配置：保留相位头，`t_choice=t_noul=0`，score 用 HighSNR t 范围，`mu=0.10`。
- E8：Macro 0.755760，NLL 0.886822，choice 0.7667，qwk 0.7339，noul 0.7667。
  低于 Native seed17 0.762202；修好了 choice，但 qwk 掉得更多。seed29/43 未跑，
  不能作 3-seed 结论。

**Classical-Diff（3 seeds，3,078 参数 matched classical head）**

- 配置：`ClassicalMatchHead(single_linear=True)`，3,078 参数，gated residual +
  经典 1D 扩散，`mu=0.10`，2-epoch warmup；与 HighSNR 同 CRN/AMP/checkpoint。
  这是 3,078 参数 matched 对照，不是 §3.3 原计划的 1,025 参数残差对照。
- 实现说明：`torch.linalg.matrix_exp` 的反向在完整 AMP+checkpoint 图里卡在
  cuBLAS；改为 16 阶 Taylor 级数（12 阶对 `matrix_exp` 的最大误差 3.6e-7）；
  `p_diff` 先转 fp32 再 clamp/log，避免 fp16 clamp/log 的 NaN 梯度。QW arms 未改。

| Seed | Macro | Raw NLL | choice_acc | score_qwk | noul_acc |
|---:|---:|---:|---:|---:|---:|
| 17 | 0.761658 | 0.887035 | 0.7667 | 0.7516 | 0.7667 |
| 29 | 0.750223 | 0.888120 | 0.7467 | 0.7440 | 0.7600 |
| 43 | 0.744721 | 0.883180 | 0.7467 | 0.7475 | 0.7400 |
| mean | **0.752201** | **0.886112** | 0.7533 | 0.7477 | 0.7556 |

- 对 Native：Macro −0.496pp；choice/noul 都比 Native 低；qwk 仅 +0.07pp
  （0.747714 vs 0.747027）；NLL 略好（0.886112 vs 0.888805）。
- 对 HighSNR：Macro −0.973pp，qwk −1.365pp。seed17 0.761658 达标/略高于 HighSNR
  seed17；seed29 0.750223、seed43 0.744721 明显低于 Native。Classical-Diff
  未复现 HighSNR 的 3-seed 均值。
- “随便挂 3,078 个参数 + AMP + mu=0.10 就能复现 HighSNR”不成立；但 classical head
  没有 phase/score-slope/语义图通道，也不能据此证明量子优势。它说明 HighSNR 的均值
  不是这个 matched classical baseline 的通用参数/优化噪声。

**合并 E8 均值（3 seeds；Score-Only 仅 seed17）**

| Arm | Macro | Raw NLL | choice_acc | score_qwk | noul_acc | dMacro vs Native |
|---|---:|---:|---:|---:|---:|---:|
| Native | 0.757157 | 0.888805 | 0.762222 | 0.747027 | 0.762222 | - |
| NoPhase | 0.754643 | 0.887346 | 0.757778 | 0.755039 | 0.751111 | -0.25pp |
| Full | 0.748066 | 0.887395 | 0.753333 | 0.739755 | 0.751111 | -0.91pp |
| HighSNR | **0.761936** | 0.886850 | 0.760000 | **0.761362** | 0.764444 | **+0.48pp** |
| HighSNR-NoPhase | 0.756395 | 0.891230 | 0.757778 | 0.755852 | 0.755556 | -0.08pp |
| Classical-Diff | 0.752201 | **0.886112** | 0.753333 | 0.747714 | 0.755556 | -0.50pp |
| Score-Only (seed17 only) | 0.755760 | 0.886822 | 0.766667 | 0.733948 | 0.766667 | -0.64pp* |

*Score-Only 对 Native seed17 的单 seed 差，不是 3-seed 均值。

**结论**

- 手性相位：No-Go。相位头近似为零；HighSNR 的 +0.48pp 是相位分支依赖的，活跃成分
  最可能是 `score_chiral_slope`/优化轨迹。
- HighSNR +0.48pp（2/3 seeds）仍是唯一高于 Native 的 3-seed 臂，但低于 +0.6pp
  预注册门槛，seed17 仍低于 Native，且相位头不工作。
- 用户设定的 Classical-Diff 封档条件（均值 0.757–0.762 或追平/超过 HighSNR）未满足；
  25% 线不按该条件封档。
- 不扩 10-seed。下一步三选一：(a) pure fp32 HighSNR 复现，区分 AMP；(b) 补
  Score-Only seed29/43；(c) 转三个新栖息地（冻结编码器 fp32 DT+QW、20% 标注噪声、
  纯序数基准）。开始前需拍板。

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

### 3.1 历史 Stage 1（已完成，仅存档；当前执行以 §0.3 为准）：4 臂 × 3-seed 干净验真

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

### 3.3 历史 Go / No-Go 放行门槛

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
