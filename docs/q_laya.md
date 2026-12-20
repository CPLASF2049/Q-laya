# Q-Laya 下一步实验计划（2026-12-20 · 修订版 v2）

本计划从当前已确认的结果出发，不重复已经完成的实验；目标是把“旧 Q8 没有带来增量”的原因拆成可检验的问题，并用 **硬阈值 Gate 化流程** 决定是否继续投入 Stage-B 大算力。**旧 400-case test 已消费，新实验不得再拿它做确认性 holdout。**

**v2 核心修正摘要（相对初版）：**
1. **新增 Step 0（P1 解剖）**：检验 `Hybrid linear (+0.24pp)` 是残差信息增量还是额外 epoch 下新参数的优化器/步长效应。
2. **修复 CV 泄漏与统计功效**：禁止用已在 `train` 上微调过的 `Native-continued` 特征做 CV；改用 **基座 zero-shot 特征 + `train+dev`（1,100 cases / 5,500 decisions）5-fold case-level OOF**，标准误缩小至约 1/3.3。
3. **剥离温度缩放假赢**：引入 `Native + T*`（单温度参数）为最低门槛基线，并用 `native_detached / T*` 构造残差目标，同时报重校准后 `NLL/Brier_soft/RPS` 与排序/判别指标 `MacroPrimary`。
4. **先冻结共享 `W_p`**：Gate 1 先用训练集拟合的固定正交 SVD 投影基对比量子/经典头（仅 ~140–200 参数），避免上万维投影矩阵掩盖量子块贡献。
5. **修正方案 A/B/C 的数学与工程实现**：
   - 方案 A：明确 `IsingZZ -> RZ -> RX(meas_rx) -> RY(meas_ry)` 无冗余完整 Euler 旋转；对比 `RMSNorm+arctan` 与 `z-score+arctan`；`meas_rx/ry, in_scale, logit_scale` 排除 `weight_decay`。
   - 方案 B：7q（2 context + 5 padded options）向量化掩码耦合 + `[native_logit, δ]` 双特征残差输入；附 `stage-a` set-level 缓存要求。
   - 方案 C：用 PyTorch `L-BFGS` + Nyström 解**严格凸的组内 masked softmax CE**；补 `PQK-noent`（无纠缠乘积态）与 `Linear(Φ_PQK)` 绝杀消融。
6. **附录直接内嵌可复用参考实现代码**：`SIRVQCv2Block`、`Gate 0a` 梯度与死参数单测、`PE-QSet` 7q 掩码电路、`PQK / PQK-noent` 组内 softmax 凸核优化脚本。

---

## 0. 已确认的当前基线

- Clean 30-seed RTX 4090 重跑：Hybrid Q8 的 test MacroPrimary 0.8080、overall accuracy 0.7669；Native（4-epoch Stage B）0.7820 / 0.7369。原分析报告中的 Hybrid−Native 为 +2.60pp / +3.00pp。
- **P0 预算对照（2026-12-20）**：Native-continued（Native 后再训 4 个 Stage-B epoch，无 residual）达到 **0.8085 / 0.7676**，与 Hybrid Q8 持平；Hybrid Q8 − Native-continued = **−0.06pp / −0.07pp**（区间含 0）。因此原来的 +2.60pp / +3.00pp 是**额外 4 个 Stage-B epoch 的训练预算效应**。见 [P0_REPORT.md](../results_4090_30seed/P0_REPORT.md)。
- **gate 诊断**：30 个 hybrid checkpoint 的最终 `gate` 均值 **0.04945**（初始 0.05，范围 0.04865–0.05090）；`gate=0` 的评估与 Hybrid Q8 一致，残差分支基本没有参与决策。
- **匹配经典 residual 对照（30 seeds）**：
  - Hybrid MLP：test MacroPrimary 0.8072 / overall 0.7667；与 Hybrid Q8 统计上不可区分。
  - Hybrid linear（低秩）：0.8110 / 0.7703；在主指标、soft accuracy、Brier 上略优于 Q8。
  - 结论：旧结果**不支持 Q8 相对匹配经典 residual 的增益**。
- **P1 全维 residual 对照（2026-12-20）**：Hybrid full linear 0.8109 / 0.7703，Hybrid full MLP 0.8092 / 0.7689；Hybrid Q8 0.8080 / 0.7669，Native-continued 0.8085 / 0.7676。Full linear 相对 Native-continued 为 +0.24pp / +0.27pp；Q8 相对 full linear 为 −0.29pp / −0.34pp（区间不含 0）。**8D 投影是一个小瓶颈，但去掉后仍没有 Q8 特异性增益。** 见 [P1_REPORT.md](../results_4090_30seed/P1_REPORT.md)。
- 已完成的配套分析：逐 decision 的 test records、case-level bootstrap、soft accuracy / workflow accuracy、官方 `laya-typed-decisions` 同 harness 评估。见 [SUPPLEMENT_2026-12-19.md](../results_4090_30seed/SUPPLEMENT_2026-12-19.md)。

**直接推论**：下一步不能再比较“Hybrid vs 4-epoch Native”，也不能再以“超过 Native”作为电路有效的证据。所有新模型的主基线改为 **Native-continued（同总预算）**，且特征级筛选必须先击败 **`Native + T*`**，再击败**同冻结投影基、同参数/同结构预算的经典对照**。

---

## 1. 先钉死根因：待检验假设与最便宜的测试

| 假设 | 现象/依据 | 最便宜的检验 | 若成立 | 若不成立 |
|---|---|---|---|---|
| **H0：P1 的 +0.24pp 是优化器假象** | 8D `Hybrid linear` (0.8110) 与 1024D `full linear` (0.8109) 几乎完全重合，线性加线性并未增加表达力 | **Step 0**：查 P1 checkpoint 等效权重偏移 `‖w_eff - w_native_cont‖`；补跑 `Native-continued (fresh final_linear LR)` | 说明额外步长/动量刷新解释了残差增益，下调对末端残差余量的预期 | 说明确实存在可拟合的非线性/正则收益 |
| **H1：8D 瓶颈吃掉信号** | Stage-A 低秩扫描中 r=8 明显低于 r=64/Native；Stage-B 中 Q8/MLP-only 也低于 Native | Gate 1 在**冻结正交 SVD 基**下统一比较 r=8/32/64 | 优先用更宽投影 / 分块多电路路线 | 不再把维度瓶颈当作主因 |
| **H2：v1 末层 RZ 是死参数** | v1 最后一层测量只有 Z/ZZ；16 个末层 RZ 参数（16/128 VQC 参数，非整头比例）与 Z 串对易 | Gate 0a 自动微分检查 `theta[3,:,2:4]` 梯度是否为 0 | 在 v2 中用 `RX→RY` 让末层 `RZ` 进入可观测通道 | 说明该诊断不成立，删去此假设 |
| **H3：full-ring CNOT 造成高权重奇偶观测** | 按逆序 CNOT 传播会把 `Z_k` 拉成高阶 parity string，破坏局域性 | Gate 0a 用 Pauli 传播记录权重/偏置；对比 depth-1 并行 `IsingZZ` | 改用并行 `IsingZZ` / 对称匹配层，不用阶梯式 ring | 不作结构改动 |
| **H4：固定 Z 基测量丢相位信息** | 当前只有 Z/ZZ 期望；末层之后无可训练测量基旋转 | Gate 0a 验证 `RX(meas_rx)→RY(meas_ry)` 后 X/Y/Z 三个方向均可达（**只加 RY 无法测 Y**） | 保留无冗余 `RZ→RX→RY` 完整单比特测量旋转 | 保留 Z 基，不宣称覆盖 Bloch 球 |
| **H5：gate/初始化/双重缩放造成残差死锁** | gate 几乎不动；gate=0 与 hybrid 相同；`gate * logit_scale` 双重缩放易互相对抗 | 冻结 Native + 温度预缩放 `native_detached / T*`，固定 `α ∈ {0.2, 0.5}`（冻结 `logit_scale=1`）或固定 `α=1`（放开 `logit_scale`） | 采用残差预热 + 单一尺度参数化；Gate 2 才联合微调 | 若仍有梯度而学不动，排查输出方差与 lr |
| **H6：单候选项独立打分缺少相对竞争** | 当前 scorer 逐 option 评分；无跨候选显式交互 | `PE-QSet`（7q padding 掩码，吃 `[native_logit, δ]`） vs 同输入 `DeepSets` 与 `Set-LogitNorm MLP` | 进入 PE-QSet 路线，并拆开汇报 `choice/score/noul` | 放弃跨候选结构主线 |
| **H7：量子特征几何本身无增量** | 经典 RBF 或单纯三角升维可能解释一切 | `PQK` vs **`PQK-noent`** vs `Linear(Φ_PQK)` vs `RBF(raw_r)` vs `RFF`（组内 masked softmax 凸优化） | 说明**纠缠量子特征空间**有独立信号 | 停止“量子特异性”主张，最多保留经典特征结论 |

---

## 2. 前置协议（Gate 0 之前/同时完成）

- **防泄漏 CV 与统计功效**：
  - **严禁**用已在 `train` 上微调 8 个 epoch 的 `Native-continued` 特征做 case-level CV 或训练 Gate 0b/0c/1 模型。
  - 统一使用**基座 zero-shot 特征**在 **`train + dev`（1,100 cases / 5,500 decisions）** 上做 **5-fold case-level OOF**（同一 case 全部 5 条决策同折）。相比原 `dev=100`（翻 1 条 `choice/noul` 跳 `0.67pp`），5-fold OOF 标准误缩小到约 $1/3.3$。
  - 若使用 `Native-continued` 特征，只能用于严格 OOS 评估（`calib` / 新 holdout），或按 CV 折分别重训对应折的 `Native-continued`。
- **剥离温度缩放假赢**：
  - 所有残差头训练前，先在训练折上拟合单标量温度 $T^*$，以 `native_detached / T*` 作为基准输入残差损失。
  - Gate 0b/0c/1 全部增设 **`Native + T*`** 为最低门槛基线，同时汇报**重校准后的 `NLL` / `Brier_soft` / `score RPS`** 与温度无关的 `MacroPrimary` / `QWK`。
- **新建独立 holdout**：
  - 首选外部 OOD 同 schema 数据集（可从前期规划的 `SST-5 / Banking77 / CLINC150 / BoolQ / FEVER` 中冻结一个外部子集作为只开一次的 holdout，如实标注 `one-hot` 与 `teacher soft-prob` 差异）。
  - 在官方 4 个 workflow 上构造 **LOWO** 时，若包含旧 400-case test，必须标注为**探索性泛化评估**，不能宣称独立确认。
- **新预注册**：在跑 Gate 1 前锁定 `docs/PREREGISTRATION_NEXT_2026-12-20.md`，写死硬阈值 Go/No-Go、候选列表、经典对照、split、seeds 与 Gate 3 的两个 primary endpoints。

---

## 3. Step 0 与 Gate 0：排雷、P1 解剖与天花板探针

### Step 0 — P1 解剖（10 分钟，优先执行）

1. 读取已有 P1 checkpoint，计算 `Hybrid linear`、`Hybrid full linear`、`Hybrid MLP` 相对于 `Native-continued` 的最终 `gate` 与等效线性权重偏移 $\|w_{\text{eff}} - w_{\text{native-cont}}\|_2$（以及 cosine 相似度）。
2. 补跑一个零新增参数对照：**`Native-continued (fresh final_linear LR)`**（同 8 epochs，仅在后 4 epochs 给原有 `final_linear` 刷新学习率或放大步长至与 residual 头匹配）。
3. **判读**：若刷新 LR 的纯 Native 也能达到 `~0.811`，则确认 P1 的 `+0.24pp` 主要是优化器效应。

### Gate 0a — v1/v2 梯度、死参数与覆盖率单测

交付：`tests/test_vqc_gradients.py`（见附录 A.2）与 `src/vqc_v2.py`（见附录 A.1）。

必须覆盖：
1. **v1 死参数**：64 条决策 cached features + `soft-CE`，验证 `theta[3,:,2:4]` 梯度范数严格为 `0`（同时报告占 VQC 参数 `16/128 = 12.5%` 和占整头参数两种比例）。
2. **v2 梯度与非冗余测量旋转**：验证 `ry_w/b`、`rz_w/b`、`rzz_w/b`（IQP on/off）、`meas_rx`、`meas_ry`、`in_scale`、`readout`、`logit_scale` 全部非零且有限。
   - **代数说明**：由于 $[R_Z, \text{IsingZZ}]=0$，层内 `RZ` 已可穿到 `IsingZZ` 后；只需在 `IsingZZ` 后接 **`RX(meas_rx) → RY(meas_ry)`** 即构成完整 3 参数 Euler `Z-X-Y` 旋转：
     $$(R_Y(\psi) R_X(\phi))^\dagger Z (R_Y(\psi) R_X(\phi)) = \cos\psi\cos\phi\, Z + \cos\psi\sin\phi\, Y - \sin\psi\, X$$
   - 核对参数数（不含投影）：单块 `Q8-v2`（`L=2`, IQP 开）=`141` 参数；`8×4q-v2`（共享 VQC 权重，每块独立 `in_scale` 与读出）=`161` 参数。
   - **Optimizer 配置**：`weight_decay=0` 作用于 `meas_rx`, `meas_ry`, `in_scale`, `logit_scale`，防止测量旋转被拉回 `0`。
3. **输入归一化对照**：在 64 条决策 overfit smoke 上对比 **`RMSNorm + arctan`**（丢弃模长）与 **`z-score + arctan`**（训练集逐维标准化，保留幅度信息）。
4. **Pauli 权重/偏置**：数值或符号验证 v1 阶梯 `full-ring CNOT` 造成的有效观测量权重不对称，对比 v2 并行 depth-1 `IsingZZ`。
5. **PE-QSet（附录 B）**：验证 7q 掩码版在打乱 option 顺序时 logits 严格跟随置换，padding 比特完全解耦，梯度全组非零。

**Go 条件**：v1 死参数复现、v2 全部参数组梯度非零无 NaN、64-decision overfit loss 下降至接近 0。

### Gate 0b — 经典非线性天花板探针（防泄漏 5-fold OOF）

- 特征：基座 zero-shot 冻结 trunk 特征；在 `train + dev`（1,100 cases）上做 **5-fold case-level OOF**。
- 模型：`Native + T*`（最低门槛）、全维 `Linear residual`、全维 `MLP (1024→128→64→1)`、经典 `RBF` 核（组内 masked softmax）、`DeepSets`（跨候选项）。
- 数据场景：全量（5-fold OOF）为主，同时做 10% / 25% 低数据抽样（case-level 分层）；10 seeds。
- **硬阈值 Go/No-Go**：若全量数据上所有强经典头相对 `Native + T*` 的配对 95% bootstrap CI **均未越过** `ΔNLL < -0.005` **或** `ΔMacroPrimary > +0.3pp`（重校准后），判定“全量 `typed-decisions` 最终标量槽位已接近饱和”，**直接跳过全量数据的 Stage-B 电路主线**，把预算切向低数据（10%/25%）与 LOWO / 外部 OOD。

### Gate 0c — PQK 量子核与经典核控制检查（组内 softmax 凸优化）

- 实现见附录 C：在训练集拟合的正交 SVD 子空间 `r=8/16/32/64` 上，用 4q/8q 分块固定/浅层 IQP 编码提取 1-RDM Bloch 向量 `Φ_PQK`（维度 `3r`）。
- **必须使用组内 masked softmax CE + L2 正则（PyTorch `L-BFGS` 精确核或 Nyström）**，不得用独立二分类逻辑回归或 Ridge 近似多选/评分损失。
- **必配绝杀消融与同口径对照**：
  1. `PQK`（纠缠 IQP 1-RDM 的 RBF 核）；
  2. **`PQK-noent`**（去掉 `IsingZZ` 的乘积态 1-RDM RBF 核，区分纠缠贡献 vs 三角升维）；
  3. **`Linear(Φ_PQK)`**（区分核方法 vs 特征升维）；
  4. `RBF(raw_r)` 与 `RFF(raw_r)`（经典同维核对照）。
- **超参对齐**：所有核统一使用各自训练集距离的 **median heuristic × 相同的相对 `γ` 网格**，在内折 CV 上选 `(γ, λ)`。
- **Go 条件**：`PQK` 在至少一个预先定义场景（全量/低数据/LOWO）上重校准 `NLL/Brier_soft` 或 `MacroPrimary` 的配对 95% CI 下界同时优于 `RBF(raw_r)` **且**优于 `PQK-noent`。否则停止 C 线“量子特征几何优势”主张。

---

## 4. Gate 1：Stage-A 公平筛选（冻结共享投影基）

**进入条件**：A/B 通过 Gate 0a、C 通过 Gate 0c；按 Gate 0b 结果决定主场景是全量还是低数据/LOWO。

- **两步投影策略**：
  1. **Step 1a（主力判定）**：**冻结**由训练集拟合的共享正交 SVD 投影基 `W_p`（对 `Native` 权重方向正交），确保量子头与经典头比拼的只是头部 `~140–200` 个参数，而不是上万维可训练投影矩阵。
  2. **Step 1b（仅胜出者）**：放开 `W_p` 联合训练，并补无隐藏层 `LowRankLinear: d→r→1` 对照。
- **消除双重缩放**：固定 `α ∈ {0.2, 0.5}` 时冻结 `logit_scale=1.0`；放开 `logit_scale` 时固定 `α=1.0`。目标统一用 `CE(native_detached / T* + α * head(z), y)`（先跑 `soft-CE`，胜出者再补 `RLCD`）。
- **候选矩阵**：

| 路线 | 候选 | 输入维度/结构 | 必配经典对照 |
|---|---|---|---|
| **方案 A（修复）** | `SIR-VQC v1`（基线），`Q8-v2`（8q, L=2, `RX→RY`, IQP on/off） | 冻结 `W_p`：`d→8` | `MLP-matched`（`8→9→5→1`） |
| **方案 A（扩宽）** | `8×4q-v2`（32D），`16×4q-v2`（64D），共享权重分块读出 | 冻结 `W_p`：`d→32/64` | 同分块 `Block-MLP` |
| **方案 B（跨候选）** | `PE-QSet`（7q padding 掩码，2 context + 5 options，每选项双特征 `[s_nat, δ]`） | 组内缓存（需存 `case_id/question_id`） | 同双特征 `DeepSets` + 极简 `Set-LogitNorm MLP` |
| **方案 C（核方法）** | `PQK`（仅 Gate 0c 通过后保留） | `r=8/16/32/64` | `PQK-noent`、`Linear(Φ_PQK)`、`RBF`、`RFF` |

- **PE-QSet 拆分汇报**：必须拆开报告 `choice`、`score`、`noul` 三类指标（置换等变天然贴合 `choice/noul`，`score` 依赖 marker 传递序数信息）。
- **硬阈值 Go 条件**：相对同冻结投影基经典对照，在预指定的至少一个主筛选指标上配对 95% bootstrap CI 下界 **`> 0`**，且 10 seeds 方向一致（不靠单个 seed）。

---

## 5. Gate 2（Stage-B 预算对齐）与 Gate 3（新 Holdout 确认）

- **Gate 2**：仅让 Gate 1 各正交方向唯一胜出的 1 个候选进入。先跑 5–10 seeds pilot：
  - 必有 arms：`Native-continued`（总 8 epochs，主基线）、同协议最佳经典 residual、候选量子 residual；
  - 统一 1–2 epochs 头部残差预热（量子与经典同步），随后同优化器/LR/数据顺序联合微调；
  - 必做消融：`no-ent (rzz=0)`、`fixed meas (RX/RY=0)`、`random-θ`、`1-local vs 2-local`、`L=2 vs L=3`；
  - 同步报告 wall-clock、显存与单题推理延迟；仅在同时优于 `Native-continued` **和**最佳经典对照的 CI 条件下才扩至 30 seeds。
- **Gate 3**：冻结唯一胜出模型与代码，在新建外部 OOD holdout 上**仅解封一次**，按新预注册的两个 primary endpoints 如实报告（负结果同样报告）。

---

## 6. 修订后立即执行顺序

1. **Step 0**：P1 checkpoint 解剖 + `Native-continued (fresh final_linear LR)`（10 分钟）。
2. **并行**：`Gate 0a-A`（跑附录 A 单测验证 v1 死参数与 v2 梯度）、`Gate 0b`（基座特征 5-fold `train+dev` OOF + `Native + T*`）、`Gate 0c`（跑附录 C `PQK / PQK-noent / RBF` 凸核脚本）。
3. **写 `docs/PREREGISTRATION_NEXT_2026-12-20.md`**：锁定上述硬阈值、冻结投影协议与新外部 OOD split。
4. **Gate 0a-B + Gate 1**：`PE-QSet`（附录 B）通过置换等变后，在冻结共享投影基下完成 10-seed 筛选。
5. **Gate 2 → Gate 3**：仅胜出者进入 Stage-B 与一次确认。

---

## 附录 A：方案 A 代码（`src/vqc_v2.py` 与 `tests/test_vqc_gradients.py`）

### A.1 `SIRVQCv2Block`（无冗余 `RX→RY` 测量旋转 + 可选 `RMSNorm` / `z-score`）

```python
import math
import torch
import torch.nn as nn
import pennylane as qml


class SIRVQCv2Block(nn.Module):
    """零死参数、对称 depth-1 IsingZZ + IQP 编码 + 完整无冗余 RX->RY 测量基旋转"""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        use_iqp: bool = True,
        input_norm: str = "zscore",  # "zscore" (保留模长) 或 "rmsnorm" (丢弃模长)
        use_meas_rot: bool = True,
    ):
        super().__init__()
        assert n_qubits % 2 == 0
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.use_iqp = use_iqp
        self.input_norm = input_norm
        self.use_meas_rot = use_meas_rot
        n_pairs = n_qubits // 2
        n_obs = n_qubits + n_qubits * (n_qubits - 1) // 2

        # 单比特仿射 data re-uploading
        self.ry_w = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.5 + 0.5)
        self.ry_b = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.2)
        self.rz_w = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.5)
        self.rz_b = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.2)

        # 并行 depth-1 纠缠层（近零初始化：远离贫瘠高原且配合测量旋转梯度非零）
        self.rzz_b = nn.Parameter(torch.randn(n_layers, n_pairs) * 0.05)
        if use_iqp:
            self.rzz_w = nn.Parameter(torch.randn(n_layers, n_pairs) * 0.05)
        else:
            self.register_buffer("rzz_w", torch.zeros(n_layers, n_pairs))

        # 完整无冗余单比特测量基旋转：IsingZZ -> RZ -> RX -> RY 覆盖完整 Bloch 球面
        if use_meas_rot:
            self.meas_rx = nn.Parameter(torch.full((n_qubits,), math.pi / 4) + torch.randn(n_qubits) * 0.1)
            self.meas_ry = nn.Parameter(torch.full((n_qubits,), math.pi / 4) + torch.randn(n_qubits) * 0.1)
        else:
            self.register_buffer("meas_rx", torch.zeros(n_qubits))
            self.register_buffer("meas_ry", torch.zeros(n_qubits))

        # 输入缩放 & 读出（建议在 optimizer 中对 meas_rx/ry, in_scale, logit_scale 设 weight_decay=0）
        self.in_scale = nn.Parameter(torch.ones(n_qubits))
        self.readout = nn.Linear(n_obs, 1, bias=False)
        nn.init.normal_(self.readout.weight, std=1.0 / math.sqrt(n_obs))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qnode(x, ry_w, ry_b, rz_w, rz_b, rzz_w, rzz_b, meas_rx, meas_ry):
            for l in range(n_layers):
                for q in range(n_qubits):
                    qml.RY(ry_w[l, q] * x[..., q] + ry_b[l, q], wires=q)
                    qml.RZ(rz_w[l, q] * x[..., q] + rz_b[l, q], wires=q)
                if l % 2 == 0:
                    pairs = [(q, q + 1) for q in range(0, n_qubits, 2)]
                else:
                    pairs = [(q, (q + 1) % n_qubits) for q in range(1, n_qubits, 2)]
                for e, (a, b) in enumerate(pairs):
                    angle = rzz_w[l, e] * (x[..., a] * x[..., b]) + rzz_b[l, e]
                    qml.IsingZZ(angle, wires=[a, b])
            for q in range(n_qubits):
                qml.RX(meas_rx[q], wires=q)
                qml.RY(meas_ry[q], wires=q)
            z = [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
            zz = [
                qml.expval(qml.PauliZ(q) @ qml.PauliZ(r))
                for q in range(n_qubits) for r in range(q + 1, n_qubits)
            ]
            return torch.stack(z + zz, dim=-1)

        self.qnode = qnode

    def no_weight_decay_params(self):
        return [p for n, p in self.named_parameters() if n in {"meas_rx", "meas_ry", "in_scale", "logit_scale"}]

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # v: [N, n_qubits]；zscore 模式下要求上游已用训练集 mean/std 标准化
        if self.input_norm == "rmsnorm":
            v = v / (v.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        x = torch.arctan(self.in_scale * v)
        obs = self.qnode(
            x, self.ry_w, self.ry_b, self.rz_w, self.rz_b,
            self.rzz_w, self.rzz_b, self.meas_rx, self.meas_ry,
        ).to(v.dtype)
        return self.logit_scale * self.readout(obs).squeeze(-1)
```

### A.2 `Gate 0a` 梯度与死参数快速单测（`tests/test_vqc_gradients.py`）

```python
import torch
import pennylane as qml
from src.vqc_v2 import SIRVQCv2Block


def test_v1_last_layer_rz_dead():
    """验证旧版 v1 末层 full-ring CNOT + Z/ZZ 读出下 theta[3, :, 2:4] 梯度恒为 0"""
    torch.manual_seed(17)
    n_qubits, n_layers = 8, 4
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def v1_circuit(x, theta):
        for l in range(n_layers):
            for q in range(n_qubits):
                qml.RY(theta[l, q, 0] * x[..., q] + theta[l, q, 1], wires=q)
                qml.RZ(theta[l, q, 2] * x[..., q] + theta[l, q, 3], wires=q)
            if l < 3:
                pairs = [(0,1),(2,3),(4,5),(6,7)] if l % 2 == 0 else [(1,2),(3,4),(5,6),(7,0)]
            else:
                pairs = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,0)]
            for a, b in pairs:
                qml.CNOT(wires=[a, b])
        z = [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
        zz = [qml.expval(qml.PauliZ(q) @ qml.PauliZ(r)) for q in range(n_qubits) for r in range(q + 1, n_qubits)]
        return torch.stack(z + zz, dim=-1)

    x = torch.randn(16, n_qubits) * 0.5
    theta = torch.randn(n_layers, n_qubits, 4, requires_grad=True)
    w = torch.randn(36)
    loss = (v1_circuit(x, theta) @ w).pow(2).mean()
    loss.backward()

    rz_last_grad = theta.grad[3, :, 2:4].abs().max().item()
    ry_last_grad = theta.grad[3, :, 0:2].norm().item()
    print(f"[v1] theta[3,:,2:4] max|grad| = {rz_last_grad:.3e}, theta[3,:,0:2] norm = {ry_last_grad:.3e}")
    assert rz_last_grad < 1e-6, "预期 v1 末层 RZ 为死参数（梯度≈0）"
    assert ry_last_grad > 1e-4


def test_v2_all_params_alive():
    """验证新版 v2 全部参数组梯度非零且无 NaN"""
    torch.manual_seed(17)
    model = SIRVQCv2Block(n_qubits=8, n_layers=2, use_iqp=True, input_norm="zscore", use_meas_rot=True)
    x = torch.randn(16, 8)
    loss = model(x).pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} grad is None"
        assert torch.isfinite(p.grad).all(), f"{name} has NaN/Inf grad"
        gn = p.grad.norm().item()
        print(f"[v2] {name:12s} grad_norm = {gn:.4e}")
        assert gn > 1e-6, f"{name} gradient vanished ({gn})"


if __name__ == "__main__":
    test_v1_last_layer_rz_dead()
    test_v2_all_params_alive()
    print("ALL GATE-0A CHECKS PASSED.")
```

---

## 附录 B：方案 B 代码（`PE-QSet` 7q 掩码版置换等变电路）

```python
import math
import torch
import torch.nn as nn
import pennylane as qml


class PEQSetResidualHead(nn.Module):
    """2 context qubits + 5 padded option qubits; 严格置换等变 + padding 完全解耦"""

    def __init__(self, n_ctx: int = 2, max_k: int = 5, n_layers: int = 2):
        super().__init__()
        self.n_ctx = n_ctx
        self.max_k = max_k
        self.n_layers = n_layers
        n_total = n_ctx + max_k

        # context 参数
        self.ctx_ry_w = nn.Parameter(torch.randn(n_layers, n_ctx) * 0.3 + 0.5)
        self.ctx_ry_b = nn.Parameter(torch.randn(n_layers, n_ctx) * 0.1)
        # option 共享参数：吃双特征 [native_logit, orthogonal_delta]
        self.opt_ry_w = nn.Parameter(torch.randn(n_layers) * 0.3 + 0.5)
        self.opt_ry_b = nn.Parameter(torch.randn(n_layers) * 0.1)
        self.opt_rz_w = nn.Parameter(torch.randn(n_layers) * 0.3 + 0.5)
        self.opt_rz_b = nn.Parameter(torch.randn(n_layers) * 0.1)
        # 共享交互强度
        self.j_ctx = nn.Parameter(torch.randn(n_layers, n_ctx) * 0.05)
        self.j_opt = nn.Parameter(torch.randn(n_layers) * 0.05)
        # 共享测量基旋转
        self.meas_rx = nn.Parameter(torch.full((1,), math.pi / 4))
        self.meas_ry = nn.Parameter(torch.full((1,), math.pi / 4))
        # 置换等变读出权重
        self.w_z = nn.Parameter(torch.tensor(0.2))
        self.w_ctx = nn.Parameter(torch.randn(n_ctx) * 0.1)
        self.w_pair = nn.Parameter(torch.tensor(0.1))

        dev = qml.device("default.qubit", wires=n_total)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qnode(ctx_x, opt_u0, opt_u1, mask):
            # ctx_x: [B, n_ctx]; opt_u0/u1/mask: [B, max_k]
            for l in range(n_layers):
                for c in range(n_ctx):
                    qml.RY(self.ctx_ry_w[l, c] * ctx_x[..., c] + self.ctx_ry_b[l, c], wires=c)
                for i in range(max_k):
                    w = n_ctx + i
                    m_i = mask[..., i]
                    qml.RY(m_i * (self.opt_ry_w[l] * opt_u0[..., i] + self.opt_ry_b[l]), wires=w)
                    qml.RZ(m_i * (self.opt_rz_w[l] * opt_u1[..., i] + self.opt_rz_b[l]), wires=w)
                # context-option 耦合（padding 位置乘 0 => IsingZZ(0)=I）
                for c in range(n_ctx):
                    for i in range(max_k):
                        qml.IsingZZ(mask[..., i] * self.j_ctx[l, c], wires=[c, n_ctx + i])
                # option-option 全连接竞争（对易，严格与顺序无关）
                for i in range(max_k):
                    for j in range(i + 1, max_k):
                        m_ij = mask[..., i] * mask[..., j]
                        qml.IsingZZ(m_ij * self.j_opt[l], wires=[n_ctx + i, n_ctx + j])
            for i in range(max_k):
                w = n_ctx + i
                qml.RX(self.meas_rx[0], wires=w)
                qml.RY(self.meas_ry[0], wires=w)
            z_opt = [qml.expval(qml.PauliZ(n_ctx + i)) for i in range(max_k)]
            zz_ctx = [qml.expval(qml.PauliZ(c) @ qml.PauliZ(n_ctx + i)) for i in range(max_k) for c in range(n_ctx)]
            zz_pair = [qml.expval(qml.PauliZ(n_ctx + i) @ qml.PauliZ(n_ctx + j)) for i in range(max_k) for j in range(max_k) if i != j]
            return torch.stack(z_opt + zz_ctx + zz_pair, dim=-1)

        self.qnode = qnode

    def forward(self, ctx_x, opt_u0, opt_u1, mask):
        # mask: [B, K] bool/float, assert K <= self.max_k
        assert opt_u0.size(-1) <= self.max_k
        ctx_a = torch.arctan(ctx_x)
        u0_a = torch.arctan(opt_u0)
        u1_a = torch.arctan(opt_u1)
        m = mask.to(ctx_x.dtype)
        B = ctx_x.size(0)
        raw = self.qnode(ctx_a, u0_a, u1_a, m).to(ctx_x.dtype)
        K = self.max_k
        z_opt = raw[:, :K]
        zz_ctx = raw[:, K:K + K * self.n_ctx].view(B, K, self.n_ctx)
        zz_pair = raw[:, K + K * self.n_ctx:].view(B, K, K - 1)

        # 按有效 K_active - 1 安全归一化
        k_active = m.sum(dim=-1, keepdim=True).clamp(min=2.0) - 1.0
        # 构造不含自身 i==j 的 mask
        eye = torch.eye(K, device=m.device, dtype=m.dtype)
        m_other = m.unsqueeze(1).expand(B, K, K)[~eye.bool().unsqueeze(0).expand(B, -1, -1)].view(B, K, K - 1)
        pair_mean = (zz_pair * m_other).sum(dim=-1) / k_active

        delta = self.w_z * z_opt + (zz_ctx * self.w_ctx).sum(dim=-1) + self.w_pair * pair_mean
        return delta * m
```

---

## 附录 C：方案 C 代码（`PQK` vs `PQK-noent` 组内 masked softmax 凸核优化）

```python
import torch
import torch.nn.functional as F


def group_masked_softmax_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """logits/target/mask: [N_decisions, max_K]"""
    masked_logits = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    return -(target * log_probs * mask.to(logits.dtype)).sum(dim=-1).mean()


def median_gamma(feats: torch.Tensor) -> float:
    """用训练集特征两两距离中位数初始化 RBF gamma"""
    idx = torch.randperm(feats.size(0), device=feats.device)[: min(1000, feats.size(0))]
    sub = feats[idx]
    d2 = torch.cdist(sub, sub, p=2).pow(2)
    triu = d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), diagonal=1)]
    med = triu.median().clamp(min=1e-6).item()
    return 1.0 / med


def fit_nystrom_group_kernel_residual(
    phi_tr: torch.Tensor,      # [N_tr, max_K, D_phi] (PQK 或 PQK-noent 或 raw_r)
    nat_tr: torch.Tensor,      # [N_tr, max_K] (已除温度 T*)
    tgt_tr: torch.Tensor,      # [N_tr, max_K]
    mask_tr: torch.Tensor,     # [N_tr, max_K] bool
    gamma_mult: float = 1.0,
    reg_lambda: float = 1e-3,
    n_landmarks: int = 1000,
    seed: int = 17,
):
    """严格凸 Nyström 核残差拟合器：min_w CE(nat_tr + K_nystrom @ w, tgt_tr) + 0.5*lam*||w||^2"""
    g = torch.Generator(device=phi_tr.device).manual_seed(seed)
    valid_feats = phi_tr[mask_tr]  # [N_valid_opt, D_phi]
    base_gamma = median_gamma(valid_feats) * gamma_mult

    # 随机选地标点并做白化特征映射 Z = K_nm K_mm^{-1/2}
    M = min(n_landmarks, valid_feats.size(0))
    lm_idx = torch.randperm(valid_feats.size(0), generator=g, device=phi_tr.device)[:M]
    landmarks = valid_feats[lm_idx]
    K_mm = torch.exp(-base_gamma * torch.cdist(landmarks, landmarks, p=2).pow(2))
    evals, evecs = torch.linalg.eigh(K_mm + 1e-6 * torch.eye(M, device=phi_tr.device))
    inv_sqrt = evecs @ torch.diag(evals.clamp(min=1e-6).rsqrt()) @ evecs.T

    def featurize(phi_batch: torch.Tensor) -> torch.Tensor:
        N, K, D = phi_batch.shape
        K_nm = torch.exp(-base_gamma * torch.cdist(phi_batch.reshape(-1, D), landmarks, p=2).pow(2))
        return (K_nm @ inv_sqrt).view(N, K, M)

    Z_tr = featurize(phi_tr)
    w = torch.zeros(M, device=phi_tr.device, dtype=phi_tr.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        res = (Z_tr @ w)
        loss = group_masked_softmax_ce(nat_tr + res, tgt_tr, mask_tr) + 0.5 * reg_lambda * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), featurize
```

---

## 7. 明确不要做

- 不再用 4-epoch Native 作为主基线；不再把旧 +2.60pp / +3.00pp 解读为 Q8 或 residual 的增益。
- 不把已在 `train` 上微调的 `Native-continued` 特征用于 CV 训练。
- 不在未剥离 `Native + T*` 温度缩放的情况下解读 `NLL/Brier` 改善。
- 不在 Gate 1 放开上万维 `W_p` 与量子头同时比较；先冻结共享正交 SVD `W_p`。
- 不在 `PQK` 中省略 `PQK-noent` 和 `Linear(Φ_PQK)` 消融；不用独立二分类/Ridge 代替组内 masked softmax。
- 不把旧 400-case test 当作新实验的确认集；不在 Gate 0b/Gate 1 通过前直接烧 30-seed Stage-B。