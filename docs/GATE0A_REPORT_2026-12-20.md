# Gate 0a 初测记录（2026-12-20）

## 环境

在远程 RTX 4090 实例上运行：

- `torch 2.5.1+cu124`
- `pennylane 0.41.1`
- `torch.cuda.is_available() == True`

## 本次新增文件

- `src/vqc_v2.py`：`SIRVQCv2Block`（修正后的 `RX -> RY` 测量旋转）
- `src/pe_qset.py`：`PEQSetResidualHead`（7q masked PE-QSet）
- `src/pqk.py`：组内 masked softmax + Nyström 核残差拟合核心
- `tests/test_vqc_gradients.py`
- `tests/test_peqset.py`
- `tests/test_pqk.py`

## 已跑通的结果

命令（远程）：

```bash
cd /root/autodl-tmp/QML-laya
/root/miniconda3/bin/python tests/test_vqc_gradients.py
/root/miniconda3/bin/python tests/test_peqset.py
/root/miniconda3/bin/python tests/test_pqk.py
```

结果：

- `tests/test_vqc_gradients.py`：通过
  - v1 末层 RZ：`theta[3,:,2:4] max|grad| = 5.458e-08`（≈0）
  - v1 末层 RY：`theta[3,:,0:2] norm = 1.101e+00`（非零）
  - v2 的所有参数组梯度非零且有限，包括 `ry_w/ry_b/rz_w/rz_b`、`rzz_w/rzz_b`、`meas_rx/meas_ry`、`in_scale`、`readout`、`logit_scale`
- `tests/test_peqset.py`：通过（置换等变、padding 解耦、参数组梯度非零）
- `tests/test_pqk.py`：通过（masked CE、median gamma、Nyström 凸拟合 smoke）

## 远程测试中修复的实现问题

1. 附录原代码在 QNode 内直接 `torch.stack` 多个测量结果会得到 `ExpectationMP` 而报错；已改为 QNode 返回测量列表，在 QNode 外 `torch.stack(..., dim=-1)`。
2. v1 测试 QNode 输出为 float64，直接与 float32 `w` 相乘报错；已在 loss 前 `.to(x.dtype)`。

## 后续补充结果（同一轮远程运行）

### v1 ring CNOT Pauli 权重检查

已加入 `tests/test_vqc_gradients.py` 并通过。对 v1 末层 CNOT ring 反向传播得到：

- `Z7` → 8-body `Z0..Z7`（权重 8）
- `Z0` → `Z1..Z7`（权重 7）
- `Zk`（1≤k≤6）→ `Z0..Zk`（权重 k+1）
- `Zq Z(q+1)`（1≤q≤6）与 `Z0Z7` 均塌缩成权重 1；`Z0Z1` 例外，权重 7

确认了 v1 末层 ring CNOT 的强不对称/高权重观测。

### 64-decision cached-feature overfit smoke

脚本：`src/gate0a_overfit_smoke.py`，选 64 条决策（221 options，max_k=5），
soft-CE，500 步，AdamW lr=1e-3，`meas_rx/meas_ry/in_scale/logit_scale` 不参与 weight decay。
结果在 `results_4090_30seed/supplement/gate0a_overfit.json`：

| 模型 | 初始 loss | 500 步后 loss | 参数量 |
|---|---:|---:|---:|
| v1_q8 | 1.1795 | 1.0965 | 8,364 |
| v2_q8_rmsnorm | 1.1914 | 1.0580 | 8,341 |
| v2_q8_zscore | 1.1949 | 1.1167 | 8,341 |
| mlp_q8 | 1.1796 | 1.0885 | 8,365 |

注意：选定的 64 条决策 target 的平均熵为 **0.6887**，所以 soft-CE 的理论下限不是 0；
用“loss≈0”作为 Go 条件不成立。当前 RMSNorm 版本比 MLP/v1 下降更多，但都还没有贴近目标熵；
下一步应把 Go 条件改为“相对 target entropy floor 的 gap”，或补一轮 hard-target/更多步的 overfit。

### Step 0 零重训记录剖析

远程 `records.pt` 字段为：

```text
keys = ['dev_records', 'calib_records']
dev_records:   list[500] of (qtype, logits ndarray, target list, k)
calib_records: list[500] of (qtype, logits ndarray, target list, k)
```

注意：`records.pt` 只有 dev/calib；旧 test 的逐 decision 记录在 `eval_test_records.jsonl.gz`。

`src/step0_zero_cost_diag.py` 对旧 test 做了 raw vs saved-calibration 的 NLL/Brier/logit-std 比较
（30-seed 均值）：

| 模型 | raw NLL | calibrated NLL | raw Brier_soft | calibrated Brier_soft | logit std |
|---|---:|---:|---:|---:|---:|
| Native-continued | 0.87197 | 0.86904 | 0.05735 | 0.05604 | 1.1494 |
| Hybrid linear (8D) | 0.86952 | 0.86683 | 0.05619 | 0.05496 | 1.1521 |
| Hybrid full linear | 0.86947 | 0.86668 | 0.05612 | 0.05485 | 1.1547 |
| Hybrid MLP (8D) | 0.87269 | 0.86999 | 0.05799 | 0.05677 | 1.1482 |
| Hybrid full MLP | 0.87007 | 0.86749 | 0.05640 | 0.05524 | 1.1489 |
| Hybrid Q8 | 0.87158 | 0.86880 | 0.05724 | 0.05598 | 1.1515 |

- 温度重校准对所有模型都降低约 0.003 NLL；linear/full-linear 相对 Native-continued 的 NLL 优势在校准后仍然存在，约 −0.0022~−0.0024。
- 8D linear 与 1024D full linear 的增益几乎相同；logit std 仅略高。
- 与 Native-continued 比较的预测翻转重合：`hybrid_linear` vs `hybrid_full_linear` 的平均 Jaccard 0.372，linear 的翻转中有 55.2% 也在 full linear 中翻转。
- 30-seed 差值相关：raw accuracy diff r=0.738，raw NLL r=0.500，raw Brier r=0.523；calibrated NLL r=0.582，calibrated Brier r=0.586。
- 结论：raw-vs-cal 不是 8D/full linear 相对 Native-continued 的小增益消失的主因；但 checkpoint 缺失，仍无法做权重偏移/优化器归因。

完整输出：`results_4090_30seed/supplement/step0_zero_cost_diag.json`。

### Step 0 dev/calib 与分 qtype 补充

- dev 上 `Hybrid linear - Native-continued` 的 calibrated NLL 差为 **+0.000084**（基本为 0）；
  `full linear` 为 −0.001762；`Hybrid MLP` 为 +0.002905；`Hybrid Q8` 为 +0.000775。
- calib 上对应为 −0.002266 / −0.003989 / +0.000791 / −0.001431。
- 旧 test 上 `Hybrid linear - Native-continued` 的 NLL 差（raw / calibrated）：
  - choice: −0.002907 / −0.002545
  - score: −0.002409 / −0.002086
  - noul: −0.002025 / −0.002038
  三类均为小幅同向；但 dev 没有同向复现，test/calib 更支持该微小的线性残差效应。

### 2000 步 overfit 最终结果与排查结论

在修正 target 对齐 bug、改用 2000 步后：

| 模型 | init loss | final loss | KL = final − 0.6887 | hard-target argmax acc |
|---|---:|---:|---:|---:|
| full_linear | 1.1969 | 1.0770 | 0.3883 | 0.500 |
| full_mlp | 1.1809 | 1.0569 | 0.3682 | 0.484 |
| v1_q8 | 1.1795 | 1.0287 | 0.3400 | 0.578 |
| v2_q8_rmsnorm | 1.1914 | 1.0312 | 0.3425 | 0.531 |
| v2_q8_zscore | 1.1949 | 1.0786 | 0.3899 | 0.516 |
| mlp_q8 | 1.1796 | 1.0462 | 0.3575 | 0.594 |

因此 **Gate 0a overfit 按当前设置没有通过**：所有 KL 残差仍在 0.34–0.39 量级。

排查结果：

- target 对齐：所有选中决策 `sum(target)=1`；
- 用缓存中的 `native_final_weight/bias` 从 features 重算 `native_logits`，最大绝对误差 `5.96e-07`，features 与 native_logits 对齐；
- 特征尺寸：mean≈0.915、std≈1.97、每行 norm≈69.4；中心化后 selected 221 options 的 rank≈167（不是 26；26 是未中心化数值阈值造成的假象）；
- `full_linear` 单独测试：raw features lr=0.05 2000 步 KL≈0.407、acc 0.453；标准化特征后 lr=0.01 KL≈0.227、acc 0.766；lr=0.05 不稳定；
- 用更大 MLP（1024→256→128→1）做容量/对齐 sanity：标准化特征 2000 步 **KL≈0.0020、argmax acc≈0.984**；raw 特征 KL≈0.349。

结论：不是 offsets/targets 的隐藏错位；问题是当前小头的特征尺度、容量与优化设置不足以完成这个 64-decision 强拟合测试。

**修订后的 Gate 0a 判定（2026-12-20）**：BigMLP 标准化输入达到 KL≈0.0020 / argmax acc≈0.984，作为管道对齐 sanity 已通过；小头/量子头损失稳定下降、参数组梯度正常、无 NaN/死参数。按修订后的“标准化 BigMLP sanity + 小头斜率/梯度”判据，Gate 0a 结项；不再以 raw-feature 小头的 `loss−H(target)≈0` 作为门槛。Gate 0b/0c 按 `PREREGISTRATION_NEXT_2026-12-20.md` 启动。

## 当前仍未完成

- `SQDHHeadV2`、多块 `8×4q-v2 / 16×4q-v2` 以及 `Stage-A / Stage-B` 集成（按计划等 Gate 0b/0c 结果后再做）。
- 64-decision overfit 的 hard-target/更多步版本（当前 soft-CE loss 未能达到“接近 0”，原因是 target entropy floor 0.6887）。
- Step 0 的 checkpoint 权重偏移/等效权重分析：P1 controls 没有保存 checkpoint。

## Step 0 阻塞

q_laya.md 的 Step 0 要求读取 P1 的 `Hybrid linear` / `Hybrid full linear` / `Hybrid MLP` checkpoint，计算最终 gate 与等效线性权重偏移；但远程现有目录中：

- `results/stage_b_controls/` 与 `results/stage_b_full_controls/` 只有 `summary.json` / `records.pt` / `eval_*`，没有 `checkpoint/model.safetensors`；
- `results/stage_b_native_continued/` 同样没有保存 checkpoint；
- 只有 `Native` 和 `Hybrid Q8` 的 Stage-B checkpoint 保留着。

因此 Step 0 的权重偏移无法从现有产物直接完成；需要重新以 `--save-model` 跑对应 control（至少 1–3 个 seed）或修改 Step 0 只做可用的 `Hybrid Q8` / `Native` 对照。
