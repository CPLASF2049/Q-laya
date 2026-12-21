<div align="center">
  <h1>Q-Laya</h1>
  <p><strong>A quantum-residual decision system built on Laya.</strong></p>
  <p>Fast, non-autoregressive typed decisions (choice / score / noul) with an 8-qubit variational residual head.</p>
  <p>
    <a href="https://github.com/CPLASF2049/Q-laya"><img src="https://img.shields.io/badge/GitHub-Q--Laya-181717?logo=github&logoColor=white" alt="GitHub"></a>
    <a href="https://huggingface.co/CPLASF2049/Q-Laya"><img src="https://img.shields.io/badge/Hugging%20Face-Q--Laya-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
    <a href="https://huggingface.co/convaiinnovations/laya"><img src="https://img.shields.io/badge/Base%20model-Laya-FFD21E?logo=huggingface&logoColor=black" alt="Base model"></a>
    <a href="https://huggingface.co/datasets/LocalLLaMA/typed-decisions"><img src="https://img.shields.io/badge/Benchmark-typed--decisions-6B7280" alt="Dataset"></a>
    <br>
    <a href="results_4090_30seed/REPORT.md"><img src="https://img.shields.io/badge/Report-30--seed%20clean%20run-16A34A" alt="Report"></a>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
    <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.5.1">
    <img src="https://img.shields.io/badge/PennyLane-0.41.1-1F9D55" alt="PennyLane 0.41.1">
  </p>
</div>

> **P0 correction (2026-12-20): training-budget confound confirmed.** A 30-seed
> Native-continued control (Native Stage-B + 4 more epochs, no residual) reaches
> MacroPrimary **0.8085** / overall **0.7676**, matching Hybrid Q8 (0.8080 /
> 0.7669; Q8 - Native-continued -0.06pp / -0.07pp). Gate-zero (Q8 residual
> closed) also matches Hybrid Q8; mean final gate is 0.04945, essentially the
> 0.05 initialization. The original hybrid-vs-Native +2.60pp/+3.00pp difference
> is therefore a **training-budget effect of the extra 4 Stage-B epochs**, not
> evidence for Q8 or a residual-hybrid-specific gain. See
> [`results_4090_30seed/P0_REPORT.md`](results_4090_30seed/P0_REPORT.md).

> **P1 full-dimensional controls (2026-12-20):** Hybrid full linear (d=1024)
> reaches MacroPrimary **0.8109** / overall **0.7703**, slightly above Hybrid Q8
> (0.8080 / 0.7669; Q8 - full linear -0.29pp / -0.34pp) and above
> Native-continued (+0.24pp). Hybrid full MLP is 0.8092 / 0.7689. The 8D
> projection is a small bottleneck, but full-dimensional residual still gives
> no Q8-specific advantage. Further structural ablations and P2 were stopped by
> decision. See [`results_4090_30seed/P1_REPORT.md`](results_4090_30seed/P1_REPORT.md).

> **Q-Case Gate 0 (2026-12-21, `docs/q_case.md` Appendix A exact):** the
> training gold labels contain strong cross-case structure (per-workflow max
> NMI 0.5419 / 0.4406 / 0.5219 / 0.5303), and Native-continued Case Exact Match
> is 0.3873 vs 0.3102 under independence. The exact Appendix A linear stack
> gives OverallAcc -0.040pp, Case Exact +0.650pp, Mean NLL +0.00128; the Go
> thresholds (+0.4pp / +1.0pp / -0.005) are all missed. Q-Case is not promoted
> to Gate 1 and no new circuit was developed. See
> [`results_4090_30seed/GATE0_REPORT.md`](results_4090_30seed/GATE0_REPORT.md).

> **Q-Case Step A-2 (2026-12-21):** residual PMI is non-zero (mean residual
> ratio 0.4634 on Native-continued, 0.5293 on 4-epoch Native). On the less
> saturated 4-epoch base, `QCase_L1_ResPMI` gains +0.217pp MacroPrimary /
> +1.85pp Case Exact / -0.0103 CaseAURC (MAP) over Base, but has worse ECE;
> Classical-CRF with the same residual energy is close. On the saturated
> Native-continued base the gain disappears/negative. Soft gate, per-type t
> and L2 do not improve on L1. This supports only a 25%-low-data Step B, not a
> full high-saturation Q-Case push. See
> [`results_4090_30seed/STEP_A2_REPORT.md`](results_4090_30seed/STEP_A2_REPORT.md).

> **Step A-2 calibration pilot (2026-12-21):** on dev 100 cases (30 seeds),
> Q-Case raw ECE 0.1337 vs CRF 0.1250. After per-qtype calib temperature refit,
> Q-Case Cal ECE 0.1358 vs CRF 0.1391, but calibration worsens Base (0.1261 to
> 0.1368) and CRF (0.1250 to 0.1391); Q-Case still trails CRF on Macro/CaseEx/
> CaseAURC/Cal-NLL. The precheck does not justify Step B-1. See
> [`results_4090_30seed/STEP_A2_CALIB_PILOT.md`](results_4090_30seed/STEP_A2_CALIB_PILOT.md).

> **Q-Case Step A-3 / Step B-1 v24 (2026-12-21):** CD-QCase did not pass Gate
> A-3 (Go=False; raw ECE improved, but Macro/CaseEx/CaseAURC/Hard ECE did not
> beat CRF). The server-side fallback then ran v24 Step B-1 (25% low data,
> 3 seeds, 8 epochs, from Base Laya): QCase Macro 0.7597 vs Native 0.7526, but
> QCase NoEnt (no cross-decision entanglement) is significantly better at
> 0.7797 / CaseEx 0.3033 vs 0.2767. Step B-1 Go=False; stop Step C. See
> [`results_4090_30seed/STEP_A3_B1_V24_REPORT.md`](results_4090_30seed/STEP_A3_B1_V24_REPORT.md).

## System Overview

Q-Laya is a research system that extends [Laya](https://huggingface.co/convaiinnovations/laya), a 421M-parameter non-autoregressive "System 1" decision model, with a small trainable **quantum residual head**. The system keeps Laya's one-forward-pass interface and original Native decision path, then adds a parallel 8-qubit variational circuit whose output is blended into the Native score through a learned gate.

The complete system consists of three parts:

1. **Laya Backbone** — the pretrained Laya encoder, typed decision head, type embedding, and shared scorer trunk.
2. **Q-Laya Residual Head (Q8-Ising)** — a shared `d → 8` projection, an 8-qubit / 4-layer data-reuploading circuit, a 36-feature Ising readout, and a scalar residual gate initialized to `0.05`.
3. **Training and Evaluation Stack** — Stage-A frozen-trunk head training, Stage-B joint fine-tuning with Laya's RLCD objective, per-type temperature calibration, and paired 30-seed evaluation on the official `typed-decisions` benchmark.

The final per-option score is:

```text
score(x) = score_Native(x) + gate * f_Q8(z(x))
```

where `z(x)` is the shared scorer-trunk representation, `score_Native` is Laya's original full-dimensional final linear layer, and `gate` is a trainable scalar. The Q8 circuit runs in the PyTorch/PennyLane state-vector simulator; this release does not require quantum hardware.

## Highlights

- **30-seed clean RTX 4090 rerun** on the official `typed-decisions` test split: Q-Laya hybrid improves MacroPrimary by **+2.60pp** over the same-protocol Native baseline (95% CI +1.61 to +3.59pp, paired p = 9e-6), and overall accuracy by **+3.00pp**; 29/30 seeds improve.
- **All trained weights are released** on Hugging Face: base Laya, 30 hybrid Stage-B checkpoints, 30 Native Stage-B checkpoints, and 30 seeds of Stage-A heads for both Q8 and Native.
- **Dev and test agree** (+2.61pp MacroPrimary on dev, +2.60pp on test), so the improvement is not a dev-selection artifact.
- The result is a **hybrid-architecture result**, not a claim of quantum advantage: the clean run compares Native with `hybrid_q8` only.

## Quick Links

| Resource | Location |
|---|---|
| Code, data, results | [GitHub repository](https://github.com/CPLASF2049/Q-laya) |
| All model weights | [Hugging Face: CPLASF2049/Q-Laya](https://huggingface.co/CPLASF2049/Q-Laya/tree/main) |
| Base model | [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya), revision `e333cb7c823cd1787276228260f56d02fbf5180b` |
| Benchmark data | [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) |
| Full report | [`results_4090_30seed/REPORT.md`](results_4090_30seed/REPORT.md) |
| Weights and checkpoint layout | [`MODEL_AND_CHECKPOINTS.md`](MODEL_AND_CHECKPOINTS.md) |

## Model Variants and Input Specifications

### Released Model Variants

All 30 checkpoints per arm use the fixed seed list `17,29,43,59,71,89,101,127,149,173,191,211,233,257,281,307,331,359,389,419,449,479,509,541,577,613,653,691,733,773`.

| Variant | What it is | Hugging Face path |
|---|---|---|
| **Q-Laya Hybrid-Q8** | Final model: Native + `gate × Q8` residual, Stage-B fine-tuned | `checkpoints/hybrid_q8/seed_<seed>/checkpoint/` |
| **Q-Laya Native** | Controlled same-protocol baseline, no Q8 residual | `checkpoints/native/seed_<seed>/checkpoint/` |
| **Stage-A Q8 head** | Projection + Q8 VQC + Ising readout, trained on frozen trunk features | `stage_a/vqc_q8/seed_<seed>/` |
| **Stage-A Native head** | Full-dimensional final-linear head on frozen trunk features | `stage_a/native/seed_<seed>/` |
| **Laya base** | Upstream base checkpoint used to initialize Stage B | `base_model/` |

The Hugging Face repository contains 61 `model.safetensors` files (1 base + 30 hybrid + 30 Native) together with the Stage-A head files; total payload is about 48 GB.

### Input and Output Specifications

| Category | Specification |
|---|---|
| Input | A state string plus typed questions (`choice`, `score`, `noul`) |
| Decision primitives | Categorical choice, ordinal score, binary yes/no (`noul`) |
| Output | Per-option scores; typed decision (`choice` / `score` / `noul`) |
| Evaluation metric | `MacroPrimary = mean(choice accuracy, score QWK, noul accuracy)`; overall accuracy; per-type and calibration metrics |
| Sequence limits | `max_len = 512`, `head_max_len = 192` tokens (from the Laya base config) |
| Language | English (inherited from the base Laya checkpoint) |
| Evaluated workflows | Invoice processing, security incidents, customer service, agent-trace observability |
| Parameters | Laya backbone ≈ 421M; Q8 head 8,364 parameters; scalar residual gate +1 |
| Runtime | PyTorch 2.5.1, CUDA 12.4, PennyLane 0.41.1; state-vector circuit simulation |

## Model Architecture

```mermaid
flowchart LR
    A["State text + typed questions<br/>(choice / score / noul)"] --> B["Laya encoder<br/>(ModernBERT-large, 421M)"]
    B --> C["Typed decision head + type embedding"]
    C --> D["Shared scorer trunk<br/>z(x)"]
    D --> E["Native final linear<br/>score_Native(x)"]
    D --> F["Shared d → 8 projection"]
    F --> G["Q8-Ising VQC<br/>8 qubits × 4 layers<br/>RY/RZ re-uploading · brick-wall + ring CNOT"]
    G --> H["36 Ising features<br/>8 one-body + 28 two-body Z terms"]
    H --> I["Shared linear readout"]
    I --> J["gate × residual"]
    E --> K["Per-option score"]
    J --> K
    K --> L["Typed decision<br/>choice / score / noul"]
```

### Laya Backbone

Q-Laya starts from the official Laya checkpoint. Laya encodes the state and question, attends over option markers, and scores each candidate option from the final scorer linear layer. Both the Native score and the Q8 residual read the same scorer-trunk representation, so the residual branch adds no extra encoder pass.

### Q8-Ising Residual Head

- **Shared projection** `d → 8` with `tanh` angle scaling (`π/2`).
- **Variational circuit** with 8 qubits and 4 data-reuploading layers; every qubit gets trainable `RY(a·x+b)` and `RZ(c·x+d)` rotations per layer.
- **Entanglement**: brick-wall CNOTs in the first three layers and a full ring CNOT in the last layer.
- **Measurement features**: all 8 one-body `<Z_i>` expectations and 28 two-body `<Z_i Z_j>` expectations (36 features total), contracted from the full computational-basis probability vector.
- **Readout**: shared linear Ising readout to one logit per candidate option.
- **Gate**: scalar `gate` initialized to `0.05`; Stage B starts from the matching-seed Stage-B Native checkpoint, keeping the Q8 branch differentiable while preserving Native behavior at initialization.

### Training Pipeline

**Stage A** trains the new head on frozen Laya trunk features (encoder, typed decision head, type embedding, and scorer trunk all frozen):

- 20 epochs, batch size 63, type-balanced batches, RLCD loss, AdamW, cosine learning rate.
- Produces per-seed Stage-A `vqc_q8` and `native` heads; the Native head is Laya's original final linear layer trained the same way.

**Stage B** fine-tunes the full model:

- Initializes from the same-seed Stage-A head and matching Native checkpoint (`hybrid_q8`); the Native baseline uses the same Stage-A Native head and the same data/budget without the residual.
- 4 epochs, micro-batch 16 × gradient accumulation 4 (effective batch 64), AMP and gradient checkpointing; RLCD objective.
- Per-type temperatures are fitted on the held-out calibration split for calibrated metrics; accuracy/QWK are temperature-invariant.

The complete training/selection records, all per-epoch losses, and checkpoint paths are in the report and `results_4090_30seed/`.

## Model Zoo and Weights

All released weights have been uploaded to the Hugging Face model repository:

**[CPLASF2049/Q-Laya](https://huggingface.co/CPLASF2049/Q-Laya/tree/main)**

Browse the uploaded files: [Hugging Face tree](https://huggingface.co/CPLASF2049/Q-Laya/tree/main).

Repository layout:

```text
Q-Laya/
├── base_model/                               # base Laya (804 MB)
├── checkpoints/
│   ├── hybrid_q8/seed_<seed>/checkpoint/     # 30 final Q-Laya hybrids
│   └── native/seed_<seed>/checkpoint/        # 30 same-protocol Native baselines
└── stage_a/
    ├── vqc_q8/seed_<seed>/                   # Stage-A Q8 heads (head.pt, records)
    └── native/seed_<seed>/                   # Stage-A Native heads
```

Download everything with the Hugging Face CLI:

```bash
pip install -U "huggingface_hub[cli]"
hf auth login   # if the repository requires access
hf download CPLASF2049/Q-Laya --local-dir Q-Laya
```

Or download only the base model and one seed:

```bash
hf download CPLASF2049/Q-Laya \
  --include "base_model/*" \
            "checkpoints/hybrid_q8/seed_17/*" \
            "checkpoints/native/seed_17/*" \
            "stage_a/vqc_q8/seed_17/*" \
            "stage_a/native/seed_17/*" \
  --local-dir Q-Laya
```

See [`MODEL_AND_CHECKPOINTS.md`](MODEL_AND_CHECKPOINTS.md) for checkpoint sizes and access details.

## Quick Start: Evaluate a Released Checkpoint

The evaluation scripts use the same directory layout as the training pipeline. The commands below evaluate seed 17 from the Hugging Face download; replace `17` with any of the 30 seeds, and `--split dev` for dev evaluation.

```bash
# 0. environment
pip install -r requirements_4090.txt
export PYTHONPATH="$PWD"
export LAYA_SOURCE="$PWD"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 1. rebuild the case-level JSONL splits from the included parquet data
python src/prepare_typed.py

# 2. arrange the downloaded weights in the result layout expected by the scripts
mkdir -p eval_run/stage_b/native eval_run/stage_a/vqc_q8 eval_run/hybrid/hybrid_q8/seed_17
cp -r Q-Laya/checkpoints/native/seed_17 eval_run/stage_b/native/seed_17
cp -r Q-Laya/stage_a/vqc_q8/seed_17 eval_run/stage_a/vqc_q8/seed_17
cp -r Q-Laya/checkpoints/hybrid_q8/seed_17/checkpoint eval_run/hybrid/hybrid_q8/seed_17/checkpoint
cp results_4090_30seed/raw/hybrid/seed_17/summary.json eval_run/hybrid/hybrid_q8/seed_17/

# 3. evaluate on the official test split
python src/evaluate_q_laya_hybrid.py --seed 17 --split test \
  --base-model Q-Laya/base_model \
  --stage-a-dir eval_run/stage_a \
  --stage-b-native-dir eval_run/stage_b \
  --hybrid-dir eval_run/hybrid \
  --data-dir data/typed_decisions_jsonl \
  --device cuda
```

The evaluator writes `eval_test.json` under the hybrid seed directory, with raw and temperature-calibrated metrics for all five primary metrics, per-type NLL/Brier/ECE, score QWK/MAE/RPS, and the saved temperatures. For the Native baseline use `src/evaluate_stage_b.py --head native` with the same directories and the matching seed summary files (see the Reproduce section below).

## Results

All results below are from the clean 30-seed rerun on the raw predictions. Hybrid and Native are paired by seed; values are mean ± sample SD over 30 seeds; intervals are two-sided 95% paired t intervals.

### Test set (400 cases / 2,000 decisions)

| Metric | Q-Laya hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| MacroPrimary | 0.8080 ± 0.0222 | 0.7820 ± 0.0338 | **+2.60pp** (+1.61, +3.59) | 9e-6 |
| Overall accuracy | 0.7669 ± 0.0224 | 0.7369 ± 0.0276 | **+3.00pp** (+2.24, +3.76) | <1e-6 |
| Choice accuracy | 0.7451 ± 0.0175 | 0.7244 ± 0.0229 | **+2.07pp** (+1.36, +2.79) | 2e-6 |
| Score QWK | 0.8385 ± 0.0358 | 0.7995 ± 0.0517 | **+3.90pp** (+2.48, +5.33) | 5e-6 |
| Noul accuracy | 0.8403 ± 0.0184 | 0.8222 ± 0.0326 | **+1.81pp** (+0.74, +2.88) | 0.0017 |

Hybrid wins **29/30** test seeds (the only exception is seed 509 at −0.20pp).

### Dev set (100 cases / 500 decisions)

| Metric | Q-Laya hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| MacroPrimary | 0.8167 ± 0.0238 | 0.7907 ± 0.0290 | **+2.61pp** (+1.67, +3.54) | 4e-6 |
| Overall accuracy | 0.7825 ± 0.0256 | 0.7509 ± 0.0270 | **+3.17pp** (+2.32, +4.02) | <1e-6 |
| Choice accuracy | 0.7887 ± 0.0257 | 0.7733 ± 0.0260 | **+1.53pp** (+0.56, +2.51) | 0.0032 |
| Score QWK | 0.8407 ± 0.0345 | 0.8030 ± 0.0431 | **+3.77pp** (+2.68, +4.86) | <1e-6 |
| Noul accuracy | 0.8209 ± 0.0211 | 0.7958 ± 0.0325 | **+2.51pp** (+1.18, +3.85) | 0.0006 |

Hybrid wins **28/30** dev seeds. Full per-type NLL, Brier, ECE, score MAE/RPS, Stage-A, and training statistics are in [`results_4090_30seed/REPORT.md`](results_4090_30seed/REPORT.md).

### What improves and what does not

- All five primary metrics improve significantly on both dev and test; NLL, Brier, score MAE, and score RPS improve as well.
- **Calibration is worse for Hybrid on `choice` and `score`** (test ECE: choice 0.1359 vs Native 0.1254; score 0.1586 vs 0.1298; `noul` ECE is not significantly different). The system is more accurate, but its confidence is not better calibrated; recalibrate before using confidence thresholds or abstention.
- Stage A context: with the trunk frozen, the Q8 head alone is clearly worse than Native (dev MacroPrimary 0.2911 vs 0.3422); the gain appears only in the jointly fine-tuned Stage-B hybrid.

### Comparison with the official Laya checkpoint

The official fine-tuned checkpoint `convaiinnovations/laya-typed-decisions` reports overall accuracy **0.766**, soft accuracy **0.471**, Brier **0.062**, ECE **0.213**, and score MAE **0.242** on the same 400-case / 2,000-decision test split; it was fine-tuned on the benchmark's 1,200-case training split (6,000 decisions). The base zero-shot Laya checkpoint scores 0.362 accuracy. Sources: [laya-ai.com model page](https://laya-ai.com/models/laya-typed-decisions) and the [PyPI `laya` benchmark table](https://pypi.org/project/laya/0.5.4/).

| Test metric | Official `laya-typed-decisions` | Q-Laya hybrid (30-seed mean) | Q-Laya Native (30-seed mean) |
|---|---:|---:|---:|
| Overall accuracy | 0.766 | 0.7669 | 0.7369 |
| Choice accuracy | 0.733 | 0.7451 | 0.7244 |
| Score accuracy | 0.723 | 0.7282 | 0.6823 |
| Noul accuracy | 0.857 | 0.8403 | 0.8222 |
| Score MAE | 0.242 | 0.2349 | 0.2706 |
| Soft accuracy | 0.471 | not reported | not reported |
| Score QWK / MacroPrimary | QWK not published | 0.8385 / 0.8080 | 0.7995 / 0.7820 |

- At the official headline metric, **overall accuracy, Q-Laya hybrid is at parity** (0.7669 vs 0.766); the case-level bootstrap 95% CI ([0.7493, 0.7838]) contains 0.766 (seed-level CI [0.7585, 0.7753]). Do not compare MacroPrimary 0.8080 directly to accuracy 0.766.
- **Our "Native" is a same-protocol re-training from the base Laya checkpoint, not the official fine-tuned checkpoint.** The main hybrid-vs-Native result is a controlled comparison against that re-training.
- Q-Laya uses 5,000 training decisions (1,000 cases) plus 500 dev and 500 calibration decisions; the official checkpoint used all 6,000 training decisions. A same-harness evaluation of the official checkpoint is now included in the supplementary analysis; it remains a single external model, not a seed-matched baseline.

## Scope and Limitations

- **Not a quantum-advantage claim.** The VQC is classically simulated. Matched Stage-B MLP and low-rank linear residual controls were added: hybrid MLP is statistically indistinguishable from hybrid Q8 on both primary endpoints, and the linear residual is slightly better than Q8 on the primary endpoints, soft accuracy and Brier. The P0 Native-continued control (Native + 4 more epochs, no residual) also matches Hybrid Q8, so the gain over the 4-epoch Native is attributable to the extra training budget rather than to the Q8 circuit or the residual-hybrid architecture.
- **Not a demonstrated win over the official checkpoint** on its headline accuracy (parity under the current protocol).
- **Calibration**: ECE is worse than Native for choice and score; report and handle this before using probabilities for routing, abstention, or thresholds.
- **Evaluation uncertainty**: the test split has 400 cases / 2,000 decisions. Seed-level intervals quantify seed variation; case-level bootstrap intervals (400 cases, all 5 decisions per case, 2,000 draws) quantify test-set sampling uncertainty. Per-decision exports, soft accuracy, workflow accuracy and the official same-harness evaluation are included in `results_4090_30seed/`.
- **Data scope**: four typed-decisions workflows, English only. Generalization beyond these workflows is not established.

## Reproduce Training

The 30-seed clean run used an RTX 4090 and the environment in [`requirements_4090.txt`](requirements_4090.txt). The scripts in `deploy_4090/` assume the repository is at `/root/autodl-tmp/QML-laya`; adapt `ROOT`, `PY`, and the base-model path for your machine.

```bash
export PYTHONPATH="$PWD"
export LAYA_SOURCE="$PWD"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1

# data splits and frozen trunk features
python src/prepare_typed.py
python src/extract_features.py --splits train,dev,calib,test \
  --model-dir Q-Laya/base_model --batch-size 4 --device cuda

# Stage A: Native and Q8 heads on frozen trunk features
python src/train_stage_a.py --models vqc_q8,native --seeds 17 \
  --epochs 20 --batch-size 63 --device cuda --out-dir results/stage_a

# Stage B: same-protocol Native baseline
python src/train_stage_b.py --models native --seeds 17 \
  --epochs 4 --micro-batch 16 --grad-accum 4 \
  --amp --gradient-checkpointing --save-model --device cuda \
  --base-model Q-Laya/base_model --out-dir results/stage_b

# Stage B: Q8 hybrid initialized from that seed's Native checkpoint
python src/train_stage_b.py --models hybrid_q8 --seeds 17 \
  --epochs 4 --micro-batch 16 --grad-accum 4 \
  --amp --gradient-checkpointing --save-model --device cuda \
  --base-model Q-Laya/base_model --stage-b-native-dir results/stage_b \
  --out-dir results/q_laya_hybrid
```

For all 30 seeds, use the seed list above with [`deploy_4090/worker_30seeds_4090.sh`](deploy_4090/worker_30seeds_4090.sh); [`deploy_4090/smoke_test_4090.sh`](deploy_4090/smoke_test_4090.sh) runs a short end-to-end check. The exact exported results from the clean run are in [`results_4090_30seed/`](results_4090_30seed/).

## Repository Contents

```text
src/                           Q-Laya training/evaluation/metrics code
  vqc.py                       SIR-VQC / Q8-Ising and matched classical heads
  integrated.py                Laya scorer-trunk + projection/VQC/MLP integration
  train_stage_a.py             frozen-trunk head training
  train_stage_b.py             full-model fine-tuning (Native, Q8-only, hybrid)
  evaluate_q_laya_hybrid.py    evaluate saved Q-Laya hybrid checkpoints
  evaluate_stage_b.py          evaluate Stage-B checkpoints
  metrics.py                   MacroPrimary and per-type metrics
  prepare_typed.py             build case-level JSONL splits
  extract_features.py          cache frozen trunk features for Stage A
laya/                          Laya v0 source used by the project
data/typed_decisions/          official train/test parquet files
results_4090_30seed/           clean 30-seed rerun: REPORT.md, all metric CSVs, raw JSONs, logs
deploy_4090/                   4090 smoke/30-seed launch and worker scripts
tools/                         report builder and file-download helper
requirements_4090.txt          Python environment for the clean run
MODEL_AND_CHECKPOINTS.md       base model and checkpoint storage notes
LICENSE_Laya                   Laya license (Apache 2.0)
```

Data splits are case-level and disjoint: train 1,000 cases / 5,000 decisions, dev 100 / 500, calibration 100 / 500, test 400 / 2,000. The four workflows are invoice processing, security incidents, customer service, and agent-trace observability. See [`src/prepare_typed.py`](src/prepare_typed.py) for the fixed split seed and stratification.

## Primary endpoints and supplementary evaluation (2026-12-19)

The two **primary endpoints** are `macro_primary` = mean(choice accuracy, score QWK, noul accuracy) and `overall_accuracy`. All other metrics are secondary or exploratory; ECE, calibration, official-checkpoint comparisons, the matched MLP/linear controls and per-seed heterogeneity are exploratory. The declaration and multiplicity plan are in [`docs/PREREGISTRATION_2026-12-19.md`](docs/PREREGISTRATION_2026-12-19.md). Intervals are not multiplicity-adjusted.

The supplementary analysis provides per-decision test records, case-level bootstrap intervals (400 cases resampled with replacement, retaining all 5 decisions per case; 2,000 draws), soft accuracy and workflow accuracy, and a same-harness evaluation of the official `convaiinnovations/laya-typed-decisions` checkpoint. See [`results_4090_30seed/SUPPLEMENT_2026-12-19.md`](results_4090_30seed/SUPPLEMENT_2026-12-19.md); raw per-decision records are in [`results_4090_30seed/per_item/`](results_4090_30seed/per_item/).

- Hybrid vs Native (30-seed mean): MacroPrimary +2.60pp (case-bootstrap 95% CI +2.06 to +3.18pp); overall accuracy +3.00pp (+2.48 to +3.55pp). Both primary endpoints remain significant.
- **Budget confound (P0):** Native-continued matches Hybrid Q8 (0.8085 vs 0.8080 MacroPrimary); gate-zero matches Hybrid Q8; mean final gate 0.04945. The hybrid-vs-Native gain above is an extra-4-epoch effect, not Q8-specific evidence. See [`P0_REPORT.md`](results_4090_30seed/P0_REPORT.md).
- Official checkpoint (same harness): overall accuracy 0.7660, MacroPrimary 0.8121; hybrid is at parity on the primary metrics (MacroPrimary -0.41pp, CI -1.50 to +0.67pp; overall +0.09pp, CI -1.03 to +1.21pp), and not a demonstrated win.
- Soft accuracy (official definition mean(p * target)): hybrid 0.5097, native 0.4981, official refit 0.5157. The official page's 0.471 / ECE 0.213 use its shipped `temperature_by_options`; refitting on our calib gives 0.5157 / 0.1306. ECE comparisons are exploratory; Q-Laya's saved temperatures do not improve test ECE relative to raw T=1 in this split.
- Workflow accuracy: hybrid is above native in all four workflows (CI excludes zero); official's same-harness workflow values do not reproduce the page's four workflow values exactly (by-primitive/overall match). See the supplement.
- Matched Stage-B controls (30 seeds each): hybrid MLP MacroPrimary 0.8072 / overall 0.7667; hybrid linear 0.8110 / 0.7703; hybrid Q8 0.8080 / 0.7669. Q8 - MLP MacroPrimary +0.08pp (CI -0.16 to +0.31pp), overall +0.03pp (CI -0.21 to +0.26pp); Q8 - linear MacroPrimary -0.31pp (CI -0.54 to -0.08pp), overall -0.34pp (CI -0.58 to -0.10pp). No Q8-specific advantage over matched classical residuals; control details in the supplement.

## License and Contact

The Laya source is distributed under Apache 2.0; see [`LICENSE_Laya`](LICENSE_Laya). The benchmark data is from `LocalLLaMA/typed-decisions`; use of the data is subject to its upstream terms. For questions or issues, open an issue on the [GitHub repository](https://github.com/CPLASF2049/Q-laya) or start a discussion on the [Hugging Face model repository](https://huggingface.co/CPLASF2049/Q-Laya).
