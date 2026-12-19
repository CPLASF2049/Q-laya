# Q-Laya

Q-Laya is a research project that adds a small trainable **quantum residual head** to [Laya](https://huggingface.co/convaiinnovations/laya), a 421M-parameter non-autoregressive "System 1" decision model. The practical goal is to improve Laya's typed decisions on the official `typed-decisions` benchmark under a controlled protocol while keeping the base model and interface intact.

Laya answers typed questions (`choice`, `score`, `noul`) in a single forward pass by scoring each candidate option from a `[MASK]` marker. Q-Laya keeps the entire original Laya path and adds a parallel residual:

```text
score(x) = score_Native(x) + gate * f_Q8(z(x))
```

- `score_Native` is the original full-dimensional final linear layer of Laya.
- `f_Q8` is a shared `d -> 8` projection, an 8-qubit / 4-layer data-reuploading variational circuit, and a shared linear Ising readout.
- `z(x)` is the shared Laya scorer-trunk representation; the gate is initialized to `0.05` so the residual branch starts with a nonzero gradient.

Training is two-stage: **Stage A** fits the new head on frozen trunk features, then **Stage B** fine-tunes the encoder, decision head, scorer trunk, and residual together with Laya's RLCD objective. The baseline is a Native model trained with the same base checkpoint, same Stage-A initialization, same data, and same Stage-B budget, without the Q8 residual.

> **Status (2026-12-19)**: the clean RTX 4090 30-seed rerun is complete. Dev and the held-out test split were both evaluated; the test split was kept locked through training and model selection and evaluated after all 30 seeds finished. Full numbers, 95% CIs, p-values, and caveats are in [`results_4090_30seed/REPORT.md`](results_4090_30seed/REPORT.md).

## Results at a glance

All numbers below are from the clean 30-seed rerun, on the raw predictions. `MacroPrimary = mean(choice accuracy, score QWK, noul accuracy)`. Differences are paired by seed (Hybrid minus Native); intervals are two-sided 95% paired t intervals over 30 seeds.

### Test set (400 cases / 2,000 decisions)

| Metric | Q-Laya hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| MacroPrimary | 0.8080 ± 0.0222 | 0.7820 ± 0.0338 | **+2.60pp** (+1.61, +3.59) | 9e-6 |
| Overall accuracy | 0.7669 ± 0.0224 | 0.7369 ± 0.0276 | **+3.00pp** (+2.24, +3.76) | <1e-6 |
| Choice accuracy | 0.7451 ± 0.0175 | 0.7244 ± 0.0229 | **+2.07pp** (+1.36, +2.79) | 2e-6 |
| Score QWK | 0.8385 ± 0.0358 | 0.7995 ± 0.0517 | **+3.90pp** (+2.48, +5.33) | 5e-6 |
| Noul accuracy | 0.8403 ± 0.0184 | 0.8222 ± 0.0326 | **+1.81pp** (+0.74, +2.88) | 0.0017 |

Hybrid improves **29/30** test seeds (the only exception is seed 509 at −0.20pp).

### Dev set (100 cases / 500 decisions)

| Metric | Q-Laya hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| MacroPrimary | 0.8167 ± 0.0238 | 0.7907 ± 0.0290 | **+2.61pp** (+1.67, +3.54) | 4e-6 |
| Overall accuracy | 0.7825 ± 0.0256 | 0.7509 ± 0.0270 | **+3.17pp** (+2.32, +4.02) | <1e-6 |
| Choice accuracy | 0.7887 ± 0.0257 | 0.7733 ± 0.0260 | **+1.53pp** (+0.56, +2.51) | 0.0032 |
| Score QWK | 0.8407 ± 0.0345 | 0.8030 ± 0.0431 | **+3.77pp** (+2.68, +4.86) | <1e-6 |
| Noul accuracy | 0.8209 ± 0.0211 | 0.7958 ± 0.0325 | **+2.51pp** (+1.18, +3.85) | 0.0006 |

Hybrid wins **28/30** dev seeds. Dev and test effect sizes are nearly identical, which argues against a dev-selection artifact.

### What improves and what does not

- NLL, Brier, score MAE, and score RPS improve on both dev and test, as do all five primary metrics above.
- **Calibration (ECE) is worse for the hybrid on `choice` and `score`**: on test, choice ECE 0.1359 vs 0.1254 (Native) and score ECE 0.1586 vs 0.1298; `noul` ECE is not significantly different. The hybrid is more accurate and better on proper scoring rules in these results, but its confidence is not better calibrated. Temperatures are fitted per type on the held-out calibration split, not on test.
- Stage A context: with the trunk frozen, the Q8 head alone is clearly worse than Native (dev MacroPrimary 0.2911 vs 0.3422), and the gain appears only in the jointly fine-tuned Stage-B hybrid.

## Comparison with the official Laya checkpoint

The official fine-tuned checkpoint `convaiinnovations/laya-typed-decisions` reports the following on the same 400-case / 2,000-decision test split: overall accuracy **0.766**, soft accuracy **0.471**, Brier **0.062**, ECE **0.213**, score MAE **0.242**; by type: choice accuracy 0.733, score accuracy 0.723, noul accuracy 0.857; by workflow: invoice processing 0.804, security incidents 0.766, customer service 0.764, agent-trace observability 0.730. It was fine-tuned on the benchmark's 1,200-case training split (6,000 decisions). The base, zero-shot Laya checkpoint scores 0.362 accuracy. Sources: [laya-ai.com model page](https://laya-ai.com/models/laya-typed-decisions) and the [PyPI `laya` benchmark table](https://pypi.org/project/laya/0.5.4/).

| Test metric | Official `laya-typed-decisions` | Q-Laya hybrid (30-seed mean) | Q-Laya Native (30-seed mean) |
|---|---:|---:|---:|
| Overall accuracy | 0.766 | 0.7669 | 0.7369 |
| Choice accuracy | 0.733 | 0.7451 | 0.7244 |
| Score accuracy | 0.723 | 0.7282 | 0.6823 |
| Noul accuracy | 0.857 | 0.8403 | 0.8222 |
| Score MAE | 0.242 | 0.2349 | 0.2706 |
| Soft accuracy | 0.471 | not reported | not reported |
| Score QWK / MacroPrimary | QWK not published | 0.8385 / 0.8080 | 0.7995 / 0.7820 |

Reading this comparison:

- **At the official headline metric, overall accuracy, the hybrid is at parity** (0.7669 vs 0.766); the 30-seed mean's 95% interval ([0.7585, 0.7753]) contains 0.766. This is not a demonstrated improvement over the official fine-tuned checkpoint.
- The `MacroPrimary` column is **not** comparable to official accuracy 0.766: `MacroPrimary` includes score QWK, whereas the official headline is overall accuracy. Do not put 0.8080 next to 0.766.
- The gains in secondary metrics (score MAE, and, in our numbers, Brier/ECE) look favorable, but the official and Q-Laya evaluations come from different harnesses. A same-code, same-split evaluation of the official checkpoint is needed before making calibration or proper-score comparisons; upstream itself notes calibration caveats for the official checkpoint.
- Q-Laya used **5,000 training decisions** (1,000 cases) plus 500 dev and 500 calibration decisions split from the same 1,200-case official training split; the official checkpoint was fine-tuned on all 6,000 training decisions. A same-budget superiority claim would require training Q-Laya on the full 6,000 decisions and re-evaluating.
- The "Native" columns above are our **same-protocol re-training** of Laya, not the official fine-tuned checkpoint. This is the controlled baseline used in the main hybrid-vs-Native tables.

## What this project does and does not claim

Established by these results:

- Under the same data, base checkpoint, and training budget, adding the Q8 residual improves the same-protocol Native model on all five primary metrics on both dev and test, consistently across 30 seeds.
- The effect persists in the 27 seeds not used for the initial 3-seed pilot (test MacroPrimary +2.50pp for the new 27 seeds, 26/27 wins; pilot seeds +3.45pp), so it is not only a pilot-seed artifact.
- The test split was not used for training or model selection; it was evaluated once after the 30-seed rerun.

Not established / limitations:

- **Not a quantum-advantage result.** The clean run compares Native with `hybrid_q8` only; there is no matched classical residual (MLP/linear) hybrid arm in this release, so the improvement should be attributed to the residual-hybrid architecture, not specifically to the quantum circuit.
- Not a demonstrated win over the official fine-tuned checkpoint: overall accuracy is at parity under the current protocol.
- Calibration does not improve (ECE, see above); probabilities should be recalibrated before thresholding or abstention use.
- The test set has 400 cases / 2,000 decisions and is the single official test split. Seed-level 95% intervals quantify seed variation, not test-set sampling uncertainty. Per-decision test exports (for case-level bootstrap) and same-harness official-checkpoint evaluation are planned/ongoing.
- Soft accuracy and workflow breakdown, which the official report includes, are not part of the current 30-seed artifacts.

## Repository contents

```text
src/                     Q-Laya code
  vqc.py                 SIR-VQC / Q8-Ising head and matched classical heads
  integrated.py          Laya scorer-trunk + projection/VQC/MLP integration
  train_stage_a.py       frozen-trunk head training
  train_stage_b.py       full-model fine-tuning (Native, Q8-only, hybrid)
  evaluate_q_laya_hybrid.py  evaluate saved Q-Laya hybrid checkpoints
  evaluate_stage_b.py    evaluate Stage-B checkpoints
  metrics.py             MacroPrimary and per-type metrics
  prepare_typed.py       convert official parquet to case-level JSONL splits
  extract_features.py    cache frozen trunk features for Stage A
laya/                    Laya v0 source used by the project
data/typed_decisions/    official train/test parquet files
results_4090_30seed/     clean 30-seed rerun results (REPORT.md, CSVs, raw JSONs, logs)
deploy_4090/             4090 smoke/30-seed launch and worker scripts
tools/                   report builder and file-download helper
requirements_4090.txt    Python environment for the clean rerun
MODEL_AND_CHECKPOINTS.md base model and checkpoint storage notes
LICENSE_Laya             Laya license (Apache 2.0)
```

Data splits (all case-level; no case appears in more than one split):

| Split | Cases | Decisions | choice / score / noul | Use |
|---|---:|---:|---|---|
| train | 1,000 | 5,000 | 1,500 / 2,000 / 1,500 | Stage A/B training |
| dev | 100 | 500 | 150 / 200 / 150 | model evaluation |
| calib | 100 | 500 | 150 / 200 / 150 | per-type temperature fitting |
| test | 400 | 2,000 | 600 / 800 / 600 | held-out final evaluation |

The data comes from [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), whose official train split has 1,200 cases (6,000 decisions) across four workflows: invoice processing, security incidents, customer service, and agent-trace observability. `prepare_typed.py` stratifies each workflow with 25 dev and 25 calibration cases, leaving 1,000 training cases; the test split is the official test split.

## Reproduce

The scripts come from the environment used for the RTX 4090 run and assume the repository is at `/root/autodl-tmp/QML-laya`; adjust `ROOT`, `PY`, and the base-model path for your machine. The base Laya model is not stored in this repository: download `convaiinnovations/laya` at revision `e333cb7c823cd1787276228260f56d02fbf5180b` (see [`MODEL_AND_CHECKPOINTS.md`](MODEL_AND_CHECKPOINTS.md)).

```bash
export PYTHONPATH="$PWD"
export LAYA_SOURCE="$PWD"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1

# 1. prepare case-level JSONL splits and cache frozen trunk features
python src/prepare_typed.py
python src/extract_features.py --splits train,dev,calib,test \
  --model-dir /path/to/laya --batch-size 4 --device cuda

# 2. Stage A: train Native and Q8 heads on frozen trunk features
python src/train_stage_a.py --models vqc_q8,native --seeds 17 \
  --epochs 20 --batch-size 63 --device cuda --out-dir results/stage_a

# 3. Stage B: same-protocol Native, then Q8 hybrid initialized from it
python src/train_stage_b.py --models native --seeds 17 \
  --epochs 4 --micro-batch 16 --grad-accum 4 \
  --amp --gradient-checkpointing --save-model --device cuda \
  --base-model /path/to/laya --out-dir results/stage_b

python src/train_stage_b.py --models hybrid_q8 --seeds 17 \
  --epochs 4 --micro-batch 16 --grad-accum 4 \
  --amp --gradient-checkpointing --save-model --device cuda \
  --base-model /path/to/laya --stage-b-native-dir results/stage_b \
  --out-dir results/q_laya_hybrid

# 4. evaluate saved checkpoints on dev/test
python src/evaluate_q_laya_hybrid.py --seed 17 --split test \
  --base-model /path/to/laya --stage-a-dir results/stage_a \
  --stage-b-native-dir results/stage_b --hybrid-dir results/q_laya_hybrid \
  --data-dir data/typed_decisions_jsonl --device cuda

python src/evaluate_stage_b.py --head native --seed 17 --split test \
  --base-model /path/to/laya --stage-a-dir results/stage_a \
  --stage-b-dir results/stage_b --data-dir data/typed_decisions_jsonl \
  --device cuda
```

To rerun all 30 seeds, use the seed list `17,29,43,59,71,89,101,127,149,173,191,211,233,257,281,307,331,359,389,419,449,479,509,541,577,613,653,691,733,773` and the worker script [`deploy_4090/worker_30seeds_4090.sh`](deploy_4090/worker_30seeds_4090.sh); [`deploy_4090/smoke_test_4090.sh`](deploy_4090/smoke_test_4090.sh) runs a short end-to-end check. In this release `results_4090_30seed/` contains the exact exported summaries from that run; the full report is [`results_4090_30seed/REPORT.md`](results_4090_30seed/REPORT.md).

## Model weights and checkpoints

The base Laya checkpoint and all 30 hybrid + 30 Native Stage-B checkpoints are hosted in the **private Hugging Face repository**:

- https://huggingface.co/CPLASF2049/Q-Laya
  - `base_model/` — base Laya model
  - `checkpoints/hybrid_q8/seed_<seed>/checkpoint/` — 30 hybrid Stage-B checkpoints
  - `checkpoints/native/seed_<seed>/checkpoint/` — 30 native Stage-B checkpoints
  - `stage_a/vqc_q8/seed_<seed>/` and `stage_a/native/seed_<seed>/` — Stage-A heads
  - 61 `model.safetensors` files (base + 30 hybrid + 30 native), about 48 GB total

This GitHub repository keeps code, data, all metrics, raw summaries and reports only. [`MODEL_AND_CHECKPOINTS.md`](MODEL_AND_CHECKPOINTS.md) records the base-model reference and HF layout, and [`results_4090_30seed/checkpoint_manifest.csv`](results_4090_30seed/checkpoint_manifest.csv) lists the original RTX 4090 paths and sizes.

## License

The Laya source is distributed under Apache 2.0; see [`LICENSE_Laya`](LICENSE_Laya). The benchmark data is from `LocalLLaMA/typed-decisions`; use of the data is subject to its upstream terms.
