# QW-Lite 3-seed vs 10-seed reproducibility bug: diagnosis and fix

Date: 2026-12-21 ~22:20. Status: **the old 3-seed and 10-seed 25% results are
invalidated for a strict comparison; the bug is fixed; a clean 10-seed rerun is
pending.** The old script version used by the 3-seed run was overwritten and no
backup was found, so a literal old-vs-new file diff was not possible. This report
reconstructs the changes and verifies the fix experimentally.

## 0. Stop status

The 10% stage and the queued 5-scalar matched 10-seed stage were stopped. No
`step_b1_case.py` / `classicalmatched` processes remain. The 4090 reports 1 MiB
used and 0% utilization. The scheduled progress-check task was deleted.

## 1. Reconstructed changes between the 3-seed and 10-seed scripts

The 3-seed script was not tracked in Git and was overwritten on disk. The
following are the changes made while adding the classical controls and the
10-seed confirmation:

- Added `ClassicalTopologyDiffusionHead` import and the classical branches/flags
  (`--classicaldiff`, `--classicalmatched`, `--classicalraw`, `--qwprobe`,
  `--confirm`, `--n-cases`, `--per-case`).
- Added `eps` and `topo_scale` to the special parameter-name list. The Native
  base model has no parameter name containing `eps` or `topo_scale` (checked all
  205 names).
- Added per-case saving and output-name branches.
- **No per-arm RNG reset was added.**
- Native training path, QW-Lite head initialization, optimizer groups, and the
  joint-loss weight were not intentionally changed.

Caveat: because the old script file is gone, this is a reconstruction, not a
literal `diff`. The controlled reruns below are the primary evidence.

## 2. Check 1: seed reset location (Bug 1 confirmed)

In both the 3-seed and 10-seed script, the global seed was set once at the top of
`main`, **outside** the `for seed` / `for arm` loops, and before data loading,
tokenizer/base-model loading, and item construction. There was no per-arm reset.
Therefore the fourth arm (QW-Lite) inherited the global RNG state left by the
first three arms. Changing the preceding arm order changed QW-Lite's dropout and
model-initialization stream.

Fix: call `reset_arm_seed(seed)` at the top of each `(seed, arm)` iteration,
before `build_model`, with `PYTHONHASHSEED`, `random`, `numpy`, `torch`,
`torch.cuda.manual_seed`, `torch.cuda.manual_seed_all`, and cuDNN deterministic
mode. The per-epoch data order is fixed by
`make_epoch_case_order(seed * 1000 + epoch)`.

Verification (strict deterministic mode, see Section 6):

- Final isolated protocol, 1 epoch, seed 17: QW-only and Native-then-QW give
  **identical** QW metrics (`raw_macro=0.5881349458943349`,
  `raw_nll=1.049169923414147`, epoch loss `1.75418`).
- Final isolated protocol, 8 epochs, seed 17: QW-only and Native-then-QW give
  **identical** QW metrics (`raw_macro=0.7320184371982933`,
  `raw_nll=0.9125687912370847`) and identical learned parameters
  (`t_param=0.17461587`, `alpha_topo=1.11874270`). Thus arm order no longer
  affects QW-Lite.

## 3. Check 2: Native batch-shuffle order

`train_one` still uses:

```python
rng = np.random.default_rng(seed * 1000 + epoch)
order = make_epoch_case_order(n_cases, seed, epoch)
```

The batch order is independent of the global torch RNG and of other arms. For
seed 17, epoch 0, the first two step case IDs are `[137, 157]` and the next two
are `[17, 243]`. The old script file is not available, but the final
`make_epoch_case_order` helper is arm-independent. There is no evidence of a
batch-order change between arms.

## 4. Check 3: QW-Lite hyperparameters

Current values in the code, unchanged by the classical-control edits:

| Item | Value |
|---|---|
| `t_param` init | 0.05 |
| `alpha_topo` init | 1.0 |
| `log_tau` init | zeros(3) |
| special-parameter lr | 1e-2 |
| special-parameter weight decay | 0.0 |
| encoder lr | 2.5e-5 (default) |
| other lr | 1e-4 |
| global weight decay | 0.01 |
| joint loss weight | 0.15 |
| mixture | `exp(-i t alpha M_norm)` |

The clean seed-17 QW run learns `t_param=0.167870`, `alpha_topo=1.093921`,
`log_tau=[-0.02210, -0.03625, 0.04088]`; the mixer remains active.

## 5. Check 4: why the Native seed-17 epoch-1 loss differed

The 10-seed Native seed-17 epoch-1 loss was `0.90311`; the 3-seed value was
`0.90625`. We reran the **current** code on Native seed 17 with the exact
pre-fix global seeding block and with the per-arm-seeding fix, all on the same
data/base model. The loss and Macro vary substantially from run to run even when
the code and seed are identical:

| Run | Seed protocol | Epoch-1 loss | Macro | Raw NLL |
|---|---|---:|---:|---:|
| 3-seed old run | global seed 0, no per-arm reset | 0.90625 | 0.753782 | 0.878729 |
| 10-seed old run | global seed 0, no per-arm reset | 0.90311 | 0.775177 | 0.874238 |
| current, old seed block, run 1 | global seed 0, no per-arm reset | 0.90465 | 0.774694 | 0.878089 |
| current, old seed block, run 2 | global seed 0, no per-arm reset | 0.90989 | 0.772236 | 0.871652 |
| current, old seed block + CUDA seed | global seed 0, no per-arm reset | 0.91017 | 0.770465 | 0.868358 |
| current, per-arm seed 17, no strict mode | per-arm reset | 0.90345 | 0.757637 | 0.904997 |
| current, per-arm seed 17, no strict mode | per-arm reset | 0.90017 | 0.779146 | 0.885953 |

Conclusion: the 3-seed vs 10-seed Native difference is **within observed
run-to-run nondeterminism**, not evidence of a hidden learning-rate/batch-size
change. The old scripts did not control non-deterministic CUDA kernels. The
warnings during testing explicitly named:

- memory-efficient attention backward (non-deterministic unless determinism is
  explicitly enforced), and
- `cumsum_cuda_kernel` (no deterministic implementation).

The claim that GPU float drift is only 1e-5 to 1e-4 at epoch 1 is not true for
this model/training setup: epoch-1 losses differed by about 3e-3 to 9e-3.

### 5.1 Prefix-sum correctness and the `0.93721` jump

- The deterministic prefix sum matches `torch.cumsum` exactly in float64
  (max error 0) and within `4.77e-7` in float32; gradients match exactly.
  It is not the source of the loss jump.
- Native seed 17, 1 epoch, same code and data:

| Setting | Epoch-1 loss |
|---|---:|
| default SDPA | 0.90782 |
| math SDPA only (`--force-math-sdp`) | 0.94054 |
| strict deterministic (math SDPA + strict algorithms) | 0.93721 |

Thus the jump from the old `[0.90017, 0.91017]` range to `0.93721` is the
math-SDPA numerical trajectory (plus a small strict-algorithm delta), not an
RNG or prefix-sum bug. The old runs used default SDPA; the strict runs use math
SDPA, so the 8.7 SD comparison is not apples-to-apples.

## 6. Deterministic fix and verification

The current `step_b1_case.py --deterministic` now does all of:

- `torch.use_deterministic_algorithms(True)` (strict);
- `torch.backends.cudnn.deterministic = True`, `benchmark = False`;
- disables flash and memory-efficient SDPA, forces the math SDPA backend;
- the launcher must set `CUBLAS_WORKSPACE_CONFIG=:4096:8`;
- `laya/common.py` replaces the two `torch.cumsum` calls in `proper_reward` with
  a deterministic prefix sum over the last dimension (K=5);
- each `(seed, arm)` entry calls `reset_arm_seed(seed)` before `build_model`;
- each epoch uses `make_epoch_case_order(seed * 1000 + epoch)`.

Verification:

- 8 epochs, Native seed 17, two strict isolated runs: **bit-identical** epoch-1
  loss `0.92930` and final Macro `0.7859251769464105`.
- 1 epoch, QW-only vs Native-then-QW: identical QW metrics
  (`raw_macro=0.5881349458943349`, loss `1.75418`).
- 8 epochs, QW-only vs Native-then-QW: identical QW metrics
  (`raw_macro=0.7320184371982933`) and identical learned parameters.
- Clean 8-epoch seed-17 comparison under the fixed protocol:

| Arm | Macro | Raw NLL | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|
| Native | **0.785925** | **0.880552** | 0.2700 | 0.5264 |
| QW-Lite | 0.732018 | 0.912569 | 0.2300 | 0.6494 |

The clean seed-17 gap is **-5.39pp** Macro for QW-Lite. This is one clean seed;
it is not the final 3-seed/10-seed result.

## 7. Implications for the fork decision

- The 3-seed QW-Lite positive (`0.7797`) and the 10-seed QW-Lite negative
  (`0.7226`) were both produced under the RNG-polluted protocol. The 10-seed
  25% table in `STEP_B1_FACTORIAL.md` Section 6 is **not a valid clean
  comparison** and must not be used as the final evidence.
- The 3-seed vs 10-seed Native difference is explained by GPU nondeterminism.
- Under the fixed deterministic protocol, clean seed 17 is Native `0.785925` vs
  QW-Lite `0.732018` (-5.39pp Macro). The clean result leans negative, but the
  clean 3-seed / 10-seed confirmation has not run yet.
- The Fork A positive should not be resurrected from the polluted 3-seed run.
  The Fork B conclusion should not be finalized from the polluted 10-seed run.
  The next experiment is the QW-v2 Stage 1 specified in `docs/qw_v2.md`:
  Native, old QW-Lite, QW-v2 NoPhase, QW-v2 Full, 3 seeds, strict deterministic.

## 8. Reproduction commands (fixed protocol)

```bash
cd /root/autodl-tmp/QML-laya
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0 \
/root/miniconda3/bin/python scripts/step_b1_case.py \
  --variant v24 --qwv2stage1 \
  --seeds 17,29,43 --epochs 8 --deterministic \
  --n-cases 250 --per-case --out-dir results/step_b1_qwv2_stage1
```

The four Stage-1 arms are `Native`, old `QW-Lite`, `QW-v2 NoPhase`, and
`QW-v2 Full`. See `docs/qw_v2.md` for the architecture and Go/No-Go rules.

## 9. Artifacts

- `results_4090_30seed/repro_rng/` - saved logs and JSONs for the strict,
  legacy, fixed, and clean runs.
- `scripts/step_b1_case.py` - per-arm seeding, `--arms`, `--legacy-rng`,
  `--deterministic`, strict deterministic backend control, QW-v2 Stage 1.
- `src/qw_v2_chiral.py` - `ChiralSemanticQWHead` implementation.
- `github_Q-laya/laya/common.py` (and remote copy) - deterministic prefix sum.
- `results_4090_30seed/step_b1_confirm_250.json` - the old 10-seed 25% result
  (invalid for strict comparison).
