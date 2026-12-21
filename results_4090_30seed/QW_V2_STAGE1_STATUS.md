# QW-v2 Stage 1 execution status

Date: 2026-12-21 23:42. Spec: `docs/qw_v2.md`.

**Final status (2026-12-22 00:53): Stage 1 complete; verdict No-Go.** Full
results are in `QW_V2_STAGE1_REPORT.md`. The run produced no NaN after the
masked-log fix; QW-v2 was stable and beat Native on mean Macro/Raw NLL, but won
only 1/3 seeds on Macro, so the pre-declared Go/No-Go rule is not met.

**Post-hoc (2026-12-22 01:05):** seed29 Native and QW-v2 are not loss-aligned
during warmup (Native `0.88154/0.83014`, QW-v2 `0.91610/0.82121`). Cause: the
double RLCD warmup loss draws two independent noise samples. The spec's
"Native-equivalent warmup" claim does not hold for stochastic RLCD. Code now
uses a single RLCD during warmup, reseeds after `build_model`, and logs
`std_phi`; `std_phi` for the completed run is unrecoverable because the model
was not saved. See report Section 7.

**Step 1 update (2026-12-22 01:15):** CRN anchor loss implemented. 1-epoch
seed29 Native / QW-v2 NoPhase / QW-v2 Full all give epoch loss `0.89236` and
identical metric dictionaries. Step 1 passes. Step 2 needs Epoch-4/8 Native
features; no model checkpoints were saved by the Stage 1 run, so a one-time
Native retraining (~15 min) is required before the head-only frozen probe.

## Launch

Remote project `/root/autodl-tmp/QML-laya`. Current Process PID `48838` (Python
`step_b1_case.py`), launched with:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0 \
/root/miniconda3/bin/python scripts/step_b1_case.py \
  --variant v24 --qwv2stage1 \
  --seeds 17,29,43 --epochs 8 --deterministic \
  --n-cases 250 --per-case \
  --out-dir results/step_b1_qwv2_stage1
```

Log: `/root/qwv2_stage1.log`. The failed first run's log is preserved at
`/root/qwv2_stage1_nan.log`.

## Stage 1 design (from `docs/qw_v2.md`)

- 25% workflow-stratified sample: 250 cases (63/63/62/62), 8 epochs,
  case-grouped micro-batch 2 cases, gradient accumulation 6.
- Seeds: 17, 29, 43.
- Arms:
  1. `native` — clean Native baseline.
  2. `qcase_noent` — old QW-Lite (`lr=1e-2`, `no_phase`, clamped joint).
  3. `qw_v2_nophase` — pure RLCD + anchor 0.5 + warmup + t_max=0.15 + semantic
     graph.
  4. `qw_v2_full` — same plus the 1,025-parameter phase head and score chiral
     slope.
- Strict deterministic mode: per-arm `reset_arm_seed`, fixed
  `make_epoch_case_order(seed*1000+epoch)`, `--deterministic`, math SDPA,
  deterministic prefix sum in `laya/common.py`.
- Diagnostics: per-type `choice_acc` / `score_qwk` / `noul_acc` in each
  `DONE` record; `TRACE` records at Epoch 0 / 2 / 5 / 8 with `t_eff`,
  `beta_sem`, `score_chiral_slope`, and `val_nll`; per-epoch `time` and
  `peak_vram`.
- Evaluation only on dev (100 cases) and calib (100 cases). The old 400-case
  test is not touched.

## Current status

- 2026-12-21 23:10: first launch (`PID 45649`). Native seed17 and old QW-Lite
  seed17 completed; both QW-v2 NoPhase and Full went to NaN at Epoch 3 (the first
  active QW epoch). The run was stopped.
- Root cause: in `qw_v2_chiral.py`, masked probabilities were set to zero and
  then passed to `torch.log` inside `torch.where(mask, log(probs), -1e9)`. The
  forward was finite, but `LogBackward0` produced `0/0` NaN gradients and all 205
  parameter gradients became NaN.
- Fix: clamp `probs` to `1e-8` after normalization and before `torch.log`.
  Single-batch gradient checks then gave 0 non-finite gradients for QW NLL, QW
  RLCD, and anchor RLCD. A 3-epoch smoke test of both QW-v2 arms completed with
  finite losses (NoPhase `.91461 / .80457 / .81484`, Full `.91461 / .80457 /
  .81568`) and finite metrics.
- 2026-12-21 23:41: relaunched full Stage 1 as PID `48838`; log
  `/root/qwv2_stage1.log`.
- Scheduled checks: starting 23:50, every 20 minutes, 6 occurrences. The prior
  failed log is kept in `results_4090_30seed/qwv2_stage1_nan.log`.
- Results will be written to
  `/root/autodl-tmp/QML-laya/results/step_b1_qwv2_stage1/step_b1_qwv2_stage1.json`.

## Go / No-Go rule

Stage 2 starts only if QW-v2 Full (or NoPhase) on the clean 3 seeds:

1. has MacroPrimary mean >= Native + 0.6pp and wins >= 2/3 seeds;
2. does not worsen Raw NLL relative to Native;
3. has seed variance and worst-seed performance no worse than Native.

Otherwise stop the end-to-end fine-tuning route and evaluate a frozen-backbone
QW-v2 two-stage variant or close the project.
