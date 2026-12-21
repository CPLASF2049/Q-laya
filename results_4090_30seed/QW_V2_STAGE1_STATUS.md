# QW-v2 Stage 1 execution status

Date: 2026-12-21 23:10. Spec: `docs/qw_v2.md`.

## Launch

Remote project `/root/autodl-tmp/QML-laya`. Process PID `45649` (Python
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

Log: `/root/qwv2_stage1.log`.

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

- 2026-12-21 23:10: launched; Native seed 17 epoch 1 completed
  (`loss=0.92930`, `time=41.61s`, `peak_vram=22.50GB`).
- The smoke test of `qw_v2_nophase` and `qw_v2_full` (seed 17, 1 epoch) passed
  with per-type metrics and `TRACE` records.
- Stage 1 full run is in progress. Results will be written to
  `/root/autodl-tmp/QML-laya/results/step_b1_qwv2_stage1/step_b1_qwv2_stage1.json`.

## Go / No-Go rule

Stage 2 starts only if QW-v2 Full (or NoPhase) on the clean 3 seeds:

1. has MacroPrimary mean >= Native + 0.6pp and wins >= 2/3 seeds;
2. does not worsen Raw NLL relative to Native;
3. has seed variance and worst-seed performance no worse than Native.

Otherwise stop the end-to-end fine-tuning route and evaluate a frozen-backbone
QW-v2 two-stage variant or close the project.
