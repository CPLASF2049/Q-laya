# QW-v2 Stage 1 final report

Date: 2026-12-22. Spec: `docs/qw_v2.md`. Status: **complete; Stage 1 Go/No-Go = No-Go**.

## 0. Run summary

- Fixed protocol: 25% workflow-stratified 250 cases (63/63/62/62), 8 epochs,
  case-grouped micro-batch 2, gradient accumulation 6.
- Seeds: 17, 29, 43.
- Arms: Native, old QW-Lite (`qcase_noent`), QW-v2 NoPhase, QW-v2 Full.
- Strict deterministic mode: per-arm `reset_arm_seed`, fixed
  `make_epoch_case_order(seed*1000+epoch)`, `--deterministic`, math SDPA,
  deterministic prefix sum. Evaluation only on dev/calib; old 400-case test
  untouched.
- Final JSON: `results/step_b1_qwv2_stage1/step_b1_qwv2_stage1.json` (remote).
- Run completed in ~1h13m. GPU returned to idle.

## 1. Three-seed mean (all metrics)

| Metric | Native | old QW-Lite | QW-v2 NoPhase | QW-v2 Full |
|---|---:|---:|---:|---:|
| raw_macro | 0.743500 | 0.737703 | **0.776456** | **0.774899** |
| raw_acc | 0.700000 | 0.699333 | 0.731333 | 0.729333 |
| raw_nll | 0.912903 | 0.911338 | 0.880063 | **0.877275** |
| raw_ece | 0.083660 | 0.091577 | 0.107461 | 0.106625 |
| soft_nll | 0.907824 | 0.908505 | 0.877549 | 0.875325 |
| soft_brier | 0.101098 | 0.103567 | 0.084039 | 0.082752 |
| soft_rps | 0.031906 | 0.032073 | 0.025344 | 0.025033 |
| hard_nll | 1.066272 | 1.050147 | 1.014428 | 1.018444 |
| hard_ece | 0.042635 | 0.050597 | 0.058761 | 0.039333 |
| hard_bias | 0.032648 | 0.030214 | 0.008941 | 0.015370 |
| case_exact | 0.253333 | 0.246667 | 0.293333 | 0.286667 |
| case_aurc | 0.553832 | 0.600925 | 0.508034 | 0.524084 |
| choice_acc | 0.755556 | 0.748889 | 0.764444 | 0.757778 |
| score_qwk | 0.746057 | 0.726442 | 0.780480 | 0.784697 |
| noul_acc | 0.728889 | 0.737778 | 0.784444 | 0.782222 |

## 2. Per-seed Macro / Raw NLL

| Seed | Native Macro / NLL | old QW-Lite Macro / NLL | QW-v2 NoPhase Macro / NLL | QW-v2 Full Macro / NLL |
|---:|---:|---:|---:|---:|
| 17 | 0.785925 / 0.880552 | 0.732018 / 0.912569 | 0.780264 / 0.879647 | 0.783913 / 0.874248 |
| 29 | 0.666063 / 0.986822 | 0.767516 / 0.893321 | 0.773461 / 0.885101 | 0.768339 / 0.882446 |
| 43 | 0.778512 / 0.871335 | 0.713574 / 0.928123 | 0.775644 / 0.875442 | 0.772445 / 0.875131 |

Per-seed Macro deltas (arm - Native):

| Seed | old QW-Lite | QW-v2 NoPhase | QW-v2 Full |
|---:|---:|---:|---:|
| 17 | -0.053907 | -0.005661 | -0.002012 |
| 29 | +0.101453 | +0.107398 | +0.102275 |
| 43 | -0.064939 | -0.002868 | -0.006067 |

## 3. Stage 1 Go / No-Go

Pre-declared rule: QW-v2 Full (or NoPhase) must simultaneously have:

1. Macro mean >= Native + 0.6pp **and** win >= 2/3 seeds;
2. Raw NLL not worse than Native;
3. seed variance and worst-seed performance no worse than Native.

Result:

| Arm | Macro mean | Macro delta | Macro wins | Raw NLL mean | NLL wins | Macro SD | worst seed Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 0.743500 | - | - | 0.912903 | - | 0.067165 | 0.666063 (seed29) |
| QW-v2 NoPhase | 0.776456 | **+3.30pp** | **1/3** | 0.880063 | 2/3 | 0.003473 | 0.773461 (seed29) |
| QW-v2 Full | 0.774899 | **+3.14pp** | **1/3** | 0.877275 | 2/3 | 0.008072 | 0.768339 (seed29) |

- Criterion 1: mean delta and NLL are favorable, but **wins are only 1/3** (only
  seed29; seeds 17 and 43 are slightly below Native). **Fail.**
- Criterion 2: Raw NLL is better on mean (both arms), wins 2/3. Pass.
- Criterion 3: seed SD and worst-seed Macro are much better than Native. Pass.

**Stage 1 verdict: No-Go.** The mean advantage is driven by Native's seed29
collapse; on seeds 17 and 43 QW-v2 is slightly below Native. Per `docs/qw_v2.md`,
Stage 2 should not start; evaluate the frozen-backbone two-stage QW-v2 variant or
close the end-to-end route.

## 4. Parameter trajectories

At Epoch 8, the QW-v2 heads remain near initialization:

- `t_eff` stays in **0.0398-0.0405** (init 0.04; upper bound 0.15).
- `beta_sem` stays in **-0.0060 to +0.0049** (init 0).
- `score_chiral_slope` (Full) stays in **-0.00225 to +0.00476** (init 0).

The O(t) phase head and semantic graph therefore did not move materially. The
QW-v2 improvement over old QW-Lite (mean 0.7377 -> 0.7765) is consistent with
the anchor loss + warmup/stable optimization, not with a learned chiral phase.
This is additionally confounded by the warmup-loss issue in Section 7.

## 5. Engineering note

The first Stage 1 launch produced NaN in both QW-v2 arms at Epoch 3. Root cause:
masked probabilities were set to zero and then passed to `torch.log` inside
`torch.where(mask, log(probs), -1e9)`; the forward stayed finite but the
`LogBackward0` gave 0/0 NaN gradients. Fixed by clamping `probs` to 1e-8 after
normalization and before `log`. The failed log is preserved as
`qwv2_stage1_nan.log`.

## 6. Artifacts

- `results_4090_30seed/step_b1_qwv2_stage1.json`
- `results_4090_30seed/qwv2_stage1.log`
- `results_4090_30seed/qwv2_stage1_nan.log` (failed first run)
- `results_4090_30seed/qwv2_smoke3.log` / `qwv2_smoke3.json` (3-epoch fix check)
- `results_4090_30seed/QW_V2_STAGE1_STATUS.md`
- `src/qw_v2_chiral.py`

## 7. Post-hoc warmup confound (2026-12-22 01:05)

Seed29 Epoch-0/1 training losses:

| Arm | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Native | 0.88154 | 0.83014 |
| QW-v2 NoPhase | 0.91610 | 0.82121 |
| QW-v2 Full | 0.91610 | 0.82121 |

They are **not bit-identical**, and NoPhase/Full are identical to each other.
The optimizer groups are therefore not the cause. The confirmed cause is the
warmup loss: at `warmup_scale=0`, the code computed
`0.5*RLCD(qw) + 0.5*RLCD(nat)` with `qw == nat`, but each `rlcd_loss` call draws
its own independent `torch.randn` exploration noise. The average of two noise
samples is not a single RLCD sample. A synthetic check gave single `2.22685`
vs double `2.00624`. Thus the "warmup is Native-equivalent" claim in the spec
does not hold for the stochastic RLCD implementation.

Fixes applied:

- during warmup (`warmup_scale <= 0`), use a single RLCD on the native branch;
- reset the arm seed **after** `build_model` as well, so head-construction RNG
  consumption cannot shift the training dropout/noise stream;
- log `std_phi` in future `TRACE` records.

`std(phi)` for the completed Stage 1 cannot be recovered: the script did not
save the trained head and the completed runs did not log phase values. The value
will be available in the next run.

## 8. Next step

Before end-to-end QW-v2.1, verify that Native and QW-v2 NoPhase now have
identical Epoch-0/1 losses under the single-RLCD warmup, then run the proposed
three-minute frozen-backbone probe on seeds 17/43 to test the chiral/detuning
head without backbone noise.

## 9. Step 1 after CRN (2026-12-22 01:15)

Implemented the common-random-numbers anchor loss: `rlcd_loss(qw)` and
`rlcd_loss(nat)` now share the same CPU/CUDA RNG state, and the RNG state after
the step is the state after a single RLCD call. Also:

- during warmup the QW scorer returns the raw Native logits, not log-probs;
- the seed is reset again after `build_model`;
- `std_phi` is logged in future TRACE records.

1-epoch seed29 alignment check:

| Arm | Epoch-1 loss | Full metric dict |
|---|---:|---|
| Native | 0.89236 | identical |
| QW-v2 NoPhase | 0.89236 | identical |
| QW-v2 Full | 0.89236 | identical |

Step 1 passes: Native and both QW-v2 arms are now bit-identical through the
warmup epoch.

**Step 2 blocker:** the Stage 1 run did not save Native model checkpoints or
Epoch-4/8 features (only JSON and per-case evaluation stats exist). Extracting
Epoch-4/8 `z` and native logits therefore requires a one-time Native retraining
of the 3 seeds (roughly 15 minutes), after which the head-only frozen probe can
run in minutes. No model/feature checkpoints were found on disk.
