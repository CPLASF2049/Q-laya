# Clean-CRN QW-v2 recheck on 3x RTX 2080 Ti

Date: 2026-12-22. 9 runs: QW-v2 NoPhase, QW-v2 Full, QW-v2-HighSNR × seeds
17/29/43, 8 epochs, 25% 250-case split, `--deterministic`, CRN, E4/E6/E8.
Hardware: 3× RTX 2080 Ti (11GB), 3 seeds parallel on GPU 0/1/2. Because 11GB
cannot hold fp32 micro-batch 2, the 2080Ti path used `--amp --grad-checkpoint`
and eval batch 1 (peak 8.88GB; 90s/epoch). The Native CRN baseline is the locked
4090 fp32 Step-3 Native (`0.785925 / 0.666063 / 0.778512`).

## 1. Epoch 8 Macro / NLL / std(phi)

| Seed | Arm | Macro | Raw NLL | std(phi) | CaseAURC |
|---:|---|---:|---:|---:|---:|
| 17 | Native (locked) | **0.785925** | **0.880552** | - | 0.526362 |
| 17 | QW-v2 NoPhase | 0.749606 | 0.887341 | - | 0.5368 |
| 17 | QW-v2 Full | 0.748818 | 0.888326 | 0.028809 | 0.5670 |
| 17 | QW-v2 HighSNR | 0.758141 | 0.889858 | 0.004125 | 0.5723 |
| 29 | Native (locked) | 0.666063 | 0.986822 | - | 0.615637 |
| 29 | QW-v2 NoPhase | 0.762318 | 0.884529 | - | 0.5504 |
| 29 | QW-v2 Full | 0.741373 | 0.892564 | 0.041253 | 0.5394 |
| 29 | QW-v2 HighSNR | **0.767728** | 0.886050 | 0.005573 | 0.5094 |
| 43 | Native (locked) | **0.778512** | **0.871335** | - | 0.519496 |
| 43 | QW-v2 NoPhase | 0.752004 | 0.890169 | - | 0.5431 |
| 43 | QW-v2 Full | 0.754008 | 0.881296 | 0.083542 | 0.5799 |
| 43 | QW-v2 HighSNR | 0.759939 | 0.884643 | 0.001810 | 0.5667 |

3-seed means at Epoch 8:

| Arm | Macro | Raw NLL |
|---|---:|---:|
| Native | 0.743500 | 0.912903 |
| QW-v2 NoPhase | 0.754643 | 0.887346 |
| QW-v2 Full | 0.748066 | 0.887395 |
| QW-v2 HighSNR | **0.761936** | **0.886850** |

Epochs 4/6/8 QW-v2 means are above Native, but every QW mean advantage is
driven by seed29:

- seed17 E8: all QW arms below Native by 2.8-3.7pp.
- seed43 E8: all QW arms below Native by 1.9-2.7pp.
- seed29 E8: all QW arms above Native (Native 0.6661 is the collapsed seed).

At E4 the 2/3 seed count is technically met for some arms (seed29 + seed43),
but the healthy seed17 is still below Native, and the margin is seed29-driven.
The doc's "healthy seed17 and seed43 both > Native, not seed29-only" condition
is not met.

## 2. HighSNR phase diagnostic

The HighSNR arm was intended to liberate `phase_head` (`phase_lr=2e-3`,
`phase_wd=0`) while keeping `t` small. Result:

- Full (original) `std(phi)` at E8: 0.0288 / 0.0413 / 0.0835.
- HighSNR `std(phi)` at E8: **0.0041 / 0.0056 / 0.0018**, all below the
  "clearly above 0.02" condition, and lower than the unpromoted Full arm.
- `t_eff` stays at ~0.040 for every arm (Strong t does not move).
- Full phase is active but Full Macro is below NoPhase on seed17/29 and above
  only on seed43; the phase does not deliver a robust Macro gain.
- HighSNR improves over NoPhase on all three seeds at E8, but its phase is
  essentially dead and the gain therefore cannot be attributed to the chiral
  phase; it is more consistent with the lowered anchor (mu 0.10) and the
  optimizer/t path.

## 3. Doc §0.4 acceptance

For both the clean-CRN original QW-v2 and the HighSNR arm:

1. Healthy seed17/43 Macro > Native: **FAIL** (all arms, E4/E6/E8; seed17
   never reaches Native; seed43 only E4 NoPhase/HighSNR slightly above).
2. At least 2/3 seeds > Native and mean not seed29-only: **FAIL** (E8 only
   seed29; mean advantage is seed29-dominated).
3. Raw NLL not worse than Native: healthy seeds 17/43 are worse than Native
   (mean NLL is better only because Native seed29 is 0.9868): **FAIL on healthy**.
4. HighSNR gain relative to NoPhase must be an explainable phase/residual
   increment: phase std is 0.004-0.006, no phase increment: **FAIL**.
5. `std(phi)` must be clearly above the collapsed 0.02 level: HighSNR **FAIL**;
   Full passes numerically (0.028-0.084) but does not improve healthy-seed Macro.

## 4. Verdict

**No-Go. Do not start the 10-seed confirmation.** The clean-CRN original
QW-v2 no longer beats Native on healthy seeds; its 3-seed mean advantage is
entirely seed29-driven. HighSNR fails the phase-activity and healthy-seed
conditions. Per `docs/qw_v2.md` §0.4, stop here and either return to the
frozen-backbone two-stage QW-v2 validation or close the route; do not increase
seed count to hide the healthy-seed failure.

Caveat: the 2080Ti QW-v2 runs use AMP/gradient checkpointing and the Native
baseline is the locked 4090 fp32 run. The absolute gaps may contain a
precision/hardware component, but the seed17/43 < Native and seed29-only mean
pattern is consistent with the 4090 Step-3 Native and the earlier QW-v2.1
results. A fp32 4090 rerun would be required only if one wanted to defend the
absolute magnitudes.

## 5. Artifacts

- `results_2080/qwv2_crn/seed17.json`, `seed29.json`, `seed43.json`
- `results_2080/qwv2_crn/seed17.log`, `seed29.log`, `seed43.log`
- 2080Ti code sync: `scripts/qwv2_crn_pilot.py`, `scripts/step_b1_case.py`,
  `src/qw_v2_chiral.py`, `src/qw_v21_heads.py`.
