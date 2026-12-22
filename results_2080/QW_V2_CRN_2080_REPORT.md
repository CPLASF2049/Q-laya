# Clean-CRN QW-v2 recheck on 3x RTX 2080 Ti

Date: 2026-12-22. 12 runs: 9 QW-v2 (NoPhase / Full / HighSNR x seeds 17/29/43)
plus 3 same-config Native runs (seeds 17/29/43), 8 epochs, 25% 250-case split,
`--deterministic`, CRN, E4/E6/E8. Hardware: 3x RTX 2080 Ti (11GB). Because 11GB
cannot hold fp32 micro-batch 2, both the QW-v2 arms and the 2080Ti Native
control used `--amp --grad-checkpoint` and eval batch 1 (peak 8.88GB; ~90-120s
per epoch).

The primary baseline is now the 3-run **2080Ti same-config Native**. The locked
4090 fp32 Native (`0.785925 / 0.666063 / 0.778512`) is retained only as a
cross-hardware reference. The earlier 9-run report compared 2080Ti fp16 QW-v2
with 4090 fp32 Native; the three same-config 2080Ti Native runs close that
precision confound.

## 1. Primary Epoch 8 table (same-config 2080 Ti)

| Seed | Arm | Macro | Raw NLL | std(phi) | CaseAURC | choice_acc | score_qwk | noul_acc |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | Native (2080Ti same-config) | **0.762202** | **0.884353** | - | 0.540969 | 0.7600 | 0.7599 | 0.7667 |
| 17 | QW-v2 NoPhase | 0.749606 | 0.887341 | - | 0.536803 | 0.7467 | 0.7555 | 0.7467 |
| 17 | QW-v2 Full | 0.748818 | 0.888326 | 0.028809 | 0.567015 | 0.7533 | 0.7465 | 0.7467 |
| 17 | QW-v2 HighSNR | 0.758141 | 0.889858 | 0.004125 | 0.572293 | 0.7533 | 0.7544 | 0.7667 |
| 29 | Native (2080Ti same-config) | 0.756983 | 0.893798 | - | 0.551788 | 0.7667 | 0.7309 | 0.7733 |
| 29 | QW-v2 NoPhase | 0.762318 | 0.884529 | - | 0.550395 | 0.7733 | 0.7536 | 0.7600 |
| 29 | QW-v2 Full | 0.741373 | 0.892564 | 0.041253 | 0.539377 | 0.7533 | 0.7241 | 0.7467 |
| 29 | QW-v2 HighSNR | **0.767728** | 0.886050 | 0.005573 | 0.509449 | 0.7667 | 0.7632 | 0.7733 |
| 43 | Native (2080Ti same-config) | 0.752287 | 0.888265 | - | 0.563508 | 0.7600 | 0.7502 | 0.7467 |
| 43 | QW-v2 NoPhase | 0.752004 | 0.890169 | - | 0.543145 | 0.7533 | 0.7560 | 0.7467 |
| 43 | QW-v2 Full | 0.754008 | 0.881296 | 0.083542 | 0.579866 | 0.7533 | 0.7487 | 0.7600 |
| 43 | QW-v2 HighSNR | **0.759939** | 0.884643 | 0.001810 | 0.566739 | 0.7600 | 0.7665 | 0.7533 |

Bold = best Macro per seed. Same-config Native wins seed17; HighSNR wins
seed29 and seed43.

3-seed means at Epoch 8:

| Arm | Macro | Raw NLL | dMacro vs 2080Ti Native | choice_acc | score_qwk | noul_acc |
|---|---:|---:|---:|---:|---:|---:|
| Native (2080Ti same-config) | 0.757157 | 0.888805 | - | 0.7622 | 0.7470 | 0.7622 |
| QW-v2 NoPhase | 0.754643 | 0.887346 | -0.25pp | 0.7578 | 0.7550 | 0.7511 |
| QW-v2 Full | 0.748066 | 0.887395 | -0.91pp | 0.7533 | 0.7398 | 0.7511 |
| QW-v2 HighSNR | **0.761936** | **0.886850** | **+0.48pp** | 0.7600 | 0.7614 | 0.7644 |

Per-seed Macro delta vs same-config Native (pp):

| Seed | NoPhase | Full | HighSNR |
|---:|---:|---:|---:|
| 17 | -1.26 | -1.34 | **-0.41** |
| 29 | +0.53 | -1.56 | **+1.07** |
| 43 | -0.03 | +0.17 | **+0.77** |
| Mean | -0.25 | -0.91 | **+0.48** |

Epoch means (Macro) and HighSNR-minus-Native:

| Epoch | Native | NoPhase | Full | HighSNR | HighSNR - Native |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.750034 | 0.761009 | 0.744834 | 0.757765 | +0.77pp |
| 6 | 0.765148 | 0.763717 | 0.763434 | 0.761652 | -0.35pp |
| 8 | 0.757157 | 0.754643 | 0.748066 | 0.761936 | +0.48pp |

HighSNR's E8 advantage is not stable across epochs: it is +0.77pp at E4,
-0.35pp at E6, and +0.48pp at E8. E8 is the pre-registered final endpoint.

## 2. Same-config Native vs the locked 4090 reference

| Seed | 4090 Native Macro | 4090 Native Raw NLL | 2080Ti Native Macro | 2080Ti Native Raw NLL |
|---:|---:|---:|---:|---:|
| 17 | 0.785925 | 0.880552 | 0.762202 | 0.884353 |
| 29 | 0.666063 | 0.986822 | 0.756983 | 0.893798 |
| 43 | 0.778512 | 0.871335 | 0.752287 | 0.888265 |
| Mean | 0.743500 | 0.912903 | 0.757157 | 0.888805 |

The 4090 Native seed29 is the collapsed run (0.6661); the 2080Ti Native
seed29 does not collapse (0.7570). The 4090 Native 3-seed mean is 1.37pp below
the 2080Ti same-config Native mean. Consequently, HighSNR's apparent +1.84pp
advantage over the 4090 Native shrinks to +0.48pp against the same-config
Native. The earlier apparent win was a precision/seed-collapse confound.

## 3. Phase diagnostics at Epoch 8

`t_eff` is listed as `[choice, score, noul]`. All arms stay at `t_eff ~ 0.040`.

| Arm | Seed | t_eff | std(phi) | beta_sem | score_chiral_slope |
|---|---:|---|---:|---:|---:|
| Full | 17 | [0.0397, 0.0402, 0.0401] | 0.028809 | 0.002706 | 0.004706 |
| Full | 29 | [0.0398, 0.0403, 0.0402] | 0.041253 | 0.007828 | 0.003703 |
| Full | 43 | [0.0399, 0.0401, 0.0398] | 0.083542 | -0.009509 | 0.002179 |
| HighSNR | 17 | [0.0400, 0.0401, 0.0400] | 0.004125 | 0.004408 | 0.007329 |
| HighSNR | 29 | [0.0400, 0.0402, 0.0402] | 0.005573 | 0.002209 | 0.009902 |
| HighSNR | 43 | [0.0400, 0.0402, 0.0402] | 0.001810 | 0.000458 | 0.003216 |

- Full has an active phase (`std(phi)=0.0288-0.0835`) but its Macro is below
  Native and below NoPhase on two of three seeds; the active phase does not
  translate into Macro.
- HighSNR's `std(phi)=0.0018-0.0056` is below the collapsed 0.02 level. Its
  improvement over NoPhase (+0.85 / +0.54 / +0.79pp per seed) therefore cannot
  be attributed to the chiral phase; it is consistent with the lower anchor
  (`mu=0.10`) and the changed `t` bounds/optimizer path.
- `beta_sem` and `score_chiral_slope` stay tiny (|beta| < 0.01), so the
  semantic/chiral slope channel is not meaningfully engaged either.

## 4. Doc §0.4 acceptance (HighSNR)

1. Healthy seed17 **and** seed43 Macro > same-config Native: **FAIL**.
   seed43 passes (+0.77pp), but seed17 is -0.41pp below Native.
2. At least 2/3 seeds > Native and the mean lead is not seed29-only:
   **partially met**. HighSNR wins seed29 (+1.07pp) and seed43 (+0.77pp), and
   both contribute to the +0.48pp mean. However, seed17 fails and +0.48pp is
   below the +0.6pp Stage-2 mean gate in §3.3.
3. Raw NLL not worse and no new collapse: **partially met**. The 3-seed mean
   NLL is slightly better than Native (0.886850 vs 0.888805), and there is no
   new collapse. But healthy seed17's NLL is worse (0.889858 vs 0.884353,
   +0.0055), while seed29 and seed43 are better.
4. Explainable phase/residual increment over same-CRN NoPhase: **FAIL**.
   HighSNR beats NoPhase on all three seeds, but `std(phi)=0.0018-0.0056` and
   the phase channel is effectively dead; the gain cannot be attributed to the
   phase/residual path.
5. Report `t_eff`, `std(phi)`, `beta_sem`, `score_chiral_slope`, and the phase
   must be clearly above 0.02: HighSNR **FAIL** (0.0018-0.0056); Full passes
   numerically (0.0288-0.0835) but delivers no Macro gain.

The original QW-v2 arms also fail to beat the same-config control:
NoPhase is -0.25pp and Full is -0.91pp on the 3-seed mean. NoPhase wins only
seed29; Full is below Native on two of three seeds and only +0.17pp on seed43.

## 5. Verdict: No-Go (QW-v2 end-to-end, HighSNR included)

The same-config 2080Ti Native control removes the precision confound, and the
result is still not a pass:

- The cross-precision comparison had inflated the apparent gain: HighSNR was
  +1.84pp over 4090 Native but is only +0.48pp over same-config 2080Ti Native,
  below the +0.6pp Stage-2 gate. The 4090 Native mean was 1.37pp lower, driven
  by the seed29 collapse that does not reproduce on 2080Ti.
- The two pre-registered health checks fail: healthy seed17 is -0.41pp below
  Native, and HighSNR's phase is dead (`std(phi)=0.0018-0.0056 < 0.02`).
- NoPhase and Full do not beat Native. The arm with an active phase (Full) is
  worse than Native, while the arm with the only positive mean (HighSNR) has a
  dead phase; this is evidence against the chiral-phase mechanism, not for it.
- Do not expand to 10 seeds. Do not go back to 4090 to tune the 25% full-model
  fine-tune. Archive the QW-v2 end-to-end route.

The only residual observation is that the low-anchor HighSNR recipe is about
+0.48pp above Native on this 3-seed mean. It is not phase-attributable, fails
the healthy-seed criterion, and is not a basis for a 10-seed paper claim.

## 6. Artifacts and execution note

Artifacts:

- `results_2080/qwv2_crn/seed17.json`, `seed29.json`, `seed43.json`
- `results_2080/qwv2_crn/seed17.log`, `seed29.log`, `seed43.log`
- `results_2080/qwv2_crn/native17.json`, `native29.json`, `native43.json`
- `results_2080/qwv2_crn/native17.log`, `native29.log`, `native43.log`
- 2080Ti code sync: `scripts/qwv2_crn_pilot.py`, `scripts/step_b1_case.py`,
  `src/qw_v2_chiral.py`, `src/qw_v21_heads.py`.

Execution note: the host's PCIe links are degraded. GPU2 first lost enumeration
with NVLink/GSP RPC errors; after the first reboot it enumerated but ran at
2.5GT/s x4. GPU0 later dropped under load with a CUDA launch failure, and CUDA
recovered only after a second reboot. After that second reboot all three GPUs
enumerated, but the links were still degraded (GPU0 at x1, GPU1 at x8, and GPU2
at x16 width, all at 2.5GT/s Gen1). Native seed43 was completed on GPU1 after
the second reboot. Every run included in this report completed cleanly and
saved its JSON; no metrics from a crashed run are used. The PCIe/riser/slot
degradation remains a physical hardware issue.

QW-v2 seed43 ran on GPU2 before that card failed; its three arms completed
cleanly. Same-config Native seed43 ran later on GPU1. Because the No-Go verdict
is already forced by the healthy seed17 result and by the dead HighSNR phase,
this GPU assignment does not change the conclusion.
