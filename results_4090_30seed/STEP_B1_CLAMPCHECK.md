# Step B-1 improvement 1: clamp artifact vs QW-Lite + joint loss

Date: 2026-12-21. Same 25% low-data split (250 cases), 3 seeds (17/29/43),
8 epochs, from Base Laya (Epoch 0), same data/order. No old 400-case test was
touched.

## Question

The original QCase NoEnt arm (`RLCD + 0.15 * joint_born_nll_loss`, clamped)
beats Native by +2.71pp Macro. Is that jump caused by:

1. a `clamp_min` / `JointLoss` truncation artifact, or
2. a real QW-Lite + strong-supervision/joint-loss effect?

Two new arms complete the 2x2 check:

- `native_clamped_joint`: Native architecture, `RLCD + 0.15 * joint_born_nll_loss`
  on the product of the native marginals.
- `qcase_noent_exactsoftce`: QCase NoEnt architecture, `RLCD + 0.75 * exact soft_ce`
  with no clamp and no `JointLoss`.

## Two-by-two result (3-seed means)

| Arm | Macro | Overall | Raw NLL | Raw ECE | Soft NLL | Hard ECE | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0.7526 | 0.7140 | 0.8783 | 0.0902 | 0.8760 | 0.0521 | 0.2633 | 0.5393 |
| Native + clamped joint | 0.7648 | 0.7187 | 0.8791 | 0.0976 | 0.8766 | 0.0540 | 0.2467 | 0.5398 |
| QCase NoEnt + exact softCE | 0.7696 | 0.7267 | 0.8829 | 0.0967 | 0.8792 | **0.0349** | 0.2900 | 0.4960 |
| QCase NoEnt (original, clamped joint) | **0.7797** | **0.7333** | **0.8735** | 0.1018 | **0.8711** | 0.0546 | **0.3033** | **0.4934** |

Per-seed `raw_macro`:

- Native: 0.7538 / 0.7498 / 0.7543
- Native + clamped joint: 0.7840 / 0.7596 / 0.7510
- QCase NoEnt + exact softCE: 0.7579 / 0.7768 / 0.7740
- QCase NoEnt (original): 0.7813 / 0.7902 / 0.7677

## Corrected 2x3 factorial view (same-loss comparisons)

The earlier 2x2 written in this report mixed losses: Native was pure RLCD while
the QCase row was exact softCE. That is not an architecture effect. The correct
six-arm factorial uses the same loss on both architectures:

| Training loss | Native Macro / Raw NLL | QW-Lite Macro / Raw NLL | Same-loss architecture gap |
|---|---:|---:|---:|
| Pure RLCD | 0.7526 / 0.8783 | 0.7586 / 0.8947 | **+0.60pp** (NLL +0.0164) |
| RLCD + 0.75 exact softCE | 0.7379 / 0.9056 | 0.7696 / 0.8829 | **+3.17pp** (NLL -0.0227) |
| RLCD + 0.15 clamped joint | 0.7648 / 0.8791 | 0.7797 / 0.8735 | **+1.49pp** (NLL -0.0056) |

Same-loss loss effects:

- On Native: exact softCE is **-1.47pp** (0.7526 -> 0.7379), clamped joint is
  **+1.22pp** (0.7526 -> 0.7648).
- On QW-Lite: exact softCE is **+1.10pp** (0.7586 -> 0.7696), clamped joint is
  **+2.11pp** (0.7586 -> 0.7797).
- A 2x2 using the same-loss joint/no-joint cells has an interaction contrast of
  **+0.89pp** (architecture advantage grows from +0.60pp to +1.49pp when the
  clamped joint term is added). The exact-softCE row shows an even larger
  interaction: Native degrades while QW-Lite improves.

## Answer

**The pure clamp artifact is rejected, and the QW-Lite effect is a real
architecture-dependent anti-overfitting effect, not a super-additive quantum
miracle.**

1. **The clamp artifact cannot explain the whole jump.** Adding the exact same
   clamped joint loss to Native gives 0.7648, not 0.7797. The same-loss QW-Lite
   advantage under clamped joint is still **+1.49pp** (Macro) and **+5.66pp**
   CaseEx (0.3033 vs 0.2467), with CaseAURC 0.4934 vs 0.5398.
2. **QW-Lite wins at every loss level, and its advantage grows with added
   supervision.** Same-loss architecture gaps are +0.60pp (RLCD), +3.17pp
   (exact softCE), and +1.49pp (clamped joint). Under exact softCE, Native
   overfits (Macro -1.47pp, NLL 0.8783 -> 0.9056) while QW-Lite improves
   (+1.10pp, NLL 0.8947 -> 0.8829). This is the real "anti-overfitting synergy".
3. **The original +2.71pp peak decomposes on the actual joint-loss axis as
   +1.22pp (joint loss on Native) + +1.49pp (QW-Lite architecture under joint).
   The architecture effect is larger than the pure-RLCD architecture effect
   (+0.60pp) by +0.89pp; calling the components simply "additive" was wrong.
4. **NLL and calibration remain mixed.** The joint loss improves QW-Lite Raw
   NLL (0.8947 -> 0.8735) but not Native Raw NLL (0.8783 -> 0.8791). Original
   NoEnt still has worse Raw ECE (0.1018) and Hard ECE (0.0546); exact softCE
   has the best Hard ECE (0.0349) but worse Raw NLL/ECE than Native.
5. **Remaining confound.** QW-Lite's NoEnt head is a coherent single-question
   complex unitary (it is not phase-free), while the 3-loss matrix alone cannot
   separate coherent amplitude mixing from ordinary topology smoothing. A
   same-data 1-parameter classical Markov-diffusion control is the next test.
   That control has now been run; see `STEP_B1_FACTORIAL.md`.

## Decision

- Improvement 1 is settled: reject the pure clamp-artifact explanation; accept
  that QW-Lite and supervision interact as an anti-overfitting effect on this
  small 3-seed / 250-case dev split.
- The 1-parameter and capacity-matched classical diffusion controls both lose
  clearly; the current 3-seed evidence supports Fork A, pending the 10-seed
  confirmation.
- No significance claim is made from 3 seeds / 100 dev cases.

Artifacts:
- `step_b1_clampcheck.json`, `step_b1_clampcheck.log`
- Repro: `scripts/step_b1_case.py --clampcheck`
