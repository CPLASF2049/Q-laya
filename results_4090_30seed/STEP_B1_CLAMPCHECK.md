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

Mean `raw_macro` effects:

| Effect | Macro effect |
|---|---:|
| QW-Lite architecture (QCase vs Native, under exact softCE) | +1.69pp |
| Joint loss on QCase (NoEnt vs exact softCE) | +1.01pp |
| Joint loss on Native (clamped joint vs Native) | +1.22pp |
| QCase architecture under clamped joint (NoEnt vs Native+joint) | +1.49pp |
| Interaction (super-additivity) | **-0.21pp** |

## Answer

**Neither "pure clamp artifact" nor "super-additive synergy" is supported.**

1. **The clamp artifact cannot explain the whole jump.** Adding the exact same
   clamped joint loss to Native gives 0.7648, not 0.7797. It raises Native by
   only +1.22pp and does not reproduce the NoEnt peak.
2. **QW-Lite without clamp is real but not the whole story.** Removing
   `JointLoss`/clamp from QCase (exact softCE) still gives 0.7696, +1.70pp over
   Native and +2.67pp CaseEx. So QW-Lite is not merely a truncation side effect.
3. **For Macro the two ingredients are additive, not synergistic.** The original
   +2.71pp is approximately +1.69pp QCase architecture + +1.01pp joint loss
   (or +1.22pp joint + +1.49pp architecture). The 2x2 interaction is -0.21pp.
4. **The joint loss is still an active ingredient, and its benefit is
   architecture-dependent for NLL.** Raw NLL: QCase exact 0.8829 -> NoEnt 0.8735
   (-0.0094), while Native 0.8783 -> Native+joint 0.8791 (+0.0008). The
   interaction on NLL is -0.0102 (lower is better), so the clamped joint loss
   helps calibration only in the QCase setting.
5. **No clean calibration win.** Original NoEnt has the best Macro/Overall/Soft
   NLL/CaseEx/CaseAURC, but worse Raw ECE (0.1018) and Hard ECE (0.0546). The
   exact softCE arm is the best on Hard ECE (0.0349) but worse on Raw NLL
   (0.8829 vs 0.8735) and Raw ECE (0.0967 vs 0.0902).

**Corrected interpretation of the earlier attribution:** the joint loss is not
a mere loss-scale or truncation artifact, and the QCase gain is not purely a
joint-loss x mixing interaction. The +2.71pp peak is the *combination* of two
positive, roughly additive contributions (QW-Lite architecture and the clamped
joint objective). There is a genuine interaction for Raw NLL, but it does not
produce a super-additive Macro jump.

## Decision

- Improvement 1 is settled: reject the pure clamp-artifact explanation; accept a
  real but modest QW-Lite contribution plus a real joint-loss contribution.
- The effect is still small and based on 3 seeds / 250 cases with no old test;
  no significance claim is made.
- Do not launch Step C as a "clean QW-Lite" claim. The current evidence supports
  the empirical/boundary direction; a larger 2x2 follow-up is optional and needs
  an explicit user decision.

Artifacts:
- `step_b1_clampcheck.json`, `step_b1_clampcheck.log`
- Repro: `scripts/step_b1_case.py --clampcheck`
