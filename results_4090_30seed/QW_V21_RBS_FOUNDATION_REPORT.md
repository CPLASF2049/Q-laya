# Quantum-RBS foundation gate: Frozen-Enc / partial-encoder underfits

Date: 2026-12-22. Seed17, 25% 250-case split, 8 epochs, pure RLCD, no anchor,
DT lr sweep; Epoch 4/6/8. Matched data/order to Step 3.

## 1. Foundation gate result

| Base | Encoder training | DT/readout lr | E4 Macro | E6 Macro | E8 Macro |
|---|---|---:|---:|---:|---:|
| Full-FT Native (Step 3) | all, 2.5e-5 | 1e-4 | **0.792061** | **0.799885** | **0.785925** |
| Frozen-Enc Native | frozen | 3e-4 | 0.457670 | - | - |
| Frozen-Enc Native | frozen | 1e-4 | 0.276446 | 0.285335 | 0.285335 |
| Partial-Enc Native | last2, 2.5e-5 | 3e-4 | 0.463613 | - | - |
| Partial-Enc Native | last2, 3e-4 | 3e-4 | 0.563348 | 0.628942 | 0.602262 |

The gate required Frozen-Enc Native (or the last2 fallback) to approach the
Full-FT Native 0.78-0.79 region on healthy seeds. The best partial encoder
reaches E4 0.563 / E6 0.629 / E8 0.602, still far below Full-FT
0.792/0.800/0.786. The lower DT lr (1e-4) is worse, not better.

**Foundation gate: FAIL.** The 421M ModernBERT encoder fine-tuning is not
optional on this 250-case task. Freezing it, even leaving the last two layers
trainable, underfits severely. The pre-logit Quantum-RBS adapter cannot be
fairly tested on this base, and cannot meet the hard standard against Full-FT
Native.

## 2. What this means for the planned RBS pilot

The RBS adapter code is implemented and verified (orthogonality error 0.0,
butterfly 32 angles for d=16, pyramid 10 angles for d=5). It was **not** run on
the frozen/partial base because that base fails the gate.

The only viable base is Full-FT Native. The next meaningful test of the
pre-logit adapter is therefore:

- Base = Full-FT Native (encoder trainable),
- Classical-Adapter and Quantum-RBS attached pre-logit to that same base,
- same 3 seeds / pure RLCD / E4-E6-E8,
- hard standard against Full-FT Native and the classical adapter.

That is a different experiment from "frozen encoder + adapter"; the frozen
encoder hypothesis is rejected by this diagnostic.

## 3. CaseAURC anomaly note

`case_auc` uses a stable `argsort` by confidence. Exact confidence ties can
therefore order correct cases first and inflate AURC. This is a plausible
contributor to the mu=0 / E8 CaseAURC 0.3759 point (CaseEx 0.36) that looked
anomalous. I added a tie-aware diagnostic
`case_auc_expected` plus `case_conf_nunique` / `case_conf_tie_frac` to future
`summarize_arm` output; the old mu=0 run was not re-executed. The tie-aware
metric does not change the Step 3 No-Go conclusion.

## 4. Artifacts

- `results_4090_30seed/qwv21_frozen_lr1e4.json` / `.log`
- `results_4090_30seed/qwv21_partial_lr3e4.json` / `.log`
- `results_4090_30seed/qwv21_frozen_native.log` (killed after underfit)
- `results_4090_30seed/qwv21_partial_native.log` (killed after underfit)
- `src/rbs_adapter.py`, `scripts/qwv21_rbs_pilot.py`
