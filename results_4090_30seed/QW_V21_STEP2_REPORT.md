# QW-v2.1 Step 2 report: feature cache + frozen-head probe

Date: 2026-12-22. Spec: `docs/qw_v2.1.md`. Status: Step 2A and Step 2B complete;
**Z dropped** (NoZ ties/beats ActiveZ); Step 3 **not released** after the
Frozen-Native case-metric bug correction.

> **Erratum:** the first Step 2B run computed Frozen Native's CaseEx/CaseAURC
> from an unmasked product joint that included padded invalid options. The
> tables below and the archived JSON are corrected. QW/Classical rows were
> unaffected. The correction removes QW's apparent CaseEx/CaseAURC advantage
> over Frozen Native on seed17.

## 1. Step 2A: Native feature regeneration

Strict deterministic Native 3 seeds, 25% 250-case split, 8 epochs. Epoch-4 and
Epoch-8 features (`z`, `native_logits`, mask, qtype, target) saved for
train/dev/calib.

| Seed | Epoch | train_acc | train_nll | dev_macro |
|---:|---:|---:|---:|---:|
| 17 | 4 | 0.8152 | 0.840799 | 0.792061 |
| 17 | 8 | 0.9120 | 0.788292 | 0.785925 |
| 29 | 4 | 0.7416 | 0.928292 | 0.660826 |
| 29 | 8 | 0.8192 | 0.858116 | 0.666063 |
| 43 | 4 | 0.8168 | 0.842117 | 0.770998 |
| 43 | 8 | 0.9032 | 0.786757 | 0.778512 |

The Epoch-8 dev Macro values exactly reproduce Stage 1 Native. Train accuracy
rises from ~0.74-0.82 at Epoch 4 to ~0.82-0.91 at Epoch 8.

## 2. Step 2B: Frozen-head probe

Heads trained on frozen train features with deterministic clean soft-CE,
60 epochs, batch 25 cases. QW-v2.1 and Classical-Match both have **4,103**
parameters (Classical-Match includes one `gate_bias` scalar to match the exact
count). No RLCD noise in the probe.

### 2.1 seed17

| Epoch | Arm | Macro | Raw NLL | CaseEx | CaseAURC | choice_acc | score_qwk | noul_acc | hard_ece |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Frozen Native | 0.792061 | 0.897393 | 0.25 | 0.567234 | 0.793333 | 0.789518 | 0.793333 | 0.045863 |
| 4 | Classical-Match | 0.790856 | 0.893126 | 0.24 | 0.579118 | 0.793333 | 0.785902 | 0.793333 | 0.053355 |
| 4 | QW-v2.1 | **0.793836** | **0.889042** | **0.24** | **0.577617** | 0.793333 | 0.788175 | **0.800000** | **0.041555** |
| 8 | Frozen Native | **0.785925** | 0.880552 | 0.27 | 0.526362 | 0.786667 | 0.797776 | 0.773333 | 0.037171 |
| 8 | Classical-Match | 0.785360 | 0.879943 | 0.27 | 0.526124 | 0.786667 | 0.796081 | 0.773333 | 0.037313 |
| 8 | QW-v2.1 | 0.782459 | **0.878628** | 0.26 | 0.530286 | 0.786667 | 0.794044 | 0.766667 | 0.048363 |

### 2.2 seed43

| Epoch | Arm | Macro | Raw NLL | CaseEx | CaseAURC | choice_acc | score_qwk | noul_acc | hard_ece |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Frozen Native | 0.770998 | 0.890202 | 0.24 | 0.598557 | 0.773333 | 0.779661 | 0.76 | 0.023937 |
| 4 | Classical-Match | 0.770998 | 0.888009 | 0.24 | 0.598772 | 0.773333 | 0.779661 | 0.76 | 0.025500 |
| 4 | QW-v2.1 | **0.773516** | **0.884220** | 0.24 | **0.597862** | 0.773333 | **0.787214** | 0.76 | **0.020135** |
| 8 | Frozen Native | **0.778512** | 0.871335 | 0.28 | 0.519496 | 0.773333 | 0.822204 | 0.74 | 0.053092 |
| 8 | Classical-Match | 0.777552 | 0.870858 | 0.27 | 0.528251 | 0.773333 | 0.819323 | 0.74 | 0.050640 |
| 8 | QW-v2.1 | 0.777552 | **0.870194** | 0.27 | **0.527375** | 0.773333 | 0.819323 | 0.74 | 0.051404 |

### 2.3 seed29 (unhealthy seed)

| Epoch | Arm | Macro | Raw NLL | CaseEx | CaseAURC | choice_acc | score_qwk | noul_acc | hard_ece |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Frozen Native | 0.660826 | 0.989166 | 0.15 | 0.691385 | 0.68 | 0.602478 | 0.70 | 0.048980 |
| 4 | Classical-Match | 0.655081 | 0.986174 | 0.14 | 0.692388 | 0.68 | 0.585242 | 0.70 | 0.038581 |
| 4 | QW-v2.1 | **0.664487** | **0.984469** | **0.15** | 0.697142 | 0.68 | **0.613461** | 0.70 | 0.050252 |
| 8 | Frozen Native | 0.666063 | 0.986822 | 0.21 | 0.615637 | 0.706667 | 0.618190 | 0.673333 | 0.037640 |
| 8 | Classical-Match | **0.667946** | 0.985570 | 0.21 | 0.616638 | 0.706667 | **0.623837** | 0.673333 | 0.036207 |
| 8 | QW-v2.1 | 0.666791 | **0.983978** | 0.21 | **0.615101** | 0.706667 | 0.620372 | 0.673333 | 0.041250 |

## 3. Activity diagnostics

| Seed / Epoch | t_eff | std(phi) | std(V) | beta_sem | score_chiral_slope | Classical eps_eff |
|---|---|---:|---:|---:|---:|---|
| 17 / 4 | [0.19166, 0.24912, 0.06829] | 0.13440 | **0.00000** | 0.00170 | 0.12268 | [0.02888, 0.06278, 0.0] |
| 17 / 8 | [0.0, 0.18071, 0.09255] | 0.12476 | **0.00000** | 0.08365 | 0.14658 | [0.0, 0.01426, 0.0] |
| 43 / 4 | [0.10231, 0.15683, 0.0] | 0.41300 | **0.00122** | 0.55499 | 0.53027 | [0.02324, 0.03837, 0.0] |
| 43 / 8 | [0.08935, 0.16107, 0.05783] | 0.02834 | **0.00004** | 0.51441 | -0.05044 | [0.0, 0.01061, 0.0] |

`t_eff` and `std(phi)` are active; **`std(V)` is essentially zero everywhere**
(0.00000 on seed17, 0.00122 on seed43 Epoch 4). The detuning head did not
materially learn. The QW-v2.1 gains at Epoch 4 therefore cannot be attributed to
the proposed V_k detuning.

## 4. Step 2B verdict

**Performance at Epoch 4, healthy seeds 17/43:**

- Against Frozen Native: Macro/NLL are better on both seeds, but after the
  case-metric fix the CaseEx/CaseAURC result is **not** a clean four-metric win.
  seed17: Macro +0.18pp, NLL better, CaseEx `0.24` vs `0.25` (worse), CaseAURC
  `0.5776` vs `0.5672` (worse). seed43: Macro +0.25pp, NLL better, CaseEx tie
  `0.24`, CaseAURC `0.5979` vs `0.5986` (slightly better).
- Against Classical-Match: QW-v2.1 beats or ties on Macro/NLL/CaseEx/AURC for
  both seeds (seed17: Macro +0.30pp, NLL better, CaseEx tie, AURC better;
  seed43: Macro +0.25pp, NLL better, CaseEx tie, AURC better).
- `t_eff` and `std(phi)` are active; `std(V)` is not.
- At Epoch 8, QW-v2.1's Macro, CaseEx and CaseAURC are below Frozen Native on
  both seeds (NLL is better). The Epoch-4 gain does not persist to Epoch 8.

### 4.1 Epoch-4 NoZ / ActiveZ ablation

The case-metric fix was found after the first Step 2B run: Frozen Native's
product joint had included padded invalid options. The corrected Frozen Native
CaseEx/CaseAURC values are in the tables above. The ablation used the corrected
evaluation and the cached Epoch-4 features.

- `QW-v2.1-NoZ` (3,078 params) and `QW-v2.1-ActiveZ` (4,103 params,
  `detuning_scale=5.0`, `detuning_lr=2e-3`, `detuning_wd=0.0`) have identical
  Macro on all seeds; NoZ is slightly better on NLL/AURC. ActiveZ `std(V)` is
  still only `0.00308` (seed17) / `0.0001` (seed43) / `0.0` (seed29). **Drop Z.**
- The clean NoZ Epoch-4 result: seed17 Macro `0.791941` vs Frozen `0.792061`
  (-0.012pp, effectively a tie), NLL better, CaseEx `0.23` vs `0.25` (worse),
  CaseAURC `0.5804` vs `0.5672` (worse), HardECE better; seed43 Macro
  `0.773516` vs `0.770998` (+0.252pp), NLL better, CaseEx tie, CaseAURC better,
  HardECE worse; seed29 Macro +0.366pp, but CaseAURC worse.
- Against the parameter-matched Classical-3078: NoZ is better on Macro/NLL, but
  seed17 CaseEx/CaseAURC are worse; seed43 CaseEx tie and CaseAURC slightly
  better. It is not a clean four-metric sweep.

**Verdict: Z is dropped; QW-v2.1-NoZ is the final lean candidate. Step 3 is not
released yet**, because after fixing the Frozen Native case metrics the strict
"beat Frozen Native on Macro/NLL/CaseEx/CaseAURC on seed17 and seed43" condition
is no longer met (seed17 is a Macro tie and worse CaseEx/CaseAURC). The
remaining positive signal is Macro/NLL (clear on seed43, tie on seed17) and
mixed HardECE. An explicit decision is needed before Step 3.

## 5. Implementation notes

- The appendix code in `docs/qw_v2.1.md` has the same masked `torch.log(0)`
  backward bug as QW-v2.0; both heads clamp probabilities to `1e-8` before
  `torch.log`.
- `ClassicalMatchHead` has a `gate_bias` scalar added so its parameter count is
  exactly 4,103, matching `QWv21XYDetuningHead`.
- `ClassicalMatchHead(single_linear=True)` has 3,078 parameters, matching
  `QW-v2.1-NoZ`.
- The detuning head used the spec's `head_lr=1e-3`, `head_wd=0.1`,
  `init_std=0.01`; these settings produced `std(V) ~ 0`.
- The active-Z ablation used `detuning_scale=5.0`, `detuning_lr=2e-3`,
  `detuning_wd=0.0`; `std(V)` still remained at most `0.00308`.

## 6. Artifacts

- `results_4090_30seed/qwv21_step2a.log`
- `results_4090_30seed/qwv21_step2b.log`
- `results_4090_30seed/qwv21_step2b.json`
- `results_4090_30seed/qwv21_step2b_ablate.json`
- `results_4090_30seed/qwv21_step2b_ablate.log`
- `scripts/qwv21_step2b_ablate.py`
- remote feature cache: `/root/autodl-tmp/QML-laya/results/qwv21_features/`
- `src/qw_v21_heads.py`, `scripts/qwv21_step2a.py`, `scripts/qwv21_step2b.py`
