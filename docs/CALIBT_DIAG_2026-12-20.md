# CalibT bound diagnostic and pilot correction (2026-12-20)

## Root cause

The `T ≈ e^4 ≈ 54.6` values were **not** caused by Nyström outliers. The old
`fit_temp` in `src/gate0b_ceiling.py` called `log_softmax(logits / T)` over all
`max_k` slots without masking padded options. Four configurations hit the
`log_T = 4.0` upper bound because the unmasked padded slots distorted the
training temperature objective.

The bug also affected the residual training base, because `T_base` was used as
`native_detached / T*`: the fitted `T_base` moved from about `3.74–3.90` to
about `10.53–11.04` after masking. The old pilot NLL/Brier/RPS/ECE numbers and
some of the resulting Macro values are superseded. The fix is now in
`gate0b_ceiling.py`; both pilots were rerun.

## Four T≈54.6 configurations (fold 0, current features)

`T` columns: old unmasked fit (bug) vs masked fit. `cal NLL` is validation
NLL after applying the corresponding temperature.

| r | config | T old | T masked | raw val NLL | old cal NLL | corrected cal NLL | train std / maxabs | val std / maxabs | retained rank |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | RFF λ=1e-4 | 54.5952 | 0.8990 | 1.1681 | 1.2100 | 1.1692 | 0.713 / 2.881 | 0.719 / 4.158 | — |
| 16 | RFF λ=1e-3 | 54.5949 | 0.9264 | 1.1760 | 1.2104 | 1.1763 | 0.455 / 3.951 | 0.467 / 4.272 | — |
| 16 | RBF lm=1024 λ=1e-4 | 54.5369 | 0.9083 | 1.1682 | 1.2100 | 1.1689 | 0.768 / 4.483 | 0.771 / 4.457 | 1024 |
| 16 | RBF lm=1024 λ=1e-4, rel=1e-6 | 54.5787 | 0.9103 | 1.1687 | 1.2101 | 1.1694 | 0.765 / 4.483 | 0.768 / 4.457 | 165 |
| 16 | RBF lm=1024 λ=1e-4, rel=1e-5 | 54.5960 | 0.9144 | 1.1691 | 1.2101 | 1.1698 | 0.759 / 4.483 | 0.763 / 4.457 | 104 |
| 64 | RFF λ=1e-4 | 0.9436 | 0.8728 | 1.1653 | 1.1656 | 1.1665 | 0.685 / 3.026 | 0.695 / 4.551 | — |
| 64 | RFF λ=1e-3 | 1.1491 | 0.9194 | 1.1758 | 1.1763 | 1.1761 | 0.455 / 3.939 | 0.471 / 4.470 | — |
| 64 | RBF lm=1024 λ=1e-4 | 54.5659 | 0.8764 | 1.1650 | 1.2100 | 1.1659 | 0.750 / 4.483 | 0.752 / 4.457 | 1024 |
| 64 | RBF lm=1024 λ=1e-4, rel=1e-6 | 54.5914 | 0.8850 | 1.1657 | 1.2100 | 1.1665 | 0.754 / 4.483 | 0.757 / 4.457 | 266 |
| 64 | RBF lm=1024 λ=1e-4, rel=1e-5 | 54.5643 | 0.8957 | 1.1667 | 1.2100 | 1.1675 | 0.749 / 4.483 | 0.752 / 4.457 | 137 |

The `r=16 RFF λ=1e-3` validation NLL(T) scan:

| T | 0.5 | 1.0 | 2.0 | 5.0 | 10.0 | 54.6 |
|---|---:|---:|---:|---:|---:|---:|
| val NLL | 1.2058 | 1.1760 | 1.1843 | 1.1983 | 1.2046 | 1.2104 |

Validation-optimal T is about `1.008`; old T=54.6 was not an optimum and simply
flattened the predictions. All masked T values in the table are `0.87–0.93`;
none is near the old upper bound.

## K_mm truncation and convergence

- `lm=1024` r=16: retained 1024 → 165 (rel=1e-6) → 104 (rel=1e-5).
- `lm=1024` r=64: retained 1024 → 266 (rel=1e-6) → 137 (rel=1e-5).
- K_mm eigenvalue max is about 465 for lm=1024 (116.8 for the earlier lm=256
  diagnostics); minimum is near zero / slightly negative from float error;
  for the earlier lm=256 diagnostics the median was about 9.5e-5 (r16) and
  6.2e-4 (r64).
- L-BFGS endpoint gradient norms are about `1e-5–4e-5`, so the main calibration
  failure was not L-BFGS non-convergence.
- Feature norms are ~0.99 for RBF Nyström features and ~0.998 for RFF features,
  so the previously observed RBF-vs-RFF macro gap is still mainly a λ-scale
  mismatch; relative eigenvalue truncation is needed for stability but is not
  what caused the `54.6` temperature.

## DeepSets / Linear(Φ_PQK) r64

- DeepSets full OOF: raw NLL `1.147298`, calibrated NLL `1.145637`; mean global
  temperature `1.0146` (per-fold medians `0.850–1.166`); validation logits
  mean `0.955`, std `2.409`, max abs `20.925`.
- `r64 Linear(Φ_PQK)` full OOF: raw NLL `1.159247`, calibrated NLL `1.159821`;
  mean global temperature `0.960` (per-fold medians `0.955–0.966`); validation
  logits mean `-0.1307`, std `2.3147`, max abs `7.696`.
- These T values are normal; they do not hit the old upper bound. The earlier
  DeepSets/LinearPhi comparison was distorted by the unmasked-T bug. After the
  correction:
  - DeepSets − full_mlp: Macro `+2.74pp`, overall `+0.64pp`, choice `+2.18pp`,
    score QWK `+4.53pp`, noul `+1.52pp`; choice/score NLL slightly better,
    noul NLL worse by `0.0139`.
  - `r64 Linear(Φ_PQK)` − `full_linear`: Macro `+2.03pp`, and continuous
    NLL/Brier/RPS are now **better** in choice/score/noul (not a pure discrete
    spike). `Linear(Φ_PQK_noent)` is still required as the missing attribution
    control.

## Calibration protocol confirmation

- Current calibration is a **single global scalar temperature per outer fold**
  (not per qtype).
- It is fitted on the **outer fold-train** final logits, then applied to the
  outer fold-validation logits; it is **not** fitted on the same outer
  fold-validation set used for metrics. It is still an in-sample fit on the
  training fold, not a separate inner calibration split; a nested calibration
  split can be added for the formal grid if required.
- The reported `temperatures_mean` for `native_tstar` is 1.0 because the native
  logits were already divided by `T_base`; the actual fitted fold `T_base`
  values are about `10.53–11.04` after the mask fix.

## Native temperature sanity and per-qtype calibration

Global Native on the outer folds: mean `T_base = 10.735` (range `10.526–11.037`);
raw NLL `1.5643` -> calibrated NLL `1.2071`; raw logits mean `0.575`, std
`1.178`, max abs `11.96`. Validation NLL(T) curve:

| T | 1 | 4 | 10 | 15 | 25 |
|---|---:|---:|---:|---:|---:|
| val NLL | 1.5643 | 1.2199 | 1.2071 | 1.2075 | 1.2086 |

The temperature is real and global-optimal around 10–11, but the three qtypes
have very different calibrations:

| qtype | T* (same mask fix) | raw NLL | global-T NLL | per-type-T NLL |
|---|---:|---:|---:|---:|
| choice | 8.635 | 1.8986 | 1.4521 | 1.4520 |
| score | 3.566 | 1.5923 | 1.3932 | 1.3764 |
| noul | 54.596 (upper bound) | 1.1927 | 0.7140 | 0.6965 |

The `noul` per-type T hits the `e^4` upper bound; expanding the bound moves it
to about `403.4`, and its validation NLL keeps decreasing toward `log 2 =
0.693` (raw accuracy 0.4624). Thus the Native noul logits are effectively
anti-informative/overconfident and flattening them is optimal for NLL. The
global `T_base` is a compromise across these very different per-type optima.
Raw / global-T / per-qtype-T should all be reported in the formal grid; the
full-grid residual base should also be checked with per-type `T_base` rather
than assuming the global scalar is the right residual scale.

## Softmax mask audit

- `fit_temp` now masks padded options and uses `torch.where` for the target
  terms; `group_masked_softmax_ce` masks logits and uses `torch.where` for the
  loss.
- `metrics_for_records`, `case_bootstrap.py`, and `step0_zero_cost_diag.py`
  slice every logit/target to `[:k]` before softmax.
- `gate0a_overfit_smoke.py` uses `-1e4` padded logits and zero padded targets.
- `pad_all` asserts target sums on active options; padded target slots are
  initialised to zero.

## noul orientation / AUROC check

Using cached base zero-shot logits for all `noul` decisions:

| split | n | AUROC(logit[1]-logit[0], gold=true) | Pearson | raw accuracy | P(gold=true) |
|---|---:|---:|---:|---:|---:|
| train | 1500 | 0.4244 | -0.1398 | 0.4687 | 0.4873 |
| dev | 150 | 0.3034 | -0.3465 | 0.4000 | 0.5267 |
| combined | 1650 | 0.4133 | -0.1557 | 0.4624 | 0.4909 |

The mean target mass is `false=0.534` / `true=0.466` on train and
`false=0.511` / `true=0.489` on dev; target examples are soft normalized
probabilities. The label order is confirmed by the Laya source:
`target_from_gold` returns `[P(false), P(true)]` and `render_options` uses the
same `[false, true]` order; feature extraction calls `encode_item` with the
canonical `option_order=None`. Therefore the `noul` cache is not label-flipped.
The base zero-shot `noul` logits are weak and slightly anti-informative, and
flattening them (large T) improves NLL toward `log 2`; this is a real base-prior
property, not an indexing error.

## Status

Calibration masking and Nyström relative eigenvalue truncation are fixed and
the two pilots were rerun. The full Gate 0b/0c grid has **not** been started.
