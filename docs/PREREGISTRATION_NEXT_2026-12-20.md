# Next-stage preregistration (2026-12-20)

Scope: Gate 0b and Gate 0c screening on **base zero-shot features**, plus the
closed Gate 0a overfit/Step 0 records. The old 400-case test is already consumed
and is not a confirmatory holdout for this stage.

## Data and cross-validation

- Use base zero-shot frozen trunk features only. **Do not** use the
  Native-continued checkpoints' features for CV or training.
- Pool `train + dev` (1,100 cases / 5,500 decisions). Build 5 case-level folds:
  all decisions of a case stay in one fold; assign cases to folds within each
  workflow with a fixed seed. Report OOF predictions across all 1,100 cases.
- Low-data regimes: 10% and 25% of cases (case-level, workflow-stratified,
  fixed sampling seeds); 10 seeds per regime. All models see the same sampled
  fold-train cases.
- Report per-fold and OOF metrics; paired uncertainty uses case-level paired
  bootstrap over the same case draws for all models.

## Standardization and leakage guards

- Fit `mean` / `std` (with a small epsilon) **only on the fold-train cases**;
  apply the same transform to the fold-validation cases. Never standardize the
  full pool before splitting.
- For SVD/kernel feature spaces, center and standardize with the same
  fold-train statistics. The Native linear score in standardized coordinates is
  `(sigma * w_nat)^T z_tilde + (w_nat^T mu + b_nat)`; any direction orthogonal
  to Native must therefore use `w_nat_tilde = sigma * w_nat`.
- Native-continued features, old-test tuning, and test-based model selection
  are forbidden in this stage.

## Calibration and metrics

- Fit a single scalar `T*` per fold on the fold-train native logits. Use
  `native_detached / T*` as the residual base during head training.
- For final NLL/Brier_soft/score-RPS comparisons, fit the recalibration
  temperature on fold-train predictions and report both raw and recalibrated
  values; `MacroPrimary` / QWK are temperature-invariant.
- Calibration implementation note (2026-12-20): temperature optimization must
  mask padded options in `log_softmax`; an unmasked padding bug was found and
  fixed. The current protocol uses a single global scalar per outer fold,
  fitted on outer fold-train logits (not on outer fold-validation logits); it is
  not per-qtype and is not a separate inner calibration split.
- Primary screening metrics: recalibrated NLL, Brier_soft, score RPS,
  `MacroPrimary` and overall accuracy; report per-type and per-workflow
  breakdowns.

## Gate 0b: classical ceiling probe

Models on base zero-shot features:

1. `Native + T*` (minimum baseline);
2. full-dimensional linear residual (`1024 -> 1`), fitted with L-BFGS / convex
   group-masked softmax CE and an L2 grid;
3. full-dimensional MLP `1024 -> 128 -> 64 -> 1` (standardized fold-train
   input, lr grid `{1e-3, 3e-3}`, cosine decay);
4. classical RBF kernel with the same group-masked softmax convex fit;
5. DeepSets (shared per-option MLP + context pooling + pairwise/context
   readout).

Hard Go/No-Go (full-data 5-fold OOF): if every strong classical head has a
paired 95% bootstrap CI that fails to cross **either** `ΔNLL < -0.005`
**or** `ΔMacroPrimary > +0.3pp` versus `Native + T*`, declare the full-data
final scalar slot saturated and pivot to the 10%/25% low-data and LOWO/OOD
scenarios. Do not start full-data Stage-B circuit work in that case.

## Gate 0c: PQK/classical kernel controls

On fold-train-fitted orthogonal SVD subspaces `r = 8/16/32/64`:

- fixed/shallow IQP encoding in 4q or 8q blocks; extract 1-RDM Bloch features
  `Phi_PQK` (dimension `3r`);
- compare **PQK**, **PQK-noent** (product-state/no-entanglement control),
  **Linear(Phi_PQK)**, **RBF(raw_r)**, and **RFF(raw_r)**;
- every fitter uses **group-masked softmax CE + L2 (strictly convex)** with
  PyTorch L-BFGS (exact kernel) or Nyström; independent binary logistic
  regression/Ridge is not an acceptable substitute;
- Nyström `K_mm` uses relative eigenvalue truncation (default
  `eig >= 1e-6 * eig_max`; report `retained_rank / m` and compare `1e-5`
  where useful) and the same training-set landmarks for all kernel methods;
- all kernels use their training-fold distance median heuristic multiplied by
  the same relative gamma grid; choose `(gamma, lambda)` by inner CV on
  fold-train only;
- additionally record the global-standardized vs within-question-centered
  feature variant for PQK/RBF;
- Go condition: PQK must beat **both** `RBF(raw_r)` and `PQK-noent` with a
  paired 95% CI lower bound above 0 on at least one preregistered scenario
  (full, low-data, or LOWO/OOD). Otherwise stop the C-line quantum-feature
  advantage claim; no Stage-B stage for C.

## Gate 0a overfit criterion (corrected)

The 64-decision overfit test is a pipeline check, not a requirement that a
low-capacity head reach zero loss:

- Pipeline sanity: standardized-input BigMLP (`1024 -> 256 -> 128 -> 1`) must
  reach KL residual `< 0.02` on the selected 64 decisions; **passed**
  (KL ≈ 0.0020, argmax accuracy ≈ 0.984 in the remote run).
- Small/quantum heads: require stable loss decrease, finite gradients for all
  parameter groups, no NaN, and no dead parameters. The raw-feature
  full-linear/small-head interpretation is auxiliary only; conclusions must not
  be drawn from raw-feature `loss − H(target)` alone.

## Holdout and Gate 3

The old 400-case test remains consumed. Gate 3 requires a newly frozen external
OOD split (preferred) or a LOWO split explicitly labelled exploratory if it
contains old-test cases; the two primary endpoints are `MacroPrimary` and
overall accuracy, evaluated once after freezing the winning model. No Gate 3
evaluation is performed in this preregistration.

## Status at registration

- Step 0 closed without extra seed reruns; zero-cost diagnostics are recorded
  in `results_4090_30seed/supplement/step0_zero_cost_diag.json`.
- Gate 0a code/gradient tests and the corrected overfit sanity are recorded in
  `docs/GATE0A_REPORT_2026-12-20.md`.
- Gate 0b and Gate 0c are the next executions under this preregistration.
