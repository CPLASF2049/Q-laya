# Primary-endpoint declaration and supplementary analysis plan (2026-12-19)

This document records the primary endpoints and the analysis plan for the supplementary
evaluation of the clean RTX 4090 30-seed run. The original test set had already been used for
the final hybrid-vs-Native comparison when this supplement was written; the supplement does **not**
create a new holdout and does **not** re-select a model on test. Its purpose is to prevent the
new metrics and new baselines from being presented as primary confirmatory tests after the fact.

## Primary endpoints

The two primary endpoints are:

1. `macro_primary` = mean(choice accuracy, score QWK, noul accuracy).
2. `overall_accuracy` = accuracy over all decisions (choice, score, noul).

The primary contrast is hybrid_q8 minus native on the same seeds and the same test cases.
Two endpoints are declared; no other metric is primary.

## Secondary endpoints

- choice accuracy, choice NLL, choice Brier (the project's historical binary/no-FC definition)
- score accuracy, score QWK, score NLL, score Brier, score MAE, score RPS
- noul accuracy, noul NLL, noul Brier
- soft accuracy = mean over decisions of `sum(p * target)` (the official Laya definition)
- Brier_soft = mean over decisions of `sum((p - target)^2)` (the official Laya definition)
- workflow accuracy = overall accuracy within each workflow (report all four workflows)

## Exploratory endpoints

- ECE (overall and by question type), including any comparison of ECE or soft accuracy with the
  official checkpoint or with the project's historical calibration; calibration conclusions are
  exploratory and are reported with the full confidence of the temperature protocol.
- calibration temperatures, calibration fitting, and the difference between shipped and
  refit temperatures
- the matched MLP and linear-residual controls
- per-seed heterogeneity, seed-level sign tests, and any comparison against the official
  Laya checkpoint (the official checkpoint is a single external baseline, not a seed-matched
  model)
- bootstrap interval coverage and any exploratory workflow/NLL/Brier breakdown not listed above

## Multiplicity and inference

- Seed-level paired tests (30 seeds) and case-level bootstrap intervals are reported without
  multiplicity adjustment. p-values and intervals for secondary/exploratory metrics are
  descriptive and are not used to claim a new confirmatory finding.
- The two primary endpoints are the only endpoints used to support the main hybrid-vs-Native
  claim. ECE/soft-accuracy differences are not primary evidence.
- The supplement reports raw (T=1) metrics and same-procedure recalibrated metrics. The official
  checkpoint's shipped `temperature_by_options` are reported to reproduce its published table,
  not as a like-for-like calibration comparison with Q-Laya.

## Case-level bootstrap

The test set has 400 cases and 5 decisions per case. The case is the resampling unit: each
bootstrap draw samples 400 cases with replacement and retains all 5 decisions of each selected
case. Decisions are never resampled independently. Bootstrap CIs are percentile intervals
(2.5%, 97.5%), with 2000 draws and a fixed random seed. Paired comparisons use the same case
draws for both models.

## Official checkpoint comparison

The official `convaiinnovations/laya-typed-decisions` checkpoint is evaluated in the project
harness on the same test items. We report (a) raw T=1, (b) the checkpoint's shipped
`temperature_by_options` (to reproduce the published numbers), and (c) per-type temperatures
refitted on the project calibration split for a same-harness calibration comparison. Each
Q-Laya seed is compared with the official checkpoint using paired case-level bootstrap; the
official checkpoint does not have a seed, so these comparisons are exploratory.

## Matched controls

The matched controls are the same Stage-B residual protocol with the Q8 head replaced by (a) a
parameter-matched MLP head under the same d->8 projection and (b) a linear residual head under
the same projection. The same 30 seeds, data, Stage-A initialization, and Stage-B budget are
used. Control comparisons are secondary/exploratory; they are not used to re-tune the Q8 model.


## P0 follow-up (2026-12-20)

A post-registration P0 follow-up was run: Native-continued (Native Stage-B + 4 extra epochs, no residual), final scalar-gate extraction, and gate-zero evaluation. Native-continued matches Hybrid Q8 (0.8085 vs 0.8080 MacroPrimary); mean final gate is 0.04945; gate-zero matches Hybrid Q8. This shows the original hybrid-vs-Native gain is a training-budget effect from the extra 4 Stage-B epochs, not Q8-specific evidence. The primary endpoint labels remain as declared, but the causal interpretation is corrected; see [P0_REPORT.md](../results_4090_30seed/P0_REPORT.md).


## P1 follow-up (2026-12-20)

Full-dimensional (d=1024) linear/MLP residual controls were completed. Hybrid full linear reached MacroPrimary 0.8109 / overall 0.7703 vs Hybrid Q8 0.8080 / 0.7669; full MLP 0.8092 / 0.7689. The 8D projection is a small bottleneck but does not create a Q8-specific advantage. Structural ablations, external holdout and P2 were stopped by decision. See [P1_REPORT.md](../results_4090_30seed/P1_REPORT.md).
