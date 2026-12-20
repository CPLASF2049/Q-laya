# Q-Laya 30-seed 4090 clean rerun — results and conclusions

Generated 2026-12-19. Scope: **only** the clean RTX 4090 rerun. Old 2080Ti results are intentionally not merged into this folder.

## 1. What was run

- 30 seeds: 17, 29, 43, 59, 71, 89, 101, 127, 149, 173, 191, 211, 233, 257, 281, 307, 331, 359, 389, 419, 449, 479, 509, 541, 577, 613, 653, 691, 733, 773
- Base model: convaiinnovations/laya, pinned revision e333cb7c823cd1787276228260f56d02fbf5180b
- Data: typed_decisions; dev=500 decisions (100 cases); test=2000 decisions (400 cases)
- Stage A: vqc_q8 and native heads trained on frozen trunk features (20 epochs)
- Stage B: native and hybrid_q8 fine-tuned from the same seed's native checkpoint; 4 epochs
- Stage B: micro-batch 16 × grad-accum 4 (effective batch 64), AMP + gradient checkpointing
- Q8 circuit: 8 qubits, 4 data-reuploading layers (RY+RZ per qubit), brick-wall CNOTs with final ring, 36 Z/ZZ Ising features, shared linear readout; unchanged from the prior run

## 2. Metrics

- `macro_primary` = mean(choice accuracy, score QWK, noul accuracy)
- `overall_accuracy` = accuracy over all 2000 decisions (dev: 500)
- Per type: accuracy, NLL, Brier, ECE
- Score additionally: QWK, MAE, RPS
- `temperatures` are dev-calibrated; `calibrated` applies those temperatures, `raw` uses [1,1,1]. Accuracy/QWK are invariant under temperature scaling; NLL/Brier/ECE/MAE/RPS can change.
- Main statistics: paired across 30 seeds; two-sided 95% CI from paired t (df=29); p from paired t-test.

## 3. Dev-set results (30 seeds, raw)

| Metric | Hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| macro_primary | 0.8167 ± 0.0238 | 0.7907 ± 0.0290 | +2.61pp (+1.67, +3.54) | 4e-06 |
| overall_accuracy | 0.7825 ± 0.0256 | 0.7509 ± 0.0270 | +3.17pp (+2.32, +4.02) | 0 |
| choice_accuracy | 0.7887 ± 0.0257 | 0.7733 ± 0.0260 | +1.53pp (+0.56, +2.51) | 0.0032 |
| score_qwk | 0.8407 ± 0.0345 | 0.8030 ± 0.0431 | +3.77pp (+2.68, +4.86) | 0 |
| noul_accuracy | 0.8209 ± 0.0211 | 0.7958 ± 0.0325 | +2.51pp (+1.18, +3.85) | 0.0006 |

### Other metrics (dev, raw; lower is better for NLL/Brier/ECE/MAE/RPS)

| Metric | Hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| choice_nll | 0.9508 ± 0.0237 | 0.9650 ± 0.0274 | -1.42pp (-2.12, -0.72) | 0.00026 |
| choice_brier | 0.0634 ± 0.0126 | 0.0713 ± 0.0152 | -0.79pp (-1.18, -0.41) | 0.00023 |
| choice_ece | 0.1882 ± 0.0179 | 0.1819 ± 0.0223 | +0.63pp (-0.20, +1.46) | 0.13 |
| score_nll | 1.0098 ± 0.0280 | 1.0406 ± 0.0308 | -3.08pp (-3.83, -2.32) | 0 |
| score_brier | 0.0601 ± 0.0147 | 0.0768 ± 0.0162 | -1.67pp (-2.07, -1.27) | 0 |
| score_ece | 0.1783 ± 0.0255 | 0.1519 ± 0.0232 | +2.64pp (+1.80, +3.48) | 1e-06 |
| score_mae | 0.2337 ± 0.0374 | 0.2758 ± 0.0433 | -4.22pp (-5.32, -3.11) | 0 |
| score_rps | 0.0168 ± 0.0054 | 0.0222 ± 0.0064 | -0.53pp (-0.70, -0.37) | 0 |
| noul_nll | 0.4736 ± 0.0159 | 0.4902 ± 0.0266 | -1.66pp (-2.55, -0.76) | 0.0007 |
| noul_brier | 0.0223 ± 0.0061 | 0.0286 ± 0.0102 | -0.64pp (-0.99, -0.28) | 0.001 |
| noul_ece | 0.0859 ± 0.0140 | 0.0845 ± 0.0128 | +0.13pp (-0.64, +0.91) | 0.73 |

## 4. Test-set results (30 seeds, raw)

Test set has 400 cases / 2000 decisions; it was locked during training and model selection and evaluated only after the 4090 rerun finished.

| Metric | Hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| macro_primary | 0.8080 ± 0.0222 | 0.7820 ± 0.0338 | +2.60pp (+1.61, +3.59) | 9e-06 |
| overall_accuracy | 0.7669 ± 0.0224 | 0.7369 ± 0.0276 | +3.00pp (+2.24, +3.76) | 0 |
| choice_accuracy | 0.7451 ± 0.0175 | 0.7244 ± 0.0229 | +2.07pp (+1.36, +2.79) | 2e-06 |
| score_qwk | 0.8385 ± 0.0358 | 0.7995 ± 0.0517 | +3.90pp (+2.48, +5.33) | 5e-06 |
| noul_accuracy | 0.8403 ± 0.0184 | 0.8222 ± 0.0326 | +1.81pp (+0.74, +2.88) | 0.0017 |

### Other metrics (test, raw; lower is better for NLL/Brier/ECE/MAE/RPS)

| Metric | Hybrid | Native | Diff (95% CI) | p |
|---|---:|---:|---:|---:|
| choice_nll | 1.0014 ± 0.0217 | 1.0225 ± 0.0292 | -2.11pp (-2.84, -1.37) | 2e-06 |
| choice_brier | 0.0706 ± 0.0110 | 0.0801 ± 0.0146 | -0.95pp (-1.32, -0.59) | 1.1e-05 |
| choice_ece | 0.1359 ± 0.0108 | 0.1254 ± 0.0128 | +1.05pp (+0.64, +1.46) | 1.3e-05 |
| score_nll | 1.0471 ± 0.0220 | 1.0716 ± 0.0271 | -2.45pp (-3.16, -1.74) | 0 |
| score_brier | 0.0593 ± 0.0120 | 0.0730 ± 0.0152 | -1.38pp (-1.77, -0.99) | 0 |
| score_ece | 0.1586 ± 0.0187 | 0.1298 ± 0.0196 | +2.88pp (+2.22, +3.54) | 0 |
| score_mae | 0.2349 ± 0.0325 | 0.2706 ± 0.0406 | -3.57pp (-4.65, -2.48) | 0 |
| score_rps | 0.0165 ± 0.0046 | 0.0210 ± 0.0062 | -0.44pp (-0.62, -0.27) | 1.2e-05 |
| noul_nll | 0.5077 ± 0.0163 | 0.5219 ± 0.0275 | -1.42pp (-2.24, -0.59) | 0.0015 |
| noul_brier | 0.0206 ± 0.0061 | 0.0260 ± 0.0105 | -0.54pp (-0.87, -0.21) | 0.0022 |
| noul_ece | 0.0910 ± 0.0110 | 0.0882 ± 0.0133 | +0.28pp (-0.33, +0.90) | 0.35 |

## 5. Calibrated metrics

Full per-metric calibrated aggregates are in `aggregate_dev_calibrated.csv` and `aggregate_test_calibrated.csv`; primary accuracy numbers are identical to raw. NLL/Brier/ECE are the metrics affected by temperature.

## 6. Stage A (frozen-trunk heads, dev only)

Stage A compares the Q8 head with the native final-linear head before Stage-B fine-tuning. Test was not evaluated for Stage A heads (they are not final models).

- macro_primary: vqc_q8 0.2911 ± 0.0300 vs native 0.3422 ± 0.0042; diff -5.11pp; 95% CI [-6.23, -3.99]pp; p=0
- overall_accuracy: vqc_q8 0.3521 ± 0.0265 vs native 0.3885 ± 0.0039; diff -3.64pp; 95% CI [-4.63, -2.65]pp; p=0
- choice_accuracy: vqc_q8 0.2744 ± 0.0405 vs native 0.2571 ± 0.0034; diff +1.73pp; 95% CI [+0.20, +3.26]pp; p=0.028
- score_qwk: vqc_q8 0.1672 ± 0.0719 vs native 0.1787 ± 0.0058; diff -1.15pp; 95% CI [-3.82, +1.52]pp; p=0.38
- noul_accuracy: vqc_q8 0.4316 ± 0.0638 vs native 0.5907 ± 0.0144; diff -15.91pp; 95% CI [-18.32, -13.50]pp; p=0

## 7. Training summary

Per-seed training time, epochs, micro-batch, grad-accum, epoch losses and temperatures are in `training_summary.csv`.
- Mean train_seconds: hybrid 501.4s; native 365.7s
- Stage A: 20 epochs frozen-trunk; Stage B: 4 epochs fine-tune.

## 8. Conclusions

- On the clean 4090 run, hybrid_q8 is significantly better than native on every primary metric on **both dev and test**:
  - dev: macro +2.61pp (p=4e-06); overall accuracy +3.17pp; choice accuracy +1.53pp; score QWK +3.77pp; noul accuracy +2.51pp
  - test: macro +2.60pp (p=9e-06); overall accuracy +3.00pp; choice accuracy +2.07pp; score QWK +3.90pp; noul accuracy +1.81pp
- Dev and test effects are very close (macro +2.61pp dev vs +2.60pp test), indicating the conclusion is not seed-selection-specific.
- On test, 29 of 30 seeds have hybrid >= native (only seed 509 is -0.20pp).
- Other metrics: hybrid improves NLL/Brier for choice, score and noul, and score MAE/RPS, on both dev and test (all significant in the raw tables). ECE is worse for choice and score (score ECE +2.64pp dev / +2.88pp test; choice ECE +0.63pp dev / +1.05pp test), while noul ECE is not significantly different; the calibrated tables show the same pattern. The gain is therefore real in accuracy, proper scoring and score ranking, but probability calibration of the hybrid is a caveat.
- Stage A results are auxiliary: the Q8 head alone is not the final model; the hybrid Stage-B residual is the reported method.
- The old 2080Ti 30-seed run was affected by repeated GPU failures and 3 severe outlier seeds (233, 613, 773); those results are not merged here. The clean 4090 rerun is the reliable 30-seed result.
- Test was not used for tuning or model selection; Q8 circuit was unchanged.

## 9. Files

- `raw/`: per-seed raw summary.json and eval_test.json (hybrid/native), plus Stage-A summaries and logs
- `per_seed_dev_raw.csv`, `per_seed_dev_calibrated.csv`, `per_seed_test_raw.csv`, `per_seed_test_calibrated.csv`: all metrics per seed
- `aggregate_dev_raw.csv`, `aggregate_dev_calibrated.csv`, `aggregate_test_raw.csv`, `aggregate_test_calibrated.csv`: paired statistics for every metric
- `stage_a_per_seed.csv`, `stage_a_aggregate.csv`: Stage-A Q8 vs native
- `training_summary.csv`: training time/losses/epochs
- `checkpoint_manifest.csv`: paths and sizes of the checkpoints that remain on the 4090 instance (not downloaded)

## 10. Caveats / exclusions

- Old 2080Ti data is excluded from this folder to prevent cross-run contamination.
- The old on-prem 2080Ti server was unreachable at export time, so its remote data could not be deleted from here.
- The old local Windows experimental outputs under E:\desktop\QML-LAYA (the 2026-12-15 3-seed results, feature cache, logs and old reports) were deleted before finalizing this folder; they were not 2080Ti's 30-seed results and are not merged here. D:\QML-laya's old v1 model_cache/wheelhouse were left in place (not 2080 experimental results).
- The 30-seed 4090 checkpoints remain on the cloud instance; only metrics/JSONs were downloaded. The instance can be shut down after this export.

## Supplementary analysis (2026-12-19)

Per-decision records, case-level bootstrap CIs, soft accuracy, workflow accuracy, the official same-harness checkpoint evaluation and the primary/secondary endpoint declaration are in [SUPPLEMENT_2026-12-19.md](SUPPLEMENT_2026-12-19.md); the declaration is in [docs/PREREGISTRATION_2026-12-19.md](../../docs/PREREGISTRATION_2026-12-19.md).

## Matched MLP/linear residual controls (2026-12-19)

The 30-seed Stage-B matched controls were completed. Hybrid Q8 MacroPrimary 0.8080 / overall 0.7669; hybrid MLP 0.8072 / 0.7667; hybrid linear 0.8110 / 0.7703. Q8 - MLP MacroPrimary +0.08pp (case-bootstrap 95% CI -0.16 to +0.31pp), overall +0.03pp (-0.21 to +0.26pp); Q8 - linear MacroPrimary -0.31pp (-0.54 to -0.08pp), overall -0.34pp (-0.58 to -0.10pp). Thus the Q8 gain over Native is reproduced by both classical residual controls and is not Q8-specific; the low-rank linear residual is slightly better on the primary endpoints. The full control table, soft/Brier/ECE and workflow results, and interpretation are in [SUPPLEMENT_2026-12-19.md](SUPPLEMENT_2026-12-19.md). Control Stage-B checkpoints were not retained (runs used --no-save-model); per-decision test records and summaries are in per_item/controls/.

## P0 follow-up (2026-12-20)

Native-continued (Native + 4 extra Stage-B epochs, no residual) matches Hybrid Q8: MacroPrimary 0.8085 vs 0.8080, overall 0.7676 vs 0.7669; Q8 - Native-continued -0.06pp / -0.07pp. Gate-zero matches Hybrid Q8; mean final gate 0.04945. The original hybrid-vs-Native gain is a training-budget effect, not Q8-specific. See [P0_REPORT.md](P0_REPORT.md).

## P1 full-dimensional residual controls (2026-12-20)

Hybrid full linear test MacroPrimary 0.8109 / overall 0.7703; Hybrid full MLP 0.8092 / 0.7689; Hybrid Q8 0.8080 / 0.7669; Native-continued 0.8085 / 0.7676. Q8 - full linear -0.29pp / -0.34pp; full linear - Native-continued +0.24pp / +0.27pp. No Q8-specific advantage; structural ablations/external/P2 stopped. See [P1_REPORT.md](P1_REPORT.md).
