# Supplementary test analysis (2026-12-19)

This supplement adds the analysis requested for the clean RTX 4090 30-seed run:
per-decision test records, case-level bootstrap, the official Laya checkpoint in
the same harness, soft accuracy and workflow accuracy, and the primary/secondary
endpoint declaration. The test set (400 cases / 2,000 decisions) had already
been used for the original final comparison; this is a post-hoc supplementary
analysis, not a new holdout.

The primary-endpoint declaration is in
[`docs/PREREGISTRATION_2026-12-19.md`](../../docs/PREREGISTRATION_2026-12-19.md).
`macro_primary` and `overall_accuracy` are primary; everything else is
secondary or exploratory. Intervals below are test-sampling intervals from a
case-level bootstrap (400 cases resampled with replacement, all 5 decisions of a
selected case retained; 2,000 draws; percentile 95% CI). They quantify test-set
sampling error, not seed-to-seed variation. Seed variation is reported in the
original report.

## Primary and selected secondary results

30-seed mean, calibrated temperatures; in parentheses: case-bootstrap 95% CI.
"Official (refit)" is the official checkpoint with per-type temperatures fitted
on the project calibration split.

| Metric | Hybrid | Native | Hybrid - Native | Official (refit) | Hybrid - Official |
|---|---:|---:|---:|---:|---:|
| **MacroPrimary** (primary) | 0.8080 (0.7909, 0.8244) | 0.7820 (0.7637, 0.7992) | **+0.0260** (0.0206, 0.0318) | 0.8121 (0.7922, 0.8309) | -0.0041 (-0.0150, +0.0067) |
| **Overall accuracy** (primary) | 0.7669 (0.7493, 0.7838) | 0.7369 (0.7188, 0.7542) | **+0.0300** (0.0248, 0.0355) | 0.7660 (0.7455, 0.7865) | +0.0009 (-0.0103, +0.0121) |
| Choice accuracy | 0.7451 (0.7130, 0.7759) | 0.7244 (0.6915, 0.7568) | +0.0207 (0.0131, 0.0290) | 0.7333 (0.6954, 0.7701) | +0.0118 (-0.0078, +0.0315) |
| Score QWK | 0.8385 (0.8134, 0.8596) | 0.7995 (0.7714, 0.8242) | +0.0390 (0.0297, 0.0495) | 0.8479 (0.8211, 0.8707) | -0.0094 (-0.0222, +0.0029) |
| Noul accuracy | 0.8403 (0.8161, 0.8642) | 0.8222 (0.7976, 0.8460) | +0.0181 (0.0113, 0.0249) | 0.8550 (0.8259, 0.8834) | -0.0147 (-0.0319, +0.0042) |
| Soft accuracy | 0.5097 (0.4994, 0.5205) | 0.4981 (0.4889, 0.5075) | +0.0116 (0.0098, 0.0133) | 0.5157 (0.5044, 0.5266) | -0.0061 (-0.0078, -0.0042) |
| Brier (soft) | 0.0560 (0.0520, 0.0603) | 0.0678 (0.0636, 0.0722) | -0.0118 (-0.0135, -0.0101) | 0.0548 (0.0501, 0.0599) | +0.0012 (-0.0015, +0.0039) |
| ECE | 0.1414 (0.1279, 0.1566) | 0.1236 (0.1095, 0.1393) | +0.0177 (0.0127, 0.0232) | 0.1306 (0.1128, 0.1492) | +0.0108 (-0.0004, +0.0226) |
| NLL | 0.8688 (0.8492, 0.8892) | 0.8896 (0.8720, 0.9079) | -0.0208 (-0.0236, -0.0179) | 0.8688 (0.8484, 0.8896) | +0.0000 (-0.0046, +0.0047) |

Brier is the mean squared L2 distance between predicted and target distributions
(the official `brier_soft` definition). ECE is exploratory. The official
checkpoint is one model, not a seed; its bootstrap CI is over test cases only.

The primary conclusions are unchanged: hybrid improves over the same-protocol
Native on both primary endpoints, and it is not a demonstrated win over the
official checkpoint (MacroPrimary and overall accuracy differences are both
compatible with zero; score QWK is numerically higher for official). The 30
seed-level hybrid-vs-official paired results are in
`supplement/paired_official_cal.csv`; hybrid is above official on MacroPrimary
in 16/30 seeds, above on overall accuracy in 19/30, above on soft accuracy in
1/30, and worse (higher) on ECE in 27/30.

## Primary endpoint labels

- **Primary:** `macro_primary` = mean(choice accuracy, score QWK, noul
  accuracy), and `overall_accuracy`.
- **Secondary:** choice accuracy/NLL/Brier, score accuracy/QWK/NLL/Brier/MAE/RPS,
  noul accuracy/NLL/Brier, soft accuracy, Brier (soft), workflow accuracy.
- **Exploratory:** ECE (overall and by type), calibration and temperature
  comparisons, official-checkpoint comparisons, per-seed heterogeneity, the
  matched MLP/linear controls, and all other metrics.

p-values/intervals are not multiplicity-adjusted. The supplement does not turn
the 17 previously reported metrics into 17 new primary claims.

## Official Laya checkpoint in the same harness

The official `convaiinnovations/laya-typed-decisions` checkpoint was evaluated
on the same 2,000 test decisions. Its shipped `temperature_by_options`
reproduces the published table:

| Quantity | Published | Same-harness (shipped temps) |
|---|---:|---:|
| Accuracy | 0.766 | 0.7660 |
| Soft accuracy | 0.471 | 0.4707 |
| Brier | 0.062 | 0.0615 |
| ECE | 0.213 | 0.2132 |
| Score MAE | 0.242 | 0.2424 |

The published ECE/soft accuracy are therefore reproducible, but they are
**not** like-for-like calibration comparisons: the checkpoint's inherited
`temperature_by_options` are the source of the over-confidence. Refitting
per-type temperatures on the project calibration split changes the same
checkpoint to soft accuracy **0.5157** and ECE **0.1306** (raw T=1: soft
accuracy 0.5170, ECE 0.1278; Brier 0.0551). Q-Laya hybrid (calibrated) is soft
accuracy 0.5097 and ECE 0.1414; native is 0.4981 and 0.1236. Hybrid/Q-Laya
ECE and soft-accuracy comparisons are exploratory; official's own shipped
numbers should not be used for a calibration claim.

The official page reports workflow accuracy invoice 0.804 / security 0.766 /
customer service 0.764 / agent-trace 0.730. Under this harness the same
checkpoint gives **invoice 0.814 / security 0.770 / customer service 0.758 /
agent-trace 0.722**; the by-primitive accuracies and overall accuracy match
(to rounding), but the per-workflow values do not reproduce exactly. We report
the same-harness values and flag the discrepancy. Q-Laya workflow accuracy:

| Workflow | Hybrid | Native | Hybrid - Native | Official (same harness) |
|---|---:|---:|---:|---:|
| agent-trace observability | 0.7459 (0.7031, 0.7877) | 0.7226 (0.6775, 0.7680) | +0.0233 (0.0117, 0.0351) | 0.722 |
| customer service | 0.7632 (0.7260, 0.7998) | 0.7465 (0.7078, 0.7828) | +0.0167 (0.0082, 0.0254) | 0.758 |
| invoice processing | 0.8085 (0.7789, 0.8361) | 0.7569 (0.7288, 0.7830) | +0.0516 (0.0401, 0.0637) | 0.814 |
| security incidents | 0.7499 (0.7186, 0.7814) | 0.7217 (0.6897, 0.7529) | +0.0283 (0.0187, 0.0381) | 0.770 |

Hybrid is above native in all four workflows. Relative to official, hybrid is
significantly higher only on agent-trace observability (+0.0239, 95% case CI
+0.0073 to +0.0416); the other three workflow differences include zero.

## Raw vs calibrated

| Model | Raw soft acc | Raw ECE | Calibrated soft acc | Calibrated ECE |
|---|---:|---:|---:|---:|
| Hybrid | 0.5155 | 0.1291 | 0.5097 | 0.1414 |
| Native | 0.5030 | 0.1130 | 0.4981 | 0.1236 |
| Official, shipped (K-specific temps) | — | — | 0.4707 | 0.2132 |
| Official, refit (project calib) | 0.5170 | 0.1278 | 0.5157 | 0.1306 |

For Q-Laya the saved per-type temperatures do not improve test ECE relative to
raw T=1 in this split; the hybrid's ECE is worse than native both raw and
calibrated. This is an exploratory calibration result, not a primary endpoint.

## Case-level bootstrap and per-item records

- `per_item/` contains `eval_test_records.jsonl.gz` (raw logits, target,
  prediction, case_id, workflow, qtype, k) and `eval_test.json` for all 30
  hybrid seeds, all 30 native seeds, and the official checkpoint.
- `supplement/per_seed_{cal,raw}.csv`: case-bootstrap CI per seed and per
  metric; `supplement/mean_{cal,raw}.csv`: 30-seed mean and case-bootstrap CI
  (official has one row); `supplement/paired_hybrid_native_{cal,raw}.csv` and
  `paired_official_{cal,raw}.csv`: paired differences on the same case draws,
  including per-seed rows.
- Bootstrap: 2,000 draws, 400 cases per draw, all 5 decisions per selected case,
  seed 20261219; no decision-level independent resampling.

## Matched controls

The matched Stage-B hybrid MLP and hybrid linear residual controls use the same
Native + residual protocol with the Q8 head replaced by the matched
MLP(8->8->11->5->1 with the same d->8 projection and gate; total 421,302,193
parameters) or the low-rank linear residual (total 421,302,037 parameters).
The 30-seed Stage-A MLP/linear heads are complete and the 60 Stage-B
MLP/linear runs are running; the code path passed a one-batch smoke test that
also saved per-item test records. Their control rows are not included in the
table above yet. They are secondary/exploratory and do not change the primary
hybrid-vs-Native endpoints.
