# Q-Case Step A-3 and Step B-1 v24 report

Date: 2026-12-21. Server-side automatic pipeline: Step A-3 (CD-QCase) first;
because Go=False it selected the v2.4 fallback Step B-1 (v24). No old 400-case
test was touched.

## Step A-3: CD-QCase vs CRF/QCase on 4-epoch Native residual PMI

30 seeds, 200 OOS cases; dev 100 / calib 100; 5-fold; zero retraining.

| Model | Macro | Raw ECE | Hard ECE | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|---:|
| Base | 0.7907 | 0.1261 | 0.0473 | 0.3017 | 0.4763 |
| CRF_ResPMI | **0.7961** | **0.1250** | **0.0459** | **0.3350** | **0.4501** |
| QCase_L1_ResPMI | 0.7955 | 0.1337 | 0.0500 | 0.3313 | 0.4527 |
| CD_QCase_ResPMI | 0.7960 | 0.1267 | 0.0511 | 0.3330 | 0.4517 |

Go checks: `raw_ece_ok=True`, but `macro_ok=False`, `case_ok=False`,
`aurc_ok=False`, `hard_ece_ok=False`. **Step A-3 Go=False.** CD-QCase removes
some of the raw ECE problem (0.1337 -> 0.1267) but does not beat CRF on
Macro/CaseEx/CaseAURC/Hard ECE.

## Step B-1 v24: 25% low data, 3 seeds, 8 epochs, from Base Laya

| Arm | Macro | Overall | Raw NLL | Raw ECE | Soft NLL | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 0.7526 | 0.7140 | 0.8783 | 0.0902 | 0.8760 | 0.2633 | 0.5393 |
| CRF | 0.7535 | 0.7113 | 0.8866 | **0.0886** | 0.8822 | 0.2533 | 0.5553 |
| QCase v2.3 | 0.7597 | 0.7200 | 0.8800 | 0.1012 | 0.8767 | 0.2767 | 0.5191 |
| QCase NoEnt | **0.7797** | **0.7333** | **0.8735** | 0.1018 | **0.8711** | **0.3033** | **0.4934** |

Per-seed QCase raw_macro: 0.7468 / 0.7670 / 0.7654.

Comparing QCase with Native: Macro +0.71pp, CaseEx +1.33pp, CaseAURC -0.0202.
This passes the QCase-vs-Native part, but **QCase is worse than QCase NoEnt**
(Macro -2.00pp, CaseEx -2.67pp, CaseAURC +0.0257), and its Raw ECE is worse
than CRF (0.1012 vs 0.0886). The v2.4 Go condition requires clearly beating
NoEnt and not being worse on Raw or Cal ECE vs CRF; **Step B-1 Go=False**.

## Conclusion

- Step A-3: CD-QCase did not pass the Go gate; the automatic pipeline
  correctly fell back to the v2.4 Step B-1.
- Step B-1 v24: QCase does not beat NoEnt; removing cross-decision
  entanglement gives the best accuracy and Case Exact/AURC. This is a strong
  negative result for the Q-Case mechanism at 25% low data.
- Stop Step C. No multi-seed expansion, LOWO, hardware, or PennyLane work is
  justified by these results.

Artifacts:
- `step_a3_summary.json`, `stepa3.log`
- `step_b1_v24.json`, `step_b1_v24.log`
- `step_b1_auto_v2.log`
