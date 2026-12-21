# Step A-2 calibration pilot (q_casev2.4 section 2.2.3)

Date: 2026-12-21. Zero retraining; 4-epoch Native base; 30 seeds; dev=100
cases, calib=100 cases; per-qtype temperatures fitted on calib OOF and applied
to dev. The consumed 400-case test was not used.

## Results (dev 100 cases, 30-seed mean)

| Model | Raw ECE | Cal ECE | Raw NLL | Cal NLL | CaseEx(MAP) | CaseAURC | Bias_raw | Bias_cal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.126096 | 0.136814 | 0.852797 | 0.852178 | 0.301667 | 0.476278 | -0.121544 | -0.132240 |
| CRF_ResPMI | **0.124974** | 0.139097 | 0.850616 | **0.849653** | **0.335000** | **0.450142** | **-0.122104** | -0.136228 |
| QCase_L1_ResPMI | 0.133680 | **0.135832** | 0.850589 | 0.850524 | 0.331333 | 0.452736 | -0.129635 | -0.132478 |
| QCase_NoEnt | 0.136018 | 0.135940 | 0.852062 | 0.852042 | 0.304000 | 0.474062 | -0.131401 | -0.131705 |

## Interpretation

1. **Raw ECE:** QCase is worse than CRF (0.1337 vs 0.1250), and also worse
   than Base (0.1261). The v2.4 ECE problem is real.
2. **After calib temperature refit:** QCase Cal ECE (0.1358) is marginally
   lower than CRF Cal ECE (0.1391), but calibration **worsens** ECE for Base
   (0.1261 -> 0.1368) and CRF (0.1250 -> 0.1391). The calibration is based on
   100 calib cases and is not robust; QCase is essentially tied with NoEnt on
   Cal ECE (0.1358 vs 0.1359).
3. **All other core metrics** still favour CRF at this 4-epoch base:
   - MacroPrimary: QCase 0.79546 vs CRF 0.79608
   - CaseEx: QCase 0.33133 vs CRF 0.33500
   - CaseAURC: QCase 0.45274 vs CRF 0.45014 (lower is better)
   - Cal NLL: QCase 0.85052 vs CRF 0.84965
4. **Bias:** all models are low-confidence (negative); QCase is more negative
   than CRF raw (-0.1296 vs -0.1221). Calibration does not remove the signed
   bias.
5. The calibration pilot does **not** confirm a clean QCase advantage after
   ECE correction. The only positive is a marginal Cal ECE ordering, which is
   not enough given the worse Macro/CaseEx/AURC and the instability of the
   temperature fit.

## Decision

Do **not** use this calibration result as a green light for Step B-1. The
Step A-2 calibration pilot is mixed/negative: QCase still trails CRF on
Macro/CaseEx/AURC/Cal-NLL and its raw ECE is worse; the Cal ECE reversal is
within calibration noise and comes with worsened ECE for Base/CRF. The
evidence continues to point to the empirical/boundary ACL paper rather than a
new Stage-B run. A 25%-low-data Step B-1 remains a separate, explicitly
authorized experiment only if the user chooses to override this read.

Artifacts:
- `results_4090_30seed/step_a2_calib_pilot.log`
- `scripts/step_a2_calib_pilot.py`
