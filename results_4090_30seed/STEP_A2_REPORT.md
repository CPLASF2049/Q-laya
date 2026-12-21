# Q-Case Step A-2: residual PMI, soft entropy gate, per-type t, L2

Date: 2026-12-21. Zero backbone retraining; 30 seeds; 200 OOS cases
(dev+calib); 5-fold case-level CV; 8 arms; both objectives (`marg_nll`,
`hybrid_nll`) and both bases (4-epoch Native, 8-epoch Native-continued).
Consumed 400-case test was not used.

## Residual energy diagnostic

Mean `||ΔPMI||_F / ||PMI_gold||_F`:

- 8-epoch Native-continued: **0.4634**
- 4-epoch Native: **0.5293**

The residual diagnostic is nonzero on both bases, and larger on the less
saturated 4-epoch base. The residual signal is therefore not simply absent; it
is also not sufficient to improve the high-saturation base.

## Main results (MAP decoding, 4-epoch Native, marg_nll)

| Model | Macro | Overall | QWK | CaseEx | NLL | ECE | CaseAURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.7985 | 0.7705 | 0.8009 | 0.3463 | 0.8563 | 0.1444 | 0.4732 |
| CRF_MargPMI | 0.7979 | 0.7705 | 0.8010 | 0.3458 | 0.8564 | 0.1429 | 0.4727 |
| CRF_ResPMI | 0.8002 | 0.7728 | 0.8031 | 0.3642 | 0.8546 | **0.1408** | 0.4677 |
| QCase_L1_ResPMI | **0.8007** | **0.7736** | **0.8051** | **0.3648** | 0.8541 | 0.1513 | **0.4629** |
| QCase_L1_SoftGate | 0.7991 | 0.7721 | 0.8053 | 0.3618 | 0.8537 | 0.1520 | 0.4621 |
| QCase_L1_PerType | 0.7994 | 0.7725 | 0.8053 | 0.3613 | 0.8533 | 0.1541 | 0.4633 |
| QCase_L2_ResPMI | 0.7989 | 0.7718 | 0.8052 | 0.3613 | 0.8538 | 0.1520 | 0.4620 |
| QCase_NoEnt | 0.7988 | 0.7714 | 0.8018 | 0.3485 | 0.8554 | 0.1543 | 0.4711 |

Key paired deltas vs Base (4-epoch Native, MAP):

- `CRF_ResPMI`: ΔMacro **+0.175pp**, ΔCaseEx **+1.783pp**, ΔAURC -0.00544,
  ΔNLL -0.00170
- `QCase_L1_ResPMI`: ΔMacro **+0.217pp**, ΔCaseEx **+1.850pp**, ΔAURC
  **-0.01030**, ΔNLL -0.00218, but ΔECE **+0.00685**
- `QCase_L1_ResPMI` is slightly above `CRF_ResPMI` on Macro/CaseEx/CaseAURC,
  but clearly worse on ECE.
- Soft gate, per-type t and L2 all reduce the 4-epoch gains versus L1; they do
  not help.
- NoEnt recovers only ΔCaseEx +0.217pp / ΔMacro +0.028pp, far below the
  residual-PMI arms: the entanglement energy is doing the work.

## High-saturation base (8-epoch Native-continued, MAP, marg_nll)

| Model | Macro | Overall | QWK | CaseEx | NLL | ECE | CaseAURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.8215 | 0.7923 | 0.8392 | 0.3873 | 0.8340 | 0.1508 | 0.4276 |
| CRF_ResPMI | 0.8206 | 0.7918 | 0.8389 | 0.3933 | 0.8338 | 0.1470 | 0.4260 |
| QCase_L1_ResPMI | 0.8205 | 0.7920 | 0.8403 | 0.3907 | 0.8330 | 0.1543 | 0.4257 |
| QCase_L1_SoftGate | 0.8192 | 0.7910 | 0.8407 | 0.3895 | 0.8329 | 0.1563 | 0.4264 |
| QCase_L1_PerType | 0.8198 | 0.7916 | 0.8412 | 0.3898 | 0.8325 | 0.1587 | 0.4262 |
| QCase_L2_ResPMI | 0.8192 | 0.7910 | 0.8407 | 0.3897 | 0.8329 | 0.1561 | 0.4265 |
| QCase_NoEnt | 0.8216 | 0.7928 | 0.8394 | 0.3877 | 0.8333 | 0.1600 | 0.4283 |

At 8 epochs the residual arms are essentially flat/negative on Macro; ECE is
worse for Q-Case; the high-saturation base does not support the same claim.
The same pattern holds for the `hybrid_nll` objective (the CRF residual arm is
the only one with a measurable CaseEx gain; QCase does not outperform it).

## Interpretation

1. The static residual PMI is not zero (ratio 0.46–0.53); removing the
   marginal-PMI double counting helps the **4-epoch/less-saturated** base.
2. On the **4-epoch Native** base, residual PMI gives real gains: Macro
   +0.18–0.22pp, CaseEx +1.78–1.85pp, CaseAURC -0.005 to -0.010. This is the
   first clear residual-coupling signal in the program.
3. QCase_L1 and CRF_ResPMI are close: QCase has a small accuracy/CaseEx/AURC
   edge but worse calibration. The quantum arm is **not** a large independent
   gain over the matched classical CRF under this static-PMI setup.
4. Soft entropy gate, per-type t, L2 and NoEnt do not improve on L1. The
   simple L1 residual intervention is the useful baseline.
5. The high-saturation 8-epoch base does not show the gain, consistent with the
   prior saturation diagnosis.

## Decision

Step A-2 gives a **clear positive signal only for the less-saturated
4-epoch / low-data regime**, and only a modest edge over Classical-CRF. Under
the plan's rule, this supports moving to **Step B at 25% low data (250 cases,
3 seeds)** — not a full high-saturation Q-Case push. Step B is not started in
this turn; it requires the Case-Grouped end-to-end integration and
ContextualResidualEnergy in `src/qcase_v2.py`.

## Artifacts

- `results_4090_30seed/step_a2/stepa2_{nc,n4}_{marg,hybrid}.log`
- `scripts/step_a_respmi.py` (Appendix A code)
