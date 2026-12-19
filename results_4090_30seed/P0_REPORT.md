# P0 follow-up: training-budget, gate, and gate-closed controls

Date: 2026-12-20. All results are test, 30-seed mean, calibrated temperatures,
with case-level bootstrap 95% CIs (400 cases, 5 decisions per case, 2,000
draws). Code: `src/train_stage_b.py` (`native_continued`), `src/evaluate_q_laya_hybrid.py`
(`--gate-zero`), `src/p0_bootstrap.py`.

## 1. Native-continued closes the training-budget confound

Native-continued starts from each 30-seed Native Stage-B checkpoint and trains
4 more Stage-B epochs with the same RLCD recipe, no residual. Total budget from
the base checkpoint is therefore 8 Stage-B epochs, matching the Q8 hybrid
(4 Native epochs + 4 hybrid epochs).

| Model | MacroPrimary | Overall accuracy | Soft accuracy | Brier soft | ECE |
|---|---:|---:|---:|---:|---:|
| Hybrid Q8 | 0.8080 (0.7909, 0.8244) | 0.7669 (0.7493, 0.7838) | 0.5097 (0.4994, 0.5205) | 0.0560 (0.0520, 0.0603) | 0.1414 (0.1279, 0.1566) |
| Native | 0.7820 (0.7637, 0.7992) | 0.7369 (0.7188, 0.7542) | 0.4981 (0.4889, 0.5075) | 0.0678 (0.0636, 0.0722) | 0.1236 (0.1095, 0.1393) |
| Native-continued (8 epochs) | **0.8085** (0.7913, 0.8251) | **0.7676** (0.7502, 0.7847) | 0.5091 (0.4988, 0.5198) | 0.0560 (0.0520, 0.0604) | 0.1430 (0.1295, 0.1585) |
| Gate-zero (hybrid, gate = 0) | 0.8079 (0.7909, 0.8244) | 0.7669 (0.7493, 0.7838) | 0.5090 (0.4987, 0.5198) | 0.0558 (0.0518, 0.0602) | 0.1430 (0.1295, 0.1582) |

Paired case-level differences (30-seed mean):

| Comparison | MacroPrimary | Overall accuracy |
|---|---:|---:|
| Hybrid Q8 - Native | **+0.0260** (+0.0206, +0.0318) | **+0.0300** (+0.0248, +0.0355) |
| Native-continued - Native | **+0.0265** (+0.0212, +0.0324) | **+0.0307** (+0.0254, +0.0365) |
| Gate-zero - Native | **+0.0259** (+0.0206, +0.0318) | **+0.0299** (+0.0248, +0.0355) |
| Hybrid Q8 - Native-continued | -0.0006 (-0.0029, +0.0017) | -0.0007 (-0.0031, +0.0016) |
| Hybrid Q8 - Gate-zero | +0.00003 (0.00000, +0.00008) | +0.00005 (0.00000, +0.00012) |
| Native-continued - Gate-zero | +0.0006 (-0.0017, +0.0029) | +0.0008 (-0.0016, +0.0031) |

The Q8-vs-Native "gain" is reproduced by Native-continued without any residual.
The extra 4 Stage-B epochs account for the entire difference. Gate-zero also
matches Hybrid Q8, so the Q8 residual contributes essentially nothing
(MacroPrimary +0.00003, 95% CI 0.00000 to +0.00008).

## 2. Final scalar gate values

Extracted from the 30 hybrid `model.safetensors` files (`scorer.gate`):

- mean **0.04945**
- min **0.04865**
- max **0.05090**
- initial value 0.05

All 30 gates remain essentially at the initialization. The Q8 residual branch
was never materially trained. This is consistent with the gate-zero result.

## 3. Interpretation / required correction

The original hybrid-vs-Native primary comparison (Hybrid Q8 trained 4 epochs
from the Native Stage-B checkpoint) was under-budgeted for Native. With the
matching 4 additional epochs, Native-continued reaches the same performance:

- Hybrid Q8 - Native-continued: MacroPrimary -0.06pp (95% CI -0.29 to +0.17pp);
  overall -0.07pp (-0.31 to +0.16pp).
- Native-continued - Native: MacroPrimary +2.65pp; overall +3.07pp.
- Gate-zero - Native: +2.59pp / +2.99pp, essentially identical to Hybrid Q8.

**Conclusion:** the observed +2.60pp/+3.00pp hybrid-vs-Native difference is an
extra-training-budget effect, not evidence for a Q8-specific or
residual-hybrid-specific gain. The earlier matched MLP/linear controls showed
that classical residuals also reproduce the gain; Native-continued now shows
that even no residual, with the same extra epochs, reproduces it. The original
primary endpoints remain statistically significant as computed, but the causal
interpretation must be corrected: the comparison was not budget-matched.

## Artifacts

- `results/p0/gate_values.csv`, `results/p0/gate_summary.json`
- `results/p0/p0_mean.csv`, `p0_per_seed.csv`, `p0_paired.csv`
- Native-continued per-seed outputs:
  `results/stage_b_native_continued/native_continued/seed_X/`
- gate-zero per-seed outputs:
  `results/q_laya_hybrid/hybrid_q8/seed_X/eval_test_gate0.json` and records
