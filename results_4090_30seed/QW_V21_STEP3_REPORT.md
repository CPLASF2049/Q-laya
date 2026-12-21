# QW-v2.1 Step 3 report: end-to-end 3-arm x 3-seed

Date: 2026-12-22. Config: 25% 250-case split, 8 epochs, seeds 17/29/43, arms
Native / Classical-Match-3078 / QW-v2.1-NoZ. `t_max=0.20`, `init_t=0.08`, 1-epoch
warmup, CRN anchor `mu=0.25`, scalar_lr `5e-3`. Full metrics at Epoch 4/6/8.
Mask check: `eval_model` now explicitly masks padding before product/calibration
softmax; the main model forward already masked to `-1e4`. A 1-epoch smoke gave
identical epoch loss `0.92583` for all three arms.

## 1. Mean over 3 seeds

| Epoch | Arm | Macro | Raw NLL | CaseEx | CaseAURC | choice | QWK | noul | HardECE | acc |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Native | **0.741295** | 0.925587 | 0.213333 | 0.619059 | 0.748889 | 0.723885 | 0.751111 | 0.039593 | 0.693333 |
| 4 | Classical-3078 | 0.731061 | 0.919179 | 0.220000 | 0.613819 | 0.760000 | 0.697628 | 0.735556 | 0.040526 | 0.692667 |
| 4 | QW-v2.1-NoZ | 0.735662 | **0.918962** | **0.240000** | **0.613275** | 0.748889 | 0.722543 | 0.735556 | 0.051931 | **0.694000** |
| 6 | Native | 0.748213 | 0.913618 | 0.250000 | 0.576727 | 0.748889 | 0.740194 | 0.755556 | 0.047379 | 0.701333 |
| 6 | Classical-3078 | **0.753945** | **0.899785** | 0.263333 | **0.546827** | **0.757778** | **0.755169** | 0.748889 | 0.065817 | **0.707333** |
| 6 | QW-v2.1-NoZ | 0.746008 | 0.911868 | **0.266667** | 0.580293 | 0.753333 | 0.740247 | 0.744444 | 0.058709 | 0.703333 |
| 8 | Native | 0.743500 | 0.912903 | 0.253333 | 0.553832 | **0.755556** | 0.746057 | 0.728889 | 0.042635 | 0.700000 |
| 8 | Classical-3078 | **0.758870** | **0.889073** | **0.263333** | **0.527813** | 0.751111 | **0.776610** | **0.748889** | 0.051203 | **0.714667** |
| 8 | QW-v2.1-NoZ | 0.731345 | 0.907944 | 0.243333 | 0.597324 | 0.742222 | 0.727367 | 0.724444 | 0.060194 | 0.688667 |

## 2. Per-seed Macro

| Seed | Epoch | Native | Classical-3078 | QW-v2.1-NoZ |
|---:|---:|---:|---:|---:|
| 17 | 4 | **0.792061** | 0.785112 | 0.778196 |
| 17 | 6 | **0.799885** | 0.791737 | 0.790511 |
| 17 | 8 | **0.785925** | 0.784536 | 0.772669 |
| 29 | 4 | 0.660826 | 0.646192 | **0.665069** |
| 29 | 6 | 0.654928 | **0.702876** | 0.667567 |
| 29 | 8 | 0.666063 | **0.734587** | 0.673199 |
| 43 | 4 | **0.770998** | 0.761880 | 0.763722 |
| 43 | 6 | **0.789825** | 0.767222 | 0.779948 |
| 43 | 8 | **0.778512** | 0.757486 | 0.748165 |

QW-v2.1-NoZ beats Native **only on seed29** at all three epochs. It loses to
Native on both healthy seeds 17 and 43 at every epoch. At Epoch 8 it also loses
to Classical-3078 on all three seeds.

## 3. Phase activity

| Seed | Epoch 4 std(phi) | Epoch 6 std(phi) | Epoch 8 std(phi) |
|---:|---:|---:|---:|
| 17 | 0.02177 | 0.02139 | 0.02124 |
| 29 | 0.00057 | 0.00153 | 0.00249 |
| 43 | 0.00647 | 0.00020 | 0.00152 |

`t_eff` stays active (roughly 0.08-0.20), but `std(phi)` collapses from the
frozen-probe values (0.13 / 0.41) to 0.0002-0.022. `beta_sem` and
`score_chiral_slope` are also near zero. The phase/chiral part is not doing
meaningful work in the end-to-end run.

## 4. Verdict

**Step 3 No-Go. Do not start the 10-seed confirmation or 4-fold LOWO.**

- QW-v2.1-NoZ does not beat Native on the two healthy seeds; it only wins on
  seed29. The Go criterion explicitly excludes a seed29-only mean gain.
- QW mean Macro is below Native at Epochs 4/6/8 (E4 -0.56pp, E6 -0.22pp,
  E8 -1.22pp). It is mean-best on NLL only at Epoch 4; at Epoch 8 its mean NLL
  is worse than Native and Classical.
- At Epoch 8 QW mean CaseAURC is worse than both baselines
  (`0.5973` vs `0.5538` Native / `0.5278` Classical).
- `std(phi)` is not clearly active; the intended chiral phase collapse is the
  main diagnostic failure.
- Classical-3078 is **not tied** with QW; it is better at Epochs 6/8 (E8 Macro
  `0.7589` vs `0.7313`) and worse at Epoch 4. Its E8 gain is entirely
  seed29-driven: seed29 `0.7346` vs Native `0.6661`, while seed17 `0.7845` vs
  `0.7859` and seed43 `0.7575` vs `0.7785`.
- Therefore the E6/E8 mean gain comes from the CRN anchor + 3,078-parameter
  classical residual head, not from the quantum walk, and even that gain fails
  the "not seed29-only" criterion. The quantum head adds nothing over the
  classical baseline.

The end-to-end result is worse than the frozen-probe result for QW
(seed17 E4 frozen NoZ `0.7919` vs end-to-end `0.7782`). The anchor/shared
training suppresses the phase head rather than activating it.

## 5. Artifacts

- `results_4090_30seed/qwv21_step3.json`
- `results_4090_30seed/qwv21_step3.log`
- `scripts/qwv21_step3.py`
- Step 3 code commit: `85f9fbc`
