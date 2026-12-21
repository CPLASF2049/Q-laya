# ACL 论文双段式主叙事草稿（QW-Lite）

Date: 2026-12-21. Status: draft; the old 3-seed/10-seed runs are invalid for a
strict comparison and a clean confirmation is pending.
This document is a paper-planning artifact, not a final results report.

> **2026-12-21 22:20 alert: the old 3-seed and 10-seed 25% results were both
> produced by an RNG-polluted, non-deterministic script.** The script did not
> reseed per `(seed, arm)` and did not control nondeterministic CUDA kernels.
> The 19:30 Fork B reversal below is therefore not a valid clean comparison.
> A fixed deterministic protocol is documented in `BUG_REPRO_RNG.md`. Clean
> seed-17 (8 epochs): Native 0.7859 vs QW-Lite 0.7320, so the clean evidence
> leans negative, but it is one seed. A clean 10-seed confirmation is pending.
> The QW-v2 Stage 1 clean four-arm 3-seed run is now executing under
> `docs/qw_v2.md`. Do not treat either Fork A or Fork B as final.

> **2026-12-21 19:30 alert: the 10-seed 25% confirmation does not reproduce the
> 3-seed Fork A.** QW-Lite mean Macro is 0.7226 vs Native 0.7442 and
> Classical-Diff 0.7428 (QW loses by 2.16pp and 2.03pp; Holm p=0.003). The
> two-act "positive second act" below is retained only as a record of the
> pre-confirmation hypothesis. The working paper direction is now Fork B: the
> empirical audit/boundary paper. Do not use the low-data positive claims until
> a new pre-specified analysis is run.
> The mixer is active across all 10 seeds (`t_param` 0.150-0.211,
> `alpha_topo` 1.085-1.151), so the negative is not a dead-parameter artifact.
> The Fork B pivot is provisional pending a same-seed reproducibility check.

## 0. One-sentence thesis

In the full-data/saturated regime, apparent quantum-residual gains are explained
by training budget, gate saturation, and classical capacity controls; in the
low-data System-1 fine-tuning regime, a minimal amplitude-space quantum-walk
head (QW-Lite, five active scalars) outperforms equally budgeted Native and
capacity-matched classical topology diffusion.

## 1. Act I: audit and negative boundary on full data

The first act is an audit paper inside the paper: why the earlier Q-Laya
quantum-residual claim did not survive matched controls.

1. **P0 training-budget audit.** Hybrid Q8: Macro 0.8080; Native-continued
   (same total 8 epochs): 0.8085; Hybrid Q8 - Native-continued = -0.06pp
   (case-bootstrap CI -0.29 to +0.17pp). Gate-zero matches Hybrid Q8. The 30
   learned gates stay at 0.04865-0.05090 (initial 0.05). The original
   Hybrid - Native gap (+2.60pp) is reproduced by four extra Native epochs
   (Native-continued - Native = +2.65pp).
2. **P1 capacity boundary.** Full-dimensional (1024-D) linear residual reaches
   Macro 0.8109, slightly above Hybrid Q8 (0.8080; Q8 - full linear = -0.29pp,
   CI -0.51 to -0.08pp); full MLP is statistically indistinguishable from Q8.
   The 8-D projection is a small bottleneck, not a quantum-specific gain.
3. **Gate 0 structural boundary.** Cross-question gold dependence is real
   (max workflow NMI 0.5419), but exact Appendix-A stacking gives no usable
   OverallAcc/NLL gain and Case Exact +0.650pp (SD 1.699pp), below the Go
   threshold. Q-Case is not promoted; no further circuit development.
4. **Q-Case / CD-QCase boundary.** Step A-3 (CD-QCase) returns Go=False; Step
   B-1 v24 has QCase 0.7597 Macro versus QW-Lite (NoEnt) 0.7797. The full
   Q-Case head carries ~34.8k parameters (the no-ent forward uses only five
   active scalars), so the 250-case end-to-end regime is an overfitting /
   optimization boundary rather than a clean quantum advantage.
5. **Act-I conclusion.** On full data, quantum-residual gains are not supported:
   budget, gate saturation, full-dimensional linear controls, and cross-case
   stacking are sufficient to explain the observed differences. This is the
   "hard negative" half of the paper.

## 2. Act II: low-data positive finding (QW-Lite)

### 2.1 Full 2x3 factorial (25% / 250 cases, 3 seeds, 8 epochs)

| Training loss | Native Macro / Raw NLL | QW-Lite Macro / Raw NLL | Same-loss gap |
|---|---:|---:|---:|
| Pure RLCD | 0.7526 / 0.8783 | 0.7586 / 0.8947 | +0.60pp |
| RLCD + 0.75 exact softCE | 0.7379 / 0.9056 | 0.7696 / 0.8829 | +3.17pp |
| RLCD + 0.15 clamped joint | 0.7648 / 0.8791 | 0.7797 / 0.8735 | +1.49pp |

QW-Lite wins at every loss level; its advantage grows with added supervision.
Under exact softCE, Native seed 17 collapses to 0.6727 while QW-Lite stays in a
0.7579-0.7768 band. Under clamped joint, QW-Lite beats Native on all three
seeds. The pattern is architecture x supervision (anti-overfitting/stability),
not a pure clamp artifact.

### 2.2 Classical topology controls (3 seeds)

| Arm | Macro | Raw NLL | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|
| QW-Lite + joint | **0.7797** | **0.8735** | **0.3033** | **0.4934** |
| Classical-Diff 1-param + joint | 0.7488 | 0.8916 | 0.2433 | 0.5949 |
| Classical-Diff 5-scalar matched + joint | 0.7608 | 0.8970 | 0.2767 | 0.5343 |
| QW-Lite + exact softCE | **0.7696** | **0.8829** | **0.2900** | **0.4960** |
| Classical-Diff 1-param + exact softCE | 0.7308 | 0.9135 | 0.2667 | 0.5147 |

QW-Lite beats the requested 1-parameter classical diffusion by +3.09pp Macro
under joint loss (and +3.87pp under exact softCE), and beats the
capacity-matched 5-scalar classical control by +1.90pp Macro. NLL, CaseEx, and
CaseAURC also all favor QW-Lite.

### 2.3 Parameter activity and the amplitude-space mechanism

- QW-Lite probe (seed 17): `t_param` learns 0.05 -> 0.203, `alpha_topo`
  1.0 -> 1.137, `log_tau` stays small. The mixer is active, not a dead
  parameter.
- The classical `eps_eff` stays near 0.05 (0.049-0.052), and the matched
  `topo_scale` stays near 1.0; the classical controls do not find a stronger
  diffusion strength under this protocol.
- For real initial amplitudes and a real symmetric generator H, the
  amplitude-space evolution gives

  `P_QW(t) = |cos(tH) sqrt(p0)|^2 + |sin(tH) sqrt(p0)|^2
           = p0 + t^2 ((H sqrt(p0))^2 - sqrt(p0) * (H^2 sqrt(p0))) + O(t^4)`.

  The first-order probability term is strictly zero; the classical Markov
  diffusion has `p(eps) = p0 + eps G p0 + O(eps^2)`. QW-Lite therefore acts as
  a second-order, probability-preserving amplitude-space regularizer rather
  than a first-order dissipative smoothing of probabilities.
- **Positioning.** The paper should call this an amplitude-space structured
  quantum regularizer (K-qubit single-excitation XY continuous-time quantum
  walk), not an entangled quantum advantage and not an exponential-speedup
  claim. QW-Lite NoEnt removes cross-question entanglement/energy but retains
  single-question complex evolution; it is not phase-free.

### 2.4 Quantum-circuit equivalence

`tests/test_qwlite_pennylane.py` prepares the single-excitation state with
`SingleExcitation` Givens rotations and applies the K-qubit XY Hamiltonian with
`qml.exp` for K in {2,3,4,5} and both topologies. It matches the PyTorch
`matrix_exp` QW-Lite output with max absolute error 7.456e-13 (subspace leakage
< 1e-12). This is a simulator-level equivalence check, not a QPU claim.

## 3. Claims and evidence map

| Claim | Evidence |
|---|---|
| Full-data Q8 gain is a training-budget effect | P0 Native-continued, gate-zero, final gate values |
| Full-data "quantum residual" is not supported by capacity controls | P1 full linear/MLP |
| Cross-case gold dependence exists but stacking fails | Gate 0 exact NMI/stacking |
| Full 33k-parameter Q-Case is bounded at 250 cases | Step A-3, Step B-1 v24 |
| QW-Lite is a real low-data head, not a clamp artifact | Full 2x3 factorial |
| QW-Lite beats 1-param and 5-scalar classical diffusion | Classical controls |
| QW-Lite's quantum mixer is active | Seed-17 parameter probe |
| QW-Lite is exactly a single-excitation XY walk | PennyLane equivalence test |
| 10-seed robustness, statistical significance, OOD transfer | Pending: PID 23938 + matched 10-seed + LOWO |

## 4. Pending confirmation and analysis

- 10 seeds (17,29,43,59,71,89,101,127,149,173), 25% and 10% low data, four arms
  (Native, Native+clamped, Classical-Diff, QW-Lite), plus the separate
  5-scalar matched Classical-Diff 10-seed arm.
- Case-level paired bootstrap with 10,000 resamples; 95% CIs; per-seed win
  counts; seed SD; worst-seed; Holm-Bonferroni adjusted p-values.
- 4-fold leave-one-workflow-out (LOWO): hold out one workflow for a new OOD
  test; train from 25% of the other three workflows; 3-5 seeds.
- The old 400-case test set is not used.

## 5. Reviewer objections to pre-empt

1. **"QW-Lite has five scalars, not one."** Correct. The mixing strength is one
   effective scalar (`t * alpha`), but the head also has three `log_tau`
   calibration scalars. The 5-scalar matched classical control is the fair
   baseline. The paper should report both 1-param and 5-scalar classical arms.
2. **"Classical eps did not learn."** The 1-param `eps` stays near 0.05 while
   QW `t` learns 0.203. The matched control also stays near initialization.
   A reviewer may ask for an eps strength sweep; report this as a limitation
   and, if possible, add a fixed-eps sweep before submission.
3. **"No entanglement / no phase."** NoEnt removes cross-question entanglement
   but retains single-question complex amplitudes. The paper should not claim
   entangled quantum advantage or exponential speedup; it claims a low-data
   amplitude-space regularizer.
4. **"Only low-data."** The paper explicitly says the positive finding is
   restricted to the low-data System-1 regime; full data shows no quantum
   advantage.
5. **"Consumed old test."** The new confirmation uses only dev and the new
   held-out-workflow LOWO tests; the old 400-case test is not used.
6. **"Calibration."** Raw ECE is worse for original NoEnt; the paper should
   separate accuracy/CaseEx/AURC from calibration and report both raw and
   calibrated numbers.

## 6. Suggested figure/table plan

- Figure 1: two-act schematic (full-data audit -> low-data positive).
- Table 1: P0/P1 budget, gate, and capacity audit.
- Table 2: Gate 0 cross-question dependence and stacking boundary.
- Table 3: full 2x3 factorial (Act II).
- Table 4: 1-param and 5-scalar classical diffusion controls.
- Figure 2: amplitude-space O(t^2) vs probability-space O(eps) smoothing sketch.
- Table 5: 10-seed 25%/10% confirmation with bootstrap CIs and Holm p-values (pending).
- Table 6: 4-fold LOWO (pending).
- Appendix: PennyLane equivalence, case-bootstrap, parameter trajectories,
  per-seed seeds/SDs.

## 7. Provisional abstract direction

> We first audit an apparent full-data quantum-residual gain and show that it is
> reproduced by training budget and classical capacity controls. We then isolate
> a genuinely different low-data regime: a minimal amplitude-space quantum-walk
> head with five active scalars outperforms both the Native model and
> capacity-matched classical Markov diffusion under 25% and 10% data. We
> position the result as a structured amplitude-space regularizer, not as
> evidence for entanglement or computational speedup.

Final abstract numbers should be filled only after the 10-seed confirmation and
LOWO complete.
