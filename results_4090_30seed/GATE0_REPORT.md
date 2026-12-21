# Q-Case Gate 0: zero-retraining cross-case signal probe

Date: 2026-12-21. No model was trained, no circuit was written, and the
consumed 400-case test split was not touched. All numbers below are from
existing artifacts: 1,000 training gold cases for NMI/conditional accuracy,
and Native-continued dev+calib records from 30 seeds (200 cases / 1,000
decisions per seed) for error correlation, native metrics, and stacking.

## Verdict

**Go: NO.** None of the three Go thresholds is met. Q-Case is therefore not
promoted to Gate 1, and no new quantum circuit is developed.

There is a literal bookkeeping nuance: the plan's No-Go sentence says
"stacking gain < +0.1pp **and** Case Exact Match no improvement." Our Macro
gain is negative (-0.22pp) but Case Exact Match moves +0.18pp, so the literal
No-Go conjunction is not exactly true. That +0.18pp is an order of magnitude
below the +1.0pp Go threshold, and NLL worsens (+0.0004); it is not a Gate 1
pass. I treat it as a stop for the Q-Case post-hoc-head route, not as a reason
to develop the circuit.

## 1. Training gold cross-case structure (1,000 cases)

Question positions are fixed within each case. NMI was tested by permuting the
second label vector 1,000 times; p-values are Benjamini-Hochberg adjusted over
50 tests (10 pairs x 5 scopes).

- 44 / 50 tests are significant at BH < 0.05.
- Maximum NMI: **0.716** (overall, question 0 vs 1).
- Significant-by-scope counts: overall 10/10, agent_trace 10/10,
  customer_service 8/10, invoice_processing 6/10, security_incidents 10/10.

Conditional accuracy: multinomial logistic regression using the other four
gold labels (one-hot), 5-fold case-level CV, compared with the fold's majority
class:

- Mean conditional accuracy **0.733** vs majority **0.506**
- Mean gain **+22.7pp**

So it is not true that the 5 gold decisions are independent. There is a large,
real cross-case gold dependency.

## 2. Native-continued error clustering (30 seeds, dev+calib)

- Mean pairwise error correlation across the 5 questions: **0.094** (SD 0.022)
- Actual Case Exact Match: **0.387** (SD 0.044)
- Independence expectation, product of per-question accuracies: **0.310** (SD 0.042)

Native-continued is therefore not error-independent across questions; its
case-level exact rate is already **+7.7pp above** the product baseline. The
shared state and the 8-epoch continuation have absorbed a substantial part of
the cross-case structure.

## 3. Classical stacking ceiling (5-fold case-level CV, per workflow)

Protocol: 200 cases, 5 folds within each workflow; residual linear stack
``s_tilde_m = s_native_m + W_m concat(p_1,...,p_5)``, per question and per
workflow; L2 selected by inner 5-fold CV; per-qtype temperatures refit on the
training fold for both Native and the stack; shared 5-fold split across seeds.

30-seed means:

| Model | MacroPrimary | Overall acc | Case Exact | NLL |
|---|---:|---:|---:|---:|
| Native-continued, fold-calibrated | 0.8215 | 0.7923 | 0.3873 | 0.8337 |
| Residual linear stack | 0.8194 | 0.7916 | 0.3892 | 0.8341 |
| Difference | **-0.22pp** | **-0.07pp** | **+0.18pp** | **+0.0004** |

No Go threshold is reached: MacroPrimary needs +0.4pp, Case Exact needs
+1.0pp, and recalibrated NLL needs <= -0.005. All three fail.

## Interpretation

1. Cross-case gold signal is real and large (NMI up to 0.716; conditional
   accuracy gain +22.7pp).
2. Native-continued predictions already carry non-independent case structure
   (error correlation 0.094; case exact 7.7pp above independence).
3. The cheap classical post-processing route cannot exploit the remaining
   gold signal: linear stacking on the five predicted probability vectors
   does not improve MacroPrimary, overall accuracy or NLL; Case Exact moves
   only +0.18pp.
4. Therefore the specific Q-Case hypothesis — that a post-hoc 5-decision
   entangled head over these representations would add usable signal — is not
   supported. Per the pre-agreed gate rule, **stop Q-Case circuit development
   here** and pivot to the empirical/boundary ACL paper using the existing
   30-seed P0/P1, Q8 defect diagnosis and QW-Laya saturation assets.

A future direction would be joint case-level supervision during full
fine-tuning (the unrun Gate 1/2 territory), because the gold dependency is
real even though post-hoc stacking on current predictions is not enough. That
is a new training claim, not the Q-Case post-hoc head tested here.

## Artifacts

- `nmi.csv`
- `conditional_accuracy.csv`
- `error_correlation.csv`
- `stacking_seeds.csv`
- `gate0_summary.json`
- Script: `src/gate0_probe.py`
