# Q-Case Gate 0, executed exactly with docs/q_case.md Appendix A

Date: 2026-12-21. No training, no new circuit, and no use of the consumed
400-case test split. This report replaces the earlier *adapted* probe; the
adapted implementation and its extra diagnostics are retained separately as
`GATE0_ADAPTED_REPORT.md` and `gate0_adapted/` for audit only.

Command used:

```bash
python src/gate0_qcase_probe.py \
  --train-jsonl data/typed_decisions_jsonl/train.jsonl \
  --dev-jsonl data/typed_decisions_jsonl/dev.jsonl \
  --calib-jsonl data/typed_decisions_jsonl/calib.jsonl \
  --records-glob "results/stage_b_native_continued/native_continued/seed_*/records.pt"
```

The script source is exactly the Appendix A code block (extracted verbatim into
`src/gate0_qcase_probe.py`). It uses LBFGS, per-workflow 5-fold splits by
`rank % 5`, a 20% hold-out for L2 selection, and raw (T=1) logits/NLL.

## Verdict

**Go: NO.** The NMI condition is satisfied, but none of the three stacking
thresholds is met. Q-Case is not promoted to Gate 1; no quantum circuit is
developed.

## 1. Training-gold NMI (1,000 cases, 4 workflows)

Appendix A reports per-workflow pair NMI (pairs >=0.05 printed):

| Workflow | mean NMI | max NMI | max pair |
|---|---:|---:|---|
| agent_trace_observability | 0.3532 | **0.5419** | action <-> needs_review |
| customer_service | 0.1138 | **0.4406** | action <-> needs_human |
| invoice_processing | 0.1719 | **0.5219** | discrepancy_severity <-> matches_order |
| security_incidents | 0.2636 | **0.5303** | credential_compromise <-> true_positive |

Max workflow NMI is **0.5419**, and there are many pairs above 0.10, so the
Appendix A NMI condition ("显著非零，如存在 > 0.10 的题对") is satisfied.

## 2. Native-continued and stacking (30 seeds, dev+calib = 200 cases)

- Base Case Exact Match: **0.3873**
- Independent expectation (product of per-question accuracies): **0.3102**
- Stacking - Base OverallAcc: **-0.040pp** (SD 0.433pp)
- Stacking - Base Case Exact Match: **+0.650pp** (SD 1.699pp)
- Stacking - Base Mean NLL: **+0.00128** (SD 0.00113)

Against the Appendix A Go thresholds:

| Go criterion | Observed | Threshold | Pass? |
|---|---:|---:|---|
| NMI exists >0.10 | max 0.5419 | >0.10 | yes |
| OverallAcc / MacroPrimary | -0.040pp | >= +0.4pp | no |
| Case Exact Match | +0.650pp | >= +1.0pp | no |
| Mean NLL | +0.00128 | <= -0.005 | no |

**No stacking threshold passes.**

Literal No-Go note: the plan says No-Go if stacking gain < +0.1pp *and* Case
Exact Match shows no improvement. OverallAcc is below +0.1pp, but Case Exact
does improve by +0.650pp. Thus the literal No-Go conjunction is not exactly
true. Still, +0.650pp is below the +1.0pp Go threshold, NLL worsens, and there is
no Go. I treat this as no promotion to Gate 1, not as a new circuit mandate.

## Consequence

Cross-case gold dependence is real, and Native-continued already shows
above-independence Case Exact Match (0.3873 vs 0.3102). The exact Appendix A
post-hoc linear stack gives no usable OverallAcc or NLL gain and a sub-threshold
Case Exact gain. Per the gate rule: **stop Q-Case circuit development and pivot
to the empirical/boundary ACL paper** using the existing 30-seed P0/P1, Q8
defect diagnosis and QW-Laya saturation/calibration assets.

## Files

- `src/gate0_qcase_probe.py` - Appendix A code, verbatim
- `results_4090_30seed/gate0_exact/gate0_qcase_probe.log` - full run log
- `GATE0_ADAPTED_REPORT.md`, `gate0_adapted/` - earlier adapted probe, not the
  canonical Appendix A result
