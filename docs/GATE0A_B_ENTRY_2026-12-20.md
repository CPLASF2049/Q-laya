# Gate 0a-B / PE-QSet entry (prepared while Gate 0c runs)

## Scope
- `src/gate0a_b_train.py` is a working, CPU-smoke-tested **set-level training entry** for
  `PEQSetResidualHead` and the matched classical controls:
  - `deepsets` (dual-feature DeepSets with masked pooling),
  - `setmlp` (option-wise centered MLP, Set-LogitNorm-style control).
- It builds decisions/options from the frozen trunk-feature cache and uses the
  `(case_id, question_id)` group-index sidecar for identity/export.
- `src/gate1_screen.py` is the **paired case-bootstrap screening entry** for
  Gate 0a-B / Gate 1 candidate OOF files.
- Per the plan, Stage-B integration is deliberately not written here.

## Open wire: delta feature
`PEQSetResidualHead` consumes dual option features `[s_nat, delta]` (plus 2 context
qubits). Gate 0b/0c do not finalize the shared-projection definition of `delta`, so
the trainer accepts:
- `--delta-mode zero` for interface smoke tests;
- `--delta-mode field --delta-file <path>` where the file contains a
  `peqset_delta` tensor of shape `[N_decisions, K]` (or the tensor directly).

The data builder, 5-fold case-level split, per-qtype base temperature, residual
training, fold-train recalibration temperature and OOF export are implemented.
Only the final frozen-projection `delta` provider needs to be wired before the
real Gate 1 run.

## Training entry
```
python src/gate0a_b_train.py --head peqset --seeds 17,29,43,59,71,89,101,127,149,173 \
  --folds 0,1,2,3,4 --delta-mode field --delta-file <delta.pt> --device cpu
```
Writes `results/gate0a_b/<head>/seed<seed>/fold<fold>/oof.npz` containing
`decision_index, raw, cal, base, delta, target, mask, qtype, case_id,
question_id, Tbase, Tcal`.

## Screening entry
```
python src/gate1_screen.py --root results/gate0a_b --candidate peqset \
  --baseline deepsets --variant cal --boot 2000
```
It recomputes metrics from OOF, forms paired case-bootstrap 95% CIs, and applies
the preregistered Go check: at least one primary metric with improvement CI
lower > 0 and all common seeds in the same direction (10 seeds required).

## Smoke checks already done
- `PEQSetResidualHead`: permutation equivariance, padding decoupling, all-parameter
  gradients, and `marker_mask` interface tests all pass.
- `gate0a_b_train.py`: one-fold CPU smoke for `peqset`, `deepsets`, `setmlp`.
- `gate1_screen.py`: exercised on 10-seed Gate 0b OOF as a stand-in; paired
  bootstrap and Go-check paths execute.
