# Gate 0b / Gate 0c initial full-OOF pilot (2026-12-20)

Remote RTX 4090, base zero-shot trunk features on `train + dev`
(1,100 cases / 5,500 decisions), 5-fold case-level OOF. These are **initial
full-OOF pilots**: low-data 10%/25%, paired case-bootstrap CIs, and the full
hyperparameter/inner-CV grids are not yet included, so they are not yet the
formal preregistered Gate 0b/0c decisions.

> Corrected 2026-12-20 after the CalibT mask fix and Nyström relative
> eigenvalue truncation. The previous Macro table and all continuous metrics
> were contaminated by the unmasked temperature fit (see
> `CALIBT_DIAG_2026-12-20.md`).

## Gate 0b: classical heads (calibrated)

| Model | MacroPrimary | overall accuracy |
|---|---:|---:|
| Native + T* | 0.2999 | 0.3622 |
| full_linear | 0.3728 | 0.4265 |
| full_mlp (1024→128→64→1) | 0.4243 | 0.4640 |
| RBF | 0.3698 | 0.4262 |
| DeepSets | 0.4518 | 0.4704 |

All listed classical heads clear the preregistered point-estimate directions
(ΔNLL < -0.005 or ΔMacroPrimary > +0.3pp) versus Native+T* in this pilot;
the formal paired-CI and low-data checks remain to be run.

## Gate 0c: PQK / classical kernel controls (calibrated MacroPrimary)

| r | PQK | PQK-noent | Linear(Phi_PQK) | RBF(raw_r) | RFF(raw_r) |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.3232 | 0.3513 | 0.3059 | 0.3643 | 0.3696 |
| 16 | 0.3453 | 0.3654 | 0.3186 | 0.3722 | 0.3834 |
| 32 | 0.3659 | 0.3813 | 0.3635 | 0.3702 | 0.3822 |
| 64 | 0.3686 | 0.3821 | 0.3930 | 0.3698 | 0.3856 |

In this fixed-hyperparameter pilot, PQK is below both PQK-noent and
RBF(raw_r) at every r; it does not cross the Gate 0c Go condition.
Hyperparameter grids (median heuristic × relative γ, L2, inner CV) and
low-data/OOD checks are still required before the formal stop decision.

Artifacts:

- `src/gate0b_ceiling.py`, `results/gate0b/gate0b_metrics.json`,
  `results/gate0b/gate0b_oof.jsonl.gz` (remote).
- `src/gate0c_pqk.py`, `results/gate0c/gate0c_metrics.json`,
  `results/gate0c/gate0c_oof.jsonl.gz` (remote).
