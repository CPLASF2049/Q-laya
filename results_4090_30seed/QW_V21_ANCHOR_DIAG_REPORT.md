# QW-v2.1 anchor-mu / phase-suppression diagnostic

Date: 2026-12-22. Seed17, 8 epochs, 25% 250-case split, QW-v2.1-NoZ only,
`t_max=0.20`, 1-epoch warmup. Anchor `mu` sweep plus a frozen-feature 8-epoch
head control.

## 1. Anchor mu sweep (seed17)

| Arm | Epoch | Macro | Raw NLL | CaseEx | CaseAURC | HardECE | std(phi) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 4 | **0.792061** | 0.897393 | 0.25 | 0.567234 | 0.045863 | - |
| mu=0.00 | 4 | 0.789442 | **0.888874** | 0.25 | **0.545291** | **0.029895** | 0.02002 |
| mu=0.05 | 4 | 0.775626 | 0.894027 | 0.22 | 0.587365 | 0.065716 | 0.01739 |
| mu=0.10 | 4 | 0.776958 | 0.891465 | 0.22 | 0.574454 | 0.049414 | 0.02087 |
| mu=0.25 | 4 | 0.778196 | 0.891641 | 0.23 | 0.609523 | 0.052700 | 0.02177 |
| Native | 6 | **0.799885** | 0.874321 | 0.30 | 0.519346 | 0.047379 | - |
| mu=0.00 | 6 | 0.784433 | **0.867125** | 0.31 | **0.468326** | 0.045455 | 0.02012 |
| mu=0.05 | 6 | 0.788363 | 0.870852 | 0.32 | 0.478435 | 0.063969 | 0.01878 |
| mu=0.10 | 6 | 0.792409 | 0.882538 | 0.33 | 0.509443 | 0.072678 | 0.02257 |
| mu=0.25 | 6 | 0.790511 | 0.875299 | 0.32 | 0.525229 | 0.060100 | 0.02139 |
| Native | 8 | 0.785925 | 0.880552 | 0.27 | 0.526362 | **0.037171** | - |
| mu=0.00 | 8 | 0.768440 | **0.869677** | **0.36** | **0.375934** | 0.059248 | 0.01899 |
| mu=0.05 | 8 | 0.782019 | 0.870784 | 0.33 | 0.457253 | 0.065181 | 0.01865 |
| mu=0.10 | 8 | **0.786755** | 0.872323 | 0.29 | 0.521297 | 0.046160 | 0.02212 |
| mu=0.25 | 8 | 0.772669 | 0.880492 | 0.27 | 0.548128 | 0.054900 | 0.02124 |

### Findings

1. **The anchor is not what suppresses `std(phi)`.** Across mu = 0, 0.05, 0.1,
   0.25, `std(phi)` stays at 0.017-0.023 at all epochs. Removing the anchor
   entirely does not recover the phase.
2. **The frozen 8-epoch head control gives `std(phi) = 0.30605`** (same NoZ
   architecture, same Epoch-4 frozen features, 8 epochs). The end-to-end
   8-epoch value is 0.019-0.022. So the phase head can learn quickly on fixed
   features; **shared end-to-end training suppresses it**.
3. **mu=0.25 is too strong for performance**, but lowering it does not rescue
   the phase:
   - mu=0.00 is the best Epoch-4 Macro (0.789442), NLL (0.888874), CaseAURC
     (0.545291) and HardECE (0.029895).
   - mu=0.10 is the best Epoch-8 Macro (0.786755), slightly above Native
     (0.785925); NLL/CaseEx/CaseAURC also better, HardECE worse.
   - mu=0.25 hurts the head at E4 and E8.
4. The end-to-end gains at low mu come from the linear `t` / residual path, not
   from the chiral phase: `std(phi)` is still ~0.02 and
   `score_chiral_slope`/`beta_sem` remain small.

## 2. Frozen 8-epoch NoZ control (seed17 / Epoch-4 features)

| Arm | Macro | Raw NLL | CaseEx | CaseAURC | HardECE | std(phi) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Native | 0.792061 | 0.897393 | 0.25 | 0.567234 | 0.045863 | - |
| Frozen NoZ (8 ep) | 0.791406 | 0.890354 | 0.24 | 0.578727 | 0.046353 | **0.30605** |
| Frozen NoZ (60 ep, earlier) | 0.791941 | 0.889663 | 0.23 | 0.580377 | 0.045140 | 0.40730 |

The frozen head matches the end-to-end Macro closely while carrying a ~15-20x
larger `std(phi)`. The phase is not the source of the end-to-end gain.

## 3. Classical-3078 baseline re-evaluation

At the Step 3 mu=0.25 protocol, the classical head's E6/E8 mean gain is
seed29-only:

- E8 Macro: seed17 0.784536 vs Native 0.785925; seed29 0.734587 vs 0.666063;
  seed43 0.757486 vs 0.778512.
- E8 mean Macro 0.758870 vs Native 0.743500, entirely from seed29.
- It fails the "cannot rely only on seed29" criterion, just as QW does.

## 4. Verdict

- **Anchor suppression of phase is ruled out.** The shared end-to-end training
  suppresses `std(phi)` by 15-20x; the phase head works fine on frozen features.
- **Lowering mu helps the head's performance**, but does not activate the
  phase. The low-mu QW gains are from t/residual; the intended quantum phase
  still does not contribute.
- **The classical baseline is seed29-only** at its current mu=0.25 protocol.
- Step 3 remains **No-Go**; 10-seed confirmation and LOWO should not start.
- If the quantum route is to be revived, the next experiment must target the
  shared-training suppression directly (e.g. freeze/low-lr backbone, separate
  phase-head schedule, or a phase-only loss regularizer), not merely lower mu.
