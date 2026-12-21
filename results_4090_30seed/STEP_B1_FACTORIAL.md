# Step B-1 full 2x3 factorial and classical topology controls

Date: 2026-12-21. 25% low-data split (250 cases), 3 seeds (17/29/43), 8 epochs,
from Base Laya (Epoch 0), no old 400-case test.

> **2026-12-21 22:20 update — both the 3-seed and 10-seed 25% numbers are
> invalid for a strict comparison.** The script had no per-arm RNG reset and no
> deterministic CUDA mode. The 10-seed 25% numbers in Section 6 were produced
> under that polluted protocol; do not use them as final evidence. The bug and
> the fixed deterministic protocol are documented in `BUG_REPRO_RNG.md`. Clean
> seed-17 (8 epochs): Native 0.7597 vs QW-Lite 0.7226; one seed only. A clean
> 10-seed confirmation is pending. The clean fixed-protocol seed-17 result is
> Native 0.7859 vs QW-Lite 0.7320 (-5.39pp); the QW-v2 Stage 1 four-arm 3-seed
> clean run (Native / old QW-Lite / QW-v2 NoPhase / QW-v2 Full) is now running
> under `docs/qw_v2.md`.

> **2026-12-21 19:30 update: the 10-seed 25% confirmation reverses the 3-seed
> Fork A.** QW-Lite's 10-seed mean is 0.7226, below Native 0.7442 and
> Classical-Diff 0.7428; QW-Lite loses by 2.16pp vs Native and 2.03pp vs
> Classical-Diff (Holm p=0.003 for both). The 3-seed 0.7797 was not reproduced.
> The working paper direction is Fork B, provisionally pending a same-seed
> reproducibility check; the 10% and matched runs are still running and have not
> been stopped. See Section 6.

## 1. Complete 2x3 factorial (same-loss comparisons)

| Training loss | Native Macro / Raw NLL | QW-Lite (NoEnt) Macro / Raw NLL | Same-loss QW-Lite - Native |
|---|---:|---:|---:|
| Pure RLCD | 0.7526 / 0.8783 | 0.7586 / 0.8947 | **+0.60pp** (NLL +0.0164) |
| RLCD + 0.75 exact softCE | 0.7379 / 0.9056 | 0.7696 / 0.8829 | **+3.17pp** (NLL -0.0227) |
| RLCD + 0.15 clamped joint | 0.7648 / 0.8791 | **0.7797 / 0.8735** | **+1.49pp** (NLL -0.0056) |

All same-loss arms use the same 250 cases, seeds, epochs, and dev set. The
earlier 2x2 in `STEP_B1_CLAMPCHECK.md` that compared pure-RLCD Native against
exact-softCE QW-Lite was wrong and has been corrected.

Same-loss loss effects on Macro:

- Native: exact softCE **-1.47pp**, clamped joint **+1.22pp**.
- QW-Lite: exact softCE **+1.10pp**, clamped joint **+2.11pp**.

Per-seed QW-Lite vs Native Macro:

- Pure RLCD: Native .7538/.7498/.7543; QW-Lite .7748/.7356/.7653.
- Exact softCE: Native .6727/.7695/.7714; QW-Lite .7579/.7768/.7740.
- Clamped joint: Native .7840/.7596/.7510; QW-Lite .7813/.7902/.7677.

The exact-softCE +3.17pp mean gap is partly a Native seed-17 collapse
(0.6727); QW-Lite stays in a much narrower band. Under the original clamped
joint loss, QW-Lite still beats Native on all three seeds (mean +1.49pp), while
the architecture advantage is larger than under pure RLCD (+0.60pp) by
+0.89pp. The genuine pattern is therefore **QW-Lite architecture x added
supervision**, not a pure clamp artifact.

## 2. Requested 1-parameter classical Markov diffusion control

The requested control uses the same graph topology (score chain; choice/noul
complete graph), the same data/seeds/epochs/losses, and a single nonnegative
scalar `eps`. We initialized raw so that the effective initial diffusion rate
is 0.05 (`softplus(eps)=0.05`), matching QW-Lite's `init_t=0.05`.
The literal user snippet (`raw=0.05`) gives effective `softplus(0.05)=0.724`;
that literal-init check is reported in Section 4.

| Arm | Macro | Raw NLL | Raw ECE | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|---:|
| QW-Lite + joint | **0.7797** | **0.8735** | 0.1018 | **0.3033** | **0.4934** |
| Classical-Diff 1-param + joint | 0.7488 | 0.8916 | 0.0809 | 0.2433 | 0.5949 |
| QW-Lite + exact softCE | **0.7696** | **0.8829** | 0.0967 | **0.2900** | **0.4960** |
| Classical-Diff 1-param + exact softCE | 0.7308 | 0.9135 | 0.0708 | 0.2667 | 0.5147 |

QW-Lite beats the 1-parameter classical diffusion by **+3.09pp Macro** under
joint loss and **+3.87pp Macro** under exact softCE. NLL, CaseEx, and CaseAURC
also all favor QW-Lite under joint loss. The learned classical `eps_eff` stayed
near the initial 0.05 (0.0490/0.0520/0.0524 across the three seeds for the joint
arm), while a QW-Lite probe learned `t_param=0.2032` from 0.05.

## 3. Capacity-matched classical control and parameter diagnostics

The current QW-Lite NoEnt head is **not literally one trainable scalar**: it has
`t_param`, `alpha_topo`, and three `log_tau` scalars (5 total). `t*alpha` is one
effective mixing strength, but `log_tau` is trainable and affects training.
The requested 1-parameter classical control is therefore not capacity-matched.
We added a classical control with `eps`, `topo_scale`, and three `log_tau`
(5 trainable scalars), initialized to effective eps 0.05, scale 1.0, tau 1.0.

| Arm | Macro | Raw NLL | Raw ECE | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|---:|
| QW-Lite + joint | **0.7797** | **0.8735** | 0.1018 | **0.3033** | **0.4934** |
| Classical-Diff matched + joint | 0.7608 | 0.8970 | 0.0944 | 0.2767 | 0.5343 |

The matched classical control still trails QW-Lite by **1.90pp Macro**; NLL
(+0.0235 worse), CaseEx (-2.67pp), and CaseAURC (+0.0409 worse) all also lose.
Its learned scalars stayed near initialization: effective diffusion rate
0.0520/0.0578/0.0527, `topo_scale_eff` 1.015/1.059/1.021, and `log_tau` within
[-0.069, 0.082]. The extra scalars do not close the gap.

The QW-Lite probe (`qcase_noent`, seed 17) learned:
`t_param=0.20316`, `alpha_topo=1.13744`, `log_tau=[-0.0690,-0.0454,0.0688]`,
with Macro 0.7776, NLL 0.8724, CaseEx 0.32, CaseAURC 0.4865. Thus the quantum
mixer strength is active, not stuck at initialization.

**Important correction to the premise:** QW-Lite NoEnt removes cross-question
entanglement/energy, but it is **not phase-free**: each question still evolves
under a complex single-question unitary. The classical Markov diffusion control
replaces this coherent amplitude evolution with real probability diffusion,
which is exactly the relevant contrast.

## 4. Literal `softplus` initialization sanity check

The user-supplied snippet sets `raw eps=0.05` and then applies `softplus`, so its
effective initial diffusion rate is 0.724, not 0.05. Because that conflicts with
the stated "initial 0.05", the primary control above uses inverse-softplus
initialization. A literal-init one-seed check (seed 17, joint loss) was stopped
after seed 17 because it was clearly noncompetitive: Macro 0.7110, Raw NLL
0.9558, CaseEx 0.22, CaseAURC 0.5466. The aligned control at the same seed was
0.7645 and QW-Lite was 0.7813. This does not change the fork decision.

## 5. 3-seed hard fork decision (provisional; superseded by Section 6)

**Fork A by the pre-declared rule.** QW-Lite clearly beats both the requested
1-parameter classical diffusion and the capacity-matched classical control;
the Macro gaps are 3.09pp and 1.90pp (both >0.8pp), and NLL / CaseEx / CaseAURC
all favor QW-Lite.

The 10-seed confirmation run has been started. The currently running chain uses
the requested **1-parameter** `Classical-Diff` arm (arms: Native,
Native+clamped, Classical-Diff, QW-Lite; per-case files for bootstrap CIs):

- Remote PID: `23938` (25% stage; chained to 10% stage by PID `23937`)
- Logs: `/root/step_b1_confirm_250.log`, `/root/step_b1_confirm_100.log`
- Output: `/root/autodl-tmp/QML-laya/results/step_b1_confirm/`
- ETA: roughly 5-6 hours total on the 4090
- Seeds: 17,29,43,59,71,89,101,127,149,173

A separate **5-parameter capacity-matched** `Classical-Diff` 10-seed arm is
queued to start automatically after PID `23937` finishes (queue PID `24642`):

- Logs: `/root/step_b1_confirm_matched_250.log`, `/root/step_b1_confirm_matched_100.log`
- Output: `/root/autodl-tmp/QML-laya/results/step_b1_confirm_matched/`
- ETA: roughly 2 hours after the 1-param chain finishes

The PennyLane equivalence test passes on the remote CPU
(`max_err=7.456e-13`; see `test_qwlite_pennylane.log`). The 4-fold LOWO execution
script is written and dry-run verified (`scripts/step_b1_lowo.py`); the 10,000-
resample paired bootstrap/Holm script is also written
(`scripts/step_b1_confirm_bootstrap.py`). LOWO training has not started yet.

## 6. 10-seed 25% confirmation update (2026-12-21 19:30) — INVALIDATED

**22:20 update:** this entire section was produced by the RNG-polluted,
non-deterministic script. The fork verdict below is therefore not valid; see
`BUG_REPRO_RNG.md`. The clean seed-17 result is negative
(Native 0.7597, QW-Lite 0.7226), but a clean 10-seed rerun is required.

The first 10-seed arm (25% / 250 cases, 100 dev cases, 10,000 case-level paired
bootstrap draws) has completed. All four requested arms are in; the separate
5-scalar matched arm is still queued.

| Arm (10 seeds) | Macro (95% CI) | Raw NLL | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|
| Native | **0.7442** (0.6979, 0.7886) | **0.9058** | **0.2800** | **0.5297** |
| Native + clamped joint | 0.7402 (0.6930, 0.7840) | 0.9053 | 0.2510 | 0.5597 |
| Classical-Diff 1-param | 0.7428 (0.6967, 0.7858) | 0.9062 | 0.2580 | 0.5606 |
| QW-Lite (NoEnt) | 0.7226 (0.6740, 0.7687) | 0.9153 | 0.2490 | 0.5553 |

Paired QW-Lite differences (QW - baseline):

- vs Native: Macro **-2.16pp** (95% CI -3.36 to -1.05; wins 3/10; Holm
  p=0.003); NLL +0.0095 (Holm p=0.062); CaseEx -3.10pp (Holm p=0.061);
  CaseAURC +0.0257 (Holm p=0.370).
- vs Classical-Diff 1-param: Macro **-2.03pp** (CI -3.16 to -0.95; wins 3/10;
  Holm p=0.003); NLL +0.0090 (Holm p=0.024); CaseEx -0.90pp (Holm p=1.0);
  CaseAURC -0.0053 (Holm p=1.0).
- vs Native+clamped: Macro **-1.76pp** (Holm p=0.061); NLL +0.0100
  (Holm p=0.082); CaseEx -0.20pp (Holm p=1.0); CaseAURC -0.0043
  (Holm p=1.0).

QW-Lite's seed SD is 5.08pp on Macro (worst seed 59: 0.6053), versus Native SD
3.28pp and Classical-Diff SD 4.01pp. The 3-seed QW-Lite mean 0.7797 was a
high-variance draw; the 10-seed result is negative and less stable.
The QW-Lite mixer is active in all 10 seeds (`t_param` 0.150-0.211,
`alpha_topo` 1.085-1.151), so the negative result is not a dead-parameter
artifact.

Same-seed comparison against the earlier 3-seed run (the 250-case subset is
identical; the 10-seed logs show the same 63/63/62/62 workflow counts and no
per-seed resampling):

| seed | Native Macro 3s / 10s | Native Raw NLL 3s / 10s | QW-Lite Macro 3s / 10s | QW-Lite Raw NLL 3s / 10s |
|---:|---:|---:|---:|---:|
| 17 | 0.7538 / 0.7752 | 0.8787 / 0.8742 | 0.7813 / 0.7610 | 0.8767 / 0.8766 |
| 29 | 0.7498 / 0.7432 | 0.8850 / 0.9063 | 0.7902 / 0.7557 | 0.8743 / 0.8880 |
| 43 | 0.7543 / 0.7565 | 0.8711 / 0.8706 | 0.7677 / 0.7484 | 0.8695 / 0.8785 |

The 3-seed QW-Lite mean 0.7797 becomes 0.7550 on the same three seeds in the
10-seed protocol, while the 10-seed QW-Lite all-seed mean is 0.7226. The
10-seed Native Raw NLL mean 0.9058 is driven by the additional harder seeds
(the same-seed 17/29/43 mean is 0.8837 vs 0.8783), so that headline jump is not
a configuration signal.

**Provisional Fork verdict update:** 25% 10-seed triggers **Fork B**. The low-data
"QW-Lite positive" is not confirmed; it is not merely that a classical topology
control catches up, but that QW-Lite is below both Native and 1-param
Classical-Diff on Macro and NLL. The 10% and matched runs remain active for
completeness; they should not be used to resurrect a positive claim without a
new, pre-specified analysis.

**Reproducibility caveat (19:40):** the same-seed 17/29/43 values are not
identical to the 3-seed run even though the 250-case subset is identical (same
selection code/seed; both logs show 63/63/62/62). Native is the first arm in
both runs, yet its seed-17 epoch-1 loss differs (0.90625 vs 0.90311); this is
consistent with run-to-run non-determinism (dropout/GPU) rather than a training
config change. The QW-Lite arm is fourth in both runs but preceded by different
arms, so its global RNG/dropout state is different: the 3-seed QW-Lite and
10-seed QW-Lite are not the same random draw. No training-config bug was found
(same subset, base model, loss, epochs; no Native parameter name matches the
new `eps`/`topo_scale` special groups). A two-run Native-seed-17 reproducibility
check is recommended before finalizing; the 10% and matched runs are still
active.

## Caveats

- Only 3 seeds / 100 dev cases in this report; no significance claim.
- The classical `eps` is hard to tune in this protocol (stays near 0.05), while
  QW-Lite's `t` learned 0.203. A reviewer may still ask for an eps strength
  sweep or a direct comparison at matched learned mixing strength.
- QW-Lite has 5 trainable scalars, not 1. The "1-parameter" description applies
  only to the effective mixing strength, not the full head.
- The 10-seed run will log QW-Lite's `t`, `alpha_topo`, and `log_tau` for all
  seeds; those logs will show whether the mixer stays active.

Artifacts:
- `step_b1_factorial.json` (9 arms, means + per-seed)
- `step_b1_classicaldiff.json`, `step_b1_classicaldiff.log`
- `step_b1_classicalmatched.json`, `step_b1_classicalmatched.log`
- `step_b1_qwprobe.json`, `step_b1_qwprobe.log`
- `step_b1_classicalraw_seed17.log` (partial literal-init check)
- `step_b1_confirm_250.json`, `step_b1_confirm_250.log` (10-seed 25% raw)
- `bootstrap_n250.json`, `bootstrap_n250.csv` (10k paired bootstrap)
- Repro: `scripts/step_b1_case.py --classicaldiff|--classicalmatched|--classicalraw|--qwprobe|--confirm`
