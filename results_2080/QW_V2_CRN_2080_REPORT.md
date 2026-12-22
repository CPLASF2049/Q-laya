# Clean-CRN QW-v2 recheck on 3x RTX 2080 Ti

Date: 2026-12-22. Primary comparison: 12 runs (9 QW-v2 NoPhase/Full/HighSNR x
seeds 17/29/43 plus 3 same-config Native runs), 8 epochs, 25% 250-case split,
`--deterministic`, CRN, E4/E6/E8. Post-hoc attribution (same date, later runs):
HighSNR-NoPhase (3 seeds), QW-v2 Score-Only (seed17), and Classical-Diff
(3 seeds), all on GPU1; see §6. Hardware: 3x RTX 2080 Ti (11GB), but the
post-hoc runs used GPU1 only while GPU0/GPU2 were occupied by other users.
Because 11GB cannot hold fp32 micro-batch 2, the primary QW-v2 arms, the
same-config Native control, the HighSNR-NoPhase ablation, the Score-Only
seed17, and the Classical-Diff control all used `--amp --grad-checkpoint` and
eval batch 1.

The primary baseline is now the 3-run **2080Ti same-config Native**. The locked
4090 fp32 Native (`0.785925 / 0.666063 / 0.778512`) is retained only as a
cross-hardware reference. The earlier 9-run report compared 2080Ti fp16 QW-v2
with 4090 fp32 Native; the three same-config 2080Ti Native runs close that
precision confound.

Post-hoc update: the HighSNR-NoPhase ablation, Score-Only seed17 and the
parameter-matched Classical-Diff control revise the attribution in §3 and the
verdict in §5. The chiral-phase claim remains No-Go; the old "low-anchor /
t-bounds alone" explanation is refuted; the HighSNR mean is phase-branch
dependent, and the matched Classical-Diff control does not reproduce it.

## 1. Primary Epoch 8 table (same-config 2080 Ti)

| Seed | Arm | Macro | Raw NLL | std(phi) | CaseAURC | choice_acc | score_qwk | noul_acc |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | Native (2080Ti same-config) | **0.762202** | **0.884353** | - | 0.540969 | 0.7600 | 0.7599 | 0.7667 |
| 17 | QW-v2 NoPhase | 0.749606 | 0.887341 | - | 0.536803 | 0.7467 | 0.7555 | 0.7467 |
| 17 | QW-v2 Full | 0.748818 | 0.888326 | 0.028809 | 0.567015 | 0.7533 | 0.7465 | 0.7467 |
| 17 | QW-v2 HighSNR | 0.758141 | 0.889858 | 0.004125 | 0.572293 | 0.7533 | 0.7544 | 0.7667 |
| 29 | Native (2080Ti same-config) | 0.756983 | 0.893798 | - | 0.551788 | 0.7667 | 0.7309 | 0.7733 |
| 29 | QW-v2 NoPhase | 0.762318 | 0.884529 | - | 0.550395 | 0.7733 | 0.7536 | 0.7600 |
| 29 | QW-v2 Full | 0.741373 | 0.892564 | 0.041253 | 0.539377 | 0.7533 | 0.7241 | 0.7467 |
| 29 | QW-v2 HighSNR | **0.767728** | 0.886050 | 0.005573 | 0.509449 | 0.7667 | 0.7632 | 0.7733 |
| 43 | Native (2080Ti same-config) | 0.752287 | 0.888265 | - | 0.563508 | 0.7600 | 0.7502 | 0.7467 |
| 43 | QW-v2 NoPhase | 0.752004 | 0.890169 | - | 0.543145 | 0.7533 | 0.7560 | 0.7467 |
| 43 | QW-v2 Full | 0.754008 | 0.881296 | 0.083542 | 0.579866 | 0.7533 | 0.7487 | 0.7600 |
| 43 | QW-v2 HighSNR | **0.759939** | 0.884643 | 0.001810 | 0.566739 | 0.7600 | 0.7665 | 0.7533 |

Bold = best Macro per seed. Same-config Native wins seed17; HighSNR wins
seed29 and seed43.

3-seed means at Epoch 8:

| Arm | Macro | Raw NLL | dMacro vs 2080Ti Native | choice_acc | score_qwk | noul_acc |
|---|---:|---:|---:|---:|---:|---:|
| Native (2080Ti same-config) | 0.757157 | 0.888805 | - | 0.7622 | 0.7470 | 0.7622 |
| QW-v2 NoPhase | 0.754643 | 0.887346 | -0.25pp | 0.7578 | 0.7550 | 0.7511 |
| QW-v2 Full | 0.748066 | 0.887395 | -0.91pp | 0.7533 | 0.7398 | 0.7511 |
| QW-v2 HighSNR | **0.761936** | **0.886850** | **+0.48pp** | 0.7600 | 0.7614 | 0.7644 |

Per-seed Macro delta vs same-config Native (pp):

| Seed | NoPhase | Full | HighSNR |
|---:|---:|---:|---:|
| 17 | -1.26 | -1.34 | **-0.41** |
| 29 | +0.53 | -1.56 | **+1.07** |
| 43 | -0.03 | +0.17 | **+0.77** |
| Mean | -0.25 | -0.91 | **+0.48** |

Epoch means (Macro) and HighSNR-minus-Native:

| Epoch | Native | NoPhase | Full | HighSNR | HighSNR - Native |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.750034 | 0.761009 | 0.744834 | 0.757765 | +0.77pp |
| 6 | 0.765148 | 0.763717 | 0.763434 | 0.761652 | -0.35pp |
| 8 | 0.757157 | 0.754643 | 0.748066 | 0.761936 | +0.48pp |

HighSNR's E8 advantage is not stable across epochs: it is +0.77pp at E4,
-0.35pp at E6, and +0.48pp at E8. E8 is the pre-registered final endpoint.

## 2. Same-config Native vs the locked 4090 reference

| Seed | 4090 Native Macro | 4090 Native Raw NLL | 2080Ti Native Macro | 2080Ti Native Raw NLL |
|---:|---:|---:|---:|---:|
| 17 | 0.785925 | 0.880552 | 0.762202 | 0.884353 |
| 29 | 0.666063 | 0.986822 | 0.756983 | 0.893798 |
| 43 | 0.778512 | 0.871335 | 0.752287 | 0.888265 |
| Mean | 0.743500 | 0.912903 | 0.757157 | 0.888805 |

The 4090 Native seed29 is the collapsed run (0.6661); the 2080Ti Native
seed29 does not collapse (0.7570). The 4090 Native 3-seed mean is 1.37pp below
the 2080Ti same-config Native mean. Consequently, HighSNR's apparent +1.84pp
advantage over the 4090 Native shrinks to +0.48pp against the same-config
Native. The earlier apparent win was a precision/seed-collapse confound.

## 3. Phase diagnostics at Epoch 8

`t_eff` is listed as `[choice, score, noul]`. All arms stay at `t_eff ~ 0.040`.

| Arm | Seed | t_eff | std(phi) | beta_sem | score_chiral_slope |
|---|---:|---|---:|---:|---:|
| Full | 17 | [0.0397, 0.0402, 0.0401] | 0.028809 | 0.002706 | 0.004706 |
| Full | 29 | [0.0398, 0.0403, 0.0402] | 0.041253 | 0.007828 | 0.003703 |
| Full | 43 | [0.0399, 0.0401, 0.0398] | 0.083542 | -0.009509 | 0.002179 |
| HighSNR | 17 | [0.0400, 0.0401, 0.0400] | 0.004125 | 0.004408 | 0.007329 |
| HighSNR | 29 | [0.0400, 0.0402, 0.0402] | 0.005573 | 0.002209 | 0.009902 |
| HighSNR | 43 | [0.0400, 0.0402, 0.0402] | 0.001810 | 0.000458 | 0.003216 |

- Full has an active phase (`std(phi)=0.0288-0.0835`) but its Macro is below
  Native and below NoPhase on two of three seeds; the active phase does not
  translate into Macro.
- HighSNR's `std(phi)=0.0018-0.0056` is below the collapsed 0.02 level. At
  E4/E6/E8 the ratio `std(phi) / score_chiral_slope` is 0.5627-0.5628 across
  all nine seed-epoch points (seed17: 0.562766 / 0.562705 / 0.562747; seed29:
  0.562795 / 0.562794 / 0.562793; seed43: 0.562824 / 0.562815 / 0.562820), so
  `std(phi)` is almost entirely the score-slope ramp and the `phase_head`
  contribution is negligible at those epochs. E2/E3 `std(phi)` was not logged
  (`dev_items=None` in the trace), so a transient early phase cannot be
  formally excluded, but E4-E8 and the phase-branch ablation (§6.1) point to
  the score slope/optimization branch, not a physical chiral phase.
- `score_chiral_slope` is not negligible: it reaches 0.00898 / 0.01111 /
  0.00309 at E4 and 0.00733 / 0.00990 / 0.00322 at E8 on seeds 17/29/43, with
  an E5 trace maximum of 0.01256 on seed29. It is the active part of the phase
  branch; the old "both beta_sem and score_chiral_slope are tiny, so neither
  is engaged" reading is wrong. `beta_sem` remains small (|beta| < 0.01).
- Removing the phase branch (HighSNR-NoPhase, §6.1) drops the 3-seed mean to
  0.756395, -0.554pp vs HighSNR and -0.076pp vs Native. The HighSNR +0.48pp
  is therefore not explained by the low anchor and HighSNR t bounds alone; it
  is phase-branch dependent. The removed branch contains both `phase_head`
  and `score_chiral_slope`; `z_norm` remains.

## 4. Doc §0.4 acceptance (HighSNR)

1. Healthy seed17 **and** seed43 Macro > same-config Native: **FAIL**.
   seed43 passes (+0.77pp), but seed17 is -0.41pp below Native.
2. At least 2/3 seeds > Native and the mean lead is not seed29-only:
   **partially met**. HighSNR wins seed29 (+1.07pp) and seed43 (+0.77pp), and
   both contribute to the +0.48pp mean. However, seed17 fails and +0.48pp is
   below the +0.6pp Stage-2 mean gate in §3.3.
3. Raw NLL not worse and no new collapse: **partially met**. The 3-seed mean
   NLL is slightly better than Native (0.886850 vs 0.888805), and there is no
   new collapse. But healthy seed17's NLL is worse (0.889858 vs 0.884353,
   +0.0055), while seed29 and seed43 are better.
4. Explainable phase/residual increment over same-CRN NoPhase: **FAIL**.
   HighSNR beats NoPhase on all three seeds, and the post-hoc ablation shows
   the phase branch is necessary for that gain. But `std(phi)=0.0018-0.0056`,
   the `phase_head` is effectively dead, and the active phase-branch component
   is the one-parameter `score_chiral_slope`; the intended chiral-phase
   mechanism is not established.
5. Report `t_eff`, `std(phi)`, `beta_sem`, `score_chiral_slope`, and the phase
   must be clearly above 0.02: HighSNR **FAIL** (0.0018-0.0056); Full passes
   numerically (0.0288-0.0835) but delivers no Macro gain.

Post-hoc note: the HighSNR-NoPhase ablation (§6.1) shows the HighSNR mean gain
is phase-branch-dependent rather than a pure low-anchor/t-bound effect; the
`phase_head` itself is negligible at E4-E8, leaving `score_chiral_slope` as the
active phase-branch parameter. The matched Classical-Diff control (§6.4) does
not reproduce the HighSNR mean. The pre-registered No-Go for the chiral-phase
claim remains; the "archive the whole route" language in the prior version is
revised in §5.

The original QW-v2 arms also fail to beat the same-config control:
NoPhase is -0.25pp and Full is -0.91pp on the 3-seed mean. NoPhase wins only
seed29; Full is below Native on two of three seeds and only +0.17pp on seed43.

## 5. Revised verdict (post-hoc attribution)

The pre-registered No-Go for the chiral-phase claim stands, but the post-hoc
runs change the attribution and the archive decision:

- Chiral phase: No-Go. HighSNR's `std(phi)` is 0.0018-0.0056, below the
  collapsed 0.02 threshold. At E4-E8 the ratio to `score_chiral_slope` is
  0.5627-0.5628 across nine seed-epoch points; the `phase_head` contribution
  is negligible and the phase is essentially the one-parameter score-slope
  ramp. The `phase_head` is initialized and included in the HighSNR optimizer
  groups (no code omission); its collapse is an optimization/AMP outcome. No
  physical chiral phase is established.
- Low-anchor / t-bounds alone: refuted. HighSNR-NoPhase (phase branch removed;
  same `mu=0.10`, t range, optimizer groups and 2-epoch warmup) gives an E8
  mean of 0.756395, -0.554pp vs HighSNR and -0.076pp vs Native. The +0.48pp
  mean is phase-branch dependent; the removed branch is `phase_head` +
  `score_chiral_slope`, while `z_norm` remains.
- Generic extra-parameter / AMP artifact: not supported by the matched
  Classical-Diff control. The classical head (3,078 parameters, gated residual
  plus classical 1D diffusion, `mu=0.10`, 2-epoch warmup) gives an E8 mean of
  0.752201, -0.496pp vs Native and -0.973pp vs HighSNR (per seed
  0.761658 / 0.750223 / 0.744721). Its `score_qwk` mean is 0.747714, only
  +0.07pp vs Native. The classical head is not structurally identical (no
  phase/semantic/score-slope channel), so this does not prove quantum
  specificity; it does show that the HighSNR mean is not reproduced by this
  matched classical baseline.
- Score-Only: only seed17 was run (0.755760, below Native; qwk 0.733948). It
  does not support the ordinal pivot on the available seed; seeds 29/43 were
  not run.
- Decision: do not expand to 10 seeds. Do not reopen the 4090 full-model
  fine-tune. The user-set Classical-Diff archive condition (a 0.757-0.762 mean
  or matching/exceeding HighSNR) was **not** met, so the 25% line is not
  archived by that criterion. The HighSNR +0.48pp mean remains a small,
  seed-fragile, phase-branch-dependent signal whose active component
  (`score_chiral_slope` vs optimization trajectory) is unresolved. The next
  step is a design choice, not an automatic 10-seed expansion: (a) a pure-fp32
  reproduction of HighSNR to separate AMP from the QW head, (b) finish
  Score-Only seeds 29/43, or (c) pivot to the three new habitats
  (frozen-encoder fp32 DT+QW, 20% label noise, pure ordinal benchmark). No new
  runs should start without that decision.

## 6. Post-hoc attribution (HighSNR-NoPhase, Score-Only, Classical-Diff)

All post-hoc runs used the same 2080Ti path (GPU1, AMP, grad-checkpoint, eval
batch 1, CRN, 2-epoch warmup) and the primary 3-seed split. They are not part
of the pre-registered 12-run primary comparison.

### 6.1 HighSNR-NoPhase ablation

Configuration: HighSNR with `use_phase=False`; this removes `phase_head` and
`score_chiral_slope`, keeps `z_norm`, `mu=0.10`, HighSNR t bounds
`t_max=[0.05, 0.08, 0.08]`, `t_min=0.02`, HighSNR optimizer groups
(`phase_lr=2e-3`, `beta_lr=2e-3`), and the 2-epoch warmup. The semantic graph
and the AMP/grad-checkpoint path are unchanged.

| Seed | Macro | Raw NLL | choice_acc | score_qwk | noul_acc |
|---:|---:|---:|---:|---:|---:|
| 17 | 0.748850 | 0.890267 | 0.7533 | 0.7466 | 0.7467 |
| 29 | 0.769625 | 0.892022 | 0.7600 | 0.7689 | 0.7800 |
| 43 | 0.750710 | 0.891400 | 0.7600 | 0.7521 | 0.7400 |
| mean | **0.756395** | **0.891230** | 0.7578 | 0.7559 | 0.7556 |

| Comparison | Mean Macro delta |
|---|---:|
| HighSNR-NoPhase - HighSNR | **-0.554pp** |
| HighSNR-NoPhase - Native | **-0.076pp** |
| HighSNR-NoPhase - NoPhase | **+0.175pp** |
| HighSNR - NoPhase | +0.729pp |

Per-seed delta vs HighSNR: seed17 -0.929pp, seed29 +0.190pp, seed43 -0.923pp.
Thus the HighSNR mean gain disappears when the phase branch is removed; the
low-anchor/t-bounds/optimizer combination alone recovers only +0.175pp over
NoPhase, not the +0.729pp HighSNR-over-NoPhase margin. The removed branch
contains both `phase_head` and `score_chiral_slope`; `z_norm` remains, so this
ablation does not by itself separate those two parameters.

### 6.2 Phase trajectory and the 0.5628 ratio

HighSNR `std(phi)` and `score_chiral_slope` at E4/E6/E8 (from `seed*.json`):

| Seed | std(phi) E4/E6/E8 | score_chiral_slope E4/E6/E8 | std(phi)/slope |
|---:|---|---|---|
| 17 | 0.00505 / 0.00443 / 0.00412 | 0.00898 / 0.00786 / 0.00733 | 0.562766 / 0.562705 / 0.562747 |
| 29 | 0.00626 / 0.00548 / 0.00557 | 0.01111 / 0.00974 / 0.00990 | 0.562795 / 0.562794 / 0.562793 |
| 43 | 0.00174 / 0.00151 / 0.00181 | 0.00309 / 0.00268 / 0.00322 | 0.562824 / 0.562815 / 0.562820 |

The ratio is constant to 0.00012 across all nine points. Since
`phi = phase_head(z) + is_score * tanh(slope) * 0.5 * k_pos`, a non-negligible
`phase_head` term would destroy the constant ratio; at E4-E8 `std(phi)` is
therefore almost entirely the score-slope ramp. The E2/E5 trace has
`std_phi=null` because `dev_items=None`; E2/E3 was not logged. The phase head
is otherwise properly initialized (`std=0.01`) and included in the HighSNR
optimizer groups. The E5 `score_chiral_slope` trace reaches 0.01256 on seed29.
The old "score slope is tiny / not engaged" reading is incorrect; the active
phase-branch component is the slope, not the phase head. The
`phase_head-only` vs `score_slope-only` separation was deliberately not run
(per the instruction not to spend GPU on it); the ratio and the phase-branch
ablation are the available evidence.

### 6.3 Score-Only (seed17 only)

Configuration: HighSNR with the phase head kept, `t_choice=t_noul=0`, and the
HighSNR score t range (`t_max=[0.0, 0.08, 0.0]`, `t_min=[0.0, 0.02, 0.0]`),
`mu=0.10`, 2-epoch warmup. This isolates the choice/noul mixing while keeping
the phase branch.

| Seed 17 | Macro | NLL | choice | qwk | noul |
|---|---:|---:|---:|---:|---:|
| Native | 0.762202 | 0.884353 | 0.7600 | 0.7599 | 0.7667 |
| HighSNR-NoPhase | 0.748850 | 0.890267 | 0.7533 | 0.7466 | 0.7467 |
| Score-Only | 0.755760 | 0.886822 | 0.7667 | 0.7339 | 0.7667 |
| HighSNR | 0.758141 | 0.889858 | 0.7533 | 0.7544 | 0.7667 |
| Classical-Diff | 0.761658 | 0.887035 | 0.7667 | 0.7516 | 0.7667 |

Only seed17 was run. It fixes the choice drop (choice 0.7667) but loses qwk
(0.7339), leaving Macro below Native. Seeds 29/43 were paused after the
Classical-Diff priority switch; this is not a 3-seed result.

### 6.4 Classical-Diff control

Configuration: `head = ClassicalMatchHead(d_model, single_linear=True)`,
3,078 parameters, gated residual plus classical 1D CTMC diffusion, `mu=0.10`,
2-epoch warmup, same CRN/anchor and AMP/grad-checkpoint path. The head uses
`eps_eff` of shape [B,M,1,1] and fixed chain/complete topologies (chain for
score, complete elsewhere). The matrix exponential is implemented as a
16-term Taylor series; a 12-term validation against `torch.linalg.matrix_exp`
on random generators gave max abs difference 3.6e-7. The classical head's
`p_diff` is cast to fp32 before clamp/log because the fp16 clamp/log path
produced NaN gradients with realistic masks. These are implementation details
of the control, not changes to the QW arms.

Per-seed E8:

| Seed | Macro | Raw NLL | choice_acc | score_qwk | noul_acc | eps_eff [choice,score,noul] | res_scale | gate_bias |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 17 | 0.761658 | 0.887035 | 0.7667 | 0.7516 | 0.7667 | [0.02532,0.07405,0.01975] | 0.06936 | -0.03242 |
| 29 | 0.750223 | 0.888120 | 0.7467 | 0.7440 | 0.7600 | [0.01750,0.09906,0.01370] | 0.06749 | -0.03164 |
| 43 | 0.744721 | 0.883180 | 0.7467 | 0.7475 | 0.7400 | [0.02204,0.08860,0.01899] | 0.06521 | -0.03718 |
| mean | **0.752201** | **0.886112** | 0.7533 | 0.7477 | 0.7556 | | | |

Compared with Native (E8 mean 0.757157): Classical-Diff Macro is -0.496pp,
choice/noul are below Native, qwk is +0.07pp (0.747714 vs 0.747027), and NLL
is slightly better (0.886112 vs 0.888805). Compared with HighSNR (0.761936):
Macro -0.973pp and qwk -1.365pp. The classical head's E4->E8 trajectory is
seed-dependent (seed17 0.704804->0.761658; seed29 0.743028->0.750223; seed43
0.751902->0.744721), so it is not a stable reproduction of the HighSNR mean.
The seed17 classical 0.761658 is above HighSNR seed17 0.758141 and within
0.06pp of Native seed17; seeds 29/43 are well below Native. The matched
classical control therefore does not support "any extra 3,078-parameter head
with AMP+mu=0.10 reproduces the HighSNR gain"; it leaves open whether the
difference is the QW head's score slope, semantic graph, or optimization path,
because the classical head has no phase/score-slope/semantic-graph channel.

### 6.5 Combined E8 means

| Arm | Macro | Raw NLL | dMacro vs Native | choice_acc | score_qwk | noul_acc |
|---|---:|---:|---:|---:|---:|---:|
| Native | 0.757157 | 0.888805 | - | 0.762222 | 0.747027 | 0.762222 |
| NoPhase | 0.754643 | 0.887346 | -0.25pp | 0.757778 | 0.755039 | 0.751111 |
| Full | 0.748066 | 0.887395 | -0.91pp | 0.753333 | 0.739755 | 0.751111 |
| HighSNR | **0.761936** | 0.886850 | **+0.48pp** | 0.760000 | **0.761362** | 0.764444 |
| HighSNR-NoPhase | 0.756395 | 0.891230 | -0.08pp | 0.757778 | 0.755852 | 0.755556 |
| Classical-Diff | 0.752201 | **0.886112** | -0.50pp | 0.753333 | 0.747714 | 0.755556 |
| Score-Only (seed17 only) | 0.755760 | 0.886822 | -0.64pp* | 0.766667 | 0.733948 | 0.766667 |

*Score-Only vs Native seed17 only, not a 3-seed mean.

The HighSNR phase branch adds +0.554pp over HighSNR-NoPhase; the remaining
HighSNR-NoPhase vs Native difference is -0.076pp (the low-anchor/t-range
recipe without the phase branch does not beat Native on the mean). The QW head
without the phase branch (HighSNR-NoPhase) still has a higher qwk mean
(0.755852) than Classical-Diff (0.747714) and Native (0.747027), so the QW
chain / semantic-graph / head parameterization contributes to qwk independently
of the phase branch; it does not, however, produce a Macro mean above Native.

### 6.6 Takeaways

1. The chiral-phase mechanism is not supported: `phase_head` is effectively
   inactive at E4-E8; `std(phi)` is the score-slope ramp. The phase branch is
   necessary for the HighSNR mean, but the active parameter is
   `score_chiral_slope`, not a physical phase head.
2. The low-anchor/t-bounds explanation is refuted by HighSNR-NoPhase.
3. The matched Classical-Diff control does not reproduce the HighSNR mean
   (0.752201 vs 0.761936); the +0.48pp is not a generic extra-parameter/AMP
   artifact of that control. The control is not structurally identical, so
   this is not evidence of quantum advantage either.
4. The only arm above Native on 3 seeds remains HighSNR (+0.48pp, 2/3 seeds,
   qwk +1.43pp), but it fails the pre-registered phase-active and healthy-seed
   criteria and is seed-fragile. The 10-seed expansion remains off.
5. The user-set archive condition was not met. The next step is a design
   decision: fp32 HighSNR reproduction, completing Score-Only 29/43, or pivoting
   to the new habitats.

## 7. Artifacts and execution note

All JSON/log artifacts below are under `results_2080/qwv2_crn/`:

- Primary: `seed{17,29,43}.json/.log`, `native{17,29,43}.json/.log`
- HighSNR-NoPhase: `highsnr_nophase{17,29,43}.json/.log`
- Score-Only: `scoreonly17.json/.log` (seeds 29/43 not run)
- Classical-Diff: `classicaldiff{17,29,43}.json/.log`
- Classical-Diff 3-epoch diagnostic: `classicaldiff3_taylor_smoke.json/.log`
- Code: `scripts/qwv2_crn_pilot.py`, `scripts/step_b1_case.py`,
  `src/qw_v2_chiral.py` (unchanged QW-v2 implementation),
  `src/qw_v21_heads.py` (ClassicalMatchHead Taylor/fp32 fixes).

Execution note: the host's PCIe links are degraded. GPU2 first lost enumeration
with NVLink/GSP RPC errors; after the first reboot it enumerated but ran at
2.5GT/s x4. GPU0 later dropped under load with a CUDA launch failure, and CUDA
recovered only after a second reboot. After that second reboot all three GPUs
enumerated, but the links were still degraded (GPU0 at x1, GPU1 at x8, and GPU2
at x16 width, all at 2.5GT/s Gen1). Native seed43 was completed on GPU1 after
the second reboot. Every run included in this report completed cleanly and
saved its JSON; no metrics from a crashed run are used. The PCIe/riser/slot
degradation remains a physical hardware issue.

QW-v2 seed43 ran on GPU2 before that card failed; its three arms completed
cleanly. Same-config Native seed43 ran later on GPU1. Because the No-Go verdict
is already forced by the dead HighSNR phase and the chiral-phase attribution,
this GPU assignment does not change the conclusion.

Post-hoc execution note: the HighSNR-NoPhase, Score-Only seed17 and
Classical-Diff runs used GPU1 only. During part of that period GPU0/GPU2 were
occupied by other users' jobs (99% utilization), and GPU2 later logged another
user's Xid 13 graphics exception; I did not use those cards. No three-GPU
parallelization was attempted. The Classical-Diff control's
`torch.linalg.matrix_exp` backward deadlocked inside `cublasCgemm_v2` under
the full AMP+checkpoint graph at the first active head epoch; replacing
`exp(eps*G)` with a 16-term Taylor series and casting `p_diff` to fp32 before
clamp/log removed the hang. A 3-epoch diagnostic then completed E3 and updated
the head, and the full 3-seed run completed. No metrics from the hung
diagnostic are used; the reported classical numbers are from the final
`classicaldiff{17,29,43}.json`.
