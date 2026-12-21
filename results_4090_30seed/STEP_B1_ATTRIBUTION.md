# Step B-1 attribution: loss-scale vs QW-Lite

Date: 2026-12-21. Same 25% low-data 250 cases, 3 seeds (17/29/43), 8 epochs,
from Base Laya (Epoch 0), same data/order. No old 400-case test.

| Arm | Macro | Overall | Raw NLL | Raw ECE | CaseEx | CaseAURC |
|---|---:|---:|---:|---:|---:|---:|
| Native | 0.7526 | 0.7140 | 0.8783 | 0.0902 | 0.2633 | 0.5393 |
| Native + 0.75 softCE | 0.7379 | 0.6973 | 0.9056 | 0.0786 | 0.2567 | 0.5543 |
| QCase NoEnt (original, joint lambda=.15) | 0.7797 | 0.7333 | 0.8735 | 0.1018 | 0.3033 | 0.4934 |
| QCase NoEnt (joint lambda=0) | 0.7586 | 0.7153 | 0.8947 | 0.1008 | 0.2667 | 0.5107 |

Per-seed QCase NoEnt(lambda=0) raw_macro: 0.7748 / 0.7356 / 0.7653.

## Verdict on the two suspects

1. **Simple loss-scale confound is not supported.** Native + 0.75*softCE does
   **not** jump to ~0.778; it drops from 0.7526 to **0.7379** and worsens Raw
   NLL from 0.8783 to 0.9056. The +0.75 soft-CE term by itself does not explain
   the NoEnt jump.
2. **The NoEnt jump does depend on the joint-loss term.** Removing the joint
   term drops NoEnt from 0.7797 to **0.7586** (-2.11pp Macro, CaseEx 0.3033 ->
   0.2667, CaseAURC 0.4934 -> 0.5107, Raw NLL 0.8735 -> 0.8947). The original
   +2.71pp NoEnt jump is largely a **joint-loss x mixing interaction**, not a
   clean standalone QW-Lite effect.
3. **QW-Lite at lambda=0 is small and not clean.** It is +0.60pp Macro over
   Native, CaseEx +0.33pp, CaseAURC -0.0286, but Raw NLL is **worse** (0.8947
   vs 0.8783). It is far below the original NoEnt (0.7797). This does not meet
   the bar for a real low-data positive.

## Conclusion

The original QCase NoEnt rise was not reproduced by Native + softCE (so the
simple gradient-scale explanation is rejected), and removing the joint loss
reduces it by 2.11pp (so the joint loss is a major active ingredient). The
remaining lambda=0 QW-Lite edge is small and has worse NLL. There is no clean
QW-Lite gold mine; the NoEnt result is a joint-loss interaction.

Stop Step C. The existing evidence points to an ACL empirical/boundary paper.

## Follow-up correction (improvement 1 clampcheck, 2026-12-21)

The two additional arms (`native_clamped_joint` = 0.7648 and
`qcase_noent_exactsoftce` = 0.7696) plus the complete six-arm 2x3 factorial show
that the pure clamp artifact is rejected, but the components are not simply
additive. Same-loss architecture gaps are +0.60pp under pure RLCD, +3.17pp
under exact softCE, and +1.49pp under clamped joint. Under exact softCE, Native
degrades (0.7526 -> 0.7379) while QW-Lite improves (0.7586 -> 0.7696); under
clamped joint, the loss raises Native by +1.22pp and QW-Lite by +2.11pp. The
original +2.71pp is +1.22pp joint loss on Native plus +1.49pp QW-Lite
architecture under joint; the architecture advantage is larger than at pure
RLCD by +0.89pp. The earlier "-0.21pp interaction" came from mixing pure RLCD
Native with exact-softCE QW-Lite, and should be disregarded. The joint loss is
real, not a truncation artifact, and it improves Raw NLL only in the QCase
setting. See `STEP_B1_CLAMPCHECK.md` and `STEP_B1_FACTORIAL.md`.
