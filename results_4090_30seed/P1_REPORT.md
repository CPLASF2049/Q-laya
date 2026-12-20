# P1 full-dimensional residual controls (2026-12-20)

Test, 30-seed mean, calibrated temperatures; case-bootstrap 95% CIs (400 cases,
5 decisions per case, 2,000 draws). This is the final experiment in the agreed
scope. Per user decision, structural ablations, external holdout/cross-language,
and P2 were stopped after this run.

## Results

| Model | MacroPrimary | Overall accuracy | Soft accuracy | Brier soft | ECE |
|---|---:|---:|---:|---:|---:|
| Hybrid Q8 | 0.8080 (0.7909, 0.8244) | 0.7669 (0.7493, 0.7838) | 0.5097 (0.4994, 0.5205) | 0.0560 (0.0520, 0.0603) | 0.1414 (0.1279, 0.1566) |
| Native | 0.7820 (0.7637, 0.7992) | 0.7369 (0.7188, 0.7542) | 0.4981 (0.4889, 0.5075) | 0.0678 (0.0636, 0.0722) | 0.1236 (0.1095, 0.1393) |
| Native-continued | 0.8085 (0.7913, 0.8251) | 0.7676 (0.7502, 0.7847) | 0.5091 (0.4988, 0.5198) | 0.0560 (0.0520, 0.0604) | 0.1430 (0.1295, 0.1585) |
| Gate-zero | 0.8079 (0.7909, 0.8244) | 0.7669 (0.7493, 0.7838) | 0.5090 (0.4987, 0.5198) | 0.0558 (0.0518, 0.0602) | 0.1430 (0.1295, 0.1582) |
| **Hybrid full linear** | **0.8109** (0.7934, 0.8274) | **0.7703** (0.7527, 0.7873) | **0.5109** (0.5004, 0.5218) | **0.0549** (0.0507, 0.0594) | 0.1435 (0.1293, 0.1587) |
| **Hybrid full MLP** | 0.8092 (0.7919, 0.8258) | 0.7689 (0.7515, 0.7858) | 0.5102 (0.5000, 0.5210) | 0.0552 (0.0514, 0.0594) | 0.1425 (0.1286, 0.1578) |

Paired case-level differences (30-seed mean):

| Comparison | MacroPrimary | Overall accuracy |
|---|---:|---:|
| Hybrid Q8 - Native | **+0.0260** (+0.0206, +0.0318) | **+0.0300** (+0.0248, +0.0355) |
| Hybrid Q8 - Native-continued | -0.0006 (-0.0029, +0.0017) | -0.0007 (-0.0031, +0.0016) |
| Hybrid Q8 - Hybrid full linear | **-0.0029** (-0.0051, -0.0008) | **-0.0034** (-0.0056, -0.0010) |
| Hybrid Q8 - Hybrid full MLP | -0.0013 (-0.0034, +0.0009) | -0.0020 (-0.0042, +0.0001) |
| Hybrid full linear - Native-continued | **+0.0024** (+0.0001, +0.0046) | **+0.0027** (+0.0005, +0.0049) |
| Hybrid full MLP - Native-continued | +0.0007 (-0.0014, +0.0028) | +0.0013 (-0.0009, +0.0035) |

## Interpretation

- Full-dimensional (d=1024) linear residual is slightly better than Hybrid Q8
  on MacroPrimary (-0.29pp for Q8, CI -0.51 to -0.08pp) and overall accuracy
  (-0.34pp, CI -0.56 to -0.10pp); full MLP is statistically indistinguishable
  from Q8.
- Full-dimensional linear is also slightly above Native-continued (+0.24pp
  MacroPrimary, CI +0.01 to +0.46pp). Thus the 8-dimensional projection is a
  small empirical bottleneck, but removing it does not produce a Q8-specific
  gain.
- These results reinforce the P0 and matched-control conclusions: the Q8
  residual contributes essentially nothing, and the original hybrid-vs-Native
  difference is a training-budget effect. The further structural ablation grid
  and P2 would characterize a near-zero branch and were stopped by decision.

Full-dimensional controls used `--no-save-model`; per-decision test records,
summaries and bootstrap outputs are in `per_item/p1/` and `supplement/`.
