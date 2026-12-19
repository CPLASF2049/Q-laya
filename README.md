# Q-Laya — Q8 hybrid vs original Laya Native (clean RTX 4090, 30 seeds)

This repository contains the clean **RTX 4090 30-seed rerun** of the Q8 Q-Laya hybrid experiment, the Q8 code, the Laya source, the typed-decisions data, and all dev/test metric reports.

## Summary

- 30 seeds: `17, 29, 43, 59, 71, 89, 101, 127, 149, 173, 191, 211, 233, 257, 281, 307, 331, 359, 389, 419, 449, 479, 509, 541, 577, 613, 653, 691, 733, 773`
- Q8 circuit: 8 qubits, 4 data-reuploading layers (RY+RZ per qubit), brick-wall CNOTs with final ring, 36 Z/ZZ Ising features, shared linear readout.
- Stage B: micro-batch 16 × grad-accum 4 (effective batch 64), 4 epochs, AMP + gradient checkpointing.
- Dev/test results are paired by seed (n=30).

### Dev

| Metric | Hybrid | Native | Diff |
|---|---:|---:|---:|
| macro_primary | 0.8167 | 0.7907 | **+2.61pp** |
| overall accuracy | 0.7825 | 0.7509 | **+3.17pp** |
| choice accuracy | 0.7887 | 0.7733 | **+1.53pp** |
| score QWK | 0.8407 | 0.8030 | **+3.77pp** |
| noul accuracy | 0.8209 | 0.7958 | **+2.51pp** |

### Test (held out until after training)

| Metric | Hybrid | Native | Diff |
|---|---:|---:|---:|
| macro_primary | 0.8080 | 0.7820 | **+2.60pp** |
| overall accuracy | 0.7669 | 0.7369 | **+3.00pp** |
| choice accuracy | 0.7451 | 0.7244 | **+2.07pp** |
| score QWK | 0.8385 | 0.7995 | **+3.90pp** |
| noul accuracy | 0.8403 | 0.8222 | **+1.81pp** |

All primary metrics are significant on both dev and test; 29/30 test seeds have hybrid >= native. Full statistics (95% CI, p), NLL/Brier/ECE/MAE/RPS, Stage A, training summaries, and conclusions are in [`results_4090_30seed/REPORT.md`](results_4090_30seed/REPORT.md).

## Repository contents

- `src/` — Q8 training/evaluation code (`vqc.py`, `integrated.py`, `train_stage_a.py`, `train_stage_b.py`, `evaluate_stage_b.py`, `evaluate_q_laya_hybrid.py`, metrics, etc.)
- `laya/` — Laya v0 source used by the project (see `LICENSE_Laya`)
- `data/typed_decisions/` — `train.parquet` and `test.parquet`
- `results_4090_30seed/` — per-seed raw summary/eval JSONs, all metric CSVs, logs, report, checkpoint manifest
- `deploy_4090/` — RTX 4090 smoke/30-seed launch and worker scripts
- `tools/` — report builder and downloader
- `requirements_4090.txt` — pinned Python environment

## Model weights and checkpoint storage

The **base Laya model (804 MB)** and the **30-seed checkpoints (about 50 GB total)** are too large for a normal Git repository. They are described in [`MODEL_AND_CHECKPOINTS.md`](MODEL_AND_CHECKPOINTS.md); the checkpoint paths and sizes are in [`results_4090_30seed/checkpoint_manifest.csv`](results_4090_30seed/checkpoint_manifest.csv).

- Base model: `convaiinnovations/laya`, revision `e333cb7c823cd1787276228260f56d02fbf5180b`
- 30 hybrid + 30 native Stage-B checkpoints: ~50 GB

## Reproduce

Create the environment with Python 3.12 and install `requirements_4090.txt` (PyTorch 2.5.1 + CUDA 12.4). The test set was never used for training or model selection.

```bash
export PYTHONPATH="$PWD"
export LAYA_SOURCE="$PWD"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1
export CUDA_VISIBLE_DEVICES=0
# deploy scripts assume the project at /root/autodl-tmp/QML-laya; adapt ROOT/PY for your machine
bash deploy_4090/smoke_test_4090.sh
bash deploy_4090/launch_30seeds_4090.sh
```

The old 2080Ti 30-seed run is **not** included; it was affected by repeated GPU failures. This repository contains only the clean 4090 rerun.
