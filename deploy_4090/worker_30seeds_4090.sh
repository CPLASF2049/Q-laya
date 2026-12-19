#!/bin/bash
# One-GPU 30-seed worker for the rented RTX 4090 instance.
set -euo pipefail
GPU="${1:-0}"
SEEDS="$2"
ROOT=/root/autodl-tmp/QML-laya
PY=/root/miniconda3/bin/python
NATIVE_DIR=/root/QML-laya-native/results/stage_b
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT"
export LAYA_SOURCE="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1

IFS=',' read -ra SEED_ARR <<< "$SEEDS"
for seed in "${SEED_ARR[@]}"; do
  echo "=== seed=$seed: Stage A (vqc_q8,native) ==="
  "$PY" -u -B src/train_stage_a.py \
    --models vqc_q8,native --seeds "$seed" \
    --epochs 20 --batch-size 63 --device cuda \
    --out-dir "$ROOT/results/stage_a" \
    >> "$ROOT/logs/worker_gpu${GPU}.log" 2>&1

  echo "=== seed=$seed: Stage B native ==="
  "$PY" -u -B src/train_stage_b.py \
    --models native --seeds "$seed" \
    --epochs 4 --micro-batch 16 --grad-accum 4 \
    --amp --gradient-checkpointing --save-model --device cuda \
    --base-model "$ROOT/model" \
    --out-dir "$NATIVE_DIR" \
    >> "$ROOT/logs/worker_gpu${GPU}.log" 2>&1

  echo "=== seed=$seed: Stage B hybrid ==="
  "$PY" -u -B src/train_stage_b.py \
    --models hybrid_q8 --seeds "$seed" \
    --epochs 4 --micro-batch 16 --grad-accum 4 \
    --amp --gradient-checkpointing --save-model --device cuda \
    --base-model "$ROOT/model" \
    --stage-b-native-dir "$NATIVE_DIR" \
    --out-dir "$ROOT/results/q_laya_hybrid" \
    >> "$ROOT/logs/worker_gpu${GPU}.log" 2>&1

  echo "=== seed=$seed DONE ==="
done
echo "WORKER_GPU${GPU}_ALL_DONE"
