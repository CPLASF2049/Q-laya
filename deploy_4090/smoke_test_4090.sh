#!/bin/bash
# Smoke test for the rented RTX 4090 instance.
set -euo pipefail
ROOT=/root/autodl-tmp/QML-laya
PY=/root/miniconda3/bin/python
cd "$ROOT"
export PYTHONPATH="$ROOT"
export LAYA_SOURCE="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== 1/4 data prep ==="
"$PY" -u -B src/prepare_typed.py

echo "=== 2/4 feature extraction ==="
"$PY" -u -B src/extract_features.py \
  --splits train,dev,calib,test \
  --model-dir "$ROOT/model" \
  --batch-size 4 --device cuda

echo "=== 3/4 Stage A smoke (seed 17) ==="
"$PY" -u -B src/train_stage_a.py \
  --models vqc_q8,native --seeds 17 \
  --epochs 20 --batch-size 63 --device cuda \
  --out-dir "$ROOT/results/stage_a" \
  | tail -5

echo "=== 4/4 Stage B smoke native + hybrid (seed 17) ==="
"$PY" -u -B src/train_stage_b.py \
  --models native --seeds 17 \
  --epochs 1 --micro-batch 4 --grad-accum 16 --max-batches 2 \
  --eval-max-items 16 --eval-batch-size 4 \
  --amp --gradient-checkpointing --save-model --device cuda \
  --base-model "$ROOT/model" \
  --out-dir "$ROOT/results/smoke" \
  | tail -5

"$PY" -u -B src/train_stage_b.py \
  --models hybrid_q8 --seeds 17 \
  --epochs 1 --micro-batch 4 --grad-accum 16 --max-batches 2 \
  --eval-max-items 16 --eval-batch-size 4 \
  --amp --gradient-checkpointing --no-save-model --device cuda \
  --base-model "$ROOT/model" \
  --stage-b-native-dir "$ROOT/results/smoke" \
  --out-dir "$ROOT/results/smoke" \
  | tail -5

echo "SMOKE_OK"
