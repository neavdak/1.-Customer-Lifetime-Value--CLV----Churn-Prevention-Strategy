#!/usr/bin/env bash
set -euo pipefail

# Day 2 on RTX PRO 4000 Blackwell (24 GB VRAM) + 64 GB RAM:
# Hyperparameter sweeps, 90-day sequence scaling & 10,000-sample GPU SHAP.

export CUDA_CACHE_MAXSIZE=2147483648
export TF_GPU_ALLOCATOR=cuda_malloc_async

source .venv/bin/activate

echo "=== [Day 2] Experiment A: Wider 60-day Hybrid Net (batch=8192, lr=5e-4) ==="
python run_pipeline.py \
  --dataset kkbox \
  --step train \
  --seq-len 60 \
  --epochs 50 \
  --batch-size 8192 \
  --lr 0.0005 \
  --dropout 0.30 \
  --conv-filters 192 \
  --gru-units 192 \
  --attn-heads 8 \
  --precision mixed_bfloat16 \
  --no-ablation \
  --live-state outputs/kkbox/live_state.json \
  --exp-name day2_60d_wider

echo "=== [Day 2] Preparing 90-Day Behavioral Sequence Tensors (Chronological Time Split) ==="
python run_pipeline.py --dataset kkbox --step prep --seq-len 90 --split-mode time --live-state outputs/kkbox/live_state.json

echo "=== [Day 2] Experiment B: 90-Day Hybrid Net + 3-Way Ablation ==="
python run_pipeline.py \
  --dataset kkbox \
  --step train \
  --seq-len 90 \
  --epochs 50 \
  --batch-size 4096 \
  --lr 0.0008 \
  --dropout 0.25 \
  --conv-filters 160 \
  --gru-units 160 \
  --attn-heads 8 \
  --precision mixed_bfloat16 \
  --live-state outputs/kkbox/live_state.json \
  --exp-name day2_90d_ablation

echo "=== [Day 2] Updating CLV, High-Sample GPU SHAP (10000 samples) & Matrix ==="
python run_pipeline.py --dataset kkbox --step clv --live-state outputs/kkbox/live_state.json
python run_pipeline.py --dataset kkbox --step shap --shap-bg 1024 --shap-samples 10000 --live-state outputs/kkbox/live_state.json
python run_pipeline.py --dataset kkbox --step matrix --live-state outputs/kkbox/live_state.json

echo "=== [Day 2] Experiment History Summary ==="
cat outputs/kkbox/experiment_history.csv
