#!/usr/bin/env bash
set -euo pipefail

# Day 1 on RTX PRO 4000 Blackwell (24 GB VRAM) + 64 GB RAM:
# Environment setup, Telco smoke test, KKBox download & 60-day baseline.

export CUDA_CACHE_MAXSIZE=2147483648
export TF_GPU_ALLOCATOR=cuda_malloc_async

echo "=== [Day 1] Checking NVIDIA GPU & Python ==="
nvidia-smi || true

PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
case "$PY_VER" in
  3.10|3.11|3.12)
    echo "Python $PY_VER detected (recommended range 3.10-3.12)."
    ;;
  *)
    echo "WARNING: Python $PY_VER detected. TensorFlow[and-cuda] works best with Python 3.10-3.12." >&2
    ;;
esac

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

echo "=== [Day 1] Verifying TensorFlow GPU ==="
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__, 'GPUs:', tf.config.list_physical_devices('GPU'))"

echo "=== [Day 1] 1-Minute Telco Pipeline Smoke Test ==="
echo "Note: On Blackwell (sm_120), first-run PTX JIT compilation may pause for a few minutes and is cached automatically via CUDA_CACHE_MAXSIZE."
python run_pipeline.py \
  --dataset telco \
  --step all \
  --epochs 5 \
  --precision mixed_bfloat16 \
  --exp-name day1_telco_smoke

if [ ! -f "data/raw/kkbox/train_v2.csv" ] && [ ! -f "data/raw/kkbox/train.csv" ]; then
  echo "=== [Day 1] Downloading KKBox Dataset ==="
  bash scripts/download_kkbox.sh
else
  echo "=== [Day 1] KKBox raw files already present, skipping download ==="
fi

echo "=== [Day 1] Running Full KKBox 60-Day Baseline (Prep[time] -> 3-Way Train -> CLV -> SHAP -> Matrix) ==="
python run_pipeline.py \
  --dataset kkbox \
  --step all \
  --split-mode time \
  --seq-len 60 \
  --epochs 40 \
  --batch-size 4096 \
  --conv-filters 128 \
  --gru-units 128 \
  --attn-heads 8 \
  --precision mixed_bfloat16 \
  --shap-bg 512 \
  --shap-samples 4000 \
  --live-state outputs/kkbox/live_state.json \
  --exp-name day1_blackwell_60d

echo "=== [Day 1] Complete! Check outputs/kkbox/ ==="
ls -lh outputs/kkbox/
