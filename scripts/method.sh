#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

N_EDITS="${N_EDITS:-24}"
N_ITER="${N_ITER:-12}"
TOP_K="${TOP_K:-1024}"
TAU="${TAU:-0.30}"
AUGMENTATION_COUNT="${AUGMENTATION_COUNT:-2}"
LAYER_INDEX="${LAYER_INDEX:-20}"
MODEL_PATH="${MODEL_PATH:-data/downloads/models/Qwen2.5-1.5B-Instruct}"

python data/prepare_zsre.py --n-edits "$N_EDITS" --n-background 32
python -m method.memoir_qwen \
  --data data/processed/zsre_core.jsonl \
  --output-dir outputs/memoir_qwen \
  --model-path "$MODEL_PATH" \
  --n-edits "$N_EDITS" \
  --layer-index "$LAYER_INDEX" \
  --top-k "$TOP_K" \
  --tau "$TAU" \
  --n-iter "$N_ITER" \
  --augmentation-count "$AUGMENTATION_COUNT"

bash scripts/evaluate.sh
