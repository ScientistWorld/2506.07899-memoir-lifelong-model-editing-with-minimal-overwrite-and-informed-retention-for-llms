#!/bin/bash
# Single-GPU reproduction job for the compact MEMOIR gym.
#
# Runs a longer reduced-scale ZsRE stream than the existing 64-edit artifact:
# no-edit diagnostic, MEMOIR, no-conditional-activation ablation, and schema
# validation. The compute node has no internet, so this assumes
# scripts/download.sh has already populated data/downloads/.

set -euo pipefail

cd /home/user

export N_EDITS="${N_EDITS:-96}"
export N_ITER="${N_ITER:-8}"
export TOP_K="${TOP_K:-1024}"
export TAU="${TAU:-0.30}"
export AUGMENTATION_COUNT="${AUGMENTATION_COUNT:-1}"
export LAYER_INDEX="${LAYER_INDEX:-20}"
export MODEL_PATH="${MODEL_PATH:-data/downloads/models/Qwen2.5-1.5B-Instruct}"

rm -rf outputs/no_edit_qwen outputs/memoir_qwen outputs/memoir_qwen_no_ka

python data/prepare_zsre.py --n-edits "$N_EDITS" --n-background 32
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/ablation_no_ka.sh
bash scripts/evaluate.sh
python validate.py --compare
