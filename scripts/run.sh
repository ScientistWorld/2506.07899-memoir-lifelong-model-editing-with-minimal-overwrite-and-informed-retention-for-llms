#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export N_EDITS="${N_EDITS:-64}"
export N_ITER="${N_ITER:-8}"
export TOP_K="${TOP_K:-1024}"
export TAU="${TAU:-0.30}"
export AUGMENTATION_COUNT="${AUGMENTATION_COUNT:-1}"

rm -rf outputs/no_edit_qwen outputs/memoir_qwen outputs/memoir_qwen_no_ka

python data/prepare_zsre.py --n-edits "$N_EDITS" --n-background 32
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/ablation_no_ka.sh
python validate.py --compare
