#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

N_EDITS="${N_EDITS:-24}"
MODEL_PATH="${MODEL_PATH:-data/downloads/models/Qwen2.5-1.5B-Instruct}"

python data/prepare_zsre.py --n-edits "$N_EDITS" --n-background 32
python -m baseline.no_edit_qwen \
  --data data/processed/zsre_core.jsonl \
  --output-dir outputs/no_edit_qwen \
  --model-path "$MODEL_PATH" \
  --n-edits "$N_EDITS"

bash scripts/evaluate.sh
