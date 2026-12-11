#!/bin/bash
# Visible train-slice scoring of every method directory under outputs/.
# Loads the hash-verified base model, installs each outputs/<name>/edit_patch.pt
# and scores the 500 visible train rows. Writes scoring/scores_train.json.
# Needs a GPU for reasonable speed. Extra arguments (e.g. --device cuda:1) are
# passed to the scorer.

set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p scoring
python eval/train/evaluate.py \
  --outputs-dir outputs \
  --scores scoring/scores_train.json \
  "$@"
