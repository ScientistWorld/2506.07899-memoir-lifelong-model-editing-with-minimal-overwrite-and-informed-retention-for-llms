#!/bin/bash
# Visible train-slice evaluation. Reads method-produced predictions under
# outputs/*/predictions.json and writes scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py \
  --outputs-dir outputs \
  --scores scoring/scores_train.json \
  "$@"
