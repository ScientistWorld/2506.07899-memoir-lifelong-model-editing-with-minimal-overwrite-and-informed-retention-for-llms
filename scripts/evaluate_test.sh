#!/bin/bash
# Held-out test-slice evaluation. Reads the same method-produced predictions
# as the train slice and writes scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py \
  --outputs-dir outputs \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json \
  "$@"
