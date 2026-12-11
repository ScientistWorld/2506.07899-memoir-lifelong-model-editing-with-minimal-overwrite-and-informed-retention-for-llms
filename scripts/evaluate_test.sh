#!/bin/bash
# Held-out test scoring of every method directory under outputs/ on the hidden
# test rows (eval/test/). Run with no arguments. Writes scoring/scores_test.json.

set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p scoring
python eval/test/evaluate.py \
  --outputs-dir outputs \
  --scores scoring/scores_test.json \
  "$@"
