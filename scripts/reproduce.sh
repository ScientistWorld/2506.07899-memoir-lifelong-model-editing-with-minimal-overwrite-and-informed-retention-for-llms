#!/bin/bash
# Reproduce the reference end to end (one GPU, about 20 min on an H100):
#   MEMOIR on the 1000-edit stream (+ its conditional-activation ablation),
#   the no-edit and FT-residual baselines, then train and test scoring.
# Assumes scripts/download.sh has populated data/downloads/.

set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf outputs/memoir_qwen outputs/diag_memoir_no_ka outputs/diag_no_edit outputs/diag_ft_residual
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
