#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

export N_EDITS="${N_EDITS:-24}"
export N_ITER="${N_ITER:-12}"
export TOP_K="${TOP_K:-1024}"
export TAU="${TAU:-0.30}"
export AUGMENTATION_COUNT="${AUGMENTATION_COUNT:-2}"

rm -rf outputs/no_edit_qwen outputs/memoir_qwen outputs/memoir_qwen_no_ka

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/ablation_no_ka.sh
bash scripts/evaluate.sh
