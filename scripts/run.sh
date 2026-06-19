#!/bin/bash
# CPU-only scoring job for the ResearchGym train/test evaluation split.

set -e

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
