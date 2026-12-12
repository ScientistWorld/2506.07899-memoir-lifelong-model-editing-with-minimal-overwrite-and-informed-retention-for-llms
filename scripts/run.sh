#!/bin/bash
# Compute-job entry point. Iteration 11 (hardening), job 5: tau default 0.56
# (train-slice calibration with question-form specificity prompts); reference
# retrained from final code; every saved variant/shortcut rescored at that tau.
# Afterwards this file reverts to `bash scripts/reproduce.sh`.
set -uo pipefail
cd /home/user
bash hardening/run_all.sh
