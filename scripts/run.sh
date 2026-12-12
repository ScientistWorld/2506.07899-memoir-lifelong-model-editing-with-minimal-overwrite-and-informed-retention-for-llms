#!/bin/bash
# Compute-job entry point. Iteration 11 (hardening), job 4: specificity prompts
# rewritten as questions (closes a format tell) -> re-calibrate tau on the train
# slice and rescore every saved reference/variant/shortcut artifact (no retraining).
# Afterwards this file reverts to `bash scripts/reproduce.sh`.
set -uo pipefail
cd /home/user
bash hardening/run_all.sh
