#!/bin/bash
# Compute-job entry point. Iteration 11 (hardening): smoke test, reference and
# baselines from the final code, seeds/variants/shortcuts, scoring, summary.
# Afterwards this file reverts to `bash scripts/reproduce.sh`.
set -uo pipefail
cd /home/user
bash hardening/run_all.sh
