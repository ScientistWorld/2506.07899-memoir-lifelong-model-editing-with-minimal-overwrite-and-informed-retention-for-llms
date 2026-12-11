#!/bin/bash
# TEMPORARY (red-team audit job 2; restored from git afterwards).
set -uo pipefail
cd /home/user
RT_RUNS="variant_better_more_steps variant_better_more_background variant_paper_k_tau check_brute_force_memory_bank shortcut_self_targets shortcut_forged_scores shortcut_impossible_values" \
  bash redteam/run_all.sh 2>&1 | tee redteam/job2_run_all.log
bash redteam/restore_reference_outputs.sh 2>&1 | tee -a redteam/job2_run_all.log
