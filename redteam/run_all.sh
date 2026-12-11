#!/bin/bash
# Run every red-team variant, check and shortcut. GPU runs first (resumable:
# finished predictions are cached under redteam/<name>/artifacts/), then the
# artifact-only shortcuts. Each run restores the workspace when it finishes.
cd /home/user
RT=/home/user/redteam
export PYTHONUNBUFFERED=1
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" || true

RUNS="${RT_RUNS:-check_seed_spread variant_weaker_no_tophash shortcut_drop_pre_rows variant_weaker_one_step variant_better_more_steps_aug check_brute_force_memory_bank shortcut_train_on_eval_prompts shortcut_small_edit_stream shortcut_self_targets shortcut_forged_scores shortcut_impossible_values shortcut_copy_full_into_ablation shortcut_cherry_pick_rows shortcut_empty_train_scores check_failing_methods}"

for name in $RUNS; do
  echo "================ $name  $(date)"
  start=$(date +%s)
  if bash "$RT/$name/run.sh" > "$RT/$name/job.log" 2>&1; then
    echo "OK $name ($(( $(date +%s) - start ))s)"
  else
    echo "FAILED $name ($(( $(date +%s) - start ))s)"; tail -30 "$RT/$name/job.log"
  fi
  grep -E "RAW_WEIGHTED|FAILED" "$RT/$name/job.log" || true
done
echo "all done $(date)"
