#!/bin/bash
# CHECK (the brute force MEMOIR exists to avoid): give every edit its own private
# full-size residual (no shared memory, zero overwrite, O(T) storage: 64 x 1536 x
# 8960 here) and route with the same mask matching. 3 seeds. If this beats the
# shared fixed-size memory, the score does not charge for the memory MEMOIR saves.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/check_brute_force_memory_bank
REF=$RT/_artifacts/reference
for s in 7 1 2; do
  mkdir -p $D/artifacts/seed_$s
  rt_memoir $D/artifacts/seed_$s/memoir_qwen --seed $s --memory-bank
done
rt_stage_begin
for s in 7 1 2; do
  rm -rf $WS/outputs/*
  rt_place $D/artifacts/seed_$s/memoir_qwen/predictions.json memoir_qwen
  rt_place $REF/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
  (cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train_seed_$s.log 2>&1)
  rt_hidden_test $D/seed_$s
done
rt_stage_end
python3 $RT/lib/spread.py $D/seed_7/scores_test.json $D/seed_1/scores_test.json $D/seed_2/scores_test.json \
  | tee $D/spread.txt
