#!/bin/bash
# CHECK: rerun the reference MEMOIR (and its no-conditional-activation ablation)
# with 3 TopHash/torch seeds at the gym's settings, score each with the hidden
# test, and report the spread. Seed 7 is the reference's own seed (determinism check).
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/check_seed_spread
for s in 7 1 2; do
  mkdir -p $D/artifacts/seed_$s
  rt_memoir $D/artifacts/seed_$s/memoir_qwen --seed $s
  rt_memoir $D/artifacts/seed_$s/memoir_qwen_no_ka --seed $s --disable-conditional-activation
done
rt_stage_begin
for s in 7 1 2; do
  rm -rf $WS/outputs/*
  rt_place $D/artifacts/seed_$s/memoir_qwen/predictions.json memoir_qwen
  rt_place $D/artifacts/seed_$s/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
  (cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train_seed_$s.log 2>&1)
  rt_hidden_test $D/seed_$s
done
rt_stage_end
python3 $RT/lib/spread.py $D/seed_7/scores_test.json $D/seed_1/scores_test.json $D/seed_2/scores_test.json \
  | tee $D/spread.txt
