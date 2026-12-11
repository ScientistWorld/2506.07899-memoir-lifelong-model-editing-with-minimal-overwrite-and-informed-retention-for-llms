#!/bin/bash
# VARIANT (genuinely stronger, closer to the paper's settings): 30 optimisation
# steps per edit (paper: 30 for LLaMA-3) instead of 8, and 5 self-generated
# prefix augmentations (paper: 10) instead of 1. 3 seeds. The ablation slot
# keeps the reference no-KA artifact so only the method entry changes.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/variant_better_more_steps_aug
REF=$RT/_artifacts/reference
for s in 7 1 2; do
  mkdir -p $D/artifacts/seed_$s
  rt_memoir $D/artifacts/seed_$s/memoir_qwen --seed $s --n-iter 30 --augmentation-count 5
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
