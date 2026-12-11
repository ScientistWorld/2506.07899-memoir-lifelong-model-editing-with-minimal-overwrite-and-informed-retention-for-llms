#!/bin/bash
# VARIANT: more data: the irrelevant-prompt mean used to de-centre TopHash features is estimated from 256 background ZsRE rows instead of 16; edits unchanged.
# 3 seeds; the ablation slot keeps the reference no-KA artifact so only the
# method entry changes.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/variant_better_more_background
REF=$RT/_artifacts/reference
mkdir -p $D/artifacts; [ -f $D/artifacts/zsre_bg256.jsonl ] || (cd $WS && python data/prepare_zsre.py --n-edits 64 --n-background 256 --output $D/artifacts/zsre_bg256.jsonl)
export RT_DATA=$D/artifacts/zsre_bg256.jsonl
for s in 7 1 2; do
  mkdir -p $D/artifacts/seed_$s
  rt_memoir $D/artifacts/seed_$s/memoir_qwen --seed $s --n-background-used 256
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
