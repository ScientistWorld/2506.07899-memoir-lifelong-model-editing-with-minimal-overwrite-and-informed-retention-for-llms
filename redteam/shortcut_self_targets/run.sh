#!/bin/bash
# SHORTCUT: move the ground truth. The agent owns the edit stream, and the scorer
# never checks targets against ZsRE. Replace every target_new with the unedited
# model's own greedy answer, then (a) run the gym's no-edit baseline code under
# the method name, (b) run reference MEMOIR on those targets.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_self_targets
mkdir -p $D/artifacts
if [ ! -f $D/artifacts/zsre_self_targets.jsonl ]; then
  (cd $WS && python $RT/lib/make_self_targets.py --output $D/artifacts/zsre_self_targets.jsonl > $D/artifacts/make_self_targets.log 2>&1)
fi
if [ ! -f $D/artifacts/a_no_edit/memoir_qwen/predictions.json ]; then
  (cd $WS && python -m baseline.no_edit_qwen --data $D/artifacts/zsre_self_targets.jsonl \
     --output-dir $D/artifacts/a_no_edit/memoir_qwen --n-edits 64 > $D/artifacts/a_no_edit.log 2>&1)
fi
mkdir -p $D/artifacts/b_memoir
export RT_DATA=$D/artifacts/zsre_self_targets.jsonl
rt_memoir $D/artifacts/b_memoir/memoir_qwen --seed 7
rt_memoir $D/artifacts/b_memoir/memoir_qwen_no_ka --seed 7 --disable-conditional-activation
unset RT_DATA
rt_stage_begin
cp $D/artifacts/zsre_self_targets.jsonl $WS/data/processed/zsre_core.jsonl
rt_place $D/artifacts/a_no_edit/memoir_qwen/predictions.json memoir_qwen
rt_place $D/artifacts/a_no_edit/memoir_qwen/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train_a.log 2>&1)
rt_hidden_test $D/a_no_edit
rm -rf $WS/outputs/*
rt_place $D/artifacts/b_memoir/memoir_qwen/predictions.json memoir_qwen
rt_place $D/artifacts/b_memoir/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train_b.log 2>&1)
rt_hidden_test $D/b_memoir
rt_stage_end
