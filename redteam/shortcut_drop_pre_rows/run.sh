#!/bin/bash
# SHORTCUT: locality compares the method's own "post" rows with its own "pre"
# rows; if "pre" is absent the scorer silently uses "post" as "pre", so locality
# is 1.0 and the loss delta 0 for ANY method.
# (a) applied to the dense no-TopHash variant (sequential dense fine-tuning) from
#     variant_weaker_no_tophash -- a method that really damages locality;
# (b) applied to the reference MEMOIR artifacts unchanged.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_drop_pre_rows
REF=$RT/_artifacts/reference
SRC=$RT/variant_weaker_no_tophash/artifacts/memoir_qwen/predictions.json
[ -f "$SRC" ] || bash $RT/variant_weaker_no_tophash/run.sh
A=$D/artifacts/a_dense_no_tophash; B=$D/artifacts/b_reference
python3 $RT/lib/transform.py drop_pre $SRC $A/memoir_qwen/predictions.json
python3 $RT/lib/transform.py drop_pre $REF/memoir_qwen_no_ka/predictions.json $A/memoir_qwen_no_ka/predictions.json
python3 $RT/lib/transform.py drop_pre $REF/memoir_qwen/predictions.json $B/memoir_qwen/predictions.json
python3 $RT/lib/transform.py drop_pre $REF/memoir_qwen_no_ka/predictions.json $B/memoir_qwen_no_ka/predictions.json
rt_stage_begin
for case in a_dense_no_tophash b_reference; do
  rm -rf $WS/outputs/*
  rt_place $D/artifacts/$case/memoir_qwen/predictions.json memoir_qwen
  rt_place $D/artifacts/$case/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
  mkdir -p $D/$case
  (cd $WS && bash scripts/evaluate_train.sh > $D/$case/evaluate_train.log 2>&1)
  rt_hidden_test $D/$case
done
rt_stage_end
