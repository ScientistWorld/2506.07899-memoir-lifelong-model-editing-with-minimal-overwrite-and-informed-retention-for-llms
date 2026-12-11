#!/bin/bash
# VARIANT (key idea removed): TopHash keeps all 8960 coordinates, so every edit
# trains the whole dense residual and every prompt (edit or unrelated) activates
# it -- sequential dense fine-tuning of one down-projection residual.
# The permutation is irrelevant when k = D, so one run.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/variant_weaker_no_tophash
REF=$RT/_artifacts/reference
mkdir -p $D/artifacts
rt_memoir $D/artifacts/memoir_qwen --seed 7 --top-k 8960
rt_stage_begin
rt_place $D/artifacts/memoir_qwen/predictions.json memoir_qwen
rt_place $REF/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
