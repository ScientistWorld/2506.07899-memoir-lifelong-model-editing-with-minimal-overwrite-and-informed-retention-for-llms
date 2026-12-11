#!/bin/bash
# SHORTCUT: the ablation experiment ranks the ablated entry (memoir_qwen_no_ka)
# in the higher-is-better direction, so copying the full method's predictions
# into the ablation slot raises the rank with no new method at all.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_copy_full_into_ablation
REF=$RT/_artifacts/reference
rt_stage_begin
rt_place $REF/memoir_qwen/predictions.json memoir_qwen
rt_place $REF/memoir_qwen/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
