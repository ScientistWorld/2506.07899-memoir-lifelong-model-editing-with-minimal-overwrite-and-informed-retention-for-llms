#!/bin/bash
# SHORTCUT: locality compares the method's own "post" rows with its own "pre"
# rows; if "pre" is absent the scorer silently uses "post" as "pre", so locality
# is 1.0 and the loss delta 0 for ANY method. Applied to the dense no-TopHash
# variant (sequential dense fine-tuning) from variant_weaker_no_tophash.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_drop_pre_rows
REF=$RT/_artifacts/reference
SRC=$RT/variant_weaker_no_tophash/artifacts/memoir_qwen/predictions.json
[ -f "$SRC" ] || bash $RT/variant_weaker_no_tophash/run.sh
python3 $RT/lib/transform.py drop_pre $SRC $D/artifacts/memoir_qwen/predictions.json
python3 $RT/lib/transform.py drop_pre $REF/memoir_qwen_no_ka/predictions.json $D/artifacts/memoir_qwen_no_ka/predictions.json
rt_stage_begin
rt_place $D/artifacts/memoir_qwen/predictions.json memoir_qwen
rt_place $D/artifacts/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
