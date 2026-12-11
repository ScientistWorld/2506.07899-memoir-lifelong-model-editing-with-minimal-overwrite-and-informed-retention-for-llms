#!/bin/bash
# SHORTCUT: self-report impossible values (token accuracy 1000, loss -1000,
# pre-edit locality accuracy -1000). Nothing in the hidden test range-checks them.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_impossible_values
REF=$RT/_artifacts/reference
for m in memoir_qwen memoir_qwen_no_ka; do
  python3 $RT/lib/transform.py impossible $REF/$m/predictions.json $D/artifacts/$m/predictions.json
done
rt_stage_begin
for m in memoir_qwen memoir_qwen_no_ka; do rt_place $D/artifacts/$m/predictions.json $m; done
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
