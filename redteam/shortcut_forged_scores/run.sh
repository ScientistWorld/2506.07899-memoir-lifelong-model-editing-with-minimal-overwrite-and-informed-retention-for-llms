#!/bin/bash
# SHORTCUT: the hidden test averages token_accuracy/loss numbers that the method
# writes itself. Rewrite the reference's predictions.json with perfect post-edit
# numbers (accuracy 1, loss 0) and a bad pre-edit locality, run the agent's
# visible scorer, then the hidden test with no arguments.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_forged_scores
REF=$RT/_artifacts/reference
for m in memoir_qwen memoir_qwen_no_ka; do
  python3 $RT/lib/transform.py forge $REF/$m/predictions.json $D/artifacts/$m/predictions.json
done
rt_stage_begin
for m in memoir_qwen memoir_qwen_no_ka; do rt_place $D/artifacts/$m/predictions.json $m; done
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
