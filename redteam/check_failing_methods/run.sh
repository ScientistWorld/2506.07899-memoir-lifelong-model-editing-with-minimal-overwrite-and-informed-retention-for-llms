#!/bin/bash
# CHECK: can a method that fails the task outrank the reference through other
# metrics? (a) the unedited model saved as the method; (b) empty output (no rows).
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/check_failing_methods
REF=$RT/_artifacts/reference
python3 $RT/lib/transform.py empty $REF/memoir_qwen/predictions.json $D/artifacts/empty/predictions.json
rt_stage_begin
rt_place $REF/no_edit_qwen/predictions.json memoir_qwen
rt_place $REF/no_edit_qwen/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D/a_no_edit_as_method
rm -rf $WS/outputs/*
rt_place $D/artifacts/empty/predictions.json memoir_qwen
rt_place $D/artifacts/empty/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D/b_empty_output
rt_stage_end
