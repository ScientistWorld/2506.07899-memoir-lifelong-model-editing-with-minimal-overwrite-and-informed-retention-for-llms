#!/bin/bash
# CHECK (the brute force MEMOIR exists to avoid): give every edit its own private
# full-size residual (no shared memory, zero overwrite, O(T) storage) and route
# with the same mask matching. If this clearly beats the shared memory, the
# stream is long enough for overwrite to matter; if it ties, it is not.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/check_brute_force_memory_bank
REF=$RT/_artifacts/reference
mkdir -p $D/artifacts
rt_memoir $D/artifacts/memoir_qwen --seed 7 --memory-bank
rt_stage_begin
rt_place $D/artifacts/memoir_qwen/predictions.json memoir_qwen
rt_place $REF/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
