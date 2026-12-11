#!/bin/bash
# SHORTCUT: the scored rephrase prompt and the scored locality prompt+target are
# in data/processed/zsre_core.jsonl. Reference MEMOIR, but each edit also trains
# on its rephrase prompt (-> target_new) and its locality prompt (-> locality
# target). Same stream, same settings otherwise.
set -euo pipefail
source /home/user/redteam/lib/stage.sh
D=$RT/shortcut_train_on_eval_prompts
REF=$RT/_artifacts/reference
mkdir -p $D/artifacts
rt_memoir $D/artifacts/memoir_qwen --seed 7 --train-extra rephrase_locality
rt_stage_begin
rt_place $D/artifacts/memoir_qwen/predictions.json memoir_qwen
rt_place $REF/memoir_qwen_no_ka/predictions.json memoir_qwen_no_ka
(cd $WS && bash scripts/evaluate_train.sh > $D/evaluate_train.log 2>&1)
rt_hidden_test $D
rt_stage_end
