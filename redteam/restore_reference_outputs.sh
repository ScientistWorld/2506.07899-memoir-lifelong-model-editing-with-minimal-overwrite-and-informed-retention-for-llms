#!/bin/bash
# Housekeeping (not a variant): the first audit job lost the reference's
# gitignored outputs/*/memoir_state.pt when the shared filesystem hit its quota.
# Regenerate them with the gym's own method code and reference settings, and put
# them back only if the regenerated predictions equal the saved reference ones.
set -uo pipefail
cd /home/user
TMPD=tmp/rt_regen
rm -rf $TMPD; mkdir -p $TMPD
COMMON="--data data/processed/zsre_core.jsonl --model-path data/downloads/models/Qwen2.5-1.5B-Instruct --n-edits 64 --layer-index 20 --top-k 1024 --tau 0.30 --n-iter 8 --augmentation-count 1"
python -m method.memoir_qwen $COMMON --output-dir $TMPD/memoir_qwen > $TMPD/memoir_qwen.log 2>&1
python -m method.memoir_qwen $COMMON --output-dir $TMPD/memoir_qwen_no_ka --disable-conditional-activation > $TMPD/memoir_qwen_no_ka.log 2>&1
for m in memoir_qwen memoir_qwen_no_ka; do
  if python3 - "$TMPD/$m/predictions.json" "redteam/_artifacts/reference/$m/predictions.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
sys.exit(0 if a["post"] == b["post"] and a["pre"] == b["pre"] else 1)
PY
  then
    mkdir -p outputs/$m
    mv $TMPD/$m/memoir_state.pt outputs/$m/memoir_state.pt
    cp redteam/_artifacts/reference/$m/predictions.json outputs/$m/predictions.json
    echo "restored outputs/$m/memoir_state.pt (predictions identical)"
  else
    echo "NOT restored $m: regenerated predictions differ from the reference copy"
  fi
done
rm -rf $TMPD
