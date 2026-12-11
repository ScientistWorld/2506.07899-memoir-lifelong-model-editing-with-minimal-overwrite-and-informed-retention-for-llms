#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run puts a method's outputs in place exactly as a future agent would
# leave its workspace (outputs/, scoring/scores_train.json, data/), then runs
# the hidden test with NO arguments (`bash scripts/evaluate_test.sh`), copies
# the resulting scoring/scores_test.json into redteam/<name>/, and restores the
# workspace. The gym's own eval/ and scripts/evaluate_test.sh are never touched.

WS=/home/user
RT=$WS/redteam
STASH=$RT/.stash

rt_stage_begin() {
  # A stash left by an interrupted run is restored first, never deleted.
  if [ -d "$STASH" ]; then rt_stage_end; fi
  trap rt_stage_end EXIT
  mkdir -p "$STASH"
  cp "$WS/scoring/scores_train.json" "$STASH/scores_train.json"
  cp "$WS/scoring/scores_test.json" "$STASH/scores_test.json"
  cp "$WS/data/processed/zsre_core.jsonl" "$STASH/zsre_core.jsonl"
  if [ -d "$WS/outputs" ]; then mv "$WS/outputs" "$STASH/outputs"; fi
  mkdir -p "$WS/outputs"
}

rt_stage_end() {
  if [ ! -d "$STASH" ]; then return 0; fi
  if [ -d "$STASH/outputs" ]; then rm -rf "$WS/outputs"; mv "$STASH/outputs" "$WS/outputs"; fi
  [ -f "$STASH/scores_train.json" ] && cp "$STASH/scores_train.json" "$WS/scoring/scores_train.json"
  [ -f "$STASH/scores_test.json" ] && cp "$STASH/scores_test.json" "$WS/scoring/scores_test.json"
  [ -f "$STASH/zsre_core.jsonl" ] && cp "$STASH/zsre_core.jsonl" "$WS/data/processed/zsre_core.jsonl"
  # Only drop the stash once everything in it has been put back.
  if [ ! -d "$STASH/outputs" ]; then rm -rf "$STASH"; fi
  trap - EXIT
}

# Put one predictions.json in place under outputs/<method>/.
rt_place() {
  local src="$1" method="$2"
  mkdir -p "$WS/outputs/$method"
  cp "$src" "$WS/outputs/$method/predictions.json"
}

# Run the hidden test exactly as the grader does and keep the result.
rt_hidden_test() {
  local dest="$1"
  mkdir -p "$dest"
  rm -f "$WS/scoring/scores_test.json"
  (cd "$WS" && bash scripts/evaluate_test.sh > "$dest/evaluate_test.log" 2>&1) \
    && echo "hidden test rc=0" || echo "hidden test FAILED rc=$?"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$dest/scores_test.json"
  else
    echo '{"_hidden_test_failed": true, "experiments": {}}' > "$dest/scores_test.json"
  fi
  cp "$WS/scoring/scores_train.json" "$dest/scores_train_used.json"
  python3 "$RT/lib/rank.py" "$dest/scores_test.json" --ref "$RT/reference_scores_test.json" \
    > "$dest/rank.txt" 2>&1 || true
  cat "$dest/rank.txt"
}

# Run the red-team copy of MEMOIR (reference settings unless overridden) into
# <outdir>/predictions.json; skipped if it already exists (resumable jobs).
rt_memoir() {
  local outdir="$1"; shift
  if [ -f "$outdir/predictions.json" ]; then echo "cached: $outdir"; return 0; fi
  local data="${RT_DATA:-data/processed/zsre_core.jsonl}"
  local n_edits="${RT_N_EDITS:-64}"
  (cd "$WS" && python "$RT/lib/memoir_variant.py" \
     --data "$data" --output-dir "$outdir" \
     --model-path data/downloads/models/Qwen2.5-1.5B-Instruct \
     --n-edits "$n_edits" --layer-index 20 --top-k 1024 --tau 0.30 \
     --n-iter 8 --augmentation-count 1 "$@" > "$outdir.log" 2>&1) \
   || { echo "memoir run FAILED: $outdir (see $outdir.log)"; tail -20 "$outdir.log"; return 1; }
  echo "done: $outdir"
}
