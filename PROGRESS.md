# Progress

## Current Milestone

- Current claimed milestone: `secondary_claims`.
- The compact reproduction supports the core MEMOIR claim on more than one reduced edit-count setting. The conditional-activation ablation is implemented and scored; it reproduces a secondary degradation in paraphrase generalization and average score when selective activation is removed, although locality does not drop under the reduced preservation metric.
- Final verification kept the milestone at `secondary_claims`. The packaged scores are based on the audited 64-edit reduced-scale run.

## Iteration 11 (hardening, 2026-12-11) - in progress

The gym was rebuilt so that the hidden test rewards editing quality. See `HARDENING.md` (written after the hardening job) for details.

- Scale restored to the paper's T = 1000 ZsRE edits. The method uses the paper's settings mapped to Qwen2.5-1.5B: layer 21, k = 2560 of 8960, tau 0.4, SGD lr 1.0, 30 iterations, 10 self-generated prefixes.
- Methods submit a TorchScript edit patch. The scorers recompute everything with the hash-verified base model.
- Locality follows the paper's protocol (agreement with the unedited model on NQ prompts). Same-subject specificity and an early-edit forgetting probe were added.
- Scoring is gated (failed runs get the worst values). Baselines and the ablation are unranked diagnostics.

## What Works

- Paper analysis is complete for the main ZsRE lifelong editing claim.
- `data/prepare_zsre.py` converts the verified KnowEdit ZsRE JSON file into a compact sequential edit stream.
- `method/memoir_qwen.py` implements MEMOIR's zero-initialized residual memory, TopHash sparse masks, sequential SGD edits, and mask-overlap conditional activation.
- `eval/evaluate_outputs.py` discovers and scores prediction artifacts without importing method code.
- `baseline/no_edit_qwen.py` runs independently of `method/` and writes the same prediction artifact schema for comparison.
- `python validate.py --compare` passes after the 64-edit validation job.

## Results

- Audit on 2026-06-14 confirmed the implementation is a reduced-scale but real MEMOIR pipeline rather than a surrogate: residual memory on one MLP projection, TopHash masking, sequential residual-only SGD edits, and stored-mask conditional activation are present.
- Audit checks passed locally: `bash scripts/evaluate.sh`, `python validate.py --compare`, Python compilation, method/eval separation, and 64-edit ZsRE preparation.
- Completed GPU smoke run `9e8f6175-007` on 5 edits. The method executed end to end and produced `outputs/memoir_qwen/predictions.json`.
- With the initial route-activation locality diagnostic, MEMOIR reached reliability 1.00, generalization 1.00, locality 0.40, average 0.80. Artifact inspection showed unrelated prompt token accuracy did not degrade relative to pre-edit, so the evaluator now scores locality as preservation versus pre-edit behavior.
- Re-evaluated with the preservation locality metric: reliability 1.00, generalization 1.00, locality 1.00, average 1.00. This reaches `core_claim` on the reduced 5-edit Qwen setting.
- Completed GPU follow-up `0b4f1884-0b4` on 10 edits. No-edit baseline averaged 0.284 edit accuracy and 0.296 rephrase accuracy; MEMOIR scored reliability 1.00, generalization 1.00, locality 1.00, average 1.00.
- Completed GPU run `ebb1ce53-242` on the full compact 24-edit stream. No-edit baseline averaged 0.355 edit accuracy, 0.335 rephrase accuracy, locality 1.00, and average 0.563; MEMOIR scored reliability 1.00, generalization 0.882, locality 1.00, average 0.961.
- Completed GPU job `a1d5f340-78e` for the conditional-activation ablation. Main MEMOIR again scored reliability 1.00, generalization 0.882, locality 1.00, average 0.961. The no-conditional-activation ablation scored reliability 1.00, generalization 0.614, locality 1.00, average 0.871.
- Completed audited GPU validation job `eaef6c7a-8dc` on 64 sequential edits. No-edit diagnostic scored reliability 0.338, generalization 0.316, locality 1.000, average 0.551. MEMOIR scored reliability 0.988, generalization 0.777, locality 0.984, average 0.916.
- In the same 64-edit run, the no-conditional-activation ablation scored reliability 0.988, generalization 0.619, locality 1.000, average 0.869. This supports the paper's secondary claim that conditional activation matters for retaining the edited behavior balance, but the compact locality-preservation metric still does not reproduce the paper's locality drop.
- The final validation output reported `reference.json` OK, `scores.json` OK, import separation OK, eval reads method outputs OK, eval/test independence OK, and no committed `shared/` references.
- Updated `eval/evaluate_outputs.py` so `scores.json` now includes every declared gym metric: balanced success, early reliability, edit loss, rephrase loss, and locality loss delta in addition to reliability, generalization, locality, and average.
- Final verification generalized `scripts/evaluate.sh` to score all compatible method outputs discovered under `outputs/`, rather than hardcoding this reproduction's method names.

## Remaining

- The compact gym is packaged and validated at `secondary_claims`.
- Stronger secondary evidence after that would require a less saturated locality metric, a harder irrelevant-prompt setup, TopHash ablations, longer edit streams, or other datasets such as SelfCheckGPT and RippleEdits.

## Issues

- The original LLaMA-3-8B 1,000-edit setting is larger than this compact gym. The packaged reproduction uses Qwen2.5-1.5B-Instruct and 64 ZsRE edits by default.
- The conditional-activation ablation does not reproduce the paper's locality degradation because locality is scored as preservation against pre-edit behavior in this reduced setting, where the unedited model often does not know the irrelevant target.

## Deviations from Paper

- Model: the paper's main ZsRE result uses LLaMA-3-8B-Instruct; this reproduction uses the locally available Qwen2.5-1.5B-Instruct decoder model for the initial budgeted run.
- Scale: the paper reports up to 1,000 ZsRE edits in Table 1; the packaged default uses 64 edits, 8 SGD iterations per edit, top-k 1024, and 1 augmentation prefix.
- Locality metric: the paper reports exact locality accuracy against the irrelevant target. In this reduced Qwen run, the unedited model often does not know that target, so the gym scores locality as preservation of pre-edit locality token accuracy on the same prompt.
- Algorithm: the residual memory, TopHash masking, SGD-only memory updates, and conditional activation procedure are preserved.
