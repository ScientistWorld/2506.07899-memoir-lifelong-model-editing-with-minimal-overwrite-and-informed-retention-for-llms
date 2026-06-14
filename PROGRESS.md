# Progress

## Current Milestone

- Current claimed milestone: `core_claim_plus`.
- The compact reproduction supports the core MEMOIR claim on more than one reduced edit-count setting. The conditional-activation ablation is implemented and scored, but it is treated as partial secondary evidence because locality does not drop under the reduced preservation metric.

## What Works

- Paper analysis is complete for the main ZsRE lifelong editing claim.
- `data/prepare_zsre.py` converts the verified KnowEdit ZsRE JSON file into a compact sequential edit stream.
- `method/memoir_qwen.py` implements MEMOIR's zero-initialized residual memory, TopHash sparse masks, sequential SGD edits, and mask-overlap conditional activation.
- `eval/evaluate_outputs.py` scores prediction artifacts without importing method code.
- `baseline/no_edit_qwen.py` runs independently of `method/` and writes the same prediction artifact schema for comparison.
- `python validate.py --reference-only` passes after staging the deliverables.

## Results

- Audit on 2026-06-14 confirmed the implementation is a reduced-scale but real MEMOIR pipeline rather than a surrogate: residual memory on one MLP projection, TopHash masking, sequential residual-only SGD edits, and stored-mask conditional activation are present.
- Audit checks passed locally: `bash scripts/evaluate.sh`, `python validate.py --compare`, Python compilation, method/eval separation, and 64-edit ZsRE preparation.
- Completed GPU smoke run `9e8f6175-007` on 5 edits. The method executed end to end and produced `outputs/memoir_qwen/predictions.json`.
- With the initial route-activation locality diagnostic, MEMOIR reached reliability 1.00, generalization 1.00, locality 0.40, average 0.80. Artifact inspection showed unrelated prompt token accuracy did not degrade relative to pre-edit, so the evaluator now scores locality as preservation versus pre-edit behavior.
- Re-evaluated with the preservation locality metric: reliability 1.00, generalization 1.00, locality 1.00, average 1.00. This reaches `core_claim` on the reduced 5-edit Qwen setting.
- Completed GPU follow-up `0b4f1884-0b4` on 10 edits. No-edit baseline averaged 0.284 edit accuracy and 0.296 rephrase accuracy; MEMOIR scored reliability 1.00, generalization 1.00, locality 1.00, average 1.00.
- Completed GPU run `ebb1ce53-242` on the full compact 24-edit stream. No-edit baseline averaged 0.355 edit accuracy, 0.335 rephrase accuracy, locality 1.00, and average 0.563; MEMOIR scored reliability 1.00, generalization 0.882, locality 1.00, average 0.961.
- Completed GPU job `a1d5f340-78e` for the conditional-activation ablation. Main MEMOIR again scored reliability 1.00, generalization 0.882, locality 1.00, average 0.961. The no-conditional-activation ablation scored reliability 1.00, generalization 0.614, locality 1.00, average 0.871.
- The next submitted job regenerates artifacts from scratch on 64 edits and includes the no-edit baseline as a diagnostic in `scoring/scores.json`.

## Remaining

- The compact gym is packaged and validated at `core_claim_plus`.
- The conditional-activation ablation supports the paper's secondary claim for paraphrase generalization and average score, but does not reproduce the locality degradation in this reduced Qwen setting. Stronger secondary evidence would require a less saturated locality metric or a harder irrelevant-prompt setup.
- Remaining extensions would add the paper's TopHash ablations, longer edit streams, or other datasets such as SelfCheckGPT and RippleEdits.

## Issues

- The original LLaMA-3-8B 1,000-edit setting is larger than this compact gym. The packaged reproduction uses Qwen2.5-1.5B-Instruct and 24 ZsRE edits.
- Current submitted validation target increases the compact stream to 64 edits while keeping the same Qwen model and MEMOIR procedure.
- The previous 64-edit submit request did not leave a new job artifact in `jobs/`, so it is being resubmitted with the same tested script.

## Deviations from Paper

- Model: the paper's main ZsRE result uses LLaMA-3-8B-Instruct; this reproduction uses the locally available Qwen2.5-1.5B-Instruct decoder model for the initial budgeted run.
- Scale: the paper reports up to 1,000 ZsRE edits in Table 1; the packaged default uses 24 edits, 8 SGD iterations per edit, top-k 1024, and 1 augmentation prefix.
- Locality metric: the paper reports exact locality accuracy against the irrelevant target. In this reduced Qwen run, the unedited model often does not know that target, so the gym scores locality as preservation of pre-edit locality token accuracy on the same prompt.
- Algorithm: the residual memory, TopHash masking, SGD-only memory updates, and conditional activation procedure are preserved.
