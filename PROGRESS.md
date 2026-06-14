# Progress

## What Works

- Paper analysis is complete for the main ZsRE lifelong editing claim.
- `data/prepare_zsre.py` converts the verified KnowEdit ZsRE JSON file into a compact sequential edit stream.
- `method/memoir_qwen.py` implements MEMOIR's zero-initialized residual memory, TopHash sparse masks, sequential SGD edits, and mask-overlap conditional activation.
- `eval/evaluate_outputs.py` scores prediction artifacts without importing method code.
- `python validate.py --reference-only` passes after staging the deliverables.

## Results

- No reproduced GPU results yet. The next submitted job is a reduced smoke run with 5 edits to establish `method_runs` and produce the first `scoring/scores.json`.

## Remaining

- Run the GPU smoke job and inspect whether the method executes end to end.
- If the smoke job succeeds, compare reliability/generalization/locality against the no-edit baseline and iterate hyperparameters if the core claim is not supported.
- Scale the edit count or iterations if the compact run is stable and GPU budget remains.

## Issues

- The original LLaMA-3-8B 1,000-edit setting is too large for the first validation run. The current run uses Qwen2.5-1.5B-Instruct and 5 edits as a budgeted smoke test.

## Deviations from Paper

- Model: the paper's main ZsRE result uses LLaMA-3-8B-Instruct; this reproduction uses the locally available Qwen2.5-1.5B-Instruct decoder model for the initial budgeted run.
- Scale: the paper reports up to 1,000 ZsRE edits in Table 1; the first job uses 5 edits, 8 SGD iterations per edit, top-k 1024, and 1 augmentation prefix to smoke-test the actual algorithm.
- Algorithm: the residual memory, TopHash masking, SGD-only memory updates, and conditional activation procedure are preserved.
