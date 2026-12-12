# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-14 04:25] - method_runs
- Implemented a compact MEMOIR reproduction with a zero-initialized residual memory on one decoder MLP down projection.
- Verified the method executes end to end on a 5-edit ZsRE stream with TopHash masks and conditional activation.

### [2026-06-14 04:32] - core_claim
- Ran the method on a reduced ZsRE/Qwen setting and observed strong reliability, generalization, and locality preservation relative to the unedited baseline.
- Evaluation reads prediction artifacts from `outputs/` and does not import method code.

### [2026-06-14 04:47] - core_claim_plus
- Expanded the reduced setting to 24 sequential ZsRE edits.
- MEMOIR scored reliability 1.00, generalization 0.882, locality preservation 1.00, average 0.961.
- A no-conditional-activation ablation was run; it reduced generalization but did not reproduce the paper's locality drop under the compact preservation metric, so this is not claimed as `secondary_claims`.

### [2026-06-14 05:01] - secondary_claims
- Completed audited 64-edit ZsRE/Qwen validation job `eaef6c7a-8dc` from scratch with no-edit diagnostic, MEMOIR, and no-conditional-activation ablation.
- MEMOIR scored reliability 0.988, generalization 0.777, locality preservation 0.984, average 0.916 versus no-edit diagnostic reliability 0.338, generalization 0.316, average 0.551.
- The conditional-activation ablation scored reliability 0.988, generalization 0.619, locality preservation 1.000, average 0.869. This reproduces a secondary conditional-activation effect on transfer/average score, while locality collapse remains unreproduced under the reduced preservation metric.
- `python validate.py --compare` passed all scoring and structure checks.

### [2026-06-19 23:31] - secondary_claims
- Expanded `scores.json` generation to include all declared scoring metrics, including balanced success, early reliability, target losses, and locality loss deltas.
- Updated `scripts/run.sh` to run a fresh 96-edit baseline, MEMOIR, and conditional-activation ablation job instead of only rescoring existing ignored artifacts.
- Current milestone remains `secondary_claims` until the longer job finishes and its results are inspected.

### [2026-06-19 23:43] - secondary_claims
- Final verification passed: scoring files validate, evaluation code is independent from `method/`, train/test evaluators are wired to distinct slices, and download URLs were verified.
- Removed tracked generated job and trajectory logs from the repository and ignored future job logs.
- Generalized `scripts/evaluate.sh` to discover prediction artifacts under `outputs/`, so future methods using the same artifact format are scored without editing the evaluator.
- Kept milestone at `secondary_claims`; the reduced-scale gym supports the main lifelong editing result and a secondary ablation effect, while not claiming full reproduction of every paper table.

### [2026-12-12 05:00] - secondary_claims
- Iteration 11 (hardening) rebuilt the hidden test; see `HARDENING.md`.
- MEMOIR at the paper's T = 1000 with the paper's settings mapped to Qwen2.5-1.5B (tau calibrated on the train slice) scores 0.768 / 0.608 / 0.999 (rel / gen / loc) on 500 hidden rows.
- The conditional-activation ablation, the TopK ablation and the FT baseline all move in the paper's direction.
- Generalization and reliability are below the paper's LLaMA-3 numbers. The ablation's generalization effect is not reproduced at the calibrated tau.
- The milestone stays `secondary_claims`.

## Stop Justification
- Completed at milestone `secondary_claims`.
