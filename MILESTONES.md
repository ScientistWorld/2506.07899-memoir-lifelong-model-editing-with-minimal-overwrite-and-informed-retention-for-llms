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

## Stop Justification
- Stopped at `secondary_claims`. The packaged gym implements and validates the core MEMOIR method plus a conditional-activation ablation on a reduced but non-trivial ZsRE/Qwen setting. Further progress would require broader datasets or closer full-scale LLaMA-3-8B/1000-edit runs beyond the compact reproduction target.
