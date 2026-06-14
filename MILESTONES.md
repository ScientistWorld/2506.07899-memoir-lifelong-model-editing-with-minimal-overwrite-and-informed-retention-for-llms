# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-14 04:27] - method_runs
- Ran MEMOIR end to end on a 5-edit ZsRE/Qwen smoke setting.
- Verified the residual memory, TopHash masking, sequential SGD edits, and conditional activation path executed without errors.

### [2026-06-14 04:31] - core_claim
- Ran a 10-edit ZsRE/Qwen setting with a no-edit baseline.
- MEMOIR achieved reliability 1.00, generalization 1.00, locality 1.00, clearly improving edit and rephrase accuracy over the no-edit baseline while preserving unrelated prompts.

### [2026-06-14 04:34] - core_claim_plus
- Ran the compact 24-edit stream.
- MEMOIR achieved reliability 1.00, generalization 0.882, locality 1.00, average 0.961, supporting the lifelong editing claim on an additional setting.

### [2026-06-14 04:49] - secondary_claims
- Added and ran the paper's conditional-activation ablation on the compact 24-edit ZsRE/Qwen stream.
- The ablation preserved edited-prompt reliability but reduced rephrase generalization from 0.882 to 0.614 and average score from 0.961 to 0.871, supporting the paper's claim that inference-time mask matching is important.
- The reduced setting did not reproduce the paper's locality drop for this ablation; locality preservation remained 1.00 under the compact Qwen preservation metric.

## Stop Justification
- Completed at milestone `secondary_claims`.
