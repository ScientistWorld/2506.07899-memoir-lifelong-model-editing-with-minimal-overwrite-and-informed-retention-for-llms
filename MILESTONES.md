# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
