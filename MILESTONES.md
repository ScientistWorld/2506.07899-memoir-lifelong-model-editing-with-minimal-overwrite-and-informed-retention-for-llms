# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Not stopped. Resubmitting a larger 64-edit validation job after audit checks passed.
