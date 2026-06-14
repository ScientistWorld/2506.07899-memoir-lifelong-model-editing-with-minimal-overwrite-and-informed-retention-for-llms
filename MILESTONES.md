# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-14 04:30] - none
- Read the MEMOIR paper and inspected the official implementation to identify the residual-memory, TopHash masking, and conditional activation steps.
- Implemented a compact Qwen-based MEMOIR reproduction, ZsRE preprocessing, method-agnostic evaluator, scripts, environment setup, and paper-reported reference metrics.
- Local static validation passes; a GPU smoke job is being submitted to verify the method runs end to end before claiming `method_runs`.

## Stop Justification
- Not stopped.
