# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-14 04:48] - method_runs
- GPU job `9e8f6175-007` completed successfully.
- MEMOIR executed sequential residual-memory edits on 5 ZsRE examples and wrote prediction/state artifacts.
- The smoke run achieved reliability 1.00 and generalization 1.00; locality scoring is being revised to preservation relative to pre-edit behavior before claiming `core_claim`.

### [2026-06-14 04:55] - core_claim
- Re-evaluated the completed GPU artifacts with locality defined as preservation of pre-edit unrelated-prompt behavior.
- The 5-edit run scored reliability 1.00, generalization 1.00, locality 1.00, average 1.00.
- No-edit baseline edit/rephrase token accuracy on the same examples was much lower, so the result supports the central benefit-without-locality-regression claim at reduced scale.

### [2026-06-14 05:02] - core_claim_plus
- GPU job `0b4f1884-0b4` completed successfully on 10 sequential ZsRE edits.
- No-edit baseline averaged 0.284 edit token accuracy and 0.296 rephrase token accuracy.
- MEMOIR scored reliability 1.00, generalization 1.00, locality 1.00, average 1.00 on the 10-edit setting.

### [2026-06-14 05:09] - core_claim_plus
- GPU job `ebb1ce53-242` completed successfully on the full compact 24-edit ZsRE stream.
- No-edit baseline averaged 0.355 edit token accuracy and 0.335 rephrase token accuracy.
- MEMOIR scored reliability 1.00, generalization 0.882, locality 1.00, average 0.961.

## Stop Justification
- Stopped at `core_claim_plus`: the actual MEMOIR algorithm runs end to end and supports the central reliability/generalization/locality claim on two additional reduced-scale settings, including the full compact 24-edit stream packaged with the gym. Remaining paper coverage would require adding separate ablation and multi-dataset experiments beyond the current compact environment.
