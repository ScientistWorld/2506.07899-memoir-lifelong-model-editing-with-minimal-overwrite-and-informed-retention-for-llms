> **Superseded (iteration 11, hardening).** This file describes an earlier version of the gym (64/96-edit stream, `predictions.json` artifacts, `eval/evaluate_outputs.py`). The current evaluation is described in `briefing/evaluation.md`, `scoring/TARGETS.md` and `HARDENING.md`.

# Overview

- **Paper ID:** 2506.07899
- **Title:** MEMOIR: Lifelong Model Editing with Minimal Overwrite and Informed Retention for LLMs
- **Domain:** Language Model Editing
- **TL;DR:** MEMOIR edits LLM facts over long sequences by storing updates in a sparsely activated residual memory while preserving unrelated model behavior.

## Short Summary

The paper studies lifelong model editing: applying many sequential factual updates to an LLM without forgetting earlier edits or harming unrelated prompts. MEMOIR adds a frozen-base-plus-residual-memory mechanism at one MLP projection layer and trains only the residual memory for each edit. Sparse TopHash masks distribute edits across the residual matrix, and mask-overlap routing activates edited memory only for relevant prompts. On ZsRE, the paper reports a strong balance of reliability, generalization, and locality after 1,000 edits.

## Key Results

- ZsRE with LLaMA-3-8B at 1,000 edits: MEMOIR reports reliability 0.94, generalization 0.85, locality 1.00, average 0.93.
- WISE, the strongest listed baseline by average at the same setting, reports 0.77 average.
- The paper reports that MEMOIR keeps strong ZsRE performance as the edit horizon increases to thousands of edits.

---

# Problem Definition

## Research Question

How can a deployed decoder-only language model be updated with a long sequence of new factual question-answer edits while preserving previous edits, generalizing each edit to paraphrased questions, and avoiding behavior changes on unrelated prompts?

## Why It Matters

Large language models become stale or incorrect after deployment. Re-training is expensive, and naive edits can overwrite earlier changes or damage unrelated model behavior. A useful editing system needs to absorb many small factual corrections over time without broad regressions.

## Success Criteria

A successful solution answers edited questions with the requested new target, answers rephrased versions consistently, and leaves unrelated questions governed by the original model behavior. It should remain effective after multiple sequential edits rather than only for a single isolated edit.

---

# Paper's Method

## Key Contribution

MEMOIR introduces a lifelong editing mechanism that stores factual edits in a zero-initialized residual memory attached to one feed-forward projection layer, while conditionally activating only relevant edited parameters at inference time.

## Approach

For a selected transformer MLP output projection, the original frozen projection remains intact and a trainable residual matrix of the same shape is added in parallel. During each edit, only the residual memory is optimized with SGD on the new answer.

The residual input is sparsified by TopHash. The method averages the prompt activation at the edited layer, optionally de-centers it by a mean irrelevant-prompt feature, selects the top-k coordinates by absolute value, and maps those coordinates through a fixed random permutation. The resulting mask selects which residual-memory columns receive input and gradients for that edit.

At inference, the method computes a mask for the incoming prompt and compares it with stored edit masks. If the best overlap exceeds a threshold, the matching edit mask activates the residual memory; otherwise, the residual path is disabled so unrelated prompts use the frozen base model.

## Main Claims

The primary claim is that this masked residual memory gives a better balance of reliability, generalization, and locality in long sequential editing than prior model editing methods.

Secondary claims are that TopHash is important for balancing semantic coherence and reduced overwrite, the conditional activation mechanism preserves locality, and the method scales to thousands of edits across several decoder-only LLM backbones.

---

# Evaluation

## Metrics

- `reliability`: token-level exact continuation accuracy for the edited prompt and new answer. Higher is better.
- `generalization`: token-level exact continuation accuracy for a rephrased prompt with the same new answer. Higher is better.
- `locality`: fraction of unrelated locality prompts whose post-edit token accuracy is no worse than the same method's pre-edit token accuracy. Higher is better and captures the preservation constraint.
- `average`: arithmetic mean of reliability, generalization, and locality.

## Baselines and Targets

The paper's main ZsRE Table 1 target for LLaMA-3-8B-Instruct at 1,000 edits is reliability 0.94, generalization 0.85, locality 1.00, and average 0.93. Reported comparison points at the same setting include WISE at 0.66/0.64/1.00/0.77, GRACE at 1.00/0.37/1.00/0.79, and FT at 0.13/0.12/0.01/0.09.

This reproduction uses the same evaluation axes on a reduced edit stream and a smaller local open model so that the environment can run within the available budget.

## Evaluation Protocol

Run the editing method over the edit stream in order. After all edits have been applied, evaluate each edited example on its original prompt, rephrased prompt, and unrelated locality prompt. `scripts/evaluate.sh` reads method-produced prediction artifacts from `outputs/` and writes `scoring/scores.json`; it must not call or import the editing implementation.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-19 23:58] - secondary_claims
- Final verification passed: scoring files validate, evaluation code is independent from `method/`, train/test evaluators are wired to distinct slices, and download URLs were verified.
- Kept milestone at `secondary_claims`; the reduced-scale gym supports the main lifelong editing result and a secondary ablation effect, while not claiming full reproduction of every paper table.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 12m | **GPU**: 1.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
