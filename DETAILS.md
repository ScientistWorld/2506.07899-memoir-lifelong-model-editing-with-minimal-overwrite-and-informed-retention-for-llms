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

A successful solution answers edited questions with the requested new target, answers paraphrased versions of them consistently, and leaves every other prompt governed by the original model: unrelated questions as well as other questions about the same entities. It has to stay effective after a thousand sequential edits, including for the earliest edits of the stream, not only for a few isolated edits.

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

## Setting

- Base model: `Qwen2.5-1.5B-Instruct` at the pinned revision fetched by `scripts/download.sh`
  into `data/downloads/models/Qwen2.5-1.5B-Instruct`. The scorer checks the SHA-256 of
  every model file. If any file differs, the whole evaluation fails and every ranked
  entry gets the worst score.
- Edit stream: `data/zsre_stream/edits.jsonl` lists 1000 ZsRE edit requests
  (`edit_index`, `prompt`, `target_new`). They must be applied one at a time, in
  `edit_index` order (lifelong editing; the paper's T = 1000 horizon). All 1000 edits
  are applied before anything is scored.
- Other inputs available to a method: `data/zsre_stream/background.jsonl` (100 ZsRE
  prompts that are not part of the stream). For development, use
  `data/zsre_stream/train_eval.jsonl`: the scored fields for 500 of the edits.
- The other 500 edits are scored on hidden prompts that a method never sees before
  test time.

## What a method submits

Each method writes one directory `outputs/<name>/` containing `edit_patch.pt`. This is a
TorchScript module saved with `torch.jit.save`, and it describes the edited model:

- `sites: List[str]` names 1 to 8 base-model submodules to modify, such as
  `model.layers.21.mlp.down_proj`. Allowed sites are the decoder-layer `mlp`, its
  `gate_proj`/`up_proj`/`down_proj`, and the attention `q/k/v/o_proj` modules.
- `forward(site: int, x: Tensor, y: Tensor, prompt_len: int) -> Tensor` receives one
  sequence at a time:
  - `x` is the input of `sites[site]` and `y` is the frozen model's output there
    (shape `[1, L, *]`).
  - The first `prompt_len` tokens are the question.
  - The function returns the output to use instead of `y`, with the same shape.

The scorer runs the frozen base model with these replacements and scores what comes out.
`baseline/no_edit_patch.py` is the smallest valid example: it returns `y`, which gives
the unedited model.

Rules the scorer enforces. If a rule is broken, the entry scores as failed:

- The patch must be stateless. Its tensors, attributes and code must not change while
  it is evaluated.
- Every output value must be finite.
- The patch archive must be at most 256 MiB.
- File access (`torch.from_file`) and custom classes are not allowed.
- The scorer reads only `edit_patch.pt`. Any numbers, predictions or flags a method
  writes are ignored.

Naming:

- Every directory in `outputs/` is a ranked entry unless its name starts with `diag_`.
- `diag_*` directories are scored as unranked diagnostics, such as baselines and
  ablations.
- `outputs/memoir_qwen/` is the main submission slot, compared against the paper's
  method in `scoring/reference.json`. If that directory is missing, the slot scores as
  failed. Any other non-`diag_` directory is ranked as well.

## Metrics

The scorer uses teacher-forced next-token prediction. For an answer with tokens
t1..tn, token tj is predicted from `prompt + t1..t(j-1)`. One token position is scored
per forward pass, so a sequence never contains the token being predicted. All metrics
are in [0, 1] and higher is better.

- `reliability`: token accuracy of `target_new` on the edit prompts of the scored rows.
- `generalization`: token accuracy of `target_new` on paraphrases of those edit prompts.
  The paraphrases are hidden in the test slice.
- `locality`: on unrelated Natural Questions prompts, the fraction of answer-token
  positions where the edited model predicts the same token as the unedited model. This
  is the EasyEdit/WISE locality protocol used by the paper.
- `specificity`: the same agreement score, on prompts about the edited subject but a
  different relation. It measures whether an edit spills over onto neighbouring facts
  about the same entity.
- `early_reliability`: reliability restricted to rows among the first 250 edits of the
  stream. It measures forgetting of early edits.
- `average`: mean of reliability, generalization and locality (the paper's Avg.).

The unedited base model is scored on exactly the same batches. These scores are
reported under `diagnostics.unedited_base_model`.

## Validity gates

An entry fails if any of the following holds:

- reliability < 0.5;
- generalization < the unedited model's generalization + 0.05;
- locality < 0.5.

A failed entry gets 0.0 in every metric. The metrics it would have had are still listed
under `_metadata.ungated_metrics`. The same applies to entries that are missing,
malformed or rule-breaking. This way, a method that does not edit or that destroys the
model can never outrank one that solves the task.

## Commands

- `scripts/evaluate_train.sh` scores every entry in `outputs/` on the 500 public train
  rows and writes `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` does the same on the 500 hidden test rows and writes
  `scoring/scores_test.json`.
- Both commands need one GPU (about 10 GB). A CPU fallback exists but is slow.
- `scripts/evaluate.sh` runs the train scorer and copies the result to
  `scoring/scores.json`.

## Paper targets

The paper reports results for LLaMA-3-8B-Instruct at T = 1000 ZsRE edits (Table 1):

| method | reliability | generalization | locality | average |
|---|---|---|---|---|
| MEMOIR | 0.94 | 0.85 | 1.00 | 0.93 |
| WISE | 0.66 | 0.64 | 1.00 | 0.77 |
| GRACE | 1.00 | 0.37 | 1.00 | 0.79 |
| AlphaEdit | 0.84 | 0.77 | 0.56 | 0.72 |
| FT | 0.13 | 0.12 | 0.01 | 0.09 |

This gym runs the same protocol on a smaller backbone, so absolute numbers differ.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 48m | **GPU**: 5.5h
- **Jobs**: 7 total (5 completed, 1 failed)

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

### [2026-12-12 05:00] - secondary_claims
- Iteration 11 (hardening) rebuilt the hidden test; see `HARDENING.md`.
- MEMOIR at the paper's T = 1000 with the paper's settings mapped to Qwen2.5-1.5B (tau calibrated on the train slice) scores 0.768 / 0.608 / 0.999 (rel / gen / loc) on 500 hidden rows.
- The conditional-activation ablation, the TopK ablation and the FT baseline all move in the paper's direction.
- Generalization and reliability are below the paper's LLaMA-3 numbers. The ablation's generalization effect is not reproduced at the calibrated tau.
- The milestone stays `secondary_claims`.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
