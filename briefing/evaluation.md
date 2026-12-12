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
