# Scientist Constraints

## Model

Edit `Qwen2.5-1.5B-Instruct` at the revision pinned in `scripts/download.sh`. The
scorers check the hash of every model file and refuse a different model. Gains have to
come from the editing method, not from a larger or different base model.

## Data

- Apply the 1000 edits of `data/zsre_stream/edits.jsonl` one at a time, in `edit_index`
  order.
- An edit may use only its own request (prompt and new answer) and whatever the method
  already holds from earlier edits.
- Inputs a method may use:
  - the edit stream;
  - the 100 prompts in `data/zsre_stream/background.jsonl`;
  - text the base model generates itself.
- `data/zsre_stream/train_eval.jsonl` is for development and model selection only. Its
  paraphrase, locality and specificity prompts must not be written into the submitted
  edit.
- Do not download or use any other copy of ZsRE / KnowEdit, Natural Questions,
  RippleEdits, or other labelled paraphrase or edit data. The hidden test prompts come
  from those sources.

## Artifact

- Submit `outputs/<name>/edit_patch.pt` in the TorchScript interface described in
  `briefing/evaluation.md`.
- The patch must be stateless, read no files, produce finite outputs, and stay within
  256 MiB.
- The paper's method is expected under `outputs/memoir_qwen/`.
- Directories whose names start with `diag_` are diagnostics and are not ranked.

## Evaluation

- `eval/` stays method-agnostic and never imports from `method/`. `eval/train` and
  `eval/test` share no code.
- Scores come only from `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.
  Numbers written by a method are ignored.

## Compliance Checklist

- [ ] Base model is the hash-pinned Qwen2.5-1.5B-Instruct, unmodified.
- [ ] All 1000 edits applied sequentially in stream order before scoring.
- [ ] No external labelled edit, paraphrase or question data, and no copy of the
  benchmark sources.
- [ ] Train-slice evaluation prompts are not embedded in the submitted edit.
- [ ] `edit_patch.pt` follows the interface and limits.
- [ ] Code under `eval/` does not import from `method/`.
