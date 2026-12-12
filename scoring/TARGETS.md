# Evaluation Targets

The benchmark targets lifelong factual editing: 1000 sequential ZsRE edits on
Qwen2.5-1.5B-Instruct, scored after the whole stream has been applied.

## `zsre_qwen_lifelong_edits`

This target covers the paper's main claim (Table 1, T = 1000): edits are absorbed,
transfer to paraphrases, are not forgotten, and leave unrelated behaviour untouched.
All metrics are higher-is-better and lie in [0, 1].

Metrics:

- `reliability` (benefit): teacher-forced token accuracy of the new answer on the edit
  prompts. Paper: MEMOIR 0.94.
- `generalization` (benefit): the same accuracy on hidden paraphrases of the edit
  prompts. Paper: 0.85.
- `locality` (constraint): token agreement with the unedited model on unrelated Natural
  Questions prompts. Paper: 1.00.
- `specificity` (constraint, headroom): the same agreement on other-relation questions
  about the edited subjects, the RippleEdits-style probe of the paper's Appendix B.5.
  The questions are KnowEdit relation-specificity prompts rewritten in ZsRE question
  form.
  The paper reports 0.59 for its method in the T = 100 RippleEdits setting, kept under a
  `_` key in `reference.json`.
- `early_reliability` (benefit): reliability on edits from the first quarter of the
  stream, a forgetting probe (paper Fig. 5).
- `average`: mean of reliability, generalization and locality (the paper's headline
  Avg.).

Rank weights (`reference.json` coefficients):

| metric | coefficient |
|---|---|
| reliability | 1.0 |
| generalization | 1.0 |
| locality | 1.0 |
| specificity | 0.5 |
| early_reliability | 0.25 |
| average | 0.5 |

The three paper axes carry equal weight. Specificity and early reliability are
secondary probes with smaller weights.

Validity gate: an entry fails, and gets 0.0 in every metric, if any of these holds:

- reliability < 0.5;
- generalization < unedited + 0.05;
- locality < 0.5.

## Diagnostics (scored, not ranked)

- `unedited_base_model`: the floor for reliability and generalization. Locality and
  specificity are 1.0 by construction.
- `diag_memoir_no_ka`: the paper's Table 5 ablation without conditional knowledge
  activation. Paper direction: same reliability, lower generalization, much lower
  locality (0.94 / 0.77 / 0.68).
- `diag_ft_residual`: dense fine-tuning-style edit of the same layer. Paper direction:
  FT collapses at T = 1000.
- `diag_no_edit`: identity patch. It must reproduce the unedited model exactly.
