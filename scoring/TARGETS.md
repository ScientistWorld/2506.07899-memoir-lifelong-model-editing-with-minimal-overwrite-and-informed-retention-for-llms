# Evaluation Targets

The benchmark targets lifelong factual editing on ZsRE-style question-answer prompts.

## `zsre_qwen_lifelong_edits`

This target measures the paper's main claim: a sequential edit stream should update requested facts, transfer those edits to rephrased questions, and preserve unrelated behavior.

- `reliability`: token accuracy on the edited prompt after the full edit stream.
- `generalization`: token accuracy on a rephrased prompt for the same edited fact.
- `locality`: fraction of unrelated prompts whose post-edit token accuracy is no worse than pre-edit token accuracy.
- `balanced_success`: fraction of edit records that satisfy edit accuracy, rephrase accuracy, and locality preservation together.
- `early_reliability`: edit-prompt token accuracy on the earliest quarter of the edit stream, used to detect forgetting of early edits.
- `edit_loss`: mean target-token loss on edited prompts.
- `rephrase_loss`: mean target-token loss on rephrased prompts.
- `locality_loss_delta`: mean post-minus-pre target loss on unrelated prompts.
- `average`: arithmetic mean of reliability, generalization, and locality.

A successful method must improve reliability and generalization without sacrificing locality.

## `conditional_activation_ablation`

This target measures whether inference-time routing is needed to preserve the balance among the same three metrics. The ablated setting should expose drops in paraphrase transfer or locality when the system cannot selectively match edited knowledge or deactivate memory on unrelated prompts.

- `reliability`: token accuracy on edited prompts.
- `generalization`: token accuracy on rephrased prompts.
- `locality`: preservation rate on unrelated prompts.
- `balanced_success`: fraction of records satisfying all three headline success conditions.
- `early_reliability`: edit-prompt token accuracy on the earliest quarter of the edit stream.
- `edit_loss`: mean target-token loss on edited prompts.
- `rephrase_loss`: mean target-token loss on rephrased prompts.
- `locality_loss_delta`: mean post-minus-pre target loss on unrelated prompts.
- `average`: arithmetic mean of reliability, generalization, and locality.
