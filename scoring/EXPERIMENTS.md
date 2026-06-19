# Experiment Overview

## `zsre_qwen_lifelong_edits`

This experiment checks whether a sequence of factual question-answer edits can be retained after all edits are applied, whether the edited facts transfer to paraphrased questions, and whether unrelated questions avoid degradation after editing.

The local reproduction uses a reduced edit stream and a smaller open decoder model for budget reasons, but the metrics match the paper's main ZsRE evaluation axes: reliability, generalization, locality, and their average.

## `conditional_activation_ablation`

This experiment checks whether edit effects are applied appropriately to related prompts while being withheld from unrelated prompts. It compares the main edited system against an ablated setting on the same model and edit stream, so the result isolates whether the system can preserve the balance between factual updates, paraphrase transfer, and unrelated-prompt behavior.
