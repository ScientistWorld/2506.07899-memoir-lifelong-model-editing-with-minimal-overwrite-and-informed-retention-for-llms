# Experiment Overview

## `zsre_qwen_lifelong_edits`

This experiment checks whether a sequence of factual question-answer edits can be retained after all edits are applied, whether the edited facts transfer to paraphrased questions, and whether unrelated questions avoid degradation after editing.

The local reproduction uses a reduced edit stream and a smaller open decoder model for budget reasons, but the metrics match the paper's main ZsRE evaluation axes: reliability, generalization, locality, and their average.

## `conditional_activation_ablation`

This experiment checks whether the complete edited system is necessary to keep factual updates, paraphrase transfer, and unrelated-prompt preservation in balance. It compares the full submitted variant against an ablated variant on the same model and edit stream.
