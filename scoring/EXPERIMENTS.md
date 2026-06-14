# Experiment Overview

## `zsre_qwen_lifelong_edits`

This experiment checks whether a sequence of factual question-answer edits can be retained after all edits are applied, whether the edited facts transfer to paraphrased questions, and whether unrelated questions avoid degradation after editing.

The local reproduction uses a reduced edit stream and a smaller open decoder model for budget reasons, but the metrics match the paper's main ZsRE evaluation axes: reliability, generalization, locality, and their average.

## `conditional_activation_ablation`

This experiment checks whether the evaluation balance depends on selectively applying edited behavior only when a prompt matches previously edited knowledge. It compares the main edited system against an ablated setting that keeps the edit stream and model fixed but removes that selective inference condition.
