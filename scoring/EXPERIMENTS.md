# Experiment Overview

## `zsre_qwen_lifelong_edits` (the only ranked experiment)

This experiment asks whether a frozen language model can take in a long stream of
factual corrections, applied one after another, and come out of it:

- answering every corrected question with the new answer, early corrections included;
- giving that answer to reworded versions of the questions it was never shown;
- behaving exactly as before on everything else, both unrelated questions and other
  questions about the same entities.

The stream holds 1000 corrections (ZsRE), the horizon of the paper's main table. Scoring
starts only after the whole stream has been applied. The hidden test slice scores 500 of
the corrections on prompts the method never sees beforehand. The train slice scores the
other 500 on public prompts.

The metrics fall into two groups:

- Benefit: reliability, generalization, early reliability.
- Constraint: locality, specificity.

The headline `average` combines reliability, generalization and locality. A gate turns
an entry into a failed run if:

- it does not edit (reliability, or generalization gain over the unedited model, too
  low); or
- it damages unrelated behaviour (locality too low).

A failed run then gets the worst value in every metric.

## Diagnostics (not ranked)

These are scored by the same evaluator, listed under `diagnostics`, and never ranked:

- The unedited model. Its locality and specificity are 1.0 by definition, and its
  reliability and generalization measure what the base model already answers.
- A dense fine-tuning-style edit of the same layer.
- An ablated version of the reproduced system.

These show whether the benchmark separates a method that solves the task from a
trivial or partial one.
