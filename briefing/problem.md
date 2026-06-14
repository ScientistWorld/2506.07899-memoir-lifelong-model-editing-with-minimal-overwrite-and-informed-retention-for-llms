# Problem Definition

## Research Question

How can a deployed decoder-only language model be updated with a long sequence of new factual question-answer edits while preserving previous edits, generalizing each edit to paraphrased questions, and avoiding behavior changes on unrelated prompts?

## Why It Matters

Large language models become stale or incorrect after deployment. Re-training is expensive, and naive edits can overwrite earlier changes or damage unrelated model behavior. A useful editing system needs to absorb many small factual corrections over time without broad regressions.

## Success Criteria

A successful solution answers edited questions with the requested new target, answers rephrased versions consistently, and leaves unrelated questions governed by the original model behavior. It should remain effective after multiple sequential edits rather than only for a single isolated edit.
