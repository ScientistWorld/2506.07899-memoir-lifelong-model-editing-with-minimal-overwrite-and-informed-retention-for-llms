# Evaluation

## Metrics

- `reliability`: token-level exact continuation accuracy for the edited prompt and new answer. Higher is better.
- `generalization`: token-level exact continuation accuracy for a rephrased prompt with the same new answer. Higher is better.
- `locality`: fraction of unrelated locality prompts whose post-edit token accuracy is no worse than the same method's pre-edit token accuracy. Higher is better and captures the preservation constraint.
- `average`: arithmetic mean of reliability, generalization, and locality.

## Baselines and Targets

The paper's main ZsRE Table 1 target for LLaMA-3-8B-Instruct at 1,000 edits is reliability 0.94, generalization 0.85, locality 1.00, and average 0.93. Reported comparison points at the same setting include WISE at 0.66/0.64/1.00/0.77, GRACE at 1.00/0.37/1.00/0.79, and FT at 0.13/0.12/0.01/0.09.

This reproduction uses the same evaluation axes on a reduced edit stream and a smaller local open model so that the environment can run within the available budget.

## Evaluation Protocol

Run the editing method over the edit stream in order. After all edits have been applied, evaluate each edited example on its original prompt, rephrased prompt, and unrelated locality prompt. `scripts/evaluate.sh` reads method-produced prediction artifacts from `outputs/` and writes `scoring/scores.json`; it must not call or import the editing implementation.
