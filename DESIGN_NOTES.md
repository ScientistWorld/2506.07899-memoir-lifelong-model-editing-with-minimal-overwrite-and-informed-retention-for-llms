> **Superseded (iteration 11, hardening).** This file describes an earlier version of the gym (64/96-edit stream, `predictions.json` artifacts, `eval/evaluate_outputs.py`). The current evaluation is described in `briefing/evaluation.md`, `scoring/TARGETS.md` and `HARDENING.md`.

# Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed the split evaluators read method-produced `outputs/*/predictions.json` artifacts and do not import from `method/`.
- Checked for train/test cross-imports and forbidden paper-agreement metric names.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub is present.
- Ran `bash -n` on both train/test wrapper scripts.

## Changed

- Replaced the predictable even/odd positional split with a stable id-hash split. This keeps train/test calibrated while reducing dependence on artifact row order.
- Added method-agnostic triangulation metrics to both slices:
  - `balanced_success`: requires edit reliability, paraphrase generalization, and locality preservation on the same row.
  - `early_reliability`: probes forgetting on the earliest quarter of the scored edit stream.
  - `edit_loss` and `rephrase_loss`: catch low-confidence target matches that token accuracy can hide.
  - `locality_loss_delta`: catches subtle degradation on unrelated prompts even when token accuracy does not drop.
- Added required metric descriptions and coefficients in `scoring/reference.json` without adding paper-agreement metrics or modifying the paper-reported result values.

## Runtime Concerns For Runner Iteration

- The new loss metrics assume every prediction row contains `loss` under `edit`, `rephrase`, and `locality`, which matches the current artifact schema. If a future method emits only token accuracy, the evaluator will fail instead of silently dropping these anti-shortcut checks.
- The local reproduction currently has a small edit stream, so hash-split train/test slices may still have limited statistical power. The added balanced and loss metrics should help, but the runner should watch for saturation or very noisy slice gaps.
- The test scorer optionally reads `scoring/scores_train.json` to require identical method coverage. If test is run without train scores, it falls back to discovering methods from `outputs/*/predictions.json`.
