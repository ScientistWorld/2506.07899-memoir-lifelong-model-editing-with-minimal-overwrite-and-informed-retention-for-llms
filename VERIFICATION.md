> **Superseded (iteration 11, hardening).** This file describes an earlier version of the gym (64/96-edit stream, `predictions.json` artifacts, `eval/evaluate_outputs.py`). The current evaluation is described in `briefing/evaluation.md`, `scoring/TARGETS.md` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace already claimed `secondary_claims` and contained a complete reduced-scale MEMOIR reproduction on ZsRE/Qwen artifacts. The claim is justified: the main edited method outperforms the no-edit diagnostic on reliability, generalization, locality preservation, and average score, and the conditional-activation ablation shows a secondary degradation in transfer/average score.

## Issues Found

- Minor: `scripts/evaluate.sh` and `eval/evaluate_outputs.py` were still centered on this reproduction's method names. They scored valid artifacts, but the default interface was less reusable for future scientist methods than it should be.
- Minor: `scoring/EXPERIMENTS.md` and `scoring/DIRECTION.md` contained a few method-specific phrases in otherwise high-level guidance.
- Cosmetic: generated job logs and raw trajectory files were tracked in the repository.
- Cosmetic: unrelated system/workflow files were dirty before verification (`README.md` and `manifest.json`). They are character-special placeholders outside the reproduction gym and were left untouched.

No critical separation, scoring, URL, or train/test issues were found.

## Fixes Applied

- Generalized `scripts/evaluate.sh` and `eval/evaluate_outputs.py` to discover prediction artifacts under `outputs/`, while keeping legacy explicit path arguments available.
- Rephrased the ablation target, experiment description, and research-direction guidance to stay method-agnostic for from-scratch scientist agents.
- Removed tracked generated `jobs/` and `trajectory/` artifacts and added `jobs/` to `.gitignore`.
- Updated `MILESTONES.md`, `PROGRESS.md`, and this verification report with the final state.
- Changed `action.yaml` to `action: done` with milestone `secondary_claims`.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. Evaluation reads method outputs rather than importing method code, scored metrics are scientific quantities rather than paper-deviation targets, and the visible train/test split artifacts are consistent.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale Qwen/ZsRE reproduction; the full paper-scale result matrix is not reproduced.
