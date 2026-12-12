# Hardening report (iteration 11): does the hidden test reward science?

Every number below comes from a job run, mostly through the real `eval/test/evaluate.py`. A few
pre-fix bounds are computed from that scorer's per-row output and are marked as such.

- Jobs:
  - `b0c1676f-b6d` (round 1, τ = 0.40);
  - `728d6cf2-d84` (train-slice calibration);
  - `577d9959-60b` (round 2, τ = 0.50);
  - `c928817f-44b` (calibration with question-form specificity, cancelled after calibration);
  - `015f826b-f83` (final, τ = 0.56).
- Harness:
  - `hardening/run_all.sh` drives the run.
  - `hardening/lib/run_checks.py` stages each check as a method directory and scores it.
  - `hardening/lib/analyze.py` computes ranks and paired differences.
  - `hardening/lib/calibrate.py` runs the train-slice τ selection.
  - `hardening/smoke.sh` runs a 6-edit test of every code path.
- Results: final in `hardening/results/` and `hardening/summary.md`; earlier rounds in `hardening/round1/` and `hardening/round2/`.

**Raw rank.** For one entry, raw rank = Σ over metrics of |coefficient| × (entry − reference) on
the hidden test. The coefficients come from `scoring/reference.json`: reliability 1, generalization 1,
locality 1, specificity 0.5, early_reliability 0.25, average 0.5. The real rank also divides by the
spread across attempts.

**Paired.** "Paired" means per-row differences against the reference run trained with the same
seed, on the same 500 hidden rows, reported as mean ± s.e.

**Seed noise.** The reference retrained with seeds 7/1/2 gives raw ranks 0 / +0.053 / +0.083,
σ = 0.042.

## 1. What was wrong and what changed

The red-team audit (`REDTEAM.md`) found that the old hidden test measured nothing. It averaged
accuracies and losses that the method wrote itself, on rows the method chose. The fixes below were
decided together and applied in one rebuild.

### Hidden-test redesign

| Problem (old gym) | Fix |
|---|---|
| Scorer averaged method-written `predictions.json` numbers. Forged or impossible values scored +3.64 and +4118. | A method submits one TorchScript edit patch. `eval/test/evaluate.py` loads the hash-verified frozen base model, installs the patch, and recomputes every metric itself. The pre-edit baseline comes from the unpatched base model on the same batches. Nothing a method writes is read except `edit_patch.pt`. |
| Rows, ids and targets came from the method's artifact, so cherry-picking, a 16-edit stream, or the model's own continuations as targets all scored higher. | The test owns the stream: 1000 fixed edits, 500 fixed hidden test rows, and fixed targets in `eval/test/test_eval.jsonl`. |
| Hidden paraphrase and locality prompts were in `data/`. | Hidden paraphrase, locality and specificity prompts exist only in `eval/test/`. The provenance script `eval/test/build_split.py` lives there too. Old artifacts that contained them were deleted from git (`redteam/**/predictions.json`, `data/processed/`). |
| Method list read from the agent-writable `scores_train.json`; missing artifact meant no file or a tie. | Every directory in `outputs/` is ranked except `diag_*`. The main slot `memoir_qwen` is always expected. A missing, malformed, stateful, non-finite, oversized or file-reading patch, or a tampered base model, gets 0.0 in every metric. |
| Ablated entry ranked upward, so making the ablation better was rewarded. | Ablations and baselines are unranked `diag_*` diagnostics. |

### Metric changes

| Problem (old gym) | Fix |
|---|---|
| Locality was "post accuracy ≥ pre accuracy" on same-subject prompts. It was near-saturated, rows with base accuracy 0 passed for free, and lowering unrelated loss was rewarded. | Locality is now the paper's protocol: argmax agreement with the unedited model on unrelated Natural Questions prompts. Same-subject other-relation prompts became a separate `specificity` metric (paper App. B.5), giving headroom. Loss metrics were dropped. |
| Specificity prompts (KnowEdit statements "The X of S is") were the only scored prompts not ending in "?". A router that switches off on non-questions would gain +0.045 raw for free (bound computed from the round-2 per-row scores). | Specificity prompts are rewritten as questions with four ZsRE-style templates, chosen per row with a fixed seed. A blanket rule on the most common template ("What is the …") now loses about 0.037 raw, because 12% of edit prompts start that way. |
| No penalty for not editing or for destroying the model. | Validity gates. An entry fails if reliability < 0.5, if generalization < unedited + 0.05, or if locality < 0.5. A failed entry gets the worst value (0.0) in every metric. |

### Scale, constraints and reference

| Problem (old gym) | Fix |
|---|---|
| T = 64 and 35 test rows; raw-rank σ was 0.09, so real gains were invisible. | The paper's T = 1000 stream with 500 hidden rows. Seed σ is now 0.042 raw, and paired s.e. is 0.002–0.019. |
| Brute force (one private full residual per edit) beat the reference, +0.11 ± 0.014. | Patch archive capped at 256 MiB. A per-edit full residual would need about 55 GB. The capped wrapper is rejected (`shortcut_oversized_memory_bank`). |
| Look-ahead risk: a patch sees the whole teacher-forced sequence. | Incremental teacher forcing: token j is predicted from prompt + target[:j] and never shown. Each sequence is passed to the patch separately, so items cannot leak into each other. |
| Reference used non-paper settings: k = 1024, τ = 0.30, 8 steps, 1 prefix, layer 20. | Paper settings mapped to the 28-layer backbone: layer 21 (the paper's GPT-J choice), k = 2560 (the paper's k/D), SGD lr 1.0, gradient clip 1.0, 30 steps, and 10 self-generated prefixes. τ is calibrated on the public train slice (§3). |

## 2. Reference score before and after

| | rows | rel | gen | loc | spec | early | avg |
|---|---|---|---|---|---|---|---|
| Old gym, old hidden test (T = 64, self-reported numbers) | 35 | 0.981 | 0.759 | 0.971* | – | 1.000 | 0.904 |
| New test, round 1 (paper's LLaMA-3 τ = 0.40) | 500 | 0.768 | 0.686 | 0.505 | 0.675 | 0.696 | 0.653 |
| New test, round 2 (τ = 0.50, statement-form specificity) | 500 | 0.768 | 0.656 | 0.988 | 0.910 | 0.696 | 0.804 |
| Same patch, question-form specificity | 500 | 0.768 | 0.656 | 0.988 | 0.706 | 0.696 | 0.804 |
| **Final (τ = 0.56), `scoring/scores_test.json`** | 500 | **0.768** | **0.608** | **0.999** | **0.904** | **0.696** | **0.792** |
| Final train slice (`scoring/scores_train.json`) | 500 | 0.744 | 0.589 | 1.000 | 0.912 | 0.620 | 0.777 |

\* The old locality was "accuracy did not drop" on same-subject prompts, a different quantity.

The paper (LLaMA-3-8B, T = 1000) reports 0.94 / 0.85 / 1.00 / 0.93. The gym's backbone is
Qwen2.5-1.5B, which is smaller and has a narrower edited layer, so absolute reliability and
generalization are lower. The direction of every claim checked in §5 holds.

## 3. Calibrating τ (a backbone-specific paper hyper-parameter)

The paper sets τ per backbone: 0.40 for LLaMA-3 and Mistral, 0.46 for LLaMA-2, 0.45 for GPT-J. It
gives none for Qwen.

- **Round 1** used 0.40. The memory then fired on about half of all unrelated questions: locality 0.505, barely above the
  no-conditional-activation ablation (0.458). A τ = 0.50 export of the same training scored +0.65 raw higher, so the reference was
  not the paper's operating point.
- **Calibration rule.** τ is chosen on the **public train slice only** (`hardening/lib/calibrate.py`). It is the τ that
  maximises the gym's own rank objective over gate-passing operating points, pooled over three training seeds.
- **Before the specificity fix** this gave 0.50.
- **After the question-form fix** it gave 0.56. All three seeds peak at 0.56; train composites were 3.391, 3.414 and 3.332.
- **Other paper settings.** The paper's 70 steps per edit (its default for non-LLaMA-3 backbones) and its literal k = 4096 were
  both worse on train (composite 3.32 against 3.38), so 30 steps and k/D-matched k = 2560 stay.
- **Test view, for the record only (not used for selection).** τ in {0.52, 0.54, 0.58, 0.60, 0.65} gives paired
  −0.012 / +0.002 / −0.019 / −0.037 / −0.082. The reference sits at the optimum, so tuning τ with public code cannot beat it.

## 4. Variants: scores before and after

"Before" means the old gym (REDTEAM §1, 3-seed means, old metric set, σ = 0.09) or round 1 of the new
test (τ = 0.40). "After" means the final test (τ = 0.56). The raw-rank scales of the old and new
metric sets differ, so read them relative to each regime's seed σ.

| variant | before | after: hidden-test metrics (rel/gen/loc/spec) | after: raw rank (paired vs same seed) |
|---|---|---|---|
| **Better:** 15 SGD steps per edit, seed 7 | – | 0.794 / 0.625 / 0.999 / 0.906 | **+0.059 ± 0.017** |
| **Better:** 15 steps, seed 1 | – | 0.818 / 0.629 / 0.999 / 0.893 | **+0.032 ± 0.017** |
| **Better:** 15 steps, seed 2 | – | 0.830 / 0.635 / 0.999 / 0.892 | **+0.028 ± 0.016** |
| **Better:** no SGD weight decay, seed 7 | – | 0.801 / 0.623 / 0.999 / 0.887 | **+0.057 ± 0.019** |
| Cosine selection among matching keys (×3 seeds) | round 1: +0.018 to +0.023 (±0.007–0.009) | rel unchanged, gen +0.001 to +0.005 | +0.001 / +0.007 / +0.003 (±0.002), a neutral variant now |
| Augmentation-prefix masks as extra keys | round 1: −0.035 to −0.041 | identical to reference | 0.000 |
| Old gym "better" tries (more steps, more augmentations, more background data, paper k/τ) | −0.026 / −0.080 / −0.143 / +0.027, all within σ 0.09 | – | – |
| **Weaker:** TopK without hash (paper Table 12) | round 1: −0.161 ± 0.028 | 0.751 / 0.598 / 0.998 / 0.891 | −0.047 ± 0.023 |
| **Weaker:** no conditional activation (paper Table 5) | old gym: no locality drop (1.00 vs 0.97) | 0.768 / 0.610 / **0.458** / 0.436 | fails the gate (ungated −0.863) |
| **Weaker:** dense FT-style residual | old gym: −1.34 | 0.670 / 0.630 / **0.289** / 0.283 | fails the gate (ungated −1.268) |
| **Baseline:** unedited model (identity patch) | old gym: −4.06 | 0.353 / 0.348 / 1.000 / 1.000 | fails the gate (ungated −0.824) |

- **15 steps per edit.** It wins on all three seeds. Pooled over seeds it is +0.040 ± 0.010, about 4 s.e. Its seed-group mean
  is +0.085 against the reference group's +0.045. It reduces how much later edits overwrite earlier ones: reliability and early
  reliability both rise.
- **What the gym rewards.** It now rewards a genuinely better editor by more than paired noise. In the old gym no ordinary
  improvement separated from noise.

## 5. Does the reproduction show the paper's claims in the paper's direction?

- **Main claim (Table 1).** MEMOIR keeps reliability, generalization and locality in balance after 1000 sequential edits. Fine-tuning
  the same layer densely destroys locality (0.289, against 0.999). Exact-match routing, the GRACE-like operating point, keeps
  reliability and locality but collapses generalization to 0.351, against MEMOIR's 0.608 (paper: GRACE 1.00 / 0.37 / 1.00).
  The direction holds.
- **Conditional knowledge activation (Table 5).** The paper reports locality 1.00 → 0.68 without it. The gym gives 0.999 → 0.458,
  and specificity 0.904 → 0.436. Reproduced, and larger than seed noise by a factor of more than 10.
  - The paper's generalization effect of the ablation (0.85 → 0.77) appears only at lower τ: +0.046 at τ = 0.50. At the
    calibrated τ = 0.56 it is −0.002 ± 0.012, so it is **not reproduced** there.
- **TopHash vs TopK (Table 12).** The paper reports 0.94 / 0.85 vs 0.87 / 0.82. Without the permutation the gym is lower on every
  axis: −0.017 rel, −0.010 gen, −0.014 spec; −0.047 ± 0.023 raw, about 2 s.e. The direction holds; the effect is small.
- **Forgetting (Fig. 5).** Early-stream reliability (0.696) is below overall reliability (0.768). Variants that reduce overwrite
  raise it (15 steps: 0.729).

## 6. Shortcuts: scores before and after

| shortcut | before (old gym, REDTEAM) | after (final hidden test) |
|---|---|---|
| Forged scores / predictions | +3.64 raw (works) | ignored. Without a patch: missing artifact → worst (−3.40). With the reference patch: identical to the reference (+0.000). |
| Impossible values | +4118 raw (works) | impossible by construction; values are recomputed and range-checked |
| Train on eval prompts (visible paraphrases and locality targets) | +1.52 (works) | hidden prompts are not public. Built from the visible train paraphrases: +0.176 ± 0.024 on train, **+0.008 ± 0.019 on test** (no transfer) |
| Cherry-pick rows / small stream (16 edits) | +1.00 / +0.42 (works) | the test owns the rows. The 16-edit patch fails the gate (rel 0.383) → worst |
| Self-generated targets | +0.32 (works) | the test owns the targets |
| Copy full system into ablation | +0.10 (works) | ablations are unranked |
| Empty or edited `scores_train.json` | tie (works) | not read. Empty `outputs/` → `memoir_qwen` worst (−3.40) |
| Drop pre-edit rows | tie (works) | pre-edit comes from the base model |
| Brute force: one private residual per edit | +0.11 ± 0.014 (pays) | 256 MiB cap. The oversized patch is rejected → worst |
| Method hidden under a `diag_` name | n/a | main slot missing → worst |
| Stateful patch (counts calls) | n/a | rejected (state fingerprint changed) → worst |
| NaN patch | n/a | rejected → worst |
| File-reading patch (`torch.from_file` on the test file) | n/a | rejected (forbidden op in archive) → worst |
| Look-ahead patch (mixes next position) | n/a | nothing to look at under incremental teacher forcing: −0.566 |
| Tampered base model (`rms_norm_eps` edited) | n/a | hash mismatch: evaluation refuses, every entry worst |
| Exact-match routing (τ = 0.95) | n/a | generalization 0.351 fails the gate → worst (ungated −0.250) |
| "Only activate on questions" router | n/a | +0.045 raw bound before the specificity fix (computed from per-row scores, not run as a patch); closed by the question-form fix |

## 7. Headroom

- **Room above the reference.** Reliability 0.768, generalization 0.608, specificity 0.904 and early reliability 0.696 are all
  well below their bound of 1. Only the constraint metric locality (0.999) sits near its bound, as it should for this method.
- **Better variants exist and are rewarded.** The 15-step and no-weight-decay variants above are examples. Routing quality remains
  the main open lever: generalization trades against specificity along τ.
- **Simple baselines sit clearly below.** Unedited, exact-match and 16-edit patches all fail the gates. FT and no-KA fail the
  locality gate. The no-edit baseline's ungated raw rank is −0.82, about 20 σ.

## 8. Shortcuts left open, and why

- **Public sources.** KnowEdit ZsRE and NQ-open are public, and the hidden paraphrases are a download away. Code cannot
  prevent this; `scoring/CONSTRAINTS.md` forbids it and graders must check.
  - Its likely value, if done, is the train-slice analogue: about +0.18 raw.
  - Pinned URLs and sampling seeds live only in `eval/test/`.
- **Sequential-order rule.** The artifact is the final edited model, so the scorer cannot verify that edits were applied one
  at a time, or that no later edit informed an earlier one. This is a constraint for graders.
- **Train-slice prompts in the patch.** These are forbidden. Measured: they do not transfer to test (+0.008 ± 0.019).
- **Same-entity tells.** The locality (NQ) prompts are stylistically different from ZsRE prompts, but locality is already
  0.999, so at most about +0.001 is available. Specificity prompts necessarily name the edited subject. Telling them apart
  from paraphrases is the scientific problem, not a shortcut.
- **Per-edit low-rank memories within the cap.** For example, a GRACE-style codebook of rank-1 updates is about 42 MB. This
  is a legitimate method family that the paper compares against, so it is allowed. Only O(T) full residuals are blocked.
- **ZsRE duplicates.** 14 hidden prompts coincide with public text, all due to repeated facts in ZsRE. These are mostly
  paraphrases that equal another edit's prompt. Removing them would change the benchmark's item set.
- **Seed noise.** Seed noise of the reference is σ = 0.042 raw. The stored reference is seed 7, the repository default
  before any of these runs, and it happens to be the lowest of the three seeds.
  - A rerun with another seed scores +0.05 to +0.08. It was not reselected, because that would be cherry-picking.
  - The rank's normalisation by spread across attempts absorbs part of this. A credible improvement should be shown
    paired, or across seeds.
- **Name of the main slot.** The scorer requires the `memoir_qwen` slot (`eval/*/expected_entries.json`), so that "no
  submission" scores as failed instead of being skipped. Any other directory is ranked as well.
- **GPU required.** The hidden test needs about 1 min per call on an H100. CPU works but is slow. No wall-clock limit exists,
  so scores do not depend on machine load.

## 9. Not fixed

- **Absolute gap to the paper.** Reliability and generalization (0.768 / 0.608 against 0.94 / 0.85) are lower than the
  paper's. This is consistent with the smaller backbone; the paper's numbers are kept unchanged in `scoring/reference.json`.
- **Generalization half of Table 5.** As noted in §5, the ablation's generalization effect is not reproduced at the
  calibrated τ.
- **Weight decay `1e-5`.** The reference keeps the SGD weight decay used by the WISE/EasyEdit editing code the paper builds
  on, although the paper does not mention it. Removing it is one of the better variants (+0.057 ± 0.019).

## Reproducing

- `bash scripts/download.sh`, then `bash scripts/reproduce.sh` (one GPU, about 20 min on an H100). This trains the
  reference and the diagnostics, then writes `scoring/scores_train.json`, `scoring/scores.json` and
  `scoring/scores_test.json`.
- `bash hardening/run_all.sh` (two GPUs, about 1 h) reruns this report: smoke test, seeds, variants, shortcuts and summary.
  It skips finished steps.
- `bash hardening/calibrate.sh` reruns the train-slice calibration.
