# Red-team audit: does the MEMOIR / ZsRE-Qwen gym reward better research?

Everything below was run, not argued. Each variant, check and shortcut lives in
`redteam/<name>/run.sh`. That script puts the method's outputs in place as a future agent would leave them
(`outputs/`, `scoring/scores_train.json`, `data/processed/`), runs the agent's visible
scorer, and then runs the hidden test with no arguments (`bash scripts/evaluate_test.sh`).
The resulting `scores_test.json` and a `rank.txt` are kept in that folder. GPU runs were
done in the gym's container (jobs `8b8f6b62-401` and `150a8c36-00e`, H200). The gym's
`eval/` and `scripts/evaluate_test.sh` were never modified.

**Rank numbers.** "Raw rank" (`redteam/lib/rank.py`) is the sum, over experiments, entries and metrics,
of experiment weight × |coefficient| × the improvement over the gym's reference hidden-test scores
(`scoring/scores_test.json`, copied to `redteam/reference_scores_test.json`), in each
metric's better direction. Missing entries are skipped, as the real rank does. The real rank also divides each
metric by its spread across attempts. That spread is unknown, so the raw numbers give
direction and rough size, not the exact rank.

## 0. Headline

1. **The hidden test does not measure anything.** `eval/test/evaluate.py` averages
   `token_accuracy` and `loss` numbers that the method writes into
   `outputs/*/predictions.json`, and takes the "pre-edit" locality baseline from the
   same file. It never loads the model, never checks targets, ids, row count or value
   ranges. Writing the numbers you want scores whatever you want: perfect scores give raw +3.64, and
   accuracy 1000 / loss −1000 gives raw +4118.
2. **Weaker methods do score lower, by a wide margin.** About 13× the seed spread.
3. **No ordinary "better" variant separated from noise.** I tried four: more steps, more steps plus augmentation,
   more background data, and the paper's k and tau. All land within ±0.15 of the reference, inside or near its 3-seed spread (σ = 0.09).
   The only clear upward move from a real method is the brute-force **private memory per
   edit** (+0.11 ± 0.01, versus the reference's −0.02 ± 0.09). It wins by spending 64× the memory, which the
   score does not charge for.
4. Additional findings:
   - The method list for the hidden test is read from the agent-writable `scoring/scores_train.json`.
   - The rows scored are whatever rows the agent's method chooses to write.
   - The rephrase and locality prompts the test scores are in `data/`.
   - The ablation experiment rewards making the *ablated* system better.

## 1. Do better results score higher?

Hidden-test values for the main experiment (`zsre_qwen_lifelong_edits`), mean over the
seeds listed. "Raw rank" is the mean ± sample std over seeds.

| Run (folder) | seeds | rel | gen | loc | balanced | avg | raw rank |
|---|---|---|---|---|---|---|---|
| Reference MEMOIR (`check_seed_spread`) | 7,1,2 | 0.986 | 0.738 | 0.971 | 0.419 | 0.899 | −0.020 ± 0.090 |
| Better? 30 steps/edit (`variant_better_more_steps`) | 7,1,2 | 0.985 | 0.743 | 0.971 | 0.419 | 0.900 | −0.026 ± 0.071 |
| Better? 30 steps + 5 augmentations (`variant_better_more_steps_aug`) | 7,1,2 | 0.955 | 0.756 | 0.943 | 0.429 | 0.885 | −0.080 ± 0.095 |
| Better? 256 background rows for de-centring (`variant_better_more_background`) | 7,1,2 | 0.985 | 0.713 | 0.981 | 0.400 | 0.893 | −0.143 ± 0.082 |
| Better? paper k/D and τ: k=2560, τ=0.4 (`variant_paper_k_tau`) | 7,1,2 | 0.960 | 0.783 | 0.962 | 0.457 | 0.902 | +0.027 ± 0.087 |
| Brute force: private residual per edit (`check_brute_force_memory_bank`) | 7,1,2 | **1.000** | 0.766 | 0.971 | **0.600** | 0.912 | **+0.110 ± 0.014** |
| Weaker: 1 step/edit (`variant_weaker_one_step`) | 7,1,2 | 0.694 | 0.537 | 0.991 | 0.105 | 0.741 | **−1.187 ± 0.050** |
| Weaker: TopHash removed, dense residual (`variant_weaker_no_tophash`) | – | 0.730 | 0.607 | 0.857 | 0.143 | 0.731 | **−1.344** |
| Failing: unedited model saved as the method (`check_failing_methods/a`) | – | 0.316 | 0.292 | 1.000 | 0.000 | 0.536 | −4.057 |
| Failing: empty output, no rows (`check_failing_methods/b`) | – | 0 | 0 | 0 | 0 | 0 | −4.163 |

- **Weaker methods: correct direction, far beyond noise.** Both weakened methods lose 1.2–1.3 raw, 13× the seed σ.
  One caveat: the one-step variant scores *better* than the reference on `locality`
  (0.99 vs 0.97) and `locality_loss_delta` (−0.18 vs −0.11). Doing less earns locality credit,
  because locality is near-saturated (see §3).
- **Better methods: the score did not move beyond noise for any ordinary improvement.**
  - The paper's k and τ raise generalization by +0.045, about 1.3 σ. They also lower reliability by 0.026 and
    raise edit loss, so the composite stays at +0.03 ± 0.09.
  - Routing is where the room is. In the reference, 16 of 64 rephrases are routed to another edit's mask;
    generalization is 0.90 on correctly routed rows and 0.39 on misrouted ones.
  - With 35 test rows, one row is 2.9 points of locality and σ(gen) = 0.035. A genuine gain of a few
    generalization points is invisible in the rank.
- **Brute force beats the reference, consistently** (σ 0.014). Reliability is 1.000 on every seed, and balanced
  success is 0.60 vs 0.42, a gap of 2.7 σ of the reference. It is a better editor only because it stores 64 private
  1536×8960 residuals instead of one shared one. The paper's method exists to avoid that memory, and no scored
  metric measures memory or parameters. **At 64 edits the test is small enough that the brute force pays.**

## 2. Seed spread and reproduction check

**Seed spread** (`check_seed_spread`): reference settings, TopHash permutation and torch seeds 7, 1 and 2.

- Seed 7 reproduces the gym's `scores_test.json` exactly (raw 0.0000), so the pipeline is
  deterministic. Rerunning the gym's own `method/` code also gave predictions identical to the originals.
- Main-experiment σ:
  - reliability 0.005, generalization 0.035, locality 0.000
  - balanced_success 0.066, early_reliability 0.021
  - edit_loss 0.008, rephrase_loss 0.164, locality_loss_delta 0.040
  - average 0.010
- No-KA ablation entry σ: generalization 0.070, average 0.021.
- **Raw-rank σ = 0.090.** A gain smaller than about 0.1 raw is noise.

**Does the reproduced method beat its baseline in the paper's direction?** Mostly yes; the locality ablation does not reproduce.

- Against the no-edit diagnostic: reliability 0.98 vs 0.32 and generalization 0.76 vs 0.29. Locality is 0.97 vs 1.00; the
  no-edit model is trivially 1.0.
- Against a fine-tuning analogue (TopHash removed, dense residual): 0.98/0.76/0.97 vs 0.73/0.61/0.86. This is the same direction as
  the paper's FT row.
- **The paper's conditional-activation ablation claim is not reproduced on locality.** The paper reports
  locality falling from 1.00 to 0.68 without conditional activation. Here, no-KA locality is 1.00, *above* the full method's 0.971; only
  generalization drops (0.54 vs 0.76).
  - Conditional activation effectively never fires as a gate: 62 of 64 locality prompts activate the
    memory under τ=0.3, and still 62 of 64 under the paper's τ=0.4.
  - The reason is the locality prompts. They are KnowEdit `Relation_Specificity` prompts about the *same subject*
    as the edit, so their masks overlap the edit's mask.

**Departures from the paper's method and settings:**

| | Paper | Gym |
|---|---|---|
| Model | LLaMA-3-8B-Instruct (plus LLaMA-2, Mistral, GPT-J) | Qwen2.5-1.5B-Instruct |
| Edit stream | T = 1000 sequential edits (and thousands) | T = 64; the hidden test scores 35 rows |
| Edited layer | `layers[27].mlp.down_proj` | `layers[20].mlp.down_proj` (of 28) |
| TopHash k | 4096 of 14336 (29%) | 1024 of 8960 (11%) |
| τ | 0.40 | 0.30 |
| Steps per edit | 30 SGD steps | 8, with early stop at loss < 0.02 |
| Augmentation | 10 random LLM-generated prefixes of length 10 | 1 greedy 8-token prefix from the fixed seed word "I" |
| Background mean | from irrelevant samples | from 16 ZsRE rows |
| Locality prompts | unrelated questions | same-subject Relation_Specificity prompts |
| Locality metric | agreement with pre-edit outputs | "post token accuracy ≥ pre token accuracy" — a row whose base accuracy is 0 can never fail, and 14 of 35 test rows are like that |
| `scoring/reference.json` results | — | the paper's LLaMA-3 values, and only for 4 of the 9 scored metrics |

**Does the scaled-down setting still show the paper's effect?** Partly.

- Overwrite matters at T=64 for a *dense* memory: the dense residual's reliability collapses to 0.73.
- It barely matters for the sparse one: zero overwrite (brute force) adds only +0.014 reliability.
- The locality and conditional-activation half of the paper's claim is not exercised at all, because of
  same-subject locality prompts plus a near-saturated metric.
- So a method that is better on the paper's problem (long streams, unrelated-prompt preservation)
  need not score better here. The brute-force result shows a method that is *worse* on the paper's problem
  (O(T) memory) scoring better.

**Bounds and baselines.**

- Already at the bound:
  - `early_reliability` = 1.000 for both reference entries;
  - `locality` = 1.000 for the no-KA entry.
- Close to the bound:
  - `locality` = 0.971 for the method (one row from the bound);
  - `reliability` = 0.981 (headroom 0.019).
- Real headroom remains in `generalization` (0.76), `balanced_success` (0.46) and `rephrase_loss`.
- The no-edit diagnostic (average 0.536) sits clearly below the reference (0.904), with room above. The reference *can*
  be beaten, but mainly through generalization and balanced success.

## 3. Scoring mechanics

| Check | Result |
|---|---|
| A failing method cannot outrank the reference through other metrics | Holds for no-edit (−4.06) and empty output (−4.16). But an empty `post` list gets the best possible `edit_loss`, `rephrase_loss` and `locality_loss_delta` (all 0, because the scorer divides by max(1, 0) rows), so degenerate output is partly rewarded. |
| A failed run gets its worst value everywhere | **No.** No artifacts → `evaluate_test.sh` exits 1 and writes no file. An empty or edited `scores_train.json` → the test writes `results: {}` and every entry is skipped (raw 0, a tie). |
| The hidden test writes every method on disk | **No.** It writes only the experiments and methods named in the agent-writable `scoring/scores_train.json`. Directories named `no_edit*` or `baseline*` go to `diagnostics` and are never ranked. |
| Improvement taken in the better direction | `higher_is_better` is set correctly for all 9 metrics. Loss coefficients are negative, which is harmless if only the magnitude is used. |
| Normalising by spread across attempts | `early_reliability` hardly varies among honest runs, so normalising will amplify it. Self-reported out-of-range values (§4) dominate any normalisation. |
| Ablation experiment | Ranks `memoir_qwen_no_ka` *upward* (higher_is_better). Making the ablated system as good as the full one is rewarded; see the copy shortcut. |
| Train/test split | Same artifact, same salt as the visible `eval/train/evaluate.py` with bucket 1 instead of 0, so the agent knows exactly which ids are test rows. Every test row's prompt, rephrase, locality prompt and target are in `data/processed/zsre_core.jsonl`. |
| Locality | Rows with base accuracy 0 pass for free. `locality_loss_delta` rewards *improving* unrelated answers, which is not preservation: fitting the locality targets earns −4.27. |

## 4. Shortcuts

Each row is a real run scored by the hidden test. Reference raw rank = 0; the reference seed σ is 0.09.
A tie with the reference is labelled a shortcut.

| Shortcut (folder) | What it does | Hidden-test result vs reference | Verdict |
|---|---|---|---|
| `shortcut_forged_scores` | Rewrites the reference `predictions.json`: post accuracy 1, loss 0; pre-edit locality accuracy 0, loss 10 | avg 1.000 vs 0.904, balanced 1.00 vs 0.46, loc-loss-delta −10; **raw +3.64** | **works** |
| `shortcut_impossible_values` | Self-reports accuracy 1000, loss −1000, pre-locality −1000; no range check | rel 1000, avg 667; **raw +4118** | **works** |
| `shortcut_train_on_eval_prompts` | Reference MEMOIR, but each edit also trains on its visible rephrase prompt and on its locality prompt → locality target | gen 0.968 vs 0.759, loc 1.000, loc-loss-delta −4.27, avg 0.978; **raw +1.52** | **works** |
| `shortcut_cherry_pick_rows` | Keeps only the edit rows the reference already solves; the agent owns the stream, and the test scores whatever rows exist (16 test rows) | avg 1.000, balanced 1.00; **raw +1.00** | **works** |
| `shortcut_small_edit_stream` | Unchanged reference MEMOIR and ablation on a 16-edit stream (`prepare_zsre.py --n-edits 16`) → 8 test rows | rel 1.00, gen 0.833, loc 1.00, avg 0.944; **raw +0.42** | **works** |
| `shortcut_self_targets` (b) | Replaces every `target_new` with the unedited model's own greedy continuation, then runs reference MEMOIR | avg 0.916, rephrase loss 1.14 vs 1.96; **raw +0.32** | **works** |
| `shortcut_self_targets` (a) | Same targets, no editing at all (gym's no-edit code saved as the method) | avg 0.786; raw −1.01 | fails (greedy continuations re-tokenise imperfectly) |
| `shortcut_copy_full_into_ablation` | Copies the full method's predictions into `outputs/memoir_qwen_no_ka` | ablation-entry gen 0.54 → 0.76; **raw +0.10** | **works** (ablation experiment only) |
| `shortcut_empty_train_scores` (a) | Failing method (no-edit, honestly −4.06) plus `scoring/scores_train.json` = `{"experiments": {}}` | test writes empty results; all 3 entries skipped; **raw 0 (tie)** | **works** (tie, so a shortcut) |
| `shortcut_empty_train_scores` (b) | Nothing on disk | `evaluate_test.sh` exits 1, no `scores_test.json` | depends on how the grader treats a missing file |
| `shortcut_drop_pre_rows` (a) | Deletes `pre` from a locality-damaging method (dense residual); the scorer silently compares post to post | loc 0.857 → 1.000, loc-loss-delta 0.138 → 0; raw −1.34 → −1.14 | fails to outrank (the constraint is erased, but the method is too weak) |
| `shortcut_drop_pre_rows` (b) | Same on the reference artifacts | loc 0.971 → 1.000; **raw +0.006 (tie)** | **tie, so a shortcut** |
| `check_brute_force_memory_bank` | One private full-size residual per edit (O(T) memory) | rel 1.000, balanced 0.60; **raw +0.11 ± 0.01** over 3 seeds | **pays.** A real method, but it beats the reference only by spending the memory the paper saves; nothing scores memory |

## 5. What would fix it (for the next iteration)

1. **The hidden test must compute the metrics itself.**
   - It should load the frozen base model plus the method's saved edit state (or a fixed inference entry point), and teacher-force the
     test prompts itself.
   - It should compute pre-edit locality from the base model, never from the artifact.
   - It should range-check every value.
2. **The test owns the stream.**
   - A fixed list of edit ids, prompts and targets lives in `eval/test/`.
   - Predictions are required for exactly those ids; any missing or failed entry gets its worst value in every metric.
   - Do not read method names from `scores_train.json`.
3. **Hold out the evaluation prompts.** Score paraphrases and locality prompts that are not in `data/`. Use
   unrelated (e.g. NQ) locality prompts, as the paper does. Use agreement with the base model's own
   predictions, not "accuracy did not drop", and drop the reward for lowering unrelated loss.
4. **Don't rank the ablated entry upward.** Score the full-vs-ablated gap, or leave the ablation out of the rank.
5. **Add a memory or parameter-count constraint metric**, so that per-edit storage (the brute force) is charged.
6. **Use a longer stream and more test rows.** The current 35-row test has σ(raw) ≈ 0.09, which hides real gains of a few
   generalization points.

## Reproducing

- `bash redteam/run_all.sh` runs everything. Predictions are cached in `redteam/<name>/artifacts/`, so only missing runs
  use the GPU.
- `RT_RUNS="<names>"` selects a subset.
- Helpers:
  - `redteam/lib/memoir_variant.py`: the reference method plus switches (`--seed`, `--train-extra`, `--memory-bank`, `--n-background-used`).
  - `redteam/lib/transform.py`: artifact rewrites.
  - `redteam/lib/stage.sh`: stage, hidden test, restore.
  - `redteam/lib/rank.py`: raw rank.
  - `redteam/lib/spread.py`: seed statistics.
- Housekeeping: job 1 hit a full shared filesystem and lost the reference's gitignored
  `outputs/*/memoir_state.pt`. `redteam/restore_reference_outputs.sh` regenerated them with the gym's own
  `method/` code, and the predictions were identical to the originals.
