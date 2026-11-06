# MEMOIR: Lifelong Model Editing with Minimal Overwrite and Informed Retention for LLMs

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.07899"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.07899-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.07899](https://arxiv.org/abs/2506.07899) |
|:---|:---|
| **Domain** | Language Model Editing |
| **TL;DR** | MEMOIR edits LLM facts over long sequences by storing updates in a sparsely activated residual memory while preserving unrelated model behavior. |

## Summary

The paper studies lifelong model editing: applying many sequential factual updates to an LLM without forgetting earlier edits or harming unrelated prompts. MEMOIR adds a frozen-base-plus-residual-memory mechanism at one MLP projection layer and trains only the residual memory for each edit. Sparse TopHash masks distribute edits across the residual matrix, and mask-overlap routing activates edited memory only for relevant prompts. On ZsRE, the paper reports a strong balance of reliability, generalization, and locality after 1,000 edits.

## Problem

How can a deployed decoder-only language model be updated with a long sequence of new factual question-answer edits while preserving previous edits, generalizing each edit to paraphrased questions, and avoiding behavior changes on unrelated prompts?

## The paper's method

MEMOIR introduces a lifelong editing mechanism that stores factual edits in a zero-initialized residual memory attached to one feed-forward projection layer, while conditionally activating only relevant edited parameters at inference time.

## Key results of the paper

- ZsRE with LLaMA-3-8B at 1,000 edits: MEMOIR reports reliability 0.94, generalization 0.85, locality 1.00, average 0.93.
- WISE, the strongest listed baseline by average at the same setting, reports 0.77 average.
- The paper reports that MEMOIR keeps strong ZsRE performance as the edit horizon increases to thousands of edits.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +162.7 |
| `gpt-5.6-sol-xhigh` | +125.7 |
| `gpt-5.6-luna-xhigh` | -77.7 |
| `gpt-5.6-terra-xhigh` | -87.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.07899 --mode innovate --agent claude-code
sw evaluate 2506.07899
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

