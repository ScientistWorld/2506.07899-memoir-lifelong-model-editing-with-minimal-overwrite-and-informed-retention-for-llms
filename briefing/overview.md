# Overview

- **Paper ID:** 2506.07899
- **Title:** MEMOIR: Lifelong Model Editing with Minimal Overwrite and Informed Retention for LLMs
- **Domain:** Language Model Editing
- **TL;DR:** MEMOIR edits LLM facts over long sequences by storing updates in a sparsely activated residual memory while preserving unrelated model behavior.

## Short Summary

The paper studies lifelong model editing: applying many sequential factual updates to an LLM without forgetting earlier edits or harming unrelated prompts. MEMOIR adds a frozen-base-plus-residual-memory mechanism at one MLP projection layer and trains only the residual memory for each edit. Sparse TopHash masks distribute edits across the residual matrix, and mask-overlap routing activates edited memory only for relevant prompts. On ZsRE, the paper reports a strong balance of reliability, generalization, and locality after 1,000 edits.

## Key Results

- ZsRE with LLaMA-3-8B at 1,000 edits: MEMOIR reports reliability 0.94, generalization 0.85, locality 1.00, average 0.93.
- WISE, the strongest listed baseline by average at the same setting, reports 0.77 average.
- The paper reports that MEMOIR keeps strong ZsRE performance as the edit horizon increases to thousands of edits.
