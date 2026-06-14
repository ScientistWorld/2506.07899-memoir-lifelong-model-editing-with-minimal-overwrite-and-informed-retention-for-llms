# Research Direction

## Research Problem

The research problem is scalable lifelong model editing for decoder-only language models. A valid system must sequentially inject factual edits, retain earlier edits after later ones, generalize edits to paraphrased prompts, and preserve behavior on unrelated prompts.

## Core Contribution Scope

Improvements should stay within model editing methods that alter or augment the model's internal behavior under constrained post-hoc edits. The central question is how to allocate, optimize, retrieve, or route edited knowledge without full retraining or unrelated behavior collapse.

## In Bounds

- Alternative sparse memory allocation or masking strategies.
- Improved edit optimization objectives or schedules.
- Better edit retrieval, routing, or deactivation rules.
- Additional lightweight edit parameters that preserve the base model as the primary decoder.

## Out of Bounds

- Replacing editing with retrieval-augmented prompting.
- Full supervised fine-tuning of all model weights as the main method.
- Training a separate question-answering model to answer edited facts.
- Changing to a substantially larger base model to obtain gains unrelated to the editing method.
