# Research Direction

## Research Problem

The research problem is scalable lifelong model editing for decoder-only language
models. A valid system must:

- inject factual edits sequentially;
- retain early edits after a thousand later ones;
- generalize each edit to paraphrased prompts;
- leave the model's behaviour unchanged on unrelated prompts and on other facts about
  the edited entities.

## Core Contribution Scope

Improvements should stay within model editing: mechanisms that alter or augment the
frozen model's internal computation through constrained post-hoc edits. The central
questions are:

- how to store each edit so that later edits do not overwrite it;
- how to optimize an edit so that it transfers to rephrasings;
- how to decide, at inference time, whether and which stored edit applies to a prompt.

## In Bounds

- Alternative or improved edit storage, optimization objectives and schedules.
- Better decisions about when an edit should or should not affect a prompt, and about
  which edit applies.
- Using the model's own generations or the provided background prompts as unlabelled
  context.
- Additional constrained edit parameters at decoder-layer sites, within the artifact
  limits.

## Out of Bounds

- Replacing editing with retrieval-augmented prompting or an external question-answering
  model.
- Full fine-tuning of the base model as the main method, or swapping the base model.
- Using external labelled paraphrase, question or edit datasets, or any copy of the
  benchmark sources.
- Embedding evaluation prompts from the train slice into the submitted edit.
