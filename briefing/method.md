# Paper's Method

## Key Contribution

MEMOIR introduces a lifelong editing mechanism that stores factual edits in a zero-initialized residual memory attached to one feed-forward projection layer, while conditionally activating only relevant edited parameters at inference time.

## Approach

For a selected transformer MLP output projection, the original frozen projection remains intact and a trainable residual matrix of the same shape is added in parallel. During each edit, only the residual memory is optimized with SGD on the new answer.

The residual input is sparsified by TopHash. The method averages the prompt activation at the edited layer, optionally de-centers it by a mean irrelevant-prompt feature, selects the top-k coordinates by absolute value, and maps those coordinates through a fixed random permutation. The resulting mask selects which residual-memory columns receive input and gradients for that edit.

At inference, the method computes a mask for the incoming prompt and compares it with stored edit masks. If the best overlap exceeds a threshold, the matching edit mask activates the residual memory; otherwise, the residual path is disabled so unrelated prompts use the frozen base model.

## Main Claims

The primary claim is that this masked residual memory gives a better balance of reliability, generalization, and locality in long sequential editing than prior model editing methods.

Secondary claims are that TopHash is important for balancing semantic coherence and reduced overwrite, the conditional activation mechanism preserves locality, and the method scales to thousands of edits across several decoder-only LLM backbones.
