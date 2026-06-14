# Scientist Constraints

## Model

Use the same base decoder model path, `data/downloads/models/Qwen2.5-1.5B-Instruct`, for comparisons against the packaged scores. The paper's claim concerns editing behavior, not gains from swapping to a larger or more capable base model.

## Data

Use the processed ZsRE stream produced by `data/prepare_zsre.py` from the KnowEdit ZsRE file. Do not add external labeled edit examples or train on the evaluation targets outside the sequential edit procedure.

## Evaluation

Keep `eval/` method-agnostic. `scripts/evaluate.sh` must read prediction artifacts from `outputs/*/predictions.json` and must not import from `method/` or rerun an editing algorithm.

## Compliance Checklist

- [ ] Base model is `data/downloads/models/Qwen2.5-1.5B-Instruct`.
- [ ] Edit and background rows come from the provided ZsRE preparation script.
- [ ] No external labeled edit dataset is used.
- [ ] Outputs follow the existing `predictions.json` schema.
- [ ] Evaluation code under `eval/` does not import from `method/`.
