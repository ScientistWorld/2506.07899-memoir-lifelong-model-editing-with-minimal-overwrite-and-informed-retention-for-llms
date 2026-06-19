#!/usr/bin/env python3
"""Held-out test-slice scorer for method-produced MEMOIR prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SLICE = "test"
SPLIT_DESCRIPTION = "Rows assigned to the held-out slice by a stable id hash."
SPLIT_SALT = "researchgym-zsre-visible-v2"
SPLIT_BUCKET = 1
MAIN_EXPERIMENT = "zsre_qwen_lifelong_edits"
ABLATION_EXPERIMENT = "conditional_activation_ablation"


def stable_row_id(row: dict, fallback: int) -> tuple[int, str]:
    value = row.get("id", fallback)
    if isinstance(value, int):
        return (0, f"{value:020d}")
    return (1, str(value))


def select_rows(rows: list[dict], offset: int) -> list[dict]:
    indexed = sorted(enumerate(rows), key=lambda item: stable_row_id(item[1], item[0]))
    selected = [
        row
        for index, row in indexed
        if split_bucket(row, index) == offset
    ]
    if selected:
        return selected
    return [row for position, (_index, row) in enumerate(indexed) if position % 2 == offset]


def split_bucket(row: dict, fallback: int) -> int:
    _kind, value = stable_row_id(row, fallback)
    digest = hashlib.sha256(f"{SPLIT_SALT}:{value}".encode("utf-8")).digest()
    return digest[0] % 2


def split_artifact(data: dict, offset: int) -> tuple[list[dict], list[dict]]:
    post_rows = select_rows(data["post"], offset)
    pre_source = data.get("pre", data["post"])
    pre_by_id = {
        stable_row_id(row, index): row
        for index, row in enumerate(pre_source)
    }
    pre_rows = [
        pre_by_id.get(stable_row_id(row, index), row)
        for index, row in enumerate(post_rows)
    ]
    return pre_rows, post_rows


def summarize(path: Path, offset: int) -> dict:
    data = json.loads(path.read_text())
    pre_rows, rows = split_artifact(data, offset)
    n = max(1, len(rows))
    reliability = sum(r["edit"]["token_accuracy"] for r in rows) / n
    generalization = sum(r["rephrase"]["token_accuracy"] for r in rows) / n
    locality = (
        sum(
            1.0
            for before, after in zip(pre_rows, rows)
            if after["locality"]["token_accuracy"] >= before["locality"]["token_accuracy"] - 1e-6
        )
        / n
    )
    balanced_success = (
        sum(
            1.0
            for before, after in zip(pre_rows, rows)
            if after["edit"]["token_accuracy"] >= 1.0
            and after["rephrase"]["token_accuracy"] >= 1.0
            and after["locality"]["token_accuracy"] >= before["locality"]["token_accuracy"] - 1e-6
        )
        / n
    )
    early_rows = max(1, n // 4)
    early_reliability = sum(r["edit"]["token_accuracy"] for r in rows[:early_rows]) / early_rows
    edit_loss = sum(r["edit"]["loss"] for r in rows) / n
    rephrase_loss = sum(r["rephrase"]["loss"] for r in rows) / n
    locality_loss_delta = (
        sum(after["locality"]["loss"] - before["locality"]["loss"] for before, after in zip(pre_rows, rows))
        / n
    )
    avg = (reliability + generalization + locality) / 3.0
    return {
        "reliability": reliability,
        "generalization": generalization,
        "locality": locality,
        "balanced_success": balanced_success,
        "early_reliability": early_reliability,
        "edit_loss": edit_loss,
        "rephrase_loss": rephrase_loss,
        "locality_loss_delta": locality_loss_delta,
        "average": avg,
    }


def discover_predictions(outputs_dir: Path) -> dict[str, Path]:
    return {
        path.parent.name: path
        for path in sorted(outputs_dir.glob("*/predictions.json"))
        if path.is_file()
    }


def is_diagnostic_method(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("no_edit") or lowered.startswith("baseline")


def main_methods(predictions: dict[str, Path]) -> list[str]:
    return [
        name
        for name in sorted(predictions)
        if not is_diagnostic_method(name) and not name.lower().endswith("_no_ka")
    ]


def ablation_methods(predictions: dict[str, Path]) -> list[str]:
    return [
        name
        for name in sorted(predictions)
        if not is_diagnostic_method(name)
    ]


def requested_methods(train_scores: Path, predictions: dict[str, Path]) -> dict[str, list[str]]:
    if train_scores.exists():
        data = json.loads(train_scores.read_text())
        experiments = data.get("experiments", {})
        return {
            exp_name: sorted(exp_data.get("results", {}).keys())
            for exp_name, exp_data in experiments.items()
            if isinstance(exp_data, dict)
        }
    return {
        MAIN_EXPERIMENT: main_methods(predictions),
        ABLATION_EXPERIMENT: ablation_methods(predictions),
    }


def summarize_methods(methods: list[str], predictions: dict[str, Path], offset: int) -> dict:
    missing = [method for method in methods if method not in predictions]
    if missing:
        raise SystemExit(
            "Missing prediction artifacts for test methods: "
            + ", ".join(missing)
            + ". Test scoring must cover every method from scoring/scores_train.json."
        )
    return {
        method: summarize(predictions[method], offset)
        for method in methods
    }


def diagnostics(predictions: dict[str, Path], offset: int) -> dict:
    return {
        method: summarize(path, offset)
        for method, path in sorted(predictions.items())
        if is_diagnostic_method(method)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("legacy_args", nargs="*", help="Accepted for compatibility with scripts/evaluate.sh.")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    predictions = discover_predictions(Path(args.outputs_dir))
    if not predictions:
        raise SystemExit(f"No prediction artifacts found under {args.outputs_dir!r}.")

    offset = SPLIT_BUCKET
    methods_by_experiment = requested_methods(Path(args.train_scores), predictions)
    experiments = {
        exp_name: {
            "results": summarize_methods(methods, predictions, offset),
            "_metadata": {
                "slice": SLICE,
                "split": SPLIT_DESCRIPTION,
                "train_scores": str(args.train_scores),
            },
        }
        for exp_name, methods in methods_by_experiment.items()
    }

    scores = {
        "_metadata": {
            "slice": SLICE,
            "outputs_dir": str(args.outputs_dir),
            "train_scores": str(args.train_scores),
        },
        "experiments": experiments,
    }
    diag = diagnostics(predictions, offset)
    if diag:
        scores["diagnostics"] = diag

    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
