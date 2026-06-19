#!/usr/bin/env python3
"""Score method-produced prediction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = data["post"]
    pre_rows = data.get("pre", rows)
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
            if after["edit"]["token_accuracy"] >= 0.999
            and after["rephrase"]["token_accuracy"] >= 0.999
            and after["locality"]["token_accuracy"] >= before["locality"]["token_accuracy"] - 1e-6
        )
        / n
    )
    early_count = max(1, n // 4)
    early_reliability = sum(r["edit"]["token_accuracy"] for r in rows[:early_count]) / early_count
    edit_loss = sum(r["edit"]["loss"] for r in rows) / n
    rephrase_loss = sum(r["rephrase"]["loss"] for r in rows) / n
    locality_loss_delta = (
        sum(after["locality"]["loss"] - before["locality"]["loss"] for before, after in zip(pre_rows, rows)) / n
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


def summarize_methods(methods: list[str], predictions: dict[str, Path]) -> dict:
    return {
        method: summarize(predictions[method])
        for method in methods
        if method in predictions
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--memoir", help="Legacy explicit main-method artifact path.")
    parser.add_argument("--memoir-no-ka", help="Legacy explicit ablation artifact path.")
    parser.add_argument("--baseline", help="Legacy explicit diagnostic artifact path.")
    args = parser.parse_args()

    predictions = discover_predictions(Path(args.outputs_dir))
    if args.memoir and Path(args.memoir).exists():
        predictions["memoir_qwen"] = Path(args.memoir)
    if args.memoir_no_ka and Path(args.memoir_no_ka).exists():
        predictions["memoir_qwen_no_ka"] = Path(args.memoir_no_ka)
    if args.baseline and Path(args.baseline).exists():
        predictions["no_edit_qwen"] = Path(args.baseline)
    if not predictions:
        raise SystemExit(f"No prediction artifacts found under {args.outputs_dir!r}.")

    diagnostics = {}
    for name, path in sorted(predictions.items()):
        if is_diagnostic_method(name):
            diagnostics[name] = summarize(path)

    experiments = {
        "zsre_qwen_lifelong_edits": {
            "results": summarize_methods(main_methods(predictions), predictions)
        },
        "conditional_activation_ablation": {
            "results": summarize_methods(ablation_methods(predictions), predictions)
        },
    }

    scores = {"experiments": experiments}
    if diagnostics:
        scores["diagnostics"] = diagnostics
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
