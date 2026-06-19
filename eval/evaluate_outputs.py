#!/usr/bin/env python3
"""Score MEMOIR artifacts without importing method code."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memoir", default="outputs/memoir_qwen/predictions.json")
    parser.add_argument("--memoir-no-ka", default="outputs/memoir_qwen_no_ka/predictions.json")
    parser.add_argument("--baseline", default="outputs/no_edit_qwen/predictions.json")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    diagnostics = {}
    if not args.skip_baseline and Path(args.baseline).exists():
        diagnostics["no_edit_qwen"] = summarize(Path(args.baseline))
    results = {}
    if Path(args.memoir).exists():
        results["memoir_qwen"] = summarize(Path(args.memoir))

    experiments = {"zsre_qwen_lifelong_edits": {"results": results}}
    no_ka_path = Path(args.memoir_no_ka)
    if Path(args.memoir).exists() and no_ka_path.exists():
        experiments["conditional_activation_ablation"] = {
            "results": {
                "memoir_qwen": summarize(Path(args.memoir)),
                "memoir_qwen_no_ka": summarize(no_ka_path),
            }
        }

    scores = {"experiments": experiments}
    if diagnostics:
        scores["diagnostics"] = diagnostics
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
