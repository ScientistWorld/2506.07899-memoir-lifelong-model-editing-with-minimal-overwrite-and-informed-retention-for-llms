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
    avg = (reliability + generalization + locality) / 3.0
    return {
        "reliability": reliability,
        "generalization": generalization,
        "locality": locality,
        "average": avg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memoir", default="outputs/memoir_qwen/predictions.json")
    parser.add_argument("--baseline", default="outputs/no_edit_qwen/predictions.json")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--include-baseline", action="store_true")
    args = parser.parse_args()

    results = {}
    if args.include_baseline and Path(args.baseline).exists():
        results["no_edit_qwen"] = summarize(Path(args.baseline))
    if Path(args.memoir).exists():
        results["memoir_qwen"] = summarize(Path(args.memoir))

    scores = {"experiments": {"zsre_qwen_lifelong_edits": {"results": results}}}
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
