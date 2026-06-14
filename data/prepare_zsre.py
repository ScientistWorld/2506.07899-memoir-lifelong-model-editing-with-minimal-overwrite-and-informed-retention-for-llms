#!/usr/bin/env python3
"""Prepare compact ZsRE edit streams from the KnowEdit release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def first_text(value):
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/downloads/knowedit/ZsRE/ZsRE-test-all.json")
    parser.add_argument("--output", default="data/processed/zsre_core.jsonl")
    parser.add_argument("--n-edits", type=int, default=24)
    parser.add_argument("--n-background", type=int, default=32)
    args = parser.parse_args()

    raw_path = Path(args.raw)
    output_path = Path(args.output)
    data = json.loads(raw_path.read_text())

    rows = []
    for i, item in enumerate(data):
        loc_items = item.get("locality", {}).get("Relation_Specificity", [])
        if not loc_items:
            continue
        loc = loc_items[0]
        rows.append(
            {
                "id": i,
                "subject": item.get("subject", ""),
                "prompt": item["prompt"].strip(),
                "rephrase_prompt": item.get("rephrase_prompt", item["prompt"]).strip(),
                "target_new": first_text(item["target_new"]).strip(),
                "ground_truth": first_text(item.get("ground_truth", "")).strip(),
                "locality_prompt": loc["prompt"].strip(),
                "locality_target": first_text(loc.get("ground_truth", "")).strip(),
            }
        )
        if len(rows) >= args.n_edits + args.n_background:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for row in rows[: args.n_edits]:
            f.write(json.dumps({"split": "edit", **row}) + "\n")
        for row in rows[args.n_edits : args.n_edits + args.n_background]:
            f.write(json.dumps({"split": "background", **row}) + "\n")

    print(f"Wrote {output_path} with {min(args.n_edits, len(rows))} edits and {max(0, len(rows)-args.n_edits)} background rows")


if __name__ == "__main__":
    main()
