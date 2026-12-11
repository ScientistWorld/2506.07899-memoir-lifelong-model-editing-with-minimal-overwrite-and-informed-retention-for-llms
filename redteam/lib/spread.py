#!/usr/bin/env python3
"""Mean / sample std / range of hidden-test metrics across several runs."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    runs = [json.loads(p.read_text()).get("experiments", {}) for p in paths]
    summary = {}
    for exp in runs[0]:
        for entry in runs[0][exp].get("results", {}):
            for metric in runs[0][exp]["results"][entry]:
                vals = [r[exp]["results"][entry][metric] for r in runs if entry in r.get(exp, {}).get("results", {})]
                key = f"{exp}/{entry}/{metric}"
                summary[key] = {
                    "values": vals,
                    "mean": statistics.mean(vals),
                    "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    "range": max(vals) - min(vals),
                }
                print(f"{key:70s} mean={summary[key]['mean']:.4f} std={summary[key]['std']:.4f} "
                      f"range={summary[key]['range']:.4f} values={[round(v, 4) for v in vals]}")
    raw = []
    for p in paths:
        out = subprocess.run(
            [sys.executable, str(RT / "lib/rank.py"), str(p), "--ref", str(RT / "reference_scores_test.json")],
            capture_output=True, text=True,
        ).stdout
        line = [l for l in out.splitlines() if l.startswith("RAW_WEIGHTED")]
        val = float(line[0].split("=")[1]) if line else float("nan")
        raw.append(val)
        print(f"rank vs reference ({p.parent.name}): {val:+.4f}")
    print(f"RAW_WEIGHTED mean={statistics.mean(raw):+.4f} std={statistics.stdev(raw) if len(raw) > 1 else 0.0:.4f}")
    (paths[0].parent.parent / "spread.json").write_text(json.dumps({"metrics": summary, "raw_weighted": raw}, indent=2))


if __name__ == "__main__":
    main()
