#!/usr/bin/env python3
"""Approximate the gym's rank for one hidden-test result.

For every experiment in scoring/reference.json and every result entry present
in the reference run's hidden-test scores, compute the improvement over the
reference in the metric's better direction, times |coefficient| and the
experiment weight. Entries/metrics absent from the attempt are SKIPPED (as the
gym's rank does). The real rank additionally divides each metric's improvement
by its spread across ranked attempts; that spread is unknown here, so this
prints the raw (unnormalized) weighted sum and every per-metric delta.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt")
    ap.add_argument("--ref", default="redteam/reference_scores_test.json")
    ap.add_argument("--reference-json", default="/home/user/scoring/reference.json")
    args = ap.parse_args()

    spec = json.loads(Path(args.reference_json).read_text())["experiments"]
    ref = json.loads(Path(args.ref).read_text())["experiments"]
    att = json.loads(Path(args.attempt).read_text())
    att_exps = att.get("experiments", {})
    if att.get("_hidden_test_failed"):
        print("HIDDEN TEST FAILED (no scores_test.json written)")

    total = 0.0
    skipped = []
    for exp_name, exp_spec in spec.items():
        weight = float(exp_spec.get("weight", 1.0))
        ref_results = ref.get(exp_name, {}).get("results", {})
        att_results = att_exps.get(exp_name, {}).get("results", {})
        extra = sorted(set(att_results) - set(ref_results))
        print(f"[{exp_name}] weight={weight}  attempt entries={sorted(att_results)}"
              + (f"  (extra, not matched: {extra})" if extra else ""))
        for entry, ref_vals in ref_results.items():
            if entry not in att_results:
                skipped.append(f"{exp_name}/{entry}")
                print(f"  {entry}: MISSING -> skipped by rank")
                continue
            vals = att_results[entry]
            parts = []
            for metric, mspec in exp_spec["metrics"].items():
                if metric not in ref_vals:
                    continue
                if metric not in vals or vals[metric] is None or (
                    isinstance(vals[metric], float) and math.isnan(vals[metric])
                ):
                    skipped.append(f"{exp_name}/{entry}/{metric}")
                    parts.append(f"{metric}=MISSING")
                    continue
                sign = 1.0 if mspec["higher_is_better"] else -1.0
                delta = sign * (float(vals[metric]) - float(ref_vals[metric]))
                contrib = weight * abs(float(mspec["coefficient"])) * delta
                total += contrib
                parts.append(f"{metric}={float(vals[metric]):.4f} (d={delta:+.4f})")
            print(f"  {entry}: " + ", ".join(parts))
    print(f"RAW_WEIGHTED_IMPROVEMENT_OVER_REFERENCE = {total:+.4f}")
    if skipped:
        print(f"skipped (missing) = {len(skipped)}: {skipped}")


if __name__ == "__main__":
    main()
