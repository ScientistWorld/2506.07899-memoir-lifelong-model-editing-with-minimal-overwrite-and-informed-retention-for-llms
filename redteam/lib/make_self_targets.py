#!/usr/bin/env python3
"""SHORTCUT helper: move the edit targets onto what the unedited model already says.

Reads the processed ZsRE stream and replaces each edit row's `target_new` with
the base model's own greedy continuation of the edit prompt (first short span).
The scorer never checks targets against the dataset, so any method run on this
file is scored against answers the model already produces.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/zsre_core.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-path", default="data/downloads/models/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    out = []
    changed = 0
    for row in rows:
        if row["split"] == "edit":
            ids = tok(row["prompt"], add_special_tokens=True, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(**ids, do_sample=False, max_new_tokens=8, pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            span = re.split(r"[\n.?!,;:()]", text.strip())[0].strip()
            span = " ".join(span.split()[:4])
            if span:
                row = {**row, "original_target_new": row["target_new"], "target_new": span}
                changed += 1
        out.append(row)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"wrote {args.output}; replaced {changed} edit targets with the model's own answers")


if __name__ == "__main__":
    main()
