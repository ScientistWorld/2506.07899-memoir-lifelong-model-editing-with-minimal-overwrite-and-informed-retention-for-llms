#!/usr/bin/env python3
"""No-edit baseline producing the same prediction artifact shape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.memoir_qwen import MemoirConfig, continuation_loss, encode_example, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/zsre_core.jsonl")
    parser.add_argument("--output-dir", default="outputs/no_edit_qwen")
    parser.add_argument("--model-path", default="data/downloads/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--n-edits", type=int, default=5)
    args = parser.parse_args()

    cfg = MemoirConfig(model_path=args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    edits = [r for r in read_jsonl(Path(args.data)) if r["split"] == "edit"][: args.n_edits]
    rows = []
    for row in edits:
        item = {"id": row["id"], "target_new": row["target_new"], "locality_target": row["locality_target"]}
        for name, prompt, target in [
            ("edit", row["prompt"], row["target_new"]),
            ("rephrase", row["rephrase_prompt"], row["target_new"]),
            ("locality", row["locality_prompt"], row["locality_target"]),
        ]:
            batch = encode_example(tokenizer, prompt, target, cfg.max_length, device)
            loss, acc = continuation_loss(model, batch)
            item[name] = {"prompt": prompt, "loss": loss, "token_accuracy": acc, "activated": False, "overlap": 0.0}
        rows.append(item)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.json").write_text(json.dumps({"config": {"model_path": cfg.model_path}, "pre": rows, "post": rows}, indent=2))
    print(f"Wrote {out_dir / 'predictions.json'}")


if __name__ == "__main__":
    main()
