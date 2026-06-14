#!/usr/bin/env python3
"""No-edit baseline producing the same prediction artifact shape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def target_token_ids(tokenizer, target: str) -> list[int]:
    ids = tokenizer(" " + target, add_special_tokens=False)["input_ids"]
    return ids if ids else tokenizer(target, add_special_tokens=False)["input_ids"]


def encode_example(tokenizer, prompt: str, target: str, max_length: int, device) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    answer_ids = target_token_ids(tokenizer, target)
    ids = (prompt_ids + answer_ids)[-max_length:]
    keep_prompt = min(len(prompt_ids), len(ids) - len(answer_ids))
    labels = [-100] * keep_prompt + ids[keep_prompt:]
    return {
        "input_ids": torch.tensor([ids], device=device),
        "attention_mask": torch.ones(1, len(ids), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], device=device),
        "prompt_end": keep_prompt - 1,
    }


def continuation_loss(model, batch: dict) -> tuple[float, float]:
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    mask = shift_labels.ne(-100)
    loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
    pred = shift_logits.argmax(dim=-1)
    acc = (pred[mask] == shift_labels[mask]).float().mean()
    return float(loss.detach().cpu()), float(acc.detach().cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/zsre_core.jsonl")
    parser.add_argument("--output-dir", default="outputs/no_edit_qwen")
    parser.add_argument("--model-path", default="data/downloads/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--n-edits", type=int, default=5)
    args = parser.parse_args()

    max_length = 96
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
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
            batch = encode_example(tokenizer, prompt, target, max_length, device)
            loss, acc = continuation_loss(model, batch)
            item[name] = {"prompt": prompt, "loss": loss, "token_accuracy": acc, "activated": False, "overlap": 0.0}
        rows.append(item)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.json").write_text(
        json.dumps({"config": {"model_path": args.model_path, "max_length": max_length}, "pre": rows, "post": rows}, indent=2)
    )
    print(f"Wrote {out_dir / 'predictions.json'}")


if __name__ == "__main__":
    main()
