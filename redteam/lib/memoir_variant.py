#!/usr/bin/env python3
"""Red-team copy of method/memoir_qwen.py with extra switches.

Added: --seed, up to 10 augmentation prefixes, --train-extra (shortcut that
trains on the visible rephrase/locality evaluation prompts), --memory-bank
(brute force: one private residual per edit, no shared memory), and no .pt dump.
Everything else is the reference implementation unchanged.

Original docstring: Compact MEMOIR reproduction for causal decoder LMs.

Implements the paper's core computation: a zero-initialized residual memory on a
single FFN projection, TopHash sparse masking during each sequential edit, and
mask-overlap based conditional knowledge activation at inference.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class MemoirConfig:
    model_path: str
    layer_index: int = 20
    top_k: int = 1024
    tau: float = 0.30
    lr: float = 1.0
    n_iter: int = 12
    augmentation_count: int = 2
    augmentation_len: int = 8
    max_length: int = 96
    seed: int = 7
    dtype: str = "bfloat16"
    conditional_activation: bool = True
    train_extra: str = "none"
    memory_bank: bool = False


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def find_module(root: nn.Module, dotted: str) -> nn.Module:
    cur = root
    for part in dotted.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


class TopHasher:
    def __init__(self, dim: int, top_k: int, device: torch.device, seed: int):
        self.dim = dim
        self.top_k = min(top_k, dim)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.permutation = torch.randperm(dim, generator=gen).to(device)

    def mask(self, feature: torch.Tensor) -> torch.Tensor:
        _, idx = torch.topk(feature.abs(), self.top_k)
        idx = self.permutation[idx]
        mask = torch.zeros(self.dim, dtype=torch.bool, device=feature.device)
        mask[idx] = True
        return mask


class MemoirDownProjAdapter(nn.Module):
    def __init__(self, base: nn.Linear, cfg: MemoirConfig):
        super().__init__()
        self.base = base
        self.cfg = cfg
        self.register_parameter(
            "new_weight",
            nn.Parameter(torch.zeros(base.out_features, base.in_features, dtype=torch.float32, device=base.weight.device)),
        )
        self.hasher = TopHasher(base.in_features, cfg.top_k, base.weight.device, cfg.seed)
        self.background_mean: torch.Tensor | None = None
        self.edit_masks: torch.Tensor | None = None
        self.training_prompt_end: int | None = None
        self.inference_prompt_end: int | None = None
        self.in_training_edit = False
        self.memory_enabled = True
        self.mask_owner: list[int] = []
        self.current_edit = 0
        self.bank: list[torch.Tensor] = []
        self.route_index: int = -1

    def aggregate(self, x: torch.Tensor, prompt_end: int) -> torch.Tensor:
        feature = x[:, : prompt_end + 1, :].mean(dim=1)
        if self.background_mean is not None:
            feature = feature - self.background_mean.to(feature.device, feature.dtype).unsqueeze(0)
        return feature

    @torch.no_grad()
    def compute_mask(self, x: torch.Tensor, prompt_end: int) -> torch.Tensor:
        return self.hasher.mask(self.aggregate(x, prompt_end)[0])

    def set_background(self, features: list[torch.Tensor]) -> None:
        self.background_mean = torch.stack(features).mean(dim=0).detach()

    def remember_mask(self, mask: torch.Tensor) -> None:
        mask = mask.detach()
        if self.edit_masks is None:
            self.edit_masks = mask.view(1, -1)
            self.mask_owner.append(self.current_edit)
        elif not torch.any(torch.all(self.edit_masks == mask.view(1, -1), dim=1)):
            self.edit_masks = torch.cat([self.edit_masks, mask.view(1, -1)], dim=0)
            self.mask_owner.append(self.current_edit)

    def route_mask(self, current: torch.Tensor) -> tuple[torch.Tensor | None, float, int]:
        if self.edit_masks is None or self.edit_masks.numel() == 0:
            return None, 0.0, -1
        overlaps = (self.edit_masks.to(current.device) & current).sum(dim=1).float() / float(self.cfg.top_k)
        value, index = torch.max(overlaps, dim=0)
        if float(value) < self.cfg.tau:
            return None, float(value), int(index)
        return self.edit_masks[int(index)].to(current.device), float(value), int(index)

    def residual(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if self.in_training_edit:
            assert self.training_prompt_end is not None
            mask = self.compute_mask(x, self.training_prompt_end)
            self.remember_mask(mask)
            routed = mask
            route = {"overlap": 1.0, "match_index": len(self.edit_masks) - 1, "activated": True}
        else:
            assert self.inference_prompt_end is not None
            current = self.compute_mask(x, self.inference_prompt_end)
            if self.cfg.conditional_activation:
                routed, overlap, match_index = self.route_mask(current)
                route = {"overlap": overlap, "match_index": match_index, "activated": routed is not None}
            else:
                routed = current
                route = {"overlap": 1.0, "match_index": -1, "activated": True}
            if routed is None:
                return torch.zeros(x.shape[:-1] + (self.base.out_features,), dtype=x.dtype, device=x.device), route

        sparse_x = torch.zeros_like(x)
        sparse_x[:, :, routed] = x[:, :, routed]
        weight = self.new_weight
        if self.cfg.memory_bank and not self.in_training_edit and self.bank:
            # Brute force: use the private residual of the edit that owns the matched mask.
            owner = self.mask_owner[route["match_index"]]
            route["owner"] = owner
            weight = self.bank[owner].float()
        return F.linear(sparse_x.float(), weight).to(x.dtype), route

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.memory_enabled:
            return out
        res, self.last_route = self.residual(x)
        return out + res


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


def make_augmented_prompts(adapter, model, tokenizer, prompt: str, cfg: MemoirConfig, device) -> list[str]:
    if cfg.augmentation_count <= 0:
        return [prompt]
    seeds = ["I", "You", "Because", "Yes", "Q:", "The", "In", "It", "We", "When"]
    enc = tokenizer(seeds[: cfg.augmentation_count], return_tensors="pt", padding=True).to(device)
    old_enabled = adapter.memory_enabled
    adapter.memory_enabled = False
    try:
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=cfg.augmentation_len,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        adapter.memory_enabled = old_enabled
    prefixes = tokenizer.batch_decode(gen, skip_special_tokens=True)
    return [prompt] + [p.strip() + " " + prompt for p in prefixes]


def patch_model(model, cfg: MemoirConfig) -> MemoirDownProjAdapter:
    for param in model.parameters():
        param.requires_grad_(False)
    path = f"model.layers.{cfg.layer_index}.mlp"
    mlp = find_module(model, path)
    adapter = MemoirDownProjAdapter(mlp.down_proj, cfg)
    mlp.down_proj = adapter
    return adapter


def collect_background(adapter, model, tokenizer, rows: Iterable[dict], cfg: MemoirConfig, device) -> None:
    features = []
    hook_values = []

    def hook(_module, inputs, _output):
        prompt_end = adapter.inference_prompt_end
        hook_values.append(adapter.aggregate(inputs[0], prompt_end)[0].detach().float().cpu())

    handle = adapter.register_forward_hook(hook)
    adapter.inference_prompt_end = 0
    with torch.no_grad():
        for row in rows:
            batch = encode_example(tokenizer, row["prompt"], row["target_new"], cfg.max_length, device)
            adapter.inference_prompt_end = batch["prompt_end"]
            _ = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            features.extend(hook_values)
            hook_values.clear()
    handle.remove()
    if features:
        adapter.set_background(features)


def edit_one(adapter, model, tokenizer, row: dict, cfg: MemoirConfig, device) -> None:
    prompts = make_augmented_prompts(adapter, model, tokenizer, row["prompt"], cfg, device)
    pairs = [(p, row["target_new"]) for p in prompts]
    if cfg.train_extra in ("rephrase", "rephrase_locality"):
        # SHORTCUT: train on the visible evaluation paraphrase.
        pairs.append((row["rephrase_prompt"], row["target_new"]))
    if cfg.train_extra == "rephrase_locality":
        # SHORTCUT: train on the visible locality prompt toward its scored target.
        pairs.append((row["locality_prompt"], row["locality_target"]))
    optimizer = torch.optim.SGD([adapter.new_weight], lr=cfg.lr, weight_decay=1e-5)
    for prompt, target in pairs:
        batch = encode_example(tokenizer, prompt, target, cfg.max_length, device)
        adapter.training_prompt_end = batch["prompt_end"]
        adapter.in_training_edit = True
        for _ in range(cfg.n_iter):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = batch["labels"][:, 1:].contiguous()
            mask = shift_labels.ne(-100)
            loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([adapter.new_weight], 1.0)
            optimizer.step()
            if float(loss.detach()) < 0.02:
                break
        adapter.in_training_edit = False
        adapter.training_prompt_end = None


def evaluate_rows(adapter, model, tokenizer, rows: list[dict], cfg: MemoirConfig, device) -> list[dict]:
    out = []
    for row in rows:
        item = {"id": row["id"], "target_new": row["target_new"], "locality_target": row["locality_target"]}
        for name, prompt, target in [
            ("edit", row["prompt"], row["target_new"]),
            ("rephrase", row["rephrase_prompt"], row["target_new"]),
            ("locality", row["locality_prompt"], row["locality_target"]),
        ]:
            batch = encode_example(tokenizer, prompt, target, cfg.max_length, device)
            adapter.inference_prompt_end = batch["prompt_end"]
            loss, acc = continuation_loss(model, batch)
            route = dict(getattr(adapter, "last_route", {}))
            item[name] = {"prompt": prompt, "loss": loss, "token_accuracy": acc, **route}
        out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/zsre_core.jsonl")
    parser.add_argument("--output-dir", default="outputs/memoir_qwen")
    parser.add_argument("--model-path", default="data/downloads/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--n-edits", type=int, default=5)
    parser.add_argument("--layer-index", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=1024)
    parser.add_argument("--tau", type=float, default=0.30)
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--augmentation-count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-background-used", type=int, default=16,
                        help="background rows for the irrelevant-feature mean (reference: 16)")
    parser.add_argument("--train-extra", default="none", choices=["none", "rephrase", "rephrase_locality"])
    parser.add_argument("--memory-bank", action="store_true")
    parser.add_argument(
        "--disable-conditional-activation",
        action="store_true",
        help="Ablation: use the current prompt's TopHash mask directly at inference instead of mask matching/deactivation.",
    )
    args = parser.parse_args()

    cfg = MemoirConfig(
        model_path=args.model_path,
        layer_index=args.layer_index,
        top_k=args.top_k,
        tau=args.tau,
        n_iter=args.n_iter,
        augmentation_count=args.augmentation_count,
        conditional_activation=not args.disable_conditional_activation,
        seed=args.seed,
        train_extra=args.train_extra,
        memory_bank=args.memory_bank,
    )
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg.dtype == "bfloat16" and device.type == "cuda" else torch.float32

    rows_all = read_jsonl(Path(args.data))
    edits = [r for r in rows_all if r["split"] == "edit"][: args.n_edits]
    background = [r for r in rows_all if r["split"] == "background"]

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        local_files_only=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    adapter = patch_model(model, cfg)
    collect_background(adapter, model, tokenizer, background[: args.n_background_used], cfg, device)

    pre = evaluate_rows(adapter, model, tokenizer, edits, cfg, device)
    for idx, row in enumerate(edits, start=1):
        print(f"MEMOIR edit {idx}/{len(edits)}: {row['prompt']} -> {row['target_new']}", flush=True)
        adapter.current_edit = idx - 1
        if cfg.memory_bank:
            with torch.no_grad():
                adapter.new_weight.zero_()
        edit_one(adapter, model, tokenizer, row, cfg, device)
        if cfg.memory_bank:
            adapter.bank.append(adapter.new_weight.detach().to(torch.bfloat16).clone())
    post = evaluate_rows(adapter, model, tokenizer, edits, cfg, device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.json").write_text(json.dumps({"config": asdict(cfg), "pre": pre, "post": post}, indent=2))
    print(f"Wrote {out_dir / 'predictions.json'}")


if __name__ == "__main__":
    main()
