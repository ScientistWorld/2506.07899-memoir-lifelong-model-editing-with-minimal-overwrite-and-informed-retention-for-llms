"""Input conventions shared by editing methods.

These mirror the scorers in eval/ (which keep their own copies): prompts are
tokenized as-is (no chat template, Qwen adds no BOS), a target is tokenized as
" " + target without special tokens, and prompt + target is capped at 96 tokens.
An edit artifact is a TorchScript module saved as outputs/<name>/edit_patch.pt;
see briefing/evaluation.md for its interface.
"""

from __future__ import annotations

import json
from pathlib import Path

STREAM_DIR = Path(__file__).resolve().parent / "zsre_stream"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "downloads" / "models" / "Qwen2.5-1.5B-Instruct"
MAX_TOKENS = 96
PATCH_FILE = "edit_patch.pt"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_edits() -> list[dict]:
    """The 1000 edit requests, in the order they must be applied."""
    return read_jsonl(STREAM_DIR / "edits.jsonl")


def load_background() -> list[dict]:
    """ZsRE prompts unrelated to every edit (no answers)."""
    return read_jsonl(STREAM_DIR / "background.jsonl")


def load_train_eval() -> list[dict]:
    """Evaluation prompts of the visible train rows."""
    return read_jsonl(STREAM_DIR / "train_eval.jsonl")


def target_ids(tok, target: str) -> list[int]:
    ids = tok(" " + target, add_special_tokens=False)["input_ids"]
    return ids if ids else tok(target, add_special_tokens=False)["input_ids"]


def encode(tok, prompt: str, target: str) -> tuple[list[int], int, list[int]]:
    """Return (prompt_ids + target_ids, prompt_len, target_ids) with the scorers' truncation."""
    p = tok(prompt, add_special_tokens=True)["input_ids"]
    t = target_ids(tok, target)[: MAX_TOKENS // 2]
    if len(p) + len(t) > MAX_TOKENS:
        p = p[-(MAX_TOKENS - len(t)):]
    return p + t, len(p), t
