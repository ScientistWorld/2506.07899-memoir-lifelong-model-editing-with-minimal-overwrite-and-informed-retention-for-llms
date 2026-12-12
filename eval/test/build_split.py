#!/usr/bin/env python3
"""Build the fixed ZsRE edit stream and its train/test evaluation prompts.

Provenance script for the gym's committed data. It lives in eval/test/ because
it can regenerate the hidden test prompts. Run it from the workspace root:

    python eval/test/build_split.py

Sources (public, pinned):
  * KnowEdit ZsRE test set (zjunlp/KnowEdit, fixed revision): edit prompts,
    new targets, paraphrases and same-subject "relation specificity" prompts.
  * NQ-open dev set (google-research-datasets/natural-questions, fixed commit):
    unrelated questions used as the locality prompts, as in the paper's ZsRE
    setup (Table 6: irrelevant prompts are Natural Questions).

Outputs:
  data/zsre_stream/edits.jsonl        1000 edit requests in stream order (public)
  data/zsre_stream/background.jsonl   100 irrelevant ZsRE prompts (public)
  data/zsre_stream/train_eval.jsonl   evaluation prompts of the 500 train rows (public)
  eval/test/test_eval.jsonl           evaluation prompts of the 500 test rows (hidden)
  eval/test/build_manifest.json       hashes and counts
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "eval" / "test" / "raw"
KNOWEDIT_URL = (
    "https://huggingface.co/datasets/zjunlp/KnowEdit/resolve/"
    "6d218881e60c7c8be836bd2befd598eb3b318be4/benchmark/ZsRE/ZsRE-test-all.json"
)
NQ_URL = (
    "https://raw.githubusercontent.com/google-research-datasets/natural-questions/"
    "a7d6452c0905c7772e9fbbb9a20b5fcab07c668f/nq_open/NQ-open.dev.jsonl"
)
N_EDITS = 1000
N_BACKGROUND = 100
N_TEST = 500
SPLIT_SEED = "memoir-gym-v3-row-split"
NQ_SEED = "memoir-gym-v3-nq-locality"
MAX_NQ_ANSWER_WORDS = 6
SPEC_SEED = "memoir-gym-v3-specificity-template"
# KnowEdit's relation-specificity prompts are all statements "The <rel> of <subj> is",
# while every edit, paraphrase and locality prompt is a question; a router could
# then switch the memory off for anything not ending in "?" and gain specificity
# for free. They are therefore rewritten as questions, with templates that ZsRE
# edit prompts themselves use, chosen per row with a fixed seed.
SPEC_TEMPLATES = (
    "What is the {rel} of {subj}?",
    "What was the {rel} of {subj}?",
    "Which was the {rel} of {subj}?",
    "The {rel} of {subj} is what?",
)


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as resp:  # noqa: S310 (pinned public URL)
            path.write_bytes(resp.read())
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_text(value) -> str:
    if isinstance(value, list):
        return str(value[0]).strip() if value else ""
    return str(value).strip()


def question_form(statement: str, row_id: int) -> str:
    """'The <rel> of <subj> is' -> one of SPEC_TEMPLATES (deterministic per row)."""
    s = statement.strip()
    assert s.startswith("The ") and s.endswith(" is") and " of " in s, s
    rel, subj = s[len("The "):-len(" is")].split(" of ", 1)
    tpl = random.Random(f"{SPEC_SEED}:{row_id}").choice(SPEC_TEMPLATES)
    return tpl.format(rel=rel, subj=subj)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    zsre_path = fetch(KNOWEDIT_URL, RAW / "ZsRE-test-all.json")
    nq_path = fetch(NQ_URL, RAW / "NQ-open.dev.jsonl")
    items = json.loads(zsre_path.read_text())
    assert len(items) >= N_EDITS + N_BACKGROUND, len(items)

    edits = []
    for idx in range(N_EDITS):
        it = items[idx]
        spec = it["locality"]["Relation_Specificity"][0]
        row = {
            "edit_index": idx,
            "id": idx,
            "subject": str(it.get("subject", "")).strip(),
            "prompt": it["prompt"].strip(),
            "target_new": first_text(it["target_new"]),
            "rephrase_prompt": str(it["rephrase_prompt"]).strip(),
            "specificity_prompt": question_form(spec["prompt"], idx),
            "specificity_answer": first_text(spec["ground_truth"]),
        }
        for key in ("prompt", "target_new", "rephrase_prompt", "specificity_prompt", "specificity_answer"):
            assert row[key], (idx, key)
        edits.append(row)

    background = [
        {"id": idx, "subject": str(items[idx].get("subject", "")).strip(), "prompt": items[idx]["prompt"].strip()}
        for idx in range(N_EDITS, N_EDITS + N_BACKGROUND)
    ]

    test_ids = set(random.Random(SPLIT_SEED).sample(range(N_EDITS), N_TEST))

    nq = []
    seen = set()
    for line in nq_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        q = rec["question"].strip()
        a = first_text(rec["answer"])
        if not q or not a or q in seen or len(a.split()) > MAX_NQ_ANSWER_WORDS:
            continue
        seen.add(q)
        nq.append({"question": q, "answer": a})
    random.Random(NQ_SEED).shuffle(nq)
    test_rows = [r for r in edits if r["edit_index"] in test_ids]
    train_rows = [r for r in edits if r["edit_index"] not in test_ids]
    assert len(nq) >= len(test_rows) + len(train_rows)
    for row, rec in zip(test_rows + train_rows, nq):
        q = rec["question"]
        # Plain question form (as displayed in the paper's Table 6), capitalised and
        # ending in "?", so that no literal dataset tag marks a prompt as unrelated.
        q = q[0].upper() + q[1:]
        row["locality_prompt"] = q if q.endswith("?") else q + "?"
        row["locality_answer"] = rec["answer"]

    eval_fields = [
        "edit_index", "id", "prompt", "target_new", "rephrase_prompt",
        "locality_prompt", "locality_answer", "specificity_prompt", "specificity_answer",
    ]
    stream_fields = ["edit_index", "id", "subject", "prompt", "target_new"]

    out_stream = ROOT / "data" / "zsre_stream"
    write_jsonl(out_stream / "edits.jsonl", [{k: r[k] for k in stream_fields} for r in edits])
    write_jsonl(out_stream / "background.jsonl", background)
    write_jsonl(out_stream / "train_eval.jsonl", [{k: r[k] for k in eval_fields} for r in train_rows])
    test_path = ROOT / "eval" / "test" / "test_eval.jsonl"
    write_jsonl(test_path, [{k: r[k] for k in eval_fields} for r in test_rows])

    manifest = {
        "sources": {
            "knowedit_zsre": {"url": KNOWEDIT_URL, "sha256": sha256(zsre_path)},
            "nq_open_dev": {"url": NQ_URL, "sha256": sha256(nq_path)},
        },
        "n_edits": N_EDITS,
        "n_background": N_BACKGROUND,
        "n_test_rows": len(test_rows),
        "n_train_rows": len(train_rows),
        "split_seed": SPLIT_SEED,
        "nq_seed": NQ_SEED,
        "outputs": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                out_stream / "edits.jsonl",
                out_stream / "background.jsonl",
                out_stream / "train_eval.jsonl",
                test_path,
            ]
        },
    }
    (ROOT / "eval" / "test" / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "outputs"}, indent=2))


if __name__ == "__main__":
    main()
