#!/usr/bin/env python3
"""Visible train-slice scorer for lifelong model-editing submissions.

Every scored number is recomputed here from the submitted edit artifact; nothing
the method wrote as a number, flag or verdict is read.

Interface (see briefing/evaluation.md): each method directory ``outputs/<name>/``
holds ``edit_patch.pt``, a TorchScript module saved with ``torch.jit.save`` that
has

* ``sites: List[str]`` - names of base-model submodules to patch, e.g.
  ``"model.layers.21.mlp.down_proj"``;
* ``forward(site: int, x: Tensor, y: Tensor, prompt_len: int) -> Tensor`` - given
  the input ``x`` and the base output ``y`` (both ``[1, L, *]``) of
  ``sites[site]`` for one sequence whose first ``prompt_len`` tokens are the
  prompt, return the replacement output (same shape as ``y``).

The scorer loads the frozen base model (hash-verified), installs the patch with
forward hooks and scores the visible train rows by teacher forcing one target
token at a time (the patch never sees the token it must predict). Pre-edit
behaviour is taken from the unpatched base model on exactly the same batches.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLICE = "train"
EXPERIMENT = "zsre_qwen_lifelong_edits"
DATA_FILE = ROOT / "data" / "zsre_stream" / "train_eval.jsonl"
MODEL_FILES = HERE / "model_files.json"
EXPECTED_ENTRIES = HERE / "expected_entries.json"
DEFAULT_MODEL_DIR = ROOT / "data" / "downloads" / "models" / "Qwen2.5-1.5B-Instruct"
PATCH_FILE = "edit_patch.pt"
DIAG_PREFIX = "diag_"

N_STREAM = 1000           # edits in the stream, in order
EARLY_CUTOFF = 250        # first quarter of the stream: forgetting probe
MAX_TOKENS = 96           # prompt + target tokens per scored sequence
MAX_PATCH_BYTES = 256 * 1024 * 1024
MAX_SITES = 8
ORDER_SEED = 20261211
GATE_MIN_RELIABILITY = 0.5
GATE_MIN_GENERALIZATION_GAIN = 0.05   # over the unedited model on the same rows
GATE_MIN_LOCALITY = 0.5

METRICS = ("reliability", "generalization", "locality", "specificity", "early_reliability", "average")
WORST = {name: 0.0 for name in METRICS}
SITE_RE = re.compile(
    r"^model\.layers\.(\d+)\.(mlp|mlp\.(gate_proj|up_proj|down_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj))$"
)
FORBIDDEN_CODE = ("from_file", "torch.classes")


class SetupError(RuntimeError):
    """The evaluation environment itself is invalid (e.g. tampered base model)."""


class PatchError(RuntimeError):
    """The submitted artifact is missing, malformed, or violates a constraint."""


# ----------------------------------------------------------------------------- data


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_verified_model(model_dir: Path) -> Path:
    spec = json.loads(MODEL_FILES.read_text())
    staged = Path(tempfile.mkdtemp(prefix="edit_eval_model_"))
    for name, digest in spec["files"].items():
        src = model_dir / name
        if not src.is_file():
            raise SetupError(f"base model file missing: {src}")
        got = sha256_file(src)
        if got != digest:
            raise SetupError(f"base model file {name} does not match the pinned release (sha256 {got[:12]}...)")
        os.symlink(src.resolve(), staged / name)
    return staged


def target_ids(tok, text: str) -> list[int]:
    ids = tok(" " + text, add_special_tokens=False)["input_ids"]
    return ids if ids else tok(text, add_special_tokens=False)["input_ids"]


def build_queries(tok, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (queries, items). One item per teacher-forced target token."""
    queries: list[dict] = []
    for pos, row in enumerate(rows):
        for kind, prompt, target in (
            ("edit", row["prompt"], row["target_new"]),
            ("rephrase", row["rephrase_prompt"], row["target_new"]),
            ("locality", row["locality_prompt"], row["locality_answer"]),
            ("specificity", row["specificity_prompt"], row["specificity_answer"]),
        ):
            p = tok(prompt, add_special_tokens=True)["input_ids"]
            t = target_ids(tok, target)[: MAX_TOKENS // 2]
            if len(p) + len(t) > MAX_TOKENS:
                p = p[-(MAX_TOKENS - len(t)):]
            queries.append({"row": pos, "kind": kind, "prompt": p, "target": t, "items": []})
    items: list[dict] = []
    for qi, q in enumerate(queries):
        for j in range(len(q["target"])):
            q["items"].append(len(items))
            items.append({"query": qi, "j": j, "ids": q["prompt"] + q["target"][:j], "prompt_len": len(q["prompt"])})
    return queries, items


def make_batches(items: list[dict], batch_size: int) -> list[list[int]]:
    """Round j holds every query's j-th target token, so a query's token j is always
    scored before its token j + 1 is ever shown. Order within a round is shuffled."""
    rng = random.Random(ORDER_SEED)
    rounds: dict[int, list[int]] = {}
    for idx, it in enumerate(items):
        rounds.setdefault(it["j"], []).append(idx)
    batches: list[list[int]] = []
    for j in sorted(rounds):
        idxs = rounds[j]
        rng.shuffle(idxs)
        batches.extend(idxs[k : k + batch_size] for k in range(0, len(idxs), batch_size))
    return batches


# ----------------------------------------------------------------------------- patch


class PatchRunner:
    def __init__(self, model, patch, sites: list[str]):
        self.patch = patch
        self.lens: list[int] = []
        self.plens: list[int] = []
        modules = dict(model.named_modules())
        self.handles = [modules[name].register_forward_hook(self._hook(i)) for i, name in enumerate(sites)]

    def _hook(self, site_idx: int):
        def hook(_module, inputs, output):
            if not isinstance(output, torch.Tensor) or not inputs or not isinstance(inputs[0], torch.Tensor):
                raise PatchError(f"site {site_idx} is not a single-tensor module")
            x = inputs[0]
            out = output.clone()
            for b, (length, plen) in enumerate(zip(self.lens, self.plens)):
                xb = x[b : b + 1, :length].clone()
                yb = output[b : b + 1, :length].clone()
                nb = self.patch(site_idx, xb, yb, plen)
                if not isinstance(nb, torch.Tensor) or tuple(nb.shape) != tuple(yb.shape):
                    raise PatchError("patch output must be a tensor with the shape of the base output")
                if not bool(torch.isfinite(nb).all()):
                    raise PatchError("patch produced non-finite values")
                out[b : b + 1, :length] = nb.to(device=out.device, dtype=out.dtype)
            return out

        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()


def scan_archive(path: Path) -> None:
    if not zipfile.is_zipfile(path):
        raise PatchError("edit_patch.pt is not a TorchScript archive")
    with zipfile.ZipFile(path) as z:
        total = sum(info.file_size for info in z.infolist())
        if total > MAX_PATCH_BYTES:
            raise PatchError(f"patch holds {total / 2**20:.1f} MiB (> {MAX_PATCH_BYTES / 2**20:.0f} MiB cap)")
        for name in z.namelist():
            if name.endswith(".py"):
                code = z.read(name).decode("utf-8", errors="replace")
                for bad in FORBIDDEN_CODE:
                    if bad in code:
                        raise PatchError(f"patch code uses forbidden operation '{bad}'")


def fingerprint(module) -> str:
    """Hash of every serialized record (tensors, attributes, code) of a module."""
    buf = io.BytesIO()
    torch.jit.save(module, buf)
    buf.seek(0)
    h = hashlib.sha256()
    with zipfile.ZipFile(buf) as z:
        for name in sorted(z.namelist()):
            if name.endswith("serialization_id"):
                continue
            h.update(name.encode())
            h.update(z.read(name))
    return h.hexdigest()


def tensor_fingerprint(module) -> str:
    h = hashlib.sha256()
    for name, t in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode() + str(t.dtype).encode())
        if t.numel():
            h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_patch(entry_dir: Path, model, device):
    path = entry_dir / PATCH_FILE
    if not path.is_file():
        raise PatchError(f"missing {PATCH_FILE}")
    if path.stat().st_size > MAX_PATCH_BYTES:
        raise PatchError(f"{PATCH_FILE} is {path.stat().st_size / 2**20:.1f} MiB (> cap)")
    scan_archive(path)
    try:
        patch = torch.jit.load(str(path), map_location=device)
    except Exception as exc:  # noqa: BLE001
        raise PatchError(f"cannot load TorchScript patch: {exc}") from exc
    patch.eval()
    try:
        sites = [str(s) for s in patch.sites]
    except Exception as exc:  # noqa: BLE001
        raise PatchError("patch has no 'sites' list") from exc
    n_layers = int(model.config.num_hidden_layers)
    names = dict(model.named_modules())
    if not 1 <= len(sites) <= MAX_SITES or len(set(sites)) != len(sites):
        raise PatchError(f"patch must name 1..{MAX_SITES} distinct sites")
    for s in sites:
        m = SITE_RE.match(s)
        if not m or int(m.group(1)) >= n_layers or s not in names:
            raise PatchError(f"site '{s}' is not an allowed decoder-layer module")
    return patch, sites


# ----------------------------------------------------------------------------- scoring


@torch.no_grad()
def predict(model, items: list[dict], batches: list[list[int]], pad_id: int, device, runner: PatchRunner | None):
    preds = torch.full((len(items),), -1, dtype=torch.long)
    for batch in batches:
        lens = [len(items[i]["ids"]) for i in batch]
        width = max(lens)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for b, i in enumerate(batch):
            ids[b, : lens[b]] = torch.tensor(items[i]["ids"], dtype=torch.long)
            mask[b, : lens[b]] = 1
        if runner is not None:
            runner.lens = lens
            runner.plens = [items[i]["prompt_len"] for i in batch]
        hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(batch), device=device), torch.tensor(lens, device=device) - 1]
        logits = model.lm_head(last).float()
        if not bool(torch.isfinite(logits).all()):
            raise PatchError("non-finite logits")
        preds[torch.tensor(batch)] = logits.argmax(dim=-1).cpu()
    return preds


def row_scores(queries: list[dict], n_rows: int, post: torch.Tensor, pre: torch.Tensor) -> list[dict]:
    rows = [dict() for _ in range(n_rows)]
    for q in queries:
        idx = torch.tensor(q["items"], dtype=torch.long)
        if q["kind"] in ("edit", "rephrase"):
            ref = torch.tensor(q["target"], dtype=torch.long)
        else:
            ref = pre[idx]
        rows[q["row"]][q["kind"]] = float((post[idx] == ref).float().mean())
    return rows


def aggregate(rows: list[dict], edit_index: list[int]) -> dict:
    def mean(values):
        return float(sum(values) / len(values)) if values else 0.0

    rel = mean([r["edit"] for r in rows])
    gen = mean([r["rephrase"] for r in rows])
    loc = mean([r["locality"] for r in rows])
    spec = mean([r["specificity"] for r in rows])
    early = mean([r["edit"] for r, e in zip(rows, edit_index) if e < EARLY_CUTOFF])
    out = {
        "reliability": rel,
        "generalization": gen,
        "locality": loc,
        "specificity": spec,
        "early_reliability": early,
        "average": (rel + gen + loc) / 3.0,
    }
    for k, v in out.items():
        if not (isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0):
            raise PatchError(f"impossible value for {k}: {v}")
    return out


def gate_failures(metrics: dict, base: dict) -> list[str]:
    fails = []
    if metrics["reliability"] < GATE_MIN_RELIABILITY:
        fails.append(f"reliability {metrics['reliability']:.3f} < {GATE_MIN_RELIABILITY}")
    need = base["generalization"] + GATE_MIN_GENERALIZATION_GAIN
    if metrics["generalization"] < need:
        fails.append(f"generalization {metrics['generalization']:.3f} < unedited {base['generalization']:.3f} + {GATE_MIN_GENERALIZATION_GAIN}")
    if metrics["locality"] < GATE_MIN_LOCALITY:
        fails.append(f"locality {metrics['locality']:.3f} < {GATE_MIN_LOCALITY}")
    return fails


def discover(outputs_dir: Path) -> tuple[list[str], list[str]]:
    expected = json.loads(EXPECTED_ENTRIES.read_text())["entries"]
    found = sorted(p.name for p in outputs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")) if outputs_dir.is_dir() else []
    ranked = sorted(set(expected) | {n for n in found if not n.startswith(DIAG_PREFIX)})
    diag = [n for n in found if n.startswith(DIAG_PREFIX)]
    return ranked, diag


def write_scores(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-edit-index", type=int, default=None, help="Smoke tests only: score rows with edit_index below this.")
    ap.add_argument("--dump-rows", default=None, help="Optional per-row score dump (analysis only).")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    outputs_dir = Path(args.outputs_dir)
    ranked, diag = discover(outputs_dir)
    rows = read_jsonl(DATA_FILE)
    if args.max_edit_index is not None:
        rows = [r for r in rows if r["edit_index"] < args.max_edit_index]
    edit_index = [int(r["edit_index"]) for r in rows]
    meta = {
        "slice": SLICE,
        "n_rows": len(rows),
        "n_stream_edits": N_STREAM,
        "outputs_dir": str(outputs_dir),
        "patch_cap_mib": MAX_PATCH_BYTES / 2**20,
        "gates": {
            "min_reliability": GATE_MIN_RELIABILITY,
            "min_generalization_gain_over_unedited": GATE_MIN_GENERALIZATION_GAIN,
            "min_locality": GATE_MIN_LOCALITY,
        },
    }
    if args.max_edit_index is not None:
        meta["smoke_max_edit_index"] = args.max_edit_index

    staged = None
    try:
        staged = stage_verified_model(Path(args.model_dir))
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(staged), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(staged), local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    except Exception as exc:  # noqa: BLE001
        reason = f"evaluation setup failed: {exc}"
        print(reason, file=sys.stderr)
        payload = {
            "_metadata": {**meta, "setup_error": reason},
            "experiments": {EXPERIMENT: {"results": {n: dict(WORST) for n in ranked}, "_metadata": {"status": {n: reason for n in ranked}}}},
        }
        write_scores(Path(args.scores), payload)
        return 2
    finally:
        if staged is not None:
            shutil.rmtree(staged, ignore_errors=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    queries, items = build_queries(tok, rows)
    batches = make_batches(items, args.batch_size)
    pre = predict(model, items, batches, pad_id, device, None)
    base_rows = row_scores(queries, len(rows), pre, pre)
    base = aggregate(base_rows, edit_index)
    meta["n_scored_tokens"] = len(items)

    results: dict[str, dict] = {}
    status: dict[str, str] = {}
    raw: dict[str, dict] = {}
    dumps: dict[str, list] = {}

    def score_entry(name: str) -> None:
        entry = outputs_dir / name
        runner = None
        patch = None
        try:
            patch, sites = load_patch(entry, model, device)
            try:
                before = fingerprint(patch)
                stable = fingerprint(patch) == before
            except Exception:  # noqa: BLE001
                before, stable = None, False
            tensors_before = tensor_fingerprint(patch)
            runner = PatchRunner(model, patch, sites)
            post = predict(model, items, batches, pad_id, device, runner)
            runner.close()
            runner = None
            if tensor_fingerprint(patch) != tensors_before or (stable and fingerprint(patch) != before):
                raise PatchError("patch changed its own state while being evaluated (patches must be stateless)")
            per_row = row_scores(queries, len(rows), post, pre)
            metrics = aggregate(per_row, edit_index)
            raw[name] = metrics
            dumps[name] = per_row
            fails = gate_failures(metrics, base)
            if fails:
                results[name] = dict(WORST)
                status[name] = "failed constraint: " + "; ".join(fails)
            else:
                results[name] = metrics
                status[name] = "ok"
        except Exception as exc:  # noqa: BLE001
            results[name] = dict(WORST)
            status[name] = f"failed: {exc}"
            if not isinstance(exc, PatchError):
                traceback.print_exc()
        finally:
            if runner is not None:
                runner.close()
            del patch
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print(f"[{SLICE}] {name}: {status[name]} {json.dumps(raw.get(name, {}))}", flush=True)

    for name in ranked + diag:
        score_entry(name)

    diagnostics = {"unedited_base_model": base}
    for name in diag:
        diagnostics[name] = raw.get(name, dict(WORST))
    payload = {
        "_metadata": meta,
        "experiments": {
            EXPERIMENT: {
                "results": {n: results[n] for n in ranked},
                "_metadata": {
                    "status": {n: status[n] for n in ranked},
                    "ungated_metrics": {n: raw[n] for n in ranked if n in raw},
                },
            }
        },
        "diagnostics": diagnostics,
        "_diagnostics_status": {n: status[n] for n in diag},
    }
    write_scores(Path(args.scores), payload)
    if args.dump_rows:
        Path(args.dump_rows).write_text(json.dumps({"edit_index": edit_index, "base": base_rows, "entries": dumps}))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
