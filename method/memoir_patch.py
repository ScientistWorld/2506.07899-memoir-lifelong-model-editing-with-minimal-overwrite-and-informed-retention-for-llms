#!/usr/bin/env python3
"""MEMOIR inference module, exported as a TorchScript edit patch.

The patch implements MEMOIR's inference path (paper Sec. 3.2, Eq. 4) on the
edited layer ``model.layers.<L>.mlp.down_proj``:

    FFN_edited(a(x)) = W0 a(x) + Wm (M(a(x_match)) * a(x))   if R_match(x) >= tau
                     = W0 a(x)                               otherwise

where M is TopHash (top-k of |de-centred mean prompt activation|, then a fixed
random permutation) and R_match is the best mask overlap with the stored edit
masks. Route modes:

  0 paper     - Eq. 4 (conditional knowledge activation).
  1 no_ka     - ablation of Table 5: use the prompt's own mask, memory always on.
  2 cosine    - activation decided as in Eq. 4, but among the stored keys whose
                overlap clears tau, the edit is chosen by cosine similarity of the
                de-centred mean activations (a variant used by the gym's audit).
  3 dense     - dense residual memory always active (fine-tuning style baseline).

``python -m method.memoir_patch --state S --out DIR --route paper`` re-exports a
patch from a saved editing state (``memoir_state.pt``) without re-editing.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROUTES = {"paper": 0, "no_ka": 1, "cosine": 2, "dense": 3}


class MemoirPatch(torch.nn.Module):
    def __init__(
        self,
        site: str,
        new_weight: Tensor,
        key_masks: Tensor,
        key_owner: Tensor,
        write_masks: Tensor,
        key_vecs: Tensor,
        permutation: Tensor,
        background_mean: Tensor,
        top_k: int,
        tau: float,
        route_mode: int,
    ):
        super().__init__()
        self.sites = [site]
        self.register_buffer("new_weight", new_weight.float().contiguous())
        self.register_buffer("key_masks", key_masks.bool().contiguous())
        self.register_buffer("key_owner", key_owner.long().contiguous())
        self.register_buffer("write_masks", write_masks.bool().contiguous())
        self.register_buffer("key_vecs", key_vecs.half().contiguous())
        self.register_buffer("permutation", permutation.long().contiguous())
        self.register_buffer("background_mean", background_mean.float().contiguous())
        self.top_k = int(top_k)
        self.tau = float(tau)
        self.route_mode = int(route_mode)

    def query_mask(self, feat: Tensor) -> Tensor:
        idx = torch.topk(feat.abs(), self.top_k)[1]
        idx = self.permutation.index_select(0, idx)
        m = torch.zeros(feat.shape[0], dtype=torch.float32, device=feat.device)
        m = m.index_fill(0, idx, 1.0)
        return m > 0.5

    def forward(self, site: int, x: Tensor, y: Tensor, prompt_len: int) -> Tensor:
        xf = x.float()
        if self.route_mode == 3:
            res = F.linear(xf, self.new_weight)
            return (y.float() + res).to(y.dtype)
        n = prompt_len
        if n < 1:
            n = 1
        if n > xf.shape[1]:
            n = xf.shape[1]
        feat = xf[0, :n, :].mean(dim=0) - self.background_mean
        cur = self.query_mask(feat)
        if self.route_mode == 1:
            mask = cur
        else:
            if self.key_masks.shape[0] == 0:
                return y
            overlaps = (self.key_masks & cur.unsqueeze(0)).sum(dim=1).float() / float(self.top_k)
            best = int(torch.argmax(overlaps))
            if float(overlaps[best]) < self.tau:
                return y
            if self.route_mode == 2 and self.key_vecs.shape[0] == self.key_masks.shape[0]:
                sims = F.cosine_similarity(self.key_vecs.float(), feat.unsqueeze(0), dim=1)
                sims = torch.where(overlaps >= self.tau, sims, torch.full_like(sims, -2.0))
                best = int(torch.argmax(sims))
            mask = self.write_masks[int(self.key_owner[best])]
        res = F.linear(xf * mask.to(xf.dtype), self.new_weight)
        return (y.float() + res).to(y.dtype)


def build_patch(
    state: dict,
    route: str = "paper",
    tau: float | None = None,
    keys: str = "edit",
    limit_edits: int | None = None,
) -> MemoirPatch:
    cfg = state["config"]
    site = f"model.layers.{cfg['layer_index']}.mlp.down_proj"
    new_weight = state["new_weight"]
    d_in = new_weight.shape[1]
    empty_masks = torch.zeros(0, d_in, dtype=torch.bool)
    empty_vecs = torch.zeros(0, d_in, dtype=torch.float16)
    if route == "dense" or state.get("edit_masks") is None:
        return MemoirPatch(
            site, new_weight, empty_masks, torch.zeros(0, dtype=torch.long), empty_masks, empty_vecs,
            torch.arange(d_in), torch.zeros(d_in), 1, 1.0, ROUTES["dense"],
        )
    edit_masks = state["edit_masks"]
    n_edits = edit_masks.shape[0]
    owners = torch.arange(n_edits)
    key_masks = [edit_masks]
    key_owner = [owners]
    key_vecs = [state["edit_keys"]]
    if keys in ("edit+aug",):
        aug = state["aug_masks"]  # [T, A, D]
        key_masks.append(aug.reshape(-1, d_in))
        key_owner.append(owners.repeat_interleave(aug.shape[1]))
        key_vecs = None
    if keys in ("edit+extra",):
        key_masks.append(state["extra_masks"])
        key_owner.append(state["extra_owner"])
        key_vecs = None
    km = torch.cat(key_masks)
    ko = torch.cat(key_owner)
    if limit_edits is not None:
        keep = ko < limit_edits
        km, ko = km[keep], ko[keep]
    kv = key_vecs[0] if (key_vecs is not None and route == "cosine") else empty_vecs
    if limit_edits is not None and kv.shape[0]:
        kv = kv[:limit_edits]
    return MemoirPatch(
        site,
        new_weight,
        km,
        ko,
        edit_masks,
        kv,
        state["permutation"],
        state["background_mean"],
        int(cfg["top_k"]),
        float(cfg["tau"] if tau is None else tau),
        ROUTES[route],
    )


def save_patch(module: torch.nn.Module, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "edit_patch.pt"
    torch.jit.save(torch.jit.script(module), str(path))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a MEMOIR edit patch from a saved editing state.")
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", choices=sorted(ROUTES), default="paper")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--keys", choices=["edit", "edit+aug", "edit+extra"], default="edit")
    ap.add_argument("--limit-edits", type=int, default=None)
    args = ap.parse_args()
    state = torch.load(args.state, map_location="cpu", weights_only=False)
    path = save_patch(build_patch(state, args.route, args.tau, args.keys, args.limit_edits), Path(args.out))
    print(f"wrote {path} ({path.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
