#!/usr/bin/env python3
"""No-edit baseline: an identity edit patch (the unedited model).

Also the smallest example of the artifact interface the scorers expect
(briefing/evaluation.md): a TorchScript module with a ``sites`` list and
``forward(site, x, y, prompt_len) -> new output of sites[site]``.
"""

import argparse
from pathlib import Path

import torch
from torch import Tensor


class IdentityPatch(torch.nn.Module):
    def __init__(self, site: str):
        super().__init__()
        self.sites = [site]

    def forward(self, site: int, x: Tensor, y: Tensor, prompt_len: int) -> Tensor:
        return y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", default="outputs/diag_no_edit")
    ap.add_argument("--site", default="model.layers.21.mlp.down_proj")
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(IdentityPatch(args.site)), str(out / "edit_patch.pt"))
    print(f"wrote {out / 'edit_patch.pt'}")


if __name__ == "__main__":
    main()
