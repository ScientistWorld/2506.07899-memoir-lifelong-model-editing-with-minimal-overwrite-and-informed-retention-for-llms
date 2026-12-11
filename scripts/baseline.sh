#!/bin/bash
# Baselines (diagnostics, not ranked):
#   outputs/diag_no_edit      - the unedited model (identity patch);
#   outputs/diag_ft_residual  - fine-tuning style baseline: the same residual copy
#                               of the edited layer trained with the same SGD, but
#                               dense (no TopHash mask) and always active.
#
# Usage: bash scripts/baseline.sh

set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-auto}"

python -m baseline.no_edit_patch --output-dir outputs/diag_no_edit
python -m method.memoir_qwen --mode dense --seed 7 --device "$DEVICE" --output-dir outputs/diag_ft_residual
