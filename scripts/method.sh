#!/bin/bash
# Run the paper's method (MEMOIR) over the fixed 1000-edit ZsRE stream and
# export its edit patch to outputs/memoir_qwen/ (the scored entry). The
# no-conditional-activation ablation of the same trained memory is exported to
# outputs/diag_memoir_no_ka/ (a diagnostic, not ranked).
#
# Usage: bash scripts/method.sh        (DEVICE=cuda:0, SEED=7 by default)

set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-auto}"
SEED="${SEED:-7}"

python -m method.memoir_qwen \
  --output-dir outputs/memoir_qwen \
  --ablation-output-dir outputs/diag_memoir_no_ka \
  --seed "$SEED" \
  --device "$DEVICE" \
  ${METHOD_EXTRA_ARGS:-}
