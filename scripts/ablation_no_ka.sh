#!/bin/bash
# Paper Table 5 ablation: re-export the trained MEMOIR memory with conditional
# knowledge activation disabled (the prompt's own TopHash mask is used and the
# memory is always active). Needs outputs/memoir_qwen/memoir_state.pt from
# scripts/method.sh. Writes the diagnostic entry outputs/diag_memoir_no_ka/.

set -euo pipefail
cd "$(dirname "$0")/.."

python -m method.memoir_patch \
  --state outputs/memoir_qwen/memoir_state.pt \
  --out outputs/diag_memoir_no_ka \
  --route no_ka
