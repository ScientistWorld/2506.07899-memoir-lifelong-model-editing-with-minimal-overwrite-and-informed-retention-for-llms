#!/bin/bash
# Standard evaluation entry point: scores every method under outputs/ on the
# visible train rows (scripts/evaluate_train.sh) and mirrors the result to
# scoring/scores.json. Never imports method/.

set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh "$@"
cp scoring/scores_train.json scoring/scores.json
