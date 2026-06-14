#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~3.0 GB
# Estimated disk usage after extraction: ~3.0 GB
#
# This portability script writes all resources to workspace-local paths
# under data/downloads/ so a future user with only this repository can
# recreate the required inputs.

set -e

cd /home/user

mkdir -p data/downloads/knowedit/ZsRE data/downloads/models data/processed

if [ ! -f data/downloads/knowedit/ZsRE/ZsRE-test-all.json ]; then
  curl -L \
    https://huggingface.co/datasets/zjunlp/KnowEdit/resolve/main/benchmark/ZsRE/ZsRE-test-all.json \
    -o data/downloads/knowedit/ZsRE/ZsRE-test-all.json
fi

if [ ! -e data/downloads/models/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/models/Qwen2.5-1.5B-Instruct \
    --local-dir-use-symlinks False
fi

python data/prepare_zsre.py --n-edits "${N_EDITS:-24}" --n-background 32
