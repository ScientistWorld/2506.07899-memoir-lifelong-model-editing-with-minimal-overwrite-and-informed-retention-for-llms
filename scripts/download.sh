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
# Estimated total download size: ~3.1 GB (base model only)
# Estimated disk usage after extraction: ~3.1 GB
#
# This portability script writes all resources to workspace-local paths
# under data/downloads/ so a future user with only this repository can
# recreate the required inputs.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads/models

download_file() {
  local url="$1"
  local output="$2"
  if [ ! -f "$output" ]; then
    mkdir -p "$(dirname "$output")"
    curl --fail -L --continue-at - "$url" -o "$output"
  fi
}

# Base model (pinned revision). The scorers verify these files by sha256
# (eval/*/model_files.json), so a modified copy is rejected.
QWEN_REVISION="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
QWEN_BASE_URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/${QWEN_REVISION}"
QWEN_DIR="data/downloads/models/Qwen2.5-1.5B-Instruct"
for file in \
  config.json \
  generation_config.json \
  merges.txt \
  model.safetensors \
  tokenizer.json \
  tokenizer_config.json \
  vocab.json
do
  download_file "${QWEN_BASE_URL}/${file}" "${QWEN_DIR}/${file}"
done

# The edit stream and its evaluation prompts are committed under
# data/zsre_stream/ (built from KnowEdit ZsRE and NQ-open by a provenance script
# kept with the hidden test); nothing else needs downloading.
