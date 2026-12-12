#!/bin/bash
# Compute-job entry point: reproduce the reference end to end (MEMOIR on the
# 1000-edit stream + diagnostics, then train and hidden-test scoring).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
