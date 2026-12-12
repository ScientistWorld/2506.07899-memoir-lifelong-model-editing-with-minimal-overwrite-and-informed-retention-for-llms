#!/bin/bash
# Compute-job entry point. Iteration 11 (hardening), job 2: train-slice
# calibration of tau and of two alternative paper settings (hidden test unused).
# Afterwards this file reverts to `bash scripts/reproduce.sh`.
set -uo pipefail
cd /home/user
bash hardening/calibrate.sh
