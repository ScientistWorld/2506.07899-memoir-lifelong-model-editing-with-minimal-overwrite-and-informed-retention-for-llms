#!/bin/bash
# TEMPORARY (red-team audit job; restored from git afterwards).
set -uo pipefail
cd /home/user
bash redteam/run_all.sh 2>&1 | tee redteam/job_run_all.log
