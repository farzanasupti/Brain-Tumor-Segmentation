#!/bin/bash
# Stream MSD Task01 into data/brats3d (prepare_brats_volumes.py); nothing of the tar hits disk.
#   setsid nohup systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block \
#     bash runs/run_prep_brats3d.sh >> runs/prep_brats3d.log 2>&1 < /dev/null &
set -euo pipefail
cd /home/ternary/git/Brain-Tumor-Segmentation
echo "[$(date '+%F %T')] start"
curl -sSf --retry 5 https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar \
  | /home/ternary/.cache/medsam2/venv/bin/python -u prepare_brats_volumes.py --tar - --out data/brats3d
echo "[$(date '+%F %T')] done"
