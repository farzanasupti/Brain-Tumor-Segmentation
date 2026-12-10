#!/bin/bash
# Supervised SwinUNETR baseline (MONAI BraTS 2021 fold 0, no pretraining), 3D decoy-step probe;
# waits for runs/run_probe_brainsegfounder.sh, which itself waits for run_probe_3d.sh (one GPU job at a time).
# Needs ~/.cache/swinunetr-brats21/fold0_model.pt (MONAI-extra-test-data release 0.8.1). Relaunch from the repo root:
#   setsid nohup systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block \
#     bash runs/run_probe_swinunetr.sh >> runs/probe.log 2>&1 < /dev/null &
# A finished run leaves its CSV and is skipped; an unfinished one resumes from its .part file.
set -euo pipefail
R=/home/ternary/git/Brain-Tumor-Segmentation
PY=/home/ternary/.cache/fm3d/venv/bin/python
CKPT=$HOME/.cache/swinunetr-brats21/fold0_model.pt
f=$R/runs/probe/brats3d_swinunetr.csv
cd $R
stage() { echo "[$(date '+%F %T')] $*"; }
[ -s "$CKPT" ] || { stage "no SwinUNETR checkpoint at $CKPT"; exit 1; }
while pgrep -f "bash runs/run_probe_(3d|brainsegfounder).sh" > /dev/null; do sleep 60; done
[ -s $f ] && exit 0
stage "brats3d swinunetr"
$PY -u foundation_probe_3d.py --model swinunetr --out $f.part --resume 2>&1 | { grep -v -i -E "warn" || true; }
mv $f.part $f
stage "SwinUNETR probe finished"
