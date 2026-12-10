#!/bin/bash
# Supervised nnU-Net baseline (released nnU-Net v1 Task001_BrainTumour 3d_fullres, each case run by the fold
# that held it out), 3D decoy-step probe; waits for the 3D, BrainSegFounder and SwinUNETR queues (one GPU job).
# Needs ~/.cache/nnunet-v1/3d_fullres (Zenodo 4003545) and the v1.7.1 source in ~/.cache/nnunet-v1/src.
# Relaunch from the repo root:
#   setsid nohup systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block \
#     bash runs/run_probe_nnunet.sh >> runs/probe.log 2>&1 < /dev/null &
# A finished run leaves its CSV and is skipped; an unfinished one resumes from its .part file.
set -euo pipefail
R=/home/ternary/git/Brain-Tumor-Segmentation
PY=/home/ternary/.cache/fm3d/venv/bin/python
W=$HOME/.cache/nnunet-v1/3d_fullres/Task001_BrainTumour/nnUNetTrainerV2__nnUNetPlansv2.1
f=$R/runs/probe/brats3d_nnunet.csv
cd $R
stage() { echo "[$(date '+%F %T')] $*"; }
[ -s "$W/fold_4/model_final_checkpoint.model" ] || { stage "no nnU-Net v1 models under $W"; exit 1; }
while pgrep -f "bash runs/run_probe_(3d|brainsegfounder|swinunetr).sh" > /dev/null; do sleep 60; done
[ -s $f ] && exit 0
stage "brats3d nnunet"
$PY -u foundation_probe_3d.py --model nnunet --out $f.part --resume 2>&1 | { grep -v -i -E "warn|cite the following|Isensee|questions or suggestions|^$" || true; }
mv $f.part $f
stage "nnU-Net probe finished"
