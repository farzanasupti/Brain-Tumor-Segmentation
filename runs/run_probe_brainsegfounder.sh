#!/bin/bash
# BrainSegFounder 3D decoy-step probe; waits for run_probe_3d.sh and run_probe_nnunet.sh (the GPU is too small to share).
# Needs ~/.cache/brainsegfounder/model_weights_BRATS-finetune.pt (huggingface.co/smilelab/BrainSegFounder,
# UK Biobank MTA terms). Relaunch from the repo root:
#   setsid nohup systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block \
#     bash runs/run_probe_brainsegfounder.sh >> runs/probe.log 2>&1 < /dev/null &
# A finished run leaves its CSV and is skipped; an unfinished one resumes from its .part file.
set -euo pipefail
R=/home/ternary/git/Brain-Tumor-Segmentation
PY=/home/ternary/.cache/fm3d/venv/bin/python
CKPT=$HOME/.cache/brainsegfounder/model_weights_BRATS-finetune.pt
f=$R/runs/probe/brats3d_brainsegfounder.csv
cd $R
stage() { echo "[$(date '+%F %T')] $*"; }
[ -s "$CKPT" ] || { stage "no BrainSegFounder checkpoint at $CKPT"; exit 1; }
while pgrep -f "bash runs/run_probe_(3d|nnunet).sh" > /dev/null; do sleep 60; done
[ -s $f ] && exit 0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage "brats3d brainsegfounder"
$PY -u foundation_probe_3d.py --model brainsegfounder --out $f.part --resume 2>&1 | { grep -v -i -E "warn" || true; }
mv $f.part $f
stage "BrainSegFounder probe finished"
