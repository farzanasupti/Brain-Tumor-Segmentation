#!/bin/bash
# Decoy-step probe, 3D models on BraTS volumes (foundation_probe_3d.py). Relaunch from the repo root:
#   setsid nohup systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block \
#     bash runs/run_probe_3d.sh >> runs/probe.log 2>&1 < /dev/null &
# Waits for the volume download (run_prep_brats3d.sh) to finish. Finished stages leave a CSV in
# runs/probe/ and are skipped on relaunch; an unfinished one resumes from its .part file.
set -euo pipefail
R=/home/ternary/git/Brain-Tumor-Segmentation
PY=/home/ternary/.cache/fm3d/venv/bin/python   # layered on bts-gpu: torchvision, torchio, SimpleITK
OUT=$R/runs/probe
cd $R
stage() { echo "[$(date '+%F %T')] $*"; }
while [ ! -s data/brats3d/manifest.csv ] || pgrep -f "prepare_brats_volumes.py --tar" > /dev/null; do sleep 60; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # nnInteractive fp32 needs it on 4 GB
for m in sammed3d nninteractive; do
  f=$OUT/brats3d_$m.csv
  [ -s $f ] && continue
  stage "brats3d $m"
  $PY -u foundation_probe_3d.py --model $m --out $f.part --resume 2>&1 | { grep -v -i -E "warn|zoom out|refinement necessary|Total time|license" || true; }
  mv $f.part $f
done
stage "3D probe runs finished"
