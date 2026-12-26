#!/bin/bash
set -e

python run_postprocess.py \
  # Input your own path for data directory
  --pct-dir /path/to/data_dir \
  # Input your own path for data directory
  --ct-dir /path/to/data_dir \
  # Input your own path for mask directory
  --mask-dir /path/to/masks \
  --t_bone 100 \
  --steps pct_skull_clean dice hd95 \
  --pct-suffix _qt.nii.gz \
