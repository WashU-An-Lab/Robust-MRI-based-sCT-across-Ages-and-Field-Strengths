#!/bin/bash
set -e

python run_postprocess.py \
  # Input your own path for predicted CT (pCT/sCT) directory
  --pct_dir /path/to/pct_dir \
  # Input your own path for ground-truth CT directory
  --ct_dir /path/to/ct_dir \
  # Input your own path for mask directory
  --mask_dir /path/to/masks \
  # Input your own path for output directory
  --out_dir /path/to/output_dir \
  --steps ssim_psnr \
  --pct_suffix r1.nii.gz \
  --ct_suffix r1.nii.gz \
  --t_bone 150 \
  # Input your own path for brain mask directory
  --brain_mask_dir /path/to/brain_masks \
  --overwrite \
  --use_skull_clean \
  
