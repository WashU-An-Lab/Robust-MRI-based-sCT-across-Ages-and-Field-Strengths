# sCT post-processing pipeline

This replaces the old scripts where paths were hard-coded and code ran immediately after import.

## Files

- `skull_postprocess_tools.py`: reusable functions. Import this in notebooks/scripts.
- `run_postprocess.py`: command-line runner.

## Common use: original evaluation pipeline

```bash
python run_postprocess.py \
  --pct-dir /path/to/validation_data \
  --ct-dir /path/to/ct_dir \
  --mask-dir /path/to/data_dir \
  --subjects 032 \
  --steps segment_pct segment_ct artifact metrics
```

This will create/use:

```text
<pct-dir>/bone_mk/
<pct-dir>/bone_mk/clean/
<pct-dir>/bone_mk/artifacts/
<pct-dir>/clean/
<ct-dir>/bone_mk/
<pct-dir>/metrics_mask.csv
<pct-dir>/metrics_dice.csv
<pct-dir>/metrics_hd95.csv
```

## Use a subject list file

Create `subjects.txt`:

```text
032
041
159
```

Then run:

```bash
python run_postprocess.py \
  --pct-dir /path/to/pred_sct \
  --ct-dir /path/to/ct \
  --mask-dir /path/to/head_mask \
  --subjects-file subjects.txt \
  --steps segment_pct segment_ct artifact metrics
 
```

## Simple skull-clean pipeline with brain mask

Use this when you want the `skull_clean_simple` logic:

```bash
python run_postprocess.py \
  --pct-dir /path/to/pct_dir \
  --mask-dir /path/to/masks \
  --brain-mask-dir /path/to/pct_dir \
  --steps skull_clean apply_simple_artifact \
  --vox-mm 0.4 \
  --artifact-value 30
```

## Notes

- Nothing runs when importing `skull_postprocess_tools.py`.
- `--subjects` can be omitted; IDs are inferred from `<pct-dir>/*_qt.nii.gz`.
- Add `--overwrite` to regenerate existing outputs.
- The pipeline still uses your existing project functions for segmentation/metrics:
  - `segment_bone_mk`
  - `bone_artifacts.build_artifacts_then_apply`
  - `compute_ssim_psnr_batch`
  - `Calculate_Dice.calculate_dice`
  - `seg_metrics`
