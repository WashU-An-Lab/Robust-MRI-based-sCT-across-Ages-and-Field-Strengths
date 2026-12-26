# py_preproc — Python port of the MATLAB CT / MRI preprocessing

This package replaces the MATLAB pipeline in `../OldMatlabCode` (`Main_low.m`,
`CT_preprocessing.m`, `MRI_Preprocessing.m` and the helpers in `Scripts/` and `Utility/`).
Function names and file-naming conventions follow the MATLAB code, and each module says
which `.m` file it ports.

Run everything as a module **from the `Preprocessing` folder**:

```bash
cd Preprocessing
python -m py_preproc.ct_preprocessing  --help
python -m py_preproc.mri_preprocessing --help
python -m py_preproc.main_low          --help
```

## Entry points

### `ct_preprocessing.py` (CT_preprocessing.m)
```bash
python -m py_preproc.ct_preprocessing --subjects 033 034 \
    --center-folder /path/Center --dcm-ct-folder /path/CT_Dicom --n-jobs 4
```
Steps: dcm2nii → HU fix → resample to 0.4 mm (fallback 0.45 mm) → levelset head mask →
largest region → threshold segmentation (`seg_mk`: 0 bg, 1 air < −200, 2 soft tissue,
3 bone ≥ 150 HU) → weighted bone mask (bone = 10) → `add_seg` → CT normalisation.
Histogram normalisation and edge filtering are commented out, as in the MATLAB file.

### `mri_preprocessing.py` (MRI_Preprocessing.m)
```bash
python -m py_preproc.mri_preprocessing --subjects 033 \
    --dcm-mr-folder /path/MRI_Dicom --center-folder /path/Center \
    --coil 32 --field 3T --use-registration
```
Steps: (optional) reorient recon to RAS → N4 bias correction → 12-dof FLIRT MR → CT
(weighted by `weighted_bone_mk`) → (optional) levelset `r1_mk` + intersection `mk` →
per-subject MR normalisation → `<id>_r1.nii.gz`.
Useful flags: `--recon-folder` (t3_b1 / homotopy recons stored in scanner order),
`--ref-folder` (orientation check against old `<id>_dcm.nii.gz`), `--ct-folder` (symlink CT
inputs from Shrink_FOV), `--skip-bias-correction`, `--generate-mask`, `--input-name`.
Full examples are in the module docstring.

### `main_low.py` (Main_low.m)
Full CT + MR + "shrink FOV" pipeline for the Resolution_444 dataset, with the old MATLAB
argument lists mapped onto the current helpers.
```bash
python -m py_preproc.main_low --steps ct mr shrink --n-jobs 4
```
Paths are hard-coded at the top (`/path/to/data_dir`); the shrink step reads
`remove_slices.xlsx` from row 48 onward.

## Modules

| Module | Contents |
|---|---|
| `config.py` | Paths to external tools. Override with environment variables. |
| `io_utils.py` | NIfTI read/write with MATLAB semantics (raw stored values, reference header), `load_names`, `link_inputs`, `run` (shell), `pmap` (parfor replacement). |
| `conversion.py` | dcm2niix wrapper, HU fix (`scl_inter −8192 → −1024`), Analyze → DICOM. |
| `resample_register.py` | FSL FLIRT resampling (0.4 mm 550×550×500, 0.45 mm 488×488×464), 12-dof registration, applying saved matrices, ANTs N4 bias correction. |
| `masks.py` | CMTK levelset head mask, largest region, threshold / k-means segmentation, weighted bone mask, intersection mask, removing lower slices. |
| `intensity.py` | Bone histogram normalisation (LIR 251.5, mean 889.8, HIR 1570.0), `add_seg`, edge sharpening, CT normalisation ((CT − mean)/(2·std), clipped to [−2, 2]), MR normalisation. |
| `morphology.py` | Python versions of `bwmorph(...,'bridge')`, `imfill holes`, `bwlabeln`, 1-D k-means. |
| `recon_input.py` | Reorders LPS-stored recons to RAS so FLIRT does not start 180° off, with an optional 16-variant orientation check. |
| `__init__.py` | Re-exports the main functions. |

## External tools and a dependency on OldMatlabCode

`config.py` looks for the CMTK `levelset` binary in `Preprocessing/bin/` and then
**`Preprocessing/OldMatlabCode/bin/`**, and for the template DICOMs in
`Preprocessing/sample_dicom/` and then **`Preprocessing/OldMatlabCode/sample_dicom/`**.
Those two folders currently exist only inside `OldMatlabCode`, so keep them if you clean
that folder up (or move them up to `Preprocessing/`). Every path can also be overridden
with an environment variable: `LEVELSET`, `SAMPLE_DICOM_ROOT`, `DCM2NIIX`
(default `/path/to/dcm2niix`), `PREPROCESSING_ROOT`.

FSL (`flirt`, `fslcreatehd`, `fast`, with `$FSLDIR` set) and ANTs
(`N4BiasFieldCorrection`) must be on `PATH`.

## Python dependencies
numpy, scipy, nibabel, pandas (+ openpyxl for `main_low` shrink step).

## Naming conventions (same as MATLAB)
- 3-digit IDs are RSB subjects (`RSB-xxx`), 2-digit IDs are SB subjects (`SB-0xx`).
- `<id>_nonorm_ct`, `<id>_ct_mk`, `<id>_seg_mk`, `<id>_weighted_bone_mk`, `<id>_trans_ct`,
  `<id>_edge_trans_ct`, `<id>_ct` (normalised CT), `<id>_correction_MR` (N4),
  `<id>_nonorm_r1`, `<id>_r1_mk`, `<id>_mk` (intersection), `<id>_r1` (normalised MR).
- `transform_matrix/<id>_transform_1.mat`: FLIRT MR → CT matrix.
