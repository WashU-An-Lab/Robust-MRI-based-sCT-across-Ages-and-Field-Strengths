# nodeo — deformable MR → CT registration with Neural ODEs (NODEO)

This folder registers a subject's MRI (moving) onto the same subject's CT (fixed) with
NODEO, a Neural-ODE diffeomorphic registration. It is optimised per image pair on the GPU;
there is no training dataset. The output is a warped MRI on the CT grid plus the
displacement field.

## Run

`Run_registration_1.py` is the entry point.

```bash
python Run_registration_1.py \
  --moving-folder /path/to/data_dir \
  --fixed-folder  /path/to/data_dir \
  --output-folder /path/to/data_dir \
  --subjects 84            # or --subject-file ids.txt
  --device cuda:1
```

| Default | Value |
|---|---|
| moving image | `<moving-folder>/<id>_r1_45.nii.gz` (MRI) |
| fixed image | `<fixed-folder>/<id>_ct_45.nii.gz` (CT) |
| warped output | `<output-folder>/<id>_r1_45_reg.nii.gz` (CT geometry copied) |
| displacement field | `<output-folder>/<id>_R1_df.npy` |
| missing inputs | IDs appended to `missingMRI.txt` / `missingCT.txt` in the output folder |

Subjects whose `_reg.nii.gz` already exists are skipped.

## Method (`nodeo.py: registration`)
- Network `BrainNet` (velocity field, averaging kernel AK, window 15, down-sampling 2) solved with Euler steps of 0.001.
- 300 Adam iterations, lr 0.005.
- Loss = NCC (window 21) + 5e-5 · velocity magnitude + 0.5 · negative-Jacobian penalty + 0.5 · smoothness.
- Keeps the displacement field from the last 50 iterations with the lowest
  `loss_sim × loss_J`.

## File list

| File | Role |
|---|---|
| `Run_registration_1.py` | **Entry point** (CLI, loop over subjects, saving). |
| `nodeo.py` | `registration(device, moving, fixed)`: optimisation loop. |
| `Network.py` | `BrainNet` velocity network, Gaussian / averaging smoothing kernels. |
| `NeuralODE.py` | ODE solvers (Euler, RK), adjoint method, `NeuralODE` wrapper. |
| `Loss.py` | NCC, Jacobian determinant, negative-Jacobian, smoothness and magnitude losses. |
| `Utils.py` | `SpatialTransformer` (warping), grid generation, NIfTI load/save, Dice. |
| `Transform.py` | Applies a saved `<id>_R1_df.npy` to another image (e.g. a DL reconstruction). Hard-coded paths; runs on subject `03` when imported. |
| `inv_bone_ct.py` | Inverts bone intensities in a normalised CT (threshold −0.007) for MR-like contrast. Imported by `Run_registration_1.py` but **not used**. |
| `resample_img.py` | SimpleITK resample to 0.4 mm, 500×550×550. Imported but not used by the main script. |
| `load_names.py` | Reads subject IDs from a txt file. |
| `nodeo.ipynb` | Early notebook version of `nodeo.py`; does not run as is (`registration('gpu', ...)`, `moving = torch`). Superseded. |
| `readme.txt` | One line: "Run_registration_1.py is the main function." Replaced by this file. |
| `__pycache__/` | Python bytecode cache. |

## Dependencies
PyTorch with CUDA, SimpleITK, itk, numpy, matplotlib. Memory scales with the image size;
full 0.45 mm volumes (`*_45`) need a large GPU.
