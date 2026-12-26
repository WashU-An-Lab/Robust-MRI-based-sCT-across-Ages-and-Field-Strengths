# elastix — atlas registration and canonical coordinate maps

This folder registers the **atlas subject (ID `55`)** to each subject's MRI with
ITK-Elastix (affine + B-spline). It then turns the deformation into three
**coordinate maps** (`<id>_coordx/y/z.npy`). Each map stores, for every voxel of the
subject image, the normalised atlas voxel position it corresponds to. These maps are the
"Coord" inputs used by the sCT models (ModelR2_Coord, ModelC_Coord, ...).

## Current pipeline (use this)

```
Main.py
 ├── test_run_elastix.Run_elastix()            # Elastix: atlas 55 (moving) -> subject (fixed)
 └── Save_transformed_points.Save_transformed_points()   # deformation field -> coord .npy
```

```bash
python Main.py \
  --atlas-folder  /path/to/data_dir \
  --atlas-id 55 \
  --subject-folders /path/to/data_dir \
                    /path/to/data_dir \
  --n-jobs 8 --itk-threads 8
# optional: --subjects 032 041   --force   --force-coords
```

### Inputs (per subject folder)
| File | Meaning |
|---|---|
| `<id>_r1.nii.gz` | Preprocessed, head-masked MRI (fixed image). Subjects are found by this suffix. |
| `<id>_mk.nii.gz` | Head mask (optional). Background outside it is set to the image minimum before registration. |
| `<atlas-folder>/55_r1.nii.gz` | Atlas MRI (moving image). |
| `.../Shrink_FOV/elastix/parameter_file0.txt`, `parameter_file1.txt` | Elastix parameter files (affine, B-spline). They are **not in this folder**; `Main.py` copies them from the server path `param_src_dir` into each subject folder. |

### Outputs (per subject folder)
| File | Meaning |
|---|---|
| `elastix/reg_<id>/Inversemap/TransformParameters.0.txt`, `.1.txt` | Affine and B-spline transforms. |
| `elastix/reg_<id>/Inversemap/result.nii.gz` | Atlas warped onto the subject (for QC). |
| `CoordinateMatrix/<id>_coordx.npy` (`y`, `z`) | float32, shape (Z, Y, X), values in [0, 1] = atlas index / (size − 1). |

`Save_transformed_points` computes the maps directly from the Transformix deformation
field. This replaces the old approach (write every voxel to `points.txt`, run
Transformix on the points, parse `outputpoints.txt`), which produced ~20 GB text files.
The result is the same.

Note on naming: the folder is called `Inversemap`, but the transform goes from atlas
(moving) to subject (fixed). So the maps answer "which atlas voxel does this subject
voxel come from".

## File list

| File | Status | What it does |
|---|---|---|
| `Main.py` | **current** | CLI entry point. Runs subjects in parallel (spawn pool). |
| `test_run_elastix.py` | **current** | `Run_elastix()`: affine + B-spline registration, skips subjects that are already done. |
| `Save_transformed_points.py` | **current** | `Save_transformed_points()`: deformation field → normalised coordinate maps. |
| `load_names.py` | helper | Reads one subject ID per line from a txt file. |
| `Run_transform.py` | legacy | `transform_points()`: old Transformix point-set route (`points.txt` → `outputpoints.txt`). |
| `create_empty_points.py`, `add_extra_lines_to_txtfile.py`, `copyfile.py` | legacy | Build `points.txt` for the old point-set route. **Broken**: `'%s/elastix/points.txt' % (folder, subject)` has two arguments for one `%s`. |
| `Load_points.py`, `Load_outputpoints.py` | legacy | Parse `outputpoints.txt` into 500×550×550 coordinate arrays; `Load_points.py` also has a second half that min–max normalises them. Hard-coded `/path/to/data_dir` paths. |
| `convert_point_to_images.py` | QC / legacy | Pushes a subject image through its coordinate maps into atlas space to check the maps. Runs on subject `026` when imported. |
| `Inverse_transform.py` | legacy | Inverse registration (DisplacementMagnitudePenalty) to get atlas → subject maps; hard-coded to atlas 55. |
| `transform_images.py` | legacy | Applies the inverse transform to a pCT (`<id>_edge_trans_ct`) to bring it into atlas space. |
| `Run_inverse.py` | legacy, **broken** | Calls `transform_points(subject)` and `Save_transformed_points(subject)` with old signatures (both now need a folder argument). |
| `Inverse_elastix.py` | **broken** | Uses undefined `subject`, `parameter_object`, `fixed_image`, `inverse_elastix`, `testing`. |
| `save_coordinate_as_image.py` | scratch | Early experiments with coordinate images; runs code at import and references undefined variables. |
| `test_script_points.py` | scratch | Early experiments; contains a syntax error (`dtype = delimiter = ';'`). |
| `Inverse/` | legacy | Older copies of the inverse-transform scripts. `*_qt` variants warp a predicted sCT (`<id>_qt.nii.gz`) into atlas space (`Registered_pCT/wraped_<id>_qt.nii.gz`), used by `../Post_processing/z_map.py`. |
| `%s/Shrink_FOV/` | **accidental** | Created by an unformatted `"%s/Shrink_FOV"` path. Holds a 605 MB `result.0.nii` and one TransformParameters file. Safe to delete. |
| `.vscode/launch.json` | editor | Empty VS Code config. |
| `__pycache__/` | cache | Python bytecode, regenerated automatically. |

Registration quality (mutual information between the warped atlas and the subject) is
computed in `../Post_processing/MutualInformation.py`.

## Dependencies
`itk-elastix` (provides `itk.elastix_registration_method`, `itk.TransformixFilter`), `numpy`.
Elastix threads per worker are set with `--itk-threads` (`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`).
