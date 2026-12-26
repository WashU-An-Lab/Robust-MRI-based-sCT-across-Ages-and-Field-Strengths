import os
import time
import numpy as np
import itk


def _save_npy_atomic(path, array):
    tmp_path = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp_path, array)
    os.replace(tmp_path, path)


def Save_transformed_points(folder, subject, force=False):
    """Compute and save normalized canonical coordinate matrices directly via Transformix deformation field.

    Produces <folder>/CoordinateMatrix/<subject>_coord{x,y,z}.npy with shape (Z, Y, X)
    and dtype float32 in [0, 1], mathematically identical to transforming points.txt
    through transformix_filter and parsing outputpoints.txt, without creating ~20 GB
    intermediate text files.
    """
    starttime = time.time()
    coord_dir = os.path.join(folder, "CoordinateMatrix")
    os.makedirs(coord_dir, exist_ok=True)

    coordinatex = os.path.join(coord_dir, f"{subject}_coordx.npy")
    coordinatey = os.path.join(coord_dir, f"{subject}_coordy.npy")
    coordinatez = os.path.join(coord_dir, f"{subject}_coordz.npy")

    if (
        not force
        and os.path.exists(coordinatex)
        and os.path.exists(coordinatey)
        and os.path.exists(coordinatez)
    ):
        print(f"[Save_transformed_points] Subject {subject} coordinates already exist.", flush=True)
        return True

    inv_dir_path = os.path.join(folder, "elastix", f"reg_{subject}", "Inversemap")
    tp0 = os.path.join(inv_dir_path, "TransformParameters.0.txt")
    tp1 = os.path.join(inv_dir_path, "TransformParameters.1.txt")
    fixed_img_path = os.path.join(folder, f"{subject}_r1.nii.gz")

    for label, p in (
        ("TransformParameters.0.txt", tp0),
        ("TransformParameters.1.txt", tp1),
        ("fixed image", fixed_img_path),
    ):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {label} for subject {subject}: {p}")

    print(f"[Save_transformed_points] Subject {subject} computing deformation field...", flush=True)
    fixed_img = itk.imread(fixed_img_path, itk.F)

    param_obj = itk.ParameterObject.New()
    param_obj.AddParameterFile(tp0)
    param_obj.AddParameterFile(tp1)
    param_obj.SetParameter(0, "InitialTransformParameterFileName", ["NoInitialTransform"])
    param_obj.SetParameter(1, "InitialTransformParameterFileName", [tp0])

    tfx = itk.TransformixFilter.New(fixed_img)
    tfx.SetTransformParameterObject(param_obj)
    tfx.ComputeDeformationFieldOn()
    tfx.SetLogToConsole(False)
    tfx.Update()

    df = itk.array_from_image(tfx.GetOutputDeformationField())  # (Z, Y, X, 3) float32
    nz, ny, nx, _ = df.shape

    spacing = np.array(fixed_img.GetSpacing(), dtype=np.float64)
    direction = np.array(fixed_img.GetDirection(), dtype=np.float64)
    inv_dir = np.linalg.inv(direction)

    # Convert physical displacement (dx, dy, dz) into continuous index shift:
    # delta_idx = inv(direction) @ disp / spacing
    # Row i of M = inv_dir / spacing[:, None] maps physical disp -> index shift along axis i (x=0, y=1, z=2).
    M = (inv_dir / spacing[:, None]).astype(np.float64)

    # X coordinate (axis 0 in ITK, axis 2 in numpy (Z, Y, X))
    base_x = np.arange(nx, dtype=np.float64).reshape(1, 1, nx)
    delta_x = M[0, 0] * df[..., 0] + M[0, 1] * df[..., 1] + M[0, 2] * df[..., 2]
    idx_x = np.floor(base_x + delta_x + 0.5)
    np.clip(idx_x, 0, nx - 1, out=idx_x)
    coord_x = (idx_x / float(nx - 1)).astype(np.float32)
    del delta_x, idx_x
    _save_npy_atomic(coordinatex, coord_x)
    del coord_x

    # Y coordinate (axis 1 in ITK, axis 1 in numpy (Z, Y, X))
    base_y = np.arange(ny, dtype=np.float64).reshape(1, ny, 1)
    delta_y = M[1, 0] * df[..., 0] + M[1, 1] * df[..., 1] + M[1, 2] * df[..., 2]
    idx_y = np.floor(base_y + delta_y + 0.5)
    np.clip(idx_y, 0, ny - 1, out=idx_y)
    coord_y = (idx_y / float(ny - 1)).astype(np.float32)
    del delta_y, idx_y
    _save_npy_atomic(coordinatey, coord_y)
    del coord_y

    # Z coordinate (axis 2 in ITK, axis 0 in numpy (Z, Y, X))
    base_z = np.arange(nz, dtype=np.float64).reshape(nz, 1, 1)
    delta_z = M[2, 0] * df[..., 0] + M[2, 1] * df[..., 1] + M[2, 2] * df[..., 2]
    idx_z = np.floor(base_z + delta_z + 0.5)
    np.clip(idx_z, 0, nz - 1, out=idx_z)
    coord_z = (idx_z / float(nz - 1)).astype(np.float32)
    del delta_z, idx_z, df
    _save_npy_atomic(coordinatez, coord_z)
    del coord_z

    print(
        f"[Save_transformed_points] Subject {subject} done in {time.time() - starttime:.1f}s.",
        flush=True,
    )
    return True
