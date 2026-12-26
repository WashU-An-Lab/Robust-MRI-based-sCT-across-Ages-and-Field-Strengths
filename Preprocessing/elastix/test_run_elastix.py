from shutil import copyfile
import os
import time
import itk


DEFAULT_PARAM_DIR = "/path/to/elastix_param_files"  # Input your own path for Elastix parameter files directory


def ensure_parameter_files(output_folder, param_source_dir=DEFAULT_PARAM_DIR):
    """Ensure parameter_file0.txt and parameter_file1.txt exist under output_folder/elastix."""
    elastix_dir = os.path.join(output_folder, "elastix")
    os.makedirs(elastix_dir, exist_ok=True)
    for fname in ("parameter_file0.txt", "parameter_file1.txt"):
        dst = os.path.join(elastix_dir, fname)
        if not os.path.exists(dst):
            src = os.path.join(param_source_dir, fname)
            tmp = f"{dst}.tmp.{os.getpid()}"
            copyfile(src, tmp)
            os.replace(tmp, dst)
    return (
        os.path.join(elastix_dir, "parameter_file0.txt"),
        os.path.join(elastix_dir, "parameter_file1.txt"),
    )


def Run_elastix(
    atlas_folder,
    subject_folder,
    subject_number,
    atlas_id="55",
    cleanup_intermediate_nii=True,
    param_source_dir=DEFAULT_PARAM_DIR,
    force=False,
):
    """Register atlas (<atlas_folder>/<atlas_id>_r1.nii.gz) to subject (<subject_folder>/<subject_number>_r1.nii.gz).

    Saves TransformParameters.0.txt, TransformParameters.1.txt, and result.nii.gz
    into <subject_folder>/elastix/reg_<subject_number>/Inversemap/.

    Note: fixed/moving masks are intentionally NOT passed to Elastix because both r1
    volumes are already head-masked to constant background; passing masks hides the
    outer skull-to-background boundary and prevents proper Affine scaling on smaller heads.
    """
    path_out = os.path.join(
        subject_folder, "elastix", f"reg_{subject_number}", "Inversemap"
    )
    tp0 = os.path.join(path_out, "TransformParameters.0.txt")
    tp1 = os.path.join(path_out, "TransformParameters.1.txt")
    result_gz = os.path.join(path_out, "result.nii.gz")

    if not force and os.path.exists(tp0) and os.path.exists(tp1):
        print(f"[Run_elastix] Subject {subject_number} registration already done.", flush=True)
        return True

    t0 = time.time()
    parameter_file0, parameter_file1 = ensure_parameter_files(
        subject_folder, param_source_dir=param_source_dir
    )

    parameter_object = itk.ParameterObject.New()
    parameter_object.AddParameterFile(parameter_file0)
    parameter_object.AddParameterFile(parameter_file1)
    parameter_object.SetParameter(0, "MaximumNumberOfIterations", ["1000"])
    parameter_object.SetParameter(0, "AutomaticTransformInitialization", ["true"])
    parameter_object.SetParameter(0, "AutomaticTransformInitializationMethod", ["CenterOfGravity"])

    moving_image_name = os.path.join(atlas_folder, f"{atlas_id}_r1.nii.gz")
    fixed_image_name = os.path.join(subject_folder, f"{subject_number}_r1.nii.gz")

    for label, p in (
        ("moving image", moving_image_name),
        ("fixed image", fixed_image_name),
    ):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {label}: {p}")

    moving_image = itk.imread(moving_image_name, itk.F)
    fixed_image = itk.imread(fixed_image_name, itk.F)

    # If a subject mask exists, unify background outside mask to image min in memory
    # so any non-uniform background halo outside the head mask cannot distort Elastix.
    fixed_mask_name = os.path.join(subject_folder, f"{subject_number}_mk.nii.gz")
    if os.path.exists(fixed_mask_name):
        fixed_mk = itk.array_view_from_image(itk.imread(fixed_mask_name, itk.UC)) > 0
        fixed_arr = itk.array_from_image(fixed_image).copy()
        fixed_arr[~fixed_mk] = float(fixed_arr.min())
        clean_fixed = itk.image_from_array(fixed_arr)
        clean_fixed.CopyInformation(fixed_image)
        fixed_image = clean_fixed

    os.makedirs(path_out, exist_ok=True)
    print(f"[Run_elastix] Starting subject {subject_number} ({fixed_image_name})", flush=True)

    result_image, _ = itk.elastix_registration_method(
        fixed_image,
        moving_image,
        parameter_object=parameter_object,
        output_directory=path_out,
        log_to_console=False,
    )

    itk.imwrite(result_image, result_gz)

    if cleanup_intermediate_nii:
        for fname in ("result.0.nii", "result.1.nii"):
            fpath = os.path.join(path_out, fname)
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    print(
        f"[Run_elastix] Subject {subject_number} done in {time.time() - t0:.1f}s.",
        flush=True,
    )
    return True

