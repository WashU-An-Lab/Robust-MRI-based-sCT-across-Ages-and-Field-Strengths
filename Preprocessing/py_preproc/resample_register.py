"""FSL / ANTs wrappers.

Interpolation_other_resolution.m, Interpolation_low.m, Registration.m,
Registration_transform.m, Bias_field_correction.m
"""
import os
from functools import partial

import numpy as np

from .io_utils import header_dtype, nii_path, pmap, read_nifti, run, write_nifti

IDENT = "${FSLDIR}/etc/flirtsch/ident.mat"


def _ensure_template(folder, name, fslcreatehd_args):
    template = os.path.join(folder, f"{name}.nii.gz")
    if os.path.exists(template):
        print(f"have {name}.nii.gz")
    else:
        print("No Template, generating a new one")
        run(f"fslcreatehd {fslcreatehd_args} {name}", cwd=folder)
    return template


# =========================================================================== interpolation
def _flirt_resample(s, input_folder, out_folder, inext, outext, template, overwritten, nearest):
    name_in = nii_path(input_folder, s, inext)
    name_out = nii_path(out_folder, s, outext)
    print(name_in)
    if not os.path.exists(name_in):
        print(f"missing {name_in}")
        return
    if not overwritten and os.path.exists(name_out):
        return
    interp = "nearestneighbour" if nearest else "trilinear"
    run(f"flirt -in {name_in} -applyxfm -init {IDENT} -out {name_out} "
        f"-paddingsize 0.0 -interp {interp} -ref {template}")


def interpolation_other_resolution(input_folder, out_folder, subjects, inext, outext,
                                   overwritten=False, inter_mask=False, n_jobs=1):
    """Resample to 550x550x500 @ 0.4 mm (template TEST_tmp_0.4)."""
    template = _ensure_template(input_folder, "TEST_tmp_0.4", "550 550 500 1 0.4 0.4 0.4 1 0 0 0 4")
    pmap(partial(_flirt_resample, input_folder=input_folder, out_folder=out_folder, inext=inext,
                 outext=outext, template=template, overwritten=overwritten, nearest=inter_mask),
         subjects, n_jobs)


def interpolation_low(input_folder, out_folder, subjects, inext, outext, mask, n_jobs=1):
    """Resample to 488x488x464 @ 0.45 mm (template TEST_tmp_45). Never overwrites."""
    template = _ensure_template(input_folder, "TEST_tmp_45", "488 488 464 1 0.45 0.45 0.45 1 0 0 0 4")
    pmap(partial(_flirt_resample, input_folder=input_folder, out_folder=out_folder, inext=inext,
                 outext=outext, template=template, overwritten=False, nearest=mask),
         subjects, n_jobs)


# =========================================================================== registration
def _register_one(s, folder, folderref, folder_out, matfolder, inext, refext, outext, useref, overwritten,
                  init_mat_folder=None):
    name_in = nii_path(folder, s, inext)
    name_ref = nii_path(folderref, s, refext)
    name_mat = os.path.join(matfolder, f"{s}_transform_1.mat")
    name_out = nii_path(folder_out, s, outext)
    refweight = nii_path(folderref, s, "weighted_bone_mk")
    missing = [p for p in (name_in, name_ref) + ((refweight,) if useref else ()) if not os.path.exists(p)]
    if missing:
        print(f"~exist {missing[0]}")
        return
    if not overwritten and os.path.exists(name_out):
        return
    init_opt = ""
    if init_mat_folder:
        init_mat = os.path.join(init_mat_folder, f"{s}_transform_1.mat")
        if os.path.exists(init_mat):
            init_opt = f" -init {init_mat} -searchrx -20 20 -searchry -20 20 -searchrz -20 20"
    if useref:
        cmd = (f"flirt -dof 12 -cost mutualinfo -in {name_in} -ref {name_ref} "
               f"-omat {name_mat} -refweight {refweight}{init_opt} -o {name_out}")
    else:
        cmd = f"flirt -dof 12 -cost corratio -in {name_in} -ref {name_ref} -omat {name_mat}{init_opt} -o {name_out}"
    run(cmd)
    if not os.path.exists(name_out):
        print(f"[warning] registration produced no output: {name_out}")
        return

    # copy reference (CT) header onto the registered image
    _, ref_img = read_nifti(name_ref)
    reg, _ = read_nifti(name_out)
    dt = header_dtype(ref_img)
    out_dtype = dt if dt in (np.float32, np.float64) else np.float64
    write_nifti(reg, ref_img, name_out, dtype=out_dtype)
    print(f"{s} registration completed")


def registration(folder, folderref, subjects, inext, refext, outext, useref=True, overwritten=False,
                 folder_out=None, n_jobs=1, init_mat_folder=None):
    """Registration.m: 12-dof flirt of <inext> onto <refext>, saves transform_matrix/<id>_transform_1.mat"""
    folder_out = folder_out or folder
    matfolder = os.path.join(folderref, "transform_matrix")
    os.makedirs(matfolder, exist_ok=True)
    pmap(partial(_register_one, folder=folder, folderref=folderref, folder_out=folder_out,
                 matfolder=matfolder, inext=inext, refext=refext, outext=outext,
                 useref=useref, overwritten=overwritten, init_mat_folder=init_mat_folder), subjects, n_jobs)


def _apply_transform(s, folder, folderref, foldermat, inext, refext, outext):
    name_in = nii_path(folder, s, inext)
    name_ref = nii_path(folderref, s, refext)
    name_mat = os.path.join(foldermat, "transform_matrix", f"{s}_transform_1.mat")
    name_out = nii_path(folder, s, outext)
    for p in (name_in, name_ref, name_mat):
        if not os.path.exists(p):
            print(f"~exist {p}")
            return
    run(f"flirt -in {name_in} -ref {name_ref} -o {name_out} -init {name_mat} -applyxfm")
    print("loading ct header...")
    _, ref_img = read_nifti(name_ref)
    reg, _ = read_nifti(name_out)
    write_nifti(reg, ref_img, name_out, dtype=np.float32)
    print("ct header copy completed")


def registration_transform(folder, folderref, foldermat, subjects, inext, refext, outext, n_jobs=1):
    """Registration_transform.m: apply an existing transform_matrix/<id>_transform_1.mat"""
    pmap(partial(_apply_transform, folder=folder, folderref=folderref, foldermat=foldermat,
                 inext=inext, refext=refext, outext=outext), subjects, n_jobs)


# =========================================================================== N4
def _n4(s, dcm_folder, folder, input_name, coil, field, overwritten):
    name_in = nii_path(dcm_folder, s, input_name)
    name_out = nii_path(folder, s, "correction_MR")
    if not overwritten and os.path.exists(name_out):
        return
    if coil == "64":
        cmd = f"N4BiasFieldCorrection -d 3 -b [ 35 ] -c [ 50x40x30,0.0001] -i {name_in} -o {name_out}"
    elif field == "3T":
        cmd = f"N4BiasFieldCorrection -d 3 -i {name_in} -s 4 -c [ 50x40x30,0.0001] -b [ 200 ] -o {name_out}"
    elif field == "1.5T":
        cmd = (f"N4BiasFieldCorrection -d 3 -i {name_in} -s 4 -c [ 50x50x50x50,0.0001 ] "
               f"-b [ 200 ] -t [ 0.15,0.01,200 ] -o {name_out}")
    else:
        raise ValueError(f"unknown field strength {field!r}")
    run(cmd)


def bias_field_correction(dcm_folder, folder, subjects, input_name="dcm", coil="32",
                          field="3T", overwritten=False, n_jobs=1):
    """Bias_field_correction.m -> <folder>/<id>_correction_MR.nii.gz"""
    pmap(partial(_n4, dcm_folder=dcm_folder, folder=folder, input_name=input_name,
                 coil=str(coil), field=field, overwritten=overwritten), subjects, n_jobs)
