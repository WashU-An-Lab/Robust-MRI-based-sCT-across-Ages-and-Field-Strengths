"""NIfTI I/O and small helpers that mimic MATLAB niftiread / niftiinfo / niftigzwrite.

MATLAB semantics kept on purpose:
  * niftiread returns the *stored* (unscaled) values -> read_nifti(raw=True) is the default.
  * niftigzwrite(data, name, info) writes data with the reference header (affine,
    scl_slope / scl_inter ...) -> write_nifti(data, ref_img, path, dtype).
"""
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np


# --------------------------------------------------------------------------- paths
def nii_path(folder, subject, ext):
    return os.path.join(folder, f"{subject}_{ext}.nii.gz")


def as_niigz(path):
    """niftigzwrite always produces <name>.nii.gz (also for 'xxx.nii' or 'xxx')."""
    if path.endswith(".nii.gz"):
        return path
    if path.endswith(".nii"):
        return path + ".gz"
    return path + ".nii.gz"


def subject_prefix(subject):
    """3-digit ids are RSB subjects, everything else SB."""
    return "RSB" if len(subject) == 3 else "SB"


def link_inputs(src_folder, dst_folder, subjects, exts):
    """Symlink <src_folder>/<id>_<ext>.nii.gz into dst_folder where dst has no such file.
    Steps that write a file in place (e.g. ct_bone_mask on <id>_nonorm_ct) would write
    through the link into src_folder, so only use this for read-only inputs."""
    os.makedirs(dst_folder, exist_ok=True)
    for s in subjects:
        for ext in exts:
            src, dst = nii_path(src_folder, s, ext), nii_path(dst_folder, s, ext)
            if os.path.lexists(dst):
                continue
            if not os.path.exists(src):
                print(f"missing {src}")
                continue
            os.symlink(os.path.abspath(src), dst)


def load_names(txt_file):
    """load_names.m: one subject id per line, trailing whitespace removed."""
    with open(txt_file) as f:
        return [line.rstrip() for line in f if line.strip()]


# --------------------------------------------------------------------------- nifti
def read_nifti(path, raw=True):
    """Return (data, nibabel image). raw=True mimics MATLAB niftiread (no scaling)."""
    img = nib.load(path)
    if raw:
        data = np.asanyarray(img.dataobj.get_unscaled())
    else:
        data = np.asanyarray(img.dataobj)
    return data, img


def get_slope_inter(img):
    """MATLAB niftiinfo MultiplicativeScaling / AdditiveOffset.
    nibabel moves scl_slope/scl_inter from the loaded header into img.dataobj."""
    slope = getattr(img.dataobj, "slope", None)
    inter = getattr(img.dataobj, "inter", None)
    if slope is None:
        slope, inter = float(img.header["scl_slope"]), float(img.header["scl_inter"])
    return float(slope), float(inter)


def header_dtype(img):
    return np.dtype(img.header.get_data_dtype())


def _cast(data, dtype):
    dtype = np.dtype(dtype)
    data = np.asarray(data)
    if data.dtype == np.bool_:
        data = data.astype(np.uint8)
    if np.issubdtype(dtype, np.integer) and not np.issubdtype(data.dtype, np.integer):
        # MATLAB integer conversion: round half away from zero + saturate
        data = np.trunc(data + np.copysign(0.5, data))
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        data = np.clip(data, info.min, info.max)
    return data.astype(dtype)


def write_nifti(data, ref_img, path, dtype=None, slope=None, inter=None):
    """niftigzwrite(data, path, niftiinfo(ref)).

    dtype  : output datatype (default: datatype of the reference header)
    slope/inter : override scl_slope / scl_inter (default: copied from reference)
    """
    hdr = ref_img.header.copy()
    dtype = np.dtype(dtype) if dtype is not None else header_dtype(ref_img)
    s0, i0 = get_slope_inter(ref_img)
    ref_slope = s0 if slope is None else slope
    ref_inter = i0 if inter is None else inter

    img = nib.Nifti1Image(_cast(data, dtype), ref_img.affine, hdr)
    img.header.set_data_dtype(dtype)
    img.header["scl_slope"] = ref_slope
    img.header["scl_inter"] = ref_inter
    out = as_niigz(path)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    nib.save(img, out)
    return out


# --------------------------------------------------------------------------- shell
def run(cmd, cwd=None):
    """MATLAB system(): run through the shell, print, never raise."""
    print(cmd, flush=True)
    ret = subprocess.run(cmd, shell=True, cwd=cwd).returncode
    if ret != 0:
        print(f"[warning] command returned {ret}: {cmd}", flush=True)
    return ret


# --------------------------------------------------------------------------- parfor
def pmap(func, items, n_jobs=1):
    """Replacement for MATLAB parfor. `func` must be a top-level (picklable) function."""
    items = list(items)
    if n_jobs is None or n_jobs <= 1 or len(items) <= 1:
        return [func(it) for it in items]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(func, items))
