"""Bring an MR reconstruction stored in scanner (DICOM) voxel order into the voxel order of
the old pipeline inputs (MRI_Dicom/<id>_dcm.nii.gz).

The t3_b1 recons (<case>_ADMM.nii.gz / <case>_uncorrected.nii.gz, written by
ISMRM2027MoCo/experiments/export_nifti.py) carry the scanner geometry taken from the raw
data header, but keep the voxels in DICOM order: i -> patient left, j -> posterior
(axis codes LPS). The old inputs were stored i -> right, j -> anterior (RAS).

FLIRT registers in voxel coordinates scaled by the voxel size. It ignores the rotation and
origin in the header and only uses its handedness. An LPS-stored MR therefore starts
rotated 180 degrees in-plane relative to the CT, outside flirt's +-90 degree search, and
the registration fails.

prepare_recon_input() reorders the voxels to the closest RAS order (nibabel's "closest
canonical") and updates the affine to match, so every voxel keeps its world position. Only
the storage order changes; the geometry, voxel size and intensities stay the same.
Reordering an image that is already in RAS order changes nothing, so running the step twice
is harmless.

Optional check: when the old <id>_dcm.nii.gz is given (ref_folder), the reoriented image is
correlated with it under all 16 combinations of in-plane axis swap and axis flips. A
different winner is reported as MISMATCH. The output is still written, because the old
input can itself be wrong: of 176 t3_b1 cases with an old dcm, 172 match. RSB-096 (old
input rotated 180 degrees) and RSB-097 (old input mirrored front-back) were wrong in the old
data. RSB-144 and SB-080 have a different matrix size and cannot be compared.
"""
import itertools
import os
import re
from functools import partial

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes, apply_orientation, inv_ornt_aff, io_orientation

from .io_utils import get_slope_inter, nii_path, pmap

_RSB_ID = re.compile(r"\d{3}[A-Za-z]?")  # '007', '111B'
_SB_ID = re.compile(r"\d{2}")  # '01', '93'


# =========================================================================== file names
def recon_case_names(subject):
    """Names a recon file of pipeline id `subject` may use, in lookup order.

    '007' -> ['RSB-007', '007']; '01' -> ['SB-001', '01'] (the pipeline's SB ids have two
    digits, the recon cases three)."""
    names = []
    if _RSB_ID.fullmatch(subject):
        names.append(f"RSB-{subject}")
    elif _SB_ID.fullmatch(subject):
        names.append(f"SB-0{subject}")
    names.append(subject)
    return names


def find_recon(recon_folder, subject, arm="ADMM"):
    """<recon_folder>/<case>_<arm>.nii.gz for the first existing case name, else None."""
    for name in recon_case_names(subject):
        path = nii_path(recon_folder, name, arm)
        if os.path.exists(path):
            return path
    return None


# =========================================================================== reorientation
def reorient_to_ras(img):
    """Voxels reordered to the closest RAS order (i -> R, j -> A, k -> S); the affine is
    updated so every voxel keeps its world position. Stored values, datatype, scaling and
    q/sform codes are kept. Returns (new image, nibabel orientation transform)."""
    ornt = io_orientation(img.affine)
    raw = np.asanyarray(img.dataobj.get_unscaled())
    data = apply_orientation(raw, ornt)
    affine = img.affine @ inv_ornt_aff(ornt, img.shape[:3])

    hdr = img.header.copy()
    freq, phase, slc = hdr.get_dim_info()  # follows the axis permutation, as as_reoriented does
    perm = [int(a) for a in ornt[:, 0]]
    hdr.set_dim_info(*(None if d is None else perm[d] for d in (freq, phase, slc)))

    out = nib.Nifti1Image(data, affine, hdr)
    out.header.set_data_dtype(raw.dtype)
    slope, inter = get_slope_inter(img)
    out.header["scl_slope"] = slope
    out.header["scl_inter"] = inter
    # nibabel resets the codes when the affine changes (qform 0, sform 2): keep the source ones
    out.set_qform(affine, code=int(img.header["qform_code"]) or 1)
    out.set_sform(affine, code=int(img.header["sform_code"]) or 1)
    return out, ornt


def describe_ornt(ornt):
    """'flip i, flip j' / 'i->j, j->i, flip k' / 'none' for a nibabel orientation transform
    (flips refer to the input axes)."""
    perm = [int(a) for a in ornt[:, 0]]
    parts = [f"{'ijk'[a]}->{'ijk'[p]}" for a, p in enumerate(perm) if a != p]
    parts += [f"flip {'ijk'[a]}" for a in range(3) if ornt[a, 1] < 0]
    return ", ".join(parts) or "none"


# =========================================================================== check vs old input
_VARIANTS = [(flips, swap) for swap in (False, True) for flips in itertools.product((False, True), repeat=3)]


def _block_mean(v, f):
    s = [n // f for n in v.shape[:3]]
    v = v[: s[0] * f, : s[1] * f, : s[2] * f]
    return v.reshape(s[0], f, s[1], f, s[2], f).mean(axis=(1, 3, 5))


def _variant(v, flips, swap):
    if swap:
        v = v.swapaxes(0, 1)
    axes = tuple(a for a, f in enumerate(flips) if f)
    return np.flip(v, axis=axes) if axes else v


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def orientation_check(data, ref, f=4):
    """Correlation of `data` with `ref` (same grid) under the 16 variants (in-plane swap x
    flips), on f^3 block means. Returns None when the grids differ, else a dict with
    identity (corr of `data` as is), best (flips (i, j, k), swap), best_corr, runner_up."""
    data = np.asarray(data, dtype=np.float32)
    ref = np.asarray(ref, dtype=np.float32)
    if data.ndim > 3:
        data = data[..., 0]
    if ref.ndim > 3:
        ref = ref[..., 0]
    small, ref_small = _block_mean(data, f), _block_mean(ref, f)
    scores = {}
    for flips, swap in _VARIANTS:
        v = _variant(small, flips, swap)
        if v.shape == ref_small.shape:
            scores[(flips, swap)] = _corr(v, ref_small)
    if ((False, False, False), False) not in scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return {
        "identity": scores[((False, False, False), False)],
        "best": ranked[0][0],
        "best_corr": ranked[0][1],
        "runner_up": ranked[1][1] if len(ranked) > 1 else float("nan"),
    }


def _describe_variant(variant):
    flips, swap = variant
    parts = (["swap i-j"] if swap else []) + [f"flip {'ijk'[a]}" for a in range(3) if flips[a]]
    return ", ".join(parts) or "none"


# =========================================================================== pipeline step
def _prepare_one(s, recon_folder, out_folder, arm, outext, ref_folder, refext, overwritten):
    row = {"subject": s, "status": "", "source": "", "axcodes_in": "", "reorder": "",
           "ref_corr": "", "best_variant": "", "best_corr": ""}
    src = find_recon(recon_folder, s, arm)
    out = nii_path(out_folder, s, outext)
    if src is None:
        row["status"] = "no recon"
        print(f"{s}: no recon {arm} in {recon_folder} (tried {recon_case_names(s)})", flush=True)
        return row
    row["source"] = src
    if os.path.realpath(src) == os.path.realpath(out):
        raise ValueError(f"output {out} would overwrite its source")
    if not overwritten and os.path.exists(out):
        row["status"] = "exists"
        print(f"{s}: exists {out}", flush=True)
        return row

    img = nib.load(src)
    new, ornt = reorient_to_ras(img)
    row["axcodes_in"] = "".join(aff2axcodes(img.affine))
    row["reorder"] = describe_ornt(ornt)
    row["status"] = "ok"

    if ref_folder:
        ref_path = nii_path(ref_folder, s, refext)
        if not os.path.exists(ref_path):
            row["status"] = "ok (no ref)"
        else:
            chk = orientation_check(np.asanyarray(new.dataobj), nib.load(ref_path).get_fdata(dtype=np.float32))
            if chk is None:
                row["status"] = "ok (ref grid differs)"
            else:
                row["ref_corr"] = f"{chk['identity']:.3f}"
                row["best_variant"] = _describe_variant(chk["best"])
                row["best_corr"] = f"{chk['best_corr']:.3f}"
                if chk["best"] != ((False, False, False), False):
                    row["status"] = "MISMATCH"
                    print(f"[warning] {s}: the old {refext} matches better after '{row['best_variant']}' "
                          f"(corr {chk['best_corr']:.3f} vs {chk['identity']:.3f}); check this case", flush=True)

    os.makedirs(out_folder, exist_ok=True)
    nib.save(new, out)
    print(f"{s}: {os.path.basename(src)} {row['axcodes_in']} -> RAS ({row['reorder']}) -> {out}"
          + (f"; corr with old {refext} {row['ref_corr']}" if row["ref_corr"] else ""), flush=True)
    return row


_TSV_COLUMNS = ["subject", "status", "source", "axcodes_in", "reorder", "ref_corr", "best_variant", "best_corr"]


def prepare_recon_input(recon_folder, out_folder, subjects, arm="ADMM", outext=None, ref_folder=None,
                        refext="dcm", overwritten=False, n_jobs=1):
    """<recon_folder>/<case>_<arm>.nii.gz -> <out_folder>/<id>_<outext>.nii.gz in RAS voxel order.

    recon_folder : e.g. Data/3D_Dataset/t3_b1 (case names RSB-007 / SB-001, or the id itself)
    out_folder   : must differ from recon_folder; use it as dcm_mr_folder for the N4 step
    outext       : default `arm`
    ref_folder   : optional folder with the old <id>_<refext>.nii.gz (MRI_Dicom) for the check
    Appends one row per subject to <out_folder>/recon_orientation.tsv and returns the rows."""
    outext = outext or arm
    if os.path.realpath(out_folder) == os.path.realpath(recon_folder):
        raise ValueError("out_folder must differ from recon_folder (the recon files would be replaced)")
    rows = pmap(partial(_prepare_one, recon_folder=recon_folder, out_folder=out_folder, arm=arm, outext=outext,
                        ref_folder=ref_folder, refext=refext, overwritten=overwritten), subjects, n_jobs)
    os.makedirs(out_folder, exist_ok=True)
    tsv = os.path.join(out_folder, "recon_orientation.tsv")
    new_file = not os.path.exists(tsv)
    with open(tsv, "a") as f:
        if new_file:
            f.write("\t".join(_TSV_COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in _TSV_COLUMNS) + "\n")
    bad = [r["subject"] for r in rows if r["status"] == "MISMATCH"]
    if bad:
        print(f"[warning] orientation differs from the old input for {bad}; see {tsv}", flush=True)
    return rows
