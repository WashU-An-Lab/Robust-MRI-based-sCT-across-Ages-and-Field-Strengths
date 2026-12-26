"""Mask / segmentation steps.

Head_mask.m, get_levelset_mask.m, keep_only_largest_region.m, threshold_segmentation.m,
weight_bone.m, CT_Bone_mask.m, gen_k3_no_initialization.m, Intersection_mask.m,
remove_lower_slices.m
"""
import os
import time
from functools import partial

import numpy as np

from . import config
from .io_utils import header_dtype, nii_path, pmap, read_nifti, run, write_nifti
from .morphology import imfill_3d_3views, kmeans_1d, label_components


# =========================================================================== head mask
def head_mask(name_in, name_mk):
    """Head_mask.m: CMTK levelset -> binarize (>0.5) -> 3-view bridge + hole filling."""
    print(name_in)
    run(f"{config.LEVELSET} {name_in} {name_mk} -b")
    nii, _ = read_nifti(name_mk)
    _, ref = read_nifti(name_in)
    mk = imfill_3d_3views(nii > 0.5).astype(np.float32)
    write_nifti(mk, ref, name_mk, dtype=np.float32)
    print("completed")


def _mask_out_ext(ext):
    if "nonorm" in ext:
        return ext.replace("nonorm_", "")
    if ext == "correction_MR":
        return "r1"
    return ext


def _levelset_one(s, folder, ext, overwritten):
    t0 = time.time()
    name_in = nii_path(folder, s, ext)
    name_mk = nii_path(folder, s, f"{_mask_out_ext(ext)}_mk")
    if not os.path.exists(name_in):
        return
    if not overwritten and os.path.exists(name_mk):
        return
    print(name_mk)
    head_mask(name_in, name_mk)
    print(f"Generate {s} {ext} head mask completed ({time.time() - t0:.1f}s)")


def get_levelset_mask(folder, subjects, ext, overwritten=False, n_jobs=1):
    """nonorm_ct -> ct_mk, nonorm_r1 -> r1_mk, correction_MR -> r1_mk"""
    pmap(partial(_levelset_one, folder=folder, ext=ext, overwritten=overwritten), subjects, n_jobs)


# =========================================================================== largest region
def keep_only_largest_region(folder, out, subjects, ext):
    for s in subjects:
        print(s)
        name_in = nii_path(folder, s, ext)
        if not os.path.exists(name_in):
            continue
        mk, img = read_nifti(name_in)
        labeled, n = label_components(mk)
        print(f"num_regions: {n}")
        if n <= 1:
            continue
        counts = np.bincount(labeled.ravel(), minlength=n + 1)
        keep = int(np.argmax(counts[1:])) + 1
        mk_out = mk.copy()
        mk_out[labeled != keep] = 0
        write_nifti(mk_out, img, nii_path(out, s, ext))


# =========================================================================== thresholds
def threshold_segmentation(folder, folder_ct, subjects, inext, maskext, bone_mask, overwritten=False):
    """bone_mask=False: <id>_seg_mk (0 bg, 1 air <-200, 2 st [-200,150), 3 bone >=150)
    bone_mask=True : <folder_ct>/{CT,pCT}_bone/<id>_bone_mk (ct >= 150)"""
    for s in subjects:
        ct = nii_path(folder, s, inext)
        if maskext == "None":
            mk_img = np.float32(1)
        else:
            mk = nii_path(folder_ct, s, maskext)
            if not os.path.exists(mk):
                print(f"missing {mk}")
                continue
            mk_img, _ = read_nifti(mk)
        if not os.path.exists(ct):
            print(f"missing {ct}")
            continue
        ct_ini, info = read_nifti(ct)
        ct_img = ct_ini * mk_img
        seg = ct_img.astype(np.float64).copy()

        if bone_mask:
            seg[ct_img >= 150] = 1
            seg[ct_img < 150] = 0
            folderext = "CT" if inext == "nonorm_ct" else "pCT"
            outfolder = os.path.join(folder_ct, f"{folderext}_bone")
            os.makedirs(outfolder, exist_ok=True)
            out = os.path.join(outfolder, f"{s}_bone_mk.nii.gz")
        else:
            inside = np.broadcast_to(mk_img == 1, ct_img.shape)
            seg[(ct_img >= 150) & inside] = 3
            seg[(ct_img < 150) & (ct_img >= -200) & inside] = 2
            seg[(ct_img < -200) & inside] = 1
            seg[np.broadcast_to(mk_img == 0, ct_img.shape)] = 0
            out = nii_path(folder, s, "seg_mk")

        if not overwritten and os.path.exists(out):
            continue
        dtype = np.float32 if header_dtype(info) == np.float32 else np.float64
        write_nifti(seg, info, out, dtype=dtype)


def _weight_one(s, folder, inext, bone_label):
    name = nii_path(folder, s, inext)
    if not os.path.exists(name):
        print(f"does not exist {name}")
        return
    lab, info = read_nifti(name)
    weight = np.where(lab == bone_label, 10, 1)
    write_nifti(weight, info, nii_path(folder, s, "weighted_bone_mk"))


def weight_bone(folder, subjects, inext="seg_mk", bone_label=None, n_jobs=1):
    """Weighted bone mask for registration: bone -> 10, everything else -> 1.

    bone_label: label value that marks bone in <id>_<inext>; default 3 for a seg_mk
    (0 bg / 1 air / 2 st / 3 bone), 1 for a binary bone mask.

    NOTE: deviates from weight_bone.m (0 -> 1, 1 -> 10, rest unchanged), which applied to
    seg_mk as CT_preprocessing.m does gives 1/10/2/3. This version reproduces the
    weighted_bone_mk files that are actually on disk (checked on subject 033)."""
    if bone_label is None:
        bone_label = 3 if "seg" in inext else 1
    pmap(partial(_weight_one, folder=folder, inext=inext, bone_label=bone_label), subjects, n_jobs)


# =========================================================================== k-means bone mask
def gen_k3_no_initialization(folder, name_im, im, mk, info, name_k3):
    """3-class k-means inside mk, initialised from FSL FAST output <folder>/<name_im>_seg.nii.gz"""
    t0 = time.time()
    fast_seg, _ = read_nifti(os.path.join(folder, f"{name_im}_seg.nii.gz"))
    c_init = [im[fast_seg == k].mean() for k in (1, 2, 3)]
    sel = mk > 0
    idx, c = kmeans_1d(im[sel], c_init)
    rank = np.empty(3, dtype=np.int64)
    rank[np.argsort(c)] = np.arange(1, 4)  # darkest cluster -> 1 ... brightest -> 3
    k3 = np.zeros(mk.shape, dtype=np.float32)
    k3[sel] = rank[idx]
    write_nifti(k3, info, name_k3, dtype=np.float32)
    print(f"k3 done ({time.time() - t0:.1f}s)")


def _ct_bone_one(s, folder, run_fast):
    name_in = nii_path(folder, s, "nonorm_ct")
    hd_mk = nii_path(folder, s, "ct_mk")
    if not (os.path.exists(name_in) and os.path.exists(hd_mk)):
        return
    ct, info = read_nifti(name_in)
    mk, _ = read_nifti(hd_mk)
    ct_no_holder = ct.copy()
    ct_no_holder[mk != 1] = -1024
    write_nifti(ct_no_holder, info, name_in)  # overwrites <id>_nonorm_ct in place
    if run_fast:  # the MATLAB code expects this FAST output to exist already
        run(f"fast -n 3 {name_in}")
    gen_k3_no_initialization(folder, f"{s}_nonorm_ct", ct_no_holder, mk, info,
                             nii_path(folder, s, "seg_mk"))
    print(f"{s} bone mask completed")


def ct_bone_mask(folder, subjects, run_fast=False, n_jobs=1):
    """CT_Bone_mask.m: remove holder (-1024 outside ct_mk) and k-means seg_mk."""
    pmap(partial(_ct_bone_one, folder=folder, run_fast=run_fast), subjects, n_jobs)


# =========================================================================== intersection
def _intersection_one(s, folder, folder_mr, folder_out, mr_mk_ext, overwritten):
    ct_mk = nii_path(folder, s, "ct_mk")
    mr_mk = nii_path(folder_mr, s, mr_mk_ext)
    out = nii_path(folder_out, s, "mk")
    if not overwritten and os.path.exists(out):
        return
    if not (os.path.exists(ct_mk) and os.path.exists(mr_mk)):
        print(f"missing {ct_mk} or {mr_mk}")
        return
    ct_img, info = read_nifti(ct_mk)
    mr_img, _ = read_nifti(mr_mk)
    new_mk = ct_img.copy()
    new_mk[mr_img != ct_img] = 0
    write_nifti(new_mk, info, out, dtype=np.float32)


def intersection_mask(folder, folder_mr, folder_out, subjects, mr_mk_ext="mk", n_jobs=1, overwritten=True):
    """Intersection_mask.m -> <folder_out>/<id>_mk.nii.gz.
    mr_mk_ext: the MATLAB code reads <id>_mk from folder_mr; the MR head mask made by
    get_levelset_mask('nonorm_r1') is <id>_r1_mk, so pass mr_mk_ext='r1_mk' for that."""
    pmap(partial(_intersection_one, folder=folder, folder_mr=folder_mr, folder_out=folder_out,
                 mr_mk_ext=mr_mk_ext, overwritten=overwritten), subjects, n_jobs)


# =========================================================================== FOV shrinking
def remove_lower_slices(folder, subject, exts, slice_, movedown=True, overwritten=False):
    """remove_lower_slices.m for ONE subject. `slice_` is the 1-based MATLAB slice index.

    movedown=True : shift volume down so that slice `slice_` becomes slice 1, pad top with background
    movedown=False: zero slices 1..slice_-1
    overwritten=False writes to <folder>/Shrink_FOV, True overwrites in place."""
    slice_ = int(slice_)
    for ext in exts:
        name_in = nii_path(folder, subject, ext)
        if not os.path.exists(name_in):
            print(f"missing {name_in}")
            continue
        outfolder = folder if overwritten else os.path.join(folder, "Shrink_FOV")
        os.makedirs(outfolder, exist_ok=True)
        out = nii_path(outfolder, subject, ext)
        img, info = read_nifti(name_in)
        n = img.shape[2]
        dt = header_dtype(info)
        if movedown:
            if ext in ("nonorm_ct", "edge_trans_ct", "trans_ct"):
                new = np.full(img.shape, -1000.0)
            elif ext in ("ct", "ct_45"):
                new = np.full(img.shape, -1.39497)
            else:
                new = np.full(img.shape, float(img[0, 0, 0]))
            new[:, :, : n - slice_ + 1] = img[:, :, slice_ - 1:]
            out_dtype = dt if dt in (np.float32, np.float64) else np.int16
            write_nifti(new, info, out, dtype=out_dtype)
        else:
            img = img.copy()
            img[:, :, : slice_ - 1] = 0
            out_dtype = np.float32 if dt == np.float32 else np.float64
            write_nifti(img, info, out, dtype=out_dtype)
