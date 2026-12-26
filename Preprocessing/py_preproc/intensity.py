"""Intensity steps.

histogram_normalization.m, add_seg.m, edge_filtering.m, normalize_images_in_dir_ct.m,
normalize_images_in_dir_mr.m, calculate_mean_std_group.m
"""
import os
from functools import partial

import numpy as np
from scipy import ndimage

from .io_utils import nii_path, pmap, read_nifti, write_nifti

TISSUE = {"air": 1, "st": 2, "bone": 3}

# defaults used in Main_low.m / CT_preprocessing.m
LIR, HIR, US = 251.5204, 1570.01, 889.8163
CT_MEAN, CT_STD = 155.7861, 414.2687


def _quantile(x, q):
    # MATLAB quantile() == piecewise linear with p_i = (i-0.5)/n  -> numpy 'hazen'
    return np.quantile(x, q, method="hazen")


# =========================================================================== histogram matching
def histogram_normalization(folder, us=US, lir=LIR, hir=HIR, subjects=(), tissue="bone"):
    """Piece-wise linear mapping of the tissue histogram: 5% -> LIR, mean -> us, 95% -> HIR.
    Output: <id>_transformed_<tissue>.nii.gz (0 outside the tissue)."""
    t = TISSUE[tissue]
    for s in subjects:
        name_in = nii_path(folder, s, "nonorm_ct")
        name_mk = nii_path(folder, s, "seg_mk")
        out = nii_path(folder, s, f"transformed_{tissue}")
        if os.path.exists(out):
            continue
        if not os.path.exists(name_mk):
            print(f"missing {name_mk}")
            continue
        img, info = read_nifti(name_in)
        mk, _ = read_nifti(name_mk)
        img = img.astype(np.float64)
        tis = mk == t
        b = np.where(tis, img, 0.0)
        vals = img[tis]
        s1, s2 = _quantile(vals, 0.05), _quantile(vals, 0.95)
        m1, m2, ui = vals.min(), vals.max(), vals.mean()

        n_img = np.zeros_like(b)
        low = (b >= m1) & (b < ui)
        high = (b >= ui) & (b <= m2)
        n_img[low] = us + (b[low] - ui) * (lir - us) / (s1 - ui)
        n_img[high] = us + (b[high] - ui) * (hir - us) / (s2 - ui)
        n_img[~tis] = 0
        print(f"{name_in} number of 0: {int(np.sum(vals == 0))}")
        write_nifti(n_img, info, out, dtype=np.float32)
        print(f"{out} number of 0 of N: {int(np.sum(n_img[tis] == 0))}")


# =========================================================================== add_seg
def _add_seg_one(s, folder, overwritten):
    trans_bone = nii_path(folder, s, "transformed_bone")
    ct = nii_path(folder, s, "nonorm_ct")
    out = nii_path(folder, s, "trans_ct")
    if not os.path.exists(trans_bone):
        print(f"Missing {trans_bone}")
        return
    if not overwritten and os.path.exists(out):
        return
    tb, info = read_nifti(trans_bone)
    ct_img, _ = read_nifti(ct)
    seg, _ = read_nifti(nii_path(folder, s, "seg_mk"))
    tb = tb.astype(np.float32).copy()
    tb[seg != 3] = 0
    combine = ct_img.astype(np.float32) * (tb == 0) + tb
    combine[seg == 0] = -1000
    write_nifti(combine, info, out, dtype=np.float32)


def add_seg(folder, subjects, overwritten=False, n_jobs=1):
    """Replace bone voxels of nonorm_ct by the histogram-matched bone -> <id>_trans_ct"""
    pmap(partial(_add_seg_one, folder=folder, overwritten=overwritten), subjects, n_jobs)


# =========================================================================== edge filtering
EDGE_KERNEL = -1.0 / 256 * np.array([
    [1, 4, 6, 4, 1],
    [4, 16, 24, 16, 4],
    [6, 24, -476, 24, 6],
    [4, 16, 24, 16, 4],
    [1, 4, 6, 4, 1],
], dtype=np.float64)


def _edge_one(s, folder, out, ext, overwritten):
    name_in = nii_path(folder, s, ext)
    name_out = nii_path(out, s, f"edge_{ext}")
    if not os.path.exists(name_in):
        print(f"missing: {name_in}")
        return
    if not overwritten and os.path.exists(name_out):
        return
    img, info = read_nifti(name_in)
    # conv2(slice, K, 'same') on every axial slice (zero padding)
    filt = ndimage.convolve(img.astype(np.float64), EDGE_KERNEL[:, :, None], mode="constant", cval=0.0)
    write_nifti(filt, info, name_out, dtype=np.float32)


def edge_filtering(folder, out, subjects, ext, overwritten=False, n_jobs=1):
    """Unsharp-mask style 5x5 sharpening -> <id>_edge_<ext>"""
    pmap(partial(_edge_one, folder=folder, out=out, ext=ext, overwritten=overwritten), subjects, n_jobs)


# =========================================================================== normalisation
def calculate_mean_std_group(folder, subjects, ext):
    """Mean / std (ddof=1) of all voxels inside <id>_mk over all subjects (streamed)."""
    n, s1, s2 = 0, 0.0, 0.0
    for s in subjects:
        mk_ext = "r1_mk" if ext in ("qt", "gradient") else "mk"
        name_in, name_mk = nii_path(folder, s, ext), nii_path(folder, s, mk_ext)
        if not (os.path.exists(name_in) and os.path.exists(name_mk)):
            print(f"calculate_mean_std_group {name_in} or {name_mk} do not exist!")
            continue
        im, _ = read_nifti(name_in)
        mk, _ = read_nifti(name_mk)
        if im.shape != mk.shape:
            raise ValueError(f"{name_in} {name_mk} size does not match!")
        v = im[mk > 0].astype(np.float64)
        n += v.size
        s1 += v.sum()
        s2 += np.square(v).sum()
    mean = s1 / n
    std = np.sqrt((s2 - n * mean ** 2) / (n - 1))
    return mean, std


def _norm_ct_one(s, in_dir, out_dir, in_ext, mean_group, std_group):
    name_in = nii_path(in_dir, s, in_ext)
    name_mk = nii_path(in_dir, s, "mk")
    if not os.path.exists(name_mk):
        name_mk = nii_path(in_dir, s, "r1_mk")
        if not os.path.exists(name_mk):
            name_mk = nii_path(in_dir, s, "ct_mk")
    print(f"mask location {name_mk}")
    name_out = nii_path(out_dir, s, in_ext[-2:])
    if not os.path.exists(name_mk):
        print(f"missing {name_mk}")
        return
    if not os.path.exists(name_in):
        print(f"missing: {name_in}")
        return
    nii, info = read_nifti(name_in)
    mk, _ = read_nifti(name_mk)
    im = nii.astype(np.float32) * mk
    im[mk == 0] = -1000  # CT background
    norm = (im - mean_group) / (2 * std_group)
    norm = np.clip(norm, -2, 2)
    write_nifti(norm, info, name_out, dtype=np.float32)


def normalize_images_in_dir_ct(in_dir, out_dir, subjects, in_ext="edge_trans_ct",
                               define_mean=True, n_jobs=1):
    """(CT - mean) / (2 std), clipped to [-2, 2] -> <id>_ct.nii.gz (last 2 chars of in_ext)."""
    if define_mean:
        mean_group, std_group = CT_MEAN, CT_STD
    else:
        mean_group, std_group = calculate_mean_std_group(in_dir, subjects, in_ext)
        with open(os.path.join(out_dir, f"mean_std_ct_{in_ext}.txt"), "w") as f:
            f.write(f"mean_group,std_group\n{mean_group},{std_group}\n")
    pmap(partial(_norm_ct_one, in_dir=in_dir, out_dir=out_dir, in_ext=in_ext,
                 mean_group=mean_group, std_group=std_group), subjects, n_jobs)


def normalize_images_in_dir_mr(in_dir, ref_dir, subjects, inext="nonorm_r1", outext="r1",
                               overwritten=False, log_dir=None):
    """Per-subject (MR - mean_in_mask) / (2 std), background set to normalised corner value,
    clipped to [-2, 2] -> <in_dir>/<id>_<outext>.nii.gz. Returns (all_mean, all_std)."""
    log_dir = log_dir or in_dir
    all_mean = np.zeros(len(subjects))
    all_std = np.zeros(len(subjects))
    with open(os.path.join(log_dir, "nomask.txt"), "w") as no_mask, \
            open(os.path.join(log_dir, "nofile.txt"), "w") as no_file:
        for i, s in enumerate(subjects):
            name_in = nii_path(in_dir, s, inext)
            name_mk = nii_path(ref_dir, s, "r1_mk")
            name_out = nii_path(in_dir, s, outext)
            if not os.path.exists(name_mk):
                name_mk = nii_path(ref_dir, s, "mk")
                if not os.path.exists(name_mk):
                    no_mask.write(f"{s} \n")
                    print("no mask")
                    continue
            if not os.path.exists(name_in):
                no_file.write(f"{s} \n")
                print(f"missing: {name_in}")
                continue
            if not overwritten and os.path.exists(name_out):
                print(f"exist files {name_out}")
                continue
            im, _ = read_nifti(name_in)
            mk, info = read_nifti(name_mk)
            im = im.astype(np.float32)
            vals = im[mk == 1].astype(np.float64)
            meanv, stdv = vals.mean(), vals.std(ddof=1)
            norm_bg = (im[0, 0, 0] - meanv) / (2 * stdv)
            all_mean[i], all_std[i] = meanv, stdv
            norm = (im - meanv) / (2 * stdv)
            norm[mk == 0] = norm_bg
            norm = np.clip(norm, -2, 2)
            write_nifti(norm, info, name_out, dtype=np.float32)
    return all_mean, all_std
