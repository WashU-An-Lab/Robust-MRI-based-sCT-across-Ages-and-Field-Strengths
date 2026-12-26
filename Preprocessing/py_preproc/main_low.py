"""Main_low.m -- full CT + MR pipeline for the Resolution_444 dataset.

Main_low.m still calls several helpers with their *old* argument lists; here every call is
mapped onto the current helper signatures (see comments marked "mapped").

Usage (from the Preprocessing folder):
    python -m py_preproc.main_low --n-jobs 4
"""
import argparse
import os

import pandas as pd

from .conversion import change_hu, convert_analyze_to_dicom, dcm2nii
from .intensity import (HIR, LIR, US, add_seg, edge_filtering, histogram_normalization,
                        normalize_images_in_dir_ct, normalize_images_in_dir_mr)
from .io_utils import load_names
from .masks import ct_bone_mask, get_levelset_mask, intersection_mask, keep_only_largest_region, remove_lower_slices
from .resample_register import bias_field_correction, interpolation_other_resolution, registration

FOLDER1 = "/path/to/data_dir"  # Input your own path for data directory
PRE_FOLDER = f"{FOLDER1}/Resolution_444"
CENTER_FOLDER = f"{PRE_FOLDER}/Shrink_FOV"
DCM_CT_FOLDER = f"{FOLDER1}/CT_Dicom"
DCM_MR_FOLDER = f"{FOLDER1}/MRI_Dicom"
SUBJECT_FILE = f"{PRE_FOLDER}/Affine_problem_Me.txt"
COIL64_FILE = f"{FOLDER1}/WH/Coil_64.txt"
REMOVE_SLICES_XLSX = f"{PRE_FOLDER}/remove_slices.xlsx"


def run_ct(subjects, n_jobs):
    change_hu(DCM_CT_FOLDER, subjects)
    interpolation_other_resolution(DCM_CT_FOLDER, CENTER_FOLDER, subjects, "dcm", "nonorm_ct",
                                   n_jobs=n_jobs)  # mapped: inext 'dcm'
    get_levelset_mask(CENTER_FOLDER, subjects, "nonorm_ct", n_jobs=n_jobs)
    keep_only_largest_region(CENTER_FOLDER, CENTER_FOLDER, subjects, "ct_mk")
    # needs FSL FAST output <id>_nonorm_ct_seg.nii.gz; set run_fast=True to generate it
    ct_bone_mask(CENTER_FOLDER, subjects, run_fast=False, n_jobs=n_jobs)
    histogram_normalization(CENTER_FOLDER, US, LIR, HIR, subjects, "bone")
    add_seg(CENTER_FOLDER, subjects, n_jobs=n_jobs)
    edge_filtering(CENTER_FOLDER, CENTER_FOLDER, subjects, "trans_ct", n_jobs=n_jobs)


def run_mr(subjects, n_jobs):
    convert_analyze_to_dicom(DCM_MR_FOLDER, ["097", "101"])
    dcm2nii(DCM_MR_FOLDER, subjects, "mr")

    # Intended split: subjects scanned with the 64-ch coil vs. the rest.
    # (The MATLAB `[ia,ib] = intersect(...)` used the wrong index output and ran N4 on the
    #  whole Coil_64 list; this uses the intersection instead.)
    coil_64_all = set(load_names(COIL64_FILE))
    coil_64 = [s for s in subjects if s in coil_64_all]
    coil_non64 = [s for s in subjects if s not in coil_64_all]
    bias_field_correction(DCM_MR_FOLDER, CENTER_FOLDER, coil_64, "dcm", "64", n_jobs=n_jobs)
    bias_field_correction(DCM_MR_FOLDER, CENTER_FOLDER, coil_non64, "dcm", "32", "3T", n_jobs=n_jobs)

    registration(CENTER_FOLDER, CENTER_FOLDER, subjects, "correction_MR", "nonorm_ct", "nonorm_r1",
                 useref=True)  # mapped: folderref = Center
    get_levelset_mask(CENTER_FOLDER, subjects, "nonorm_r1", n_jobs=n_jobs)
    intersection_mask(CENTER_FOLDER, CENTER_FOLDER, CENTER_FOLDER, subjects, mr_mk_ext="r1_mk",
                      n_jobs=n_jobs)  # mapped: MR mask is <id>_r1_mk
    normalize_images_in_dir_ct(CENTER_FOLDER, CENTER_FOLDER, subjects, "edge_trans_ct", True, n_jobs=n_jobs)
    normalize_images_in_dir_mr(CENTER_FOLDER, CENTER_FOLDER, subjects, "nonorm_r1", "r1", False)


def run_shrink(n_jobs):
    # T.Var1(48:end), T.Var2(48:end): readtable found no header -> Excel row 48 onwards
    t = pd.read_excel(REMOVE_SLICES_XLSX, header=None, dtype={0: str})
    subjects = [str(v).strip() for v in t.iloc[47:, 0]]
    slices = [int(v) for v in t.iloc[47:, 1]]
    ext = ["nonorm_r1", "nonorm_ct", "edge_trans_ct", "mk", "r1_mk", "seg_mk", "trans_ct",
           "weighted_bone_mk", "transformed_bone", "ct_mk"]
    for s, sl in zip(subjects, slices):  # mapped: one subject per call
        remove_lower_slices(CENTER_FOLDER, s, ext, sl, movedown=True)
    shrink = os.path.join(CENTER_FOLDER, "Shrink_FOV")
    normalize_images_in_dir_ct(shrink, shrink, subjects, "edge_trans_ct", True, n_jobs=n_jobs)
    normalize_images_in_dir_mr(shrink, shrink, subjects, "nonorm_r1", "r1", False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subject-file", default=SUBJECT_FILE)
    p.add_argument("--steps", nargs="+", default=["ct", "mr", "shrink"], choices=["ct", "mr", "shrink"])
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    subjects = load_names(a.subject_file)
    if "ct" in a.steps:
        run_ct(subjects, a.n_jobs)
    if "mr" in a.steps:
        run_mr(subjects, a.n_jobs)
    if "shrink" in a.steps:
        run_shrink(a.n_jobs)


if __name__ == "__main__":
    main()
