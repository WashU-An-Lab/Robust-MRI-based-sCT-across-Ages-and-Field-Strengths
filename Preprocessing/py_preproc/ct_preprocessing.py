"""CT_preprocessing.m

Usage (from the Preprocessing folder):
    python -m py_preproc.ct_preprocessing --subjects 033 034 \
        --center-folder /path/Center --dcm-ct-folder /path/CT_Dicom --n-jobs 4
"""
import argparse

from .conversion import change_hu, dcm2nii
from .intensity import HIR, LIR, US, add_seg, edge_filtering, histogram_normalization, normalize_images_in_dir_ct
from .io_utils import load_names
from .masks import get_levelset_mask, keep_only_largest_region, threshold_segmentation, weight_bone
from .resample_register import interpolation_low, interpolation_other_resolution


def ct_preprocessing(subjects, center_folder, dcm_ct_folder, n_jobs=1):
    """subjects: SB ids have 2 digits (SB_002 -> '02'), RSB ids 3 digits."""
    # dcm2nii + HU fix
    dcm2nii(dcm_ct_folder, subjects, "ct", "none", True)
    change_hu(dcm_ct_folder, subjects)
    # resample to 0.4 mm (the 0.45 mm call writes the same name and skips existing files,
    # so it only acts on subjects the first call missed -- kept as in MATLAB)
    interpolation_other_resolution(dcm_ct_folder, center_folder, subjects, "dcm", "nonorm_ct",
                                   False, False, n_jobs=n_jobs)
    interpolation_low(dcm_ct_folder, center_folder, subjects, "dcm", "nonorm_ct", True, n_jobs=n_jobs)
    # head mask
    get_levelset_mask(center_folder, subjects, "nonorm_ct", False, n_jobs=n_jobs)
    keep_only_largest_region(center_folder, center_folder, subjects, "ct_mk")
    # segmentation + weighted mask
    threshold_segmentation(center_folder, center_folder, subjects, "nonorm_ct", "ct_mk", False, True)
    weight_bone(center_folder, subjects, "seg_mk", n_jobs=n_jobs)
    # histogram matching of bone + merge
    # histogram_normalization(center_folder, US, LIR, HIR, subjects, "bone")
    add_seg(center_folder, subjects, True, n_jobs=n_jobs)
    # edge filtering + normalisation
    # edge_filtering(center_folder, center_folder, subjects, "trans_ct", True, n_jobs=n_jobs)
    normalize_images_in_dir_ct(center_folder, center_folder, subjects, "edge_trans_ct", True, n_jobs=n_jobs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--subjects", nargs="+")
    g.add_argument("--subject-file", help="txt file, one id per line")
    p.add_argument("--center-folder", required=True)
    p.add_argument("--dcm-ct-folder", required=True)
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    subjects = a.subjects or load_names(a.subject_file)
    ct_preprocessing(subjects, a.center_folder, a.dcm_ct_folder, a.n_jobs)


if __name__ == "__main__":
    main()
