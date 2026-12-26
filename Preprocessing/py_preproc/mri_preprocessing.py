"""MRI_Preprocessing.m

Usage (from the Preprocessing folder):
    python -m py_preproc.mri_preprocessing --subjects 033 --dcm-mr-folder /path/MRI_Dicom \
        --center-folder /path/Center --coil 32 --field 3T --use-registration
N4 reads <dcm-mr-folder>/<id>_<input-name>.nii.gz (default input name: ADMM).
Add --run-conversion to also run Analyze->DICOM and dcm2nii (commented out in the MATLAB file).

t3_b1 recons (stored in scanner voxel order, see recon_input.py) are first reordered into
<dcm-mr-folder>/<id>_ADMM.nii.gz with --recon-folder:
    python -m py_preproc.mri_preprocessing --subject-file ids.txt \
        --recon-folder Data/3D_Dataset/t3_b1 --ref-folder Data/3D_Dataset/MRI_Dicom \
        --dcm-mr-folder Data/3D_Dataset/t3_b1/preprocessed/input \
        --center-folder Data/3D_Dataset/t3_b1/preprocessed \
        --ct-folder Data/3D_Dataset/Resolution_444/Shrink_FOV --use-registration

Homotopy corrected MR inputs (<id>_corrected.nii.gz, LPS -> RAS via --recon-folder, skip N4,
run registration + levelset/intersection mask + normalization):
    python -m py_preproc.mri_preprocessing \
        --recon-folder Data/3D_Dataset/Resolution_444/PreprocessedMRCT/3T_Old_moco_homotopy \
        --ref-folder Data/3D_Dataset/MRI_Dicom \
        --center-folder Data/3D_Dataset/Resolution_444/PreprocessedMRCT/3T_Old_moco_homotopy/preprocessed \
        --ct-folder Data/3D_Dataset/Resolution_444/Shrink_FOV \
        --input-name corrected --skip-bias-correction --use-registration --generate-mask --n-jobs 8

--ref-folder (optional) checks the voxel order against the old <id>_dcm.nii.gz;
--ct-folder links CT inputs from Shrink_FOV into --center-folder (nonorm_ct, weighted_bone_mk,
and ct_mk when --generate-mask is set, or r1_mk otherwise).
"""
import argparse
import os
import re

import numpy as np

from .conversion import convert_analyze_to_dicom, dcm2nii
from .intensity import normalize_images_in_dir_mr
from .io_utils import link_inputs, load_names, nii_path, read_nifti, write_nifti
from .masks import get_levelset_mask, intersection_mask
from .recon_input import prepare_recon_input
from .resample_register import bias_field_correction, interpolation_other_resolution, registration, registration_transform

CT_INPUTS = ("nonorm_ct", "weighted_bone_mk", "r1_mk")  # read by registration / normalization
CT_INPUTS_WITH_MASK = ("nonorm_ct", "weighted_bone_mk", "ct_mk")  # when generating new r1_mk & mk


def _discover_subjects(folder, input_name):
    """Find subject IDs from <id>_<input_name>.nii.gz (or RSB-/SB-0 prefixed recon files)."""
    suffix = f"_{input_name}.nii.gz"
    subjects = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(suffix):
            continue
        stem = fname[:-len(suffix)]
        if stem.startswith("RSB-"):
            stem = stem[4:]
        elif re.fullmatch(r"SB-0\d{2}", stem):
            stem = stem[4:]
        subjects.append(stem)
    return subjects


def _fill_missing_ct_masks(ct_folder, center_folder, subjects, need_ct_mk=False):
    """Derive missing weighted_bone_mk or ct_mk in center_folder from ct_folder/<id>_seg_mk.nii.gz
    without modifying ct_folder."""
    for s in subjects:
        seg_path = nii_path(ct_folder, s, "seg_mk")
        if not os.path.exists(seg_path):
            continue
        wb_dst = nii_path(center_folder, s, "weighted_bone_mk")
        if not os.path.lexists(wb_dst):
            lab, info = read_nifti(seg_path)
            weight = np.where(lab == 3, 10, 1)
            write_nifti(weight, info, wb_dst)
            print(f"{s}: derived missing weighted_bone_mk from seg_mk -> {wb_dst}")
        if need_ct_mk:
            ctmk_dst = nii_path(center_folder, s, "ct_mk")
            if not os.path.lexists(ctmk_dst):
                lab, info = read_nifti(seg_path)
                write_nifti((lab > 0).astype(np.float32), info, ctmk_dst, dtype=np.float32)
                print(f"{s}: derived missing ct_mk from seg_mk -> {ctmk_dst}")


def mri_preprocessing(dcm_mr_folder, center_folder, subjects, coil_number="32", field="3T",
                      use_registration=True, overwritten=False, run_conversion=False, n_jobs=1,
                      input_name="ADMM", recon_folder=None, ref_folder=None, ct_folder=None,
                      skip_bias_correction=False, generate_mask=False, init_mat_folder=None):
    if run_conversion:  # commented out in MRI_Preprocessing.m
        convert_analyze_to_dicom(dcm_mr_folder, subjects, field)
        dcm2nii(dcm_mr_folder, subjects, "mr", field, overwritten)
    if recon_folder:
        # <recon>/<case>_<input_name> (scanner voxel order) -> <dcm_mr_folder>/<id>_<input_name> (RAS order)
        prepare_recon_input(recon_folder, dcm_mr_folder, subjects, arm=input_name, ref_folder=ref_folder,
                            overwritten=overwritten, n_jobs=n_jobs)
    if ct_folder:
        ct_exts = CT_INPUTS_WITH_MASK if generate_mask else CT_INPUTS
        link_inputs(ct_folder, center_folder, subjects, ct_exts)
        _fill_missing_ct_masks(ct_folder, center_folder, subjects, need_ct_mk=generate_mask)

    if skip_bias_correction:
        mr_in_folder, mr_in_ext = dcm_mr_folder, input_name
    else:
        bias_field_correction(dcm_mr_folder, center_folder, subjects, input_name, coil_number, field,
                              overwritten, n_jobs=n_jobs)
        mr_in_folder, mr_in_ext = center_folder, "correction_MR"

    if not use_registration:
        interpolation_other_resolution(mr_in_folder, center_folder, subjects, mr_in_ext,
                                       "nonorm_r1", overwritten, False, n_jobs=n_jobs)
    else:
        # 12-dof flirt MR -> CT (needs <id>_weighted_bone_mk as refweight);
        # writes <center>/transform_matrix/<id>_transform_1.mat
        registration(mr_in_folder, center_folder, subjects, mr_in_ext, "nonorm_ct", "nonorm_r1",
                     useref=True, overwritten=overwritten, folder_out=center_folder, n_jobs=n_jobs,
                     init_mat_folder=init_mat_folder)
        # registration_transform(mr_in_folder, center_folder, center_folder, subjects,
        #                        mr_in_ext, "nonorm_ct", "nonorm_r1", n_jobs=n_jobs)

    if generate_mask:
        get_levelset_mask(center_folder, subjects, "nonorm_r1", overwritten=overwritten, n_jobs=n_jobs)
        intersection_mask(center_folder, center_folder, center_folder, subjects, mr_mk_ext="r1_mk",
                          n_jobs=n_jobs, overwritten=overwritten)

    normalize_images_in_dir_mr(center_folder, center_folder, subjects, "nonorm_r1", "r1", overwritten)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--subjects", nargs="+")
    g.add_argument("--subject-file")
    p.add_argument("--dcm-mr-folder", help="MR input folder (defaults to <center-folder>/input when --recon-folder is set)")
    p.add_argument("--center-folder", required=True)
    p.add_argument("--coil", default="32", choices=["32", "64"])
    p.add_argument("--field", default="3T", choices=["3T", "1.5T"])
    p.add_argument("--use-registration", action="store_true")
    p.add_argument("--skip-bias-correction", action="store_true",
                   help="skip N4 bias field correction and register/resample <id>_<input-name>.nii.gz directly")
    p.add_argument("--generate-mask", action="store_true",
                   help="generate <id>_r1_mk (levelset on nonorm_r1) and <id>_mk (intersection with ct_mk)")
    p.add_argument("--init-mat-folder",
                   help="folder with <id>_transform_1.mat to initialize FLIRT (-init + +-20 deg local search)")
    p.add_argument("--overwritten", action="store_true")
    p.add_argument("--run-conversion", action="store_true")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--input-name", default="ADMM", help="MR input <id>_<input-name>.nii.gz (e.g. ADMM or corrected)")
    p.add_argument("--recon-folder", help="LPS recon folder (e.g. t3_b1 or *_moco_homotopy); reordered to RAS into --dcm-mr-folder first")
    p.add_argument("--ref-folder", help="folder with the old <id>_dcm.nii.gz to check the voxel order against")
    p.add_argument("--ct-folder", help="link CT inputs from here into --center-folder")
    a = p.parse_args()
    dcm_mr_folder = a.dcm_mr_folder or (os.path.join(a.center_folder, "input") if a.recon_folder else None)
    if not dcm_mr_folder:
        p.error("--dcm-mr-folder is required unless --recon-folder is specified")
    if a.subjects:
        subjects = a.subjects
    elif a.subject_file:
        subjects = load_names(a.subject_file)
    else:
        src_folder = a.recon_folder or dcm_mr_folder
        subjects = _discover_subjects(src_folder, a.input_name)
        if not subjects:
            p.error(f"no *_{a.input_name}.nii.gz files found in {src_folder}; specify --subjects or --subject-file")
    mri_preprocessing(dcm_mr_folder, a.center_folder, subjects, a.coil, a.field,
                      a.use_registration, a.overwritten, a.run_conversion, a.n_jobs,
                      a.input_name, a.recon_folder, a.ref_folder, a.ct_folder,
                      a.skip_bias_correction, a.generate_mask, a.init_mat_folder)


if __name__ == "__main__":
    main()
