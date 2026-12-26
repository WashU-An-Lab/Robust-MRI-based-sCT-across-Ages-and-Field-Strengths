"""DICOM / Analyze conversion steps.

dcm2nii.m, generate_DCM_directory.m, Change_HU.m, convertAnalyzetoDicom.m, convertToDicom.m
"""
import glob
import math
import os
import re

import nibabel as nib
import numpy as np

from . import config
from .io_utils import get_slope_inter, nii_path, read_nifti, run, subject_prefix, write_nifti


# =========================================================================== helpers
def _subdirs(path):
    """MATLAB dir() filtered to directories, without '.' and '..' (sorted by name)."""
    return sorted(e for e in os.listdir(path) if os.path.isdir(os.path.join(path, e)))


def _genpath(rel, base):
    """MATLAB genpath(rel) evaluated with cwd=base: pre-order list of folders."""
    out = [rel]
    full = os.path.join(base, rel)
    for name in _subdirs(full):
        if name.startswith(("@", "+", ".")) or name in ("private", "resources"):
            continue
        out.extend(_genpath(os.path.join(rel, name), base))
    return out


def generate_dcm_directory(top_level_folder, modality):
    """generate_DCM_directory.m. modality: 'ct' (pointer 0) or 'mr' (pointer 1)."""
    if modality == "ct":
        f_name = _subdirs(top_level_folder)[0]
        base = os.path.join(top_level_folder, f_name)
        temp_dir = _subdirs(base)[0]
        folders = _genpath(temp_dir, base)
        new_list = [f for f in folders if "DICOM" in f]

        if not new_list and f_name != "DICOM":
            final_folder_name = folders[-1]
            new_path = sorted(os.listdir(os.path.join(base, final_folder_name)))[0]
            all_path = _genpath(os.path.join(final_folder_name, new_path, "DICOM"), base)
            return os.path.join(top_level_folder, f_name, all_path[-1])
        if new_list:
            return os.path.join(top_level_folder, f_name, new_list[-1])
        return os.path.join(top_level_folder, f_name, folders[-1])

    if modality == "mr":
        final_path = os.path.join(top_level_folder, "fl3d_vibe_GA_3pA_Corr")
        if not os.path.isdir(final_path):
            final_path = os.path.join(top_level_folder, "fl3d_vibe_GA_6-400Corr")
            if not os.path.isdir(final_path):
                final_path = os.path.join(top_level_folder, "fl3d_vibe_GA_6-400Unc")
                if not os.path.isdir(final_path):
                    final_path = os.path.join(top_level_folder, "Dicom")
                else:
                    # kept from the MATLAB code: dcm2niix then searches the whole subject folder
                    final_path = top_level_folder
        return final_path

    raise ValueError("modality must be 'ct' or 'mr'")


# =========================================================================== dcm2nii
def dcm2nii(dcm_folder, subjects, modality, field_strength="3T", overwritten=False):
    """dcm2nii.m: <dcm_folder>/<prefix>-<id>[_CT_3Ddataset] -> <dcm_folder>/<id>_dcm.nii.gz"""
    for s in subjects:
        out = nii_path(dcm_folder, s, "dcm")
        if not overwritten and os.path.exists(out):
            continue
        prefix = subject_prefix(s)
        if modality == "ct":
            top = os.path.join(dcm_folder, f"{prefix}-{s}_CT_3Ddataset")
        elif modality == "mr":
            top = os.path.join(dcm_folder, f"{prefix}-{s}")
        else:
            raise ValueError("modality must be 'ct' or 'mr'")
        print(top)
        dcm_dir = top if field_strength == "1.5T" else generate_dcm_directory(top, modality)
        run(f"{config.DCM2NIIX} -9 -b n y -z y -v 0 -f {s}_dcm -o {dcm_folder} {dcm_dir}")


# =========================================================================== Change_HU
def change_hu(folder, subjects):
    """Change_HU.m: if scl_inter == -8192, store raw-7168 and set scl_inter = -1024."""
    for s in subjects:
        name = nii_path(folder, s, "dcm")
        if not os.path.exists(name):
            print(f"missing {name}")
            continue
        raw, img = read_nifti(name, raw=True)
        offset = get_slope_inter(img)[1]
        print(f"The current AdditiveOffset is {offset}.")
        if offset == -8192:
            new = raw.astype(np.int64) - 7168
            write_nifti(new, img, name, inter=-1024.0)


# =========================================================================== Analyze -> DICOM
def read_analyze75(path_no_ext, transpose_xy=True):
    """analyze75read: raw values; MATLAB returns rows=y, cols=x, hence the transpose."""
    hdr = path_no_ext + ".hdr"
    img = nib.load(hdr if os.path.exists(hdr) else path_no_ext + ".img")
    data = np.asanyarray(img.dataobj.get_unscaled())
    if data.ndim > 3:
        data = data[..., 0]
    if transpose_xy:
        data = np.transpose(data, (1, 0, 2))
    return data


def convert_analyze_to_dicom(folder, subjects, field_strength="3T"):
    """convertAnalyzetoDicom.m"""
    space = [0.8008, 0.8008] if field_strength == "1.5T" else [0.6, 0.6]
    for s in subjects:
        subj_dir = os.path.join(folder, f"{subject_prefix(s)}-{s}")
        print(subj_dir)
        entries = sorted(os.listdir(subj_dir))

        motion_corrected, max_iter, corr = False, 0, None
        for name in entries:
            if "Jul_Iter" in name:
                m = re.search(r"Jul_Iter(.*?)\.hdr", name)
                if not m:
                    continue
                try:
                    it = float(m.group(1))
                except ValueError:
                    it = math.nan
                if it >= max_iter:  # NaN comparison is False, like MATLAB
                    max_iter = it
                    motion_corrected = True
                    corr = name[:19]

        def _exists(n):
            return os.path.exists(os.path.join(subj_dir, n))

        raki = "RAKI_Tra_MCNUFFT_MID00323_FID23447_fcc2_ACS24_3pApod_Views_1-80"
        if motion_corrected and not os.path.isdir(os.path.join(subj_dir, "fl3d_vibe_GA_6-400Corr")):
            print("Motion corrected file detected")
            src, desc = corr, "fl3d_vibe_GA_6-400Corr"
        elif not motion_corrected and _exists("Uncorrected_6-400.hdr"):
            print("Uncorrected file detected")
            src, desc = "Uncorrected_6-400", "fl3d_vibe_GA_6-400Unc"
        elif not motion_corrected and _exists(raki + ".hdr"):
            print("Recon file detected")
            src, desc = raki, "fl3d_vibe_GA_6-400Unc"
        else:
            print(s)
            continue

        image = read_analyze75(os.path.join(subj_dir, src))
        image = np.flip(image, axis=0)  # MATLAB flip() -> first dimension
        convert_to_dicom(subj_dir, image, desc, 171, space)


def convert_to_dicom(subject_dir, image, series_description, series_number, space):
    """convertToDicom.m: write `image` (rows, cols, slices) using template DICOM headers."""
    import pydicom
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    templates = {
        224: "SB-02",
        192: "RSB-019",
        240: "SB-093",
        160: "RSB-013",
    }
    nz = image.shape[2]
    if nz not in templates:
        print(f"The number of slices is {nz} and was not found to convert the Analyze file to Dicom.")
        return
    tdir = os.path.join(config.SAMPLE_DICOM_ROOT, templates[nz], "fl3d_vibe_GA_6-400Unc")
    files = sorted(glob.glob(os.path.join(tdir, "*.IMA"))) or sorted(glob.glob(os.path.join(tdir, "*.dcm")))
    infos = sorted((pydicom.dcmread(f) for f in files), key=lambda d: int(d.InstanceNumber))

    patient_id = os.path.basename(os.path.normpath(subject_dir))
    img = np.clip(np.round(image * 15000.0), 0, 65535).astype(np.uint16)
    out_dir = os.path.join(subject_dir, series_description)
    os.makedirs(out_dir, exist_ok=True)
    series_uid = generate_uid()
    pyd3 = int(pydicom.__version__.split(".")[0]) >= 3

    for k in range(nz):
        ds = infos[k]
        sl = np.ascontiguousarray(img[:, :, k])
        ds.SeriesDescription = series_description
        ds.ProtocolName = series_description
        ds.SeriesNumber = series_number
        ds.PatientName = patient_id
        ds.PatientID = patient_id
        ds.PixelSpacing = list(space)
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.Rows, ds.Columns = sl.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 0
        ds.PixelData = sl.tobytes()
        if not pyd3:
            ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(os.path.join(out_dir, f"File{k + 1:03d}.dcm"))
        print(f"Slice {k + 1}")
