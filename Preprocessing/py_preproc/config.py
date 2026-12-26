"""Paths to external tools / resources used by the preprocessing pipeline.

Every value can be overridden with an environment variable of the same name.
"""
import os

# Preprocessing/ (parent of this py_preproc folder): holds bin/levelset and sample_dicom/
PREPROCESSING_ROOT = os.environ.get(
    "PREPROCESSING_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

# dcm2niix binary (MATLAB: /path/to/dcm2niix)
DCM2NIIX = os.environ.get("DCM2NIIX", "/path/to/dcm2niix")  # Input your own path for dcm2niix binary


def _first_existing(*candidates):
    """Return the first path that exists, else the first candidate."""
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


# CMTK levelset binary used by Head_mask.m
# (looked for in Preprocessing/bin, then Preprocessing/OldMatlabCode/bin)
LEVELSET = os.environ.get("LEVELSET", _first_existing(
    os.path.join(PREPROCESSING_ROOT, "bin", "levelset"),
    os.path.join(PREPROCESSING_ROOT, "OldMatlabCode", "bin", "levelset"),
))

# Template DICOMs used by convertToDicom.m
# (looked for in Preprocessing/sample_dicom, then Preprocessing/OldMatlabCode/sample_dicom)
SAMPLE_DICOM_ROOT = os.environ.get("SAMPLE_DICOM_ROOT", _first_existing(
    os.path.join(PREPROCESSING_ROOT, "sample_dicom"),
    os.path.join(PREPROCESSING_ROOT, "OldMatlabCode", "sample_dicom"),
))

# FSL (flirt, fslcreatehd, fast) and ANTs (N4BiasFieldCorrection) are expected on PATH,
# with $FSLDIR set, exactly as for the MATLAB system() calls.
