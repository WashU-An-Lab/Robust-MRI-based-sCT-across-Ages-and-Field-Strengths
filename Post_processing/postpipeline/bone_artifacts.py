# bone_artifacts.py
"""
Utilities for (1) extracting artifact masks (everything except the largest connected component)
from bone masks, and (2) applying those artifact masks to sCT volumes.

Typical workflow:
1) keep_only_largest_region(input_dir=..., output_dir=...)
   -> Writes artifact masks to output_dir using the same filenames as input masks.
2) apply_artifacts_to_qt(qt_dir=..., artifacts_dir=..., output_dir=..., artifact_value=30)
   -> Writes adjusted *_qt.nii.gz files with artifacts set to artifact_value.
"""

from __future__ import annotations

import os
from glob import glob
from typing import Iterable, Optional

import numpy as np
import nibabel as nib
from scipy.ndimage import label as cc_label, generate_binary_structure
from tqdm import tqdm


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _largest_component_mask(binary: np.ndarray, connectivity: int = 26) -> np.ndarray:
    """
    Return a boolean mask of the largest connected component in a 3D binary array.
    connectivity: 6, 18, or 26 (3D neighborhood).
    """
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be one of {6, 18, 26}")

    # Build a connectivity structure (3x3x3) with target neighbor count
    conn_map = {6: 1, 18: 2, 26: 3}
    structure = generate_binary_structure(rank=3, connectivity=conn_map[connectivity])

    labeled, num = cc_label(binary, structure=structure)
    if num == 0:
        return np.zeros_like(binary, dtype=bool)

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0  # ignore background
    largest_label = sizes.argmax()
    return (labeled == largest_label)


def keep_only_largest_region(
    input_dir: str,
    output_dir: str,
    pattern: str = "*_bone_mk.nii.gz",
    connectivity: int = 26,
) -> None:
    """
    For each NIfTI mask in input_dir matching `pattern`:
      - binarize (non-zero foreground),
      - find the largest connected component,
      - compute ARTIFACT mask = foreground minus largest component (binary),
      - save artifact mask to output_dir (same filename).

    The output is a binary mask (0/1) where 1 marks artifacts (small components, holes not filled).
    """
    _ensure_dir(output_dir)
    nifti_files = sorted(glob(os.path.join(input_dir, pattern)))

    for file_path in tqdm(nifti_files, desc="Extracting artifact masks"):
        try:
            img = nib.load(file_path)
            data = img.get_fdata(dtype=np.float32)
            affine = img.affine
            header = img.header

            # Binarize: any non-zero is foreground
            binary = data > 0

            # Largest component
            largest = _largest_component_mask(binary, connectivity=connectivity)

            # Artifacts = everything in foreground that's NOT in the largest component
            artifacts = np.logical_and(binary, ~largest).astype(np.uint8)

            out_name = os.path.basename(file_path)  # keep original name
            out_path = os.path.join(output_dir, out_name)
            nib.save(nib.Nifti1Image(artifacts, affine, header), out_path)

        except Exception as e:
            print(f"Error processing {file_path}: {e}")


def apply_artifacts_to_qt(
    qt_dir: str,
    artifacts_dir: str,
    output_dir: str,
    artifact_value: float = 30.0,
    qt_pattern: str = "_qt.nii.gz",
    artifact_pattern: str = "_bone_mk.nii.gz",
    subject_key: Optional[str] = None,
) -> None:
    """
    Apply artifact masks to sCT volumes:
      - For each *_qt.nii.gz in qt_dir, find the matching artifact mask in artifacts_dir
        (by subject name inferred from filename).
      - Set voxels where artifact mask==1 to `artifact_value`.
      - Save the modified sCT to output_dir as <subject>_qt.nii.gz.

    Matching strategy:
      - If subject_key is given, we look for f"{subject_key}_qt.nii.gz" and
        f"{subject_key}_bone_mk.nii.gz".
      - If subject_key is None, we infer the subject by stripping the suffixes "_qt.nii.gz"
        and "_bone_mk.nii.gz" respectively and matching on the base.

    You can adapt the filename parsing if your layout differs.
    """
    _ensure_dir(output_dir)

    qt_files = sorted(glob(os.path.join(qt_dir, qt_pattern)))
    artifact_files = sorted(glob(os.path.join(artifacts_dir, artifact_pattern)))

    # Build a map from subject -> artifact path
    def _subject_from_artifact(path: str,artifact_pattern:str) -> str:
        name = os.path.basename(path)
        artifact_pattern = artifact_pattern.split('*')[-1]  # get suffix only
        if not name.endswith(artifact_pattern):
            # fallback: strip extension only
            return name.split(".nii")[0]
        return name[: -len(artifact_pattern)]

    def _subject_from_qt(path: str, qt_pattern: str) -> str:
        name = os.path.basename(path)
        qt_pattern = qt_pattern.split('*')[-1]  # get suffix only
        if not name.endswith(qt_pattern):
            # fallback: strip extension only
            return name.split(".nii")[0]
        return name[: -len(qt_pattern)]
    artifact_map = { _subject_from_artifact(p, artifact_pattern): p for p in artifact_files }

    for qt_path in tqdm(qt_files, desc="Applying artifact masks to sCT"):
        try:
            subj = subject_key or _subject_from_qt(qt_path, qt_pattern)
            art_path = artifact_map.get(subj, None)
            if art_path is None:
                print(f"[WARN] No artifact mask found for subject '{subj}'")
                continue

            qt_img = nib.load(qt_path)
            qt_data = qt_img.get_fdata(dtype=np.float32)
            art_img = nib.load(art_path)
            art_data = art_img.get_fdata(dtype=np.float32)

            if qt_data.shape != art_data.shape:
                raise ValueError(
                    f"Shape mismatch for subject '{subj}': sCT {qt_data.shape} vs artifacts {art_data.shape}. "
                    "Resample to a common grid before applying."
                )

            # Apply: set artifact voxels to the specified value
            qt_data[art_data == 1] = artifact_value

            out_path = os.path.join(output_dir, f"{subj}_qt.nii.gz")
            nib.save(nib.Nifti1Image(qt_data, qt_img.affine, qt_img.header), out_path)

        except Exception as e:
            print(f"Error processing subject '{subj}' from {qt_path}: {e}")


def apply_artifacts_to_bonemk(
    bone_mk_dir: str,
    artifacts_dir: str,
    output_dir: str,
    artifact_bone_value: float = 0,
    qt_pattern: str = "*_bone_mk.nii.gz",
    artifact_pattern: str = "*_bone_mk.nii.gz",
    subject_key: Optional[str] = None,
) -> None:
    """
    Apply artifact masks to bone mk volumes:
      - For each *_qt.nii.gz in qt_dir, find the matching artifact mask in artifacts_dir
        (by subject name inferred from filename).
      - Set voxels where artifact mask==1 to `artifact_value`.
      - Save the modified sCT to output_dir as <subject>_qt.nii.gz.

    Matching strategy:
      - If subject_key is given, we look for f"{subject_key}_qt.nii.gz" and
        f"{subject_key}_bone_mk.nii.gz".
      - If subject_key is None, we infer the subject by stripping the suffixes "_qt.nii.gz"
        and "_bone_mk.nii.gz" respectively and matching on the base.

    You can adapt the filename parsing if your layout differs.
    """
    _ensure_dir(output_dir)

    qt_files = sorted(glob(os.path.join(bone_mk_dir, qt_pattern)))
    artifact_files = sorted(glob(os.path.join(artifacts_dir, artifact_pattern)))

    # Build a map from subject -> artifact path
    def _subject_from_artifact(path: str) -> str:
        name = os.path.basename(path)
        if not name.endswith("_bone_mk.nii.gz"):
            # fallback: strip extension only
            return name.split(".nii")[0]
        return name[: -len("_bone_mk.nii.gz")]

    def _subject_from_qt(path: str) -> str:
        name = os.path.basename(path)
        if not name.endswith("_bone_mk.nii.gz"):
            # fallback: strip extension only
            return name.split(".nii")[0]
        return name[: -len("_bone_mk.nii.gz")]

    artifact_map = { _subject_from_artifact(p): p for p in artifact_files }

    for qt_path in tqdm(qt_files, desc="Applying artifact masks to sCT"):
        try:
            subj = subject_key or _subject_from_qt(qt_path)
            art_path = artifact_map.get(subj, None)
            if art_path is None:
                print(f"[WARN] No artifact mask found for subject '{subj}'")
                continue

            qt_img = nib.load(qt_path)
            qt_data = qt_img.get_fdata(dtype=np.float32)
            art_img = nib.load(art_path)
            art_data = art_img.get_fdata(dtype=np.float32)

            if qt_data.shape != art_data.shape:
                raise ValueError(
                    f"Shape mismatch for subject '{subj}': sCT {qt_data.shape} vs artifacts {art_data.shape}. "
                    "Resample to a common grid before applying."
                )

            # Apply: set artifact voxels to the specified value
            qt_data[art_data > 0.5] = artifact_bone_value

            out_path = os.path.join(output_dir, f"{subj}_bone_mk.nii.gz")
            nib.save(nib.Nifti1Image(qt_data, qt_img.affine, qt_img.header), out_path)

        except Exception as e:
            print(f"Error processing subject '{subj}' from {qt_path}: {e}")

# ------------------------ Convenience one-liners ------------------------ #

def build_artifacts_then_apply(
    masks_input_dir: str,
    bone_input_dir: str,
    bonemk_output_dir: str,
    artifacts_output_dir: str,
    qt_dir: str,
    qt_output_dir: str,
    artifact_value: float = 30.0,
    connectivity: int = 26,
    artifact_bone_value: float = 0,
) -> None:
    """
    End-to-end convenience wrapper:
      1) Create artifact masks from bone masks in `masks_input_dir` -> `artifacts_output_dir`
      2) Apply them to sCTs in `qt_dir` -> `qt_output_dir`
    """
    keep_only_largest_region(
        input_dir=masks_input_dir,
        output_dir=artifacts_output_dir,
        connectivity=connectivity,
    )
    apply_artifacts_to_qt(
        qt_dir=qt_dir,
        artifacts_dir=artifacts_output_dir,
        output_dir=qt_output_dir,
        artifact_value=artifact_value,
    )
    apply_artifacts_to_bonemk(
        bone_mk_dir=bone_input_dir,
        artifacts_dir=artifacts_output_dir,
        output_dir=bonemk_output_dir,
        artifact_bone_value=artifact_bone_value,
    )

# if __name__ == "__main__":
#     # Example usage (edit paths to your environment)
#     masks_input_dir = "/path/to/test_data"
#     artifacts_output_dir = masks_input_dir + "/artifacts"
#     qt_dir = "/path/to/test_data"
#     qt_output_dir = masks_input_dir + "/clean"
#     apply_artifacts_to_bonemk(
#         bone_mk_dir=masks_input_dir,
#         artifacts_dir=artifacts_output_dir,
#         output_dir=qt_output_dir,
#         artifact_value=0,
#     )