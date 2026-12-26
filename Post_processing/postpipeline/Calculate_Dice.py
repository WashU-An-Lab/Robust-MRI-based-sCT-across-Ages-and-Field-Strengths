# bone_dice.py
"""
Batch Dice computation for precomputed bone masks.

Given paired CT and pCT *mask* paths (e.g., ct_bone_mk.nii.gz and pCT_bone_mk.nii.gz),
compute Dice scores in parallel and return a tidy DataFrame, with an option to
append results to a CSV.

Assumptions:
- Each pair of masks is already aligned (same grid/shape). If not, resample first.
- Masks are binary or label maps where "bone" is any non-zero value (customizable).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk


__all__ = [
    "dice_score_arrays",
    "dice_score_paths",
    "calculate_dice",
]


# ----------------------------- Core utilities --------------------------------- #

def _read_mask_bool(path: str, positive_labels: Optional[Iterable[int]] = None) -> np.ndarray:
    """
    Read a NIfTI (or other SimpleITK-supported) image and return a boolean mask.

    By default, any non-zero voxel is considered positive. If 'positive_labels'
    is provided, only those labels are considered positive.
    """
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)

    if positive_labels is None:
        mask = arr != 0
    else:
        # Build a boolean mask from specified labels
        mask = np.isin(arr, list(positive_labels))

    # Ensure boolean dtype
    return mask.astype(bool)


def dice_score_arrays(a: np.ndarray, b: np.ndarray) -> float:
    """
    Dice score for two boolean arrays (same shape).

    - If both are empty (no positives), returns 1.0 by convention.
    """
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    # ensure boolean
    a = a.astype(bool)
    b = b.astype(bool)

    a_sum = int(a.sum())
    b_sum = int(b.sum())

    if a_sum + b_sum == 0:
        return 1.0

    inter = int(np.logical_and(a, b).sum())
    return 2.0 * inter / (a_sum + b_sum)


def dice_score_paths(ct_bone_path: str, pct_bone_path: str, positive_labels: Optional[Iterable[int]] = None) -> float:
    """
    Dice score from two mask file paths.
    """
    if not (os.path.exists(ct_bone_path) and os.path.exists(pct_bone_path)):
        raise FileNotFoundError(f"Missing file(s): {ct_bone_path}, {pct_bone_path}")

    ct_mask = _read_mask_bool(ct_bone_path, positive_labels)
    pct_mask = _read_mask_bool(pct_bone_path, positive_labels)
    return dice_score_arrays(ct_mask, pct_mask)


# ----------------------------- Batch interface -------------------------------- #

def _stem_nii(path: str) -> str:
    """Return filename stem, handling both .nii and .nii.gz."""
    name = os.path.basename(path)
    if name.endswith(".nii.gz"):
        return name[:-7]
    return os.path.splitext(name)[0]

def calculate_dice(
    ct_bone_paths: Iterable[str],
    pct_bone_paths: Iterable[str],
    csv_file_name: Optional[str] = None,
    max_workers: Optional[int] = None,
    positive_labels: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """
    Compute Dice scores for paired bone masks in parallel.

    Assumptions
    -----------
    - CT and pCT masks share the SAME filename (only paths differ).
    - Masks are aligned (same grid/shape).
    """
    ct_bone_paths = list(ct_bone_paths)
    pct_bone_paths = list(pct_bone_paths)

    if len(ct_bone_paths) != len(pct_bone_paths):
        raise ValueError("ct_bone_paths and pct_bone_paths must be the same length.")

    def _compute_one(idx: int) -> Tuple[Optional[float], str, str]:
        ct_p = ct_bone_paths[idx]
        pct_p = pct_bone_paths[idx]
        
        if not (os.path.exists(ct_p) and os.path.exists(pct_p)):
            return None, ct_p, pct_p

        try:
            d = dice_score_paths(ct_p, pct_p, positive_labels=positive_labels)
            return float(d), ct_p, pct_p
        except Exception:
            # If you prefer fail-fast, remove try/except to surface the error.
            return None, ct_p, pct_p

    rows: List[Tuple[str, float, str, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_compute_one, i): i for i in range(len(ct_bone_paths))}
        for fut in as_completed(futures):
            dice_val, ct_p, pct_p = fut.result()
            if dice_val is None:
                continue
            # Since names are identical, either stem works
            subject = _stem_nii(ct_p)  # or _stem_nii(pct_p)
            rows.append((subject, dice_val))

    df = pd.DataFrame(rows, columns=["subject", "dice"])

    if csv_file_name:
        header = not os.path.exists(csv_file_name)
        df.to_csv(csv_file_name, mode="a", header=header, index=False)

    return df



