# compute_ssim_psnr_batch.py
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, Optional, Tuple, List

import numpy as np
import pandas as pd
import SimpleITK as sitk
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

__all__ = ["compute_ssim_psnr_batch", "calculate_mean_ssim_psnr"]


# ----------------------------- helpers ----------------------------- #

def _crop_to_mask_bbox(image: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Crop `image` to the bounding box of mask_bool==True. If mask is empty, return original."""
    coords = np.array(np.nonzero(mask_bool))
    if coords.size == 0:
        return image
    minc = coords.min(axis=1)
    maxc = coords.max(axis=1) + 1
    slices = tuple(slice(lo, hi) for lo, hi in zip(minc, maxc))
    return image[slices]


def _read_array(path: str) -> np.ndarray:
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img).astype(np.float32)


def _load_mask_bool(path: Optional[str]) -> Optional[np.ndarray]:
    """Return boolean mask from file if it exists; handle None/'None' as no-mask."""
    if path in (None, "None"):
        return None
    if not os.path.exists(path):
        return None
    mk_img = sitk.ReadImage(path)
    mk = sitk.GetArrayFromImage(mk_img)
    # Treat label==1 as foreground; if your mask is already boolean this also works.
    return (mk == 1) if mk.dtype != bool else mk


def _ssim_volume(a: np.ndarray, b: np.ndarray, data_range: float, sigma: float = 1.5) -> float:
    """
    SSIM with gaussian weighting for 2D slices; for 3D, compute per-slice SSIM and average.
    This mirrors your original use of gaussian weights while keeping it valid for 3D.
    """
    if a.ndim == 2:
        return float(ssim(a, b, data_range=data_range, gaussian_weights=True, sigma=sigma))
    if a.ndim == 3:
        vals = [
            ssim(a[k], b[k], data_range=data_range, gaussian_weights=True, sigma=sigma)
            for k in range(a.shape[0])
        ]
        return float(np.mean(vals))
    # Fallback (unlikely here)
    return float(ssim(a, b, data_range=data_range))


# ----------------------------- core batch ----------------------------- #

def compute_ssim_psnr_batch(
    ct_paths: Iterable[str],
    pct_paths: Iterable[str],
    mask_paths: Optional[Iterable[Optional[str]]] = None,
    csv_path: Optional[str] = None,
    max_workers: Optional[int] = None,
) -> pd.DataFrame:
    """
    Compute SSIM & PSNR for CT–pCT pairs, optionally cropped to the bbox of a mask.

    Behavior matches your original:
      - If mask path exists: crop both volumes to bbox of (mask==1)
      - If mask path == 'None' or None: use full volumes
      - data_range is taken from the (cropped) pCT
    """
    ct_paths = list(ct_paths)
    pct_paths = list(pct_paths)
    if mask_paths is None:
        mask_paths = [None] * len(ct_paths)
    else:
        mask_paths = list(mask_paths)

    if not (len(ct_paths) == len(pct_paths) == len(mask_paths)):
        raise ValueError("ct_paths, pct_paths, and mask_paths must be the same length.")

    def _one(idx: int) -> Tuple[Optional[float], Optional[float], str, str, Optional[str]]:
        ct_p, pct_p, mk_p = ct_paths[idx], pct_paths[idx], mask_paths[idx]

        if not (os.path.exists(ct_p) and os.path.exists(pct_p)):
            return None, None, ct_p, pct_p, mk_p

        CT = _read_array(ct_p)
        pCT = _read_array(pct_p)

        mk = _load_mask_bool(mk_p)
        if mk is not None:
            CTw = _crop_to_mask_bbox(CT, mk)
            pCTw = _crop_to_mask_bbox(pCT, mk)
        else:
            print('no cropping')
            CTw, pCTw = CT, pCT
        # CTw,pCTw = CT,pCT
        # save pCTw and CTw to nii.gz for debugging
        # new name replace the original name with _cropped.nii.gz
        cropped_name = os.path.basename(pct_p).replace("qt.nii.gz", "_cropped.nii.gz")
        cropped_ct_name = os.path.basename(ct_p).replace(".nii.gz", "_cropped.nii.gz")
        if not os.path.exists("cropped_name"):
            sitk.WriteImage(sitk.GetImageFromArray(pCTw), f"{cropped_name}")
        if not os.path.exists("cropped_ct_name"):
            sitk.WriteImage(sitk.GetImageFromArray(CTw), f"{cropped_ct_name}")
        # Robust handling of degenerate ranges
        dr = float(pCTw.max() - pCTw.min()) if pCTw.size else 0.0
        if dr == 0.0:
            if np.array_equal(CTw, pCTw):
                return 1.0, float("inf"), ct_p, pct_p, mk_p
            return 0.0, float("-inf"), ct_p, pct_p, mk_p

        ssim_v = _ssim_volume(CTw, pCTw, data_range=dr)
        psnr_v = float(psnr(CTw, pCTw, data_range=dr))
        return ssim_v, psnr_v, ct_p, pct_p, mk_p

    rows: List[Tuple[str, float, float, str, str, Optional[str]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_one, i): i for i in range(len(ct_paths))}
        for fut in as_completed(futures):
            ssim_v, psnr_v, ct_p, pct_p, mk_p = fut.result()
            if ssim_v is None or psnr_v is None:
                continue
            subject = os.path.splitext(os.path.basename(pct_p))[0]
            rows.append((subject, ssim_v, psnr_v))

    df = pd.DataFrame(rows, columns=["subject", "ssim", "psnr"])

    if csv_path is not None:
        header = not os.path.exists(csv_path)
        df.to_csv(csv_path, mode="a", header=header, index=False)

    return df


# -------- Back-compat wrapper to match your pipeline import -------- #

def calculate_mean_ssim_psnr(CT, pCT, mk_name, csv_file_name, max_workers: Optional[int] = None):
    """
    Compatibility alias so existing code
      from compute_ssim_psnr_batch import calculate_mean_ssim_psnr
    keeps working unchanged.
    """
    return compute_ssim_psnr_batch(
        ct_paths=CT,
        pct_paths=pCT,
        mask_paths=mk_name,
        csv_path=csv_file_name,
        max_workers=max_workers,
    )

