"""
Reusable skull/sCT post-processing utilities.

This module contains no hard-coded paths and does not execute anything on import.
Use it from scripts, notebooks, or `run_postprocess.py`.
"""
from __future__ import annotations

import os
from glob import glob
from pathlib import Path
from typing import Iterable, Optional, Sequence

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure, label
from tqdm import tqdm


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def infer_subjects(
    input_dir: str | Path,
    suffix: str = "qt.nii.gz",
    subjects: Sequence[str] | None = None,
) -> list[str]:
    """Infer subject IDs from files like <subject>qt.nii.gz."""
    if subjects:
        return sorted(dict.fromkeys(str(s) for s in subjects))

    input_dir = Path(input_dir)
    out: list[str] = []
    for p in sorted(input_dir.glob(f"*_{suffix}")):
        name = p.name
        out.append(name.split("_")[0])
    return sorted(dict.fromkeys(out))


def load_subjects(subjects_file: str | Path | None) -> list[str] | None:
    """Read subject IDs from a text file. One subject per line."""
    if subjects_file is None:
        return None
    with open(subjects_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]


def path_list(base_dir: str | Path, subjects: Sequence[str], suffix: str) -> list[str]:
    return [str(Path(base_dir) / f"{sub}{suffix}") for sub in subjects]


def check_existing(paths: Sequence[str], label_name: str, strict: bool = True) -> list[str]:
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        msg = f"Missing {label_name} files ({len(missing)}):\n" + "\n".join(missing[:20])
        if len(missing) > 20:
            msg += f"\n... and {len(missing) - 20} more"
        if strict:
            raise FileNotFoundError(msg)
        print("[WARN] " + msg)
    return missing


def remove_background_with_mask(
    ct_dir: str | Path,
    mask_dir: str | Path,
    out_dir: str | Path,
    subjects: Sequence[str],
    ct_suffix: str = "_nonorm_ct.nii.gz",
    mask_suffix: str = "_mk.nii.gz",
    background_value: float = -1024.0,
    overwrite: bool = False,
) -> None:
    """Set CT voxels outside mask to background_value."""
    out_dir = ensure_dir(out_dir)
    for sub in tqdm(subjects, desc="Remove CT background"):
        ct_path = Path(ct_dir) / f"{sub}{ct_suffix}"
        mask_path = Path(mask_dir) / f"{sub}{mask_suffix}"
        out_path = out_dir / f"{sub}{ct_suffix}"
        if out_path.exists() and not overwrite:
            print(f"[skip] {out_path}")
            continue
        check_existing([str(ct_path), str(mask_path)], f"CT/mask for {sub}")
        img = nib.load(str(ct_path))
        data = img.get_fdata(dtype=np.float32)
        mask = nib.load(str(mask_path)).get_fdata() > 0
        if data.shape != mask.shape:
            raise ValueError(f"Shape mismatch for {sub}: CT {data.shape} vs mask {mask.shape}")
        data[~mask] = background_value
        nib.save(nib.Nifti1Image(data, img.affine, img.header), str(out_path))

def pct_skull_clean_simple(
    pct_paths: Sequence[str],
    head_mask_paths: Sequence[str],
    brain_mask_paths: Sequence[str],
    out_original_skull_paths: Sequence[str],
    out_skull_paths: Sequence[str],
    out_artifact_paths: Sequence[str],
    t_bone: float = 150.0,
    vox_mm: float | None = None,
    brain_shell_mm: float = 2.0,
    neck_margin_mm: float = 2.0,
    connectivity: int = 18,
    overwrite: bool = False,
) -> None:
    """
    Threshold-only skull segmentation with artifact rejection using head and brain masks.

    Outputs:
      - original threshold bone mask
      - cleaned skull mask
      - removed artifact mask
    """
   
    n = len(pct_paths)
    if not (len(head_mask_paths) == len(brain_mask_paths) == len(out_original_skull_paths) == len(out_skull_paths) == len(out_artifact_paths) == n):
        raise ValueError("All input/output path lists must have the same length.")
  
    for i in tqdm(range(n), desc="Clean skull mask"):
        out_skull = Path(out_skull_paths[i])
        out_artifact = Path(out_artifact_paths[i])
        out_original = Path(out_original_skull_paths[i])
        ensure_dir(out_skull.parent); ensure_dir(out_artifact.parent); ensure_dir(out_original.parent)

        if out_skull.exists() and out_artifact.exists() and not overwrite:
            print(f"[skip] {out_skull}")
            continue

        check_existing([pct_paths[i], head_mask_paths[i], brain_mask_paths[i]], f"skull_clean input #{i}")
        pct_img = nib.load(pct_paths[i])
        ct = pct_img.get_fdata(dtype=np.float32)
        head = nib.load(head_mask_paths[i]).get_fdata() > 0
        brain = nib.load(brain_mask_paths[i]).get_fdata() > 0

        if not (ct.shape == head.shape == brain.shape):
            raise ValueError(f"Shape mismatch: ct {ct.shape}, head {head.shape}, brain {brain.shape}")

        this_vox_mm = vox_mm
        if this_vox_mm is None:
            A = pct_img.affine
            vx = np.sqrt((A[:3, :3] ** 2).sum(axis=0))
            this_vox_mm = float(np.min(vx)) if np.all(vx > 0) else 1.0

        bone = (ct >= t_bone) & head

        brain_coords = np.array(np.where(brain))
        if brain_coords.size > 0:
            # nibabel arrays are x,y,z; this assumes inferior-superior is axis 2.
            zmin_brain = int(brain_coords[2].min())
            neck_margin_vox = max(0, int(round(neck_margin_mm / this_vox_mm)))
            z_cut = max(0, zmin_brain - neck_margin_vox)
            bone[:, :, :z_cut] = 0

        nib.save(nib.Nifti1Image(bone.astype(np.uint8), pct_img.affine, pct_img.header), str(out_original))

        conn_map = {6: 1, 18: 2, 26: 3}
        se = generate_binary_structure(3, conn_map.get(connectivity, 2))
        shell_iters = max(1, int(round(brain_shell_mm / this_vox_mm)))
        brain_shell = binary_dilation(brain, structure=se, iterations=shell_iters) & head

        lab, num = label(bone, structure=se)
        if num == 0:
            skull_clean = np.zeros_like(bone, dtype=np.uint8)
            artifacts = np.zeros_like(bone, dtype=np.uint8)
        else:
            touching = np.unique(lab[brain_shell & (lab > 0)])
            keep_mask = np.isin(lab, touching)
            keep_mask[brain] = 0
            skull_clean = keep_mask.astype(np.uint8)
            artifacts = (bone & ~keep_mask).astype(np.uint8)

        nib.save(nib.Nifti1Image(skull_clean, pct_img.affine, pct_img.header), str(out_skull))
        nib.save(nib.Nifti1Image(artifacts, pct_img.affine, pct_img.header), str(out_artifact))
        print(f"[skull_clean_simple] kept={int(skull_clean.sum())}, removed={int(artifacts.sum())}, t_bone={t_bone}")

def ct_skull_clean_simple(
    ct_paths: Sequence[str],
    head_mask_paths: Sequence[str],
    brain_mask_paths: Sequence[str],
    out_original_skull_paths: Sequence[str],
    out_skull_paths: Sequence[str],
    out_artifact_paths: Sequence[str],
    t_bone: float = 150.0,
    vox_mm: float | None = None,
    brain_shell_mm: float = 2.0,
    neck_margin_mm: float = 2.0,
    connectivity: int = 18,
    overwrite: bool = False,
) -> None:
    """
    Threshold-only skull segmentation with artifact rejection using head and brain masks.

    Outputs:
      - original threshold bone mask
      - cleaned skull mask
      - removed artifact mask
    """
   
    n = len(ct_paths)
    if not (len(head_mask_paths) == len(brain_mask_paths) == len(out_original_skull_paths) == len(out_skull_paths) == len(out_artifact_paths) == n):
        raise ValueError("All input/output path lists must have the same length.")
  
    for i in tqdm(range(n), desc="Clean skull mask"):
        out_skull = Path(out_skull_paths[i])
        out_artifact = Path(out_artifact_paths[i])
        out_original = Path(out_original_skull_paths[i])
        ensure_dir(out_skull.parent); ensure_dir(out_artifact.parent); ensure_dir(out_original.parent)

        if out_skull.exists() and out_artifact.exists() and not overwrite:
            print(f"[skip] {out_skull}")
            continue

        check_existing([ct_paths[i], head_mask_paths[i], brain_mask_paths[i]], f"skull_clean input #{i}")
        ct_img = nib.load(ct_paths[i])
        ct = ct_img.get_fdata(dtype=np.float32)
        head = nib.load(head_mask_paths[i]).get_fdata() > 0
        brain = nib.load(brain_mask_paths[i]).get_fdata() > 0

        if not (ct.shape == head.shape == brain.shape):
            raise ValueError(f"Shape mismatch: ct {ct.shape}, head {head.shape}, brain {brain.shape}")

        this_vox_mm = vox_mm
        if this_vox_mm is None:
            A = ct_img.affine
            vx = np.sqrt((A[:3, :3] ** 2).sum(axis=0))
            this_vox_mm = float(np.min(vx)) if np.all(vx > 0) else 1.0

        bone = (ct >= t_bone) & head

        brain_coords = np.array(np.where(brain))
        if brain_coords.size > 0:
            # nibabel arrays are x,y,z; this assumes inferior-superior is axis 2.
            zmin_brain = int(brain_coords[2].min())
            neck_margin_vox = max(0, int(round(neck_margin_mm / this_vox_mm)))
            z_cut = max(0, zmin_brain - neck_margin_vox)
            bone[:, :, :z_cut] = 0

        nib.save(nib.Nifti1Image(bone.astype(np.uint8), ct_img.affine, ct_img.header), str(out_original))

        conn_map = {6: 1, 18: 2, 26: 3}
        se = generate_binary_structure(3, conn_map.get(connectivity, 2))
        shell_iters = max(1, int(round(brain_shell_mm / this_vox_mm)))
        brain_shell = binary_dilation(brain, structure=se, iterations=shell_iters) & head

        lab, num = label(bone, structure=se)
        if num == 0:
            skull_clean = np.zeros_like(bone, dtype=np.uint8)
            artifacts = np.zeros_like(bone, dtype=np.uint8)
        else:
            touching = np.unique(lab[brain_shell & (lab > 0)])
            keep_mask = np.isin(lab, touching)
            keep_mask[brain] = 0
            skull_clean = keep_mask.astype(np.uint8)
            artifacts = (bone & ~keep_mask).astype(np.uint8)

        nib.save(nib.Nifti1Image(skull_clean, ct_img.affine, ct_img.header), str(out_skull))
        nib.save(nib.Nifti1Image(artifacts, ct_img.affine, ct_img.header), str(out_artifact))
        print(f"[skull_clean_simple] kept={int(skull_clean.sum())}, removed={int(artifacts.sum())}, t_bone={t_bone}")


def apply_artifacts_to_qt(
    qt_dir: str | Path,
    artifacts_dir: str | Path,
    output_dir: str | Path,
    artifact_value: float = 30.0,
    qt_suffix: str = "_qt.nii.gz",
    artifact_suffix: str = "_qt_bone_artifact.nii.gz",
    subjects: Sequence[str] | None = None,
    overwrite: bool = False,
) -> None:
    """Set sCT voxels inside artifact mask to artifact_value."""
    qt_dir = Path(qt_dir)
    artifacts_dir = Path(artifacts_dir)
    output_dir = ensure_dir(output_dir)
    subjects = infer_subjects(qt_dir, qt_suffix, subjects)

    for sub in tqdm(subjects, desc="Apply artifact masks to sCT"):
        qt_path = qt_dir / f"{sub}{qt_suffix}"
        art_path = artifacts_dir / f"{sub}{artifact_suffix}"
        out_path = output_dir / f"{sub}{qt_suffix}"
        if out_path.exists() and not overwrite:
            print(f"[skip] {out_path}")
            continue
        check_existing([str(qt_path), str(art_path)], f"artifact input for {sub}")

        qt_img = nib.load(str(qt_path))
        qt = qt_img.get_fdata(dtype=np.float32)
        art = nib.load(str(art_path)).get_fdata() > 0
        if qt.shape != art.shape:
            raise ValueError(f"Shape mismatch for {sub}: sCT {qt.shape} vs artifacts {art.shape}")
        qt[art] = artifact_value
        nib.save(nib.Nifti1Image(qt, qt_img.affine, qt_img.header), str(out_path))


def run_external_bone_segmentation(input_dir: str | Path, output_dir: str | Path, subjects: Sequence[str], ext: str,t_bone:int = 100) -> None:
    """Wrapper around your existing segment_bone_mk.py function."""
    from segment_bone_mk import segment_bone_mk
    ensure_dir(output_dir)
    segment_bone_mk(str(input_dir), str(output_dir), list(subjects), ext=ext, t_bone=t_bone)


def run_artifact_cleanup_existing(
    pct_bone_dir: str | Path,
    pct_dir: str | Path,
    artifact_value: float = 30.0,
    connectivity: int = 26,
    artifact_bone_value: int = 0,
) -> None:
    """Wrapper around your existing bone_artifacts.build_artifacts_then_apply."""
    from bone_artifacts import build_artifacts_then_apply
    pct_bone_dir = Path(pct_bone_dir)
    pct_dir = Path(pct_dir)
    build_artifacts_then_apply(
        masks_input_dir=str(pct_bone_dir),
        bone_input_dir=str(pct_bone_dir),
        bonemk_output_dir=str(pct_bone_dir / "clean"),
        artifacts_output_dir=str(pct_bone_dir / "artifacts"),
        qt_dir=str(pct_dir),
        qt_output_dir=str(pct_dir / "clean"),
        artifact_value=artifact_value,
        connectivity=connectivity,
        artifact_bone_value=artifact_bone_value,
    )

def compute_ssim_psnr(
    ct_dir: str | Path,
    pct_dir: str | Path,
    mask_dir: str | Path,
    out_dir: str | Path,
    subjects: Sequence[str],
    ct_suffix: str = "_nonorm_ct.nii.gz",
    pct_suffix: str = "_qt.nii.gz",
    mask_suffix: str = "_mk.nii.gz",
    max_workers: Optional[int] = None,
) -> None:
    """Compute SSIM and PSNR for batches of CT/pCT pairs, optionally using masks."""
    from compute_ssim_psnr_batch import compute_ssim_psnr_batch
    out_dir = ensure_dir(out_dir)
    ct_name = '_' + ct_suffix
    pct_name = '_' + pct_suffix
    ct = path_list(ct_dir, subjects, ct_name)
    pct = path_list(pct_dir, subjects, pct_name)
    if mask_dir is not None:
        mask = path_list(mask_dir, subjects, mask_suffix)
        compute_ssim_psnr_batch(ct, pct, mask, csv_path=str(out_dir / "metrics_mask.csv"), max_workers=max_workers)
    else:
        mask = None
    # breakpoint()  # Debugging line; remove or comment out in production --- IGNORE ---
        compute_ssim_psnr_batch(ct, pct, mask, csv_path=str(out_dir / "metrics_mask.csv"), max_workers=max_workers)

def compute_dice(
    ct_bone_dir: str | Path,
    pct_bone_clean_dir: str | Path,
    subjects: Sequence[str],
    bone_suffix: str = "_bone_mk.nii.gz",
    max_workers: Optional[int] = None,
    out_dir: str | Path = None
) -> None:
    from Calculate_Dice import calculate_dice
    ct_bone = path_list(ct_bone_dir, subjects, bone_suffix)
    pct_bone = path_list(pct_bone_clean_dir, subjects, bone_suffix)
    calculate_dice(ct_bone, pct_bone, str(out_dir / "metrics_dice.csv"), max_workers=max_workers)

def compute_hd95(
    ct_bone_dir: str | Path,
    pct_bone_clean_dir: str | Path,
    out_dir: str | Path = None,
    spacing: Sequence[float] = (0.4, 0.4, 0.4),
) -> None:
    import seg_metrics.seg_metrics as sg
    out_dir = Path(out_dir)
    sg.write_metrics(labels=[1], gdth_path=str(ct_bone_dir), pred_path=str(pct_bone_clean_dir),
                     csv_file=str(out_dir / "metrics_hd95.csv"), spacing=tuple(spacing), metrics=["hd95"])

    
# def compute_metrics(
#     ct_dir: str | Path,
#     pct_dir: str | Path,
#     mask_dir: str | Path,
#     ct_bone_dir: str | Path,
#     pct_bone_clean_dir: str | Path,
#     subjects: Sequence[str],
#     out_dir: str | Path,
#     ct_suffix: str = "_nonorm_ct.nii.gz",
#     pct_suffix: str = "_qt.nii.gz",
#     mask_suffix: str = "_mk.nii.gz",
#     bone_suffix: str = "_bone_mk.nii.gz",
#     spacing: tuple[float, float, float] = (0.4, 0.4, 0.4),
#     max_workers: int = 8,
# ) -> None:
#     """Compute SSIM/PSNR, Dice, and HD95 using your existing project utilities."""
#     from compute_ssim_psnr_batch import compute_ssim_psnr_batch
#     from Calculate_Dice import calculate_dice
#     import seg_metrics.seg_metrics as sg

#     out_dir = ensure_dir(out_dir)
#     ct = path_list(ct_dir, subjects,'/', ct_suffix)
#     pct = path_list(pct_dir, subjects,'/', pct_suffix)
#     mask = path_list(mask_dir, subjects, mask_suffix)
#     ct_bone = path_list(ct_bone_dir, subjects, bone_suffix)
#     pct_bone = path_list(pct_bone_clean_dir, subjects, bone_suffix)
#     breakpoint()  # Debugging line; remove or comment out in production --- IGNORE ---
#     compute_ssim_psnr_batch(ct, pct, mask, csv_path=str(out_dir / "metrics_mask.csv"), max_workers=max_workers)
#     calculate_dice(ct_bone, pct_bone, str(out_dir / "metrics_dice.csv"), max_workers=max_workers)
#     sg.write_metrics(labels=[1], gdth_path=str(ct_bone_dir), pred_path=str(pct_bone_clean_dir),
#                      csv_file=str(out_dir / "metrics_hd95.csv"), spacing=spacing, metrics=["hd95"])
