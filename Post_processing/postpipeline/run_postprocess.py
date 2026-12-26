"""
Command-line post-processing pipeline for sCT/CT evaluation.

Example:
python run_postprocess.py \
  --pct-dir /path/to/prediction/10100 \
  --ct-dir /path/to/CT_nifti \
  --mask-dir /path/to/head_masks \
  --subjects-file subjects.txt \
  --steps segment_pct segment_ct artifact metrics
"""
from __future__ import annotations

import argparse
from pathlib import Path

from skull_postprocess_tools import (
    apply_artifacts_to_qt,  
    compute_ssim_psnr,
    compute_dice,
    compute_hd95,
    ct_skull_clean_simple,
    ensure_dir,
    infer_subjects,
    load_subjects,
    path_list,
    pct_skull_clean_simple,
    remove_background_with_mask,
    run_artifact_cleanup_existing,
    run_external_bone_segmentation,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="sCT post-processing pipeline")
    p.add_argument("--pct_dir", "--pct-dir", required=True, help="Directory containing predicted sCT files: <sub>_qt.nii.gz")
    p.add_argument("--ct_dir", "--ct-dir", help="Directory containing CT files: <sub>_nonorm_ct.nii.gz")
    p.add_argument("--mask_dir", "--mask-dir", help="Head/body mask directory: <sub>_mk.nii.gz")
    p.add_argument("--brain_mask_dir", "--brain-mask-dir", help="Brain mask directory: <sub>_brain.nii.gz; needed for skull_clean")
    p.add_argument("--subjects", nargs="*", help="Subject IDs. If omitted, infer from --pct_dir")
    p.add_argument("--subjects_file", "--subjects-file", help="Text file with one subject ID per line")
    p.add_argument("--out_dir", "--out-dir", help="Output/metrics directory. Default: --pct_dir")

    p.add_argument(
        "--steps",
        nargs="+",
        default=["segment_pct", "segment_ct", "artifact", "ssim_psnr", "dice", "hd95"],
        choices=[
            "remove_ct_bg",
            "segment_pct",
            "segment_ct",
            "artifact",
            "apply_simple_artifact",
            "ssim_psnr",
            "dice",
            "hd95",
            "pct_skull_clean",
            "ct_skull_clean"
        ],
        help="Pipeline steps to run, in order.",
    )

    p.add_argument("--pct_suffix", "--pct-suffix", default="qt.nii.gz")
    p.add_argument("--pct_skull_suffix", "--pct-skull-suffix", default="_qt.nii.gz")
    p.add_argument("--ct_suffix", "--ct-suffix", default="nonorm_ct.nii.gz")
    p.add_argument("--mask_suffix", "--mask-suffix", default="_mk.nii.gz")
    p.add_argument("--brain_mask_suffix", "--brain-mask-suffix", default="_brain.nii.gz")
    p.add_argument("--bone_suffix", "--bone-suffix", default="_bone_mk.nii.gz")
    p.add_argument("--artifact_value", "--artifact-value", type=float, default=30.0)
    p.add_argument("--t_bone", "--t-bone", type=float, default=150.0)
    p.add_argument("--vox_mm", "--vox-mm", type=float, default=None)
    p.add_argument("--brain_shell_mm", "--brain-shell-mm", type=float, default=2.0)
    p.add_argument("--neck-margin-mm", "--neck_margin_mm", type=float, default=2.0)
    p.add_argument("--connectivity", type=int, default=18, choices=[6, 18, 26])
    p.add_argument("--spacing", type=float, nargs=3, default=(0.4, 0.4, 0.4))
    p.add_argument("--max-workers", "--max_workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--use_skull_clean", "--use-skull-clean", action="store_true", help="Use skull_clean instead of original_bone for sCT and CT")
    return p


def main() -> None:
    args = build_parser().parse_args()
    pct_dir = Path(args.pct_dir)
    ct_dir = Path(args.ct_dir) if args.ct_dir else None
    mask_dir = Path(args.mask_dir) if args.mask_dir else None
    brain_mask_dir = Path(args.brain_mask_dir) if args.brain_mask_dir else None
    out_dir = ensure_dir(args.out_dir or args.pct_dir)

    subjects = args.subjects
    if not subjects and args.subjects_file:
        subjects = load_subjects(args.subjects_file)
    subjects = infer_subjects(pct_dir, args.pct_suffix, subjects)
    if not subjects:
        raise RuntimeError(f"No subjects found in {pct_dir} with suffix {args.pct_suffix}")
    print(f"Subjects ({len(subjects)}): {subjects}")

    # pct_bone_dir = pct_dir / "bone_mk"
    if args.use_skull_clean:
        pct_bone_dir = pct_dir / "skull_clean"
        ct_bone_dir = ct_dir / "skull_clean" if ct_dir else None
    else:
        pct_bone_dir = pct_dir / "original_bone"
        ct_bone_dir = ct_dir / "original_bone" if ct_dir else None

    for step in args.steps:
        print(f"\n=== Running step: {step} ===")

        if step == "remove_ct_bg":
            if ct_dir is None or mask_dir is None:
                raise ValueError("remove_ct_bg requires --ct-dir and --mask-dir")
            remove_background_with_mask(ct_dir, mask_dir, ct_dir / "clean", subjects,
                                        ct_suffix=args.ct_suffix, mask_suffix=args.mask_suffix,
                                        overwrite=args.overwrite)

        elif step == "segment_pct":
            run_external_bone_segmentation(pct_dir, pct_bone_dir, subjects, ext=args.pct_suffix, t_bone=args.t_bone)

        elif step == "segment_ct":
            if ct_dir is None:
                raise ValueError("segment_ct requires --ct-dir")
            run_external_bone_segmentation(ct_dir, ct_bone_dir, subjects, ext="nonorm_ct.nii.gz", t_bone=args.t_bone)

        elif step == "artifact":
            run_artifact_cleanup_existing(pct_bone_dir, pct_dir, artifact_value=args.artifact_value,
                                          connectivity=26, artifact_bone_value=0)

        elif step == "pct_skull_clean":
            if mask_dir is None or brain_mask_dir is None:
                raise ValueError("skull_clean requires --mask-dir and --brain-mask-dir")
            skull_dir = ensure_dir(pct_dir / "skull_clean")
            artifact_dir = ensure_dir(pct_dir / "artifact")
            original_dir = ensure_dir(pct_dir / "original_bone")

            pct_skull_clean_simple(
                pct_paths=path_list(pct_dir, subjects, args.pct_skull_suffix),
                head_mask_paths=path_list(mask_dir, subjects, args.mask_suffix),
                brain_mask_paths=path_list(brain_mask_dir, subjects, "_brain.nii.gz"),
                out_original_skull_paths=path_list(original_dir, subjects, "_bone_mk.nii.gz"),
                out_skull_paths=path_list(skull_dir, subjects, "_bone_mk.nii.gz"),
                out_artifact_paths=path_list(artifact_dir, subjects, "_qt_bone_artifact.nii.gz"),
                t_bone=args.t_bone,
                vox_mm=args.vox_mm,
                brain_shell_mm=args.brain_shell_mm,
                neck_margin_mm=args.neck_margin_mm,
                connectivity=args.connectivity,
                overwrite=args.overwrite,
            )
        elif step == "ct_skull_clean":
            if mask_dir is None or brain_mask_dir is None:
                raise ValueError("skull_clean requires --mask-dir and --brain-mask-dir")
            skull_dir = ensure_dir(ct_dir / "skull_clean")
            artifact_dir = ensure_dir(ct_dir / "artifact")
            original_dir = ensure_dir(ct_dir / "original_bone")

            ct_skull_clean_simple(
                ct_paths=path_list(ct_dir, subjects, "_nonorm_ct.nii.gz"),
                head_mask_paths=path_list(mask_dir, subjects, args.mask_suffix),
                brain_mask_paths=path_list(brain_mask_dir, subjects, "_brain.nii.gz"),
                out_original_skull_paths=path_list(original_dir, subjects, "_bone_mk.nii.gz"),
                out_skull_paths=path_list(skull_dir, subjects, "_bone_mk.nii.gz"),
                out_artifact_paths=path_list(artifact_dir, subjects, "_ct_bone_artifact.nii.gz"),
                t_bone=args.t_bone,
                vox_mm=args.vox_mm,
                brain_shell_mm=args.brain_shell_mm,
                neck_margin_mm=args.neck_margin_mm,
                connectivity=args.connectivity,
                overwrite=args.overwrite,
            )

        elif step == "apply_simple_artifact":
            apply_artifacts_to_qt(pct_dir, pct_dir / "artifact", pct_dir / "clean",
                                  artifact_value=args.artifact_value,
                                  qt_suffix=args.pct_suffix,
                                  subjects=subjects,
                                  overwrite=args.overwrite)

        elif step == "ssim_psnr":
            # if ct_dir is None or mask_dir is None or ct_bone_dir is None:
                # raise ValueError("metrics requires --ct-dir and --mask-dir")
            compute_ssim_psnr(
                ct_dir=args.ct_dir,
                pct_dir=args.pct_dir,
                mask_dir=args.mask_dir,
                out_dir=out_dir,
                subjects=subjects,
                ct_suffix=args.ct_suffix,
                pct_suffix=args.pct_suffix,
                
            )
        elif step == "dice":
            if ct_dir is None or mask_dir is None or ct_bone_dir is None:
                raise ValueError("metrics requires --ct-dir and --mask-dir")
            compute_dice(
                ct_bone_dir=ct_bone_dir,
                pct_bone_clean_dir = pct_bone_dir,
                subjects=subjects,
                out_dir=out_dir,
            )
        elif step == "hd95":
            if ct_dir is None or mask_dir is None or ct_bone_dir is None:
                raise ValueError("metrics requires --ct-dir and --mask-dir")
            compute_hd95(
                ct_bone_dir=ct_bone_dir,
                pct_bone_clean_dir = pct_bone_dir,
                out_dir=out_dir,
                spacing=args.spacing,
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
