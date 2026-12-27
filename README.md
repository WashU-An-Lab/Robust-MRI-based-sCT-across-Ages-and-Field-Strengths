# Official code for Robust MRI-Based High-Resolution Synthetic CT Across Ages and Field Strengths Using Coordinate Convolution and Out-of-Distribution-Aware Transfer Learning
#  https://doi.org/10.1002/mrm.70701Digital Object Identifier (DOI)

Code for preprocessing, model training/inference, and post-processing/evaluation for 3D BlackBone MRI-to-pseudo-CT (pCT/sCT) synthesis.

## Repository Structure

```text
.
├── Preprocessing/
│   ├── py_preproc/          # DICOM conversion, CT/MR preprocessing, masking, and resampling
│   ├── elastix/             # Elastix-based affine/B-spline registration and coordinate transforms
│   └── nodeo/               # Neural ODE (NODEO) deformable image registration
├── ModelCode/
│   ├── CC-code/             # 3D U-Net / reconstruction-based MRI-to-CT synthesis scripts
│   ├── DiffusionCode/       # Diffusion model training and inference scripts
│   └── Pix2Pix/             # 3D Pix2Pix training, validation, and testing scripts & YAML configs
└── Post_processing/
    ├── postpipeline/        # Batch evaluation (Dice, HD95, SSIM/PSNR, skull cleaning, MI plots)
    ├── dimen_reduce_mahal/  # Out-of-distribution (OOD) detection via dimensionality reduction & Mahalanobis distance
    └── ...                  # Additional visualization, metric, and artifact-handling scripts
```

## Setup & Usage

1. **Replace placeholder paths**: All local/cluster paths have been replaced with `/path/to/...` placeholders accompanied by `# Input your own path for ...` comments. Update these paths in the scripts, shell runners (`.sh`), and config files (`.yaml`) to match your environment before running.
2. **Environment**: Most scripts use Python with PyTorch, NumPy, SimpleITK / ITK, NiBabel, pandas, and matplotlib. See individual subfolder `README.md` or `requirements.txt` files for module-specific details:
   - [Preprocessing/py_preproc/README.md](Preprocessing/py_preproc/README.md)
   - [Preprocessing/elastix/README.md](Preprocessing/elastix/README.md)
   - [Preprocessing/nodeo/README.md](Preprocessing/nodeo/README.md)
   - [Post_processing/postpipeline/POSTPROCESS_README.md](Post_processing/postpipeline/POSTPROCESS_README.md)
   - [Post_processing/dimen_reduce_mahal/README.md](Post_processing/dimen_reduce_mahal/README.md)

## Workflow Overview

1. **Preprocessing**: Convert and preprocess paired CT/MRI volumes (`Preprocessing/py_preproc`), then perform image registration (`Preprocessing/elastix` or `Preprocessing/nodeo`).
2. **Training & Inference**: Run the desired model under `ModelCode/` (`CC-code`, `DiffusionCode`, or `Pix2Pix`) after updating the input, output, and checkpoint paths.
3. **Post-processing & Evaluation**: Clean predicted CT volumes, compute quantitative metrics (Dice, HD95, SSIM/PSNR, MI), generate plots, and run OOD analysis under `Post_processing/`.

## Notes

- Data files, trained model weights, and spreadsheets are not included in this repository.
