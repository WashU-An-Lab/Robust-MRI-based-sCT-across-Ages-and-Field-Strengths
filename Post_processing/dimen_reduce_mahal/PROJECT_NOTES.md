# dimen_reduce_mahal — project notes (BlackBone)

`README.md` in this folder is the original README of the upstream repository
(https://github.com/mckellwoodland/dimen_reduce_mahal, Woodland et al., MELBA 2024:
Mahalanobis / k-NN distance on dimension-reduced U-Net bottleneck features for
out-of-distribution detection). This file describes how the repository is used in the
BlackBone project and which files were added.

## What it is used for here
Out-of-distribution (OOD) detection for the sCT models: given encoder features
(embeddings) of training, in-distribution test and out-of-distribution test subjects
(e.g. 1.5T / infant data for a model trained on older 3T subjects), compute the
Mahalanobis distance (MD) of each test case to the training distribution and report
AUROC, AUPRC and FPR95. The MD values are later related to age and disease in
`../Post_processing/postpipeline/MD_log_age_disease.py`.

## Files added or changed for this project (in `OOD/`)

| File | What it does |
|---|---|
| `MD.py` | Project version of `calc_md.py`. Takes `--train_pth`, `--test_pth` (OOD) and `--test_in_pth` (ID), optional PCA (`--reduce_pca --num_comp N`) and/or average pooling (`--dim 3D --kernel_size --stride`), Ledoit-Wolf shrinkage covariance; writes `ID_*.csv` / `OD_*.csv` distance files to `--save`. |
| `Run_calc_md.py` | Launcher for `MD.py` with the ModelC_Coord_1.5T / `OOD_15C/Fold1` paths. Edit the paths and options there. |
| `Final_MD_metrics.py` | Collects `ID*.csv` / `OD*.csv` from `Fold1..3`, concatenates ID scores, averages OD scores per case across folds, drops the top percentile, and computes AUROC / AUPRC / FPR95 per method; optional ROC curves. |
| `Run_Final_MD_metrics.py` | Launcher for `Final_MD_metrics.py` (`--ood-root .../OOD_15C --selection latest --group-by method --percentile 0.95`). |
| `PCA.py` | Experiment: PCA + MD directly on masked, cropped, resized (128³) MRI volumes instead of network features (ModelBB folds vs ModelC2 1.5T Young). Runs the loop at import; hard-coded paths. Also has an unused `from joblib.parallel import method` import. |
| `utils.py` | Upstream helpers, extended with `plot_roc_pr` and `detect_prefixes`. |

Typical run:

```bash
cd dimen_reduce_mahal/OOD
python Run_calc_md.py            # per fold, writes ID_/OD_ distance CSVs
python Run_Final_MD_metrics.py   # aggregate over folds -> metrics + ROC curves
```

## Upstream files (unchanged, not used directly)
- `OOD/calc_md.py`, `calc_knn.py`, `calc_msp.py`, `calc_ensemble.py`: original paper scripts.
- `utils/preprocess_AMOS.py`, `preprocess_CHAOS.py`, `preprocess_Duke.py`: liver dataset preprocessing.
- `logs/`: the authors' 112 k-NN hyperparameter-search logs (see `logs/README.md`).
- `figures/graph_abstract.png`, `Dockerfile`, `.dockerignore`, `LICENSE`, `requirements.txt`.
- `SMIT/`: empty git submodule folder (the submodule was never checked out).
- `OOD/__pycache__/`: Python bytecode cache.

## Dependencies
numpy, pandas, scipy, scikit-learn, umap-learn, torch, nibabel, matplotlib
(`calc_md.py` also imports monai).
