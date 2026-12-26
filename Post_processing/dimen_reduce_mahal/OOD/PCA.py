import os

from scipy import linalg
from sklearn import utils
from joblib.parallel import method
import numpy as np
import torch
from scipy.ndimage import zoom
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import nibabel as nib
import utils
import pandas as pd
from sklearn import metrics

def load_nifti(path):
    """
    Load a NIfTI file and return the image array as float32.
    """
    nii = nib.load(path)
    arr = nii.get_fdata()
    return arr

def apply_mask_and_crop(vol, mask, margin=5):
    """
    Apply a binary head mask and crop to the mask bounding box.

    Args:
        vol:  3D MRI volume, shape (H, W, D)
        mask: 3D binary mask, same shape as vol
        margin: number of voxels to pad around the mask box

    Returns:
        cropped masked volume
    """

    mask = mask > 0

    if mask.sum() == 0:
        raise ValueError("Mask is empty.")

    # Zero out background
    vol_masked = vol * mask

    coords = np.array(np.where(mask))
    mins = np.maximum(coords.min(axis=1) - margin, 0)
    maxs = np.minimum(coords.max(axis=1) + margin + 1, vol.shape)

    cropped = vol_masked[
        mins[0]:maxs[0],
        mins[1]:maxs[1],
        mins[2]:maxs[2]
    ]

    return cropped

def resize_volume(vol, out_shape=(64, 64, 64), order=1):
    """
    Resize 3D volume to out_shape.
    """
    factors = [o / i for o, i in zip(out_shape, vol.shape)]
    vol_resized = zoom(vol, zoom=factors, order=order)
    return vol_resized.astype(np.float32)

def build_subject_matrix_from_nifti(
    image_paths,
    mask_paths,
    out_shape=(64, 64, 64),
    margin=5
):
    """
    Build subject-level PCA matrix from NIfTI MRI volumes and head masks.

    Args:
        image_paths: list of MRI .nii or .nii.gz files
        mask_paths:  list of corresponding mask files
        out_shape:   target downsampled shape
        norm:        normalization method
        margin:      padding around mask crop

    Returns:
        X: (N, F)
        processed_vols: (N, *out_shape)
    """
    if len(image_paths) != len(mask_paths):
        raise ValueError("image_paths and mask_paths must have the same length.")

    processed = []

    for img_path, mask_path in zip(image_paths, mask_paths):
        vol = load_nifti(img_path)
        mask = load_nifti(mask_path)
        vol = apply_mask_and_crop(vol, mask, margin=margin)
        vol = resize_volume(vol, out_shape=out_shape, order=1)

        processed.append(vol)

    processed = np.stack(processed, axis=0)   # (N, H', W', D')
    X = processed.reshape(processed.shape[0], -1)  # (N, F)

    return X, processed

# def run_pca_all(X, n_components=10):
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
#     X_pca = pca.fit_transform(X_scaled)

#     return X_pca, pca, scaler

def run_pca_train_test(X_train, X_test, n_components=10):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    return X_train_pca, X_test_pca, pca, scaler

def plot_pca_2d(X_pca, labels, title="PCA of MRI volumes"):
    labels = np.array(labels)
    unique_labels = np.unique(labels)

    plt.figure(figsize=(7, 6))
    for lab in unique_labels:
        idx = labels == lab
        plt.scatter(X_pca[idx, 0], X_pca[idx, 1], label=lab, alpha=0.8)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def get_stats(embed):
    """
    Calculate the mean and the inverse of the covariance matrix in preparation for the Mahalanobis distance calculation.
    Input:
        embed (array): Embeddings to fit the Gaussian distribution to.
    Output:
        mean (ndarray): Mean of the distribution.
        inv_cov (ndarray): Inverse of the covariance matrix of the distribution.
    """
    mean = np.mean(embed,axis=0, keepdims=True).squeeze()
    cov = np.cov(embed.T)
    inv_cov = linalg.inv(cov)
    return mean, inv_cov

def mahal_dist(x, mean, inv_cov):
    """
    Calculate the Mahalanobis distance between point x and a distribution
    with mean mean and covariance cov.
    Inputs:
        x (ndarray): new point
        mean (ndarray): mean of the distribution
        cov (ndarray): inverse of the covariance matrix for the distribution
    Returns:
        (float): Mahalanobis distance
    """
    diff = x - mean
    d_squared = np.matmul(np.matmul(diff, inv_cov), diff.T)
    return np.sqrt(np.abs(d_squared))


def get_fpr(in_dist, out_dist, percent):
    """
    Calculate the false positive rate at a give true positive rate.
    Inputs:
        in_dist (pd series): Pandas Series with OOD scores for the in-distribution data.
        out_dist (pd series): Pandas Series with OOD scores for the out-of-distribution data.
        percent (float): True positive rate.
    Returns:
        fpr (float): False positive rate.
    """
    q = out_dist.quantile(q=(1-percent))
    tp = sum(out_dist >= q)
    fp = sum(in_dist >= q)
    tn = sum(in_dist < q)
    fn = sum(out_dist < q)
    fpr = fp / (fp + tn)
    return fpr

def evaluate(in_dist, out_dist):
    """
    Calculate the AUROC and AUPR for given Mahalanobis distances.
    Inputs:
      in_dist (pd series): Pandas series with OOD scores for the in-distribution data.
      out_dist (pd series): Pandas series with OOD scores for the out-of-distribution data.
    Returns:
        auroc (float): Area under the receiver operating characteristic curve.
        aupr (float): Area under the precision-recall curve.
    """
    # Create the ground truth. 0 ~ ID. 1 ~ OOD.
    truth = [0]*len(in_dist) + [1]*len(out_dist)
    # Combine the distances.
    pred = pd.concat([in_dist, out_dist])
    # Normalize the data between 0 and 1.
    pred = (pred - pred.min())/(pred.max()-pred.min())
    # Calculate the fprs and tprs.
    fpr, tpr, thresholds = metrics.roc_curve(truth, pred)
    # Calculate the AUROC.
    auroc = metrics.auc(fpr, tpr)
    # Calculate the AUPR.
    auprc = metrics.average_precision_score(truth, pred)
    # Calculate FPR90.
    fpr90 = get_fpr(in_dist, out_dist, 0.95)
    return round(auroc,2), round(auprc,2), round(fpr90,2)

def detect_prefixes(folder, sep='_'):
    """
    Detect likely filename prefixes in `folder` by splitting basenames on `sep`.

    Returns a list of (prefix, count) sorted by count desc. If no files found,
    returns an empty list.
    """
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    names = [f for f in os.listdir(folder) if f.endswith('.pt') or f.endswith('.npy') or f.endswith('.nii.gz')]
    counts = []
    for n in names:
        token = n.split(sep)[0]
        counts.append(token)
    counts = list(set(counts))
    # Filter by min_count and sort

    return counts
# def __main__():
# fold 1:
train_direc_f1 = "/path/to/training_data"  # Input your own path for training data directory

train_direc_f3 = "/path/to/training_data"  # Input your own path for training data directory
# fold 2:
train_direc_f2 = "/path/to/training_data"  # Input your own path for training data directory
test_direc_f2 = "/path/to/test_data"  # Input your own path for test data directory
test_direc_f3 = "/path/to/test_data"  # Input your own path for test data directory
test_direc_f1 = "/path/to/test_data"  # Input your own path for test data directory


# OD_test_direc_15T = "/path/to/ood_test_data"  # Input your own path for OOD test data directory
# subject = os.listdir(OD_test_direc_15T)
# OD_test_direc_15T_mk = "/path/to/ood_test_data"  # Input your own path for OOD test data directory

train_direc = [train_direc_f1,train_direc_f2,train_direc_f3]
ID_test_dirac = [test_direc_f1,test_direc_f2,test_direc_f3]
OD_test_direc = "/path/to/ood_test_data"  # Input your own path for OOD test data directory

for tr in range(1, len(train_direc)-1):
    prefix = detect_prefixes(train_direc[tr], sep='_')
    prefix_test = detect_prefixes(ID_test_dirac[tr],sep='_')
    prefix_OD_test = detect_prefixes(OD_test_direc,sep='_')
    # prefix_OD_15test = detect_prefixes(OD_test_direc_15T,sep='_')
    # form a list
    train_data = [os.path.join(train_direc[tr], f'{pre}_r1.nii.gz') for pre in prefix ]
    mask_data = [os.path.join(train_direc[tr], f'{pre}_mk.nii.gz') for pre in prefix ]
    older_test_img_paths = [os.path.join(ID_test_dirac[tr], f'{pre}_r1.nii.gz') for pre in prefix_test]
    older_test_mask_paths = [os.path.join(ID_test_dirac[tr], f'{pre}_mk.nii.gz') for pre in prefix_test]
    OD_test_img_path = [os.path.join(OD_test_direc,f'{pre}_r1.nii.gz') for pre in prefix_OD_test]
    OD_test_mask_paths = [os.path.join(OD_test_direc,f'{pre}_mk.nii.gz') for pre in prefix_OD_test]
    # OD_test_img_15_path = [os.path.join(OD_test_direc_15T,f'{pre}_r1.nii.gz') for pre in prefix_OD_15test]
    # OD_test_mask_15_path = [os.path.join(OD_test_direc_15T_mk,f'{pre}_mk.nii.gz') for pre in prefix_OD_15test]

    X_all, vols_all = build_subject_matrix_from_nifti(
        image_paths=train_data,
        mask_paths=mask_data,
        out_shape=(128, 128, 128),
        margin=5
        )

    X_older_test, _ = build_subject_matrix_from_nifti(
        image_paths=older_test_img_paths,
        mask_paths=older_test_mask_paths,
        out_shape=(128, 128, 128),
        margin=5
    )

    X_infant, _ = build_subject_matrix_from_nifti(
        image_paths=OD_test_img_path,
        mask_paths=OD_test_mask_paths,
        out_shape=(128, 128, 128),
        margin=5
    )

    # X_older_15, _ = build_subject_matrix_from_nifti(
    #     image_paths=OD_test_img_15_path,
    #     mask_paths=OD_test_mask_15_path,
    #     out_shape=(128, 128, 128),
    #     margin=5
    # )

    X_train_pca, X_test_pca, pca, scaler = run_pca_train_test(
        X_all,
        X_older_test,
        n_components=6
    )
    X_train_pca, X_test_pca_infant, pca,scaler = run_pca_train_test(
        X_all,
        X_infant,
        n_components=6
    )

    # X_train_pca, X_test_pca_15, pca,scaler = run_pca_train_test(
    #     X_all,
    #     X_older_15,
    #     n_components=6
    # )

    mean, inv_cov = get_stats(X_train_pca)
    D_sq_OOD_list = []
    D_sq_ID_list = []
    # D_sq_OOD_15_list=[]
    for i in range(X_test_pca.shape[0]):
        # D_sq_OOD = get_shrink_mahal_dist(train_images, OOD_images[i])
        D_sq_ID = mahal_dist(X_test_pca[i], mean, inv_cov)
        D_sq_ID_list.append(D_sq_ID)
    for i in range(X_test_pca_infant.shape[0]):
        # D_sq_ID = get_shrink_mahal_dist(train_images, ID_images[i])
        D_sq_OD = mahal_dist(X_test_pca_infant[i], mean, inv_cov)
        D_sq_OOD_list.append(D_sq_OD)
    # for i in range(X_test_pca_15.shape[0]):
    #     # D_sq_ID = get_shrink_mahal_dist(train_images, ID_images[i])
    #     D_sq_OD_15 = mahal_dist(X_test_pca_15[i], mean, inv_cov)
    #     D_sq_OOD_15_list.append(D_sq_OD_15)


    df_out = pd.DataFrame({'MD': D_sq_OOD_list})
    df_in = pd.DataFrame({'MD': D_sq_ID_list})
    # df_15 = pd.DataFrame({'MD': D_sq_OOD_15_list})

    thres90 = df_out['MD'].quantile(q=0.05)
    auroc, auprc, fpr90 = evaluate(df_in['MD'], df_out['MD'])

    MD_results = pd.DataFrame({'AUROC': [auroc],
                               
                                'AUPRC': [auprc],
                               
                                'FPR90': [fpr90],
                            
                                })
   
    # auroc_15, auprc_15,fpr9015 = evaluate(df_in['MD'], df_15['MD'])
    # MD_results_15 = pd.DataFrame({'AUROC': [auroc_15],
                            
    #                         'AUPRC': [auprc_15],
                            
    #                         'FPR90': [fpr9015],
                        
    #                         })
    MD_results.to_csv(os.path.join(OD_test_direc,f'MD_{tr}.csv'),index=False)
    df_out.to_csv(os.path.join(OD_test_direc,f'dfOut_{tr}.csv'),index=False)
    df_in.to_csv(os.path.join(OD_test_direc,f'dfIn_{tr}.csv'),index=False)
    # MD_results_15.to_csv(os.path.join(OD_test_direc_15T,f'MD_{tr}.csv'),index=False)
    # df_15.to_csv(os.path.join(OD_test_direc_15T,f'df_{tr}.csv'),index=False)
#### 3T and 1.5T


## load csv files
df_out = pd.read_csv(os.path.join(OD_test_direc_15T,'All_across_fold.csv'))
df_in = [os.path.join(OD_test_direc,f'dfIn_{tr}.csv') for tr in range(0,3)]
DF = []
for i in range(0,3):
    df = pd.read_csv(df_in[i])
    df_1 = df['MD']
    DF.append(df_1)
DF_array = np.array(DF).flatten()
DF_arrayDF = pd.DataFrame({'MD':DF_array})
DF_arrayDF.drop()

thres99_ID = DF_arrayDF['MD'].quantile(q=0.99)
condition_to_keep_ID = DF_arrayDF['MD'] < thres99_ID
DF_arrayDF = DF_arrayDF[condition_to_keep_ID]

thres99_OD = df_out['MD'].quantile(q=0.99)
condition_to_keep_OD = df_out['MD'] < thres99_OD
df_out = df_out[condition_to_keep_OD]

auroc, auprc, fpr90 = evaluate(DF_arrayDF['MD'], df_out['MD'])


from sklearn.metrics import roc_curve, auc
scores = np.concatenate([DF_arrayDF['MD'], df_out['MD']])
labels = np.concatenate([
    np.zeros(len(DF_arrayDF['MD'])),
    np.ones(len(df_out['MD']))
])
fpr, tpr, thresholds = roc_curve(labels, scores)
roc_auc = auc(fpr, tpr)
import matplotlib.pyplot as plt

plt.figure(figsize=(6,6))

plt.plot(fpr, tpr, label=f'AUROC = {roc_auc:.3f}')
plt.plot([0,1], [0,1], 'k--')  # random baseline

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.grid(True)

plt.show()