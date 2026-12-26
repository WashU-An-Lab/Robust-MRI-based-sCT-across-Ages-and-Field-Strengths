"""
Functions used for the OOD detection evaluation.
"""
# Imports
import os
import torch
import tqdm

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import metrics

# Functions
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


def plot_roc_pr(
    in_dist,
    out_dist,
    save_dir=None,
    filename_prefix="roc_pr",
    show_plot=True,
    separate_files=False,
):
    """
    Plot ROC and PR curves from in-distribution and OOD scores.

    Inputs:
        in_dist (pd.Series or array-like): Scores for in-distribution samples.
        out_dist (pd.Series or array-like): Scores for out-of-distribution samples.
        save_dir (str or None): Optional folder to save the figure.
        filename_prefix (str): Prefix used when writing the figure to disk.
        show_plot (bool): Whether to display the plot window.
        separate_files (bool): Save ROC and PR as separate files when True.
    """
    truth = np.concatenate([
        np.zeros(len(in_dist), dtype=int),
        np.ones(len(out_dist), dtype=int)
    ])
    pred = pd.concat([pd.Series(in_dist), pd.Series(out_dist)], ignore_index=True)
    denom = pred.max() - pred.min()
    if denom == 0:
        pred = np.zeros_like(pred, dtype=float)
    else:
        pred = (pred - pred.min()) / denom

    fpr, tpr, _ = metrics.roc_curve(truth, pred)
    precision, recall, _ = metrics.precision_recall_curve(truth, pred)
    auroc = metrics.auc(fpr, tpr)
    auprc = metrics.average_precision_score(truth, pred)

    if separate_files:
        fig_roc, ax_roc = plt.subplots(1, 1, figsize=(6, 5))
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"AUROC = {auroc:.2f}")
        ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax_roc.set_title("ROC Curve")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right")
        ax_roc.grid(True, alpha=0.3)
        fig_roc.tight_layout()

        fig_pr, ax_pr = plt.subplots(1, 1, figsize=(6, 5))
        ax_pr.plot(recall, precision, linewidth=2, label=f"AUPRC = {auprc:.3f}")
        ax_pr.set_title("Precision-Recall Curve")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(loc="lower left")
        ax_pr.grid(True, alpha=0.3)
        fig_pr.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            roc_path = os.path.join(save_dir, f"{filename_prefix}_roc.png")
            pr_path = os.path.join(save_dir, f"{filename_prefix}_pr.png")
            fig_roc.savefig(roc_path, dpi=200, bbox_inches="tight")
            fig_pr.savefig(pr_path, dpi=200, bbox_inches="tight")

        if show_plot:
            plt.show()
        plt.close(fig_roc)
        plt.close(fig_pr)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].plot(fpr, tpr, linewidth=2, label=f"AUROC = {auroc:.2f}")
        axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
        axes[0].set_title("ROC Curve")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(recall, precision, linewidth=2, label=f"AUPRC = {auprc:.3f}")
        axes[1].set_title("Precision-Recall Curve")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(loc="lower left")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, f"{filename_prefix}.png")
            fig.savefig(out_path, dpi=200, bbox_inches="tight")

        if show_plot:
            plt.show()
        plt.close(fig)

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

def image_level_embed(feat):
    """
    feat: [num_patches, batch, C, H, W, D]
    returns: [batch, C, H, W, D]
    """
   
    # feat = feat.permute(1, 0, 2, 3, 4, 5)
    # global average pool spatial dims: [B, P, C]
    feat_new = feat.reshape(-1, feat.shape[2], feat.shape[3], feat.shape[4], feat.shape[5]) # (N_patch*Batch, C, H, W, D)
    feat_new = feat_new.reshape(feat_new.shape[0], -1) #N_patch*Batch, F*H*W*D)
    feat_mean = feat_new.mean(axis = 0)
    feat_std = feat_new.std(axis = 0)
    # average across patches: [ C]
    # img_embed = feat.mean(dim=(0,1)).squeeze()
    img_embed = torch.cat((feat_mean, feat_std), axis=0) # (F*H*W*D*2)

    return img_embed

def combine_embeddings(folder):
    """
    Combine multiple embeddings into one array. This is used for the sliding window dimension reduction.
    """
    files = os.listdir(folder)
    
    prefix = detect_prefixes(folder, sep='_')
    embeds_all = []
    embeds_all_stack = []
    for count in prefix:
        embeds = []
        for file in files:
            if file.split('_')[0] == count and file.endswith('.pt'):
                embed = torch.load(os.path.join(folder, file))
                embeds.append(embed) # (NPatch, feature, H,W,D)
        
        embeds_stack = image_level_embed(torch.stack(embeds, dim=0)) # (C)
        embeds_all.append(embeds_stack)
    embeds_all_stack= torch.stack(embeds_all) #(N,C)
    # embeds_all_stack = torch.cat(embeds_all_stack,dim=0)
    # embeds_all_stack = torch.stack(embeds_all, dim=0) # (N, NPatch, feature, H, W,D)

    return embeds_all_stack,prefix


def read_embeddings(folder, embed_type, is_numpy, sliding_window):
    """
    Read in bottleneck features.

    Inputs:
        path (str): Path to the folder that has the encodings.
                    PyTorch encodings must be saved as .pt files.
                    NumPy encodings must be saved as .npy files.
        embed_type (str): Whether it is a torch or numpy embedding.
        is_numpy (bool): Whether to return the embedding as a NumPy array.
                         Required for PCA, t-SNE, and UMAP.
        sliding_window (str): Whether to reduce the sliding window dimension with average pooling (avg) or max pooling (max).
                              Neither of these values will result in no reduction.
    Returns:
        (array): all encodings
    """
    embeds = []
    filenames = []
    for pt_file in tqdm.tqdm(os.listdir(folder)):
        pt_path = os.path.join(folder, pt_file)
        if embed_type == "torch":
            encoding = torch.load(pt_path).squeeze()
        elif embed_type == "numpy":
            encoding = np.load(pt_path)
        if sliding_window == "avg":
            encoding = np.mean(encoding, axis=0)
        elif sliding_window == "max":
            encoding = np.max(encoding, axis=0)
        if is_numpy:
            embeds.append(encoding.flatten())
        else:
            if embed_type == "torch":
                embeds.append(encoding)
            else:
                embeds.append(torch.from_numpy(encoding))
        filenames.append(pt_file)
    if is_numpy:
        return np.stack(embeds, axis=0), filenames
    else:
        return torch.stack(embeds, axis=0), filenames
