
# Imports
import argparse

from numpy.random import seed
# import monai
import time
import umap
import utils
import datetime
import numpy as np
import pandas as pd
import os
from scipy import linalg, stats
from sklearn import decomposition, manifold, preprocessing
from torch import nn
from sklearn.covariance import LedoitWolf
parser = argparse.ArgumentParser()

parser._action_groups.pop()

required = parser.add_argument_group('Required Arguments')
required.add_argument('-tr', '--train_pth', type=str, required=True, help='Path to folder containing training embeddings.')
required.add_argument('-te', '--test_pth', type=str, required=True, help='Path to folder containing testing embeddings.')
# required.add_argument('-p', '--per_seg_pth', type=str, required=True, help='Path to CSV files with segmentation performance results.')

optional = parser.add_argument_group('Optional Arguments')
optional.add_argument('-ra', '--reduce_avgpool', action='store_true', default=False, help='Whether to perform average pooling reduction before calculating the Mahalanobis distance.\
                                                                        Defaults to not performing average pooling reduction.')
optional.add_argument('-rp', '--reduce_pca', action='store_true', default=False, help='Whether to perform PCA reduction before calculating the Mahalanobis distance.\
                                                                        Defaults to not performing PCA reduction.')
optional.add_argument('-cm', '--correlation_metric', type=str, default=None, help='Name of column in csv file pointed to by correlation_path that contains the variable to calculate the coefficient on.\
                                                                                   Defaults to None')
optional.add_argument('-cp', '--correlation_pth', type=str, default=None, help='A path to a csv file to calculate the Pearson correlation coefficient with. \
                                                                                Filenames must be under file_col parameter.\
                                                                                Defaults to None.')
optional.add_argument('-d', '--dim', type=str, default=None, help='2- or 3-dimensional average pooling reduction [2D][3D].\
                                                                   If all average pooling params are not given, a hyperparameter search will be performed.\
                                                                   Defaults to None.')
optional.add_argument('-e', '--embed_type', type=str, default='torch', help='Whether the embeddings were saved as Torch embeddings in .pt files [torch] or as NumPy embeddings in .npy files [numpy]. \
                                                                             Defaults to torch.')
optional.add_argument('-fc', '--file_col', type=str, default='filename', help='Name of the column in the segmentation performance CSV file that contains the filenames.\
                                                                              Defaults to filename.')
optional.add_argument('-k', '--kernel_size', type=int, default=None, help='Kernel size for average pooling reduction.\
                                                                   If all average pooling params are not given, a hyperparameter search will be performed.\
                                                                        Defaults to None.')
optional.add_argument('-nc', '--name_col', type=str, default='DICE_Score', help='Name of the column in the segmentation performance CSV file that contains the dice scores.\
                                                                                Defaults to DICE_Score.')
optional.add_argument('-n', '--num_comp', type=int, default=None, help='Number of components to use with dimensionality-reduction technique.\
                                                                        If not given, a hyperparameter search will be performed.\
                                                                        Defaults to None.')
optional.add_argument('-o', '--out_file', type=str, default=None, help='txt filename to write output to.')
optional.add_argument('-sa', '--save', type=str, default=None, help="Path to save the distances to.\
                                                                     If None is given, the distances won't be saved.\
                                                                     Defaults to None.") 
optional.add_argument('-sl', '--sliding_window', type=str, default=None, help='Whether to reduce the sliding window dimension with average pooling [avg] or max pooling [max]. \
                                                                              Defaults to no reduction [None].')
optional.add_argument('-st', '--stride', type=int, default=None, help='Stride for average pooling reduction.\
                                                                   If all average pooling params are not given, a hyperparameter search will be performed.\
                                                                    Defaults to None.')
optional.add_argument('-t', '--thres', type=float, default=None, help='Dice similarity coefficient threshold to determine which images are out-of-distribution. \
                                                                       Defaults to None (median value will be chosen). \
                                                                       A value of None will result in a median threshold.')
optional.add_argument('-u', '--unaccept_pth', type=str, default=None, help='Path to folder containing embeddings of the clinically unnaceptable images.\
                                                                            Defaults to not being evaluated.')
optional.add_argument('-inD', '--test_in_pth', type=str, default=None, help='Path to folder containing in-distribution testing embeddings.\
                                                                            Defaults to None (not evaluated).')
args = parser.parse_args()

class AvgPool(nn.Module):
    def __init__(self, kernel_size, stride, dim):
        super(AvgPool, self).__init__()
        if dim == "2D":
            self.avgpool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        elif dim == "3D":
            self.avgpool = nn.AvgPool3d(kernel_size=kernel_size, stride=stride)
    def forward(self, x):
        x = self.avgpool(x)
        return x
def reduce_avgpool(dataframe, kernel_size, stride, dim):
    """
   Perform average pooling on embedding to reduce dimensionality.
    Inputs:
        dataframe (array): Embeddings to be pooled.
        kernel_size (int): Size of the pooling kernel
        stride (int): Stride of the pooling kernel
        dim (str): either '2D' or '3D' for dimensionality of the embedding
    Returns:
        train_avgpool (array): training embeddings with dimensionality reduced by PCA
        ID_avgpool (array): in-distribution test embeddings with dimensionality reduced by PCA
        OOD_avgpool (array): OOD test embeddings with dimensionality reduced by PCA
    """
    model = AvgPool(kernel_size, stride, dim)
    # convert tensor to numpy array and flatten

    # return np.array([model(x).detach().cpu().numpy().flatten() for x in dataframe])
    return np.array(np.squeeze([model(x).detach().cpu().numpy() for x in dataframe]))


    
def get_stats(embed):
    """
    Calculate the mean and the inverse of the covariance matrix in preparation for the Mahalanobis distance calculation.
    Input:
        embed (array): Embeddings to fit the Gaussian distribution to.
    Output:
        mean (ndarray): Mean of the distribution.
        inv_cov (ndarray): Inverse of the covariance matrix of the distribution.
    """
    mean = np.mean(embed, axis=0)
    # np.cov returns a scalar for one feature; inversion requires a 1x1 matrix.
    cov = np.atleast_2d(np.cov(embed.T))
    inv_cov = linalg.inv(cov)
    return mean, inv_cov
def reduce_pca(train, frame, num_comp):
    """
    Reduce the dimensionality of the embeddings with Principal Component Analysis (PCA).
    Inputs:
        train (array): Training embeddings.
        dataframes (list): List of embedding datasets (i.e. in-distribution, out-of-distribution, etc.)
        num_comp (int): The number of components for PCA.
    Outputs:
        train (array): Reduced training embeddings.
        dataframes (list): List of reduced embeddings datasets.
    """
    scale = preprocessing.StandardScaler()
    train = scale.fit_transform(train)
    dataframes = scale.transform(frame) 

    pca = decomposition.PCA()
    pca.fit(train)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    k95 = np.argmax(cum_var >= 0.95) + 1
    print(f"Number of components to reach 95% variance: {k95}")
    print(pca.explained_variance_ratio_[:5])
    print(cum_var[:5])
    # dataframes = [scale.transform(frame) for frame in dataframes]
    pca = decomposition.PCA(n_components=num_comp)
    train = pca.fit_transform(train)
    # dataframes = [pca.transform(frame) for frame in dataframes]
    dataframes = pca.transform(dataframes)
    return train, dataframes

def get_shrink_mahal_dist(x_train, x_test):
    lw = LedoitWolf().fit(x_train)
    mu = lw.location_
    cov = lw.covariance_

    diff = x_test-mu
    d2 = np.sum(diff * np.linalg.solve(cov, diff.T).T)
    return d2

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
def eval_avgpool(
        ID,
        ID_f, 
        OOD, 
        OOD_f, 
        train, 
        dim, 
        kernel_size, 
        stride):
    """
    Evaluate the Mahalanobis distance for UMAP with a specified number of components.

    Inputs:
        ID (list): ID embeddings.
        ID_f (list): ID filenames.
        OOD (list): OOD embeddings.
        OOD_f (list): OOD filenames.
        train (list): Training embeddings.
        dim (str): 2D or 3D.
        kernel_size (int): 2, 3, or 4.
        stride (int): 2, or 1.
    """


    AUROCs, AUPRCs, FPR90s = [], [], []
    numOODs = []

   
    ##===================== Reduce dimensionality with average pooling ====================##
    if args.reduce_avgpool:
        train_reduce = reduce_avgpool(train, kernel_size, stride, dim)
        ID_reduce = reduce_avgpool(ID, kernel_size, stride, dim)
        OOD_reduce = reduce_avgpool(OOD, kernel_size, stride, dim)
    else:
        train_reduce = train.detach().cpu().numpy()
        ID_reduce = ID.detach().cpu().numpy()
        OOD_reduce = OOD.detach().cpu().numpy()
    ##======================================================================================

    ##===================== Reduce dimensionality with PCA ================================##
    # train_pca_concat = []
    if args.reduce_pca:
        train_img, ID_img = reduce_pca(train_reduce, ID_reduce, num_comp=args.num_comp)
        train_img, OOD_img = reduce_pca(train_reduce, OOD_reduce, num_comp=args.num_comp)
    else:
        train_img = train_reduce
        ID_img = ID_reduce
        OOD_img = OOD_reduce
  
    mean, inv_cov = get_stats(train_img)
    D_sq_OOD_list = []
    D_sq_ID_list = []
    for i in range(OOD_img.shape[0]):
       
        D_sq_OOD = mahal_dist(OOD_img[i], mean, inv_cov)
        D_sq_OOD_list.append(D_sq_OOD)
    for i in range(ID_img.shape[0]):

        D_sq_ID = mahal_dist(ID_img[i], mean, inv_cov)
        D_sq_ID_list.append(D_sq_ID)
   
    ##======================================================================================
    df_out = pd.DataFrame({'ID': OOD_f, 'MD': D_sq_OOD_list})
    df_in = pd.DataFrame({'ID': ID_f, 'MD': D_sq_ID_list})
    thres90 = df_out['MD'].quantile(q=0.10)
    df_test = pd.concat([df_in,df_out])
    numOODs.append(len(df_test[df_test['MD'] > thres90]))

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    output_path_OD = os.path.join(args.save, f"OD_avgpool_dim{dim}_kernel{kernel_size}_stride{stride}_pca_{train_img.shape[1]}_{timestamp}.csv")
    if args.save:
        df_out.to_csv(output_path_OD, index=False)
        df_in.to_csv(os.path.join(args.save, f"ID_avgpool_dim{dim}_kernel{kernel_size}_stride{stride}_pca_{train_img.shape[1]}_{timestamp}.csv"), index=False)
    return df_out,df_in


if __name__=="__main__":

    train, train_f = utils.combine_embeddings(args.train_pth)
    OOD, OOD_f = utils.combine_embeddings(args.test_pth)
    ID, ID_f = utils.combine_embeddings(args.test_in_pth)
    

   
    if args.dim and args.kernel_size and args.stride:
        # eval_avgpool(ID, ID_f, OOD, OOD_f, train, args.dim, args.kernel_size, args.stride)
            eval_avgpool(ID, ID_f, OOD, OOD_f, train, args.dim, args.kernel_size, args.stride)


