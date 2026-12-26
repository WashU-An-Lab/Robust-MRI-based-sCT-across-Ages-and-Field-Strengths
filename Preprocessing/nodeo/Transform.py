
import numpy as np
from Loss import *
from NeuralODE import *
from Utils import *
from Network import BrainNet
import itk
import SimpleITK as sitk
from resample_img import resample_img
import torch

def Transform(subject):
    device = "cuda:0"
    df = np.load('/path/to/%s_R1_df.npy'%subject)  # Input your own path for deformation field .npy file
    df = torch.from_numpy(df).float().to(device)
    moving_original = sitk.ReadImage('/path/to/%s_dlrecon_r1_45.nii.gz'%subject)  # Input your own path for moving NIfTI image
    moving_original = sitk.GetArrayFromImage(moving_original)
    if isinstance(moving_original, torch.Tensor):
            moving = moving_original.to(device).float()
    else:
        moving = torch.from_numpy(moving_original).to(device).float()
    print(moving.size())
    if len(moving.size()) == 3:
        moving = moving.unsqueeze(0).unsqueeze(0)
    imshape = moving_original.shape
    ST = SpatialTransformer(imshape).to('cuda:0')
    warped_moving_original = ST(moving, df, return_phi=True)
    warped_moving_original = warped_moving_original[0].squeeze(0).squeeze(0)
    warped_moving_original = warped_moving_original.cpu().detach().numpy()
    itk_warped_moving_original = sitk.GetImageFromArray(warped_moving_original)
    print(itk_warped_moving_original.GetSize())
    fixed_original = sitk.ReadImage('/path/to/%s_ct_45.nii.gz'%subject)  # Input your own path for fixed NIfTI image
    itk_warped_moving_original.CopyInformation(fixed_original)

    sitk.WriteImage(itk_warped_moving_original, '/path/to/%s_dlrecon_r1_45_reg.nii.gz'%subject)  # Input your own path for moving NIfTI image

Transform('03')