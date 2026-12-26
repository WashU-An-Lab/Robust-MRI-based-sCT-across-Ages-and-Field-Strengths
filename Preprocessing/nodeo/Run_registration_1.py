from Loss import *
from NeuralODE import *
from Utils import *
from Network import BrainNet
import argparse
import itk
import SimpleITK as sitk
from load_names import load_names
from nodeo import registration
import torch
from multiprocessing import Pool
import os
import time
from matplotlib import pyplot as plt
from inv_bone_ct import inv_bone_ct
import numpy as np

# ===================== Configurable paths & parameters =====================
MOVING_FOLDER = '/path/to/moving_images'  # Input your own path for moving images directory
FIXED_FOLDER = '/path/to/fixed_images'  # Input your own path for fixed images directory
OUTPUT_FOLDER = '/path/to/output_dir'  # Input your own path for output directory

MOVING_SUFFIX = 'r1_45.nii.gz'
FIXED_SUFFIX = 'ct_45.nii.gz'
OUTPUT_SUFFIX = 'r1_45_reg.nii.gz'
DF_SUFFIX = 'R1_df.npy'
DEVICE = 'cuda:1'

# sb = ['03','007','137','095','47','119','150','167']
# sb = ['03','007','07','37','38','050','070','082','083','84','085','094','027','042','160','167']
# sb = ['03','137','47','119']
# sb = ['09','29','63','73','81','89','013','027','030','040','041','057','095','103','104','110','118','129','130','132','150','155','156','159','160','167','170','172','175','179','187','190']
SUBJECTS = ['84']
# ===========================================================================


def Run_registration(subject,
                     moving_folder=MOVING_FOLDER,
                     fixed_folder=FIXED_FOLDER,
                     output_folder=OUTPUT_FOLDER,
                     moving_suffix=MOVING_SUFFIX,
                     fixed_suffix=FIXED_SUFFIX,
                     output_suffix=OUTPUT_SUFFIX,
                     df_suffix=DF_SUFFIX,
                     device=DEVICE):
    start_time = time.time()
    os.makedirs(output_folder, exist_ok=True)

    moving_img_name = os.path.join(moving_folder, f'{subject}_{moving_suffix}')
    if not os.path.exists(moving_img_name):
        with open(os.path.join(output_folder, 'missingMRI.txt'), 'a') as f:
            f.write(f'{subject}\n')
        print(f'no MRI data {moving_img_name} \n')
        return

    moving_sitk = sitk.ReadImage(moving_img_name)
    # get orientation and resolution
    print(moving_sitk.GetDirection())
    print(moving_sitk.GetSpacing())
    moving_img = sitk.GetArrayFromImage(moving_sitk)

    fixed_img_name = os.path.join(fixed_folder, f'{subject}_{fixed_suffix}')
    print(fixed_img_name)
    if not os.path.exists(fixed_img_name):
        with open(os.path.join(output_folder, 'missingCT.txt'), 'a') as f:
            f.write(f'{subject}\n')
        print(f'no CT data {fixed_img_name} \n')
        return

    fixed_sitk = sitk.ReadImage(fixed_img_name)
    print(fixed_sitk.GetDirection())
    print(fixed_sitk.GetSpacing())
    fixed_img = sitk.GetArrayFromImage(fixed_sitk)

    outreg_name = os.path.join(output_folder, f'{subject}_{output_suffix}')
    if os.path.exists(outreg_name):
        print(f'images {subject} are already registered \n')
        return

    df, df_with_grid, warped_moving = registration(device, moving_img, fixed_img)

    warped_moving = warped_moving.cpu().detach().numpy()
    df = df.cpu().detach().numpy()

    # save df to npy file
    np.save(os.path.join(output_folder, f'{subject}_{df_suffix}'), df)

    warped_moving_img = sitk.GetImageFromArray(warped_moving)
    warped_moving_img.SetDirection(fixed_sitk.GetDirection())
    warped_moving_img.SetOrigin(fixed_sitk.GetOrigin())
    warped_moving_img.SetSpacing(fixed_sitk.GetSpacing())

    sitk.WriteImage(warped_moving_img, outreg_name)
    print(f'Completed {subject}\n')
    end_time = time.time()
    print(f'Time elapsed: {end_time - start_time}')
    return


def parse_args():
    p = argparse.ArgumentParser(description='Run NODEO registration')
    p.add_argument('--moving-folder', default=MOVING_FOLDER, help='Folder containing moving MR images')
    p.add_argument('--fixed-folder', default=FIXED_FOLDER, help='Folder containing fixed CT images')
    p.add_argument('--output-folder', default=OUTPUT_FOLDER, help='Folder to save registered images and df')
    p.add_argument('--moving-suffix', default=MOVING_SUFFIX, help='Moving filename suffix after <subject>_')
    p.add_argument('--fixed-suffix', default=FIXED_SUFFIX, help='Fixed filename suffix after <subject>_')
    p.add_argument('--output-suffix', default=OUTPUT_SUFFIX, help='Output filename suffix after <subject>_')
    p.add_argument('--df-suffix', default=DF_SUFFIX, help='Deformation field suffix after <subject>_')
    p.add_argument('--device', default=DEVICE, help='Torch device (e.g. cuda:0, cuda:1)')
    p.add_argument('--subjects', nargs='+', default=None, help='Subject IDs to register')
    p.add_argument('--subject-file', default=None, help='Text file with one subject ID per line')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.subjects is not None:
        sb = args.subjects
    elif args.subject_file is not None:
        sb = load_names(args.subject_file)
    else:
        sb = SUBJECTS

    for i in sb:
        Run_registration(
            i,
            moving_folder=args.moving_folder,
            fixed_folder=args.fixed_folder,
            output_folder=args.output_folder,
            moving_suffix=args.moving_suffix,
            fixed_suffix=args.fixed_suffix,
            output_suffix=args.output_suffix,
            df_suffix=args.df_suffix,
            device=args.device,
        )


