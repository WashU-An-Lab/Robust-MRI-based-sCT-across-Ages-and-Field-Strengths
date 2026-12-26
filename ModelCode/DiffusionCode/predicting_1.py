import PIL
import time
import torch
import torchvision
import torch.nn.functional as F
from einops import rearrange
from torch import nn
import torch.nn.init as init
from torch.utils.data import Dataset, DataLoader
import glob
import scipy.io
import os, argparse
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import numpy as np
from random import randint
import random
import time
import re
from tqdm import tqdm
import itertools

from monai.inferers import SlidingWindowInferer
import nibabel as nib

from timm.models.layers import DropPath
from einops import rearrange
from scipy import ndimage
from skimage import io
from skimage import transform
from natsort import natsorted
from skimage.transform import rotate, AffineTransform
from timm.models.layers import DropPath, to_3tuple, trunc_normal_
from monai.transforms import (
    AsDiscrete,
    #AddChanneld,
    Compose,
    CropForegroundd,
    LoadImaged,
    Orientationd,
    RandFlipd,
    RandCropByPosNegLabeld,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    RandRotate90d,
    ToTensord,
    RandAffined,
    RandCropByLabelClassesd,
    SpatialPadd,
    RandAdjustContrastd,
    RandShiftIntensityd,
    ScaleIntensityd,
    NormalizeIntensityd,
    RandScaleIntensityd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    ScaleIntensityRangePercentilesd,
    Resized,
    Transposed,
    RandSpatialCropd,
    RandSpatialCropSamplesd,
    ResizeWithPadOrCropd
)
from monai.transforms import (CastToTyped,
                              Compose, CropForegroundd, EnsureChannelFirstd, LoadImaged,
                              NormalizeIntensity, RandCropByPosNegLabeld,
                              RandFlipd, RandGaussianNoised,
                              RandGaussianSmoothd, RandScaleIntensityd,
                              RandZoomd, SpatialCrop, SpatialPadd, EnsureTyped)
from monai.transforms.compose import MapTransform
from monai.config import print_config
from monai.metrics import DiceMetric
from skimage.transform import resize
import scipy.io
import matplotlib.pyplot as plt

import numpy as np

import torch
from torch import nn, einsum
import torch.nn.functional as F

import copy
from diffusion.Create_diffusion import *
from diffusion.resampler import *

###############################################################################################

parser = argparse.ArgumentParser(description="Diffusion Conversion")

parser.add_argument("--gpu_id",                type=int, default=0,      help="which gpu to use")
parser.add_argument("--batch_size",            type=int, default=10,     help="training batch size")

########################################################################################

parser.add_argument("--patch_x",    type=int, default=64,      help="patch size x")
parser.add_argument("--patch_y",    type=int, default=64,      help="patch size y")
parser.add_argument("--patch_z",    type=int, default=64,      help="patch size z")

parser.add_argument("--step_x",     type=int, default=16,      help="sample step size x")
parser.add_argument("--step_y",     type=int, default=16,      help="sample step size y")
parser.add_argument("--step_z",     type=int, default=16,      help="sample step size z")

parser.add_argument("--using_c2",   type=int, default=0,       help="using c2")
parser.add_argument("--using_pr",   type=int, default=0,       help="using pr")
parser.add_argument("--labels_path",   default="/tmp",       help="using pr")
########################################################################################

parser.add_argument("--image_path",         default="/tmp",    type=str, help="image path")
parser.add_argument("--output_path",        default="/tmp",    type=str, help="output path")
parser.add_argument("--masks_path",        default="/tmp",    type=str, help="output path")

parser.add_argument("--log_path",   default="",        type=str, help="starting from a pre-trained model")
parser.add_argument("--start",   default="",        type=str, help="starting from a pre-trained model")
parser.add_argument("--end",   default="",        type=str, help="starting from a pre-trained model")
parser.add_argument("--inter",   default="",        type=str, help="starting from a pre-trained model")


opt = parser.parse_args()

class CustomDataset(Dataset):
    def __init__(self,all_path, train_flag = True):
        self.all_path = all_path
        self.train_flag = train_flag
        file_dict = {}
        for f in glob.glob(self.all_path + "*_r1.nii.gz"):
            sid = os.path.basename(f).replace("_r1.nii.gz", "")
            file_dict[sid] = f

        mask_dict = {}
        for f in glob.glob(self.all_path + "*_mk.nii.gz"):
            sid = os.path.basename(f).replace("_mk.nii.gz", "")
            mask_dict[sid] = f
        
        # label_dict = {}
        # for f in glob.glob(self.all_path + "*_ct.nii.gz"):
        #     sid = os.path.basename(f).replace("_ct.nii.gz", "")
        #     label_dict[sid] = f
        
        # common_sids = set(file_dict.keys()) & set(mask_dict.keys()) & set(label_dict.keys())
        common_sids = natsorted(
            set(file_dict.keys()) & set(mask_dict.keys()))

        file_list = [file_dict[sid] for sid in common_sids]
        mask_list = [mask_dict[sid] for sid in common_sids]
        # label_list = [label_dict[sid] for sid in common_sids]
        # file_list = natsorted(glob.glob(self.all_path + "*_r1.nii.gz"), key=lambda y: y.lower())   
        # mask_list = natsorted(glob.glob(self.all_path + "*_mk.nii.gz"), key=lambda y: y.lower())  
        # # x_list = natsorted(glob.glob(self.all_path + "*_x.nii.gz"), key=lambda y: y.lower())  
        # # y_list = natsorted(glob.glob(self.all_path + "*_y.nii.gz"), key=lambda y: y.lower())  
        # # z_list = natsorted(glob.glob(self.all_path + "*_z.nii.gz"), key=lambda y: y.lower())    
        # label_list = natsorted(glob.glob(self.all_path + "*_ct.nii.gz"), key=lambda y: y.lower())
        self.data = []
        self.x = []
        self.y = []
        self.z = []
        self.mask = []
        # self.label = []

        print(file_list)

        for img_path in file_list:
            class_name = img_path.split("/")[-1]
            self.data.append([img_path, class_name])

        for img_path in mask_list:
            class_name = img_path.split("/")[-1]
            self.mask.append([img_path, class_name])

        # for img_path in x_list:
        #     class_name = img_path.split("/")[-1]
        #     self.x.append([img_path, class_name])

        # for img_path in y_list:
        #     class_name = img_path.split("/")[-1]
        #     self.y.append([img_path, class_name])

        # for img_path in z_list:
        #     class_name = img_path.split("/")[-1]
        #     self.z.append([img_path, class_name])

        # for label_path in label_list:
        #         class_name = label_path.split("/")[-1]
        #         self.label.append([label_path, class_name])

        self.transforms = Compose(
                [
                    LoadImaged(keys=["image","mask"],reader='nibabelreader'),
                    EnsureChannelFirstd(keys=["image","mask"]),
                    ToTensord(keys=["image","mask"]),
                ]
            )
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):

        img_path, class_name = self.data[idx]
        mask_path, class_name = self.mask[idx]
        # x_path, class_name = self.x[idx]
        # y_path, class_name = self.y[idx]
        # z_path, class_name = self.z[idx]
        # label_path, class_name = self.label[idx]

        # print(f'img {img_path}, label {label_path}')

        #print(f'{img_path}')
        cao = {"image":img_path, "mask":mask_path}
        transformed_data_dict = self.transforms(cao)

        img=transformed_data_dict['image']
        # label=transformed_data_dict['label']
        mask=transformed_data_dict['mask']
        # x=transformed_data_dict['x']
        # y=transformed_data_dict['y']
        # z=transformed_data_dict['z']
        
        # return img,label, mask, img_path
        return img, mask, img_path

def diffusion_sampling(condition, model):
    sampled_images = diffusion.p_sample_loop(model,(condition.shape[0], 1,
                                                    condition.shape[2], condition.shape[3],condition.shape[4]),
                                                    condition = condition,clip_denoised=True)
    return sampled_images

####################################################################################### 
def calculate_patch_bounds(patch_size):
    if patch_size%2==1:
        ss = (patch_size-1)//2      
        es = (patch_size-1)//2+1
    else:
        ss = patch_size//2-1      
        es = patch_size//2+1

    return ss, es

####################################################################################### 

def get_patch_boundaries(i, patch_size, dim):

    m_low, m_up = calculate_patch_bounds(patch_size)

    lower_original = i-m_low
    upper_original = i+m_up

    lower_patch = 0
    upper_patch =patch_size	
	
    if lower_original<0:
        lower_patch=lower_patch-lower_original
        lower_original=lower_original-lower_original

    if upper_original>dim:
        upper_patch=upper_patch-(upper_original-dim)
        upper_original=upper_original-(upper_original-dim)
	
    return lower_patch, upper_patch, lower_original, upper_original

###########################################################################
def determine_patch_range(lx, ly, lz, dimx, dimy, dimz, patch_x, patch_y, patch_z):

    nums = len(lx)

    ixl_patch = []
    iyl_patch = []
    izl_patch = []

    ixu_patch = []
    iyu_patch = []
    izu_patch = []
    
    ixl_orig = []
    iyl_orig = []
    izl_orig = []

    ixu_orig = []
    iyu_orig = []
    izu_orig = []

    ############################################################################################################
    for i in range(0, nums):

        ###############################
        ixl_patch_tmp=0
        ixu_patch_tmp=dimx

        iyl_patch_tmp=0
        iyu_patch_tmp=dimy

        izl_patch_tmp=0
        izu_patch_tmp=dimz

        ixl_orig_tmp=0
        ixu_orig_tmp=dimx

        iyl_orig_tmp=0
        iyu_orig_tmp=dimy

        izl_orig_tmp=0
        izu_orig_tmp=dimz

        ###############################
        if patch_x != dimx:
            ixl_patch_tmp, ixu_patch_tmp, ixl_orig_tmp, ixu_orig_tmp = get_patch_boundaries(lx[i], patch_x, dimx)

        if patch_y != dimy:
            iyl_patch_tmp, iyu_patch_tmp, iyl_orig_tmp, iyu_orig_tmp = get_patch_boundaries(ly[i], patch_y, dimy)

        if patch_z != dimz:
            izl_patch_tmp, izu_patch_tmp, izl_orig_tmp, izu_orig_tmp = get_patch_boundaries(lz[i], patch_z, dimz)

        ixl_patch.append(ixl_patch_tmp)
        iyl_patch.append(iyl_patch_tmp)
        izl_patch.append(izl_patch_tmp)

        ixu_patch.append(ixu_patch_tmp)
        iyu_patch.append(iyu_patch_tmp)
        izu_patch.append(izu_patch_tmp)

        ixl_orig.append(ixl_orig_tmp)
        iyl_orig.append(iyl_orig_tmp)
        izl_orig.append(izl_orig_tmp)

        ixu_orig.append(ixu_orig_tmp)
        iyu_orig.append(iyu_orig_tmp)
        izu_orig.append(izu_orig_tmp)

    return ixl_patch, ixu_patch, iyl_patch, iyu_patch, izl_patch, izu_patch, ixl_orig, ixu_orig, iyl_orig, iyu_orig, izl_orig, izu_orig

##############################################################################################
BATCH_SIZE_TRAIN = opt.batch_size
patch_size = (opt.patch_x, opt.patch_y, opt.patch_z)
spacing = (opt.step_x, opt.step_y, opt.step_z)
patch_num = opt.batch_size
input_number_channels = 1

diffusion_steps=1000
learn_sigma=True
timestep_respacing=[50]

# Don't toch these parameters, they are irrelant to the image synthesis
sigma_small=False
class_cond=False
noise_schedule='linear'
use_kl=False
predict_xstart=True
rescale_timesteps=True
rescale_learned_sigmas=True
use_checkpoint=False

diffusion = create_gaussian_diffusion(
    steps=diffusion_steps,
    learn_sigma=learn_sigma,
    sigma_small=sigma_small,
    noise_schedule=noise_schedule,
    use_kl=use_kl,
    predict_xstart=predict_xstart,
    rescale_timesteps=rescale_timesteps,
    rescale_learned_sigmas=rescale_learned_sigmas,
    timestep_respacing=timestep_respacing,
)
schedule_sampler = UniformSampler(diffusion)

if opt.gpu_id<0:
    device = torch.device("cpu")
else:
    cuda_num='cuda:%d'%(opt.gpu_id)
    #os.environ['CUDA_VISIBLE_DEVICES'] = str(opt.gpu_id)
    #device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(cuda_num)
print("device:", device)

###############################################################################################
num_channels=64
attention_resolutions="32,16,8"
channel_mult = (1, 2, 3, 4)
num_heads=[4,4,8,16]
window_size = [[4,4,4],[4,4,4],[4,4,2],[4,4,2]]
num_res_blocks = [2,2,2,2]
sample_kernel=([2,2,2],[2,2,1],[2,2,1],[2,2,1]),

attention_ds = []
for res in attention_resolutions.split(","):
    attention_ds.append(int(res))

class_cond = False
use_scale_shift_norm=True
resblock_updown = False
dropout = 0


from network.Diffusion_model_transformer import *

img_num = 12
overlap = 0.1
inferer = SlidingWindowInferer(patch_size, img_num, overlap=overlap, mode ='constant')

testing_set = CustomDataset(opt.image_path)
params = {'num_workers':4, 'pin_memory': True, 'persistent_workers':True, 'prefetch_factor':2}
test_loader = torch.utils.data.DataLoader(testing_set, **params)

if not os.path.exists(opt.output_path):
    os.makedirs(opt.output_path) 


all_log = []
for i in os.listdir(opt.log_path):
    if ".pt" in i:
        all_log.append(int(i[:-3]))
all_log.sort()

selected_log = []

for i in range(int(opt.start), int(opt.end)+1, int(opt.inter)):
    #if i in all_log:
    selected_log.append([opt.log_path + str(i)+".pt", opt.output_path + "/" + str(i) + "/"])
    if not os.path.exists(opt.output_path + "/" + str(i) + "/"):
        os.makedirs(opt.output_path + "/" + str(i) + "/") 

for log, out_base_path in selected_log:
    A_to_B_model = SwinVITModel(
              image_size=patch_size,
              in_channels=input_number_channels+1,
              model_channels=num_channels,
              out_channels=2,
              dims=3,
              sample_kernel = sample_kernel,
              num_res_blocks=num_res_blocks,
              attention_resolutions=tuple(attention_ds),
              dropout=dropout,
              channel_mult=channel_mult,
              num_classes=None,
              use_checkpoint=False,
              use_fp16=False,
              num_heads=num_heads,
              window_size = window_size,
              num_head_channels=64,
              num_heads_upsample=-1,
              use_scale_shift_norm=use_scale_shift_norm,
              resblock_updown=resblock_updown,
              use_new_attention_order=False,
          )

    print("log: ", log)

    checkpoint = torch.load(log, map_location=device)
    A_to_B_model.load_state_dict(checkpoint, strict=False)
    A_to_B_model.to(device)
    A_to_B_model.eval()

    pytorch_total_params = sum(p.numel() for p in A_to_B_model.parameters())
    print('parameter number is '+str(pytorch_total_params))
    torch.backends.cudnn.benchmark = True

    start_time = time.time() 
    for inx, (img, mk, file_c1) in enumerate(test_loader):

        file_c1="".join(file_c1)
        print(file_c1)

        file_out = file_c1

        p, f = os.path.split(file_out)
        file_out = out_base_path + f
        print(f'file_ou {file_out}')

        if os.path.exists(file_out):
            print('f{file_out} exists')
            continue

        c1_img = nib.load(file_c1)

        img=np.squeeze(img)
        # x=np.squeeze(x)
        # y=np.squeeze(y)
        # z=np.squeeze(z)
        # label=np.squeeze(label)
        mk=np.squeeze(mk)

        [dimx, dimy, dimz] = img.shape
        print(f'dims {dimx, dimy, dimz}')

        lx = []
        ly = []
        lz = []

        for i in range(0, dimx, opt.step_x):
            for j in range(0, dimy, opt.step_y):
                for k in range(0, dimz, opt.step_z):
                    if abs(mk[i, j, k])<1e-6:
                        continue

                    lx.append(i)
                    ly.append(j)
                    lz.append(k)

        num_total = len(lx)
        num_batches = math.ceil(num_total/opt.batch_size)

        print('num_total %d num_batches %d'%(num_total, num_batches))

        ixl_patch, ixu_patch, iyl_patch, iyu_patch, izl_patch, izu_patch, ixl_orig, ixu_orig, iyl_orig, iyu_orig, izl_orig, izu_orig = determine_patch_range(lx, ly, lz, dimx, dimy, dimz, opt.patch_x, opt.patch_y, opt.patch_z)

        ####################################################
        nmnp = np.zeros([dimx, dimy, dimz])
        sgnp = np.zeros([dimx, dimy, dimz])

        mkone = np.ones([opt.patch_x, opt.patch_y, opt.patch_z])

        ####################################################
        c = time.time()
        for i in tqdm(range(num_batches), desc="Processing Batches"):

            # Displays Time
            #current_time = c.strftime('%H:%M:%S')
            #print('%d/%d time %s '%(i, num_batches, current_time))

            #print(time.ctime())

            indexs = i*opt.batch_size            
            indexe = (i+1)*opt.batch_size

            if indexs >= num_total:
                continue;

            if indexe > num_total:
                indexe = num_total

            nums_tmp = indexe-indexs

            img_input = np.zeros([nums_tmp, 1, opt.patch_x, opt.patch_y, opt.patch_z])
            mask = np.zeros([nums_tmp, opt.patch_x, opt.patch_y, opt.patch_z])
            prev = np.zeros([nums_tmp, opt.patch_x, opt.patch_y, opt.patch_z])

            for j in range(indexs, indexe):
                img_input[j-indexs, 0, ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]] = img[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]]
            # x_input[j-indexs, 0, ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]] = x[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]]
            # y_input[j-indexs, 0, ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]] = y[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]]
            # z_input[j-indexs, 0, ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]] = z[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]]
	    
                mask[j-indexs, ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]] = mk[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]]

            condition = img_input#np.concatenate((img_input, x_input, y_input, z_input), axis=1)
        # if inx==0:
        #     print(condition.shape)
            condition = torch.from_numpy(condition).to(torch.float)
            condition = condition.to(device)	

            with torch.cuda.amp.autocast():
                sampled_img = diffusion_sampling(condition, A_to_B_model)

            sampled_img = sampled_img.cpu().numpy()

            for j in range(indexs, indexe):
                sampled_tmp = np.squeeze(sampled_img[j-indexs,:,:,:])
                mask_tmp = np.squeeze(mask[j-indexs,:,:,:])

                cond = mask_tmp>0.5

                sampled_val = np.extract(cond, sampled_tmp)

                sampled_tmp[np.where(mask_tmp<0.5)]=0

                sgnp[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]] += sampled_tmp[ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]]
                nmnp[ixl_orig[j]:ixu_orig[j], iyl_orig[j]:iyu_orig[j], izl_orig[j]:izu_orig[j]] +=    mask_tmp[ixl_patch[j]:ixu_patch[j], iyl_patch[j]:iyu_patch[j], izl_patch[j]:izu_patch[j]]

    ####################################################
        print('Execution time:', '{:5.2f}'.format(time.time() - start_time), 'seconds')

        sgnp = np.divide(sgnp, (nmnp+1e-10))

        n = nib.Nifti1Image(sgnp, c1_img.affine, c1_img.header)

        #n = nib.Nifti1Image(sgnp, np.eye(4))
        #n.header=c1_img.header
        nib.save(n, file_out)


