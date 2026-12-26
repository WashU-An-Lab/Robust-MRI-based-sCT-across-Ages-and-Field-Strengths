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
import itertools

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
                              Compose, CropForegroundd, EnsureChannelFirstd, LoadImaged,RandAffined,
                              NormalizeIntensity, RandCropByPosNegLabeld,
                              RandFlipd, RandGaussianNoised,
                              RandGaussianSmoothd, RandScaleIntensityd,
                              RandZoomd, SpatialCrop, SpatialPadd, EnsureTyped, RandCropByPosNegLabeld, Orientationd, RandBiasFieldd,RandAdjustContrastd
)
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
parser.add_argument("--num_iterations",        type=int, default=100000, help="number of iterations to train for")
parser.add_argument("--show_loss_every",       type=int, default=1000,   help="number of iterations to show train loss")
parser.add_argument("--save_model_every",      type=int, default=1000,   help="number of iterations to save the model")
parser.add_argument("--decay_lr_every",        type=int, default=50000,  help="Sets the learning rate to the initial LR decayed by momentum every n iterations, Default: n=50000")
parser.add_argument("--which_net",             type=int, default=1,      help="which network to use: 1. unet3d, 2. SwinUNet")

########################################################################################

parser.add_argument("--patch_x",    type=int, default=64,      help="patch size x")
parser.add_argument("--patch_y",    type=int, default=64,      help="patch size y")
parser.add_argument("--patch_z",    type=int, default=64,      help="patch size z")

parser.add_argument("--step_x",     type=int, default=16,      help="sample step size x")
parser.add_argument("--step_y",     type=int, default=16,      help="sample step size y")
parser.add_argument("--step_z",     type=int, default=16,      help="sample step size z")

########################################################################################

parser.add_argument("--lr",     type=float, default=1e-4, help="Learning Rate. Default=1e-4")
parser.add_argument("--lr_max", type=float, default=1e-3, help="Learning Rate. Default=1e-3")
parser.add_argument("--lr_min", type=float, default=1e-5, help="Learning Rate. Default=1e-5")
parser.add_argument("--lr_decay_coeff",     type=float, default=0.5, help="Learning Rate decay by half")
parser.add_argument("--model_path",         default="/tmp/t_", type=str, help="prefix of the to-be-saved model name")
parser.add_argument("--train_image_path",         default="/tmp",    type=str, help="training image path")
parser.add_argument("--val_image_path",         default="/tmp",    type=str, help="validation image path")
parser.add_argument("--pretrained_model",   default="0",        type=str, help="starting from a pre-trained model")
parser.add_argument("--starting_iter",      default=0,         type=int, help="starting iteration default 0") #mainly used to continue current training

##########control which information to use
parser.add_argument("--num_channels", default=1, type=int, help="num of channels used")

parser.add_argument("--using_fixed_learning_rate", default=0, type=int, help="using fixed learning rate")

parser.add_argument('--cuda',     action='store_true',  help='using GPU or not')

opt = parser.parse_args()

###############################################################################################
# Here are the dataloader hyper-parameters, including the batch size,
# image size, image spacing (don't forget to adjust the spacing to your desired number)

BATCH_SIZE_TRAIN = opt.batch_size
img_size = (500, 550, 550)
patch_size = (96, 96, 96)
spacing = (2,2,2)
patch_num = 1#opt.batch_size
input_number_channels = opt.num_channels
metric = torch.nn.L1Loss()

###############################################################################################

# # Only be careful about the ResizeWithPadOrCropd. I am not sure should you use it or not. In my case,
# # I need a volume with fixed size.

# # One more thing, be careful of the normalization, CT is quantative and MRI is not, so they need different normalization here.
# # Maybe not your case.
class CustomDataset(Dataset):
    def __init__(self,all_path, train_flag = True):
        self.all_path = all_path
        self.train_flag = train_flag
        file_list = natsorted(glob.glob(self.all_path + "*_r1.nii.gz"), key=lambda y: y.lower())   
        mask_list = natsorted(glob.glob(self.all_path + "*_mk.nii.gz"), key=lambda y: y.lower())    
        label_list = natsorted(glob.glob(self.all_path + "*_ct.nii.gz"), key=lambda y: y.lower())
        self.data = []
        self.mask = []
        self.label = []

        print(file_list)

        for img_path in file_list:
            class_name = img_path.split("/")[-1]
            self.data.append([img_path, class_name])

        for img_path in mask_list:
            class_name = img_path.split("/")[-1]
            self.mask.append([img_path, class_name])

        for label_path in label_list:
                class_name = label_path.split("/")[-1]
                self.label.append([label_path, class_name])

        self.train_transforms = Compose(
                [
                    LoadImaged(keys=["image","mask", "label"],reader='nibabelreader'),
                    EnsureChannelFirstd(keys=["image","mask", "label"]),
                    Orientationd(keys=["image","mask", "label"], axcodes="RAS"),
                    
                    RandCropByPosNegLabeld(
                                keys=["image","mask", "label"],
                                label_key="mask",          # the binary mask
                                spatial_size=patch_size,   # e.g. (96,96,96)
                                pos=1.0,                   # all samples from inside mask
                                neg=0.0,                   # none from outside mask
                                num_samples=patch_num,
                        ),

                    ToTensord(keys=["image","mask", "label"]),
                ]
            )

        self.test_transforms = Compose(
                [
                    LoadImaged(keys=["image","label"],reader='nibabelreader'),
                    EnsureChannelFirstd(keys=["image", "label"]),
                    Orientationd(keys=["image","label"], axcodes="RAS"),
                    ToTensord(keys=["image","label"]),
                ]
            ) 
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):

        img_path, class_name = self.data[idx]
        mask_path, class_name = self.mask[idx]
        label_path, class_name = self.label[idx]

        #print(f'{img_path}')
        cao = {"image":img_path, "mask":mask_path, "label":label_path}

        if not self.train_flag:
            affined_data_dict = self.test_transforms(cao)   
            img_tensor = affined_data_dict['image'].to(torch.float)
            label_tensor = affined_data_dict['label'].to(torch.float)
            image_shape=img_tensor.shape
            label_shape=label_tensor.shape
            #print(f'testing  {image_shape=}, {label_shape=}')
        else:
            affined_data_dict = self.train_transforms(cao)   
            img = np.zeros([patch_num, patch_size[0], patch_size[1], patch_size[2]])
            patch_mask = np.zeros([patch_num, patch_size[0], patch_size[1], patch_size[2]])
            label = np.zeros([patch_num, patch_size[0], patch_size[1], patch_size[2]])
            for i,after_l in enumerate(affined_data_dict):
                img[i,:,:,:] = after_l['image'].numpy()
                patch_mask[i,:,:,:] = after_l['mask'].numpy()
                label[i,:,:,:] = after_l['label'].numpy()

            img_tensor = torch.unsqueeze(torch.from_numpy(img.copy()), 1).to(torch.float)
            label_tensor = torch.unsqueeze(torch.from_numpy(label.copy()), 1).to(torch.float)
            mask_tensor = torch.unsqueeze(torch.from_numpy(patch_mask.copy()), 1).to(torch.float)

        return img_tensor,label_tensor, mask_tensor


###############################################################################################

# These three parameters: training steps number, learning variance or not (using improved DDPM or original DDPM), and inference 
# timesteps number (only effective when using improved DDPM)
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

###############################################################################################

# Here enter your network parameters:num_channels means the initial channels in each block,
# channel_mult means the multipliers of the channels (in this case, 128,128,256,256,512,512 for the first to the sixth block),
# attention_resulution means we use the transformer blocks in the third to the sixth block
# number of heads, window size in each transformer block
# 

cuda_num='cuda:%d'%(opt.gpu_id)
#os.environ['CUDA_VISIBLE_DEVICES'] = str(opt.gpu_id)

#device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = torch.device(cuda_num)
print(device)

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
      ).to(device)


###############################################################################################
# #In case you want to use CNN
# from network.Diffusion_model_Unet import *
# A_to_B_model = UNetModel(
#         img_size = patch_size,
#         image_size=patch_size[0],
#         in_channels=2,
#         model_channels=num_channels,
#         out_channels=2,
#         dims = 3,
#         num_res_blocks=num_res_blocks[0],
#         attention_resolutions=tuple(attention_ds),
#         dropout=0.,
#         sample_kernel=sample_kernel,
#         channel_mult=channel_mult,
#         num_classes=(128 if class_cond else None),
#         use_checkpoint=False,
#         use_fp16=False,
#         num_heads=4,
#         num_head_channels=64,
#         num_heads_upsample=-1,
#         use_scale_shift_norm=use_scale_shift_norm,
#         resblock_updown=False,
#         use_new_attention_order=False,
#     ).to(device)


###############################################################################################

pytorch_total_params = sum(p.numel() for p in A_to_B_model.parameters())
print('parameter number is '+str(pytorch_total_params))
torch.backends.cudnn.benchmark = True
optimizer = torch.optim.AdamW(A_to_B_model.parameters(), lr=2e-5,weight_decay = 1e-4)
scaler = torch.cuda.amp.GradScaler()

###############################################################################################

# Here we explain the training process
def train(model, optimizer,data_loader1, loss_history):
    
    #1: set the model to training mode
    model.train()
    total_samples = len(data_loader1.dataset)
    A_to_B_loss_sum = []
    total_time = 0
    
    #2: Loop the whole dataset, x1 (traindata) is the image batch
    for i, (img_tensor,label_tensor, mask_tensor) in enumerate(data_loader1):

        # x1shape=x1.shape
        # y1shape=y1.shape
        # print(f'training  {x1shape=}, {y1shape=}')
        img_tensor = img_tensor.view(-1,1,patch_size[0],patch_size[1],patch_size[2])
    
        traintarget = label_tensor.view(-1,1,patch_size[0],patch_size[1],patch_size[2]).to(device, non_blocking=True)
        
        traincondition = img_tensor.to(device, non_blocking=True)

        targetshape=traintarget.shape
        conditionshape=traincondition.shape

        if i==0:
            print(f'training  {targetshape=}, {conditionshape=}')
        
        #3: extract random timestep for training
        t, weights = schedule_sampler.sample(traincondition.shape[0], device)

        aa = time.time()
        
        #4: Optimize the TDM network
        
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            all_loss = diffusion.training_losses(A_to_B_model,traintarget,traincondition, t)
            A_to_B_loss = (all_loss["loss"] * weights).mean()

            A_to_B_loss_sum.append(all_loss["loss"].mean().detach().cpu().numpy())

        scaler.scale(A_to_B_loss).backward()
        
        scaler.step(optimizer)

        scaler.update()
        
        #5:print out the intermediate loss for every 100 batches
        total_time += time.time()-aa
        #if i % 30 == 0:
        #    print('optimization time: '+ str(time.time()-aa))
        #    print('[' +  '{:5}'.format(i * BATCH_SIZE_TRAIN) + '/' + '{:5}'.format(total_samples) +
        #          ' (' + '{:3.0f}'.format(100 * i / len(data_loader1)) + '%)]  A_to_B_Loss: ' +
        #          '{:6.7f}'.format(np.nanmean(A_to_B_loss_sum)))

    #6: print out the average loss for this epoch
    average_loss = np.nanmean(A_to_B_loss_sum) 
    loss_history.append(average_loss)
    print("Total time per sample is: "+str(total_time))
    print('Averaged loss is: '+ str(average_loss))
    return average_loss

###############################################################################################
# Use the window sliding method to translate the whole MRI to CT volume. Must used it.
# For example, if your whole volume is 64x64x64, and our window size is 64x64x4, so the function will automatically sliding down
# the whole volume with a certain overlapping ratio

# The window size (patch_size) is shown in the "Build the data loader using the monai library" section.
# patch_size: the size of sliding window
# img_num: the number of sliding window in each process, only related to your gpu memory, it will still run through the whole volume
# overlap: the overlapping ratio
from monai.inferers import SlidingWindowInferer
img_num = 12
overlap = 0.1
inferer = SlidingWindowInferer(patch_size, img_num, overlap=overlap, mode ='constant')
def diffusion_sampling(condition, model):
    sampled_images = diffusion.p_sample_loop(model,(condition.shape[0], 1,
                                                    condition.shape[2], condition.shape[3],condition.shape[4]),
                                                    condition = condition,clip_denoised=True)
    return sampled_images

###############################################################################################
# Run the evaluate function will translate the MRI to CT and will be save to a folder in MAT format

def evaluate(model,epoch,path,data_loader1,best_loss):
    model.eval()
    prediction = []
    true = []
    img = []
    loss_all = []
    aa = time.time()
    with torch.no_grad():

        nums=0
        for i, (x1,y1) in enumerate(data_loader1):
                # target is the target CT
                # condition is the input MRI
                # sampled_images is the synthetic CT
                target = y1.to(device)            
                condition = x1.to(device)
                with torch.cuda.amp.autocast():
                      sampled_images = inferer(condition,diffusion_sampling,model)
                loss = metric(sampled_images,target)
                print('L1 loss: '+ str(loss))
                img.append(x1.cpu().numpy())
                true.append(target.cpu().numpy())
                prediction.append(sampled_images.cpu().numpy())    
                loss_all.append(loss.cpu().numpy())

                img_tmp = np.squeeze(sampled_images.cpu().numpy())
                print('img_tmp')
                print(img_tmp.shape)
                n = nib.Nifti1Image(img_tmp, np.eye(4))
                nib.save(n, path+'test_example_epoch'+str(epoch)+'_'+str(i)+'.nii.gz')

                nums=nums+1        
	
        print('optimization time: '+ str(1*(time.time()-aa)))  
        # The save code, you can replace it by your code for other files, e.g. nii or dicom
        data = {"img":img,'label':true,'prediction':prediction,'loss':np.mean(loss_all)}
        scipy.io.savemat(path+ 'test_example_epoch'+str(epoch)+'.mat',data)
        if np.mean(loss_all) < best_loss:
            scipy.io.savemat(path+ 'all_final_test_another.mat',data)
        return np.mean(loss_all)


###############################################################################################

# training_path = opt.image_path + '/train/'
training_path = opt.train_image_path
# val_path = opt.image_path + '/val/'
val_path = opt.val_image_path

# Enter your data folder
training_set1   = CustomDataset(training_path, train_flag=True)
val_set1    = CustomDataset(val_path, train_flag=False)

# Enter your data reader parameters
train_params = {'batch_size': BATCH_SIZE_TRAIN, 'shuffle': True, 'num_workers':16, 'pin_memory': True, 'persistent_workers':True, 'drop_last': False, 'prefetch_factor':2}
train_loader1 = torch.utils.data.DataLoader(training_set1, **train_params)
print(f"Using {train_loader1.num_workers} workers")

test_params = {'batch_size': BATCH_SIZE_TRAIN, 'shuffle': False, 'pin_memory': True, 'drop_last': False}
test_loader1 = torch.utils.data.DataLoader(val_set1, **test_params)

# Enter your total number of epoch
N_EPOCHS = opt.num_iterations

# Enter the address you save the checkpoint and the evaluation examples
path ="/path/to/test_data"  # Input your own path for test data directory

A_to_B_PATH = opt.model_path 

best_loss = 1

if not os.path.exists(path):
  os.makedirs(path) 

train_loss_history, test_loss_history = [], []

# Uncomment this when you resume the checkpoint
# print("start loading")
# A_to_B_model.load_state_dict(torch.load("/path/to/test_data"),strict=False) 
# print("loaded")
if int(opt.pretrained_model)>0:
    print("start loading")
    checkpoint = torch.load(opt.model_path+str(opt.pretrained_model)+".pt", map_location=device)
    A_to_B_model.load_state_dict(checkpoint, strict=False)
    starting_iter = int(opt.pretrained_model)+1
    print("loaded")
else:
    starting_iter = 0

loss_log_path = opt.model_path+"train_avg_loss.txt"

# create file if it doesn't exist and write header
if not os.path.exists(loss_log_path):
    with open(loss_log_path, "w") as f:
        f.write("epoch\tavg_loss\n")
    
for epoch in range(starting_iter, N_EPOCHS): 
    print('Epoch:', epoch)
    start_time = time.time() 
    train_average_loss = train(A_to_B_model, optimizer, train_loader1, train_loss_history,)
    print('Execution time:', '{:5.2f}'.format(time.time() - start_time), 'seconds', " Loss:", train_average_loss)
    with open(loss_log_path, "a") as f:
        f.write(f"{epoch}\t{train_average_loss:.6f}\n")
    if epoch % opt.save_model_every == 0:
        # val_average_loss = evaluate(A_to_B_model,epoch,path,test_loader1)
        torch.save(A_to_B_model.state_dict(), opt.model_path+'%d.pt'%(epoch))
print('Execution time')

