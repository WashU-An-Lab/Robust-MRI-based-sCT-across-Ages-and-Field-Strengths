import numpy as np
import itk 
import sys
import os
import pandas as pd 
import multiprocessing
from multiprocessing import Pool
from load_names import load_names
### load npy file
def convert_point_to_images(number):
    # #### load npy files
    # file_path = '/path/to/outputpoints.txt'%number
    # path = '/path/to/elastix_dir';
    # # Read and process the file
    # data = pd.read_csv(file_path,delimiter = ';',usecols=[1,3],header = None,dtype = str)
    # image = itk.imread('/path/to/%s_nonorm_r1.nii.gz'%number)
    # image_array = itk.GetArrayFromImage(image)
    # ##### Get the input coordinates #######
    # sub_seris = data.iloc[:,0]
    # split_sub_series = sub_seris.str.split(' ',expand=True)
    # row1s = split_sub_series.iloc[:,4].to_numpy().astype(np.int16) #x
    # row2s = split_sub_series.iloc[:,5].to_numpy().astype(np.int16) #y
    # row3s = split_sub_series.iloc[:,6].to_numpy().astype(np.int16) #z
    # ###### Get the transformed coordinates #######
    # value_series = data.iloc[:,1]
    # split_value_series = value_series.str.split(' ',expand=True)
    # value1X = split_value_series.iloc[:,4].to_numpy().astype(np.int16)#x
    # value2Y = split_value_series.iloc[:,5].to_numpy().astype(np.int16) #y
    # value3Z = split_value_series.iloc[:,6].to_numpy().astype(np.int16)#z

    # ###### clip the transformed coordinates between 0 to largest value ######
    # np.clip(value1X,0,549,out=value1X)
    # np.clip(value2Y,0,549,out=value2Y)
    # np.clip(value3Z,0,499,out=value3Z)

    file_path = '/path/to/coordinate_matrices'  # Input your own path for coordinate matrix directory
    coordx = np.load('%s/%s_coordx.npy'%(file_path,number))
    coordy = np.load('%s/%s_coordy.npy'%(file_path,number))
    coordz = np.load('%s/%s_coordz.npy'%(file_path,number))
    coordx_value = np.round(coordx*549).astype(np.int16)
    coordy_value = np.round(coordy*549).astype(np.int16)
    coordz_value = np.round(coordz*499).astype(np.int16)

    zvalue = slice(0,500)
    yvalue = slice(0,550)
    xvalue = slice(0,550)

    img = itk.imread('/path/to/%s_nonorm_r1.nii.gz'%number)  # Input your own path for NIfTI image file
    image_array = itk.GetArrayFromImage(img)
    valueX = image_array[zvalue,xvalue,yvalue]

    row2s = coordx_value[zvalue,xvalue,yvalue]
    row1s = coordy_value[zvalue,xvalue,yvalue]
    row3s = coordz_value[zvalue,xvalue,yvalue]
    ######## save it into a matrix ########
    empty_imgae = np.zeros((500,550,550))
    empty_imgae[row3s,row1s,row2s] = valueX
    empty_imgae = itk.GetImageFromArray(empty_imgae)
    moving = itk.imread('/path/to/moving_image.nii.gz')  # Input your own path for moving NIfTI image
    empty_imgae.CopyInformation(moving)
    itk.imwrite(empty_imgae, '%s/%s_test.nii.gz'%(file_path,number))
    print('Done %s\n'%number)


# if __name__ == '__main__':
#     # Load the names of the subjects
#     # names = load_names('/path/to/training_data')
#     # names = ['07','007','37','66','84','050','070','078','082','083']
#     # names = ['075','080']
#     # Run the elastix pipeline on all subjects
#     with Pool(6) as p:
#         p.map(convert_point_to_images, names)
#     print('Done')

convert_point_to_images('026')