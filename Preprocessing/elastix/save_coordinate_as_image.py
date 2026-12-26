## generate the 3 3D MATRIX to represent the coordinate x , y and z of a 3d image 
import numpy as np
import SimpleITK as sitk
import itk
from PIL import Image
from load_names import load_names
from multiprocessing import Pool
from matplotlib import pyplot as plt
Training = load_names('/path/to/training_list.txt')  # Input your own path for training subject list text file
#############create coordinate array ##############################
def create_coordinate_image(subject):
    ############ load moving image ################
#     path = '/path/to/%s_nonorm_r1.nii.gz'%subject  # Input your own path for NIfTI image file
#     image_origin = itk.imread(path)
    ########### create x coordinate ###########
    x = np.arange(0, 550, 1)
    xre = x.reshape(-1,1)
    X_matrix = np.tile(xre, (1, 550))
    X_matrix2 = np.repeat(X_matrix[np.newaxis,:,:], 500, axis=0)
    X_matrix2 = X_matrix2.astype(np.int16)
    
    ########################## get spacing information from image and copy to the mask ######################
    X_matrix2_1 = itk.GetImageFromArray(X_matrix2)
    # X_matrix2_1.CopyInformation(image_origin)
    itk.imwrite(X_matrix2_1, '/path/to/%s_nonorm_r1_x.nii.gz'%(subject))  # Input your own path for x-coordinate NIfTI file
#     ################ create y coordinate #########################
    y = np.arange(0, 550, 1)
    Y_matrix = np.tile(y, (550,1))
    Y_matrix2 = np.repeat(Y_matrix[np.newaxis,:,:], 500, axis=0)
    Y_matrix2 = Y_matrix2.astype(np.int16)
    Y_matrix2_1 = itk.GetImageFromArray(Y_matrix2)
    # Y_matrix2.CopyInformation(image_origin)
    itk.imwrite(Y_matrix2_1, '/path/to/%s_nonorm_r1_y.nii.gz'%(subject))  # Input your own path for y-coordinate NIfTI file
    ################ create z coordinate #########################
    z = np.arange(0, 500, 1)
    zre = z.reshape(-1,1)
    Z_matrix = np.tile(zre, (1,550))
    Z_matrix2 = np.repeat(Z_matrix[:,:,np.newaxis], 550, axis=2)
    Z_matrix2 = Z_matrix2.astype(np.int16)
    Z_matrix2 = itk.GetImageFromArray(Z_matrix2)
    # Z_matrix2.CopyInformation(image_origin)
    
    itk.imwrite(Z_matrix2, '/path/to/%s_nonorm_r1_z.nii.gz'%(subject))  # Input your own path for z-coordinate NIfTI file

create_coordinate_image('002')

if __name__ == '__main__':
    with Pool(6) as p:
        p.map(create_coordinate_image,Training)
    print('Done')


###########################transformix#############################################

##### test transformix first #############
result_transform_parameter = itk.ParameterObject.New()
result_transform_parameter.AddParameterFile('/path/to/TransformParameters.txt')  # Input your own path for Elastix TransformParameters file
result_transform_parameter.AddParameterFile('/path/to/TransformParameters.txt')  # Input your own path for Elastix TransformParameters file
moving_image = sitk.ReadImage('/path/to/moving_image.nii.gz')  # Input your own path for moving NIfTI image
moving_image1 = sitk.GetArrayFromImage(moving_image).astype(np.float32)
moving_image1 = sitk.GetImageFromArray(moving_image1)
result_image_transformix = itk.transformix_filter(
    moving_image1,
    result_transform_parameter)
sitk.WriteImage(result_image_transformix, '/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file

# ###################transformix the coordinate image ############################
img1 = img2.SetSpacing((0.4,0.4,0.4))
img2 = sitk.set_spacing(img)
itk.imwrite(img1, '/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file
#############
size = itk.size(img)            # Image dimensions
spacing = itk.spacing(img)      # Spacing between pixels/voxels in each dimension
origin = itk.origin(img)        # Physical coordinate of the image origin
direction = itk.dict_from_image(img)  # Direction cosines of the image axes
pixel_type = itk.template(img)[1][0]  # Pixel type

# Print the header information
print("Image Size: ", size)
print("Spacing: ", spacing)
print("Origin: ", origin)
print("Direction: ", direction)
print("Pixel Type: ", pixel_type)


#############

direction = 'y'
img = itk.imread('/path/to/002_nonorm_r1_%s.nii.gz'%direction,itk.SS)  # Input your own path for input coordinate NIfTI file

# result_transform_parameter = itk.ParameterObject.New()
# result_transform_parameter.AddParameterFile('/path/to/TransformParameters.txt')
# result_transform_parameter.AddParameterFile('/path/to/TransformParameters.txt')
result_image_transformix = itk.transformix_filter(
    img,
    result_transform_parameter)
itk.imwrite(result_image_transformix, '/path/to/002_%s_transform_integer1.nii.gz'%direction)  # Input your own path for registered NIfTI file
####################################################################################
direction = 'z'
img = itk.imread('/path/to/002_%s_transform_integer.nii.gz'%direction)  # Input your own path for transformed coordinate NIfTI file
result_image_transformix = itk.transformix_filter(
    img,
    result_transform_parameter)
itk.imwrite(result_image_transformix, '/path/to/002_%s_transform_integer_again.nii.gz'%direction)  # Input your own path for registered NIfTI file






###################################transform coordinate image####### ############################
moving_image = itk.imread('/path/to/moving_image.nii.gz')  # Input your own path for moving NIfTI image
moving_img_array = itk.GetArrayFromImage(moving_image)
result_image_transformix = itk.imread('/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file
result_image_transformiy = itk.imread('/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file
result_image_transformiz = itk.imread('/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file
x_array = itk.GetArrayFromImage(result_image_transformix)
y_array = itk.GetArrayFromImage(result_image_transformiy)
z_array = itk.GetArrayFromImage(result_image_transformiz)

arrayvalue = x_array.flatten()
# plot histogram with 100 bins
plt.hist(arrayvalue, bins=100, alpha=0.75)

np.clip(x_array,0,549,out=x_array)
np.clip(y_array,0,549,out=y_array)
np.clip(z_array,0,499,out=z_array)

Test_array = np.zeros([500,550,550])
indexx = slice(0,550)
indexy = slice(0,550)
indexz = slice(0,500)

Test_array[z_array[indexz,indexx,indexy],x_array[indexz,indexx,indexy],y_array[indexz,indexx,indexy]] = moving_img_array[indexz,indexx,indexy]

result_image_z = itk.GetImageFromArray(Test_array)
result_image_z.CopyInformation(moving_image)
itk.imwrite(result_image_z, '/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file
