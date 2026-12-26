######## For transform inverse transformaion map only. ########
import itk
import numpy as np
from time import time
import os
from load_names import load_names

from multiprocessing import Pool
def transform_images(x):
    transformparameter0 = '/path/to/TransformParameters.txt'%x  # Input your own path for Elastix TransformParameters file
    if not os.path.exists(transformparameter0):
        print("Subject %s needs to be registered. "%x)
        return
    print('%s start transformix.\n'%x)
    moving = '/path/to/test_data/%s_edge_trans_ct.nii.gz'%x  # Input your own path for test data directory
    if not os.path.exists(moving):
        return
    moving_img = itk.imread(moving,itk.F)
    TransformMap = itk.TransformixFilter.New()    
    ## load transform files and change the first one initial transformation into Noinitial
    TransformMap = itk.ParameterObject.New()
    TransformMap.AddParameterFile('/path/to/TransformParameters.txt'%x)  # Input your own path for Elastix TransformParameters file
   
    TransformMap.SetParameter(0,"InitialTransformParameterFileName", ["NoInitialTransform"])
    Result_image = itk.transformix_filter(
        moving_img,
        transform_parameter_object=TransformMap,
        output_directory='/path/to/elastix_dir'%x)  # Input your own path for Elastix registration directory
    out_inverse = "/path/to/data_dir"  # Input your own path for data directory
    itk.imwrite(Result_image, "%s/wraped_%s_ct.nii.gz"%(out_inverse,x))
    print("Transformix images %s done.\n"%x)
    return Result_image

# transform_images('002')