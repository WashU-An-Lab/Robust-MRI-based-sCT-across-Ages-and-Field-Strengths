import itk
import numpy as np
from time import time
import os
from load_names import load_names

from multiprocessing import Pool
# subject = load_names('/path/to/training_data')
# subject_1 = subject[24:34]
## TRANSFORMIX
def transform_points(fixed_folder,x):

    ##################check if Transform file not exist ##############################
    transformparameter0 = '%s/elastix/reg_%s/Inversemap/TransformParameters.0.txt'%(fixed_folder,x)
    transformparameter1 = '%s/elastix/reg_%s/Inversemap/TransformParameters.1.txt'%(fixed_folder,x)
    if not os.path.exists(transformparameter0) or not os.path.exists(transformparameter1):
        
        print("Subject %s needs to be registered. "%x)
        return
    if not os.path.exists(transformparameter0):
        print("Subject %s needs to be registered. "%x)
        return
    if os.path.exists('%s/elastix/reg_%s/Inversemap/outputpoints.txt'%(fixed_folder,x)):
        print("Subject %s already transformed."%x)
        return
    ####Load moving images ##########################################################
    print('%s start transformix.\n'%x)
    moving = '%s/%s_r1.nii.gz'%(fixed_folder,x)
    if not os.path.exists(moving):
        print("No moving image found at %s"%moving)
        return
    moving_img = itk.imread(moving,itk.F)
    TransformMap = itk.TransformixFilter.New()    
    ## load transform files and change the first one initial transformation into Noinitial
    TransformMap = itk.ParameterObject.New()
    TransformMap.AddParameterFile('%s/elastix/reg_%s/Inversemap/TransformParameters.0.txt'%(fixed_folder,x))
    TransformMap.AddParameterFile('%s/elastix/reg_%s/Inversemap/TransformParameters.1.txt'%(fixed_folder,x))
    # TransformMap.AddParameterFile('/path/to/TransformParameters.txt'%x)
    # TransformMap.AddParameterFile('/path/to/TransformParameters.txt'%x)
    TransformMap.SetParameter(0,"InitialTransformParameterFileName", ["NoInitialTransform"])
    Result_point = itk.transformix_filter(
        moving_img,
        # fixed_point_set_file_name='%s/elastix/reg_%s/points.txt'%(folder,x),
        fixed_point_set_file_name = f'{fixed_folder}/elastix/points.txt',
        transform_parameter_object=TransformMap,
        output_directory='%s/elastix/reg_%s/Inversemap'%(fixed_folder,x),
        log_to_console=True)
        
    print("Transformix %s done.\n"%x)
    return Result_point




