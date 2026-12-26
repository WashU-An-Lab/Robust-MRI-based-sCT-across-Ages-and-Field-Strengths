import itk
import numpy as np
import sys
import os
from itkwidgets import compare, checkerboard
from load_names import load_names
import time
from multiprocessing import Pool
# testing = load_names('/path/to/test_data')
def inverse_transform(subject):
    starttime = time.time()
    ###################### check folder #############################
    out_inverse1 = "/path/to/elastix_dir/reg_%s"%subject  # Input your own path for Elastix registration directory
    if os.path.exists(out_inverse1) == False:
        return
    ## for ct inverse
    # out_inverse = "/path/to/elastix_dir"%subject
    out_inverse = "/path/to/elastix_dir"%subject  # Input your own path for Elastix registration directory
    path = '/path/to/data_dir'  # Input your own path for data directory
    if os.path.exists(out_inverse) == False:
        os.mkdir(out_inverse)
    inverse_parameter_object = itk.ParameterObject.New()
    inverse_parameter_object.AddParameterFile("%s/elastix/parameter_file0.txt"%(path))
    inverse_parameter_object.AddParameterFile("%s/elastix/parameter_file1.txt"%(path))
    inverse_parameter_object.SetParameter(0, "FinalGridSpacingVoxels", ["24"])
    # inverse_parameter_object.SetParameter(0, "metric", ["DisplacementMagnitudePenalty"])
    inverse_parameter_object.SetParameter(1, "metric", ["DisplacementMagnitudePenalty"])
    # last_transform_parameter = '/path/to/subject_list.txt'%subject
    last_transform_parameter = '/path/to/subject_list.txt'%subject  # Input your own path for subject list text file
    # fixed_image_name = "%s/Shrink_FOV/%s_nonorm_r1.nii.gz"%(path,subject)
    fixed_image_name = "%s/Shrink_FOV/55_nonorm_r1.nii.gz"%(path)
    if not os.path.exists(fixed_image_name):
        print('missing %s'%fixed_image_name)
        return
    fixed_image = itk.imread(fixed_image_name, itk.F)
    
    result_inverse_image,result_inverse_transform_parameters = itk.elastix_registration_method(
        fixed_image,fixed_image,
        parameter_object=inverse_parameter_object,
        initial_transform_parameter_file_name = last_transform_parameter,
        output_directory = out_inverse,
        log_to_console=False)
    itk.imwrite(result_inverse_image, "%s/%s_mr.nii.gz"%(out_inverse,subject))
    endtime = time.time()
    print('Inverse transform %s time elapsed: %s'%(subject,endtime-starttime))
    print("Subject %s registration done."%subject)
# inverse_transform('002')
# if __name__ == '__main__':
#     start1 = time.time()
#     with Pool(10) as p:
#         p.map(testing)
#     end = time.time()
#     print('Total time elapsed: %s'%(end-start1))
#     print('Done')
