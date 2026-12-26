import itk
import numpy as np
import sys
import os
from itkwidgets import compare, checkerboard
from load_names import load_names
import time
from multiprocessing import Pool
# testing = load_names('/path/to/test_data')
def inverse_transform(subject_number):
    out_inverse = "/path/to/elastix_dir"%subject  # Input your own path for Elastix registration directory
    if os.path.exists(out_inverse) == False:
        os.mkdir(out_inverse)
    inverse_parameter_object = parameter_object
    inverse_parameter_object.SetParameter(0, "metric", ["DisplacementMagnitudePenalty"])
    last_transform_parameter = '/path/to/subject_list.txt'%subject  # Input your own path for subject list text file
    result_inverse_image,result_inverse_transform_parameters = itk.elastix_registration_method(
        fixed_image,fixed_image,
        parameter_object=inverse_parameter_object,
        initial_transform_parameter_file_name = last_transform_parameter,
        output_directory = out_inverse)
if __name__ == '__main__':
    start1 = time.time()
    with Pool(10) as p:
        p.map(inverse_elastix,testing)
    end = time.time()
    print('Total time elapsed: %s'%(end-start1))
    print('Done')
