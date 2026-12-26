from transform_images import transform_images
from Inverse_transform import inverse_transform
from multiprocessing import Pool
import itk
import numpy as np
import sys
import os
from load_names import load_names
from Run_transform import transform_points
from Save_transformed_points import Save_transformed_points
from copyfile import copyfile
import time
def Run_Inverse(subject):
    ### check if the subject is registered or not
    # output = '/path/to/wraped_%s_ct.nii.gz'%subject
    # if os.path.exists(output):
    #     print('Subject %s is already registered.'%subject)
    #     return
    # inverse_transform(subject)
    # transform_images(subject)
    # copyfile(subject)
    transform_points(subject)
    # save transformed points
    Save_transformed_points(subject)

    return
if __name__ == '__main__':
    # subject = load_names('/path/to/test_data')
    subject = ['026','40']
    with Pool(2) as p:
        p.map(Run_Inverse,subject)

    print('Done')

