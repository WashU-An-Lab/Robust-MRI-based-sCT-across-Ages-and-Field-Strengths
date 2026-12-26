import copy
import itk
import SimpleITK as sitk
from matplotlib import pyplot as plt
def inv_bone_ct(ct_raw):
   
    bone_mask = copy.deepcopy(ct_raw)
    bone_mask[bone_mask<=-0.007] = 0
    bone_mask[bone_mask>-0.007] = 1
   
    inv_ct = ct_raw - ct_raw*bone_mask*2
   
    print('inversion done')
    print(inv_ct.shape)
    return inv_ct