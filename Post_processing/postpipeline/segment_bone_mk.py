import nibabel as nib
import numpy as np
import os
import glob
from tqdm import tqdm
from typing import Optional,List,Union

def segment_bone_mk(
        input_path:str,
        output_path:str, 
        subject_key:Optional[Union[str, List[str]]] = None,
        ext:str = 'nonorm_ct',
        t_bone:int = 100):
    """
    Segments the bone from the input NIfTI file and saves it to the output path.
    """
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    # get all the NIfTI files in the input path
    try: 
        if subject_key is None:
            img_name = glob.glob(os.path.join(input_path, f'*_{ext}')) 
        else:
            img_name: List[str] = []
            for sub in subject_key:

                matches = glob.glob(os.path.join(input_path, f'{sub}_{ext}'))

                img_name.extend(matches)
        
    except Exception as e:
        print(f"Error finding files: {e}")
        return
    print(img_name)
    for img_file in tqdm(img_name, desc="Segmenting bone"):
        number = img_file.split('/')[-1].split('_')[0]
        print(f"Processing file: {img_file}, extracted number: {number}")
        img = nib.load(img_file)

        data = img.get_fdata()
        
        # Assuming bone is represented by values greater than a certain threshold
        bone_mask = data > t_bone  # Adjust threshold as necessary
        # bone_mask = data > (150-155.78612)/414.2687
        segmented_data = np.zeros_like(data)
        segmented_data[bone_mask] = 1  # Set bone regions to 1
        
        new_img = nib.Nifti1Image(segmented_data, img.affine, img.header)
        # save the segmented image into output path with nifti.gz format
        output_file = f'{number}_bone_mk.nii.gz'
        output = os.path.join(output_path,output_file)
        nib.save(new_img, output)

