import shutil
import os
from create_empty_points import create_empty_txt
def copyfile(fixed_folder,subject):
    src = '%s/elastix/points.txt'%fixed_folder
    # dest = '%s/elastix/reg_%s/Inversemap/points.txt' % (folder,subject)
    # if not os.path.exists(dest):
    #     print(f'file {subject} does not exist')
    # if os.path.exists(dest):
    #     print('File already exists')
    #     return
    # if os.path.exists(src):
    #     shutil.copyfile(src, dest)
    #     print('File copied successfully')
    # else:
    #     print('Original txt does not exist,crate a new one')
    #     create_empty_txt(folder,subject)
    if not os.path.exists(src):
        create_empty_txt(fixed_folder,subject)
    else:
        return 