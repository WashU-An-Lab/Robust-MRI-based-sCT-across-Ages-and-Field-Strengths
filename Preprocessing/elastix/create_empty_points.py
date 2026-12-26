import numpy as np
from load_names import load_names
from multiprocessing import Pool
from add_extra_lines_to_txtfile import add_extra_lines_to_txtfile
# training = load_names('/path/to/training_data')

def create_empty_txt(folder,subject):
    X = 550
    Y = 550
    Z = 500
    points = np.indices((X,Y,Z)).reshape(3,-1).T
    # write it to a txt file
    # np.savetxt('/path/to/subject_list.txt'%subject, points, fmt='%d', delimiter=' ')
    name = '%s/elastix/points.txt'%(folder,subject)
    np.savetxt(name, points, fmt='%d', delimiter=' ')

# if __name__ == '__main__':
#     with Pool(10) as p:
#         p.map(create_empty_txt, training)
    add_extra_lines_to_txtfile(folder,subject)


