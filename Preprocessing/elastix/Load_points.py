import numpy as np
from multiprocessing import Pool
from load_names import load_names
import time

subject = load_names('/path/to/test_data')  # Input your own path for test data directory

def load_outputpoints(subject_number):
    start = time.time()
    file = '/path/to/subject_list.txt'%subject_number  # Input your own path for subject list text file
    with open(file, 'r') as f:
        l = [[num for num in line.split(';')] for line in f]
    print('subject %s txt files loading complete (1/3)'%subject_number)
    ArrayFile = np.asarray(l)
    del l
    output = ArrayFile[:,3]
    input = ArrayFile[:,1]
    del ArrayFile
    InputCoord = [[i for i in eachline.split(' ')] for eachline in input]
    InputCoord_array = np.asarray(InputCoord)
    InputCoord_array = InputCoord_array[:,4:7]
    InputCoord_array_flip = np.flip(InputCoord_array, axis = 1)
    del InputCoord,InputCoord_array
    OutputCoord = [[i for i in eachline.split(' ')] for eachline in output]
    OutputCoord_array = np.asarray(OutputCoord)
    OutputCoord_array = OutputCoord_array[:,4:7]
    
    del input, output, OutputCoord
    Concate = np.concatenate((InputCoord_array_flip, OutputCoord_array), axis = 1)
    Concate_int = Concate.astype(int)
    del Concate, InputCoord_array_flip, OutputCoord_array
    print('subject %s concate complete (2/3)'%subject_number)
    row1 = Concate_int[:,0]
    row2 = Concate_int[:,1]
    row3 = Concate_int[:,2]
    value1 = Concate_int[:,3]
    value2 = Concate_int[:,4]
    value3 = Concate_int[:,5]

    Coordxmatrix = np.zeros((500,550,550),dtype = np.int16)
    Coordymatrix = np.zeros((500,550,550),dtype = np.int16)
    Coordzmatrix = np.zeros((500,550,550),dtype = np.int16)
     
    Coordxmatrix[row1,row2,row3] = value1
    Coordymatrix[row1,row2,row3] = value2
    Coordzmatrix[row1,row2,row3] = value3


    np.save('/path/to/%s_coordx.npy' %subject_number, Coordxmatrix)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordy.npy' %subject_number, Coordymatrix)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordz.npy' %subject_number, Coordzmatrix)  # Input your own path for coordinate matrix .npy file
    print('Subject %s done\n'%subject_number)
    print('Time elapsed: %s'%(time.time()-start))
    return Coordxmatrix, Coordymatrix, Coordzmatrix

if __name__ == '__main__':
    start1 = time.time()
    with Pool(6) as p:
        p.map(load_outputpoints,subject)
    end = time.time()
    print('Total time elapsed: %s'%(end-start1))
    print('Done')


import numpy as np
from multiprocessing import Pool
from load_names import load_names
import time

subject = load_names('/path/to/test_data')  # Input your own path for test data directory


def save_normalized_matrix(subject_number):
    matrix_x = np.load('/path/to/%s_coordx.npy'%(subject_number))  # Input your own path for coordinate matrix .npy file
    index_0_x = np.where(matrix_x == 0)
    index_x = np.where(matrix_x != 0)
    non_0_matrix_x = matrix_x[index_x]
    norm_matrix_x = (matrix_x-np.min(non_0_matrix_x))/(np.max(non_0_matrix_x)-np.min(non_0_matrix_x))
    norm_matrix_x[index_0_x] = -1
    new_matrix_x = norm_matrix_x.astype(np.float16)
    np.save('/path/to/test_data/%s_coordx.npy'%(subject_number), new_matrix_x)  # Input your own path for test data directory
    print('Subjectx %s done'%subject_number)

    matrix_y = np.load('/path/to/%s_coordy.npy'%(subject_number))  # Input your own path for coordinate matrix .npy file
    index_0_y = np.where(matrix_y == 0)
    index_y = np.where(matrix_y != 0)
    non_0_matrix_y = matrix_y[index_y]
    norm_matrix_y = (matrix_y-np.min(non_0_matrix_y))/(np.max(non_0_matrix_y)-np.min(non_0_matrix_y))
    norm_matrix_y[index_0_y] = -1
    new_matrix_y = norm_matrix_y.astype(np.float16)
    np.save('/path/to/test_data/%s_coordy.npy'%(subject_number), new_matrix_y)  # Input your own path for test data directory
    print('Subjecty %s done'%subject_number)

    matrix_z = np.load('/path/to/%s_coordz.npy'%(subject_number))  # Input your own path for coordinate matrix .npy file
    index_0_z = np.where(matrix_z == 0)
    index_z = np.where(matrix_z != 0)
    non_0_matrix_z = matrix_z[index_z]
    norm_matrix_z = (matrix_z-np.min(non_0_matrix_z))/(np.max(non_0_matrix_z)-np.min(non_0_matrix_z))
    norm_matrix_z[index_0_z] = -1
    new_matrix_z = norm_matrix_z.astype(np.float16)
    np.save('/path/to/test_data/%s_coordz.npy'%(subject_number), new_matrix_z)  # Input your own path for test data directory
    print('Subjectz %s done'%subject_number)



if __name__ == '__main__':
    
    with Pool(10) as p:
        p.map(save_normalized_matrix,subject)
    
    print('Done')