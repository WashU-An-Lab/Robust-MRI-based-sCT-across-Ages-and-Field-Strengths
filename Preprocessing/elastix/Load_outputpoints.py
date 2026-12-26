import numpy as np
from multiprocessing import Pool
from load_names import load_names

subject = load_names('/path/to/training_data')  # Input your own path for training data directory

def load_outputpoints(subject_number):
    file = '/path/to/subject_list.txt'%subject_number  # Input your own path for subject list text file
    with open(file, 'r') as f:
        l = [[num for num in line.split(';')] for line in f]
    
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
    row1 = Concate_int[:,0]
    row2 = Concate_int[:,1]
    row3 = Concate_int[:,2]
    value1 = Concate_int[:,3]
    value2 = Concate_int[:,4]
    value3 = Concate_int[:,5]

    Coordxmatrix = np.zeros((500,550,550))
    Coordymatriy = np.zeros((500,550,550))
    Coordzmatriz = np.zeros((500,550,550))

    Coordxmatrix[row1,row2,row3] = value1
    Coordymatriy[row1,row2,row3] = value2
    Coordzmatriz[row1,row2,row3] = value3


    np.save('/path/to/%s_coordx.npy' %subject_number, Coordxmatrix)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordy.npy' %subject_number, Coordymatriy)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordz.npy' %subject_number, Coordzmatriz)  # Input your own path for coordinate matrix .npy file
    print('Subject %s done\n'%subject_number)

if __name__ == "main":
    with Pool(6) as p:
        p.map(load_outputpoints,subject)
    print('Done')

