import numpy as np
import itk

m1 = 5
dimz = 10
dimx = 10
dimy = 10
m2 = 5

i = slice(int(m1),int(m1+dimz))
j = slice(int(m1),int(m1+dimx))
k = slice(int(m1),int(m1+dimy))

mk_pad = np.zeros([2*m1+dimz,2*m1+dimx,2*m1+dimy])
mk_pad[m1:m1+dimz,m1:m1+dimx,m1:m1+dimy] = np.random.rand(dimz,dimx,dimy)

indices = np.where((mk_pad[i,j,k] > 0.5) & (mk_pad[i,j,k] < 0.7))
length = indices[1].shape[0]
index = np.arange(length)
air_indices = np.where(index%3 == 0)
list1_air = list(indices[0][air_indices]+int(m1))

list1_airnew = []
## Old 
index = 0
for i in range(int(m1), int(m1 + dimz)):
    for j in range(int(m1), int(m1 + dimx)):
        for k in range(int(m1), int(m1 + dimy)):

            if (mk_pad[i,j,k] >0.5) & (mk_pad[i,j,k] <0.7):
                index_index = index%3

                if index_index==0:
                    list1_airnew.append(i);
                index=index+1



X = 550
Y = 550
Z = 500
points = np.indices((X,Y,Z)).reshape(3,-1).T
# write it to a txt file
np.savetxt('/path/to/points.txt', points, fmt='%d', delimiter=' ')  # Input your own path for points text file


txtfile= '/path/to/points.txt'  # Input your own path for points text file
with open(txtfile, "r+") as f:

    content = f.read()
    length = len(content.split('\n'))-1
    f.seek(0,0)
    f.write("index"+'\n'+'%d'%length+'\n'+content)
    f.close()
    print('subject Done\n')

from load_names import load_names
text_file = open('/path/to/outputpoints.txt', "r")  # Input your own path for Elastix outputpoints.txt file
text_file.read().split(';')
dtype = np.dtype([str, float, float, float])
test_output = np.loadtxt('/path/to/outputpoints.txt',dtype = delimiter = ';');  # Input your own path for Elastix outputpoints.txt file

import numpy as np
from io import StringIO
            
 
# Creating 2D array
List = [[1, 2, 3],[4,5,6]]
# get the transpose of the array
Array = np.transpose(List)

 
# Displaying the array
print('Array:\n', Array)
file = open("/path/to/points.txt", "w+")  # Input your own path for points text file
import re
# Saving the 2D array in a text file
content = str(Array)
file.write(content)
file.close()
np.savetxt('/path/to/points.txt', Array, fmt = '%.d',delimiter=' ')  # Input your own path for points text file
# Displaying the contents of the text file
file = open("file2.txt", "r")
content = file.read()
 
print("\nContent in file2.txt:\n", content)
file.close()


# write lines to the existing file
with open("/path/to/points.txt", "r+") as f:  # Input your own path for points text file

    content = f.read()
    f.seek(0,0)
    f.write("index"+'\n'+'%d'%1+'\n'+content)
    f.close()
np.savetxt('/path/to/points.txt', Array, fmt = '%.d',delimiter=',')  # Input your own path for points text file


W = np.zeros([500,550,550])
X = 200
Y = 200
Z = 200
points = np.indices((X,Y,Z)).reshape(3,-1).T
for row in points:
    W[row[0],row[1],row[2]] = 1



################# create coordinate array ##############################
import numpy as np
import SimpleITK as sitk
import itk

def load_outputpoints(subject_number):
    file = '/path/to/outputpoints.txt'  # Input your own path for Elastix outputpoints.txt file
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

    Coordxmatrix = itk.GetImageFromArray(Coordxmatrix)
    Coordymatriy = itk.GetImageFromArray(Coordymatriy)
    Coordzmatriz = itk.GetImageFromArray(Coordzmatriz)


    itk.imwrite(Coordxmatrix, '/path/to/coord_matrix.nii.gz')  # Input your own path for coordinate matrix NIfTI file
    itk.imwrite(Coordymatriy, '/path/to/coord_matrix.nii.gz')  # Input your own path for coordinate matrix NIfTI file
    itk.imwrite(Coordzmatriz, '/path/to/coord_matrix.nii.gz')  # Input your own path for coordinate matrix NIfTI file
    
    np.save('/path/to/%s_coordx.npy' %subject_number, Coordxmatrix)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordy.npy' %subject_number, Coordymatriy)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordz.npy' %subject_number, Coordzmatriz)  # Input your own path for coordinate matrix .npy file
    print('Subject %s done\n'%subject_number)
    

    moving_image = itk.imread('/path/to/moving_image.nii.gz')  # Input your own path for moving NIfTI image
    moving_img_array = itk.GetArrayFromImage(moving_image)
    Test_array = np.zeros([500,550,550])
    indexx = slice(0,550)
    indexy = slice(0,550)
    indexz = slice(0,500)

    x_array = itk.array_from_image(Coordxmatrix)
    y_array = itk.array_from_image(Coordymatriy)
    z_array = itk.array_from_image(Coordzmatriz)

    np.clip(x_array,0,499,out=x_array)
    np.clip(y_array,0,549,out=y_array)
    np.clip(z_array,0,549,out=z_array)

    x_array = x_array.astype(np.int16)
    y_array = y_array.astype(np.int16)
    z_array = z_array.astype(np.int16)

    Test_array[x_array[indexz,indexx,indexy],y_array[indexz,indexx,indexy],z_array[indexz,indexx,indexy]] = moving_img_array[indexz,indexx,indexy]

    result_image_z = itk.GetImageFromArray(Test_array)
    result_image_z.CopyInformation(moving_image)
    itk.imwrite(result_image_z, '/path/to/registered_image.nii.gz')  # Input your own path for registered NIfTI file


    testr1 = [0,0,0,0,0,0,0,1,1]
    testr1 = np.asarray(testr1)
    testr2 = [1,1,1,1,0,0,0,1,0]
    testr3 = [2,1,0,1,1,2,0,1,0]

    testA = np.zeros([5,3,3])
    testA[testr1,testr2,testr3] = 1



import numpy as np
import pandas as pd
import itk

# Define the file path
file_path = '/path/to/outputpoints.txt'  # Input your own path for Elastix outputpoints.txt file

# Read and process the file
data = pd.read_csv(file_path,delimiter = ';',usecols=[1,3],header = None,dtype = str)

##### Get the input coordinates #######
sub_seris = data.iloc[:,0]
split_sub_series = sub_seris.str.split(' ',expand=True)
row1s = split_sub_series.iloc[:,4].to_numpy().astype(np.int16) #x
row2s = split_sub_series.iloc[:,5].to_numpy().astype(np.int16) #y
row3s = split_sub_series.iloc[:,6].to_numpy().astype(np.int16) #z
###### Get the transformed coordinates #######
value_series = data.iloc[:,1]
split_value_series = value_series.str.split(' ',expand=True)
value1X = split_value_series.iloc[:,4].to_numpy().astype(np.int16)#x
value2Y = split_value_series.iloc[:,5].to_numpy().astype(np.int16) #y
value3Z = split_value_series.iloc[:,6].to_numpy().astype(np.int16)#z

###### clip the transformed coordinates between 0 to largest value ######
np.clip(value1X,0,549,out=value1X)
np.clip(value2Y,0,549,out=value2Y)
np.clip(value3Z,0,499,out=value3Z)
######## save it into a matrix ########
Coordxmatrix = np.zeros((500,550,550))
Coordymatriy = np.zeros((500,550,550))
Coordzmatriz = np.zeros((500,550,550))

Coordxmatrix[row3s,row2s,row1s] = value1X/549
Coordymatriy[row3s,row2s,row1s] = value2Y/549
Coordzmatriz[row3s,row2s,row1s] = value3Z/499

Coordxmatrix = itk.GetImageFromArray(Coordxmatrix)
Coordymatriy = itk.GetImageFromArray(Coordymatriy)
Coordzmatriz = itk.GetImageFromArray(Coordzmatriz)


itk.imwrite(Coordxmatrix, '/path/to/%s_coordx.nii.gz'%subject)  # Input your own path for coordinate matrix NIfTI file
itk.imwrite(Coordymatriy, '/path/to/%s_coordy.nii.gz'%subject)  # Input your own path for coordinate matrix NIfTI file
itk.imwrite(Coordzmatriz, '/path/to/%s_coordz.nii.gz'%subject)  # Input your own path for coordinate matrix NIfTI file
from load_names import load_names

training = load_names('/path/to/training_data')  # Input your own path for training data directory
for i in training:
    array = itk.imread('/path/to/%s_coordx.nii.gz'%i)  # Input your own path for coordinate matrix NIfTI file
    array1 = itk.array_from_image(array).astype(np.float32)
    arrayy = itk.imread('/path/to/%s_coordy.nii.gz'%i)  # Input your own path for coordinate matrix NIfTI file
    arrayy1 = itk.array_from_image(arrayy).astype(np.float32)
    arrayz = itk.imread('/path/to/%s_coordz.nii.gz'%i)  # Input your own path for coordinate matrix NIfTI file
    arrayz1 = itk.array_from_image(arrayz).astype(np.float32)

    np.save('/path/to/%s_coordx.npy' %i, array1)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordy.npy' %i, arrayy1)  # Input your own path for coordinate matrix .npy file
    np.save('/path/to/%s_coordz.npy' %i, arrayz1)  # Input your own path for coordinate matrix .npy file

    print('Subject %s done\n'%i)
