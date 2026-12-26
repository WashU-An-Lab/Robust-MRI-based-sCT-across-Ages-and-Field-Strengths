import os
# index_model=208
import shutil
training = 1
# os.mkdir("/path/to/data_dir")
# copy file to new folder
#shutil.copy("/path/to/model_checkpoint", "/path/to/model_checkpoint")
model = "../Model/t_"
image = "../training/"
#output = "/path/to/data_dir"
script_file_name = 'runCTRecon3d.py'
argument = []
argument.append('--using_r1 1')
argument.append('--using_coordx 1')
argument.append('--using_coordy 1')
argument.append('--using_coordz 1')
argument.append('--whichLoss 1')
argument.append('--lr 0.001')
argument.append("--numofIters 150000")
argument.append("--saveModelEvery 500")
argument.append('--prefixModelName'+' '+model)
argument.append('--training_path'+' '+image)
argument.append('--tissue_type_balanced_sampling 0')
argument.append('--batchSize 17')
argument.append('--gpuID 0')
argument.append('--using_fixed_learning_rate 0')
argument.append('--pretrained_model 190')
argument.append('--patch_size 96')
argument_all = ' '.join(argument)
command = ' '.join(['python', script_file_name, argument_all])
os.system(command)