import os

script_file_name = 'MD.py'
train_path = "/path/to/ood_data"  # Input your own path for OOD data directory
test_path = "/path/to/ood_data"  # Input your own path for OOD data directory
test_in_path = "/path/to/ood_test_data"  # Input your own path for OOD test data directory
outpath = "/path/to/ood_data"  # Input your own path for OOD data directory

# num_comp_list = [3,5]
# num_comp_list = [30]
# for num_comp in num_comp_list:

argument = []
argument.append('--train_pth' + ' ' + train_path)
argument.append('--test_pth' + ' ' + test_path)
argument.append('--num_comp' + ' ' + str(1))
argument.append('--test_in_pth' + ' ' + test_in_path)
# argument.append('--reduce_avgpool' + ' ' + 'False')
argument.append('--reduce_pca')
argument.append('--dim' + ' ' + '3D')
argument.append('--kernel_size 2')
argument.append('--stride 2')
argument.append('--save' + ' ' + outpath)

argument_all = ' '.join(argument)
command = ' '.join(['python', script_file_name, argument_all])

os.system(command)
