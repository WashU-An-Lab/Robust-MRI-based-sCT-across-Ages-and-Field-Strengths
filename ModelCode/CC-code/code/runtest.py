import os
model_number = # model number
model = "../Model/t_%d.pt"%model_number
image = "/path/to/pct_dir"  # Input your own path for predicted CT (pCT/sCT) directory
output = "%s/%d"%(image,model_number)

if os.path.exists(output) == False:
    os.mkdir(output)
script_file_name = 'runTesting_Recon.py'
argument = []
argument.append('--using_r1 1')
argument.append('--using_coordx 1')
argument.append('--using_coordy 1')
argument.append('--using_coordz 1')
argument.append('--modelPath'+' '+model)
argument.append('--image_path'+' '+image)
argument.append('--output_path'+' '+output)
argument.append('--gpuID 3')
argument.append('--step1 24')
argument.append('--step2 24')
argument.append('--step3 24')
argument.append('--batchSize 10')
argument.append('--tissue_type_balanced_sampling 0')
argument.append('--patch_size 96')
argument.append('--ct_meanv # your ct mean')
argument.append('--ct_stdv # your ct std')
argument.append('--norm_param 2')
argument_all = ' '.join(argument)
command = ' '.join(['python', script_file_name, argument_all])
if os.path.exists(output) == False:
    os.mkdir(output)
os.system(command)