import os
#list2 = range(model needs to be validated)
list_whole.extend(list2)


for index_model in list_whole:
    outcheck = "../validation/pCT/model_%d"%(index_model)
    model = "../Model/t_%d.pt"%(index_model)
    image = "../validation/"
    script_file_name =  "runTesting_Recon.py"
    argument = []
    argument.append('--using_r1 1')
    argument.append('--using_coordx 1')
    argument.append('--using_coordy 1')
    argument.append('--using_coordz 1')
    argument.append('--using_fa15e2 0')
    argument.append('--using_t1 0')
    argument.append('--modelPath'+' '+model)
    argument.append('--image_path'+' '+image)
    argument.append('--output_path'+' '+outcheck)
    argument.append('--gpuID 1')
    argument.append('--step1 24')
    argument.append('--step2 24')
    argument.append('--step3 24')
    argument.append('--patch_size 96')
    argument.append('--ct_meanv # your ct mean HU')
    argument.append('--ct_stdv # your ct std HU')
    argument.append('--tissue_type_balanced_sampling 0')
    argument.append('--batchSize 5')
    argument_all = ' '.join(argument)
    if os.path.exists(outcheck) == False:
        os.mkdir(outcheck)
    command = ' '.join(['python', script_file_name, argument_all])
    os.system(command)