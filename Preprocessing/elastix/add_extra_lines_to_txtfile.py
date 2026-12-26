import numpy as np
from load_names import load_names
from multiprocessing import Pool
# training = load_names('/path/to/training_data')
# def remove_first_two_line(subject):
#     txtfile= '/path/to/reg_%s_new.txt'%(subject,subject)
#     with open(txtfile, "r") as f:
#         lines = f.readlines()
#         f.close()
#         with open(txtfile, "w") as f:
#             for line in lines[2:]:
#                 f.write(line)
#             f.close()
#     print('subject %s Done\n'%subject)
# if __name__ == '__main__':
#     with Pool(10) as p:
#         p.map(remove_first_two_line,testing)
#     print('Done')

def add_extra_lines_to_txtfile(folder,subject):
    
    # txtfile= '/path/to/subject_list.txt'%(subject)
    txtfile= '%s/elastix/points.txt'%(folder,subject)
    with open(txtfile, "r+") as f:

        content = f.read()
        length = len(content.split('\n'))-1
        f.seek(0,0)
        f.write("index"+'\n'+'%d'%length+'\n'+content)
        f.close()
        print('subject %s Done\n'%subject)

# if __name__ == '__main__':
#     with Pool(10) as p:
#         p.map(add_extra_lines_to_txtfile,training)
#     print('Done')

