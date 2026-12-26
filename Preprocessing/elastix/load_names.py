def load_names(path):
    fid = open(path, "r")
    a = True
    names = []
    while a:
        file_line = fid.readline()
        if file_line:
            ## get the content of the file
            file_line = file_line.strip('\n')
            names.append(file_line)
        else:
            a = False
    fid.close()
    return names    
