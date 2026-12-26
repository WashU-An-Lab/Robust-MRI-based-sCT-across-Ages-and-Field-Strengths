from Loss import *
from NeuralODE import *
from Utils import *
from Network import BrainNet
import itk
import SimpleITK as sitk
from resample_img import resample_img


def registration(device, moving, fixed):
    '''
    Registration moving to fixed.
    :param config: configurations.
    :param device: gpu or cpu.
    :param img1: moving image to be registered, geodesic shooting starting point.
    :param img2: fixed image, geodesic shooting target.
    :return ode_train: neuralODE class.
    :return all_phi: Displacement field for all time steps.
    '''
    
    #im_shape = (216, 224, 224)
    #im_shape= (464,488,488)
    im_shape = fixed.shape
    if isinstance(moving, torch.Tensor):
        moving = moving.to(device).float()
    else:
        moving = torch.from_numpy(moving).to(device).float()

    if isinstance(fixed, torch.Tensor):
        fixed = fixed.to(device).float()
    else: 
        fixed = torch.from_numpy(fixed).to(device).float()

    if len(moving.size()) == 3:
        moving = moving.unsqueeze(0).unsqueeze(0)
    if len(fixed.size()) == 3:
        fixed = fixed.unsqueeze(0).unsqueeze(0)

    # im_shape = fixed.shape
    # moving = torch.from_numpy(moving).to(device).float()
    # fixed = torch.from_numpy(fixed).to(device).float()
    # print(moving.size())
    # print(fixed.size())
    # make batch dimension
    # moving = moving.unsqueeze(0).unsqueeze(0)
    # fixed = fixed.unsqueeze(0).unsqueeze(0)
    # print('moving')
    # print(moving.size())
    Network = BrainNet(img_sz=im_shape,
                       smoothing_kernel='AK',
                       smoothing_win=15,
                       smoothing_pass=1,
                       ds=2,
                       bs=16
                       ).to(device)

    ode_train = NeuralODE(Network, 'Euler', 0.001).to(device)

    # training loop
    # print(im_shape)
   
    scale_factor = torch.tensor(im_shape).to(device).view(1, 3, 1, 1, 1) * 1.
    ST = SpatialTransformer(im_shape).to(device)  # spatial transformer to warp image
    grid = generate_grid3D_tensor(im_shape).unsqueeze(0).to(device)  # [-1,1]
    print('grid size:', grid.size())
  
    # print(grid.size())
    # Define optimizer
    optimizer = torch.optim.Adam(ode_train.parameters(), lr=0.005, amsgrad=True)
    loss_NCC = NCC(win=21)
    BEST_loss_sim_loss_J = float('inf')
    best_df = None
    for i in range(300):
        all_phi = ode_train(grid, Tensor(np.arange(2)), return_whole_sequence=True)
        all_v = all_phi[1:] - all_phi[:-1]
        all_phi = (all_phi + 1.) / 2. * scale_factor  # [-1, 1] -> voxel spacing
        phi = all_phi[-1]
        grid_voxel = (grid + 1.) / 2. * scale_factor  # [-1, 1] -> voxel spacing
        df = phi - grid_voxel  # with grid -> without grid
        warped_moving, df_with_grid = ST(moving, df, return_phi=True)
        # similarity loss
        loss_sim = loss_NCC(warped_moving, fixed)
        warped_moving = warped_moving.squeeze(0).squeeze(0)
        # V magnitude loss
        loss_v = 0.00005 * magnitude_loss(all_v)
        # neg Jacobian loss
        #loss_J = 2.5 * neg_Jdet_loss(df_with_grid)
        loss_J = 0.5 * neg_Jdet_loss(df_with_grid)
        # phi dphi/dx loss
        #loss_df = 0.05 * smoothloss_loss(df)
        #loss_J = 0.5 * neg_Jdet_loss(df_with_grid)
        weight = 0.5
        loss_df =  weight*smoothloss_loss(df)
        # print('weight:', weight)
        loss = loss_sim + loss_v + loss_J + loss_df
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
#         if (i + 1) % 20 == 0:
#             print("Iteration: {0} Loss_sim: {1:.3e} loss_J: {2:.3e}".format(i + 1, loss_sim.item(), loss_J.item()))
        # pick the one df with the most balance loss_sim and loss_J in the last 50 epoches
        if i > 300 - 50:
            loss_sim_loss_J = 1000 * loss_sim.item() * loss_J.item()
            if best_df is None or loss_sim_loss_J < BEST_loss_sim_loss_J:
                BEST_loss_sim_loss_J = loss_sim_loss_J
                best_df = df.detach().clone()
                best_df_with_grid = df_with_grid.detach().clone()
                best_warped_moving = warped_moving.detach().clone()
    ## save df_with_grid as nifti files
    return best_df, best_df_with_grid, best_warped_moving

