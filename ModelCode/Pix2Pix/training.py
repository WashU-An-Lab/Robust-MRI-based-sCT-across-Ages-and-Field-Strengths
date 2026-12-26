import functools
import os
import glob
import yaml
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
from monai.networks.nets import UNet
from torch.utils.tensorboard import SummaryWriter

# ----------------------------
# Utilities
# ----------------------------

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_pairs(data_dir, mr_suffix, ct_suffix, mask_suffix):
    """
    Example:
        sub001_r1.nii.gz
        sub001_ct.nii.gz
        sub001_mk.nii.gz
    """
    mr_files = sorted(glob.glob(os.path.join(data_dir, f"*{mr_suffix}")))
    pairs = []

    for mr in mr_files:
        ct = mr.replace(mr_suffix, ct_suffix)
        mask = mr.replace(mr_suffix, mask_suffix)

        if os.path.exists(ct) and os.path.exists(mask):
            pairs.append({"mr": mr, "ct": ct, "mask": mask})
        else:
            print(f"[Warning] Missing pair for {mr}")

    return pairs


class OriginalLogicPatchDataset(Dataset):
    def __init__(
        self,
        files,
        patch_size=(96, 96, 96),
        batch_size=17,
        total_iterations=15000,
        ct_background=0.0,
    ):
        self.files = files
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.total_iterations = total_iterations
        self.ct_background = ct_background
        self.mr_background = None  # Will be set to the value of the first voxel of the first MR volume.

        self.subjects = []
        self._load_all_subjects()

    def __len__(self):
        return self.total_iterations * self.batch_size

    def _load_nii(self, path):
        img = sitk.ReadImage(path)
        return sitk.GetArrayFromImage(img).astype(np.float32)

    def _pad_volume(self, arr, pad_value):
        pz, px, py = self.patch_size
        hz, hx, hy = pz // 2, px // 2, py // 2

        arr_pad = np.pad(
            arr,
            ((hz, hz), (hx, hx), (hy, hy)),
            mode="constant",
            constant_values=pad_value,
        )
        return arr_pad

    def _load_all_subjects(self):
        print("Loading all subjects into RAM and preparing mask center lists...")

        for sid, item in enumerate(self.files):
            mr = self._load_nii(item["mr"])
            ct = self._load_nii(item["ct"])
            mask = self._load_nii(item["mask"])

            mr_bg = float(mr[0, 0, 0]) if self.mr_background is None else self.mr_background

            mr_pad = self._pad_volume(mr, mr_bg)
            ct_pad = self._pad_volume(ct, self.ct_background)
            mask_pad = self._pad_volume(mask, 0)

            pz, px, py = self.patch_size
            hz, hx, hy = pz // 2, px // 2, py // 2

            dimz, dimx, dimy = mask.shape

            valid_region = mask_pad[
                hz:hz + dimz,
                hx:hx + dimx,
                hy:hy + dimy,
            ]

            indices = np.where(valid_region > 0)
            length = indices[0].shape[0]

            if length == 0:
                print(f"[Warning] Empty mask: {item['mask']}")
                continue

            index = np.arange(length)

            air_idx = np.where(index % 3 == 0)[0]
            brain_idx = np.where(index % 3 == 1)[0]
            bone_idx = np.where(index % 3 == 2)[0]

            air_centers = np.stack([
                indices[0][air_idx] + hz,
                indices[1][air_idx] + hx,
                indices[2][air_idx] + hy,
            ], axis=1)

            brain_centers = np.stack([
                indices[0][brain_idx] + hz,
                indices[1][brain_idx] + hx,
                indices[2][brain_idx] + hy,
            ], axis=1)

            bone_centers = np.stack([
                indices[0][bone_idx] + hz,
                indices[1][bone_idx] + hx,
                indices[2][bone_idx] + hy,
            ], axis=1)

            self.subjects.append({
                "mr": mr_pad,
                "ct": ct_pad,
                "mask": mask_pad,
                "air_centers": air_centers,
                "brain_centers": brain_centers,
                "bone_centers": bone_centers,
            })

            print(
                f"Subject {sid}: mask voxels={length}, "
                f"air={len(air_centers)}, "
                f"brain={len(brain_centers)}, "
                f"bone={len(bone_centers)}"
            )

        print(f"Loaded subjects: {len(self.subjects)}")

    def _crop_by_center(self, arr, center):
        pz, px, py = self.patch_size
        hz, hx, hy = pz // 2, px // 2, py // 2

        z, x, y = center.astype(int)

        return arr[
            z - hz:z - hz + pz,
            x - hx:x - hx + px,
            y - hy:y - hy + py,
        ]

    def __getitem__(self, idx):
        subject = random.choice(self.subjects)

        center_list = random.choice([
            subject["air_centers"],
            subject["brain_centers"],
            subject["bone_centers"],
        ])

        center = center_list[np.random.randint(len(center_list))]

        mr_patch = self._crop_by_center(subject["mr"], center)
        ct_patch = self._crop_by_center(subject["ct"], center)
        mask_patch = self._crop_by_center(subject["mask"], center)

        return {
            "mr": torch.from_numpy(mr_patch[None]).float(),
            "ct": torch.from_numpy(ct_patch[None]).float(),
            "mask": torch.from_numpy(mask_patch[None]).float(),
        }
    
class NLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator"""

    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm3d):
        """Construct a PatchGAN discriminator

        Parameters:
            input_nc (int)  -- the number of channels in input images
            ndf (int)       -- the number of filters in the last conv layer
            n_layers (int)  -- the number of conv layers in the discriminator
            norm_layer      -- normalization layer
        """
        super(NLayerDiscriminator, self).__init__()
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm3d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm3d
        else:
            use_bias = norm_layer == nn.InstanceNorm3d

        kw = 4
        padw = 1
        sequence = [nn.Conv3d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv3d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        """Standard forward."""
        return self.model(input)

class PatchDiscriminator3D(nn.Module):
    def __init__(self, in_channels=2, base=32):
        super().__init__()

        def block(cin, cout, stride=2, norm=True):
            layers = [nn.Conv3d(cin, cout, kernel_size=4, stride=stride, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm3d(cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(in_channels, base, norm=False),
            *block(base, base * 2),
            *block(base * 2, base * 4),
            *block(base * 4, base * 8, stride=1),
            nn.Conv3d(base * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)


def build_generator(cfg):
    return UNet(
        spatial_dims=3,
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        channels=tuple(cfg["model"]["channels"]),
        strides=tuple(cfg["model"]["strides"]),
        num_res_units=cfg["model"]["num_res_units"],
    )





def masked_l1(fake, target, mask):
    mask = (mask > 0).float()
    return (torch.abs(fake - target) * mask).sum() / (mask.sum() + 1e-6)


def train(cfg):
    set_seed(cfg["training"]["seed"])

    device = torch.device(cfg["training"]["device"])
    os.makedirs(cfg["training"]["save_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=cfg["training"]["log_dir"])
    train_files = make_pairs(
        cfg["data"]["train_dir"],
        cfg["data"]["mr_suffix"],
        cfg["data"]["ct_suffix"],
        cfg["data"]["mask_suffix"],
    )

    print(f"Number of training subjects: {len(train_files)}")

    train_ds = OriginalLogicPatchDataset(
    files=train_files,
    patch_size=cfg["data"]["patch_size"],
    batch_size=cfg["training"]["batch_size"],
    total_iterations=cfg["training"]["total_iterations"],
    ct_background=cfg["data"]["ct_background"],
)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
    )

    G = build_generator(cfg).to(device)
    # D = PatchDiscriminator3D(
    #     in_channels=cfg["model"]["in_channels"] + cfg["model"]["out_channels"],
    #     base=cfg["model"]["disc_base_channels"],
    # ).to(device)
    D = NLayerDiscriminator(
        input_nc=cfg["model"]["in_channels"] + cfg["model"]["out_channels"],
        ndf=cfg["model"]["disc_base_channels"],
        n_layers=cfg["model"]["disc_n_layers"],
        norm_layer=nn.InstanceNorm3d,
    ).to(device)

    opt_G = torch.optim.Adam(
        G.parameters(),
        lr=cfg["training"]["lr"],
        betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]),
    )

    opt_D = torch.optim.Adam(
        D.parameters(),
        lr=cfg["training"]["lr"],
        betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]),
    )

    gan_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()

    lambda_l1 = cfg["training"]["lambda_l1"]
    use_masked_l1 = cfg["training"]["use_masked_l1"]

    global_iter = 0
    
    running_G = 0.0
    running_D = 0.0
    running_L1 = 0.0
    running_GAN = 0.0
    G.train()
    D.train()
    for batch_idx, batch in enumerate(train_loader):
        global_iter += 1


        mr = batch["mr"].to(device)
        ct = batch["ct"].to(device)
        mask = batch["mask"].to(device)


        # --------------------
        # Train Discriminator
        # --------------------
        with torch.no_grad():
            fake_ct = G(mr)

        real_pair = torch.cat([mr, ct], dim=1)
        fake_pair = torch.cat([mr, fake_ct], dim=1)

        pred_real = D(real_pair)
        pred_fake = D(fake_pair)

        loss_D_real = gan_loss(pred_real, torch.ones_like(pred_real))
        loss_D_fake = gan_loss(pred_fake, torch.zeros_like(pred_fake))
        loss_D = 0.5 * (loss_D_real + loss_D_fake)

        opt_D.zero_grad(set_to_none=True)
        loss_D.backward()
        opt_D.step()

        # --------------------
        # Train Generator
        # --------------------
        fake_ct = G(mr)
        fake_pair = torch.cat([mr, fake_ct], dim=1)

        pred_fake = D(fake_pair)

        loss_G_gan = gan_loss(pred_fake, torch.ones_like(pred_fake))

        if use_masked_l1:
            loss_G_l1 = masked_l1(fake_ct, ct, mask)
        else:
            loss_G_l1 = l1_loss(fake_ct, ct)

        loss_G = loss_G_gan + lambda_l1 * loss_G_l1

        opt_G.zero_grad(set_to_none=True)
        loss_G.backward()
        opt_G.step()

        running_G += loss_G.item()
        running_D += loss_D.item()
        running_L1 += loss_G_l1.item()
        running_GAN += loss_G_gan.item()

        n = len(train_loader)

        if global_iter % 100 == 0:
            print(
                f"Iter {global_iter}/{cfg['training']['total_iterations']} | "
                f"D {loss_D.item():.4f} | "
                f"G {loss_G.item():.4f} | "
                f"L1 {loss_G_l1.item():.4f} | "
                f"GAN {loss_G_gan.item():.4f}"
            )
            writer.add_scalar("Loss/D_total", loss_D.item(), global_iter)
            writer.add_scalar("Loss/D_real", loss_D_real.item(), global_iter)
            writer.add_scalar("Loss/D_fake", loss_D_fake.item(), global_iter)

            writer.add_scalar("Loss/G_total", loss_G.item(), global_iter)
            writer.add_scalar("Loss/G_GAN", loss_G_gan.item(), global_iter)
            writer.add_scalar("Loss/G_L1", loss_G_l1.item(), global_iter)

            writer.add_scalar("LR/G", opt_G.param_groups[0]["lr"], global_iter)
            writer.add_scalar("LR/D", opt_D.param_groups[0]["lr"], global_iter)

        if global_iter % cfg["training"]["save_every_iterations"] == 0:
            torch.save(G.state_dict(), f"{cfg['training']['save_dir']}/G_iter{global_iter}.pth")
            torch.save(D.state_dict(), f"{cfg['training']['save_dir']}/D_iter{global_iter}.pth")


    torch.save(G.state_dict(), os.path.join(cfg["training"]["save_dir"], "G_final.pth"))
    torch.save(D.state_dict(), os.path.join(cfg["training"]["save_dir"], "D_final.pth"))

    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)
