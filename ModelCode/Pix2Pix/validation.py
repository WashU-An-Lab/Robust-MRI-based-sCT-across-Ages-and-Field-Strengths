import os
import glob
import yaml
import argparse
import numpy as np
import torch
import SimpleITK as sitk
import time

from monai.networks.nets import UNet


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_subjects(data_dir, mr_suffix, mask_suffix):
    mr_files = sorted(glob.glob(os.path.join(data_dir, f"*{mr_suffix}")))
    subjects = []

    for mr in mr_files:
        mask = mr.replace(mr_suffix, mask_suffix)
        if os.path.exists(mask):
            subjects.append({"mr": mr, "mask": mask})
        else:
            print(f"[Warning] Missing mask for {mr}")

    return subjects


def build_generator(cfg):
    return UNet(
        spatial_dims=3,
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        channels=tuple(cfg["model"]["channels"]),
        strides=tuple(cfg["model"]["strides"]),
        num_res_units=cfg["model"]["num_res_units"],
    )


def denormalize_ct(x, ct_mean, ct_std, norm_param):
    """
    If CT was normalized as:
        ct_norm = (ct_hu - ct_mean) / (norm_param * ct_std)
    then:
        ct_hu = ct_norm * norm_param * ct_std + ct_mean
    """
    return x * norm_param * ct_std + ct_mean


def pad_volume(vol, patch_size, pad_value=0):
    pz, px, py = patch_size
    hz, hx, hy = pz // 2, px // 2, py // 2

    vol_pad = np.pad(
        vol,
        ((hz, hz), (hx, hx), (hy, hy)),
        mode="constant",
        constant_values=pad_value,
    )

    return vol_pad, (hz, hx, hy)


def crop_patch(vol_pad, center, patch_size):
    z, x, y = center
    pz, px, py = patch_size
    hz, hx, hy = pz // 2, px // 2, py // 2

    return vol_pad[
        z - hz:z - hz + pz,
        x - hx:x - hx + px,
        y - hy:y - hy + py,
    ]


@torch.no_grad()
def predict_one_subject(
    G,
    mr_path,
    mask_path,
    output_path,
    cfg,
):
    device = torch.device(cfg["prediction"]["device"])
    G.eval()

    patch_size = tuple(cfg["prediction"]["patch_size"])
    step = tuple(cfg["prediction"]["step"])
    batch_size = cfg["prediction"]["batch_size"]

    mr_itk = sitk.ReadImage(mr_path)
    mask_itk = sitk.ReadImage(mask_path)

    mr = sitk.GetArrayFromImage(mr_itk).astype(np.float32)       # [Z, X, Y]
    mask = sitk.GetArrayFromImage(mask_itk).astype(np.float32)   # [Z, X, Y]

    # MR is already normalized. Do not normalize again.
    mr_pad, pad = pad_volume(
        mr,
        patch_size,
        pad_value=float(mr[0, 0, 0]),
    )
    mask_pad, _ = pad_volume(mask, patch_size, pad_value=0)

    hz, hx, hy = pad
    dimz, dimx, dimy = mr.shape
    pz, px, py = patch_size

    pred_pad = np.zeros_like(mr_pad, dtype=np.float32)
    weight_pad = np.zeros_like(mr_pad, dtype=np.float32)

    center_mask = np.zeros(patch_size, dtype=np.float32)
    z0, z1 = pz // 4, pz * 3 // 4
    x0, x1 = px // 4, px * 3 // 4
    y0, y1 = py // 4, py * 3 // 4
    center_mask[z0:z1, x0:x1, y0:y1] = 1.0

    centers = []

    for z in range(hz, hz + dimz, step[0]):
        for x in range(hx, hx + dimx, step[1]):
            for y in range(hy, hy + dimy, step[2]):
                if mask_pad[z, x, y] > 0:
                    centers.append((z, x, y))

    print(f"{os.path.basename(mr_path)}: {len(centers)} patches")

    for i in range(0, len(centers), batch_size):
        batch_centers = centers[i:i + batch_size]

        patches = []
        for c in batch_centers:
            patch = crop_patch(mr_pad, c, patch_size)
            patches.append(patch)

        patches = np.stack(patches, axis=0)[:, None]  # [B, 1, Z, X, Y]
        patches = torch.from_numpy(patches).float().to(device)
        # total_patch_time = time.time() - t0
        # print(f"Time taken for patch extraction and stacking: {total_patch_time:.2f} seconds")

        # t0 = time.time()
        fake_ct = G(patches)[:, 0].cpu().numpy()      # [B, Z, X, Y]
        # total_gpu_time = time.time() - t0
        # print(f"Time taken for GPU inference: {total_gpu_time:.2f} seconds")

        for j, c in enumerate(batch_centers):
            z, x, y = c
            z_start = z - pz // 2
            x_start = x - px // 2
            y_start = y - py // 2

            pred_pad[
                z_start:z_start + pz,
                x_start:x_start + px,
                y_start:y_start + py,
            ] += fake_ct[j] * center_mask

            weight_pad[
                z_start:z_start + pz,
                x_start:x_start + px,
                y_start:y_start + py,
            ] += center_mask

    pred_pad = pred_pad / (weight_pad + 1e-6)

    pred = pred_pad[
        hz:hz + dimz,
        hx:hx + dimx,
        hy:hy + dimy,
    ]

    # normalized outside mask
    pred[mask == 0] = 0

    pred_hu = denormalize_ct(
        pred,
        ct_mean=cfg["prediction"]["ct_mean"],
        ct_std=cfg["prediction"]["ct_std"],
        norm_param=cfg["prediction"]["norm_param"],
    )

    pred_hu[mask == 0] = cfg["prediction"]["outside_mask_hu"]

    out_itk = sitk.GetImageFromArray(pred_hu.astype(np.float32))
    out_itk.SetSpacing(mr_itk.GetSpacing())
    out_itk.SetOrigin(mr_itk.GetOrigin())
    out_itk.SetDirection(mr_itk.GetDirection())

    sitk.WriteImage(out_itk, output_path)
    # t1 = time.time()
    # print(f"Time taken for {os.path.basename(mr_path)}: {t1 - t0:.2f} seconds")

def validation(cfg):

    val_cfg = cfg["validation"]
    device = torch.device(val_cfg["device"])

    G = build_generator(cfg).to(device)

    subjects = make_subjects(
        val_cfg["input_dir"],
        cfg["data"]["mr_suffix"],
        cfg["data"]["mask_suffix"],
    )

    checkpoints = sorted(
        glob.glob(
            # os.path.join(
            #     val_cfg["checkpoint_dir"],
                val_cfg["checkpoint_pattern"]
            # )
        )
    )

    print(f"{len(checkpoints)} checkpoints found")

    for ckpt in checkpoints:

        ckpt_name = os.path.splitext(os.path.basename(ckpt))[0]
        iter = ckpt_name.split('iter')[-1]
        # if cfg["validation"]["check_interval"] is not None and int(iter) % cfg["validation"]["check_interval"] != 0:
        #     print(f"Skipping {ckpt_name} due to check_interval")
        #     continue
        # breakpoint()  # Debugging line; remove or comment out in production --- IGNORE ---
        # only run validation on checkpoints in the range of 100k to 200k iterations, 
        # and rename the final checkpoint to 'final' for easier reference

        if int(iter) in range(100000,200000,1000):
            output_dir = os.path.join(
                val_cfg["output_dir"],
                ckpt_name,
            )
            # breakpoint()  # Debugging line; remove or comment out in production --- IGNORE ---
            os.makedirs(output_dir, exist_ok=True)

            print(f"Running {ckpt_name}")

            checkpoint = torch.load(ckpt, map_location=device)
            G.load_state_dict(checkpoint)
            G.eval()

            for s in subjects:

                name = os.path.basename(
                    s["mr"]
                ).replace(
                    cfg["data"]["mr_suffix"],
                    val_cfg["output_suffix"]
                )

                output_path = os.path.join(output_dir, name)

                predict_one_subject(
                    G=G,
                    mr_path=s["mr"],
                    mask_path=s["mask"],
                    output_path=output_path,
                    cfg={"prediction": val_cfg},
                )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    validation(cfg)
