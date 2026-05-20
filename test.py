# -*- coding: utf-8 -*-
import os
from pathlib import Path
from time import time
import argparse

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import savemat

from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam, calc_cc, calc_ssim, calc_uiqi
from data_loader import build_datasets
from network_localop import Net


def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('-arch', type=str, default='LocalOpNet_AELF')
    parser.add_argument('-dataset', type=str, default='Pavia',
                        choices=['Pavia', 'Houston2018', 'Chikusei'])

    # ===== 新增：统一数据根目录 =====
    parser.add_argument('--data_root', type=str, default='/vol/lh/HSMS/Datasets',
                        help='root directory of datasets')

    parser.add_argument('--scale_ratio', type=int, default=4)
    parser.add_argument('--n_select_bands', type=int, default=4)
    parser.add_argument('--pretrained_model_path', type=str, required=True)

    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--n_feats', type=int, default=64)
    parser.add_argument('--num_basis', type=int, default=8)

    # unified framework
    parser.add_argument('--model_variant', type=str, default='full',
                        choices=['global', 'local', 'full'],
                        help='global / local / full')

    # must keep consistent with training
    parser.add_argument('--use_global_delta', type=int, default=1,
                        help='1: use global operator + local delta; 0: local-only dynamic operator')

    args = parser.parse_args()
    return args


def dataset_bands(name: str) -> int:
    mapping = {"Pavia": 102, "Houston2018": 48, "Chikusei": 128}
    if name not in mapping:
        raise ValueError(f"Unknown dataset: {name}")
    return mapping[name]


def build_model(args):
    model = Net(
        inp_channels=args.n_bands,
        msi_channels=args.n_select_bands,
        n_feats=args.n_feats,
        num_basis=args.num_basis,
        scale=args.scale_ratio,
        model_variant=args.model_variant,
        use_global_delta=bool(args.use_global_delta)
    )
    return model


def save_rgb_image_highres(tensor, red, green, blue, save_path_svg, resize_shape=None):
    """
    tensor: [C,H,W] or squeezable to [C,H,W]
    red/green/blue: band indices
    """
    img = np.squeeze(tensor)
    if img.ndim != 3:
        raise ValueError(f"Expected [C,H,W], but got shape={img.shape}")

    img_red = img[red, :, :][:, :, np.newaxis]
    img_green = img[green, :, :][:, :, np.newaxis]
    img_blue = img[blue, :, :][:, :, np.newaxis]
    img_rgb = np.concatenate((img_blue, img_green, img_red), axis=2)

    img_rgb = 255 * (img_rgb - np.min(img_rgb)) / (np.max(img_rgb) - np.min(img_rgb) + 1e-8)
    img_rgb = img_rgb.astype(np.uint8)

    if resize_shape is not None:
        img_rgb = cv2.resize(img_rgb, resize_shape, interpolation=cv2.INTER_NEAREST)

    fig, ax = plt.subplots()
    ax.axis('off')
    ax.imshow(img_rgb)
    plt.savefig(save_path_svg, format='svg', bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

    return img_rgb


def save_mat(data, save_path, key):
    savemat(save_path, {key: data})


def save_difference_map(img1, img2, save_path, vmin=0, vmax=1):
    """
    img1, img2: uint8 RGB images [H,W,3]
    """
    diff = 10 * np.abs(img1.astype(np.float32) - img2.astype(np.float32))
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray_norm = gray_diff / 255.0

    plt.figure(figsize=(6, 5))
    im = plt.imshow(gray_norm, cmap='viridis', origin='upper', vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im)
    cbar.ax.tick_params(labelsize=14)

    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close()


def generate_sam_map(pred, ref, save_path, vmax=None, eps=1e-8, return_mean=True):
    """
    pred, ref: [H,W,C]
    """
    dot = np.sum(pred * ref, axis=2)
    pred_norm = np.linalg.norm(pred, axis=2)
    ref_norm = np.linalg.norm(ref, axis=2)
    cos = dot / (pred_norm * ref_norm + eps)
    cos = np.clip(cos, -1, 1)
    angle_rad = np.arccos(cos)
    angle_deg = np.degrees(angle_rad)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(angle_deg, cmap='viridis', origin='upper', vmin=0, vmax=vmax)
    cbar = plt.colorbar(im, label='Spectral Angle (°)')
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label('Spectral Angle (°)', fontsize=14)

    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, format='svg', bbox_inches='tight', transparent=True)
    plt.close()

    if return_mean:
        return angle_deg, np.mean(angle_deg)
    return angle_deg


def get_band_setting(dataset):
    if dataset == 'Pavia':
        return 50, 30, 15, 20, 0.5
    elif dataset == 'Chikusei':
        return 61, 41, 21, 8, 0.5
    elif dataset == 'Houston2018':
        return 29, 19, 9, 8, 0.3
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def build_arch_name(args):
    arch_name = f"{args.arch}_{args.model_variant}"
    if bool(args.use_global_delta):
        arch_name += "_gdelta"
    return arch_name


def main():
    args = args_parser()
    print(args)

    # ===== 修改：数据根目录改为可配置 =====
    args.root = str(Path(args.data_root) / args.dataset)
    args.n_bands = dataset_bands(args.dataset)

    _, test_list = build_datasets(
        args.root,
        args.dataset,
        args.image_size,
        args.n_select_bands,
        args.scale_ratio,
        data_root=args.data_root
    )

    model = build_model(args)

    if not os.path.isfile(args.pretrained_model_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.pretrained_model_path}")

    state = torch.load(args.pretrained_model_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(state, strict=False)

    print(f'[Info] Loaded checkpoint: {args.pretrained_model_path}')
    if len(missing) > 0:
        print('[Warn] Missing keys:')
        for k in missing:
            print('   ', k)
    if len(unexpected) > 0:
        print('[Warn] Unexpected keys:')
        for k in unexpected:
            print('   ', k)

    test_ref, test_lr, test_hr = test_list

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    ref = test_ref.float().detach().cpu()
    lr = test_lr.float().detach().to(device)
    hr = test_hr.float().detach().to(device)

    print()
    average_times = 10

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time()
    with torch.no_grad():
        for _ in range(average_times):
            out = model(lr, hr)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time()

    print('average times:', average_times)
    print('test time(s):', (t1 - t0) / average_times)
    print()

    arch_name = build_arch_name(args)

    print('Dataset:', args.dataset)
    print('Arch:', arch_name)
    print()

    ref = ref.detach().cpu().numpy()
    out = out.detach().cpu().numpy()

    psnr = calc_psnr(ref, out)
    rmse = calc_rmse(ref, out)
    ergas = calc_ergas(ref, out, args.scale_ratio)
    sam = calc_sam(ref, out)
    cc = calc_cc(ref, out)
    ssim = calc_ssim(ref, out)
    uiqi = calc_uiqi(ref, out)

    print('RMSE:   {:.6f};'.format(rmse))
    print('PSNR:   {:.6f};'.format(psnr))
    print('ERGAS:  {:.6f};'.format(ergas))
    print('CC:     {:.6f};'.format(cc))
    print('SAM:    {:.6f};'.format(sam))
    print('SSIM:   {:.6f};'.format(ssim))
    print('UIQI:   {:.6f};'.format(uiqi))

    red, green, blue, vmax_sam, vmax_dif = get_band_setting(args.dataset)

    save_path = os.path.join('./figs', args.dataset + '×' + str(args.scale_ratio))
    os.makedirs(save_path, exist_ok=True)

    # 1) save LR RGB
    lr_np = np.squeeze(test_lr.detach().cpu().numpy())
    _ = save_rgb_image_highres(
        lr_np, red, green, blue,
        os.path.join(save_path, f'{args.dataset}_lr.svg'),
        resize_shape=(out.shape[3], out.shape[2])
    )

    # 2) save output
    out_sq = np.squeeze(out)
    save_mat(out_sq, os.path.join(save_path, f'{args.dataset}_{arch_name}_output.mat'), 'output')
    out_img = save_rgb_image_highres(
        out_sq, red, green, blue,
        os.path.join(save_path, f'{args.dataset}_{arch_name}_out.svg')
    )

    # 3) save ref
    ref_sq = np.squeeze(ref)
    save_mat(ref_sq, os.path.join(save_path, f'{args.dataset}_ref.mat'), 'ref')
    ref_img = save_rgb_image_highres(
        ref_sq, red, green, blue,
        os.path.join(save_path, f'{args.dataset}_ref.svg')
    )

    # 4) save diff
    save_difference_map(
        out_img, ref_img,
        os.path.join(save_path, f'{args.dataset}_{arch_name}_out_dif.svg'),
        vmin=0, vmax=vmax_dif
    )

    # 5) save sam map
    _, out_sam_avg = generate_sam_map(
        out_sq.transpose(1, 2, 0),
        ref_sq.transpose(1, 2, 0),
        save_path=os.path.join(save_path, f'{args.dataset}_{arch_name}_out_sam.svg'),
        vmax=vmax_sam
    )

    print()
    print('sam_avg:   {:.6f};'.format(out_sam_avg))
    print('[Done] Test completed and all results saved!')
    print(f'[Save Dir] {save_path}')


if __name__ == '__main__':
    main()