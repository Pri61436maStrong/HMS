# ========== 代码总架构 ==========
# 生成时间: /vol/lh/HSMS/Localop_V10/txt.py
# 排除的文件夹: __pycache__, .git, venv, .venv, node_modules, dist, build
# 目标文件类型: .py
# ================================

📦 项目结构
├── 📄 data_loader.py
├── 📄 main.py
├── 📄 metrics.py
├── 📄 network_localop.py
├── 📄 test.py
├── 📄 train.py
└── 📄 utils.py

================================================================================

# ==============================================================================
# 文件 1/7: metrics.py
# ==============================================================================

import torch
import numpy as np
from skimage.metrics import structural_similarity



def calc_ergas(img_tgt, img_fus, scale_ratio):
    img_tgt = np.squeeze(img_tgt)
    img_fus = np.squeeze(img_fus)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)

    rmse = np.mean((img_tgt-img_fus)**2, axis=1)
    rmse = rmse**0.5
    mean = np.mean(img_tgt, axis=1)

    ergas = np.mean((rmse/mean)**2)
    ergas = 100/scale_ratio*ergas**0.5

    return ergas

def calc_psnr(img_tgt, img_fus):
    mse = np.mean((img_tgt-img_fus)**2)
    img_max = np.max(img_tgt)
    psnr = 10*np.log10(img_max**2/mse)

    return psnr

def calc_rmse(img_tgt, img_fus):
    rmse = np.sqrt(np.mean((img_tgt-img_fus)**2))

    return rmse

def calc_sam(img_tgt, img_fus):
    img_tgt = np.squeeze(img_tgt)
    img_fus = np.squeeze(img_fus)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)
    img_tgt = img_tgt / np.max(img_tgt)
    img_fus = img_fus / np.max(img_fus)

    A = np.sqrt(np.sum(img_tgt**2, axis=0))
    B = np.sqrt(np.sum(img_fus**2, axis=0))
    AB = np.sum(img_tgt*img_fus, axis=0)

    sam = AB/(A*B)
    sam = np.arccos(sam)
    sam = np.mean(sam)*180/3.1415926535

    return sam

def calc_cc_cuda(H_ref, H_fuse):
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.view(N_spectral, -1)
    H_ref_reshaped = H_ref.view(N_spectral, -1)

    # Calculating mean value
    mean_fuse = torch.mean(H_fuse_reshaped, 1).unsqueeze(1)
    mean_ref = torch.mean(H_ref_reshaped, 1).unsqueeze(1)

    CC = torch.sum((H_fuse_reshaped- mean_fuse)*(H_ref_reshaped-mean_ref), 1)/torch.sqrt(torch.sum((H_fuse_reshaped- mean_fuse)**2, 1)*torch.sum((H_ref_reshaped-mean_ref)**2, 1))

    CC = torch.mean(CC)
    return CC

def calc_cc(H_ref, H_fuse):
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.reshape(N_spectral, -1)
    H_ref_reshaped = H_ref.reshape(N_spectral, -1)

    # Calculating mean value
    mean_fuse = np.mean(H_fuse_reshaped, 1)[:, np.newaxis]
    mean_ref = np.mean(H_ref_reshaped, 1)[:, np.newaxis]

    CC = np.sum((H_fuse_reshaped- mean_fuse)*(H_ref_reshaped-mean_ref), 1)/np.sqrt(np.sum((H_fuse_reshaped- mean_fuse)**2, 1)*np.sum((H_ref_reshaped-mean_ref)**2, 1))

    CC = np.mean(CC)
    return CC

def calc_uiqi(img_tgt, img_fus):
    """
    计算 UIQI（Universal Image Quality Index）
    输入：
        img_tgt: 原图，形状可为 (H, W) 或 (C, H, W)
        img_fus: 对比图（重建/融合图）
    输出：
        uiqi: 单个数值, 两个图像的整体UIQI评分
    """
    img_tgt = np.squeeze(img_tgt).astype(np.float64)
    img_fus = np.squeeze(img_fus).astype(np.float64)

    # 如果是多通道图像，转换为 (C, H*W)
    if img_tgt.ndim == 3:
        C, H, W = img_tgt.shape
        img_tgt = img_tgt.reshape(C, -1)
        img_fus = img_fus.reshape(C, -1)
    else:
        img_tgt = img_tgt.reshape(1, -1)
        img_fus = img_fus.reshape(1, -1)

    uiqi_all = []

    for i in range(img_tgt.shape[0]):
        x = img_tgt[i]
        y = img_fus[i]

        mean_x = np.mean(x)
        mean_y = np.mean(y)
        var_x = np.var(x)
        var_y = np.var(y)
        cov_xy = np.mean((x - mean_x) * (y - mean_y))

        numerator = 4 * cov_xy * mean_x * mean_y
        denominator = (var_x + var_y) * (mean_x**2 + mean_y**2) + 1e-8  # 避免除零
        uiqi = numerator / denominator
        uiqi_all.append(uiqi)

    return np.mean(uiqi_all)

def normalize_img(img):
    img_min = img.min()
    img_max = img.max()
    return (img - img_min) / (img_max - img_min + 1e-8)

def to_uint8(img):
    img = np.squeeze(img)  # 如果你图像有多余维度，先 squeeze 一下
    img_min = img.min()
    img_max = img.max()
    img_norm = (img - img_min) / (img_max - img_min + 1e-8)  # 归一化到 [0, 1]
    img_uint8 = (img_norm * 255).round().astype(np.uint8)   # 映射到 [0, 255]
    return img_uint8

def calc_ssim(img_tgt, img_fus, win_size=11 ):
    '''
    :param reference:
    :param target:
    :return:
    '''

    img_tgt = np.squeeze(img_tgt)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = np.squeeze(img_fus)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)
    # img_tgt = img_tgt.cpu().numpy()
    # img_fus = img_fus.cpu().numpy()
    
    img_tgt = to_uint8(img_tgt)
    img_fus = to_uint8(img_fus)
    ssim = structural_similarity(img_tgt, img_fus,win_size=win_size)

    return ssim

# ==============================================================================
# 文件 2/7: main.py
# ==============================================================================

# -*- coding: utf-8 -*-
import time
import random
import datetime
from pathlib import Path
import argparse

import numpy as np
import torch
import torch.nn as nn

from utils import initialize_logger, time2file_name
from data_loader import build_datasets
from train import train, validate, build_crop_coords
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
    parser.add_argument('--model_path', type=str, default='./checkpoints',
                        help='path for saving trained models')
    parser.add_argument('--pretrained_model_path', type=str, default=None)
    
    parser.add_argument('--crop_coord_dir', type=str, default='./crop_coords',
                    help='directory for saving/loading fixed crop coordinates')

    # unified framework
    parser.add_argument('--model_variant', type=str, default='full',
                        choices=['global', 'local', 'full'],
                        help='global / local / full')

    # global + local delta
    parser.add_argument('--use_global_delta', type=int, default=1,
                        help='1: use global operator + local delta; 0: local-only dynamic operator')

    # ===== original loss config =====
    parser.add_argument('--use_sam_loss', type=int, default=1,
                        help='1: add SAM loss')
    parser.add_argument('--lambda_sam', type=float, default=0.001,
                        help='weight of SAM loss')

    parser.add_argument('--use_msi_loss', type=int, default=0,
                        help='1: add MSI consistency loss with fixed real SRF')
    parser.add_argument('--lambda_msi', type=float, default=0.05,
                        help='weight of MSI consistency loss')


    # training settings
    parser.add_argument('--n_epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--n_feats', type=int, default=64)
    parser.add_argument('--num_basis', type=int, default=8)
    parser.add_argument('--seed', type=int, default=123)

    parser.add_argument('--log_every', type=int, default=100)
    parser.add_argument('--steps_per_epoch', type=int, default=64)

    args = parser.parse_args()
    return args


def dataset_bands(name: str) -> int:
    mapping = {"Pavia": 102, "Houston2018": 48, "Chikusei": 128}
    if name not in mapping:
        raise ValueError(f"Unknown dataset: {name}")
    return mapping[name]


def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args) -> torch.nn.Module:
    model = Net(
        inp_channels=args.n_bands,
        msi_channels=args.n_select_bands,
        n_feats=args.n_feats,
        num_basis=args.num_basis,
        scale=args.scale_ratio,
        model_variant=args.model_variant,
        use_global_delta=bool(args.use_global_delta)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def main():
    args = args_parser()
    print(args)

    set_seed(args.seed)
    
    # ===== 修改：数据根目录改为可配置 =====
    args.root = str(Path(args.data_root) / args.dataset)
    args.n_bands = dataset_bands(args.dataset)

    # train_list = [train_ref, train_lr, train_hr, srf_mat]
    # test_list  = [test_ref, test_lr, test_hr]
    train_list, test_list = build_datasets(
        args.root,
        args.dataset,
        args.image_size,
        args.n_select_bands,
        args.scale_ratio,
        data_root=args.data_root
    )

    model = build_model(args)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss().cuda()

    num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Info] Model size: {num_params_m:.3f}M")

    timestamp = time2file_name(str(datetime.datetime.now()))
    arch_name = f"{args.arch}_{args.model_variant}"
    if bool(args.use_global_delta):
        arch_name += "_gdelta"
    if bool(args.use_sam_loss):
        arch_name += "_sam"
    if bool(args.use_msi_loss):
        arch_name += "_msi"

    out_dir = Path(args.model_path) / arch_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = initialize_logger(str(out_dir / "train.log"))

    logger.info("========== Experiment Args ==========")
    print(timestamp)
    for k, v in vars(args).items():
        logger.info(f"{k:35s}: {v}")
    logger.info("====================================")

    # resume
    if args.pretrained_model_path is not None and Path(args.pretrained_model_path).is_file():
        state = torch.load(args.pretrained_model_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        print(f"[Info] Loaded checkpoint: {args.pretrained_model_path}")

        rmse, psnr, ergas, sam = validate(test_list, args.scale_ratio, model)
        print(f"[Resume Init] rmse:{rmse:.4f} psnr:{psnr:.4f} ergas:{ergas:.4f} sam:{sam:.4f}")

    # initial evaluation
    rmse, best_psnr, ergas, sam = validate(test_list, args.scale_ratio, model)
    print(f"[Init Eval] rmse:{rmse:.4f} psnr:{best_psnr:.4f} ergas:{ergas:.4f} sam:{sam:.4f}")
    
    crop_coord_dir = Path(args.crop_coord_dir)
    crop_coord_dir.mkdir(parents=True, exist_ok=True)

    crop_file = crop_coord_dir / (
        f"crop_coords_"
        f"{args.dataset}_"
        f"x{args.scale_ratio}_"
        f"patch{args.image_size}_"
        f"seed{args.seed}_"
        f"epochs{args.n_epochs}_"
        f"steps{args.steps_per_epoch}.npy"
    )

    if crop_file.is_file():
        crop_coords = np.load(crop_file)
        crop_coords = [tuple(coord) for coord in crop_coords]
        print(f"[Info] Loaded fixed crop coords: {crop_file}")
    else:
        crop_coords = build_crop_coords(
            train_ref=train_list[0],
            image_size=args.image_size,
            n_epochs=args.n_epochs,
            steps_per_epoch=args.steps_per_epoch,
            seed=args.seed
        )

        np.save(crop_file, np.array(crop_coords, dtype=np.int32))
        print(f"[Info] Saved fixed crop coords: {crop_file}")

    print(f"[Info] Total fixed crop coords: {len(crop_coords)}")
    print("[Info] First 5 crop coords:", crop_coords[:5])

    print("[Info] Start Training")
    best_epoch = -1
    t0 = time.time()

    for epoch in range(args.n_epochs):
        print(f"[Train] Epoch {epoch}")

        loss_info = train(
            train_list=train_list,
            image_size=args.image_size,
            scale_ratio=args.scale_ratio,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            epoch=epoch,
            n_epochs=args.n_epochs,
            args=args,
            crop_coords=crop_coords
        )

        rmse, psnr, ergas, sam = validate(test_list, args.scale_ratio, model)
        print(
            f"[Val] total:{loss_info['total']:.6f} "
            f"l1:{loss_info['l1']:.6f} "
            f"sam_loss:{loss_info.get('sam_loss', 0.0):.6f} "
            f"msi_loss:{loss_info.get('msi_loss', 0.0):.6f} "
            f"rmse:{rmse:.4f} psnr:{psnr:.4f} ergas:{ergas:.4f} sam:{sam:.4f} best:{best_psnr:.4f}"
        )

        if epoch % args.log_every == 0:
            logger.info(
                f"Epoch [{epoch}/{args.n_epochs}] "
                f"total:{loss_info['total']:.6f} "
                f"l1:{loss_info['l1']:.6f} "
                f"sam_loss:{loss_info.get('sam_loss', 0.0):.6f} "
                f"msi_loss:{loss_info.get('msi_loss', 0.0):.6f} "
                f"rmse:{rmse:.6f} psnr:{psnr:.6f} "
                f"ergas:{ergas:.6f} sam:{sam:.6f} best:{best_psnr:.6f}"
            )
        
        if psnr > best_psnr:
            best_psnr = psnr
            best_epoch = epoch

            best_ckpt = out_dir / "best.pth"
            torch.save(model.state_dict(), best_ckpt)
            print(f"[Save Best] {best_ckpt}")

    elapsed = time.time() - t0
    print(f"[Done] best_psnr:{best_psnr:.4f} at epoch {best_epoch} | time(s): {elapsed:.1f}")
    print(f"[Info] Model size: {num_params_m:.3f}M")


if __name__ == "__main__":
    main()

# ==============================================================================
# 文件 3/7: test.py
# ==============================================================================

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

# ==============================================================================
# 文件 4/7: data_loader.py
# ==============================================================================

# -*- coding: utf-8 -*-

import os
import cv2
import torch
import numpy as np
import scipy.io as scio
import pandas as pd
import h5py
from scipy.interpolate import interp1d



def load_srf_from_txt(filepath):
    """
    从 Excel 中读取 SRF
    默认第 0 列是波长，第 2 列开始是 MSI 各通道响应
    """
    df = pd.read_excel(filepath, header=None).dropna()
    wavelengths_nm = df.iloc[:, 0].values

    srf_list = []
    for i in range(2, df.shape[1]):   # pan:1; msi:2-5
        srf_list.append({
            "wavelengths": wavelengths_nm.astype(np.float32),
            "responses": df.iloc[:, i].values.astype(np.float32)
        })
    return srf_list


def build_srf_matrix(hsi_wavelengths, srf_list):
    """
    将真实 SRF 离散到当前 HSI 波段上，得到固定投影矩阵

    输入:
        hsi_wavelengths: [C_hsi]
        srf_list: list，每个元素含
            - "wavelengths"
            - "responses"

    返回:
        srf_mat: [C_msi, C_hsi]
    """
    mats = []
    for srf in srf_list:
        interp_func = interp1d(
            srf["wavelengths"],
            srf["responses"],
            kind="linear",
            bounds_error=False,
            fill_value=0
        )
        weights = interp_func(hsi_wavelengths).astype(np.float32)

        if np.sum(weights) == 0:
            print("[Warn] One SRF channel has no overlap with HSI wavelengths. Use zeros.")
            weights = np.zeros_like(weights, dtype=np.float32)
        else:
            weights = weights / (np.sum(weights) + 1e-12)

        mats.append(weights)

    srf_mat = np.stack(mats, axis=0).astype(np.float32)   # [C_msi, C_hsi]
    return srf_mat


def generate_MSI(hsi_cube, hsi_wavelengths, srf_list):
    """
    用真实 SRF 从 HSI 合成 MSI

    hsi_cube: [H, W, B]
    hsi_wavelengths: [B]
    return:
        msi_cube: [H, W, N]
    """
    H, W, B = hsi_cube.shape
    N = len(srf_list)
    msi_cube = np.zeros((H, W, N), dtype=np.float32)

    for i, srf in enumerate(srf_list):
        interp_func = interp1d(
            srf["wavelengths"],
            srf["responses"],
            kind="linear",
            bounds_error=False,
            fill_value=0
        )
        weights = interp_func(hsi_wavelengths).astype(np.float32)

        if np.sum(weights) == 0:
            print(f"[Warn] There is no overlap between the SRF and HSI bands of channel {i}! Return to 0")
            continue

        weights /= (np.sum(weights) + 1e-12)
        msi_cube[:, :, i] = np.tensordot(hsi_cube, weights, axes=([2], [0]))

    return msi_cube


def _load_mat_auto(filepath, key):
    """
    自动兼容：
    - 普通 mat: scipy.io.loadmat
    - MATLAB v7.3 mat: h5py
    """
    try:
        data = scio.loadmat(filepath)
        if key not in data:
            raise KeyError(f"Key '{key}' not found in {filepath}. Available keys: {list(data.keys())}")
        arr = data[key]
        return np.array(arr, dtype=np.float32)
    except NotImplementedError:
        with h5py.File(filepath, 'r') as f:
            if key not in f:
                raise KeyError(f"Key '{key}' not found in {filepath}. Available keys: {list(f.keys())}")
            arr = np.array(f[key], dtype=np.float32)
        return arr


def _ensure_hwc(img, expected_bands=None):
    """
    将读出的高光谱数据整理为 (H, W, C)

    常见输入可能是：
    - (H, W, C)
    - (C, H, W)
    - 其他三维排列
    """
    img = np.array(img, dtype=np.float32)

    if img.ndim != 3:
        raise ValueError(f"Expected a 3D hyperspectral cube, but got shape={img.shape}")

    # 情况1：已经是 HWC
    if expected_bands is not None and img.shape[2] == expected_bands:
        return img

    # 情况2：是 CHW -> HWC
    if expected_bands is not None and img.shape[0] == expected_bands:
        return np.transpose(img, (1, 2, 0))

    # 兜底：最像光谱维的轴移到最后
    candidate_axis = int(np.argmin(img.shape))
    if candidate_axis == 0:
        img = np.transpose(img, (1, 2, 0))
    elif candidate_axis == 1:
        img = np.transpose(img, (0, 2, 1))

    return img.astype(np.float32)


def _load_hsi_cube(root, dataset):
    """
    返回:
        img: [H, W, C]
        wavenumbers: [C]
    """
    if dataset == 'Pavia':
        filepath = os.path.join(root, 'Pavia.mat')
        img = _load_mat_auto(filepath, 'pavia')
        img = _ensure_hwc(img, expected_bands=102)
        wavenumbers = np.linspace(430, 860, 102, dtype=np.float32)

    elif dataset == 'Houston2018':
        filepath = os.path.join(root, 'Houston2018.mat')
        img = _load_mat_auto(filepath, 'Houston2018')
        img = _ensure_hwc(img, expected_bands=48)
        wavenumbers = np.linspace(380, 1050, 48, dtype=np.float32)

    elif dataset == 'Chikusei':
        filepath = os.path.join(root, 'Chikusei.mat')
        img = _load_mat_auto(filepath, 'chikusei')
        img = _ensure_hwc(img, expected_bands=128)
        wavenumbers = np.linspace(343, 1018, 128, dtype=np.float32)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return img.astype(np.float32), wavenumbers


def build_datasets(root, dataset, size, n_select_bands, scale_ratio, data_root=None):
    """
    返回:
        train_list = [train_ref, train_lr, train_hr, srf_mat]
        test_list  = [test_ref,  test_lr,  test_hr]
    """
    img, wavenumbers = _load_hsi_cube(root, dataset)

    # ===== 修改：SRF 文件也从统一 data_root 下读取 =====
    if data_root is None:
        data_root = './Datasets'
    srf_path = os.path.join(data_root, 'GF-2-PMS-1.xls')
    if not os.path.isfile(srf_path):
        raise FileNotFoundError(f"SRF file not found: {srf_path}")

    srf_list = load_srf_from_txt(srf_path)
    srf_mat = build_srf_matrix(wavenumbers, srf_list)   # [C_msi, C_hsi]

    print('[Info] HSI shape:', img.shape)
    print('[Info] SRF matrix path:', srf_path)
    print('[Info] SRF matrix shape:', srf_mat.shape)

    max_v = np.max(img)
    min_v = np.min(img)
    img = 255.0 * ((img - min_v) / (max_v - min_v + 1e-8))
    img = img.astype(np.float32)

    # 保证空间尺寸可被 scale_ratio 整除
    w_edge = img.shape[0] // scale_ratio * scale_ratio - img.shape[0]
    h_edge = img.shape[1] // scale_ratio * scale_ratio - img.shape[1]
    w_edge = -1 if w_edge == 0 else w_edge
    h_edge = -1 if h_edge == 0 else h_edge
    img = img[:w_edge, :h_edge, :]

    # 中心区域做测试
    width, height, n_bands = img.shape
    w_str = (width - size) // 2
    h_str = (height - size) // 2
    w_end = w_str + size
    h_end = h_str + size
    img_copy = img.copy()

    # test sample
    test_ref = img_copy[w_str:w_end, h_str:h_end, :].copy()
    test_lr = cv2.GaussianBlur(test_ref, (7, 7), 2)
    test_lr = cv2.resize(test_lr, (size // scale_ratio, size // scale_ratio))
    test_hr = generate_MSI(test_ref, wavenumbers, srf_list)

    # training sample
    img[w_str:w_end, h_str:h_end, :] = 0
    train_ref = img
    train_lr = cv2.GaussianBlur(train_ref, (7, 7), 2)
    train_lr = cv2.resize(
        train_lr,
        (train_lr.shape[1] // scale_ratio, train_lr.shape[0] // scale_ratio)
    )
    train_hr = generate_MSI(train_ref, wavenumbers, srf_list)

    # to tensor
    train_ref = torch.from_numpy(train_ref).permute(2, 0, 1).unsqueeze(dim=0).float()
    train_lr  = torch.from_numpy(train_lr).permute(2, 0, 1).unsqueeze(dim=0).float()
    train_hr  = torch.from_numpy(train_hr).permute(2, 0, 1).unsqueeze(dim=0).float()
    srf_mat   = torch.from_numpy(srf_mat).float()   # [C_msi, C_hsi]

    test_ref  = torch.from_numpy(test_ref).permute(2, 0, 1).unsqueeze(dim=0).float()
    test_lr   = torch.from_numpy(test_lr).permute(2, 0, 1).unsqueeze(dim=0).float()
    test_hr   = torch.from_numpy(test_hr).permute(2, 0, 1).unsqueeze(dim=0).float()

    return [train_ref, train_lr, train_hr, srf_mat], [test_ref, test_lr, test_hr]

# ==============================================================================
# 文件 5/7: train.py
# ==============================================================================

# -*- coding: utf-8 -*-
import random
import torch
import torch.nn.functional as F

from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam


# =========================================================
# 基础工具
# =========================================================
def sam_loss(pred, target, eps=1e-8):
    """
    pred, target: [B, C, H, W]
    """
    pred = pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1])
    target = target.permute(0, 2, 3, 1).reshape(-1, target.shape[1])

    pred_norm = torch.norm(pred, dim=1) + eps
    target_norm = torch.norm(target, dim=1) + eps
    cos = torch.sum(pred * target, dim=1) / (pred_norm * target_norm)
    cos = torch.clamp(cos, -1 + eps, 1 - eps)
    return torch.mean(torch.acos(cos))


def project_hsi_to_msi(hsi, srf):
    """
    用固定真实 SRF 矩阵将 HSI 投影到 MSI

    hsi: [B, C_hsi, H, W]
    srf: [C_msi, C_hsi]
    return: [B, C_msi, H, W]
    """
    return torch.einsum('mc,bchw->bmhw', srf, hsi)


def build_crop_coords(train_ref, image_size, n_epochs, steps_per_epoch, seed=123):
    """
    生成固定 crop 坐标序列，并返回 [(top, left), ...]
    """
    _, _, H, W = train_ref.shape
    patch = image_size

    rng = random.Random(seed)

    crop_coords = []
    total_steps = n_epochs * steps_per_epoch

    for _ in range(total_steps):
        top = rng.randint(0, H - patch)
        left = rng.randint(0, W - patch)
        crop_coords.append((top, left))

    return crop_coords

def random_crop_pair(train_ref, train_lr, train_hr, image_size, scale_ratio):
    """
    从整幅训练图中随机裁 patch

    train_ref: GT-HSI  [1, C_hsi, H, W]
    train_lr : LR-HSI  [1, C_hsi, H/scale, W/scale]
    train_hr : HR-MSI  [1, C_msi, H, W]
    """
    _, _, H, W = train_ref.shape
    patch = image_size
    scale = scale_ratio
    lr_patch_size = patch // scale

    top = random.randint(0, H - patch)
    left = random.randint(0, W - patch)

    lr_top = top // scale
    lr_left = left // scale

    gt_patch = train_ref[:, :, top:top + patch, left:left + patch]
    hr_patch = train_hr[:, :, top:top + patch, left:left + patch]
    lr_patch = train_lr[:, :, lr_top:lr_top + lr_patch_size, lr_left:lr_left + lr_patch_size]

    return gt_patch, lr_patch, hr_patch

def crop_pair_by_coord(train_ref, train_lr, train_hr, image_size, scale_ratio, top, left):
    """
    根据固定坐标裁剪 patch
    """
    patch = image_size
    scale = scale_ratio
    lr_patch_size = patch // scale

    lr_top = top // scale
    lr_left = left // scale

    gt_patch = train_ref[:, :, top:top + patch, left:left + patch]
    hr_patch = train_hr[:, :, top:top + patch, left:left + patch]
    lr_patch = train_lr[:, :, lr_top:lr_top + lr_patch_size, lr_left:lr_left + lr_patch_size]

    return gt_patch, lr_patch, hr_patch

# =========================================================
# 训练 / 验证
# =========================================================
def train(train_list,
          image_size,
          scale_ratio,
          model,
          optimizer,
          criterion,
          epoch,
          n_epochs,
          args=None,
          crop_coords=None):
    """
    train_list:
        train_ref: GT-HSI
        train_lr : LR-HSI
        train_hr : HR-MSI
        srf_mat  : fixed SRF projection matrix [C_msi, C_hsi]
    """
    model.train()

    train_ref, train_lr, train_hr, srf_mat = train_list
    device = next(model.parameters()).device

    train_ref = train_ref.float().to(device)
    train_lr = train_lr.float().to(device)
    train_hr = train_hr.float().to(device)
    srf_mat = srf_mat.float().to(device)

    # 可按需要改成 args.steps_per_epoch
    steps_per_epoch = getattr(args, "steps_per_epoch", 200)

    total_loss_meter = 0.0
    l1_loss_meter = 0.0
    sam_loss_meter = 0.0
    msi_loss_meter = 0.0

    # ====================== 移到这里！每个 epoch 打印一次 ======================
    crop_mode = "固定裁剪模式" if crop_coords is not None else "随机裁剪模式"
    print(f"[Info] Crop mode: {crop_mode}")

    for step in range(steps_per_epoch):
        if crop_coords is not None:
            global_step = epoch * steps_per_epoch + step

            if global_step >= len(crop_coords):
                raise IndexError(
                    f"crop_coords length is not enough: "
                    f"global_step={global_step}, len(crop_coords)={len(crop_coords)}"
                )

            top, left = crop_coords[global_step]

            gt_patch, lr_patch, hr_patch = crop_pair_by_coord(
                train_ref=train_ref,
                train_lr=train_lr,
                train_hr=train_hr,
                image_size=image_size,
                scale_ratio=scale_ratio,
                top=top,
                left=left
            )
        else:
            gt_patch, lr_patch, hr_patch = random_crop_pair(
                train_ref, train_lr, train_hr, image_size, scale_ratio
            )

        pred = model(lr_patch, hr_patch)

        loss_l1 = criterion(pred, gt_patch)
        loss = loss_l1

        if args is not None and bool(args.use_sam_loss):
            loss_sam = sam_loss(pred, gt_patch)
            loss = loss + args.lambda_sam * loss_sam
        else:
            loss_sam = torch.tensor(0.0, device=device)

        if args is not None and bool(args.use_msi_loss):
            # 使用固定真实 SRF 做物理一致性约束
            msi_pred = project_hsi_to_msi(pred, srf_mat)
            loss_msi = F.l1_loss(msi_pred, hr_patch)
            loss = loss + args.lambda_msi * loss_msi
        else:
            loss_msi = torch.tensor(0.0, device=device)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss_meter += loss.item()
        l1_loss_meter += loss_l1.item()
        sam_loss_meter += loss_sam.item()
        msi_loss_meter += loss_msi.item()

    info = {
        'total': total_loss_meter / steps_per_epoch,
        'l1': l1_loss_meter / steps_per_epoch,
        'sam_loss': sam_loss_meter / steps_per_epoch,
        'msi_loss': msi_loss_meter / steps_per_epoch
    }
    return info


@torch.no_grad()
def validate(test_list, scale_ratio, model):
    """
    test_list:
        test_ref: GT-HSI
        test_lr : LR-HSI
        test_hr : HR-MSI
    """
    model.eval()
    device = next(model.parameters()).device

    test_ref, test_lr, test_hr = test_list
    ref = test_ref.float().to(device)
    lr = test_lr.float().to(device)
    hr = test_hr.float().to(device)

    out = model(lr, hr)

    ref_np = ref.detach().cpu().numpy()
    out_np = out.detach().cpu().numpy()

    rmse = calc_rmse(ref_np, out_np)
    psnr = calc_psnr(ref_np, out_np)
    ergas = calc_ergas(ref_np, out_np, scale_ratio)
    sam = calc_sam(ref_np, out_np)

    return rmse, psnr, ergas, sam

# ==============================================================================
# 文件 6/7: utils.py
# ==============================================================================

import os
import torch
import torch
from torch.autograd import Variable 
import logging


def time2file_name(time):
    year = time[0:4]
    month = time[5:7]
    day = time[8:10]
    hour = time[11:13]
    minute = time[14:16]
    second = time[17:19]
    time_filename = year + '_' + month + '_' + day + '_' + hour + '_' + minute + '_' + second
    return time_filename

def initialize_logger(file_dir):
    logger = logging.getLogger()
    fhandler = logging.FileHandler(filename=file_dir, mode='a')
    formatter = logging.Formatter('%(asctime)s - %(message)s', "%Y-%m-%d %H:%M:%S")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)
    return logger


# ==============================================================================
# 文件 7/7: network_localop.py
# ==============================================================================

# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


# =========================================
# 基础模块
# =========================================
class ResidualBlock(nn.Module):
    def __init__(self, n_feats):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
        )

    def forward(self, x):
        return x + self.body(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


class ResAttentionBlock(nn.Module):
    def __init__(self, n_feats, reduction=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
        )
        self.ca = ChannelAttention(n_feats, reduction=reduction)

    def forward(self, x):
        res = self.body(x)
        res = self.ca(res)
        return x + res


# =========================================
# 全局 / 局部算子
# =========================================
class GlobalOperator(nn.Module):
    """
    全局固定谱恢复算子:
        z_global = F_g * msi
    F_g: [C_hsi, C_msi]
    """
    def __init__(self, msi_channels=4, hsi_channels=31):
        super().__init__()
        self.F_g = nn.Parameter(torch.randn(hsi_channels, msi_channels) * 0.02)

    def forward(self, msi):
        # msi: [B, C_msi, H, W]
        # out: [B, C_hsi, H, W]
        z_global = torch.einsum('cm,bmhw->bchw', self.F_g, msi)
        return z_global


class LocalOperatorMixer(nn.Module):
    """
    局部动态谱恢复算子:
        DeltaF(x,y) = sum_k alpha_k(x,y) * F_k
        z_delta = DeltaF(x,y) * msi(x,y)

    basis_F: [K, C_hsi, C_msi]
    alpha:   [B, K, H, W]
    msi:     [B, C_msi, H, W]
    """
    def __init__(self, msi_channels=4, hsi_channels=31, num_basis=8):
        super().__init__()
        self.num_basis = num_basis
        self.basis_F = nn.Parameter(
            torch.randn(num_basis, hsi_channels, msi_channels) * 0.02
        )

    def forward(self, msi, alpha):
        z_delta = torch.einsum('bkhw,kcm,bmhw->bchw', alpha, self.basis_F, msi)
        return z_delta


# =========================================
# 共享编码器 / refine
# =========================================
class SharedFeatureEncoder(nn.Module):
    """
    输入: [上采样HSI, HR-MSI]
    输出: 融合特征 feat
    """
    def __init__(self, inp_channels=31, msi_channels=4, n_feats=64):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(inp_channels + msi_channels, n_feats, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

        self.body = nn.Sequential(
            ResAttentionBlock(n_feats),
            ResAttentionBlock(n_feats),
            ResAttentionBlock(n_feats),
            ResAttentionBlock(n_feats),
        )

    def forward(self, hr_hsi_up, hr_msi):
        feat_in = torch.cat([hr_hsi_up, hr_msi], dim=1)
        feat = self.head(feat_in)
        feat = self.body(feat)
        return feat


class RefineHead(nn.Module):
    """
    完整版 refine 头
    """
    def __init__(self, inp_channels=31, n_feats=64):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(inp_channels * 3 + n_feats, n_feats, 3, 1, 1),
            nn.ReLU(inplace=True),
            ResidualBlock(n_feats),
            ResidualBlock(n_feats),
            nn.Conv2d(n_feats, inp_channels, 3, 1, 1),
        )

    def forward(self, init, hr_hsi_up, z_map, feat):
        refine_in = torch.cat([init, hr_hsi_up, z_map, feat], dim=1)
        residual = self.refine(refine_in)
        return residual


# =========================================
# 主网络：支持 global / local / full
# 同时支持 use_global_delta
# =========================================
class Net(nn.Module):
    """
    model_variant:
        - global: 全局固定算子版
        - local : 局部动态算子版
        - full  : 局部动态算子 + refine 完整版

    use_global_delta:
        - True : F(x,y) = F_g + DeltaF(x,y)
        - False: F(x,y) = DeltaF(x,y)
    """
    def __init__(self,
                 inp_channels=31,
                 msi_channels=4,
                 n_feats=64,
                 num_basis=8,
                 scale=4,
                 model_variant='full',
                 use_global_delta=True):
        super(Net, self).__init__()
        assert model_variant in ['global', 'local', 'full']
        self.model_variant = model_variant
        self.use_global_delta = use_global_delta
        self.scale = scale

        self.bicubicsample = nn.Upsample(
            scale_factor=scale,
            mode='bicubic',
            align_corners=False
        )

        # 全局固定算子
        self.global_operator = GlobalOperator(
            msi_channels=msi_channels,
            hsi_channels=inp_channels
        )

        # local / full 共用部分
        if self.model_variant in ['local', 'full']:
            self.encoder = SharedFeatureEncoder(
                inp_channels=inp_channels,
                msi_channels=msi_channels,
                n_feats=n_feats
            )

            self.alpha_feat_enhance = nn.Sequential(
                nn.Conv2d(n_feats, n_feats, 3, 1, 1),
                nn.ReLU(inplace=True),
                CBAMBlock(n_feats, reduction=16, spatial_kernel=7),
                nn.Conv2d(n_feats, n_feats, 3, 1, 1),
                nn.ReLU(inplace=True),
            )

            self.alpha_head = nn.Sequential(
                nn.Conv2d(n_feats, n_feats, 3, 1, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(n_feats, num_basis, 1, 1, 0),
            )

            self.spec_gate = nn.Sequential(
                nn.Conv2d(n_feats, n_feats // 2, 3, 1, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(n_feats // 2, 1, 1, 1, 0),
                nn.Sigmoid()
            )

            self.local_operator = LocalOperatorMixer(
                msi_channels=msi_channels,
                hsi_channels=inp_channels,
                num_basis=num_basis
            )

            self.z_dyn_refine = nn.Sequential(
                nn.Conv2d(inp_channels, inp_channels, 3, 1, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(inp_channels, inp_channels, 3, 1, 1),
            )

        # full 才有 refine
        if self.model_variant == 'full':
            self.refine_head = RefineHead(
                inp_channels=inp_channels,
                n_feats=n_feats
            )

    def forward(self, lr_hsi, hr_msi):
        # 1) bicubic 粗初始化
        hr_hsi_up = self.bicubicsample(lr_hsi)

        # global 模型
        if self.model_variant == 'global':
            z_global = self.global_operator(hr_msi)
            out = hr_hsi_up + z_global
            return out

        # 2) 特征提取
        feat = self.encoder(hr_hsi_up, hr_msi)

        # 3) 预测局部专家权重
        alpha_feat = self.alpha_feat_enhance(feat)
        alpha_logits = self.alpha_head(alpha_feat)
        alpha = torch.softmax(alpha_logits, dim=1)

        # 4) 全局 + 局部增量 / 纯局部增量
        if self.use_global_delta:
            z_global = self.global_operator(hr_msi)
            z_delta = self.local_operator(hr_msi, alpha)
            z_dyn = z_global + z_delta
        else:
            z_dyn = self.local_operator(hr_msi, alpha)

        z_dyn = self.z_dyn_refine(z_dyn)

        # 5) 门控融合
        gate = self.spec_gate(feat)
        init = hr_hsi_up + gate * z_dyn

        if self.model_variant == 'local':
            return init

        # 6) 完整版 refine
        residual = self.refine_head(init, hr_hsi_up, z_dyn, feat)
        out = init + residual
        return out


if __name__ == "__main__":
    for variant in ['global', 'local', 'full']:
        model = Net(
            inp_channels=31,
            msi_channels=4,
            n_feats=64,
            num_basis=8,
            scale=4,
            model_variant=variant,
            use_global_delta=True
        )
        lr = torch.randn(1, 31, 16, 16)
        msi = torch.randn(1, 4, 64, 64)
        out = model(lr, msi)
        print(variant, out.shape)