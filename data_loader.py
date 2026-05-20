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