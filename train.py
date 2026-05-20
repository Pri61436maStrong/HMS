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