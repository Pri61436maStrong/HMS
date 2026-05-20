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