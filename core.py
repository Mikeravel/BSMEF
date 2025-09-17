# -*- coding: utf-8 -*-
"""
BSMEF: Optimized multi-exposure image fusion using B-splines and Mamba
PyTorch Implementation

This file contains the core implementation of the BSMEF model architecture,
based on the descriptions and diagrams in the paper.
"""
import torch
import torch.nn as nn
import torch.fft
from torchvision.ops import DeformConv2d
from mamba_ssm import Mamba

# 注意：DeformConv2d 需要一个偏移量（offset），通常由另一个卷积层生成。
# 为了简化实现，我们创建一个包装器来自动处理这个问题。
class DeformConv2dPack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size, kernel_size=kernel_size, stride=stride, padding=padding)
        self.deform_conv = DeformConv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        offset = self.offset_conv(x)
        return self.deform_conv(x, offset)

# 根据图 4 右侧的 DBSFuse 结构
class DBSLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1)
        )
        self.path2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )
        self.fusion = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x):
        out1 = self.path1(x)
        out2 = self.path2(x)
        out = torch.cat([out1, out2], dim=1)
        return self.fusion(out)

# 根据图 3 的 DBSBlock 结构
class DBSBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 论文中 B-Spline 的作用是平滑非线性变换，这里用 Deformable Conv 和 GELU 模拟其效果
        # Deformable Conv 适应几何形变，GELU 提供平滑非线性
        self.dbs_layer1 = DBSLayer(in_channels)
        self.norm1 = nn.LayerNorm([in_channels, 256, 256]) # 假设输入尺寸
        self.dcn = DeformConv2dPack(in_channels, in_channels, kernel_size=1)
        self.act = nn.GELU()
        
        self.dbs_layer2 = DBSLayer(in_channels)
        self.norm2 = nn.LayerNorm([in_channels, 256, 256])
        self.dropout = nn.Dropout(0.1)
        
        self.conv_out = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        x_res = x
        x = self.dbs_layer1(x)
        x = self.norm1(x)
        x = self.dcn(x)
        x = self.act(x)
        
        x = self.dbs_layer2(x)
        x = self.norm2(x)
        x = self.dropout(x)
        
        return self.conv_out(x + x_res)

# 根据图 3 的 MaE (Mamba Enhancement) 模块
class MaEModule(nn.Module):
    def __init__(self, channels, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.pre_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.LayerNorm([channels, 256, 256]) # 假设尺寸
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Mamba 需要 (B, L, D) 格式的输入
        self.mamba = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        
        self.post_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.LayerNorm([channels, 256, 256]) # 假设尺寸
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x_pre = self.pre_conv(x)
        
        # 准备 Mamba 输入
        x_mamba_in = x_pre.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x_mamba_out = self.mamba(x_mamba_in)
        
        # 恢复图像格式
        x_out = x_mamba_out.reshape(b, h, w, c).permute(0, 3, 1, 2)
        
        x_out = self.post_conv(x_out)
        return x_out

# 根据图 5 的 AttModule
class AttModule(nn.Module):
    def __init__(self, channel):
        super().__init__()
        # Channel Attention
        self.avg_pool_c = nn.AdaptiveAvgPool2d(1)
        self.fc_c = nn.Sequential(
            nn.Conv2d(channel, channel // 4, 1, bias=False),
            nn.PReLU(),
            nn.Conv2d(channel // 4, channel, 1, bias=False),
        )
        # Spatial Attention
        self.avg_pool_s = nn.AdaptiveAvgPool2d(1)
        self.max_pool_s = nn.AdaptiveMaxPool2d(1)
        self.fc_s = nn.Sequential(
            nn.Conv2d(2, 1, 1, bias=False),
            nn.Sigmoid()
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Channel Attention
        b, c, _, _ = x.size()
        y_c = self.avg_pool_c(x)
        y_c = self.fc_c(y_c)
        x = x * self.sigmoid(y_c)
        
        # Spatial Attention
        avg_out = self.avg_pool_s(x)
        max_out = self.max_pool_s(x)
        y_s = torch.cat([avg_out, max_out], dim=1)
        y_s = self.fc_s(y_s)
        x = x * y_s
        return x

# 根据图 5 的 DBSModule
class DBSModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.dbs_block = DBSBlock(channels, channels)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        
    def forward(self, x):
        x = self.act(self.conv1(x))
        features = self.dbs_block(x)
        attn_weights = self.attention(features)
        enhanced_features = features * attn_weights
        return self.conv2(enhanced_features)

# 根据图 5 的 FFTModule
class FFTModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv_real = self.make_multiscale_conv(channels, channels)
        self.conv_imag = self.make_multiscale_conv(channels, channels)

    def make_multiscale_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.Conv2d(in_channels, out_channels, 5, padding=2),
            nn.Conv2d(in_channels, out_channels, 7, padding=3),
            # 这里简化处理，论文中还有 attention，但结构复杂且不清晰，先用多尺度卷积代替
        )
    
    def forward(self, x):
        fft_x = torch.fft.fft2(x, norm='ortho')
        fft_real = fft_x.real
        fft_imag = fft_x.imag

        real_out = self.conv_real(fft_real)
        imag_out = self.conv_imag(fft_imag)
        
        out_complex = torch.complex(real_out, imag_out)
        ifft_out = torch.fft.ifft2(out_complex, norm='ortho')
        
        return ifft_out.real

# 根据图 4 左侧的 DBSFusion
class DBSFusion(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dbs_fuse = DBSLayer(in_channels)
        self.conv_pre = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        
        self.fft_module = FFTModule(in_channels)
        self.att_module = AttModule(in_channels)
        self.dbs_module = DBSModule(in_channels)
        
        # 3 个分支融合
        self.conv_post = nn.Conv2d(in_channels * 3, out_channels, 3, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.dbs_fuse(x)
        features = self.conv_pre(x)
        
        out_fft = self.fft_module(features)
        out_att = self.att_module(features)
        out_dbs = self.dbs_module(features)
        
        fused = torch.cat([out_fft, out_att, out_dbs], dim=1)
        
        out = self.conv_post(fused)
        return self.tanh(out)

# 最终的 BSMEF 模型
class BSMEF(nn.Module):
    def __init__(self, num_input_channels=6, num_output_channels=3):
        super().__init__()
        self.num_features = 64 # 假设中间特征通道数为 64
        
        # 1. 特征提取模块
        self.feature_extractor = DBSBlock(num_input_channels, self.num_features)
        
        # 2. Mamba 特征增强模块
        self.feature_enhancer = MaEModule(self.num_features)
        
        # 3. 多级特征融合模块
        self.feature_fuser = DBSFusion(self.num_features, num_output_channels)

    def forward(self, over_exp, under_exp):
        # 将输入图像在通道维度上拼接
        x = torch.cat((over_exp, under_exp), dim=1)
        
        # 流程: 提取 -> 增强 -> 融合
        initial_features = self.feature_extractor(x)
        enhanced_features = self.feature_enhancer(initial_features)
        fused_image = self.feature_fuser(enhanced_features)
        
        return fused_image

if __name__ == '__main__':
    # 测试模型是否能正常运行
    over_img = torch.randn(2, 3, 256, 256)
    under_img = torch.randn(2, 3, 256, 256)
    
    model = BSMEF()
    
    # 由于 LayerNorm 需要固定尺寸，这里假设输入为 256x256
    # 在实际应用中，可能需要动态调整 LayerNorm 或使用其他归一化方法
    output = model(over_img, under_img)
    
    print("Model created successfully.")
    print(f"Input shape: {over_img.shape}")
    print(f"Output shape: {output.shape}")
