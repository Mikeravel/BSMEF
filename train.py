# -*- coding: utf-8 -*-
"""
Training script for the BSMEF model.
This script handles dataset loading, model initialization, loss calculation,
and the main training loop.
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from glob import glob
from skimage.metrics import structural_similarity as ssim
from skimage.color import rgb2lab
import numpy as np

from bsmef import BSMEF

# --- 1. 损失函数定义 ---
# 论文中提到了5个损失函数: MSE, SSIM, Perceptual, FFT, Color Consistency

# SSIM Loss
class SSIMLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, img1, img2):
        img1_np = img1.detach().cpu().numpy().transpose(0, 2, 3, 1)
        img2_np = img2.detach().cpu().numpy().transpose(0, 2, 3, 1)
        ssim_val = 0
        for i in range(img1_np.shape[0]):
             ssim_val += ssim(img1_np[i], img2_np[i], data_range=1.0, channel_axis=2, multichannel=True) # deprecated argument
        return 1.0 - (ssim_val / img1_np.shape[0])

# FFT Loss (Amplitude + Phase)
class FFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
    def forward(self, img1, img2):
        fft1 = torch.fft.fft2(img1, norm='ortho')
        fft2 = torch.fft.fft2(img2, norm='ortho')
        
        amp_loss = self.l1_loss(torch.abs(fft1), torch.abs(fft2))
        phase_loss = self.l1_loss(torch.angle(fft1), torch.angle(fft2))
        
        return amp_loss + phase_loss

# Color Consistency Loss (in LAB space)
class ColorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
    def forward(self, fused, source1, source2):
        fused_np = fused.detach().cpu().numpy().transpose(0, 2, 3, 1)
        s1_np = source1.detach().cpu().numpy().transpose(0, 2, 3, 1)
        s2_np = source2.detach().cpu().numpy().transpose(0, 2, 3, 1)
        
        loss = 0
        for i in range(fused_np.shape[0]):
            fused_lab = rgb2lab(fused_np[i])
            s1_lab = rgb2lab(s1_np[i])
            s2_lab = rgb2lab(s2_np[i])
            
            loss1 = np.mean((fused_lab - s1_lab)**2)
            loss2 = np.mean((fused_lab - s2_lab)**2)
            loss += (loss1 + loss2) / 2
            
        return torch.tensor(loss / fused_np.shape[0], requires_grad=True).to(fused.device)

# VGG-based Perceptual Loss
# 需要 torchvision
from torchvision.models import vgg16, VGG16_Weights

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:23].eval()
        self.vgg = nn.Sequential(*vgg).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.loss = nn.L1Loss()
        
    def forward(self, img1, img2):
        feat1 = self.vgg(img1)
        feat2 = self.vgg(img2)
        return self.loss(feat1, feat2)


# --- 2. 数据集类 ---
class MEFDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted(glob(os.path.join(root_dir, '*.*')))
        # 假设图像成对出现，例如 scene1_1.jpg, scene1_2.jpg
        self.image_pairs = [(self.image_files[i], self.image_files[i+1]) for i in range(0, len(self.image_files), 2)]

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        img1_path, img2_path = self.image_pairs[idx]
        
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')

        # 简单判断哪个是过曝（亮度高）
        if np.mean(np.array(img1)) > np.mean(np.array(img2)):
            over_exp, under_exp = img1, img2
        else:
            over_exp, under_exp = img2, img1

        if self.transform:
            over_exp = self.transform(over_exp)
            under_exp = self.transform(under_exp)

        # 假设有 ground_truth，这里我们用过曝图像作为伪标签
        # 在实际应用中，您需要加载真实的 GT
        ground_truth = over_exp 

        return over_exp, under_exp, ground_truth


# --- 3. 训练主函数 ---
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(), # 归一化到 [0, 1]
    ])

    # 加载数据集
    dataset = MEFDataset(root_dir=args.dataset_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    print(f"Found {len(dataset)} image pairs for training.")

    # 初始化模型
    model = BSMEF().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=9e-3)

    # 初始化损失函数
    loss_mse = nn.MSELoss()
    loss_ssim = SSIMLoss()
    loss_perceptual = PerceptualLoss()
    loss_fft = FFTLoss()
    loss_color = ColorLoss()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 训练循环
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for i, (over_exp, under_exp, gt) in enumerate(dataloader):
            over_exp, under_exp, gt = over_exp.to(device), under_exp.to(device), gt.to(device)
            
            optimizer.zero_grad()
            
            fused_img = model(over_exp, under_exp)
            
            # 计算总损失
            l_mse = loss_mse(fused_img, gt)
            l_ssim = loss_ssim(fused_img, gt)
            l_per = loss_perceptual(fused_img, gt)
            l_fft = loss_fft(fused_img, gt)
            l_color = loss_color(fused_img, over_exp, under_exp)
            
            # 论文中的损失权重 lambda 和 xi, 这里设为 1.0
            lambda_fft = 1.0
            xi_color = 1.0
            
            total_batch_loss = l_mse + l_ssim + l_per + lambda_fft * l_fft + xi_color * l_color
            
            total_batch_loss.backward()
            optimizer.step()
            
            total_loss += total_batch_loss.item()
            
            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}], Step [{i+1}/{len(dataloader)}], Loss: {total_batch_loss.item():.4f}")

        print(f"--- Epoch [{epoch+1}/{args.epochs}] Average Loss: {total_loss / len(dataloader):.4f} ---")
        
        # 保存模型
        if (epoch + 1) % args.save_interval == 0:
            save_path = os.path.join(args.save_dir, f'bsmef_epoch_{epoch+1}.pth')
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train BSMEF model")
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to the training dataset')
    parser.add_argument('--epochs', type=int, default=600, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save model checkpoints')
    parser.add_argument('--save_interval', type=int, default=10, help='Save model every N epochs')
    
    args = parser.parse_args()
    train(args)
