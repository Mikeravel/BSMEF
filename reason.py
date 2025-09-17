# -*- coding: utf-8 -*-
"""
Inference script for the BSMEF model.
Loads a trained model and fuses a pair of multi-exposure images.
"""
import argparse
import torch
from torchvision import transforms
from PIL import Image
import os

from bsmef import BSMEF

def fuse_images(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载模型
    model = BSMEF().to(device)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        print("Running with randomly initialized weights.")
    
    model.eval()

    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((256, 256)), # 模型训练时的尺寸
        transforms.ToTensor(),
    ])
    
    # 加载和处理图像
    try:
        over_img = Image.open(args.over_exposed).convert('RGB')
        under_img = Image.open(args.under_exposed).convert('RGB')
    except FileNotFoundError as e:
        print(f"Error: {e}. Please check your image paths.")
        return

    over_tensor = transform(over_img).unsqueeze(0).to(device)
    under_tensor = transform(under_img).unsqueeze(0).to(device)
    
    # 执行推理
    with torch.no_grad():
        fused_tensor = model(over_tensor, under_tensor)
        
    # 后处理并保存图像
    fused_tensor = fused_tensor.squeeze(0).cpu()
    # 将 Tensor 转换回 PIL Image
    fused_image = transforms.ToPILImage()(fused_tensor)
    
    # 确保输出目录存在
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    fused_image.save(args.output)
    print(f"Fused image saved to {args.output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Fuse images using a trained BSMEF model")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained .pth model file')
    parser.add_argument('--over_exposed', type=str, required=True, help='Path to the over-exposed image')
    parser.add_argument('--under_exposed', type=str, required=True, help='Path to the under-exposed image')
    parser.add_argument('--output', type=str, required=True, help='Path to save the fused output image')
    
    args = parser.parse_args()
    fuse_images(args)
