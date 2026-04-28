#!/usr/bin/env python
# coding=utf-8

import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func

def extract_2d(img_array):
    """降维函数，确保是纯二维矩阵"""
    if img_array.ndim == 3:
        if img_array.shape[0] in [1, 3]:
            img_array = img_array[0]
        elif img_array.shape[-1] in [1, 3]:
            img_array = img_array[:, :, 0]
    return img_array.squeeze()

def compute_strict_mask_metrics(pred, gt, mask):
    """科研级严格 Mask 指标 (输入要求 0-255)"""
    m = mask > 0.5
    if np.sum(m) == 0:
        return 0.0, 0.0
    mse_masked = np.mean((pred[m] - gt[m]) ** 2)
    psnr_mask = 100.0 if mse_masked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_masked))
    
    _, ssim_map = ssim_func(gt, pred, data_range=255.0, full=True)
    ssim_mask = np.mean(ssim_map[m])
    return psnr_mask, ssim_mask

# 🟢 新增：顺时针旋转90度的辅助函数
def rot90_cw(img):
    return np.rot90(img, k=-1)

def main():
    base_dir = "work_dirs/Comparison_Matrices"
    target_patient = "wangjinxia241231"
    target_slice = "014"
    
    slice_path = os.path.join(base_dir, target_patient, target_slice)
    if not os.path.exists(slice_path):
        raise FileNotFoundError(f"找不到目录: {slice_path}")
    
    print(f"🔍 正在可视化病人: {target_patient} | 切片: {target_slice} (还原原始色彩 + 顺时针旋转90度)...")
    
    # 1. 读取矩阵
    gt_npy = extract_2d(np.load(os.path.join(slice_path, "gt_img.npy")))
    model_c_npy = extract_2d(np.load(os.path.join(slice_path, "model_c_img.npy")))
    model_d_npy = extract_2d(np.load(os.path.join(slice_path, "model_d_img.npy")))
    mask_img = extract_2d(np.load(os.path.join(slice_path, "mask_img.npy")))
    
    # 2. 反转提取时的 `*0.5 + 0.5` 映射，恢复真实张量分布
    gt_orig = gt_npy * 2.0 - 1.0
    model_c_orig = model_c_npy * 2.0 - 1.0
    model_d_orig = model_d_npy * 2.0 - 1.0

    # 3. 完全还原你的训练可视化逻辑：生成结果做 clamp(0, 1)
    gt_show = gt_orig
    model_c_show = np.clip(model_c_orig, 0, 1)
    model_d_show = np.clip(model_d_orig, 0, 1)
    
    # 4. 指标计算准备 (映射到 0-255)
    gt_255 = np.clip(gt_orig * 255.0, 0, 255)
    model_c_255 = model_c_show * 255.0
    model_d_255 = model_d_show * 255.0
    
    # 指标计算依然使用未旋转的原始矩阵，保证精度
    psnr_c, ssim_c = compute_strict_mask_metrics(model_c_255, gt_255, mask_img)
    psnr_d, ssim_d = compute_strict_mask_metrics(model_d_255, gt_255, mask_img)
    
    # 5. 误差图：完全还原你训练时的 `np.abs(pred - gt)`
    error_c = np.abs(model_c_show - gt_show)
    error_d = np.abs(model_d_show - gt_show)
    
    # ---------------------------------------------------------
    # 🟢 核心新增：画图前，把所有要展示的矩阵顺时针旋转 90 度
    # ---------------------------------------------------------
    gt_show = rot90_cw(gt_show)
    model_c_show = rot90_cw(model_c_show)
    model_d_show = rot90_cw(model_d_show)
    mask_show = rot90_cw(mask_img)
    error_c_show = rot90_cw(error_c)
    error_d_show = rot90_cw(error_d)
    
    # 6. 开始画图
    plt.rcParams['figure.facecolor'] = 'white'
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Patient: {target_patient} | Slice: {target_slice}\nT1ce Synthesis Comparison", fontsize=18, fontweight='bold', y=0.98)
    
    # Ground Truth
    axes[0, 0].imshow(gt_show, cmap='gray')
    axes[0, 0].set_title("Ground Truth (T1ce)", fontsize=14)
    axes[0, 0].axis('off')
    
    # Model C
    axes[0, 1].imshow(model_c_show, cmap='gray')
    axes[0, 1].set_title(f"Model C (Without L_stat)\nMask PSNR: {psnr_c:.2f} | Mask SSIM: {ssim_c:.4f}", fontsize=14)
    axes[0, 1].axis('off')
    
    # Model D
    axes[0, 2].imshow(model_d_show, cmap='gray')
    axes[0, 2].set_title(f"Model D (With L_stat)\nMask PSNR: {psnr_d:.2f} | Mask SSIM: {ssim_d:.4f}", fontsize=14, color='darkred', fontweight='bold')
    axes[0, 2].axis('off')
    
    # Brain Mask
    axes[1, 0].imshow(mask_show, cmap='gray')
    axes[1, 0].set_title("Brain Mask", fontsize=14)
    axes[1, 0].axis('off')
    
    # Error Map C
    im_err_c = axes[1, 1].imshow(error_c_show, cmap='jet', vmin=0, vmax=0.2)
    axes[1, 1].set_title("Error Map (Model C)", fontsize=14)
    axes[1, 1].axis('off')
    
    # Error Map D
    im_err_d = axes[1, 2].imshow(error_d_show, cmap='jet', vmin=0, vmax=0.2)
    axes[1, 2].set_title("Error Map (Model D)", fontsize=14, color='darkred', fontweight='bold')
    axes[1, 2].axis('off')
    
    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.3])
    fig.colorbar(im_err_c, cax=cbar_ax)
    
    # 保存
    save_path = os.path.join(base_dir, f"visualized_rotated_{target_patient}_{target_slice}.png")
    plt.tight_layout(rect=[0, 0, 0.9, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n🎉 原始色彩 + 旋转90度可视化已生成:\n   {save_path}")
    plt.close()

if __name__ == "__main__":
    main()