#!/usr/bin/env python
# coding=utf-8

import os
import argparse
import itertools
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from skimage.metrics import structural_similarity as ssim_func
import lpips 

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from diffusers.utils.import_utils import is_xformers_available

# 替换为你的本地模块
from models.prior_controlnet import PriorControlNetModel
from data.dataset import MRIDataset

def unnormalize_to_255(tensor):
    """将 [-1, 1] 的 Tensor 转换为 [0, 255] 的 numpy 数组"""
    img = (tensor + 1.0) / 2.0
    return (img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.float32)

# ================= 严格对齐对比实验的指标计算 =================
def compute_metrics(pred_tensor, gt_tensor, mask_tensor, lpips_loss_fn):
    psnr_paper_list, ssim_paper_list = [], []
    psnr_mask_list, ssim_mask_list = [], []
    mae_list, lpips_list, lpips_mask_list = [], [], []  # 👈 新增 lpips_mask_list

    # -------------------------------------------------------------
    # 1. 计算 LPIPS (全图 - Paper Style)
    # -------------------------------------------------------------
    pred_lpips = pred_tensor.repeat(1, 3, 1, 1).clamp(-1, 1)
    gt_lpips = gt_tensor.repeat(1, 3, 1, 1).clamp(-1, 1)
    with torch.no_grad():
        lpips_val = lpips_loss_fn(pred_lpips, gt_lpips).squeeze().cpu().numpy()
        if lpips_val.ndim == 0: lpips_list.append(lpips_val)
        else: lpips_list.extend(lpips_val)

    # -------------------------------------------------------------
    # 1.5 计算 LPIPS (严格掩码 - Strict Mask Style)
    # -------------------------------------------------------------
    # 巧妙做法：用 torch.where 把 mask <= 0.5 的背景区域强行变成 -1.0 (纯黑)
    # 这样两张图的背景一模一样，LPIPS 网络计算的特征距离在背景处就是 0
    black_bg = torch.tensor(-1.0, dtype=pred_tensor.dtype, device=pred_tensor.device)
    pred_tensor_masked = torch.where(mask_tensor > 0.5, pred_tensor, black_bg)
    gt_tensor_masked = torch.where(mask_tensor > 0.5, gt_tensor, black_bg)
    
    pred_lpips_m = pred_tensor_masked.repeat(1, 3, 1, 1).clamp(-1, 1)
    gt_lpips_m = gt_tensor_masked.repeat(1, 3, 1, 1).clamp(-1, 1)
    
    with torch.no_grad():
        lpips_mask_val = lpips_loss_fn(pred_lpips_m, gt_lpips_m).squeeze().cpu().numpy()
        if lpips_mask_val.ndim == 0: lpips_mask_list.append(lpips_mask_val)
        else: lpips_mask_list.extend(lpips_mask_val)

    # 2. 转换到 numpy [0, 255]
    pred_255 = unnormalize_to_255(pred_tensor)
    gt_255 = unnormalize_to_255(gt_tensor)
    mask_np = mask_tensor.cpu().numpy()

    batch_size = pred_255.shape[0]
    for i in range(batch_size):
        p = pred_255[i, 0]
        g = gt_255[i, 0]
        m = mask_np[i, 0] > 0.5
        
        # -------------------------------------------------------------
        # 轨一：全图计算 (Paper Style)
        # -------------------------------------------------------------
        mse_unmasked = np.mean((p - g) ** 2)
        psnr_paper = 100.0 if mse_unmasked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_unmasked))
        ssim_paper = ssim_func(g, p, data_range=255.0)
        
        psnr_paper_list.append(psnr_paper)
        ssim_paper_list.append(ssim_paper)

        # -------------------------------------------------------------
        # 轨二：严格掩码计算 (Strict Mask Style)
        # -------------------------------------------------------------
        if np.sum(m) == 0: 
            psnr_mask_list.append(0.0)
            ssim_mask_list.append(0.0)
            mae_list.append(0.0)
            continue 

        # Mask 区域 MAE
        mae_list.append(np.mean(np.abs(p[m] - g[m])) / 255.0)
        
        # Mask 区域 PSNR
        mse_masked = np.mean((p[m] - g[m]) ** 2)
        psnr_mask = 100.0 if mse_masked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_masked))
        psnr_mask_list.append(psnr_mask)
        
        # Mask 区域 SSIM
        _, ssim_map = ssim_func(g, p, data_range=255.0, full=True)
        ssim_mask_list.append(np.mean(ssim_map[m]))

    return psnr_paper_list, ssim_paper_list, psnr_mask_list, ssim_mask_list, mae_list, lpips_list, lpips_mask_list

# ================= 主程序 =================
def main(args):
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    set_seed(args.seed)

    if accelerator.is_local_main_process:
        print("\n" + "="*50)
        print(f"🚀 开始绝对公平验证测试 (基于权重: {args.resume_from_checkpoint})")
        print("="*50 + "\n")

    # 1. 模型加载
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    vae.requires_grad_(False); text_encoder.requires_grad_(False); unet.requires_grad_(False)
    
    unet = get_peft_model(unet, LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], bias="none"))
    controlnet = PriorControlNetModel(in_channels=4, conditioning_channels=3, block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768)
    
    if is_xformers_available():
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        vae.enable_xformers_memory_efficient_attention()
    
    # 2. 数据加载
    val_dataset = MRIDataset(args.data_root, split='val', val_split=0.1)
    val_dl = DataLoader(val_dataset, shuffle=False, batch_size=4, num_workers=2)

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    controlnet, unet, val_dl = accelerator.prepare(controlnet, unet, val_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)

    # 3. 加载权重
    accelerator.load_state(args.resume_from_checkpoint)
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)

    # 4. 评估循环
    all_psnr_p, all_ssim_p, all_psnr_m, all_ssim_m = [], [], [], []
    all_mae, all_lpips, all_lpips_m = [], [], []  # 👈 这里加上 all_lpips_m

    with torch.no_grad():
        for step, batch in enumerate(tqdm(val_dl, desc="Eval val", dynamic_ncols=True)):
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
            bsz = pix.shape[0]
            
            # 标准 20 步推理
            latents = torch.randn(bsz, 4, 64, 64, device=accelerator.device, dtype=torch.float32) * pipeline.init_noise_sigma
            pipeline.set_timesteps(20) 
            enc_hidden = text_encoder(tokenizer([""]*bsz, return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]
            
            for t in pipeline.timesteps:
                inp = pipeline.scale_model_input(latents, t)
                down, mid = controlnet_infer(inp, t, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                noise_pred = unet_infer(inp, t, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                latents = pipeline.step(noise_pred, t, latents).prev_sample
            
            pred_tensor = vae.decode(latents / vae.config.scaling_factor).sample[:, 0:1]
            gt_tensor = pix
            
            b_psnr_p, b_ssim_p, b_psnr_m, b_ssim_m, b_mae, b_lpips, b_lpips_m = compute_metrics(pred_tensor, gt_tensor, mask, loss_fn_alex)

            all_psnr_p.extend(b_psnr_p); all_ssim_p.extend(b_ssim_p)
            all_psnr_m.extend(b_psnr_m); all_ssim_m.extend(b_ssim_m)
            all_mae.extend(b_mae); all_lpips.extend(b_lpips)
            all_lpips_m.extend(b_lpips_m)  # 👈 这里把新指标加到总列表里

    if accelerator.is_local_main_process:
        print("\n" + "="*50)
        print("🎯 最终测试结果 (与对比实验计算逻辑绝对一致)")
        print("="*50)
        print(f"📈 [全图评估 Paper Style]")
        print(f"   - PSNR : {np.mean(all_psnr_p):.4f}")
        print(f"   - SSIM : {np.mean(all_ssim_p):.4f}")
        print(f"   - LPIPS: {np.mean(all_lpips):.4f}") # 👈 放到全图这里
        print(f"📉 [脑部掩码 Strict Mask]")
        print(f"   - PSNR : {np.mean(all_psnr_m):.4f}")
        print(f"   - SSIM : {np.mean(all_ssim_m):.4f}")
        print(f"   - MAE  : {np.mean(all_mae):.4f}")
        print(f"   - LPIPS: {np.mean(all_lpips_m):.4f}") # 👈 打印加了Mask的LPIPS
        print("="*50 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--resume_from_checkpoint", type=str, required=True)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)