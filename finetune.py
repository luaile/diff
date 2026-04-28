#!/usr/bin/env python
# coding=utf-8

import os
import argparse
import itertools
import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import csv
import pandas as pd
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func
from accelerate import DistributedDataParallelKwargs
import lpips 

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from diffusers.utils.import_utils import is_xformers_available

from models.prior_controlnet import PriorControlNetModel
from data.dataset import MRIDataset

# ================= 目标病人列表 (已解开注释并加上了 bianyufang) =================
TARGET_PATIENTS = [
    "bianyufang24119", "lihanju241231", "sunyumei24117", "sunyumei241231", 
    "wangjinxia241231", "chenyan241230", "gaojingui241230", 
    "zhangshanzhong241230", "wangfuqi241231", "wangguixiang241231"
]

# ================= 核心工具类：统计损失 & 反归一化 =================
class LatentStatisticsLoss(torch.nn.Module):
    """
    在 Latent 空间校准色调(均值)和对比度(标准差)
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_mean = pred.view(pred.size(0), pred.size(1), -1).mean(dim=2)
        target_mean = target.view(target.size(0), target.size(1), -1).mean(dim=2)
        loss_mean = F.l1_loss(pred_mean, target_mean)

        pred_std = pred.view(pred.size(0), pred.size(1), -1).std(dim=2)
        target_std = target.view(target.size(0), target.size(1), -1).std(dim=2)
        loss_std = F.l1_loss(pred_std, target_std)

        return loss_mean + loss_std

# ================= 新增：高频边缘结构损失 =================
class LatentEdgeLoss(torch.nn.Module):
    """
    计算 Latent 空间的梯度差异，强制模型保留高频边缘细节，直接拉升 SSIM
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        # 计算水平和垂直方向的差分 (模拟 Sobel 算子求梯度)
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        
        # 强制边缘梯度一致 (使用 L1 Loss 比 MSE 更能保持边缘锐利)
        loss_dx = F.l1_loss(pred_dx, target_dx)
        loss_dy = F.l1_loss(pred_dy, target_dy)
        return loss_dx + loss_dy

def unnormalize_to_255(tensor):
    """将 [-1, 1] 的 Tensor 转换为 [0, 255] 的 numpy 数组，用于严格对齐你之前的指标"""
    img = (tensor + 1.0) / 2.0
    return (img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.float32)

# ================= 辅助类：CSV Logger =================
class CSVLogger:
    def __init__(self, filename, fieldnames):
        self.filename = filename
        self.fieldnames = fieldnames
        if not os.path.exists(filename):
            with open(filename, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                writer.writeheader()

    def log(self, data):
        with open(self.filename, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction='ignore')
            writer.writerow(data)

# ================= 严格对齐对比实验的指标计算 (完全对齐 train.py) =================
def compute_metrics(pred_tensor, gt_tensor, mask_tensor, lpips_loss_fn):
    psnr_paper_list, ssim_paper_list = [], []
    psnr_mask_list, ssim_mask_list = [], []
    mae_list, lpips_list, lpips_mask_list = [], [], []

    # 1. 计算 LPIPS (全图 - Paper Style)
    pred_lpips = pred_tensor.repeat(1, 3, 1, 1).clamp(-1, 1)
    gt_lpips = gt_tensor.repeat(1, 3, 1, 1).clamp(-1, 1)
    with torch.no_grad():
        lpips_val = lpips_loss_fn(pred_lpips, gt_lpips).squeeze().cpu().numpy()
        if lpips_val.ndim == 0: lpips_list.append(lpips_val)
        else: lpips_list.extend(lpips_val)

    # 1.5 计算 LPIPS (严格掩码 - Strict Mask Style)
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
        
        # 轨一：全图计算 (Paper Style)
        mse_unmasked = np.mean((p - g) ** 2)
        psnr_paper = 100.0 if mse_unmasked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_unmasked))
        ssim_paper = ssim_func(g, p, data_range=255.0)
        
        psnr_paper_list.append(psnr_paper)
        ssim_paper_list.append(ssim_paper)

        # 轨二：严格掩码计算 (Strict Mask Style)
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


# ================= 核心：评估与生成函数 (完全移植 train.py 最新版) =================
def evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, dataloader, epoch, lpips_fn, stage_name, output_dir):
    if accelerator.is_local_main_process:
        print(f"\n📊 Running {stage_name.upper()} Evaluation for Finetune Epoch {epoch}...")
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    all_psnr_p, all_ssim_p, all_psnr_m, all_ssim_m = [], [], [], []
    all_mae, all_lpips, all_lpips_m, all_loss = [], [], [], []
    
    # 🌟 为每个目标病人建立一个空列表，用来收集他们的所有切片
    patient_vis_dict = {p: [] for p in TARGET_PATIENTS}
    
    specific_dir = os.path.join(output_dir, "specific_patients", f"epoch_{epoch}")
    os.makedirs(specific_dir, exist_ok=True)

    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader, desc=f"Eval {stage_name}", disable=not accelerator.is_local_main_process, dynamic_ncols=True)):
            
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
            
            # 接收 Dataset 传过来的 patient_id
            patient_ids = batch["patient_id"] 
            filenames = batch["filename"]
            bsz = pix.shape[0]
            
            latents_gt = vae.encode(pix.repeat(1,3,1,1)).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents_gt)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=accelerator.device).long()
            noisy_latents = noise_scheduler.add_noise(latents_gt, noise, timesteps)
            
            enc_hidden = text_encoder(tokenizer([""]*bsz, return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]
            
            down, mid = controlnet_infer(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
            noise_pred = unet_infer(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
            
            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            all_loss.append(loss.item())

            latents = torch.randn(bsz, 4, 64, 64, device=accelerator.device, dtype=torch.float32) * pipeline.init_noise_sigma
            pipeline.set_timesteps(20) 
            
            for t in pipeline.timesteps:
                inp = pipeline.scale_model_input(latents, t)
                down, mid = controlnet_infer(inp, t, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                noise_pred = unet_infer(inp, t, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                latents = pipeline.step(noise_pred, t, latents).prev_sample
            
            pred_tensor = vae.decode(latents / vae.config.scaling_factor).sample[:, 0:1]
            gt_tensor = pix
            
            # 使用对齐的计算函数
            b_psnr_p, b_ssim_p, b_psnr_m, b_ssim_m, b_mae, b_lpips, b_lpips_m = compute_metrics(pred_tensor, gt_tensor, mask, lpips_fn)
            
            all_psnr_p.extend(b_psnr_p); all_ssim_p.extend(b_ssim_p)
            all_psnr_m.extend(b_psnr_m); all_ssim_m.extend(b_ssim_m)
            all_mae.extend(b_mae); all_lpips.extend(b_lpips)
            all_lpips_m.extend(b_lpips_m)

            if accelerator.is_local_main_process:
                # 恢复纯黑背景逻辑
                pred_vis = pred_tensor.clamp(0, 1).cpu().numpy()
                gt_vis = gt_tensor.cpu().numpy()
                cond_vis = cond.cpu().numpy()
                
                for i in range(bsz):
                    pid = patient_ids[i]  
                    fname = filenames[i]
                            
                    if pid in TARGET_PATIENTS:
                        input_t1 = cond_vis[i, 0]
                        error_map = np.abs(pred_vis[i, 0] - gt_vis[i, 0])
                        
                        fig, ax = plt.subplots(1, 4, figsize=(12, 3))
                        ax[0].imshow(input_t1, cmap='gray'); ax[0].set_title("Input T1"); ax[0].axis('off')
                        ax[1].imshow(gt_vis[i, 0], cmap='gray'); ax[1].set_title("GT T1ce"); ax[1].axis('off')
                        ax[2].imshow(pred_vis[i, 0], cmap='gray'); ax[2].set_title(f"Pred"); ax[2].axis('off')
                        ax[3].imshow(error_map, cmap='jet', vmin=0, vmax=0.2); ax[3].set_title("Error"); ax[3].axis('off')
                        plt.tight_layout()
                        
                        plt.savefig(os.path.join(specific_dir, f"{pid}_{fname}.png"))
                        plt.close(fig) # 显式关闭防止内存泄漏
                        
                        patient_vis_dict[pid].append((input_t1, gt_vis[i, 0], pred_vis[i, 0], error_map))

    avg_metrics = {
        f"{stage_name}_loss": np.mean(all_loss),
        # 🟢 Paper Style (全图) 均值与标准差
        f"{stage_name}_psnr_paper": np.mean(all_psnr_p),
        f"{stage_name}_psnr_paper_std": np.std(all_psnr_p),
        f"{stage_name}_ssim_paper": np.mean(all_ssim_p),
        f"{stage_name}_ssim_paper_std": np.std(all_ssim_p),
        f"{stage_name}_lpips_paper": np.mean(all_lpips),
        f"{stage_name}_lpips_paper_std": np.std(all_lpips),
        
        # 🔴 Strict Mask (掩码) 均值与标准差
        f"{stage_name}_psnr_mask": np.mean(all_psnr_m),
        f"{stage_name}_psnr_mask_std": np.std(all_psnr_m),
        f"{stage_name}_ssim_mask": np.mean(all_ssim_m),
        f"{stage_name}_ssim_mask_std": np.std(all_ssim_m),
        f"{stage_name}_mae_mask": np.mean(all_mae),
        f"{stage_name}_mae_mask_std": np.std(all_mae),
        f"{stage_name}_lpips_mask": np.mean(all_lpips_m),
        f"{stage_name}_lpips_mask_std": np.std(all_lpips_m)
    }
    
    if accelerator.is_local_main_process:
        # 打印格式直接套用论文格式: Mean ± Std
        print(f"📈 [Paper Style] PSNR: {avg_metrics[f'{stage_name}_psnr_paper']:.4f}±{avg_metrics[f'{stage_name}_psnr_paper_std']:.4f} | SSIM: {avg_metrics[f'{stage_name}_ssim_paper']:.4f}±{avg_metrics[f'{stage_name}_ssim_paper_std']:.4f} | LPIPS: {avg_metrics[f'{stage_name}_lpips_paper']:.4f}±{avg_metrics[f'{stage_name}_lpips_paper_std']:.4f}")
        
        print(f"📉 [Strict Mask] PSNR: {avg_metrics[f'{stage_name}_psnr_mask']:.4f}±{avg_metrics[f'{stage_name}_psnr_mask_std']:.4f} | SSIM: {avg_metrics[f'{stage_name}_ssim_mask']:.4f}±{avg_metrics[f'{stage_name}_ssim_mask_std']:.4f} | MAE: {avg_metrics[f'{stage_name}_mae_mask']:.4f}±{avg_metrics[f'{stage_name}_mae_mask_std']:.4f} | LPIPS: {avg_metrics[f'{stage_name}_lpips_mask']:.4f}±{avg_metrics[f'{stage_name}_lpips_mask_std']:.4f}")
        if stage_name == 'val':
            save_dir = os.path.join(output_dir, "vis_logs")
            os.makedirs(save_dir, exist_ok=True)
            
            for patient_name, slices in patient_vis_dict.items():
                if len(slices) == 0: continue 
                
                fig, axes = plt.subplots(len(slices), 4, figsize=(12, 3 * len(slices)))
                if len(slices) == 1: axes = [axes]
                
                for idx, (inp, gt, pred, err) in enumerate(slices):
                    ax = axes[idx] if len(slices) > 1 else axes
                    ax[0].imshow(inp, cmap='gray'); ax[0].axis('off')
                    ax[1].imshow(gt, cmap='gray'); ax[1].axis('off')
                    ax[2].imshow(pred, cmap='gray'); ax[2].axis('off')
                    ax[3].imshow(err, cmap='jet', vmin=0, vmax=0.2); ax[3].axis('off')
                    
                    if idx == 0:
                        ax[0].set_title("Input T1")
                        ax[1].set_title("GT T1ce")
                        ax[2].set_title("Pred")
                        ax[3].set_title("Error")

                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"epoch_{epoch}_{patient_name}_summary.png"))
                plt.close(fig)

            import gc
            plt.close('all')
            gc.collect()

    return avg_metrics


def main(args):
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="tensorboard",
        project_config=ProjectConfiguration(project_dir=args.output_dir, logging_dir=os.path.join(args.output_dir, "logs")),
        kwargs_handlers=[ddp_kwargs]
    )
    if accelerator.is_local_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        # 🟢 对齐表头 (加入_std字段，完美对齐论文要求)
        summary_logger = CSVLogger(os.path.join(args.output_dir, "finetune_summary.csv"), 
                                   fieldnames=["epoch", "learning_rate", 
                                               "train_pixel_loss", 
                                               "val_loss", 
                                               "val_psnr_paper", "val_psnr_paper_std", 
                                               "val_ssim_paper", "val_ssim_paper_std", 
                                               "val_lpips_paper", "val_lpips_paper_std", 
                                               "val_psnr_mask", "val_psnr_mask_std", 
                                               "val_ssim_mask", "val_ssim_mask_std", 
                                               "val_mae_mask", "val_mae_mask_std", 
                                               "val_lpips_mask", "val_lpips_mask_std"])
    else:
        summary_logger = None

    set_seed(args.seed)

    # 1. 模型加载
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    vae.requires_grad_(False); text_encoder.requires_grad_(False); unet.requires_grad_(False)
    
    unet = get_peft_model(unet, LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], bias="none"))
    controlnet = PriorControlNetModel(in_channels=4, conditioning_channels=3, block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768)
    
    # 显存优化
    if is_xformers_available():
        if accelerator.is_local_main_process: print(f"✅ 启用 xformers")
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        vae.enable_xformers_memory_efficient_attention()
    
    unet.enable_gradient_checkpointing()
    controlnet.enable_gradient_checkpointing()
    vae.enable_slicing()
    vae.enable_tiling()
    
    optimizer = torch.optim.AdamW(itertools.chain(controlnet.parameters(), unet.parameters()), lr=args.learning_rate)
    
    # 2. 数据加载
    train_dataset = MRIDataset(args.data_root, split='train', val_split=280)
    val_dataset = MRIDataset(args.data_root, split='val', val_split=280)

    use_persistent = (args.dataloader_num_workers > 0)
    train_dl = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers, persistent_workers=use_persistent, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_dataset, shuffle=False, batch_size=1, num_workers=2)

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    
    # ================= 核心修复：先 prepare 再 load_state =================
    controlnet, unet, optimizer, train_dl, val_dl = accelerator.prepare(controlnet, unet, optimizer, train_dl, val_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)

    if args.resume_from_checkpoint:
        if accelerator.is_local_main_process:
            print(f"🔄 正在加载 Stage 1 最佳权重: {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
        for param_group in optimizer.param_groups:
            param_group['lr'] = args.learning_rate
    else:
        raise ValueError("❌ 微调必须指定 --resume_from_checkpoint 加载上阶段权重")
    # ====================================================================

    if accelerator.is_local_main_process: accelerator.init_trackers("Diff-MME-Finetune")
    # 🟢 实例化统计 Loss
    stat_loss_fn = LatentStatisticsLoss().to(accelerator.device)
    edge_loss_fn = LatentEdgeLoss().to(accelerator.device)
    
    # 4. 微调循环
    avg_loss = 0.0
    
    for epoch in range(args.num_train_epochs):
        controlnet.train(); unet.train()
        progress_bar = tqdm(total=len(train_dl), disable=not accelerator.is_local_main_process, dynamic_ncols=True)
        progress_bar.set_description(f"Finetune Epoch {epoch}")
        
        for step, batch in enumerate(train_dl):
            with accelerator.accumulate(controlnet):
                pix = batch["pixel_values"].to(dtype=torch.float32) # GT
                cond = batch["conditioning_pixel_values"].to(dtype=torch.float32)
                mask = batch["mask"].to(dtype=torch.float32)
                bsz = pix.shape[0]
                
                # -------------------------------------------------------------
                # 🟢 完美复刻老代码的 Latent $x_0$ 统计微调法
                # -------------------------------------------------------------
                latents_gt = vae.encode(pix.repeat(1,3,1,1)).latent_dist.sample() * vae.config.scaling_factor
                noise = torch.randn_like(latents_gt)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=accelerator.device).long()
                noisy_latents = noise_scheduler.add_noise(latents_gt, noise, timesteps)

                enc_hidden = text_encoder(tokenizer([""]*bsz, return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]

                down, mid = controlnet(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample

                alpha_prod_t = noise_scheduler.alphas_cumprod.to(accelerator.device)[timesteps].view(-1, 1, 1, 1)
                beta_prod_t = 1 - alpha_prod_t
                pred_original_latents = (noisy_latents - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5

                # 计算三合一 Loss
                loss_content = F.mse_loss(pred_original_latents.float(), latents_gt.float())
                loss_stat = stat_loss_fn(pred_original_latents.float(), latents_gt.float())
                loss_edge = edge_loss_fn(pred_original_latents.float(), latents_gt.float()) # 👈 新增边缘计算
                loss_noise = F.mse_loss(noise_pred.float(), noise.float())

                # 组合
                loss = loss_noise + 0.8 * loss_content + 0.5 * loss_stat + 0.5 * loss_edge
                #loss = loss_noise + 1.0 * loss_content + 0.5 * loss_stat

                accelerator.backward(loss)
                optimizer.step(); optimizer.zero_grad()

                if accelerator.sync_gradients:
                    avg_loss = loss.item()
                    if accelerator.is_local_main_process:
                         accelerator.log({
                             "loss_total": avg_loss,
                             "loss_noise": loss_noise.item(),
                             "loss_stat": loss_stat.item(),
                             "loss_content": loss_content.item(),
                             "loss_edge": loss_edge.item()
                         }, step=epoch * len(train_dl) + step)

                progress_bar.update(1)
                progress_bar.set_postfix(total=f"{avg_loss:.4f}", stat=f"{loss_stat.item():.4f}")

        accelerator.wait_for_everyone()
        
        # 🌟 微调动态验证频率：因为一般微调轮数短(如20轮)，前10轮每2轮验证一次，后面每轮验证
        should_evaluate = (epoch < 10 and epoch % 2 == 0) or (epoch >= 10) or (epoch == args.num_train_epochs - 1)

        if should_evaluate:
            val_metrics = evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, val_dl, epoch, loss_fn_alex, "val", args.output_dir)
        else:
            # 占位符对齐 CSV
            val_metrics = {
                "val_loss": 0.0, 
                "val_psnr_paper": 0.0, "val_ssim_paper": 0.0, "val_lpips_paper": 0.0,
                "val_psnr_mask": 0.0, "val_ssim_mask": 0.0, 
                "val_mae_mask": 0.0, "val_lpips_mask": 0.0
            }
        
        if accelerator.is_local_main_process:
            log_data = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_pixel_loss": avg_loss,
                **val_metrics    
            }
            if summary_logger: summary_logger.log(log_data)
            
            # 模型保存频率同步
            if should_evaluate:
                save_path = os.path.join(args.output_dir, f"finetune-epoch-{epoch}")
                accelerator.save_state(save_path)
                print(f"💾 Saved checkpoint to {save_path}")

        accelerator.wait_for_everyone()

    accelerator.end_training()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--prior_root", type=str, default=None)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", type=str, default="work_dirs/Diff-MME-Finetune")
    parser.add_argument("--resume_from_checkpoint", type=str, required=True)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=20)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--log_interval", type=int, default=50)
    args = parser.parse_args()
    main(args)