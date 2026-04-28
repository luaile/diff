#!/usr/bin/env python
# coding=utf-8
#arser.add_argument("--aspp_dilations", type=str, default="6,12") # 👈 新增 aspp_dilations=dilations_tuple  # 👈 🌟 新增这行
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
from torch.utils.data import DataLoader, Subset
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

# ================= 目标病人列表 (重点关注对象) =================
TARGET_PATIENTS = [
    "lihanju241231", "sunyumei24117", "sunyumei241231", 
    "wangjinxia241231", "chenyan241230", "gaojingui241230", 
    "zhangshanzhong241230", "wangfuqi241231", "wangguixiang241231"
]

# ================= 辅助类：CSV Logger (已对齐实验A加入 ignore) =================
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

def unnormalize_to_255(tensor):
    """将 [-1, 1] 的 Tensor 转换为 [0, 255] 的 numpy 数组"""
    img = (tensor + 1.0) / 2.0
    return (img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.float32)

# ================= 严格对齐对比实验的指标计算 (已对齐实验A) =================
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

# ================= 核心：评估与生成函数 (已完全对齐实验A + 专属大图逻辑 + 精准匹配修复) =================
def evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, dataloader, epoch, lpips_fn, stage_name, output_dir):
    if accelerator.is_local_main_process:
        print(f"\n📊 Running {stage_name.upper()} Evaluation for Epoch {epoch}...")
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    all_psnr_p, all_ssim_p, all_psnr_m, all_ssim_m = [], [], [], []
    all_mae, all_lpips, all_lpips_m, all_loss = [], [], [], []
    
    # 为每个目标病人建立一个空列表，用来收集他们的所有切片
    patient_vis_dict = {p: [] for p in TARGET_PATIENTS}
    
    specific_dir = os.path.join(output_dir, "specific_patients", f"epoch_{epoch}")
    os.makedirs(specific_dir, exist_ok=True)

    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader, desc=f"Eval {stage_name}", disable=not accelerator.is_local_main_process, dynamic_ncols=True)):
            
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
            
            # 接收从 Dataset 传过来的 patient_id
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
                # 恢复原来的可视化逻辑：直接 clamp(0, 1)，保证背景是纯黑
                pred_vis = pred_tensor.clamp(0, 1).cpu().numpy()
                gt_vis = gt_tensor.cpu().numpy()
                cond_vis = cond.cpu().numpy()
                
                for i in range(bsz):
                    # 直接拿 dataset 传回的精准 ID
                    pid = patient_ids[i]  
                    fname = filenames[i]
                            
                    # 抛弃模糊匹配，直接判断 ID 是否在目标列表里
                    if pid in TARGET_PATIENTS:
                        input_t1 = cond_vis[i, 0]
                        error_map = np.abs(pred_vis[i, 0] - gt_vis[i, 0])
                        
                        # 1. 独立保存这一张切片
                        fig, ax = plt.subplots(1, 4, figsize=(12, 3))
                        ax[0].imshow(input_t1, cmap='gray'); ax[0].set_title("Input T1"); ax[0].axis('off')
                        ax[1].imshow(gt_vis[i, 0], cmap='gray'); ax[1].set_title("GT T1ce"); ax[1].axis('off')
                        ax[2].imshow(pred_vis[i, 0], cmap='gray'); ax[2].set_title(f"Pred"); ax[2].axis('off')
                        ax[3].imshow(error_map, cmap='jet', vmin=0, vmax=0.2); ax[3].set_title("Error"); ax[3].axis('off')
                        plt.tight_layout()
                        
                        # 保存文件名必须加上 pid，防止同名 001.png 互相覆盖！
                        plt.savefig(os.path.join(specific_dir, f"{pid}_{fname}.png"))
                        plt.close(fig) # 内存修复 1：显式关闭当前的 fig 对象
                        
                        # 2. 收集这张切片的数据，留作画汇总长图用
                        patient_vis_dict[pid].append((input_t1, gt_vis[i, 0], pred_vis[i, 0], error_map))

    # 汇总所有指标
    avg_metrics = {
        f"{stage_name}_loss": np.mean(all_loss),
        f"{stage_name}_psnr_paper": np.mean(all_psnr_p),
        f"{stage_name}_ssim_paper": np.mean(all_ssim_p),
        f"{stage_name}_lpips_paper": np.mean(all_lpips),
        f"{stage_name}_psnr_mask": np.mean(all_psnr_m),
        f"{stage_name}_ssim_mask": np.mean(all_ssim_m),
        f"{stage_name}_mae_mask": np.mean(all_mae),
        f"{stage_name}_lpips_mask": np.mean(all_lpips_m)
    }
    
    if accelerator.is_local_main_process:
        print(f"📈 [Paper Style] PSNR: {avg_metrics[f'{stage_name}_psnr_paper']:.4f} | SSIM: {avg_metrics[f'{stage_name}_ssim_paper']:.4f} | LPIPS: {avg_metrics[f'{stage_name}_lpips_paper']:.4f}")
        print(f"📉 [Strict Mask] PSNR: {avg_metrics[f'{stage_name}_psnr_mask']:.4f} | SSIM: {avg_metrics[f'{stage_name}_ssim_mask']:.4f} | MAE: {avg_metrics[f'{stage_name}_mae_mask']:.4f} | LPIPS: {avg_metrics[f'{stage_name}_lpips_mask']:.4f}")
        
        # 在 val 阶段结束时，为每个收集到数据的重点病人画专属长图
        if stage_name == 'val':
            save_dir = os.path.join(output_dir, "vis_logs")
            os.makedirs(save_dir, exist_ok=True)
            
            for patient_name, slices in patient_vis_dict.items():
                if len(slices) == 0: continue # 如果没拿到切片就跳过
                
                # 动态计算图表高度 (3 * 切片数)，如果有20个切片高度就是60
                fig, axes = plt.subplots(len(slices), 4, figsize=(12, 3 * len(slices)))
                if len(slices) == 1: axes = [axes]
                
                for idx, (inp, gt, pred, err) in enumerate(slices):
                    ax = axes[idx] if len(slices) > 1 else axes
                    ax[0].imshow(inp, cmap='gray'); ax[0].axis('off')
                    ax[1].imshow(gt, cmap='gray'); ax[1].axis('off')
                    ax[2].imshow(pred, cmap='gray'); ax[2].axis('off')
                    ax[3].imshow(err, cmap='jet', vmin=0, vmax=0.2); ax[3].axis('off')
                    
                    # 只在第一行加上标题，看起来更干净
                    if idx == 0:
                        ax[0].set_title("Input T1")
                        ax[1].set_title("GT T1ce")
                        ax[2].set_title("Pred")
                        ax[3].set_title("Error")

                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"epoch_{epoch}_{patient_name}_summary.png"))
                plt.close(fig) # 内存修复 2：显式关闭长图的 fig 对象

            # 内存修复 3：在彻底退出评估函数前，暴力清空所有残余图像缓存
            import gc
            plt.close('all')
            gc.collect()

    return avg_metrics

def main(args):
    # 配置加速器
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
        # 对齐实验A的CSV表头
        summary_logger = CSVLogger(os.path.join(args.output_dir, "epoch_summary.csv"), 
                                   fieldnames=["epoch", "learning_rate", 
                                               "train_loss", 
                                               "val_loss", 
                                               "val_psnr_paper", "val_ssim_paper", "val_lpips_paper", 
                                               "val_psnr_mask", "val_ssim_mask", "val_mae_mask", "val_lpips_mask"])
    else:
        summary_logger = None; detailed_logger = None

    set_seed(args.seed)

    # 1. 模型加载
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    vae.requires_grad_(False); text_encoder.requires_grad_(False); unet.requires_grad_(False)
    
    unet = get_peft_model(unet, LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], bias="none"))
    
    # 🌟 把字符串 "6,12" 变成元组 (6, 12)
    dilations_tuple = tuple(map(int, args.aspp_dilations.split(',')))
    controlnet = PriorControlNetModel(in_channels=4, conditioning_channels=3, block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768, aspp_dilations=dilations_tuple)
    controlnet.train()
    
    # 显存优化
    if is_xformers_available():
        import xformers
        if accelerator.is_local_main_process: print(f"✅ 启用 xformers")
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        vae.enable_xformers_memory_efficient_attention()
    
    optimizer = torch.optim.AdamW(itertools.chain(controlnet.parameters(), unet.parameters()), lr=args.learning_rate)
    
    # 2. 数据加载 (对齐实验A：固定为280个样本用于严格一致对比)
    train_dataset = MRIDataset(args.data_root, split='train', val_split=280)
    val_dataset = MRIDataset(args.data_root, split='val', val_split=280)
    
    use_persistent = (args.dataloader_num_workers > 0)
    train_dl = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers, persistent_workers=use_persistent, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_dataset, shuffle=False, batch_size=1, num_workers=2) 

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    controlnet, unet, optimizer, train_dl, val_dl = accelerator.prepare(controlnet, unet, optimizer, train_dl, val_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)

    if accelerator.is_local_main_process: accelerator.init_trackers("Diff-MME-Stage2")
    # ================= 🌟 关键修复：真正的断点续传逻辑 =================
    first_epoch = 0
    if args.resume_from_checkpoint:
        if os.path.exists(args.resume_from_checkpoint):
            accelerator.print(f"🔄 正在加载断点权重: {args.resume_from_checkpoint}")
            # 1. 恢复模型权重、优化器状态等
            accelerator.load_state(args.resume_from_checkpoint)
            # 2. 从文件夹名提取上一次跑完的 epoch (如 checkpoint-epoch-60 -> 提取出 60)
            last_epoch = int(os.path.basename(args.resume_from_checkpoint).split("-")[-1])
            # 3. 把起始轮次设为 last_epoch + 1 (即 61)
            first_epoch = last_epoch + 1
            accelerator.print(f"⏩ 成功恢复！进度条将直接跳跃至第 {first_epoch} 轮开始训练。")
        else:
            accelerator.print(f"⚠️ 警告: 找不到断点路径 {args.resume_from_checkpoint}，将从第 0 轮开始。")
    # ==============================================================
    # 4. 训练循环
    avg_loss = 0.0
    #for epoch in range(args.num_train_epochs):
    for epoch in range(first_epoch, args.num_train_epochs):
        # ------------------ Training Phase ------------------
        controlnet.train(); unet.train()
        progress_bar = tqdm(total=len(train_dl), disable=not accelerator.is_local_main_process, dynamic_ncols=True)
        progress_bar.set_description(f"Epoch {epoch} Train")
        
        for step, batch in enumerate(train_dl):
            with accelerator.accumulate(controlnet):
                pix = batch["pixel_values"].to(dtype=torch.float32)
                cond = batch["conditioning_pixel_values"].to(dtype=torch.float32)
                latents = vae.encode(pix.repeat(1,3,1,1)).latent_dist.sample() * vae.config.scaling_factor
                noise = torch.randn_like(latents)
                t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
                noisy = noise_scheduler.add_noise(latents, noise, t)
                
                enc_hidden = text_encoder(tokenizer([""]*pix.shape[0], return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]
                
                down, mid = controlnet(noisy, t, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                pred = unet(noisy, t, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                
                loss = F.mse_loss(pred.float(), noise.float())
                accelerator.backward(loss)
                optimizer.step(); optimizer.zero_grad()
                
                if accelerator.sync_gradients:
                    avg_loss = loss.item()
                    if accelerator.is_local_main_process:
                         accelerator.log({"train_loss": avg_loss}, step=epoch * len(train_dl) + step)
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss.item())

        # ------------------ Evaluation Phase (Train & Val) ------------------
        accelerator.wait_for_everyone()
        
        # 🌟 修改点 1：动态调整验证频率
        # 前50个epoch (epoch 0-49): 每10个epoch验证一次 (0, 10, 20, 30, 40)
        # 第51个epoch起 (epoch >= 50): 每一个epoch都验证
        # 兜底：确保最后一个 epoch 一定会验证
        should_evaluate = (epoch < 50 and epoch % 10 == 0) or (epoch >= 50) or (epoch == args.num_train_epochs - 1)
        
        if should_evaluate:
            val_metrics = evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, val_dl, epoch, loss_fn_alex, "val", args.output_dir)
        else:
            # 占位符严格对齐实验A，保证 CSV 格式不乱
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
                "train_loss": avg_loss,
                **val_metrics    
            }
            if summary_logger: 
                summary_logger.log(log_data)
            
            # 🌟 修改点 2：让模型保存的频率和评估频率完全同步
            if should_evaluate:
                save_path = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch}")
                accelerator.save_state(save_path)
                print(f"💾 Saved checkpoint to {save_path}")

        accelerator.wait_for_everyone()

    accelerator.end_training()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--prior_root", type=str, default=None)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", type=str, default="work_dirs/Diff-MME-Stage2-Exp2")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--aspp_dilations", type=str, default="6,12") # 👈 新增
    args = parser.parse_args()
    main(args)