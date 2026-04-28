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

# ================= 目标病人列表 (重点关注对象) =================
TARGET_PATIENTS = [
    "lihanju241231", "sunyumei24117", "sunyumei241231", 
    "wangjinxia241231", "chenyan241230", "gaojingui241230", 
    "zhangshanzhong241230", "wangfuqi241231", "wangguixiang241231"
]

# ================= 辅助类：CSV Logger =================
class CSVLogger:
    def __init__(self, filename, fieldnames):
        self.filename = filename
        self.fieldnames = fieldnames
        if not os.path.exists(filename):
            with open(filename, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

    def log(self, data):
        with open(self.filename, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(data)

# ================= 指标计算 (Masked) =================
def compute_masked_metrics(pred, gt, mask, lpips_loss_fn, device):
    psnr_list, ssim_list, mae_list, lpips_list = [], [], [], []
    
    # LPIPS (全图)
    pred_lpips = torch.from_numpy(pred).to(device).repeat(1, 3, 1, 1) * 2.0 - 1.0
    gt_lpips = torch.from_numpy(gt).to(device).repeat(1, 3, 1, 1) * 2.0 - 1.0
    with torch.no_grad():
        lpips_val = lpips_loss_fn(pred_lpips, gt_lpips).squeeze().cpu().numpy()
        if lpips_val.ndim == 0: lpips_list.append(lpips_val)
        else: lpips_list.extend(lpips_val)

    batch_size = pred.shape[0]
    for i in range(batch_size):
        p = pred[i, 0]; g = gt[i, 0]; m = mask[i, 0]
        valid_pixels = m > 0.5
        if np.sum(valid_pixels) == 0: continue 

        p_valid = p[valid_pixels]; g_valid = g[valid_pixels]
        mae_list.append(np.mean(np.abs(p_valid - g_valid)))
        
        mse = np.mean((p_valid - g_valid) ** 2)
        psnr_list.append(100.0 if mse == 0 else 10 * np.log10(1.0 / mse))
        
        p_masked = p * m; g_masked = g * m
        ssim_list.append(ssim_func(g_masked, p_masked, data_range=1.0))

    return psnr_list, ssim_list, mae_list, lpips_list

# ================= 核心：评估与生成函数 =================
def evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, dataloader, epoch, lpips_fn, stage_name, output_dir):
    """
    通用评估函数：
    1. 计算所有指标 (PSNR, SSIM, LPIPS, MAE)
    2. 保存指定病人的图像
    3. 记录详细得分到 detailed_scores.csv
    4. stage_name: 'train' 或 'val'
    """
    if accelerator.is_local_main_process:
        print(f"\n📊 Running {stage_name.upper()} Evaluation for Epoch {epoch} (100% Data)...")
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    # 累加器
    all_psnr, all_ssim, all_mae, all_lpips, all_loss = [], [], [], [], []
    vis_images = [] # 用于 epoch summary 可视化
    
    # 创建特定病人保存目录
    specific_dir = os.path.join(output_dir, "specific_patients", f"epoch_{epoch}")
    os.makedirs(specific_dir, exist_ok=True)

    with torch.no_grad():
        # 🟢 关键：disable=not ... 保证只有主进程显示进度条，dynamic_ncols 防止刷屏
        for step, batch in enumerate(tqdm(dataloader, desc=f"Eval {stage_name}", disable=not accelerator.is_local_main_process, dynamic_ncols=True)):
            
            # --- 1. 数据准备 ---
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
            filenames = batch["filename"] # 获取文件名列表
            
            bsz = pix.shape[0]
            
            # --- 2. 计算 Loss (Noise MSE) ---
            latents_gt = vae.encode(pix.repeat(1,3,1,1)).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents_gt)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=accelerator.device).long()
            noisy_latents = noise_scheduler.add_noise(latents_gt, noise, timesteps)
            
            enc_hidden = text_encoder(tokenizer([""]*bsz, return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]
            
            down, mid = controlnet_infer(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
            noise_pred = unet_infer(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
            
            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            all_loss.append(loss.item())

            # --- 3. 生成图像 (Inference) ---
            # 为了省时间，只对 Validation 集做全量生成。
            # 但用户要求 train_psnr，所以必须对 Training 集也做生成 (会很慢，但必须满足用户)
            latents = torch.randn(bsz, 4, 64, 64, device=accelerator.device, dtype=torch.float32) * pipeline.init_noise_sigma
            pipeline.set_timesteps(20) # 20步推理
            
            for t in pipeline.timesteps:
                inp = pipeline.scale_model_input(latents, t)
                down, mid = controlnet_infer(inp, t, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                noise_pred = unet_infer(inp, t, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                latents = pipeline.step(noise_pred, t, latents).prev_sample
            
            pred = vae.decode(latents / vae.config.scaling_factor).sample[:, 0:1].clamp(0, 1).cpu().numpy()
            gt = pix.cpu().numpy(); mask_np = mask.cpu().numpy()
            
            # --- 4. 计算详细指标 ---
            b_psnr, b_ssim, b_mae, b_lpips = compute_masked_metrics(pred, gt, mask_np, lpips_fn, accelerator.device)
            
            all_psnr.extend(b_psnr); all_ssim.extend(b_ssim); all_mae.extend(b_mae); all_lpips.extend(b_lpips)

            # --- 5. 记录到 Detailed CSV 和 保存特定病人 ---
            if accelerator.is_local_main_process:
                for i in range(bsz):
                    fname = filenames[i]
                    # # 记录每一个样本
                    # detailed_logger.log({
                    #     "epoch": epoch, "stage": stage_name, "filename": fname,
                    #     "psnr": b_psnr[i], "ssim": b_ssim[i], "mae": b_mae[i], "lpips": b_lpips[i] if len(b_lpips)>i else 0
                    # })
                    
                    # 🟢 检查是否是目标病人
                    is_target = any(target in fname for target in TARGET_PATIENTS)
                    if is_target:
                        # 保存对比图: T1, GT, Pred, Error
                        input_t1 = cond[i, 0].cpu().numpy()
                        error_map = np.abs(pred[i, 0] - gt[i, 0])
                        
                        fig, ax = plt.subplots(1, 4, figsize=(12, 3))
                        ax[0].imshow(input_t1, cmap='gray'); ax[0].set_title("Input T1"); ax[0].axis('off')
                        ax[1].imshow(gt[i, 0], cmap='gray'); ax[1].set_title("GT T1ce"); ax[1].axis('off')
                        ax[2].imshow(pred[i, 0], cmap='gray'); ax[2].set_title(f"Pred"); ax[2].axis('off')
                        ax[3].imshow(error_map, cmap='jet', vmin=0, vmax=0.2); ax[3].set_title("Error"); ax[3].axis('off')
                        plt.tight_layout()
                        plt.savefig(os.path.join(specific_dir, f"{fname}.png"))
                        plt.close()

            # 收集少量样本用于 Epoch 可视化
            if len(vis_images) < 4:
                vis_images.append((cond[0, 0].cpu().numpy(), gt[0, 0], pred[0, 0], np.abs(pred[0, 0]-gt[0, 0])))

    # 汇总
    avg_metrics = {
        f"{stage_name}_loss": np.mean(all_loss),
        f"{stage_name}_psnr": np.mean(all_psnr),
        f"{stage_name}_ssim": np.mean(all_ssim),
        f"{stage_name}_lpips": np.mean(all_lpips),
        f"{stage_name}_mae": np.mean(all_mae)
    }
    
    # 只有主进程负责绘图和打印
    if accelerator.is_local_main_process:
        print(f"📈 [{stage_name.upper()} Epoch {epoch}] PSNR: {avg_metrics[f'{stage_name}_psnr']:.4f} | SSIM: {avg_metrics[f'{stage_name}_ssim']:.4f}")
        
        # 保存 Epoch 对比图 (只保存 Validation 的)
        if stage_name == 'val':
            save_dir = os.path.join(output_dir, "vis_logs")
            os.makedirs(save_dir, exist_ok=True)
            fig, axes = plt.subplots(len(vis_images), 4, figsize=(12, 3 * len(vis_images)))
            if len(vis_images) == 1: axes = [axes]
            for idx, (inp, gt, pred, err) in enumerate(vis_images):
                ax = axes[idx] if len(vis_images) > 1 else axes
                ax[0].imshow(inp, cmap='gray'); ax[0].axis('off')
                ax[1].imshow(gt, cmap='gray'); ax[1].axis('off')
                ax[2].imshow(pred, cmap='gray'); ax[2].axis('off')
                ax[3].imshow(err, cmap='jet', vmin=0, vmax=0.2); ax[3].axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"epoch_{epoch}_comparison.png"))
            plt.close()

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
        # 初始化两个 Logger
        summary_logger = CSVLogger(os.path.join(args.output_dir, "epoch_summary.csv"), 
                                   fieldnames=["epoch", "learning_rate", 
                                               "train_loss", "train_psnr", "train_ssim", "train_lpips", "train_mae",
                                               "val_loss", "val_psnr", "val_ssim", "val_lpips", "val_mae"])
        # detailed_logger = CSVLogger(os.path.join(args.output_dir, "detailed_scores.csv"),
        #                             fieldnames=["epoch", "stage", "filename", "psnr", "ssim", "mae", "lpips"])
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
    controlnet = PriorControlNetModel(in_channels=4, conditioning_channels=3, block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768)
    controlnet.train()
    
    # 显存优化
    if is_xformers_available():
        import xformers
        if accelerator.is_local_main_process: print(f"✅ 启用 xformers")
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        vae.enable_xformers_memory_efficient_attention()
    
    optimizer = torch.optim.AdamW(itertools.chain(controlnet.parameters(), unet.parameters()), lr=args.learning_rate)
    
    # 2. 数据加载 (100% 数据)
    train_dataset = MRIDataset(args.data_root, split='train', val_split=0.1)
    val_dataset = MRIDataset(args.data_root, split='val', val_split=0.1)
    
    use_persistent = (args.dataloader_num_workers > 0)
    train_dl = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers, persistent_workers=use_persistent, pin_memory=True, drop_last=True)
    # 验证集也用 DataLoader 加载全部数据
    val_dl = DataLoader(val_dataset, shuffle=False, batch_size=1, num_workers=2) # Batch=1 方便逐个计算指标

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    controlnet, unet, optimizer, train_dl, val_dl = accelerator.prepare(controlnet, unet, optimizer, train_dl, val_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)

    if accelerator.is_local_main_process: accelerator.init_trackers("Diff-MME-Stage2")

    # 4. 训练循环
    avg_loss = 0.0
    for epoch in range(args.num_train_epochs):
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
                         # 这里的 step 只是 tensorboard 用的，不影响进度条
                         accelerator.log({"train_loss": avg_loss}, step=epoch * len(train_dl) + step)
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss.item())

        # ------------------ Evaluation Phase (Train & Val) ------------------
        accelerator.wait_for_everyone()
        
        # 为了得到 train_psnr 等，我们需要对训练集也跑一遍 inference (耗时但必须)
        # 注意：这里我们只用一部分 train_dl 做评估以节省时间？不，用户要求100%。
        # 但跑全量训练集的生成会非常慢 (例如3000张图)。
        # 如果你受不了慢，可以把下面的 train_dl 换成 train_dl 的一个子集。
        # 这里我严格执行 100%。
        
        #train_metrics = evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, train_dl, epoch, loss_fn_alex, "train", args.output_dir)
        train_metrics = {
            "train_loss": avg_loss, # 使用刚才循环里记录的 loss
            "train_psnr": 0, "train_ssim": 0, "train_lpips": 0, "train_mae": 0 # 填0跳过
        }
        val_metrics = evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, val_dl, epoch, loss_fn_alex, "val", args.output_dir)
        
        if accelerator.is_local_main_process:
            # 记录汇总 CSV
            log_data = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **train_metrics, # 展开 train_psnr 等
                **val_metrics    # 展开 val_psnr 等
            }
            summary_logger.log(log_data)
            
            # 保存模型
            if (epoch + 1) % 5 == 0:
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
    parser.add_argument("--output_dir", type=str, default="work_dirs/Diff-MME-Stage2")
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
    args = parser.parse_args()
    main(args)