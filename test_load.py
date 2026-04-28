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
    if accelerator.is_local_main_process:
        print(f"\n📊 Running {stage_name.upper()} Evaluation for Epoch {epoch} (100% Data)...")
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    all_psnr, all_ssim, all_mae, all_lpips, all_loss = [], [], [], [], []
    vis_images = [] 
    specific_dir = os.path.join(output_dir, "specific_patients", f"epoch_{epoch}")
    os.makedirs(specific_dir, exist_ok=True)

    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader, desc=f"Eval {stage_name}", disable=not accelerator.is_local_main_process, dynamic_ncols=True)):
            
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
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
            
            pred = vae.decode(latents / vae.config.scaling_factor).sample[:, 0:1].clamp(0, 1).cpu().numpy()
            gt = pix.cpu().numpy(); mask_np = mask.cpu().numpy()
            
            b_psnr, b_ssim, b_mae, b_lpips = compute_masked_metrics(pred, gt, mask_np, lpips_fn, accelerator.device)
            
            all_psnr.extend(b_psnr); all_ssim.extend(b_ssim); all_mae.extend(b_mae); all_lpips.extend(b_lpips)

            if accelerator.is_local_main_process:
                for i in range(bsz):
                    fname = filenames[i]
                    is_target = any(target in fname for target in TARGET_PATIENTS)
                    if is_target:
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

            if len(vis_images) < 4:
                vis_images.append((cond[0, 0].cpu().numpy(), gt[0, 0], pred[0, 0], np.abs(pred[0, 0]-gt[0, 0])))

    avg_metrics = {
        f"{stage_name}_loss": np.mean(all_loss),
        f"{stage_name}_psnr": np.mean(all_psnr),
        f"{stage_name}_ssim": np.mean(all_ssim),
        f"{stage_name}_lpips": np.mean(all_lpips),
        f"{stage_name}_mae": np.mean(all_mae)
    }
    
    if accelerator.is_local_main_process:
        print(f"📈 [{stage_name.upper()} 测试结果] PSNR: {avg_metrics[f'{stage_name}_psnr']:.4f} | SSIM: {avg_metrics[f'{stage_name}_ssim']:.4f} | LPIPS: {avg_metrics[f'{stage_name}_lpips']:.4f}")
        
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
        plt.savefig(os.path.join(save_dir, f"test_load_comparison.png"))
        plt.close()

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
    
    optimizer = torch.optim.AdamW(itertools.chain(controlnet.parameters(), unet.parameters()), lr=args.learning_rate)
    
    # 2. 数据加载 (按你要求：截断为 20 个数据)
    train_dataset = MRIDataset(args.data_root, split='train', val_split=0.1)
    val_dataset = MRIDataset(args.data_root, split='val', val_split=0.1)
    
    if accelerator.is_local_main_process:
        print("\n" + "="*60)
        print("⚠️⚠️⚠️ [DEBUG MODE] 强制截断：只使用前 20 条数据验证加载是否成功！ ⚠️⚠️⚠️")
        print("="*60 + "\n")
        
    val_dataset.data_files = val_dataset.data_files[:20]

    use_persistent = (args.dataloader_num_workers > 0)
    train_dl = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers, persistent_workers=use_persistent, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_dataset, shuffle=False, batch_size=1, num_workers=2)

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    
    # =========================================================================
    # 🔴🔴🔴 史诗级修复点：必须先 prepare，再 load_state！ 🔴🔴🔴
    # =========================================================================
    controlnet, unet, optimizer, train_dl, val_dl = accelerator.prepare(controlnet, unet, optimizer, train_dl, val_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)

    # 🔴 prepare 完成后，再把你的最优权重放进来！保证绝对生效！
    if args.resume_from_checkpoint:
        if accelerator.is_local_main_process:
            print(f"\n🔄 正在注入最优权重: {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
    else:
        raise ValueError("你必须传入 --resume_from_checkpoint 来测试加载！")
    # =========================================================================

    if accelerator.is_local_main_process: 
        accelerator.init_trackers("Test-Checkpoint")

    # 3. 屏蔽训练，直接调用评估函数
    if accelerator.is_local_main_process:
        print("\n" + "*"*60)
        print("🚀🚀🚀 开始纯验证测试：见证真正的高分时刻！ 🚀🚀🚀")
        print("*"*60 + "\n")
        
    evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, val_dl, 999, loss_fn_alex, "val", args.output_dir)

    if accelerator.is_local_main_process:
        print("\n✅ 测试结束。请查看终端打印的指标是否恢复到了 0.91 以上。")

    accelerator.end_training()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--prior_root", type=str, default=None)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", type=str, default="work_dirs/Test-Load")
    parser.add_argument("--resume_from_checkpoint", type=str, required=True)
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