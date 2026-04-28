#!/usr/bin/env python
# coding=utf-8

import os
import argparse
import glob
import itertools
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import csv
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func
import lpips 

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from diffusers.utils.import_utils import is_xformers_available
from models.prior_controlnet import PriorControlNetModel

# ================= 核心工具类：统计损失 =================
class LatentStatisticsLoss(torch.nn.Module):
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
    img = (tensor + 1.0) / 2.0
    return (img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.float32)

# ================= 少样本域适应专用 Dataset =================
class MRIBraTSFewShotDataset(Dataset):
    def __init__(self, data_root, split='train', num_shot=50, num_val=100, seed=42, crop_d=128):
        self.data_root = data_root
        self.split = split
        
        all_files = sorted(glob.glob(os.path.join(data_root, '**/*.npz'), recursive=True))
        if len(all_files) == 0:
            raise ValueError(f"未找到数据文件: {data_root}")
            
        all_patients = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in all_files])))
        
        rng = np.random.RandomState(seed)
        rng.shuffle(all_patients)
        
        if split == 'train':
            selected_patients = set(all_patients[:num_shot])
        else:
            selected_patients = set(all_patients[num_shot : num_shot + num_val])
            
        self.data_files = []
        
        for pid in selected_patients:
            p_files = sorted([f for f in all_files if os.path.basename(os.path.dirname(f)) == pid])
            d = len(p_files)
            nd = crop_d
            rd = (d - nd) // 2 if d > nd else 0
            p_files_cropped = p_files[rd : rd + nd] if d > nd else p_files
            self.data_files.extend(p_files_cropped)
        
        print(f"🔥 [Few-Shot {split.upper()}] 抽取了 {len(selected_patients)} 个病人，共 {len(self.data_files)} 张核心切片。")

    def __len__(self):
        return len(self.data_files)

    def __getitem__(self, idx):
        path = self.data_files[idx]
        patient_id = os.path.basename(os.path.dirname(path))
        filename = os.path.splitext(os.path.basename(path))[0]
        
        data = np.load(path)
        prior = data['prior'].astype(np.float32) 
        t1 = data['t1'].astype(np.float32)       
        t1ce = data['t1ce'].astype(np.float32)   
        
        if 'mask' in data:
            mask = data['mask'].astype(np.float32)
        else:
            mask = (t1 > 1e-5).astype(np.float32)

        input_numpy = np.concatenate([t1, prior], axis=0)
        
        return {
            "pixel_values": torch.from_numpy(t1ce),      
            "conditioning_pixel_values": torch.from_numpy(input_numpy), 
            "mask": torch.from_numpy(mask),              
            "patient_id": patient_id, 
            "filename": filename                         
        }

# ================= 对齐文献的空间裁剪评估指标 =================
def compute_metrics(pred_tensor, gt_tensor, mask_tensor, lpips_loss_fn, crop_w=240, crop_h=240):
    B, C, H, W = pred_tensor.shape
    nw, nh = crop_w, crop_h
    rw = (W - nw) // 2 if W > nw else 0
    rh = (H - nh) // 2 if H > nh else 0
    
    pred_tensor_crop = pred_tensor[:, :, rh:rh+nh, rw:rw+nw]
    gt_tensor_crop = gt_tensor[:, :, rh:rh+nh, rw:rw+nw]
    mask_tensor_crop = mask_tensor[:, :, rh:rh+nh, rw:rw+nw]
    
    psnr_paper_list, ssim_paper_list, psnr_mask_list, ssim_mask_list, mae_list, lpips_list, lpips_mask_list = [], [], [], [], [], [], []

    pred_lpips = pred_tensor_crop.repeat(1, 3, 1, 1).clamp(-1, 1)
    gt_lpips = gt_tensor_crop.repeat(1, 3, 1, 1).clamp(-1, 1)
    with torch.no_grad():
        lpips_val = lpips_loss_fn(pred_lpips, gt_lpips).squeeze().cpu().numpy()
        if lpips_val.ndim == 0: lpips_list.append(lpips_val)
        else: lpips_list.extend(lpips_val)

    black_bg = torch.tensor(-1.0, dtype=pred_tensor_crop.dtype, device=pred_tensor_crop.device)
    pred_tensor_masked = torch.where(mask_tensor_crop > 0.5, pred_tensor_crop, black_bg)
    gt_tensor_masked = torch.where(mask_tensor_crop > 0.5, gt_tensor_crop, black_bg)
    
    pred_lpips_m = pred_tensor_masked.repeat(1, 3, 1, 1).clamp(-1, 1)
    gt_lpips_m = gt_tensor_masked.repeat(1, 3, 1, 1).clamp(-1, 1)
    
    with torch.no_grad():
        lpips_mask_val = lpips_loss_fn(pred_lpips_m, gt_lpips_m).squeeze().cpu().numpy()
        if lpips_mask_val.ndim == 0: lpips_mask_list.append(lpips_mask_val)
        else: lpips_mask_list.extend(lpips_mask_val)

    pred_255 = unnormalize_to_255(pred_tensor_crop)
    gt_255 = unnormalize_to_255(gt_tensor_crop)
    mask_np = mask_tensor_crop.cpu().numpy()

    for i in range(pred_255.shape[0]):
        p = pred_255[i, 0]; g = gt_255[i, 0]; m = mask_np[i, 0] > 0.5
        
        mse_unmasked = np.mean((p - g) ** 2)
        psnr_paper_list.append(100.0 if mse_unmasked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_unmasked)))
        ssim_paper_list.append(ssim_func(g, p, data_range=255.0))

        if np.sum(m) == 0: 
            psnr_mask_list.append(0.0); ssim_mask_list.append(0.0); mae_list.append(0.0)
            continue 

        mae_list.append(np.mean(np.abs(p[m] - g[m])) / 255.0)
        mse_masked = np.mean((p[m] - g[m]) ** 2)
        psnr_mask_list.append(100.0 if mse_masked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_masked)))
        _, ssim_map = ssim_func(g, p, data_range=255.0, full=True)
        ssim_mask_list.append(np.mean(ssim_map[m]))

    return psnr_paper_list, ssim_paper_list, psnr_mask_list, ssim_mask_list, mae_list, lpips_list, lpips_mask_list

# ================= 评估循环 =================
def evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, dataloader, epoch, lpips_fn, output_dir, args):
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    all_psnr_p, all_ssim_p, all_psnr_m, all_ssim_m, all_mae, all_lpips, all_lpips_m = [], [], [], [], [], [], []
    vis_images = []

    with torch.no_grad():
        # 🟢 单卡无需 disable 进度条，直接显示即可
        for step, batch in enumerate(tqdm(dataloader, desc=f"Eval Epoch {epoch}", dynamic_ncols=True)):
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
            bsz = pix.shape[0]
            
            enc_hidden = text_encoder(tokenizer([""]*bsz, return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]
            
            latents = torch.randn(bsz, 4, 64, 64, device=accelerator.device, dtype=torch.float32) * pipeline.init_noise_sigma
            pipeline.set_timesteps(20) 
            
            for t in pipeline.timesteps:
                inp = pipeline.scale_model_input(latents, t)
                down, mid = controlnet_infer(inp, t, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                noise_pred = unet_infer(inp, t, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                latents = pipeline.step(noise_pred, t, latents).prev_sample
            
            pred_tensor = vae.decode(latents / vae.config.scaling_factor).sample[:, 0:1]
            gt_tensor = pix
            
            b_psnr_p, b_ssim_p, b_psnr_m, b_ssim_m, b_mae, b_lpips, b_lpips_m = compute_metrics(
                pred_tensor, gt_tensor, mask, lpips_fn, crop_w=args.crop_w, crop_h=args.crop_h
            )
            
            all_psnr_p.extend(b_psnr_p); all_ssim_p.extend(b_ssim_p)
            all_psnr_m.extend(b_psnr_m); all_ssim_m.extend(b_ssim_m)
            all_mae.extend(b_mae); all_lpips.extend(b_lpips); all_lpips_m.extend(b_lpips_m)

            if len(vis_images) < 4:
                p_vis = pred_tensor.clamp(0, 1).cpu().numpy()[0, 0]
                g_vis = gt_tensor.cpu().numpy()[0, 0]
                c_vis = cond.cpu().numpy()[0, 0]
                vis_images.append((c_vis, g_vis, p_vis, np.abs(p_vis - g_vis)))

    avg_metrics = {
        "val_psnr_paper": np.mean(all_psnr_p),
        "val_ssim_paper": np.mean(all_ssim_p),
        "val_lpips_paper": np.mean(all_lpips),
        "val_psnr_mask": np.mean(all_psnr_m),
        "val_ssim_mask": np.mean(all_ssim_m),
        "val_mae_mask": np.mean(all_mae),
        "val_lpips_mask": np.mean(all_lpips_m)
    }
    
    print(f"📈 [Paper Eval] PSNR: {avg_metrics['val_psnr_paper']:.4f} | SSIM: {avg_metrics['val_ssim_paper']:.4f} | LPIPS: {avg_metrics['val_lpips_paper']:.4f}")
    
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
    plt.close(fig)
            
    return avg_metrics

# ================= 主训练逻辑 =================
def main(args):
    # 🟢 纯净单卡：移除了 DDP 专属配置
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=ProjectConfiguration(project_dir=args.output_dir)
    )
    
    if accelerator.is_local_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        summary_logger = CSVLogger(os.path.join(args.output_dir, "few_shot_domain_adaptation.csv"), 
                                   fieldnames=["epoch", "learning_rate", "train_loss",
                                               "val_psnr_paper", "val_ssim_paper", "val_lpips_paper", 
                                               "val_psnr_mask", "val_ssim_mask", "val_mae_mask", "val_lpips_mask"])
    else:
        summary_logger = None

    set_seed(args.seed)

    # 模型加载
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
        
    unet.enable_gradient_checkpointing()
    controlnet.enable_gradient_checkpointing()
    
    optimizer = torch.optim.AdamW(itertools.chain(controlnet.parameters(), unet.parameters()), lr=args.learning_rate)
    
    # 🌟 载入少样本数据
    train_dataset = MRIBraTSFewShotDataset(args.data_root, split='train', num_shot=args.num_shot, num_val=args.num_val, seed=args.seed, crop_d=args.crop_d)
    val_dataset = MRIBraTSFewShotDataset(args.data_root, split='val', num_shot=args.num_shot, num_val=args.num_val, seed=args.seed, crop_d=args.crop_d)

    use_persistent = (args.dataloader_num_workers > 0)
    train_dl = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers, persistent_workers=use_persistent, drop_last=True)
    val_dl = DataLoader(val_dataset, shuffle=False, batch_size=max(1, args.train_batch_size * 2), num_workers=2)

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    controlnet, unet, optimizer, train_dl, val_dl = accelerator.prepare(controlnet, unet, optimizer, train_dl, val_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)
    stat_loss_fn = LatentStatisticsLoss().to(accelerator.device)

    # 🌟 核心：加载你的私有域预训练权重，作为域适应的起点
    if args.resume_from_checkpoint and os.path.exists(args.resume_from_checkpoint):
        accelerator.print(f"🔄 正在加载私有域预训练权重: {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
        # 强制覆盖学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = args.learning_rate
    else:
        raise ValueError("少样本微调必须基于你之前的权重！请提供正确的 resume_from_checkpoint")

    # 4. 微调循环 (建议 10-20 个 Epoch 足矣)
    for epoch in range(args.num_train_epochs):
        controlnet.train(); unet.train()
        progress_bar = tqdm(total=len(train_dl), disable=not accelerator.is_local_main_process, dynamic_ncols=True)
        progress_bar.set_description(f"Domain Adapt Epoch {epoch}")
        
        avg_loss = 0.0
        for step, batch in enumerate(train_dl):
            with accelerator.accumulate(controlnet):
                pix = batch["pixel_values"].to(dtype=torch.float32)
                cond = batch["conditioning_pixel_values"].to(dtype=torch.float32)
                bsz = pix.shape[0]
                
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

                loss_content = F.mse_loss(pred_original_latents.float(), latents_gt.float())
                loss_stat = stat_loss_fn(pred_original_latents.float(), latents_gt.float())
                loss_noise = F.mse_loss(noise_pred.float(), noise.float())

                loss = loss_noise + 1.0 * loss_content + 0.5 * loss_stat

                accelerator.backward(loss)
                optimizer.step(); optimizer.zero_grad()

                if accelerator.sync_gradients:
                    avg_loss = loss.item()
                progress_bar.update(1)
                progress_bar.set_postfix(total=f"{avg_loss:.4f}", stat=f"{loss_stat.item():.4f}")

        # 🌟 单卡无需频繁 wait_for_everyone
        if epoch % 2 == 0 or epoch == args.num_train_epochs - 1:
            val_metrics = evaluate_model(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, val_dl, epoch, loss_fn_alex, args.output_dir, args)
            
            if accelerator.is_local_main_process:
                log_data = {
                    "epoch": epoch,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "train_loss": avg_loss,
                    **val_metrics    
                }
                if summary_logger: summary_logger.log(log_data)
                
                save_path = os.path.join(args.output_dir, f"domain_adapt-epoch-{epoch}")
                accelerator.save_state(save_path)
                print(f"💾 Saved adaptation checkpoint to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="BraTS 2021 数据集路径")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", type=str, default="work_dirs/FewShot_Domain_Adaptation")
    parser.add_argument("--resume_from_checkpoint", type=str, required=True, help="必须填入你的内部数据集预训练权重")
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=10, help="少样本微调通常 10-20 轮就足够了")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-6, help="学习率稍微低一点")
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    
    parser.add_argument("--num_shot", type=int, default=50, help="用于微调的极少量病人数量")
    parser.add_argument("--num_val", type=int, default=100, help="用于验证的病人数量")
    parser.add_argument("--crop_d", type=int, default=128)
    parser.add_argument("--crop_w", type=int, default=240)
    parser.add_argument("--crop_h", type=int, default=240)
    
    args = parser.parse_args()
    main(args)