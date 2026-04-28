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

def unnormalize_to_255(tensor):
    img = (tensor + 1.0) / 2.0
    return (img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.float32)

# ================= 测试专用 Dataset (按病人抽取子集 & 深度中心裁剪) =================
class MRITestDataset(Dataset):
    def __init__(self, data_root, num_patients=40, seed=42, crop_d=128):
        self.data_root = data_root
        
        all_files = sorted(glob.glob(os.path.join(data_root, '**/*.npz'), recursive=True))
        if len(all_files) == 0:
            raise ValueError(f"未找到数据文件: {data_root}")
            
        all_patients = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in all_files])))
        actual_num = min(num_patients, len(all_patients))
        
        rng = np.random.RandomState(seed)
        selected_patients = set(rng.choice(all_patients, actual_num, replace=False))
        
        self.data_files = []
        
        # 🌟 核心修改 1：深度中心裁剪 (Depth Center Cropping) 🌟
        for pid in selected_patients:
            # 拿到这个病人的所有切片并按顺序排列
            p_files = sorted([f for f in all_files if os.path.basename(os.path.dirname(f)) == pid])
            d = len(p_files)
            nd = crop_d
            
            # 严格按照对齐论文的切片逻辑
            rd = (d - nd) // 2 if d > nd else 0
            p_files_cropped = p_files[rd : rd + nd] if d > nd else p_files
            
            self.data_files.extend(p_files_cropped)
        
        print("\n" + "="*50)
        print(f"🔥 [TEST] 原始数据集共有 {len(all_patients)} 个病人。")
        print(f"🔥 [TEST] 随机抽取了 {actual_num} 个病人进行测试。")
        print(f"🔥 [TEST] 执行 3D Center Cropping (中心 {crop_d} 层)。")
        print(f"🔥 [TEST] 最终参与评估的切片数量为: {len(self.data_files)} 张。")
        print("="*50 + "\n")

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

# ================= 严格对齐对比实验的指标计算 (加入空间裁剪) =================
def compute_metrics(pred_tensor, gt_tensor, mask_tensor, lpips_loss_fn, crop_w=240, crop_h=240):
    
    # 🌟 核心修改 2：空间中心裁剪 (Spatial Center Cropping) 🌟
    B, C, H, W = pred_tensor.shape
    nw, nh = crop_w, crop_h
    
    # 防止生成的图本身比裁剪尺寸还小
    rw = (W - nw) // 2 if W > nw else 0
    rh = (H - nh) // 2 if H > nh else 0
    
    # 按照目标论文的逻辑截取中心有效区域 (H 对应 nh, W 对应 nw)
    pred_tensor_crop = pred_tensor[:, :, rh:rh+nh, rw:rw+nw]
    gt_tensor_crop = gt_tensor[:, :, rh:rh+nh, rw:rw+nw]
    mask_tensor_crop = mask_tensor[:, :, rh:rh+nh, rw:rw+nw]
    
    psnr_paper_list, ssim_paper_list = [], []
    psnr_mask_list, ssim_mask_list = [], []
    mae_list, lpips_list, lpips_mask_list = [], [], []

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

    batch_size = pred_255.shape[0]
    for i in range(batch_size):
        p = pred_255[i, 0]
        g = gt_255[i, 0]
        m = mask_np[i, 0] > 0.5
        
        # 🌟 此处计算的就是目标论文的 Unmasked Global Evaluation (对包含黑边的完整裁剪图计算)
        mse_unmasked = np.mean((p - g) ** 2)
        psnr_paper = 100.0 if mse_unmasked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_unmasked))
        ssim_paper = ssim_func(g, p, data_range=255.0)
        
        psnr_paper_list.append(psnr_paper)
        ssim_paper_list.append(ssim_paper)

        if np.sum(m) == 0: 
            psnr_mask_list.append(0.0)
            ssim_mask_list.append(0.0)
            mae_list.append(0.0)
            continue 

        mae_list.append(np.mean(np.abs(p[m] - g[m])) / 255.0)
        
        mse_masked = np.mean((p[m] - g[m]) ** 2)
        psnr_mask = 100.0 if mse_masked == 0 else 20 * np.log10(255.0 / np.sqrt(mse_masked))
        psnr_mask_list.append(psnr_mask)
        
        _, ssim_map = ssim_func(g, p, data_range=255.0, full=True)
        ssim_mask_list.append(np.mean(ssim_map[m]))

    return psnr_paper_list, ssim_paper_list, psnr_mask_list, ssim_mask_list, mae_list, lpips_list, lpips_mask_list

# ================= 推理与保存核心函数 =================
def run_inference(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, dataloader, lpips_fn, output_dir, args):
    if accelerator.is_local_main_process:
        print(f"\n🚀 开始执行泛化数据集的测试与生成...")
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    all_psnr_p, all_ssim_p, all_psnr_m, all_ssim_m = [], [], [], []
    all_mae, all_lpips, all_lpips_m = [], [], []
    
    pred_save_dir = os.path.join(output_dir, "generated_T1ce_results")
    if accelerator.is_local_main_process:
        os.makedirs(pred_save_dir, exist_ok=True)

    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader, desc="Testing", disable=not accelerator.is_local_main_process, dynamic_ncols=True)):
            
            pix = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
            
            patient_ids = batch["patient_id"] 
            filenames = batch["filename"]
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
            
            # 传入我们新设定的裁剪参数计算指标！
            b_psnr_p, b_ssim_p, b_psnr_m, b_ssim_m, b_mae, b_lpips, b_lpips_m = compute_metrics(
                pred_tensor, gt_tensor, mask, lpips_fn, crop_w=args.crop_w, crop_h=args.crop_h
            )
            
            all_psnr_p.extend(b_psnr_p); all_ssim_p.extend(b_ssim_p)
            all_psnr_m.extend(b_psnr_m); all_ssim_m.extend(b_ssim_m)
            all_mae.extend(b_mae); all_lpips.extend(b_lpips)
            all_lpips_m.extend(b_lpips_m)

            # 🌟 注意：我们保存在磁盘里的，依然是【完整的 512x512 尺寸】，方便你以后做任何事情。
            # 只有计算刚才那些指标时用了裁剪。
            pred_vis = pred_tensor.clamp(0, 1).cpu().numpy()
            gt_vis = gt_tensor.cpu().numpy() 
            
            for i in range(bsz):
                pid = patient_ids[i]  
                fname = filenames[i]
                
                patient_folder = os.path.join(pred_save_dir, pid)
                os.makedirs(patient_folder, exist_ok=True)
                
                npz_path = os.path.join(patient_folder, f"{fname}.npz")
                np.savez(npz_path, pred=pred_vis[i, 0], gt=gt_vis[i, 0])

    avg_metrics = {
        "dataset": "BraTS_2021",
        "val_psnr_paper": np.mean(all_psnr_p),
        "val_ssim_paper": np.mean(all_ssim_p),
        "val_lpips_paper": np.mean(all_lpips),
        "val_psnr_mask": np.mean(all_psnr_m),
        "val_ssim_mask": np.mean(all_ssim_m),
        "val_mae_mask": np.mean(all_mae),
        "val_lpips_mask": np.mean(all_lpips_m)
    }
    
    if accelerator.is_local_main_process:
        print("\n" + "="*50)
        print(f"🏆 泛化实验最终结果汇总 (Aligned with Unmasked Global Eval):")
        print(f"📈 [Paper Style] PSNR: {avg_metrics['val_psnr_paper']:.4f} | SSIM: {avg_metrics['val_ssim_paper']:.4f} | LPIPS: {avg_metrics['val_lpips_paper']:.4f}")
        print(f"📉 [Strict Mask] PSNR: {avg_metrics['val_psnr_mask']:.4f} | SSIM: {avg_metrics['val_ssim_mask']:.4f} | MAE: {avg_metrics['val_mae_mask']:.4f} | LPIPS: {avg_metrics['val_lpips_mask']:.4f}")
        print("="*50 + "\n")
            
    return avg_metrics

def main(args):
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        project_config=ProjectConfiguration(project_dir=args.output_dir),
        kwargs_handlers=[ddp_kwargs]
    )
    
    if accelerator.is_local_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        summary_logger = CSVLogger(os.path.join(args.output_dir, "generalization_test_summary.csv"), 
                                   fieldnames=["dataset", 
                                               "val_psnr_paper", "val_ssim_paper", "val_lpips_paper", 
                                               "val_psnr_mask", "val_ssim_mask", "val_mae_mask", "val_lpips_mask"])
    else:
        summary_logger = None

    set_seed(args.seed)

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
    
    optimizer = torch.optim.AdamW(itertools.chain(controlnet.parameters(), unet.parameters()), lr=1e-5)

    test_dataset = MRITestDataset(args.data_root, num_patients=40, seed=args.seed, crop_d=args.crop_d)
    test_dl = DataLoader(test_dataset, shuffle=False, batch_size=args.test_batch_size, num_workers=args.dataloader_num_workers)

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    controlnet, unet, optimizer, test_dl = accelerator.prepare(controlnet, unet, optimizer, test_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)
    loss_fn_alex = lpips.LPIPS(net='alex').to(accelerator.device)

    if args.resume_from_checkpoint and os.path.exists(args.resume_from_checkpoint):
        accelerator.print(f"🔄 成功加载权重: {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
    else:
        raise ValueError("必须提供一个有效的权重路径 (resume_from_checkpoint) 才能进行泛化测试！")

    accelerator.wait_for_everyone()
    metrics = run_inference(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, test_dl, loss_fn_alex, args.output_dir, args)
    
    if accelerator.is_local_main_process and summary_logger:
        summary_logger.log(metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="BraTS 2021 数据集路径")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", type=str, default="work_dirs/Generalization_Test")
    parser.add_argument("--resume_from_checkpoint", type=str, required=True, help="你的微调模型权重路径")
    parser.add_argument("--test_batch_size", type=int, default=8)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    
    # 🌟 新增参数：和目标论文对齐的裁剪参数
    parser.add_argument("--crop_d", type=int, default=128, help="深度维度保留的中心切片数 (d)")
    parser.add_argument("--crop_w", type=int, default=240, help="空间维度截取的宽度 (nw)")
    parser.add_argument("--crop_h", type=int, default=240, help="空间维度截取的高度 (nh)")
    
    args = parser.parse_args()
    main(args)