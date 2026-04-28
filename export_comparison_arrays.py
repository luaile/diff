#!/usr/bin/env python
# coding=utf-8

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from diffusers.utils.import_utils import is_xformers_available

from models.prior_controlnet import PriorControlNetModel
from data.dataset import MRIDataset

# ================= 目标病人列表 =================
TARGET_PATIENTS = [
    "lihanju241231", "sunyumei24117", "sunyumei241231", 
    "wangjinxia241231", "chenyan241230", "gaojingui241230", 
    "zhangshanzhong241230", "wangfuqi241231", "wangguixiang241231"
]

def tensor_to_2d_numpy(tensor):
    img = tensor.clamp(-1, 1) * 0.5 + 0.5
    return img.squeeze().cpu().numpy()

# ================= 🌟 核心魔法：目标切片过滤器 =================
class TargetWrapper(Dataset):
    """
    不修改原代码的前提下，透视 MRIDataset，只提取目标病人的数据
    """
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.valid_indices = []
        self.valid_paths = []
        
        # 寻找 MRIDataset 里的真实文件列表 (你代码里用的是 data_files)
        if hasattr(base_dataset, 'data_files'):
            files = base_dataset.data_files
            for i, f in enumerate(files):
                # 转为字符串的小写绝对路径
                f_str = str(f).lower().replace("_", "").replace("-", "").replace(" ", "")
                for p in TARGET_PATIENTS:
                    p_str = p.lower().replace("_", "").replace("-", "").replace(" ", "")
                    if p_str in f_str:
                        self.valid_indices.append(i)
                        self.valid_paths.append(str(f)) # 保存最原始的绝对路径
                        break
        else:
            print("⚠️ 警告：无法找到 data_files 属性！")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        batch = self.base_dataset[real_idx]
        # 🟢 将真实的绝对路径强行塞进 batch 里！
        batch["true_path"] = self.valid_paths[idx]
        return batch

# ==============================================================

def run_inference_for_targets(accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, target_dl, ckpt_path, desc):
    print(f"\n🔄 正在加载权重: {ckpt_path} ({desc})")
    accelerator.load_state(ckpt_path)
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)
    pipeline = UniPCMultistepScheduler.from_config(noise_scheduler.config)
    
    results = {}
    
    with torch.no_grad():
        for step, batch in enumerate(tqdm(target_dl, desc=f"Infer {desc}", dynamic_ncols=True)):
            # 🟢 直接提取真实的绝对路径
            true_path = batch["true_path"][0] 
            
            # 解析路径： /.../stage2_ready/lihanju241231/019.npz -> 病人名和切片名
            parts = true_path.split(os.sep)
            patient_name = parts[-2]
            slice_name = parts[-1].split('.')[0]
            
            save_key = f"{patient_name}/{slice_name}" # 作为字典的唯一 Key
            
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
            
            pred_tensor = vae.decode(latents / vae.config.scaling_factor).sample
            
            results[save_key] = {
                "pred": tensor_to_2d_numpy(pred_tensor),
                "gt": tensor_to_2d_numpy(pix),
                "mask": mask.squeeze().cpu().numpy() 
            }
            
    return results

def main(args):
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    set_seed(args.seed)

    if accelerator.is_local_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        print("\n" + "="*60)
        print(f"🚀 启动极速透视提取器 (仅针对目标病人)...")
        print("="*60 + "\n")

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
    
    # 1. 正常加载原数据集
    train_dataset = MRIDataset(args.data_root, split='train', val_split=0.1)
    val_dataset = MRIDataset(args.data_root, split='val', val_split=0.1)
    
    # 2. 🟢 核心：用 Wrapper 过滤，只保留目标病人！
    train_target = TargetWrapper(train_dataset)
    val_target = TargetWrapper(val_dataset)
    
    # 将过滤后的数据集合并
    full_target_dataset = ConcatDataset([train_target, val_target])
    target_dl = DataLoader(full_target_dataset, shuffle=False, batch_size=1, num_workers=2)
    
    if accelerator.is_local_main_process:
        print(f"✅ 过滤完成！在 {len(train_dataset) + len(val_dataset)} 张切片中，精准锁定目标切片: {len(full_target_dataset)} 张")

    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    controlnet, unet, target_dl = accelerator.prepare(controlnet, unet, target_dl)
    vae.to(accelerator.device, dtype=torch.float32); text_encoder.to(accelerator.device, dtype=torch.float32)

    # 分别运行两个模型
    results_c = run_inference_for_targets(
        accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, 
        target_dl, args.model_c_ckpt, "Model_C_Without_Lstat"
    )
    
    results_d = run_inference_for_targets(
        accelerator, vae, unet, controlnet, noise_scheduler, text_encoder, tokenizer, 
        target_dl, args.model_d_ckpt, "Model_D_With_Lstat"
    )

    # 合并并分类保存
    if accelerator.is_local_main_process:
        print("\n💾 正在生成并保存矩阵...")
        
        saved_count = 0
        for save_key in results_c.keys():
            if save_key not in results_d:
                continue
                
            # save_key 格式为 "lihanju241231/019"，直接用来建目录
            patient_slice_dir = os.path.join(args.output_dir, save_key)
            os.makedirs(patient_slice_dir, exist_ok=True)
            
            gt_img = results_c[save_key]["gt"]
            mask_img = results_c[save_key]["mask"]
            model_c_img = results_c[save_key]["pred"]
            model_d_img = results_d[save_key]["pred"]
            
            np.save(os.path.join(patient_slice_dir, "gt_img.npy"), gt_img)
            np.save(os.path.join(patient_slice_dir, "mask_img.npy"), mask_img)
            np.save(os.path.join(patient_slice_dir, "model_c_img.npy"), model_c_img)
            np.save(os.path.join(patient_slice_dir, "model_d_img.npy"), model_d_img)
            
            saved_count += 1

        print(f"\n🎉 提取大功告成！共成功保存了 {saved_count} 个切片文件夹至: {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--model_c_ckpt", type=str, required=True)
    parser.add_argument("--model_d_ckpt", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="work_dirs/Numpy_Comparisons")
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)