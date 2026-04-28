#!/usr/bin/env python
# coding=utf-8

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from PIL import Image
import glob
from sklearn.model_selection import train_test_split

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from diffusers.utils.import_utils import is_xformers_available
from models.prior_controlnet import PriorControlNetModel

# ================= 1. 内置全量 Dataset：支持 train/val/all 三种逻辑 =================
class InferenceDataset(Dataset):
    def __init__(self, data_root, split='all', val_split=280, seed=42):
        self.data_root = data_root
        
        # 扫描所有切片
        all_files = sorted(glob.glob(os.path.join(data_root, '**/*.npz'), recursive=True))
        if len(all_files) == 0:
            raise ValueError(f"❌ 路径下未找到数据: {data_root}")
        
        # 提取所有病人 ID
        all_patients = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in all_files])))
        self.global_first_pid = all_patients[0] # 记录全数据集第一个病人

        if split == 'all':
            target_patients = set(all_patients)
        else:
            # 严格按照你训练时的 Seed=42 划分逻辑，保证 val 对应的就是那 280 人
            train_p, val_p = train_test_split(all_patients, test_size=val_split, random_state=seed)
            target_patients = set(train_p if split == 'train' else val_p)
        
        self.data_files = [f for f in all_files if os.path.basename(os.path.dirname(f)) in target_patients]
        print(f"📦 [{split.upper()} 模式] 已加载 {len(target_patients)} 个病人，共 {len(self.data_files)} 张切片。")

    def __len__(self):
        return len(self.data_files)

    def __getitem__(self, idx):
        path = self.data_files[idx]
        patient_id = os.path.basename(os.path.dirname(path))
        filename = os.path.splitext(os.path.basename(path))[0]
        
        data = np.load(path)
        # 🌟 严格对齐消融实验 C：T1 [1,512,512] + Prior [4,512,512]
        prior = data['prior'].astype(np.float32) 
        t1 = data['t1'].astype(np.float32)       
        input_numpy = np.concatenate([t1, prior], axis=0) # [5, 512, 512]
        
        return {
            "conditioning_pixel_values": torch.from_numpy(input_numpy), 
            "patient_id": patient_id,
            "filename": filename                         
        }

def main(args):
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    set_seed(args.seed)

    if accelerator.is_local_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    # 2. 模型初始化
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    
    vae.requires_grad_(False); text_encoder.requires_grad_(False); unet.requires_grad_(False)
    unet = get_peft_model(unet, LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], bias="none"))
    
    # 🌟 这里的 conditioning_channels=3 必须对应你训练时的参数
    controlnet = PriorControlNetModel(in_channels=4, conditioning_channels=3, block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768)
    
    if is_xformers_available():
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
        vae.enable_xformers_memory_efficient_attention()

    noise_scheduler = UniPCMultistepScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    # 3. 加载数据
    dataset = InferenceDataset(args.data_root, split=args.split)
    first_pid = dataset.global_first_pid
    dataloader = DataLoader(dataset, shuffle=False, batch_size=args.batch_size, num_workers=args.dataloader_num_workers)

    controlnet, unet, dataloader = accelerator.prepare(controlnet, unet, dataloader)
    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device, dtype=torch.float32)

    if accelerator.is_local_main_process:
        print(f"🔄 载入模型权重: {args.checkpoint_path}")
    accelerator.load_state(args.checkpoint_path)
    
    controlnet.eval(); unet.eval()
    unet_infer = accelerator.unwrap_model(unet)
    controlnet_infer = accelerator.unwrap_model(controlnet)

    # 4. 推理循环
    with torch.no_grad():
        for batch in tqdm(dataloader, disable=not accelerator.is_local_main_process, dynamic_ncols=True):
            cond = batch["conditioning_pixel_values"].to(accelerator.device, dtype=torch.float32)
            patient_ids = batch["patient_id"]
            filenames = batch["filename"]
            bsz = cond.shape[0]

            # 💡 脑部掩码：只要输入模态在此处全为0，生成值就强制置为 0.0 (绝对黑背景)
            brain_mask = (cond.abs().sum(dim=1, keepdim=True) > 1e-5).float()

            enc_hidden = text_encoder(tokenizer([""]*bsz, return_tensors="pt", padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids.to(accelerator.device))[0]
            latents = torch.randn(bsz, 4, 64, 64, device=accelerator.device, dtype=torch.float32) * noise_scheduler.init_noise_sigma
            noise_scheduler.set_timesteps(args.num_inference_steps) 
            
            for t in noise_scheduler.timesteps:
                inp = noise_scheduler.scale_model_input(latents, t)
                down, mid = controlnet_infer(inp, t, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
                noise_pred = unet_infer(inp, t, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                latents = noise_scheduler.step(noise_pred, t, latents).prev_sample
            
            # 解码
            pred_tensor = vae.decode(latents / vae.config.scaling_factor).sample[:, 0:1]
            # 🌟 核心：先限制范围，再应用脑部掩码，确保背景完全是 0
            pred_tensor = pred_tensor.clamp(0, 1) * brain_mask
            pred_numpy = pred_tensor.cpu().numpy()

            # 5. 存储
            for i in range(bsz):
                pid = patient_ids[i]
                fname = filenames[i]
                img_data = pred_numpy[i, 0]

                patient_dir = os.path.join(args.output_dir, pid)
                os.makedirs(patient_dir, exist_ok=True)
                
                # 永远保存 .npy 用于下游
                np.save(os.path.join(patient_dir, f"{fname}.npy"), img_data)

                # 🌟 只有第一个病人保存 .png
                if pid == first_pid:
                    img_uint8 = (img_data * 255.0).clip(0, 255).astype(np.uint8)
                    Image.fromarray(img_uint8).save(os.path.join(patient_dir, f"{fname}.png"))

    accelerator.wait_for_everyone()
    if accelerator.is_local_main_process:
        print(f"✅ 推理成功！结果已保存至: {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="generated_all_final")
    # 🌟 补回这个参数，防止报错！
    parser.add_argument("--split", type=str, default="all", choices=["train", "val", "all"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    args = parser.parse_args()
    main(args)