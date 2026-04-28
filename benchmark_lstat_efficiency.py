import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL

def benchmark_lstat_estimate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae").to(device)
    vae.eval()
    
    # 我们测两个不爆显存的分辨率：128x128(对应16x16) 和 256x256(对应32x32)
    resolutions = [16, 32] 
    vram_results = []

    print("🚀 开始通过小比例模型外推方案 A 的真实开销...")

    for res in resolutions:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        latents = torch.randn(2, 4, res, res, device=device).requires_grad_(True)
        gt_latents = torch.randn(2, 4, res, res, device=device)
        
        # 模拟方案 A 的完整反向传播过程
        decoded = vae.decode(latents / 0.18215).sample 
        loss = F.l1_loss(decoded, vae.decode(gt_latents / 0.18215).sample)
        loss.backward()
        
        vram = torch.cuda.max_memory_allocated() / (1024**3)
        vram_results.append(vram)
        print(f"分辨率 {res*8}x{res*8} 时的方案 A 显存: {vram:.2f} GB")

    # 根据线性增长特性推算 512x512
    # 256 是 128 像素量的 4 倍，512 是 256 像素量的 4 倍
    # 简单线性外推公式：VRAM_512 = VRAM_256 + (VRAM_256 - VRAM_128) * 3 (考虑基础占用和增长)
    vram_512_est = vram_results[1] + (vram_results[1] - vram_results[0]) * 3
    print(f"\n📏 理论推算 512x512 时的方案 A 显存: {vram_512_est:.2f} GB")

if __name__ == "__main__":
    benchmark_lstat_estimate()