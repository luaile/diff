#统计参数量的代码文件
import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from fvcore.nn import FlopCountAnalysis, parameter_count_table
import time

# 导入你自己的 ControlNet (请确保路径正确)
from models.prior_controlnet import PriorControlNetModel

# ==========================================
# 1. 包装器：将你的多模块组合成一个单纯的黑盒
# ==========================================
class LDM_Inference_Wrapper(nn.Module):
    def __init__(self, unet, controlnet):
        super().__init__()
        self.unet = unet
        self.controlnet = controlnet

    def forward(self, noisy_latents, timesteps, enc_hidden, cond):
        down, mid = self.controlnet(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, controlnet_cond=cond, return_dict=False)
        noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
        return noise_pred

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 开始在 {device} 上对 Model A 进行体检...")

    # ==========================================
    # 2. 严格还原你的模型结构
    # ==========================================
    print("加载模型结构中...")
    # 这里用随机初始化的结构即可，不需要加载真实的 ckpt 权重，因为复杂度只和结构有关
    unet = UNet2DConditionModel(sample_size=64, in_channels=4, out_channels=4, cross_attention_dim=768)
    unet.requires_grad_(False)
    # 完全对齐你的 LoRA 配置
    unet = get_peft_model(unet, LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], bias="none"))
    
    # 完全对齐你的 ControlNet 配置 (conditioning_channels=3)
    controlnet = PriorControlNetModel(in_channels=4, conditioning_channels=3, block_out_channels=(320, 640, 1280, 1280), cross_attention_dim=768)
    
    model = LDM_Inference_Wrapper(unet, controlnet).to(device)
    model.eval()

    # ==========================================
    # 3. 构造 512x512 的假切片数据 (Batch Size 必须是 1)
    # ==========================================
    bsz = 1
    # VAE encode 之后的尺寸是 512/8 = 64
    noisy_latents = torch.randn(bsz, 4, 64, 64, device=device) 
    timesteps = torch.tensor([500], device=device).long()
    enc_hidden = torch.randn(bsz, 77, 768, device=device)
    # 你的 cond 尺寸
    cond = torch.randn(bsz, 3, 512, 512, device=device) 
    
    inputs = (noisy_latents, timesteps, enc_hidden, cond)

    # ==========================================
    # 测算 A: 参数量 (Params)
    # ==========================================
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📊 【测算 A: 参数量】")
    print(f" - 总参数量 (Total): {total_params / 1e6:.2f} M")
    print(f" - 可训练参数量 (Trainable): {trainable_params / 1e6:.2f} M")

    # ==========================================
    # 测算 B: 计算量 (FLOPs) - 单次去噪步
    # ==========================================
    flops = FlopCountAnalysis(model, inputs)
    flops.unsupported_ops_warnings(False) # 屏蔽烦人的警告
    total_flops = flops.total()
    print(f"\n🖥️ 【测算 B: 计算量】")
    print(f" - 单步 FLOPs: {total_flops / 1e9:.2f} G")

    # ==========================================
    # 测算 C: 显存与耗时 (Peak VRAM & Time)
    # ==========================================
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 热身 (让 GPU 满载)
    with torch.no_grad():
        for _ in range(10):
            _ = model(*inputs)

    # 精准计时
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    runs = 50
    with torch.no_grad():
        start_event.record()
        for _ in range(runs):
            _ = model(*inputs)
        end_event.record()
        torch.cuda.synchronize()

    avg_time = start_event.elapsed_time(end_event) / runs / 1000.0 # 转为秒
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) # 转为 GB

    print(f"\n⚡ 【测算 C: 推理效率】")
    print(f" - 单切片推理耗时: {avg_time:.4f} 秒/切片")
    print(f" - 峰值显存占用: {peak_vram:.2f} GB")
    print("="*40)

if __name__ == "__main__":
    main()