import os
import random
import numpy as np
import matplotlib.pyplot as plt

def main():
    # 你的大 npz 数据集目录
    base_dir = "/data2/dataset/zhoulin/Ag/inference_ready"
    output_image_path = "random_mri_visualization.png"
    
    print("="*60)
    print("🔍 开始随机抽取切片进行可视化...")
    print("="*60)

    # 1. 遍历目录，收集所有 npz 文件的绝对路径
    npz_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith('.npz'):
                npz_files.append(os.path.join(root, file))
                
    if not npz_files:
        print(f"❌ 错误：在 {base_dir} 下没有找到任何 .npz 文件！")
        return
        
    # 2. 随机盲抽一个文件
    random_file = random.choice(npz_files)
    
    # 提取病人和切片信息（用于图片标题）
    path_parts = random_file.split(os.sep)
    patient_name = path_parts[-2]
    slice_name = path_parts[-1]
    
    print(f"🎲 抽中文件: 病人 [{patient_name}], 切片 [{slice_name}]")
    print(f"📂 路径: {random_file}")

    # 3. 加载 npz 数据
    try:
        data = np.load(random_file)
        
        # 提取 6 个模态，并使用 squeeze() 消除多余的单维 (比如 1x512x512 变 512x512)
        t1 = data['t1'].squeeze()
        t2 = data['t2'].squeeze()
        flair = data['flair'].squeeze()
        dwi = data['dwi'].squeeze()
        real_t1ce = data['real_t1ce'].squeeze()
        pre_t1ce = data['pre_t1ce'].squeeze()
        
    except Exception as e:
        print(f"❌ 读取数据失败: {e}")
        return

    # 4. 开始使用 matplotlib 绘图 (2行3列)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 设置大标题
    fig.suptitle(f"Patient: {patient_name} | Slice: {slice_name}", fontsize=18, fontweight='bold')
    
    # 第一行：基础序列
    axes[0, 0].imshow(t1, cmap='gray')
    axes[0, 0].set_title('T1', fontsize=14)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(t2, cmap='gray')
    axes[0, 1].set_title('T2', fontsize=14)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(flair, cmap='gray')
    axes[0, 2].set_title('FLAIR', fontsize=14)
    axes[0, 2].axis('off')
    
    # 第二行：DWI 与 增强对比
    axes[1, 0].imshow(dwi, cmap='gray')
    axes[1, 0].set_title('DWI', fontsize=14)
    axes[1, 0].axis('off')
    
    # 真实 T1ce (标绿字提示)
    axes[1, 1].imshow(real_t1ce, cmap='gray')
    axes[1, 1].set_title('Real T1ce (Ground Truth)', fontsize=14, color='green')
    axes[1, 1].axis('off')
    
    # 预测 T1ce (标红字提示)
    axes[1, 2].imshow(pre_t1ce, cmap='gray')
    axes[1, 2].set_title('Pre T1ce (Generated)', fontsize=14, color='red')
    axes[1, 2].axis('off')
    
    # 调整布局，防止标题重叠
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # 5. 保存图片
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print("-" * 60)
    print(f"✅ 可视化完成！图片已保存到当前目录下的: {output_image_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()