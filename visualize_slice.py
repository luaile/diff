import os
import numpy as np
import matplotlib.pyplot as plt

def main():
    # 更新为你报错信息中的实际路径
    data_root = "/data2/dataset/zhoulin/Ag/processed_npy1_clean/"
    patient_id = "zhangshanzhong241230"
    slice_idx = "11"
    
    patient_dir = os.path.join(data_root, patient_id)
    
    if not os.path.exists(patient_dir):
        print(f"❌ 找不到病人文件夹: {patient_dir}")
        return
        
    print(f"📂 成功进入病人目录: {patient_dir}")
    
    # 寻找对应序号的切片文件 (同时兼容 .npz 和 .npy)
    target_file = None
    for file in os.listdir(patient_dir):
        if file.endswith(".npz") or file.endswith(".npy"):
            name_without_ext = os.path.splitext(file)[0]
            # 兼容 '11', '011', '0011' 等命名
            if name_without_ext == slice_idx or name_without_ext.lstrip('0') == slice_idx:
                target_file = os.path.join(patient_dir, file)
                break
                
    if target_file is None:
        print(f"❌ 在 {patient_dir} 下没有找到代表第 {slice_idx} 张切片的文件。")
        return

    print(f"✅ 精准提取文件: {target_file}")
    
    # 读取数据
    data = np.load(target_file, allow_pickle=True)
    arrays_to_plot = []
    
    # 针对 .npz 格式进行解包解析
    if isinstance(data, np.lib.npyio.NpzFile):
        print("  正在解析 .npz 压缩包...")
        for key in data.files:
            val = data[key]
            print(f"  -> 提取出序列 [{key}], 形状: {val.shape}")
            if val.ndim == 3:  # 形状如果包含通道数 [C, H, W]
                for c in range(val.shape[0]):
                    arrays_to_plot.append((f"{key}_C{c}", val[c]))
            elif val.ndim == 2: # 如果已经是二维图像 [H, W]
                arrays_to_plot.append((f"{key}", val))
                
    # 兼容原来的 .npy 字典存储格式
    elif data.shape == (): 
        data_dict = data.item()
        for key, val in data_dict.items():
            if isinstance(val, np.ndarray):
                if val.ndim == 3:
                    for c in range(val.shape[0]):
                        arrays_to_plot.append((f"{key}_C{c}", val[c]))
                elif val.ndim == 2:
                    arrays_to_plot.append((f"{key}", val))
    
    # 兼容原来的 .npy 纯数组格式
    elif isinstance(data, np.ndarray): 
        if data.ndim == 3:
            for c in range(data.shape[0]):
                arrays_to_plot.append((f"Channel_{c}", data[c]))
        elif data.ndim == 2:
            arrays_to_plot.append(("Image", data))

    if not arrays_to_plot:
        print("❌ 未能解析出图像，请检查文件内部的数据维度。")
        return

    # 开始可视化画图
    target_titles = ["T1", "T2", "FLAIR", "DWI", "T1-CE", "Mask"]
    num_plots = len(arrays_to_plot)
    fig, axes = plt.subplots(1, num_plots, figsize=(3 * num_plots, 4))
    if num_plots == 1:
        axes = [axes]
        
    for i, (title, img) in enumerate(arrays_to_plot):
        img_rotated = np.rot90(img, k=-1)
        # 按顺序替换标题 (防越界保护：如果解包出超过6张图，超出部分保留原名)
        display_title = target_titles[i] if i < len(target_titles) else original_title
        axes[i].imshow(img_rotated, cmap='gray')
        axes[i].set_title(display_title, fontsize=14, fontweight='bold')
        axes[i].axis('off')
        
    plt.tight_layout()
    save_name = f"{patient_id}_slice{slice_idx}_exact_visual.png"
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"🎉 搞定！可视化结果已保存为当前目录下的: {save_name}")

if __name__ == "__main__":
    main()