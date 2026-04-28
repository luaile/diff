import os
import numpy as np
from tqdm import tqdm

def main():
    # ---------------- 1. 配置路径 ----------------
    generated_dir = "/data2/dataset/zhoulin/downstream_tasks/generated_t1ce_val"
    clean_dir = "/data2/dataset/zhoulin/Ag/processed_npy1_clean"
    output_dir = "/data2/dataset/zhoulin/Ag/inference_ready"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("🚀 开始进行数据融合打包...")
    print("="*60)

    # ---------------- 2. 找病人交集 ----------------
    if not os.path.exists(generated_dir) or not os.path.exists(clean_dir):
        print("❌ 错误：输入目录不存在，请检查路径。")
        return

    gen_patients = set([d for d in os.listdir(generated_dir) if os.path.isdir(os.path.join(generated_dir, d))])
    clean_patients = set([d for d in os.listdir(clean_dir) if os.path.isdir(os.path.join(clean_dir, d))])
    
    common_patients = sorted(list(gen_patients.intersection(clean_patients)))
    print(f"✅ 找到 {len(common_patients)} 个共同的病人文件夹。")

    total_slices_processed = 0

    # ---------------- 3. 遍历病人处理切片 ----------------
    for patient in tqdm(common_patients, desc="处理病人数据"):
        patient_gen_dir = os.path.join(generated_dir, patient)
        patient_clean_dir = os.path.join(clean_dir, patient)
        patient_out_dir = os.path.join(output_dir, patient)
        
        os.makedirs(patient_out_dir, exist_ok=True)
        
        # 找切片交集 (忽略后缀名)
        gen_slices = set([os.path.splitext(f)[0] for f in os.listdir(patient_gen_dir) if f.endswith('.npy')])
        clean_slices = set([os.path.splitext(f)[0] for f in os.listdir(patient_clean_dir) if f.endswith('.npz')])
        
        common_slices = sorted(list(gen_slices.intersection(clean_slices)))
        
        for slice_name in common_slices:
            # 路径拼接
            gen_file_path = os.path.join(patient_gen_dir, f"{slice_name}.npy")
            clean_file_path = os.path.join(patient_clean_dir, f"{slice_name}.npz")
            out_file_path = os.path.join(patient_out_dir, f"{slice_name}.npz")
            
            try:
                # 1. 加载生成的预测 T1ce
                pre_t1ce = np.load(gen_file_path)
                
                # 2. 加载真实的四序列和真实 T1ce
                clean_data = np.load(clean_file_path)
                x_data = clean_data['x']  # Shape: (4, 512, 512)
                real_t1ce = clean_data['y'] # Shape: (1, 512, 512)
                
                # 从 x 中拆分出 4 个模态
                t1 = x_data[0]
                t2 = x_data[1]
                flair = x_data[2]
                dwi = x_data[3]
                
                # 3. 统一打包保存 (不包含 Mask，不处理背景)
                np.savez_compressed(
                    out_file_path,
                    t1=t1,
                    t2=t2,
                    flair=flair,
                    dwi=dwi,
                    real_t1ce=real_t1ce,
                    pre_t1ce=pre_t1ce
                )
                
                total_slices_processed += 1
                
            except Exception as e:
                print(f"\n❌ 处理文件 {patient}/{slice_name} 时发生错误: {e}")

    print("="*60)
    print(f"🎉 打包完成！共处理了 {len(common_patients)} 个病人的 {total_slices_processed} 张交集切片。")
    print(f"📁 最终数据已保存在: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()