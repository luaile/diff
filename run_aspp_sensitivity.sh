#!/bin/bash
export CUDA_VISIBLE_DEVICES=3,4
# 核心测试矩阵：三种尺度的空洞率组合
DILATION_LIST=("2,4" "12,24")

DATA_ROOT="/data2/dataset/zhoulin/Ag/stage2_ready/"
# 注意！这里是 Stage 2 的从头训练，或者从 Stage 1 的预热权重开始
RESUME_CKPT="runwayml/stable-diffusion-v1-5" 

echo "🚀 开始 PMFA 多尺度适应性 (ASPP Dilations) 敏感性分析..."

for D in "${DILATION_LIST[@]}"; do
    echo "========================================="
    echo "⏳ 正在训练 ASPP 组合: ${D}"
    
    # 动态命名输出文件夹，比如 work_dirs/Sensitivity_ASPP_6_12
    # 把逗号换成下划线用于文件夹命名
    DIR_SUFFIX=${D/,/_}
    OUT_DIR="work_dirs/Sensitivity_ASPP_${DIR_SUFFIX}"
    
    # 启动 Stage 2 训练
    # 建议这个消融只跑个 50~80 epoch 就足够看出指标差异了，不用跑满 100
    accelerate launch train.py \
        --data_root ${DATA_ROOT} \
        --output_dir ${OUT_DIR} \
        --aspp_dilations ${D} \
        --num_train_epochs 60 \
        --train_batch_size 2 \
        --learning_rate 1e-5
        
    echo "✅ ASPP = ${D} 训练完成！日志在 ${OUT_DIR}"
done

echo "🎉 所有的空间尺度敏感性测试已完成！"