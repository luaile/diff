#!/bin/bash

# 1. 定义你要测试的扩散步数矩阵
STEPS=(10 20 50 100 200)

# 2. 填写你的实际路径 (请替换为你自己的真实路径)
DATA_ROOT="/path/to/your/data_root"       # 你的验证集数据路径
CHECKPOINT_PATH="/path/to/your/checkpoint" # 你当前跑出来的最佳 stage2 模型权重

# 3. 结果保存的根目录
BASE_OUT_DIR="sensitivity_results_T"

echo "🚀 开始扩散采样步数 (T) 敏感性分析实验..."

# 4. 自动化遍历跑实验
for T in "${STEPS[@]}"; do
    echo "=========================================================="
    echo "⏳ 正在测试步数: T=${T}"
    
    # 为当前步数创建一个专属输出文件夹
    CURRENT_OUT_DIR="${BASE_OUT_DIR}/steps_${T}"
    
    # 记录开始时间
    START_TIME=$(date +%s)
    
    # 🌟 调用你刚才发给我的 inference.py
    # 注意：我们使用 split="val" 只跑验证集，加快速度！
    accelerate launch inference.py \
        --data_root ${DATA_ROOT} \
        --checkpoint_path ${CHECKPOINT_PATH} \
        --split "val" \
        --batch_size 16 \
        --num_inference_steps ${T} \
        --output_dir ${CURRENT_OUT_DIR}
        
    # 记录结束时间并计算耗时
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    
    echo "✅ T=${T} 测试完成! 结果保存在: ${CURRENT_OUT_DIR}"
    echo "⏱️  该配置下验证集推理总耗时: ${DURATION} 秒"
    echo "=========================================================="
done

echo "🎉 所有步数敏感性推理已全部完成！"