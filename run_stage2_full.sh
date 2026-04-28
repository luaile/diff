#!/bin/bash

# =========================================================
# Diff-MME Stage 2 满血训练脚本 (4x RTX 4090 High Performance)
# =========================================================

# 1. 显卡设置
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 2. 必须保留的环境变量 (这是 4090 硬件的底线，无关速度，只关乎生死)
export NCCL_P2P_DISABLE=1   
export NCCL_IB_DISABLE=1    

# 3. 路径配置
DATA_ROOT="/data2/dataset/zhoulin/Ag/processed_npy/"
PRIOR_ROOT="/data2/dataset/zhoulin/Ag/stage1_priors/"
MODEL_NAME="runwayml/stable-diffusion-v1-5"
OUTPUT_DIR="work_dirs/Diff-MME-Stage2_Fast"
LOG_FILE="stage2_fast_log.txt"

echo "🚀 [满血模式] 开始训练 Diff-MME Stage 2..."
echo "配置: 4 GPU | FP16 | Batch Size=4 | Workers=4"

# 4. 启动训练
# 恢复了 fp16 和 batch_size=4
nohup accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  --mixed_precision="fp16" \
  train.py \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --data_root="$DATA_ROOT" \
  --prior_root="$PRIOR_ROOT" \
  --output_dir="$OUTPUT_DIR" \
  --train_batch_size=4 \
  --gradient_accumulation_steps=1 \
  --learning_rate=5e-5 \
  --num_train_epochs=50 \
  --save_interval=1000 \
  --log_interval=50 \
  --dataloader_num_workers=4 \
  > "$LOG_FILE" 2>&1 &

PID=$!
echo "✅ 训练已在后台启动! PID: $PID"
echo "查看日志: tail -f $LOG_FILE"