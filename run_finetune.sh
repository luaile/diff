#!/bin/bash

# 声明使用国内 HF 镜像源
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=3,4,5,6
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 🔴 这里一定要填你 Stage 1 训练出来的最好模型的路径！
BEST_CKPT="/data2/dataset/zhoulin/Diff-MME-Stage2/work_dirs/Diff-MME-Stage2_Final/checkpoint-epoch-100"

accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  --mixed_precision="fp16" \
  finetune.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --data_root="/data2/dataset/zhoulin/Ag/stage2_ready/" \
  --output_dir="work_dirs/Diff-MME-Stage3_Finetune" \
  --resume_from_checkpoint="$BEST_CKPT" \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --num_train_epochs=100 \
  --dataloader_num_workers=4 \
  > control_add.log 2>&1