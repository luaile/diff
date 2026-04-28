#!/bin/bash

# 声明使用国内 HF 镜像源
export HF_ENDPOINT=https://hf-mirror.com

export CUDA_VISIBLE_DEVICES=3,4,5,6
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  --mixed_precision="fp16" \
  train.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --data_root="/data2/dataset/zhoulin/Ag/stage2_ready/" \
  --output_dir="work_dirs/Diff-MME-Stage2_Final" \
  --resume_from_checkpoint="/data2/dataset/zhoulin/Diff-MME-Stage2/work_dirs/Diff-MME-Stage2_Final/checkpoint-epoch-61" \
  --train_batch_size=2 \
  --gradient_accumulation_steps=2 \
  --num_train_epochs=110 \
  --dataloader_num_workers=4 \
  