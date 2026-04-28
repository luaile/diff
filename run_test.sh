#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  --mixed_precision="fp16" \
  test_generalization.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --data_root="/data2/dataset/zhoulin/Ag/stage2_brat_ready/" \
  --output_dir="work_dirs/Generalization_Results" \
  --resume_from_checkpoint="/data2/dataset/zhoulin/Diff-MME-Stage2/work_dirs00/Diff-MME-Stage3_Finetune/finetune-epoch-34" \
  --test_batch_size=4 \
  --dataloader_num_workers=4