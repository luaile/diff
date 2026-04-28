#!/bin/bash
# 只保留一张显卡即可完成少样本微调
export CUDA_VISIBLE_DEVICES=7

# 直接用 python 启动，或者用 accelerate launch --num_processes=1
accelerate launch \
  --num_processes=1 \
  --mixed_precision="fp16" \
  few_shot_domain_adaptation.py \
  --data_root="/data2/dataset/zhoulin/Ag/stage2_brat_ready/" \
  --output_dir="work_dirs/FewShot_Domain_Adaptation" \
  --resume_from_checkpoint="/data2/dataset/zhoulin/Diff-MME-Stage2/work_dirs00/Diff-MME-Stage3_Finetune/finetune-epoch-34" \
  --train_batch_size=2 \
  --num_train_epochs=20 \
  --num_shot=50 \
  --num_val=50