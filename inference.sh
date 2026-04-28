export CUDA_VISIBLE_DEVICES=0,1
export HF_HUB_OFFLINE=1

accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  run_inference.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --data_root="/data2/dataset/zhoulin/Ag/stage2_ready/" \
  --checkpoint_path="/data2/dataset/zhoulin/Diff-MME-Stage2/work_dirs00/Diff-MME-Stage3_Finetune/finetune-epoch-24" \
  --output_dir="/data2/dataset/zhoulin/downstream_tasks/generated_t1ce_val" \
  --batch_size=8