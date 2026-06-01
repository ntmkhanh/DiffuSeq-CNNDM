#!/bin/bash

torchrun \
  --nproc_per_node=1 \
  --master_port=12233 \
  train.py \
  --checkpoint_path diffusion_models/cnndm_50k \
  --dataset cnndm \
  --data_dir datasets/CNNDM \
  --vocab bert \
  --use_plm_init no \
  --config_name bert-base-uncased \
  --lr 0.0001 \
  --batch_size 32 \
  --microbatch 8 \
  --diffusion_steps 5000 \
  --noise_schedule sqrt \
  --schedule_sampler lossaware \
  --resume_checkpoint none \
  --seq_len 256 \
  --hidden_t_dim 128 \
  --hidden_dim 128 \
  --seed 102 \
  --learning_steps 50000 \
  --save_interval 5000 \
  --notes cnndm_full
