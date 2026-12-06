#!/bin/bash
# Local training on GPUS (one torchrun process per GPU), foreground (run it in tmux). Same command again resumes from
# <out>/last.pt. Defaults: 16 videos per GPU (fits an 80 GB H100), NorMuon, first-frame conditioning.
#   GPUS=3,5 bash gridgrasp/train.sh --out /project/sds-rise/ethan/Finetune/gridgrasp/ti2v_normuon
GPUS=${GPUS:-3,5}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
cd /project/sds-rise/ethan/world_model
CUDA_VISIBLE_DEVICES=$GPUS /project/sds-rise/ethan/miniforge3/envs/world/bin/torchrun \
    --standalone --nproc_per_node "$(echo "$GPUS" | tr ',' '\n' | wc -l)" gridgrasp/train.py "$@"
