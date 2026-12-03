#!/bin/bash
#SBATCH --partition=rtx-batch
#SBATCH --account=shlomo_umass
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=grpo-medium
#SBATCH --output=runs/grpo_medium_4room_writing_%j.log

set -eu
cd "${SLURM_SUBMIT_DIR}"

IMAGE=/apps/tufts/images/tuftsttsrt_python-gpu:3.13-cuda13.0.sif
PY=(apptainer exec --nv "$IMAGE" env PYTHONDONTWRITEBYTECODE=1
      /opt/miniforge/bin/python -u scripts/train_grpo.py
      --config config/train_grpo_medium.yaml)

CUDA_VISIBLE_DEVICES=0 "${PY[@]}" --preflight

CUDA_VISIBLE_DEVICES=0 "${PY[@]}" \
  --steps 10 \
  --group-size 8 \
  --output runs/grpo_medium_4room_writing_20261127