#!/bin/bash
#SBATCH --partition=rtx-batch
#SBATCH --account=shlomo_umass
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --job-name=pboard-3rm160
#SBATCH --output=runs/puzzle_board_3room_probe_160_%j.log

set -eu
cd "${SLURM_SUBMIT_DIR:-/home/apsandhu_umass/projects/escape-rooms}"

IMAGE=/apps/tufts/images/tuftsttsrt_python-gpu:3.13-cuda13.0.sif
PY=(apptainer exec --nv "$IMAGE" env PYTHONDONTWRITEBYTECODE=1
      /opt/miniforge/bin/python -u scripts/train_grpo.py
      --config config/eval_grpo_puzzle_board_3room_probe_160_step5_genfix.yaml)

ADAPTER="${PUZZLE_ADAPTER:-runs/grpo_medium_puzzle_board_20261129/archive_stopped_20261130/adapter_step_5}"
OUT="${PUZZLE_EVAL_OUTPUT:-runs/puzzle_board_3room_probe_160_step5_genfix}"

CUDA_VISIBLE_DEVICES=0 "${PY[@]}" --eval-only --adapter "$ADAPTER" --output "$OUT"