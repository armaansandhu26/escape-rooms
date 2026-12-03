#!/bin/bash
# Continuation: resume r2 checkpoint and finish GRPO steps 2–5 (total target --steps 5).
# Submit with: sbatch --dependency=afterok:<r2_job_id> scripts/train_grpo_3room_group8_continue_after_r2.sbatch
#SBATCH --partition=rtx-batch
#SBATCH --account=shlomo_umass
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=grpo3g8c
#SBATCH --output=runs/grpo_3room_group8_signal_continue_%j.log

set -eu
cd "${SLURM_SUBMIT_DIR:-/home/apsandhu_umass/projects/escape-rooms}"

PREV_OUT="${GRPO_PREV_OUTPUT:-runs/grpo_3room_group8_signal_160_genfix_r3}"
OUT="${GRPO_OUTPUT:-runs/grpo_3room_group8_signal_160_genfix_train5}"
CKPT="${PREV_OUT}/checkpoint_step_1.pt"

if [[ ! -f "$CKPT" ]]; then
  echo "Missing checkpoint after r2: $CKPT (r2 may have rejected before save)." >&2
  exit 1
fi

IMAGE=/apps/tufts/images/tuftsttsrt_python-gpu:3.13-cuda13.0.sif
PY=(apptainer exec --nv "$IMAGE" env PYTHONDONTWRITEBYTECODE=1
      /opt/miniforge/bin/python -u scripts/train_grpo.py
      --config config/train_grpo_3room_group8_signal_160_genfix.yaml)

CUDA_VISIBLE_DEVICES=0 "${PY[@]}" \
  --resume "$CKPT" \
  --steps 5 \
  --output "$OUT"