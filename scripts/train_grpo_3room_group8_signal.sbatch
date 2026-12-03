#!/bin/bash
#SBATCH --partition=rtx-batch
#SBATCH --account=shlomo_umass
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=grpo3g8
#SBATCH --output=runs/grpo_3room_group8_signal_%j.log

set -eu
cd "${SLURM_SUBMIT_DIR:-/home/apsandhu_umass/projects/escape-rooms}"

IMAGE=/apps/tufts/images/tuftsttsrt_python-gpu:3.13-cuda13.0.sif
RUN_PY=(apptainer exec --nv "$IMAGE" /opt/miniforge/bin/python -u)
echo "source tree (submit host, read at job start):" >&2
"${RUN_PY[@]}" -c "from motiverooms.experiment import revision; import json; print(json.dumps(revision(), indent=2))"
PY=(apptainer exec --nv "$IMAGE" env PYTHONDONTWRITEBYTECODE=1
      /opt/miniforge/bin/python -u scripts/train_grpo.py
      --config config/train_grpo_3room_group8_signal_160_genfix.yaml)

OUT="${GRPO_OUTPUT:-runs/grpo_3room_group8_signal_160_genfix_r3}"

CUDA_VISIBLE_DEVICES=0 "${PY[@]}" --output "$OUT"