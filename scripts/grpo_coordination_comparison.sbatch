#!/bin/bash
#SBATCH --partition=rtx-batch
#SBATCH --account=shlomo_umass
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --array=0-1
#SBATCH --job-name=grpo-coordination
#SBATCH --output=runs/grpo_coordination_%A_%a.log

set -eu
summary=()
condition=control
if [[ "$SLURM_ARRAY_TASK_ID" == 1 ]]; then
    summary+=(--structured-summary)
    condition=treatment
fi
exec apptainer exec --nv /apps/tufts/images/tuftsttsrt_python-gpu:3.13-cuda13.0.sif \
    env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 /opt/miniforge/bin/python -u \
    scripts/train_grpo.py --rollout-only --config config/grpo_coordination_comparison.yaml \
    --output "runs/grpo_coordination_${SLURM_ARRAY_JOB_ID}/${condition}" "${summary[@]}"
