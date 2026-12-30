#!/usr/bin/env bash
#SBATCH --job-name=dots2-main
#SBATCH --partition=gpu
#SBATCH --gres=gpushare:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=outputs/main-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
run_dir="${1:-outputs/runs/libero_independent_v1}"
train_args=(--config configs/libero_independent_regions.yaml --out "$run_dir")
if [[ -f "$run_dir/last.pt" ]]; then
    train_args+=(--resume "$run_dir/last.pt")
fi
exec .venv/bin/python scripts/train.py "${train_args[@]}"
