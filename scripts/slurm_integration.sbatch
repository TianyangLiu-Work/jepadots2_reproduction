#!/usr/bin/env bash
#SBATCH --job-name=dots2-integration
#SBATCH --partition=gpu
#SBATCH --gres=gpushare:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/integration-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/train.py --config configs/integration_check.yaml --out outputs/runs/integration_regions --steps 2
.venv/bin/python scripts/train.py --config configs/integration_check.yaml --out outputs/runs/integration_regions --resume outputs/runs/integration_regions/last.pt
