#!/usr/bin/env bash
#SBATCH --job-name=dots2-final-audit
#SBATCH --partition=gpu
#SBATCH --gres=gpushare:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=outputs/final-audit-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
exec .venv/bin/python scripts/audit_completed_run.py "$@"
