#!/usr/bin/env bash
#SBATCH --job-name=mx_%x
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail
: "${STAGE:?STAGE environment variable required}"
CONFIG=${CONFIG:-config/config.yaml}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
mkdir -p logs

# Adapt module/conda lines to the cluster if needed.
if command -v module >/dev/null 2>&1; then
  module load Anaconda3/2024.02-1 || true
fi
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate multiplex
fi
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

python -m multiplex_pipeline.cli "$STAGE" --config "$CONFIG"
