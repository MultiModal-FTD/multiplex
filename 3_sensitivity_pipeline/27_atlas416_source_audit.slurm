#!/bin/bash
#SBATCH --job-name=MV_ATLAS416
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"
CODE="$BASE/code/multiplex/3_sensitivity_pipeline"

exec "$PY" \
  "$CODE/27_atlas416_source_audit.py"
