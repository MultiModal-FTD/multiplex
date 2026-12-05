#!/bin/bash
#SBATCH --job-name=MV_QC
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"
CODE="$BASE/code/multiplex/2_multiplex_pipeline"

exec "$PY" \
  "$CODE/22_qc_aggregate.py"
