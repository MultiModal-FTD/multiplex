#!/bin/bash
#SBATCH --job-name=MV_SENS_CORE
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"
CODE="$BASE/code/multiplex/3_sensitivity_pipeline"

exec "$PY" "$CODE/33_core_sensitivity_summary.py"
