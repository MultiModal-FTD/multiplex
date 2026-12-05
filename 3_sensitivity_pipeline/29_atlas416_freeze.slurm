#!/bin/bash
#SBATCH --job-name=MV416_FREEZE
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"
CODE="$BASE/code/multiplex/3_sensitivity_pipeline"

"$PY" \
  "$CODE/29_atlas416_freeze.py"
