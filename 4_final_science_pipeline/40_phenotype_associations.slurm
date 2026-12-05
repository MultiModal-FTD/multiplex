#!/bin/bash
#SBATCH --job-name=MV_PHENO
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01

"$BASE/code/envs/prevdem/bin/python" \
  "$BASE/code/multiplex/4_final_science_pipeline/40_phenotype_associations.py"
