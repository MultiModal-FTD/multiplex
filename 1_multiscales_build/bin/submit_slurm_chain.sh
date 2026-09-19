#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-config/config.yaml}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
STAGES=(
  00_validate 01_atlas 02_neuromaps_inventory 03_neuromaps_parcellated
  04_normative_features 05_normative_layers 06_patient_inventory 07_patient_layers
  08_layer_qc 09_multiplex 10_embeddings 11_vulnerability 12_stacking
  13_resilience 14_ablation_nulls 15_final
)
DEP=""
for s in "${STAGES[@]}"; do
  if [[ -z "$DEP" ]]; then
    OUT=$(sbatch --parsable --export=ALL,STAGE="$s",CONFIG="$CONFIG" slurm/stage.slurm)
  else
    OUT=$(sbatch --parsable --dependency=afterok:"$DEP" --export=ALL,STAGE="$s",CONFIG="$CONFIG" slurm/stage.slurm)
  fi
  DEP=${OUT%%;*}
  echo "$s -> $DEP"
done
