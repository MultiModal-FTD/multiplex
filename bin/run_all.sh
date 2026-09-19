#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-config/config.yaml}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
STAGES=(
  00_validate
  01_atlas
  02_neuromaps_inventory
  03_neuromaps_parcellated
  04_normative_features
  05_normative_layers
  06_patient_inventory
  07_patient_layers
  08_layer_qc
  09_multiplex
  10_embeddings
  11_vulnerability
  12_stacking
  13_resilience
  14_ablation_nulls
  15_final
)
for s in "${STAGES[@]}"; do
  echo "===== $s ====="
  python -m multiplex_pipeline.cli "$s" --config "$CONFIG"
done
