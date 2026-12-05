#!/bin/bash
#SBATCH --job-name=MV_BRAINMAP_FINAL
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=08:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="${MULTIPLEX_BRAINMAPS_CODE:?Set MULTIPLEX_BRAINMAPS_CODE}"
SHARED="${BRAINMAPS_ROOT:?Set BRAINMAPS_ROOT}"
PY="$BASE/code/envs/prevdem/bin/python"
SITE="$BASE/code/envs/brainmaps_neuromaps005_site"

source /etc/profile 2>/dev/null || true
module load connectome-workbench/2.0.1 2>/dev/null || true

export LD_LIBRARY_PATH=/network/iss/apps/software/scit/spack_installs/linux-rocky8-broadwell/gcc-8.5.0/mesa-25.0.5-ztemf4tvicsdkf7ado7iumqahmsqu27d/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$SHARED:$SITE:$CODE:${PYTHONPATH:-}"

echo "HOST=$(hostname)"
echo "DATE=$(date -Is)"
echo "PY=$PY"
echo "WB=$(command -v wb_command || true)"

"$PY" "$CODE/41_44_final_brainmaps.py"

