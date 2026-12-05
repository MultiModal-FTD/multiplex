#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MULTIPLEX_BRAINMAPS_CODE="$CODE"
export BRAINMAPS_ROOT="${BRAINMAPS_ROOT:?Set BRAINMAPS_ROOT}"
export PYTHONPATH="$BRAINMAPS_ROOT:${PYTHONPATH:-}"
FINAL="$BASE/derivatives/multiplex/final_science"
BM="$FINAL/brainmaps"
LOG="$BM/logs"

PY="$BASE/code/envs/prevdem/bin/python"
MAIN="$CODE/41_44_final_brainmaps.py"
SLURM="$CODE/41_44_final_brainmaps.slurm"

mkdir -p "$LOG"

[[ -s "$FINAL/phenotype_associations/PASS_09_PHENOTYPE_ASSOCIATIONS" ]] || {
    echo "STOP — Step 9 phenotype marker missing."
    exit 1
}

for F in "$MAIN" "$SLURM"; do
    [[ -s "$F" ]] || {
        echo "STOP — missing $F"
        exit 2
    }
done

"$PY" -m py_compile "$MAIN"
bash -n "$SLURM"

EXISTING=$(
    squeue -u "$USER" -h -o "%i %j %T" \
    | grep -E 'MV_BRAINMAP_FINAL' \
    || true
)

if [[ -n "$EXISTING" ]]; then
    echo "$EXISTING"
    echo "STOP — final BrainMaps job already exists; not duplicating."
    exit 3
fi

STAMP=$(date +%Y%m%d_%H%M%S)
PRESNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_PRE_FINAL_BRAINMAPS"
mkdir -p "$PRESNAP"

cp -p "$MAIN" "$SLURM" "$CODE/45_launch_final_brainmaps.sh" "$PRESNAP/"

find "$PRESNAP" -maxdepth 1 -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$PRESNAP/SHA256_BEFORE_SUBMISSION.txt"

JOB=$(
    sbatch \
      --parsable \
      --output="$LOG/final_brainmaps_%j.out" \
      --error="$LOG/final_brainmaps_%j.err" \
      "$SLURM"
)

JOB_ID="${JOB%%;*}"

cat > "$BM/45_submission.json" <<EOF
{
  "job_id": "$JOB_ID",
  "submitted": "$(date -Is)",
  "pre_submission_snapshot": "$PRESNAP"
}
EOF

echo "======================================================================"
echo "FINAL MULTIPLEX BRAINMAPS CHAIN SUBMITTED"
echo "======================================================================"
echo "JOB=$JOB_ID"
echo "SNAPSHOT=$PRESNAP"
echo
squeue -j "$JOB_ID" -o "%.20i %.24j %.10T %.12M %.40R"

