#!/bin/bash

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
RROOT="$BASE/derivatives/multiplex/sensitivity/atlas416/rwrm_v1"
LOG="$RROOT/logs"

PASS30="$RROOT/PASS_30_RWRM416"

AGG="$CODE/31a_qc_aggregate416.slurm"
STATS="$CODE/31b_group_stats416.slurm"
GRAPH="$CODE/31c_graph_worker416.slurm"

[[ -s "$PASS30" ]] || {
    echo "STOP — Step30 has not passed yet:"
    echo "$PASS30"
    exit 1
}

grep -q '^PASS_ATLAS416_RWRM$' "$PASS30" || {
    echo "STOP — unexpected Step30 marker:"
    cat "$PASS30"
    exit 2
}

echo "PASS — Step30 RWR-M complete."

for F in "$AGG" "$STATS" "$GRAPH"
do
    [[ -s "$F" ]] || {
        echo "STOP — missing Step31 file: $F"
        exit 3
    }
done

EXISTING=$(
    squeue -u "$USER" -h -o "%i %j %T" \
    | grep -E 'MV416_AGG|MV416_STATS|MV416_GRAPH|MV416_FINAL' \
    || true
)

if [[ -n "$EXISTING" ]]; then
    echo "$EXISTING"
    echo "STOP — Step31 jobs already exist."
    exit 4
fi

AGG_JOB=$(
    sbatch \
      --parsable \
      --output="$LOG/31_agg_%j.out" \
      --error="$LOG/31_agg_%j.err" \
      "$AGG"
)

AGG_ID="${AGG_JOB%%;*}"

STATS_JOB=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$AGG_ID" \
      --output="$LOG/31_stats_%j.out" \
      --error="$LOG/31_stats_%j.err" \
      "$STATS"
)

STATS_ID="${STATS_JOB%%;*}"

GRAPH_PILOT_JOB=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$AGG_ID" \
      --array=1,49,99 \
      --output="$LOG/31_graph_pilot_%A_%a.out" \
      --error="$LOG/31_graph_pilot_%A_%a.err" \
      "$GRAPH"
)

GRAPH_PILOT_ID="${GRAPH_PILOT_JOB%%;*}"

cat > "$RROOT/31_stage1_jobs.env" <<EOF
AGG_ID=$AGG_ID
STATS_ID=$STATS_ID
GRAPH_PILOT_ID=$GRAPH_PILOT_ID
EOF

echo
echo "======================================================================"
echo "STEP31 STAGE 1 QUEUED"
echo "======================================================================"
echo "Aggregate    = $AGG_ID"
echo "Node stats   = $STATS_ID"
echo "Graph pilots = $GRAPH_PILOT_ID  [tasks 1,49,99]"
echo

squeue \
  -j "$AGG_ID,$STATS_ID,$GRAPH_PILOT_ID" \
  -o "%.22i %.22j %.10T %.12M %.35R"
