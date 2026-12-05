#!/bin/bash

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$BASE/code/multiplex/3_sensitivity_pipeline"

ATLASROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
RROOT="$ATLASROOT/rwrm_v1"
LOG="$RROOT/logs"

PRIMARY_SNAP="$BASE/code/multiplex/run_snapshots/20261126_202221_MULTIPLEX_STEPS1_6_ZERODEGREEFIX"

WORKER="$CODE/30_rwrm416_worker.py"
SLURM="$CODE/30_rwrm416_worker.slurm"
QC="$CODE/30_rwrm416_qc.py"
QC_SLURM="$CODE/30_rwrm416_qc.slurm"

MAN="$RROOT/00_four_layer_manifest.tsv"
CONFIG="$RROOT/00_multiplex_config.json"

STEP29_REPORT="$ATLASROOT/29_atlas416_freeze_report.json"
STEP29_AUDIT="$ATLASROOT/29_zero_degree416_audit.tsv"

mkdir -p "$LOG"

echo "======================================================================"
echo "1. VERIFY READY-TO-SUBMIT STEP30 FILES"
echo "======================================================================"

for F in \
    "$WORKER" \
    "$SLURM" \
    "$QC" \
    "$QC_SLURM" \
    "$MAN" \
    "$CONFIG" \
    "$STEP29_REPORT" \
    "$STEP29_AUDIT"
do
    [[ -s "$F" ]] || {
        echo "STOP — missing: $F"
        exit 1
    }
    echo "PRESENT: $F"
done


echo
echo "======================================================================"
echo "2. VERIFY NO EXISTING STEP30 JOBS"
echo "======================================================================"

EXISTING=$(
    squeue -u "$USER" -h -o "%i %j %T" \
    | grep -E 'MV416_RWRM|MV416_RWRM_QC' \
    || true
)

if [[ -n "$EXISTING" ]]; then
    echo "$EXISTING"
    echo "STOP — Step30 jobs already exist; not submitting duplicates."
    exit 2
fi

echo "PASS — no existing Step30 jobs."


echo
echo "======================================================================"
echo "3. RECONFIRM PILOTS"
echo "======================================================================"

PILOTS=$(
    /network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
    - "$STEP29_AUDIT" <<'PYEOF'
import pandas as pd
import sys

a = pd.read_csv(
    sys.argv[1],
    sep="\t",
)

affected = a[
    a["n_zero_degree"] > 0
].copy()

ids = {1}

if len(affected):
    worst = (
        affected
        .sort_values(
            ["n_zero_degree", "task_id"],
            ascending=[False, True],
        )
        .iloc[0]
    )
    ids.add(int(worst["task_id"]))

smri = affected[
    affected["layer"]
    == "smri_morphometric_similarity"
]

if len(smri):
    ids.add(
        int(
            smri.iloc[0]["task_id"]
        )
    )

print(
    ",".join(
        map(str, sorted(ids))
    )
)
PYEOF
)

echo "PILOT TASKS = $PILOTS"

[[ "$PILOTS" == "1,49,99" ]] || {
    echo "STOP — pilot selection changed unexpectedly."
    exit 3
}


echo
echo "======================================================================"
echo "4. CREATE COLLISION-FREE IMMUTABLE SNAPSHOT"
echo "======================================================================"

STAMP=$(date +%Y%m%d_%H%M%S)
SNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_ATLAS416_RWRM_V1"

mkdir -p "$SNAP"

# Frozen primary reference files — renamed explicitly.
cp -p \
    "$PRIMARY_SNAP/21_rwrm_multiverse_worker.py" \
    "$SNAP/PRIMARY_21_rwrm_multiverse_worker.py"

cp -p \
    "$PRIMARY_SNAP/21_rwrm_multiverse.slurm" \
    "$SNAP/PRIMARY_21_rwrm_multiverse.slurm"

cp -p \
    "$PRIMARY_SNAP/00_multiplex_config.json" \
    "$SNAP/PRIMARY_00_multiplex_config.json"

cp -p \
    "$PRIMARY_SNAP/00_four_layer_manifest.tsv" \
    "$SNAP/PRIMARY_00_four_layer_manifest.tsv"

# Atlas416 Step30 files.
cp -p \
    "$WORKER" \
    "$SLURM" \
    "$QC" \
    "$QC_SLURM" \
    "$MAN" \
    "$CONFIG" \
    "$STEP29_REPORT" \
    "$STEP29_AUDIT" \
    "$SNAP/"

find "$SNAP" \
    -maxdepth 1 \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$SNAP/SHA256SUMS_BEFORE_SUBMISSION.txt"

echo "SNAPSHOT = $SNAP"
echo "PASS — collision-free snapshot complete."


echo
echo "======================================================================"
echo "5. SUBMIT PILOT -> FULL 224 -> QC"
echo "======================================================================"

PILOT=$(
    sbatch \
      --parsable \
      --array="$PILOTS" \
      --output="$LOG/pilot_%A_%a.out" \
      --error="$LOG/pilot_%A_%a.err" \
      "$SLURM"
)

PILOT_ID="${PILOT%%;*}"


FULL=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$PILOT_ID" \
      --array=1-224%16 \
      --output="$LOG/rwrm_%A_%a.out" \
      --error="$LOG/rwrm_%A_%a.err" \
      "$SLURM"
)

FULL_ID="${FULL%%;*}"


QCJOB=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$FULL_ID" \
      --output="$LOG/qc_%j.out" \
      --error="$LOG/qc_%j.err" \
      "$QC_SLURM"
)

QC_ID="${QCJOB%%;*}"


cat > "$SNAP/RUN_INFO.txt" <<EOF
pipeline=PREVDEMALS_ATLAS416_RWRM_V1
created=$(date -Is)

paired_primary_cohort=224
atlas_nodes=416

source_primary_snapshot=$PRIMARY_SNAP

restart_probability=0.7
interlayer_delta=0.5
restart_seed_prior=0.25,0.25,0.25,0.25

embedding_dimension=32
embedding_top_neighbors=20
embedding_negative_samples=3
embedding_learning_rate=0.01
embedding_positive_updates=500000

pilot_tasks=$PILOTS

pilot_job=$PILOT_ID
full_job=$FULL_ID
qc_job=$QC_ID
EOF


echo
echo "======================================================================"
echo "ATLAS416 RWR-M CHAIN QUEUED"
echo "======================================================================"

echo "Pilot    = $PILOT_ID"
echo "Full 224 = $FULL_ID"
echo "QC       = $QC_ID"
echo "Snapshot = $SNAP"

echo

squeue \
  -j "$PILOT_ID,$FULL_ID,$QC_ID" \
  -o "%.22i %.22j %.10T %.12M %.35R"
