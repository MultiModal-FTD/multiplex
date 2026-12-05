#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01

PY="$BASE/code/envs/prevdem/bin/python"
CODE="$BASE/code/multiplex/1_monoplex_pipeline"

MAN="$BASE/derivatives/monoplex/manifest/04_pet_mni2009_v4_1_tasks.tsv"

MANIFEST_PY="$CODE/04_pet_mni2009_v4_1_manifest.py"
BRIDGE="$CODE/04_pet_bridge_mni2009_v4_1.slurm"
WORKER="$CODE/04_pet_extract_mni2009_v4_1.slurm"
HUANG="$CODE/04_pet_huang_mni2009_v4_1.slurm"

LOG="$BASE/derivatives/monoplex/logs/pet_mni2009_v4_1"

mkdir -p "$LOG"

"$PY" "$MANIFEST_PY"

PILOTS=$(
    "$PY" - "$MAN" <<'PILOT_EOF'
import pandas as pd
import sys

d = pd.read_csv(
    sys.argv[1],
    sep="\t",
)

targets = [
    (
        "sub-0010039RA",
        "ses-M000",
    ),
    (
        "sub-0010056DR",
        "ses-M000",
    ),
]

ids = []

for sub, ses in targets:

    hit = d.index[
        (d["subject"] == sub)
        & (d["session"] == ses)
    ].tolist()

    if len(hit) != 1:
        raise RuntimeError(
            f"{sub}/{ses}: "
            f"manifest hits={hit}"
        )

    ids.append(
        str(hit[0] + 1)
    )

print(
    ",".join(ids)
)
PILOT_EOF
)

N=$(
    "$PY" - "$MAN" <<'COUNT_EOF'
import pandas as pd
import sys

print(
    len(
        pd.read_csv(
            sys.argv[1],
            sep="\t",
        )
    )
)
COUNT_EOF
)

STAMP=$(date +%Y%m%d_%H%M%S)

SNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_PET_V4_1"

mkdir -p "$SNAP"

cp -p \
    "$0" \
    "$MANIFEST_PY" \
    "$BRIDGE" \
    "$WORKER" \
    "$HUANG" \
    "$MAN" \
    "$SNAP/"

find "$SNAP" \
    -maxdepth 1 \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$SNAP/SHA256SUMS_BEFORE_SUBMISSION.txt"


BJ=$(
    sbatch \
      --parsable \
      --output="$LOG/bridge_%j.out" \
      --error="$LOG/bridge_%j.err" \
      "$BRIDGE"
)

BRIDGE_ID="${BJ%%;*}"


PJ=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$BRIDGE_ID" \
      --array="$PILOTS" \
      --output="$LOG/pilot_%A_%a.out" \
      --error="$LOG/pilot_%A_%a.err" \
      "$WORKER"
)

PILOT_ID="${PJ%%;*}"


FJ=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$PILOT_ID" \
      --array=1-"$N"%20 \
      --output="$LOG/pet_%A_%a.out" \
      --error="$LOG/pet_%A_%a.err" \
      "$WORKER"
)

FULL_ID="${FJ%%;*}"


HJ=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$FULL_ID" \
      --output="$LOG/huang_%j.out" \
      --error="$LOG/huang_%j.err" \
      "$HUANG"
)

HUANG_ID="${HJ%%;*}"


cat > "$SNAP/RUN_INFO.txt" <<INFO_EOF
pipeline=PET_MNI2009_V4_1
created=$(date -Is)
host=$(hostname)
user=$USER
reference_segmentation=FreeSurfer_aseg
reference_labels=7,8,46,47
pet_tasks=$N
pilot_tasks=$PILOTS
bridge_job=$BRIDGE_ID
pilot_job=$PILOT_ID
full_array=$FULL_ID
huang_job=$HUANG_ID
INFO_EOF


echo
echo "============================================================"
echo "PET V4.1 SUBMITTED"
echo "============================================================"
echo "SNAPSHOT    = $SNAP"
echo "BRIDGE_JOB  = $BRIDGE_ID"
echo "PILOT_JOB   = $PILOT_ID"
echo "FULL_ARRAY  = $FULL_ID"
echo "HUANG_JOB   = $HUANG_ID"
echo "PILOT_TASKS = $PILOTS"
echo "PET_TASKS   = $N"
echo

squeue \
  -j "$BRIDGE_ID,$PILOT_ID,$FULL_ID,$HUANG_ID" \
  -o "%.20i %.22j %.10T %.12M %.35R"

