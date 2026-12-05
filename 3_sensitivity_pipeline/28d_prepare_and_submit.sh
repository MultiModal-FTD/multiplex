#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
LOG="$ROOT/logs/pet"

MAN="$BASE/derivatives/monoplex/manifest/05_pet_tasks.tsv"

WORKER="$CODE/28d_pet416_extract.slurm"
NETWORK="$CODE/28d_pet416_huang.slurm"
QC="$CODE/28d_pet416_qc.slurm"

mkdir -p \
    "$CODE" \
    "$LOG" \
    "$ROOT/preprocessed" \
    "$ROOT/pet"


echo "======================================================================"
echo "1. FIND ORIGINAL PET LAUNCHER BY CONTENT"
echo "======================================================================"

LAUNCHER=$(
"$PY" - "$BASE" "$HOME" <<'PYEOF'
from pathlib import Path
import sys

base = Path(sys.argv[1])
home = Path(sys.argv[2])

roots = [
    base / "code",
    home,
]

hits = []

for root in roots:

    if not root.exists():
        continue

    for p in root.rglob("*"):

        if not p.is_file():
            continue

        if p.suffix.lower() not in {
            ".sh",
            ".slurm",
        }:
            continue

        try:
            if p.stat().st_size > 2_000_000:
                continue

            s = p.read_text(
                errors="replace"
            )

        except Exception:
            continue

        required = [
            "PET whole-cerebellum SUVR + 116 regional values",
            "Session-specific HC Huang 2020",
            'cat > "$WORKER"',
            'cat > "$NETWORK"',
            "PASS_RAW_PET",
            "Huang et al. 2020",
        ]

        if all(x in s for x in required):
            hits.append(p)


if not hits:
    raise RuntimeError(
        "Could not locate original PET monoplex launcher."
    )


def priority(p):

    name = p.name.lower()

    if name == "launch_pet_monoplex.sh":
        return 0

    if "pet_monoplex" in name:
        return 1

    return 2


hits = sorted(
    set(hits),
    key=lambda p: (
        priority(p),
        len(str(p)),
        str(p),
    ),
)


print(
    hits[0]
)

PYEOF
)

echo
echo "SOURCE LAUNCHER:"
echo "$LAUNCHER"

[[ -s "$LAUNCHER" ]]


echo
echo "======================================================================"
echo "2. EXTRACT EMBEDDED PRIMARY WORKER + HUANG BUILDER"
echo "======================================================================"

"$PY" - \
"$LAUNCHER" \
"$WORKER" \
"$NETWORK" <<'PYEOF'

from pathlib import Path
import sys

launcher = Path(
    sys.argv[1]
)

worker_out = Path(
    sys.argv[2]
)

network_out = Path(
    sys.argv[3]
)

s = launcher.read_text()


def extract_heredoc(
    text,
    marker,
    start_at=0,
):

    i = text.index(
        marker,
        start_at,
    )

    i += len(marker)

    j = text.index(
        "\nSLURM\n",
        i,
    )

    return (
        text[i:j]
        + "\n",
        j + len("\nSLURM\n"),
    )


worker_marker = (
    "cat > \"$WORKER\" <<'SLURM'\n"
)

network_marker = (
    "cat > \"$NETWORK\" <<'SLURM'\n"
)


worker, pos = extract_heredoc(
    s,
    worker_marker,
)

network, _ = extract_heredoc(
    s,
    network_marker,
    pos,
)


if "PASS_RAW_PET" not in worker:
    raise RuntimeError(
        "Extracted worker is not primary PET worker."
    )

if "Huang et al. 2020" not in network:
    raise RuntimeError(
        "Extracted network script is not Huang builder."
    )


# ============================================================
# PATCH RAW PET WORKER
# ============================================================

worker = worker.replace(
    "#SBATCH --job-name=PET116",
    "#SBATCH --job-name=PET416",
)

worker = worker.replace(
    'PRE="$BASE/derivatives/preprocessed"',
    'PRE="$BASE/derivatives/multiplex/sensitivity/atlas416/preprocessed"',
)

worker = worker.replace(
    "atlas_schaefer100-17N_TianS1-16_merged",
    "atlas_schaefer400-17N_TianS1-16_merged",
)

worker = worker.replace(
    "atlas116",
    "atlas416",
)

worker = worker.replace(
    "range(1,117)",
    "range(1,417)",
)

worker = worker.replace(
    "range(1, 117)",
    "range(1, 417)",
)

# Remaining literal 116 values in this extracted worker are
# node-resolution contracts.
worker = worker.replace(
    "116",
    "416",
)


# Atlas-independent PET normalization must reproduce primary.
worker += r'''

echo
echo "======================================================================"
echo "PRIMARY PET NORMALIZATION REPRODUCTION"
echo "======================================================================"

PRIMARY_REF="$BASE/derivatives/preprocessed/$SUB/$SES/monoplex/pet/reference_region.tsv"

[[ -s "$PRIMARY_REF" ]] || {
    echo "STOP — missing primary PET reference: $PRIMARY_REF" >&2
    exit 90
}

"$PY" - \
    "$PRIMARY_REF" \
    "$OUT/reference_region.tsv" \
    "$SUB" \
    "$SES" <<'PY_CHECK_EOF'

from pathlib import Path
import pandas as pd
import sys

primary = Path(sys.argv[1])
new = Path(sys.argv[2])
sub = sys.argv[3]
ses = sys.argv[4]

a = pd.read_csv(
    primary,
    sep="\t",
)

b = pd.read_csv(
    new,
    sep="\t",
)

x = float(
    a.loc[
        0,
        "whole_cerebellum_mean",
    ]
)

y = float(
    b.loc[
        0,
        "whole_cerebellum_mean",
    ]
)

err = abs(
    x - y
)

print(
    "primary reference =",
    x,
)

print(
    "PET416 reference  =",
    y,
)

print(
    "absolute error    =",
    err,
)

if err > 1e-8:
    raise RuntimeError(
        f"{sub}/{ses}: whole-cerebellum "
        f"reproduction error={err}"
    )

print(
    "PASS — normalization reproduced."
)

PY_CHECK_EOF
'''


# ============================================================
# PATCH HUANG BUILDER
# ============================================================

network = network.replace(
    "#SBATCH --job-name=PETHUANG",
    "#SBATCH --job-name=PETHUANG416",
)

network = network.replace(
    'PRE="$BASE/derivatives/preprocessed"',
    'PRE="$BASE/derivatives/multiplex/sensitivity/atlas416/preprocessed"',
)

network = network.replace(
    'GROUPROOT="$BASE/derivatives/monoplex/pet"',
    'GROUPROOT="$BASE/derivatives/multiplex/sensitivity/atlas416/pet"',
)

network = network.replace(
    "atlas_schaefer100-17N_TianS1-16_merged",
    "atlas_schaefer400-17N_TianS1-16_merged",
)

network = network.replace(
    "atlas116",
    "atlas416",
)

network = network.replace(
    "range(1,117)",
    "range(1,417)",
)

network = network.replace(
    "range(1, 117)",
    "range(1, 417)",
)

network = network.replace(
    "116",
    "416",
)


# ============================================================
# HARD GUARDS
# ============================================================

for name, text in [
    (
        "worker",
        worker,
    ),
    (
        "network",
        network,
    ),
]:

    bad = [
        "atlas_schaefer100",
        "atlas116",
        "(116,116)",
        "(116, 116)",
        "range(1,117)",
        "range(1, 117)",
        "nodes=116",
    ]

    remains = [
        x
        for x in bad
        if x in text
    ]

    if remains:
        raise RuntimeError(
            f"{name}: unpatched 116-node tokens: "
            f"{remains}"
        )


# HC reference numbers MUST remain unchanged.
for required in [
    '"ses-M000": 33',
    '"ses-M016": 31',
    '"ses-M032": 28',
]:

    if required not in network:
        raise RuntimeError(
            "HC reference contract changed: "
            + required
        )


worker_out.write_text(
    worker
)

network_out.write_text(
    network
)


print(
    "CREATED:",
    worker_out,
)

print(
    "CREATED:",
    network_out,
)

PYEOF


echo
echo "======================================================================"
echo "3. VERIFY FILES"
echo "======================================================================"

ls -lh \
    "$WORKER" \
    "$NETWORK" \
    "$QC"


echo
echo "===== ATLAS CONTRACT ====="

grep -nE \
'atlas_schaefer400|atlas416|416 nodes|nodes=416|range\(1,417\)' \
"$WORKER" \
"$NETWORK" \
| head -40


echo
echo "===== HC REFERENCE CONTRACT ====="

grep -nE \
'ses-M000.*33|ses-M016.*31|ses-M032.*28' \
"$NETWORK"


echo
echo "======================================================================"
echo "4. STATIC CHECK"
echo "======================================================================"

bash -n \
    "$WORKER" \
    "$NETWORK" \
    "$QC"

echo "PASS — PET416 scripts valid."


echo
echo "======================================================================"
echo "5. MARK PREVIOUS EMPTY SNAPSHOT AS FAILED ATTEMPT"
echo "======================================================================"

BADSNAP="$BASE/code/multiplex/run_snapshots/20261129_004746_ATLAS416_PET"

if [[ -d "$BADSNAP" ]]; then

    cat > "$BADSNAP/FAILED_ATTEMPT.txt" <<'EOF'
This snapshot does NOT represent a submitted PET416 run.

Reason:
The primary worker and Huang source paths were empty.
28d_pet416_extract.slurm and 28d_pet416_huang.slurm were therefore
not created, and no Pilot / Full / Huang / QC jobs were submitted.

Superseded by the corrected PET416 submission generated from the
original PET monoplex launcher by content extraction.
EOF

    echo "Marked:"
    echo "$BADSNAP"

fi


echo
echo "======================================================================"
echo "6. DETERMINE PILOT TASKS"
echo "======================================================================"

PILOT_TASKS=$(
"$PY" - "$MAN" <<'PYEOF'

import pandas as pd
import sys

d = pd.read_csv(
    sys.argv[1],
    sep="\t",
)

ids = {
    1,
    len(d),
}

targets = {
    (
        "sub-0010039RA",
        "ses-M000",
    ),
    (
        "sub-0010056DR",
        "ses-M000",
    ),
}

for i, r in d.reset_index(
    drop=True
).iterrows():

    key = (
        str(
            r["subject"]
        ),
        str(
            r["session"]
        ),
    )

    if key in targets:

        ids.add(
            i + 1
        )

print(
    ",".join(
        str(x)
        for x in sorted(ids)
    )
)

PYEOF
)

echo "PILOT TASKS = $PILOT_TASKS"


echo
echo "======================================================================"
echo "7. IMMUTABLE PRE-SUBMISSION SNAPSHOT"
echo "======================================================================"

STAMP=$(
    date +%Y%m%d_%H%M%S
)

SNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_ATLAS416_PET_CORRECTED"

mkdir -p \
    "$SNAP"

cp -p \
    "$LAUNCHER" \
    "$WORKER" \
    "$NETWORK" \
    "$QC" \
    "$MAN" \
    "$SNAP/"

find "$SNAP" \
    -maxdepth 1 \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$SNAP/SHA256SUMS_BEFORE_SUBMISSION.txt"


echo "SNAPSHOT = $SNAP"


echo
echo "======================================================================"
echo "8. SUBMIT PET416"
echo "======================================================================"

PILOT=$(
    sbatch \
        --parsable \
        --array="$PILOT_TASKS" \
        --output="$LOG/pet416_pilot_%A_%a.out" \
        --error="$LOG/pet416_pilot_%A_%a.err" \
        "$WORKER"
)

PILOT_ID="${PILOT%%;*}"


FULL=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$PILOT_ID" \
        --array=1-228%20 \
        --output="$LOG/pet416_%A_%a.out" \
        --error="$LOG/pet416_%A_%a.err" \
        "$WORKER"
)

FULL_ID="${FULL%%;*}"


HUANG=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$FULL_ID" \
        --output="$LOG/pet416_huang_%j.out" \
        --error="$LOG/pet416_huang_%j.err" \
        "$NETWORK"
)

HUANG_ID="${HUANG%%;*}"


QCJOB=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$HUANG_ID" \
        --output="$LOG/pet416_qc_%j.out" \
        --error="$LOG/pet416_qc_%j.err" \
        "$QC"
)

QC_ID="${QCJOB%%;*}"


cat > "$SNAP/RUN_INFO.txt" <<EOF
pipeline=PREVDEMALS_ATLAS416_PET
created=$(date -Is)

source_launcher=$LAUNCHER

atlas=Schaefer400-17N_TianS1-16
nodes=416

pet_visits=228

HC_M000=33
HC_M016=31
HC_M032=28

reference=whole_cerebellum
huang_method=Huang_et_al_2020
integration=positive_Huang_zero_diagonal

pilot_tasks=$PILOT_TASKS

pilot_job=$PILOT_ID
full_job=$FULL_ID
huang_job=$HUANG_ID
qc_job=$QC_ID
EOF


echo
echo "======================================================================"
echo "PET416 CORRECTLY QUEUED"
echo "======================================================================"

echo "Pilot = $PILOT_ID"
echo "Full  = $FULL_ID"
echo "Huang = $HUANG_ID"
echo "QC    = $QC_ID"
echo "Snap  = $SNAP"

echo

squeue \
    -j "$PILOT_ID,$FULL_ID,$HUANG_ID,$QC_ID" \
    -o "%.18i %.24j %.10T %.12M %.35R"
