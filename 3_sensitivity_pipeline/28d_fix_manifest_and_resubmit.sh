#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
LOG="$ROOT/logs/pet"

COHORT="$BASE/derivatives/stats/cohort_tables/01_PREVDEMALS_crosssectional_subject_session_cohort.csv"

MAN="$ROOT/manifests/28d_pet416_tasks.tsv"

WORKER="$CODE/28d_pet416_extract.slurm"
NETWORK="$CODE/28d_pet416_huang.slurm"
QC="$CODE/28d_pet416_qc.slurm"

mkdir -p \
    "$ROOT/manifests" \
    "$LOG"


echo "======================================================================"
echo "1. CANCEL DEAD PET416 DEPENDENCY CHAIN"
echo "======================================================================"

scancel \
    4033327 \
    4033328 \
    4033329 \
    2>/dev/null || true


echo
echo "======================================================================"
echo "2. REBUILD FINALIZED 8-COLUMN PET MANIFEST"
echo "======================================================================"

"$PY" - \
"$BASE" \
"$COHORT" \
"$MAN" <<'PYEOF'

from pathlib import Path
import sys
import pandas as pd

BASE = Path(sys.argv[1])
COHORT = Path(sys.argv[2])
MAN = Path(sys.argv[3])

d = pd.read_csv(
    COHORT,
    low_memory=False,
)

rows = []
missing = []


for _, r in d.iterrows():

    sub = str(
        r["bids_subject"]
    ).strip()

    if not sub.startswith(
        "sub-"
    ):
        sub = "sub-" + sub

    ses0 = str(
        r["imaging_session"]
    ).strip()

    ses = (
        ses0
        if ses0.startswith("ses-")
        else "ses-" + ses0
    )


    root = (
        BASE
        / "derivatives"
        / "preprocessed"
        / sub
        / ses
    )

    petdir = (
        root
        / "pet"
    )

    anat = (
        root
        / "anat"
    )


    # ------------------------------------------------------------
    # Same finalized source definitions used by primary PET pipeline
    # ------------------------------------------------------------

    pets = list(
        petdir.glob(
            f"{sub}_{ses}_trc-FDG_run-1_"
            "space-T1w_desc-preproc_pet.nii.gz"
        )
    )


    t1s = [
        p
        for p in (
            anat
            / "fmriprep"
        ).glob(
            "*_desc-preproc_T1w.nii.gz"
        )
        if "_space-" not in p.name
    ]


    masks = [
        p
        for p in (
            anat
            / "fmriprep"
        ).glob(
            "*_desc-brain_mask.nii.gz"
        )
        if "_space-" not in p.name
    ]


    dsegs = list(
        anat.glob(
            f"{sub}_{ses}_"
            "desc-preproc_seg-gtm_dseg.nii.gz"
        )
    )


    dseg_tsvs = list(
        anat.glob(
            f"{sub}_{ses}_"
            "desc-preproc_seg-gtm_dseg.tsv"
        )
    )


    ready = (
        len(pets) == 1
        and len(t1s) == 1
        and len(masks) == 1
        and len(dsegs) == 1
        and len(dseg_tsvs) == 1
    )


    if ready:

        rows.append({
            "subject":
                sub,

            "session":
                ses,

            "analysis_group":
                str(
                    r["analysis_group"]
                ),

            "pet":
                str(
                    pets[0]
                ),

            "t1":
                str(
                    t1s[0]
                ),

            "t1mask":
                str(
                    masks[0]
                ),

            "gtm_dseg":
                str(
                    dsegs[0]
                ),

            "gtm_tsv":
                str(
                    dseg_tsvs[0]
                ),
        })

    else:

        missing.append({
            "subject":
                sub,

            "session":
                ses,

            "analysis_group":
                str(
                    r["analysis_group"]
                ),

            "n_pet":
                len(pets),

            "n_t1":
                len(t1s),

            "n_mask":
                len(masks),

            "n_gtm_dseg":
                len(dsegs),

            "n_gtm_tsv":
                len(dseg_tsvs),
        })


x = pd.DataFrame(
    rows
)

x = (
    x
    .sort_values(
        [
            "session",
            "subject",
        ]
    )
    .reset_index(
        drop=True
    )
)


# ------------------------------------------------------------
# Hard schema contract
# ------------------------------------------------------------

expected_columns = [
    "subject",
    "session",
    "analysis_group",
    "pet",
    "t1",
    "t1mask",
    "gtm_dseg",
    "gtm_tsv",
]

if x.columns.tolist() != expected_columns:

    raise RuntimeError(
        f"Bad manifest columns: "
        f"{x.columns.tolist()}"
    )


if len(x) != 228:

    print(
        pd.DataFrame(
            missing
        ).to_string(
            index=False
        )
    )

    raise RuntimeError(
        f"Expected exactly 228 PET-ready visits; "
        f"got {len(x)}"
    )


expected_sessions = {
    "ses-M000":
        81,

    "ses-M016":
        77,

    "ses-M032":
        70,
}


observed = (
    x["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)


if observed != expected_sessions:

    raise RuntimeError(
        f"Unexpected session counts: "
        f"{observed}"
    )


# ------------------------------------------------------------
# No empty strings allowed
# ------------------------------------------------------------

for c in expected_columns:

    if (
        x[c]
        .astype(str)
        .str.strip()
        .eq("")
        .any()
    ):

        raise RuntimeError(
            f"Empty values in column {c}"
        )


# ------------------------------------------------------------
# Every file field must actually exist
# ------------------------------------------------------------

for c in [
    "pet",
    "t1",
    "t1mask",
    "gtm_dseg",
    "gtm_tsv",
]:

    bad = x[
        ~x[c].map(
            lambda z:
                Path(
                    str(z)
                ).is_file()
        )
    ]

    if len(bad):

        raise RuntimeError(
            f"Missing files in {c}:\n"
            + bad[
                [
                    "subject",
                    "session",
                    c,
                ]
            ].to_string(
                index=False
            )
        )


x.to_csv(
    MAN,
    sep="\t",
    index=False,
)


print()
print("=" * 72)
print("PET416 MANIFEST VALID")
print("=" * 72)

print(
    "N =",
    len(x),
)

print()

print(
    x["session"]
    .value_counts()
    .sort_index()
)

print()

print(
    "Columns:"
)

print(
    x.columns.tolist()
)

print()

print(
    "First row:"
)

print(
    x.head(
        1
    ).T
)

print()

print(
    "PASS — exact finalized PET schema."
)

PYEOF


echo
echo "======================================================================"
echo "3. PATCH 28D SCRIPTS TO USE DEDICATED MANIFEST"
echo "======================================================================"

"$PY" - \
"$WORKER" \
"$NETWORK" \
"$QC" \
"$MAN" <<'PYEOF'

from pathlib import Path
import re
import sys

paths = [
    Path(
        sys.argv[1]
    ),
    Path(
        sys.argv[2]
    ),
    Path(
        sys.argv[3]
    ),
]

man = sys.argv[4]


for p in paths:

    if not p.is_file():
        raise FileNotFoundError(
            p
        )

    s = p.read_text()

    lines = s.splitlines()

    changed = False

    out = []

    for line in lines:

        if (
            line.startswith(
                "MAN="
            )
            and (
                "05_pet_tasks.tsv"
                in line
                or
                "28d_pet416_tasks.tsv"
                in line
            )
        ):

            out.append(
                f'MAN="{man}"'
            )

            changed = True

        else:

            out.append(
                line
            )


    if not changed:

        raise RuntimeError(
            f"{p}: MAN definition not found"
        )


    s = (
        "\n".join(
            out
        )
        + "\n"
    )


    # --------------------------------------------------------
    # Extra worker-only guard:
    # catch a future task-schema problem BEFORE ANTs runs.
    # --------------------------------------------------------

    if (
        p.name
        == "28d_pet416_extract.slurm"
        and
        "PET416 TASK-SCHEMA GUARD"
        not in s
    ):

        marker = (
            'OUT="$PRE/$SUB/$SES/monoplex/pet"'
        )

        if marker not in s:
            raise RuntimeError(
                "Could not locate OUT marker "
                "in PET416 worker."
            )

        guard = r'''# ======================================================================
# PET416 TASK-SCHEMA GUARD
# ======================================================================

for V in \
    SUB \
    SES \
    GROUP \
    PET \
    T1 \
    T1MASK \
    GTM_DSEG \
    GTM_TSV
do

    [[ -n "${!V:-}" ]] || {
        echo "STOP — empty manifest field: $V" >&2
        exit 11
    }

done


for F in \
    "$PET" \
    "$T1" \
    "$T1MASK" \
    "$GTM_DSEG" \
    "$GTM_TSV"
do

    [[ -s "$F" ]] || {
        echo "STOP — missing PET416 input: $F" >&2
        exit 12
    }

done


'''

        s = s.replace(
            marker,
            guard
            + marker,
            1,
        )


    p.write_text(
        s
    )

    print(
        "PATCHED:",
        p
    )

PYEOF


echo
echo "===== MANIFEST REFERENCES ====="

grep -n \
'MAN=' \
"$WORKER" \
"$NETWORK" \
"$QC"


echo
echo "======================================================================"
echo "4. STATIC CHECK"
echo "======================================================================"

bash -n \
    "$WORKER" \
    "$NETWORK" \
    "$QC"

echo "PASS — scripts valid."


echo
echo "======================================================================"
echo "5. DETERMINE CORRECT PILOT TASKS FROM NEW MANIFEST"
echo "======================================================================"

PILOTS=$(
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


for i, r in d.iterrows():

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

echo "PILOT TASKS = $PILOTS"


echo
echo "======================================================================"
echo "6. SNAPSHOT CORRECTION"
echo "======================================================================"

STAMP=$(
    date +%Y%m%d_%H%M%S
)

SNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_ATLAS416_PET_MANIFESTFIX"

mkdir -p \
    "$SNAP"

cp -p \
    "$MAN" \
    "$WORKER" \
    "$NETWORK" \
    "$QC" \
    "$SNAP/"


find "$SNAP" \
    -maxdepth 1 \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$SNAP/SHA256SUMS_BEFORE_SUBMISSION.txt"


cat > "$SNAP/FIX_INFO.txt" <<EOF
reason=PET416 task manifest schema mismatch

failed_pilot=4033326
dead_full=4033327
dead_huang=4033328
dead_qc=4033329

expected_manifest_columns=subject,session,analysis_group,pet,t1,t1mask,gtm_dseg,gtm_tsv

scientific_method_changed=no
atlas_changed_only=Schaefer100+Tian16_to_Schaefer400+Tian16
EOF


echo
echo "======================================================================"
echo "7. RESUBMIT PET416 PILOT"
echo "======================================================================"

PILOT=$(
    sbatch \
        --parsable \
        --array="$PILOTS" \
        --output="$LOG/pet416_pilot_%A_%a.out" \
        --error="$LOG/pet416_pilot_%A_%a.err" \
        "$WORKER"
)

PILOT_ID="${PILOT%%;*}"


echo
echo "======================================================================"
echo "8. QUEUE FULL PET416"
echo "======================================================================"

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


echo
echo "======================================================================"
echo "9. QUEUE HUANG416"
echo "======================================================================"

HUANG=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$FULL_ID" \
        --output="$LOG/pet416_huang_%j.out" \
        --error="$LOG/pet416_huang_%j.err" \
        "$NETWORK"
)

HUANG_ID="${HUANG%%;*}"


echo
echo "======================================================================"
echo "10. QUEUE FINAL PET416 QC"
echo "======================================================================"

QCJOB=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$HUANG_ID" \
        --output="$LOG/pet416_qc_%j.out" \
        --error="$LOG/pet416_qc_%j.err" \
        "$QC"
)

QC_ID="${QCJOB%%;*}"


cat >> "$SNAP/FIX_INFO.txt" <<EOF

pilot_tasks=$PILOTS
replacement_pilot=$PILOT_ID
replacement_full=$FULL_ID
replacement_huang=$HUANG_ID
replacement_qc=$QC_ID
EOF


echo
echo "======================================================================"
echo "PET416 MANIFEST FIX — QUEUED"
echo "======================================================================"

echo "Manifest = $MAN"
echo "Pilots   = $PILOTS"
echo

echo "Pilot = $PILOT_ID"
echo "Full  = $FULL_ID"
echo "Huang = $HUANG_ID"
echo "QC    = $QC_ID"
echo "Snap  = $SNAP"

echo

squeue \
    -j "$PILOT_ID,$FULL_ID,$HUANG_ID,$QC_ID" \
    -o "%.18i %.24j %.10T %.12M %.35R"
