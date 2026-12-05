#!/bin/bash
set -euo pipefail

# ======================================================================
# PREVDEMALS — sMRI RAW MONOPLEX FEATURES
# Cross-sectional FreeSurfer
# Schaefer400 cortex + Tian16 subcortex
# ======================================================================

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"
COHORT="$BASE/derivatives/stats/cohort_tables/01_PREVDEMALS_crosssectional_subject_session_cohort.csv"

ATLASDIR="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged"
ATLAS="$ATLASDIR/atlas_schaefer400-17N_TianS1-16_merged.nii.gz"
ATLASTSV="$ATLASDIR/atlas_schaefer400-17N_TianS1-16_merged.tsv"

LABELDIR="$BASE/atlases/external/Schaefer2018/FreeSurfer5.3/fsaverage/label"
LH_SRC="$LABELDIR/lh.Schaefer2018_400Parcels_17Networks_order.annot"
RH_SRC="$LABELDIR/rh.Schaefer2018_400Parcels_17Networks_order.annot"

OUTROOT="$BASE/derivatives/multiplex/sensitivity/atlas416/preprocessed"
WORKROOT="$BASE/work/multiplex/sensitivity/atlas416/smri"

# New clean link farm to avoid stale links from previous attempts
FSSUBJECTS="$WORKROOT/freesurfer_subjects_crosssectional"

MAN="$BASE/derivatives/multiplex/sensitivity/atlas416/manifests/28a_smri416_tasks.tsv"
LOG="$BASE/derivatives/multiplex/sensitivity/atlas416/logs/smri"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
WORKER="$CODE/28a_smri416_extract.slurm"

mkdir -p \
    "$OUTROOT" \
    "$WORKROOT" \
    "$LOG" \
    "$CODE" \
    "$(dirname "$MAN")"


# ======================================================================
# SOFTWARE
# ======================================================================

module purge
module load FreeSurfer/7.4.1
module load FSL/6.0.7.19
module load ANTs/2.5.4
hash -r

export FSLOUTPUTTYPE=NIFTI_GZ

for X in \
    mri_surf2surf \
    mris_anatomical_stats \
    mri_convert \
    fslmaths \
    antsRegistrationSyNQuick.sh \
    antsApplyTransforms
do
    command -v "$X" >/dev/null || {
        echo "STOP — missing executable: $X"
        exit 1
    }
done

[[ -s "$LH_SRC" ]] || {
    echo "STOP — missing $LH_SRC"
    exit 2
}

[[ -s "$RH_SRC" ]] || {
    echo "STOP — missing $RH_SRC"
    exit 2
}

[[ -s "$ATLAS" ]] || {
    echo "STOP — missing $ATLAS"
    exit 2
}

[[ -s "$ATLASTSV" ]] || {
    echo "STOP — missing $ATLASTSV"
    exit 2
}


# ======================================================================
# 1. EXACT 229-VISIT CROSS-SECTIONAL sMRI TASK LIST
# ======================================================================

echo
echo "======================================================================"
echo "BUILD sMRI TASK LIST"
echo "======================================================================"

"$PY" - "$BASE" "$COHORT" "$MAN" <<'PY'
from pathlib import Path
import sys
import pandas as pd

BASE = Path(sys.argv[1])
COHORT = Path(sys.argv[2])
MAN = Path(sys.argv[3])

d = pd.read_csv(COHORT, low_memory=False)

rows = []

for _, r in d.iterrows():

    sub = str(r["bids_subject"])
    ses = "ses-" + str(r["imaging_session"])

    fs = (
        BASE
        / "derivatives"
        / "preprocessed"
        / sub
        / ses
        / "anat"
        / "freesurfer"
    )

    required = [
        fs / "mri" / "brain.mgz",
        fs / "mri" / "aseg.mgz",
        fs / "stats" / "aseg.stats",

        fs / "surf" / "lh.white",
        fs / "surf" / "lh.pial",
        fs / "surf" / "lh.sphere.reg",
        fs / "surf" / "lh.thickness",

        fs / "surf" / "rh.white",
        fs / "surf" / "rh.pial",
        fs / "surf" / "rh.sphere.reg",
        fs / "surf" / "rh.thickness",
    ]

    ready = all(
        p.exists() and p.stat().st_size > 0
        for p in required
    )

    if ready:
        rows.append({
            "subject": sub,
            "session": ses,
            "analysis_group": str(r["analysis_group"]),
        })


x = (
    pd.DataFrame(rows)
    .sort_values(["session", "subject"])
    .reset_index(drop=True)
)

x.to_csv(
    MAN,
    sep="\t",
    header=False,
    index=False,
)

print("TOTAL =", len(x))
print()
print(x["session"].value_counts().sort_index())

expected = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 71,
}

observed = x["session"].value_counts().to_dict()

if len(x) != 229:
    raise RuntimeError(
        f"Expected 229 sMRI visits, got {len(x)}"
    )

if observed != expected:
    raise RuntimeError(
        f"Expected {expected}, got {observed}"
    )

print()
print("PASS — EXACT 229 sMRI TASKS.")
PY


# ======================================================================
# 2. CLEAN FREESURFER LINK FARM
# ======================================================================

echo
echo "======================================================================"
echo "BUILD FREESURFER SUBJECTS_DIR"
echo "======================================================================"

rm -rf "$FSSUBJECTS"
mkdir -p "$FSSUBJECTS"

ln -s \
    "$FREESURFER_HOME/subjects/fsaverage" \
    "$FSSUBJECTS/fsaverage"

while IFS=$'\t' read -r SUB SES GROUP
do

    FS="$PRE/$SUB/$SES/anat/freesurfer"

    ln -s \
        "$FS" \
        "$FSSUBJECTS/${SUB}_${SES}"

done < "$MAN"

N_LINKS=$(
    find "$FSSUBJECTS" \
        -mindepth 1 \
        -maxdepth 1 \
        -type l \
        | wc -l
)

echo "FreeSurfer links including fsaverage: $N_LINKS"

[[ "$N_LINKS" -eq 230 ]] || {
    echo "STOP — expected 230 links."
    exit 3
}


# ======================================================================
# 3. WRITE WORKER
# ======================================================================

cat > "$WORKER" <<'SLURM'
#!/bin/bash
#SBATCH --job-name=SMRI416
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"

MAN="$BASE/derivatives/multiplex/sensitivity/atlas416/manifests/28a_smri416_tasks.tsv"

ATLASDIR="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged"

ATLAS="$ATLASDIR/atlas_schaefer400-17N_TianS1-16_merged.nii.gz"

ATLASTSV="$ATLASDIR/atlas_schaefer400-17N_TianS1-16_merged.tsv"

LABELDIR="$BASE/atlases/external/Schaefer2018/FreeSurfer5.3/fsaverage/label"

LH_SRC="$LABELDIR/lh.Schaefer2018_400Parcels_17Networks_order.annot"

RH_SRC="$LABELDIR/rh.Schaefer2018_400Parcels_17Networks_order.annot"

OUTROOT="$BASE/derivatives/multiplex/sensitivity/atlas416/preprocessed"

WORKROOT="$BASE/work/multiplex/sensitivity/atlas416/smri"

FSSUBJECTS="$WORKROOT/freesurfer_subjects_crosssectional"


module purge
module load FreeSurfer/7.4.1
module load FSL/6.0.7.19
module load ANTs/2.5.4
hash -r

export FSLOUTPUTTYPE=NIFTI_GZ
export SUBJECTS_DIR="$FSSUBJECTS"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export ANTS_RANDOM_SEED=1


# ======================================================================
# TASK
# ======================================================================

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MAN")

SUB=$(printf '%s\n' "$LINE" | cut -f1)
SES=$(printf '%s\n' "$LINE" | cut -f2)
GROUP=$(printf '%s\n' "$LINE" | cut -f3)

[[ -n "$SUB" && -n "$SES" ]] || {
    echo "STOP — invalid task line"
    exit 10
}

FSID="${SUB}_${SES}"

FS="$PRE/$SUB/$SES/anat/freesurfer"

OUT="$OUTROOT/$SUB/$SES/monoplex/smri"

WORK="$WORKROOT/tasks/$SUB/$SES"

mkdir -p "$OUT" "$WORK"

echo "======================================================================"
echo "sMRI EXTRACTION"
echo "======================================================================"
echo "subject = $SUB"
echo "session = $SES"
echo "group   = $GROUP"
echo "task    = $SLURM_ARRAY_TASK_ID"
echo


# ======================================================================
# EXISTING PASS -> SKIP
# ======================================================================

if [[ -s "$OUT/qc_raw.json" ]]; then

    STATUS=$(
        "$PY" - "$OUT/qc_raw.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    q = json.load(f)

print(q.get("status", ""))
PY
    )

    if [[ "$STATUS" == "PASS_RAW_FEATURES" ]]; then
        echo "SKIP — already PASS_RAW_FEATURES"
        exit 0
    fi

fi


# ======================================================================
# A. SCHAEFER100 fsaverage -> SUBJECT
# ======================================================================

LH_ANNOT="$WORK/lh.Schaefer2018_400Parcels_17Networks_order.annot"

RH_ANNOT="$WORK/rh.Schaefer2018_400Parcels_17Networks_order.annot"


mri_surf2surf \
    --srcsubject fsaverage \
    --trgsubject "$FSID" \
    --hemi lh \
    --sval-annot "$LH_SRC" \
    --tval "$LH_ANNOT"


mri_surf2surf \
    --srcsubject fsaverage \
    --trgsubject "$FSID" \
    --hemi rh \
    --sval-annot "$RH_SRC" \
    --tval "$RH_ANNOT"


[[ -s "$LH_ANNOT" ]] || exit 20
[[ -s "$RH_ANNOT" ]] || exit 20


# ======================================================================
# B. CORTICAL REGIONAL VOLUMES
# ======================================================================

LH_STATS="$WORK/lh.Schaefer2018_400Parcels_17Networks.stats"

RH_STATS="$WORK/rh.Schaefer2018_400Parcels_17Networks.stats"


mris_anatomical_stats \
    -a "$LH_ANNOT" \
    -f "$LH_STATS" \
    "$FSID" \
    lh


mris_anatomical_stats \
    -a "$RH_ANNOT" \
    -f "$RH_STATS" \
    "$FSID" \
    rh


[[ -s "$LH_STATS" ]] || exit 21
[[ -s "$RH_STATS" ]] || exit 21


# ======================================================================
# C. CROSS-SECTIONAL T1 ATLAS
#
# FSL MNI152 2-mm atlas -> cross-sectional subject T1
# Same atlas-registration convention used by project DWI processing,
# but generated independently for sMRI.
# ======================================================================

PRIMARY_WORK="$BASE/work/monoplex/smri/tasks/$SUB/$SES"

PRIMARY_T1="$PRIMARY_WORK/${SUB}_${SES}_desc-crosssectional_fsbrain_T1w.nii.gz"

T1_LOCAL="$WORK/${SUB}_${SES}_desc-crosssectional_fsbrain_T1w.nii.gz"

if [[ -s "$PRIMARY_T1" ]]; then
    T1="$PRIMARY_T1"
    echo "REUSE primary cross-sectional T1: $T1"
else
    T1="$T1_LOCAL"
    echo "Primary T1 unavailable; create local copy."
fi

T1MASK="$WORK/${SUB}_${SES}_desc-crosssectional_fsbrain_mask.nii.gz"

MNI="$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz"

MNIMASK="$WORK/MNI152_T1_2mm_brain_mask.nii.gz"

PRIMARY_PFX="$PRIMARY_WORK/${SUB}_${SES}_from-MNI_to-crosssectionalT1_"

PFX="$WORK/${SUB}_${SES}_from-MNI_to-crosssectionalT1_"

if [[ -s "${PRIMARY_PFX}0GenericAffine.mat" && \
      -s "${PRIMARY_PFX}1Warp.nii.gz" ]]; then

    AFF="${PRIMARY_PFX}0GenericAffine.mat"
    WARP="${PRIMARY_PFX}1Warp.nii.gz"

    echo "REUSE primary MNI -> T1 transforms."

else

    AFF="${PFX}0GenericAffine.mat"
    WARP="${PFX}1Warp.nii.gz"

    echo "Primary transforms unavailable; recompute locally."

fi

T1ATLAS="$WORK/${SUB}_${SES}_space-crosssectionalT1_atlas416.nii.gz"


if [[ ! -s "$T1" ]]; then

    mri_convert \
        "$FS/mri/brain.mgz" \
        "$T1"

fi


if [[ ! -s "$T1MASK" ]]; then

    fslmaths \
        "$T1" \
        -bin \
        "$T1MASK"

fi


if [[ ! -s "$MNIMASK" ]]; then

    fslmaths \
        "$MNI" \
        -bin \
        "$MNIMASK"

fi


if [[ ! -s "$AFF" || ! -s "$WARP" ]]; then

    rm -f "${PFX}"*

    antsRegistrationSyNQuick.sh \
        -d 3 \
        -f "$T1" \
        -m "$MNI" \
        -o "$PFX" \
        -t s \
        -n "${SLURM_CPUS_PER_TASK:-4}" \
        -p f \
        -x "${T1MASK},${MNIMASK}"

fi


[[ -s "$AFF" ]] || {
    echo "STOP — affine missing"
    exit 22
}

[[ -s "$WARP" ]] || {
    echo "STOP — warp missing"
    exit 22
}


if [[ ! -s "$T1ATLAS" ]]; then

    antsApplyTransforms \
        -d 3 \
        -i "$ATLAS" \
        -r "$T1" \
        -o "$T1ATLAS" \
        -n GenericLabel \
        -t "$WARP" \
        -t "$AFF"

fi


[[ -s "$T1ATLAS" ]] || {
    echo "STOP — T1 atlas missing"
    exit 23
}


# ======================================================================
# D. CONSTRUCT 116-NODE RAW VOLUME VECTOR
# ======================================================================

"$PY" - \
    "$SUB" \
    "$SES" \
    "$GROUP" \
    "$ATLASTSV" \
    "$LH_STATS" \
    "$RH_STATS" \
    "$T1ATLAS" \
    "$FS/stats/aseg.stats" \
    "$OUT" <<'PY'

from pathlib import Path
from io import StringIO
import json
import sys

import nibabel as nib
import numpy as np
import pandas as pd


SUB = sys.argv[1]
SES = sys.argv[2]
GROUP = sys.argv[3]

ATLASTSV = Path(sys.argv[4])
LH_STATS = Path(sys.argv[5])
RH_STATS = Path(sys.argv[6])
T1ATLAS = Path(sys.argv[7])
ASEG_STATS = Path(sys.argv[8])
OUT = Path(sys.argv[9])


def read_fs_stats(path):

    columns = None
    rows = []

    for line in path.read_text(
        errors="ignore"
    ).splitlines():

        if line.startswith("# ColHeaders"):
            columns = line.split()[2:]
            continue

        if line.strip() and not line.startswith("#"):
            rows.append(line)

    if columns is None:
        raise RuntimeError(
            f"No ColHeaders in {path}"
        )

    return pd.read_csv(
        StringIO("\n".join(rows)),
        sep=r"\s+",
        names=columns,
        engine="python",
    )


# ----------------------------------------------------------------------
# Canonical 116-node contract
# ----------------------------------------------------------------------

atlas = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if len(atlas) != 416:
    raise RuntimeError(
        f"Atlas has {len(atlas)} rows"
    )

if atlas["roi"].astype(int).tolist() != list(range(1,417)):
    raise RuntimeError(
        "Atlas order is not 1..416"
    )


# ----------------------------------------------------------------------
# Cortical Schaefer volumes
# ----------------------------------------------------------------------

stats = pd.concat(
    [
        read_fs_stats(LH_STATS),
        read_fs_stats(RH_STATS),
    ],
    ignore_index=True,
)

if not {"StructName", "GrayVol"}.issubset(stats.columns):
    raise RuntimeError(
        f"Unexpected FS columns: {stats.columns.tolist()}"
    )

stats["GrayVol"] = pd.to_numeric(
    stats["GrayVol"],
    errors="coerce",
)

grayvol = dict(
    zip(
        stats["StructName"].astype(str),
        stats["GrayVol"],
    )
)


# ----------------------------------------------------------------------
# Tian labels in subject T1
# ----------------------------------------------------------------------

img = nib.load(
    str(T1ATLAS)
)

data = np.rint(
    img.get_fdata()
).astype(np.int16)

voxel_mm3 = float(
    abs(
        np.linalg.det(
            img.affine[:3,:3]
        )
    )
)

present = {
    int(x)
    for x in np.unique(data)
    if x > 0
}

missing_tian = [
    x
    for x in range(401,417)
    if x not in present
]

if missing_tian:
    raise RuntimeError(
        f"Missing Tian labels: {missing_tian}"
    )


# ----------------------------------------------------------------------
# 416 regional volumes
# ----------------------------------------------------------------------

rows = []

for _, r in atlas.iterrows():

    roi = int(r["roi"])
    label = str(r["label"])

    if roi <= 400:

        if label not in grayvol:
            raise RuntimeError(
                f"Missing cortical label: {label}"
            )

        volume = float(
            grayvol[label]
        )

        method = (
            "Schaefer2018_surface_FreeSurfer_GrayVol"
        )

    else:

        nvox = int(
            np.count_nonzero(
                data == roi
            )
        )

        if nvox <= 0:
            raise RuntimeError(
                f"Tian ROI {roi} has zero voxels"
            )

        volume = float(
            nvox * voxel_mm3
        )

        method = (
            "TianS1_subject_T1_volume"
        )

    rows.append({
        "roi": roi,
        "label": label,
        "source": r["source"],
        "structure": r["structure"],
        "hemisphere": r["hemisphere"],
        "network": r["network"],
        "volume_mm3": volume,
        "extraction_method": method,
    })


v = pd.DataFrame(rows)

if len(v) != 416:
    raise RuntimeError(
        f"Expected 416 nodes, got {len(v)}"
    )

if not np.isfinite(
    v["volume_mm3"]
).all():
    raise RuntimeError(
        "Non-finite regional volume"
    )

if (
    v["volume_mm3"] <= 0
).any():

    print(
        v.loc[
            v["volume_mm3"] <= 0,
            ["roi","label","volume_mm3"],
        ]
    )

    raise RuntimeError(
        "Non-positive regional volume"
    )


# ----------------------------------------------------------------------
# eTIV
# ----------------------------------------------------------------------

etiv = None

for line in ASEG_STATS.read_text(
    errors="ignore"
).splitlines():

    if "EstimatedTotalIntraCranialVol" in line:

        pieces = [
            p.strip()
            for p in line.split(",")
        ]

        try:
            etiv = float(
                pieces[-2]
            )
        except Exception:
            pass

        break


if (
    etiv is None
    or not np.isfinite(etiv)
    or etiv <= 0
):
    raise RuntimeError(
        "Invalid/missing FreeSurfer eTIV"
    )


# ----------------------------------------------------------------------
# SAVE
# ----------------------------------------------------------------------

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

v.to_csv(
    OUT / "roi_volume_raw.tsv",
    sep="\t",
    index=False,
)

pd.DataFrame(
    [{
        "subject": SUB,
        "session": SES,
        "analysis_group": GROUP,
        "eTIV_mm3": etiv,
    }]
).to_csv(
    OUT / "covariates.tsv",
    sep="\t",
    index=False,
)


qc = {
    "subject": SUB,
    "session": SES,
    "analysis_group": GROUP,

    "n_nodes": 416,
    "n_cortical": 400,
    "n_subcortical": 16,

    "eTIV_mm3": etiv,

    "all_finite": True,
    "all_positive": True,

    "freesurfer_stream":
        "cross-sectional",

    "status":
        "PASS_RAW_FEATURES",
}


(
    OUT / "qc_raw.json"
).write_text(
    json.dumps(
        qc,
        indent=2,
    )
    + "\n"
)


(
    OUT / "provenance_raw.json"
).write_text(
    json.dumps(
        {
            "subject": SUB,
            "session": SES,

            "cortical_nodes":
                "1-400",

            "cortical_method":
                "Schaefer2018-100/17N "
                "fsaverage annotation projected "
                "to individual cross-sectional "
                "FreeSurfer surface; GrayVol "
                "from mris_anatomical_stats",

            "subcortical_nodes":
                "401-416",

            "subcortical_method":
                "Tian Scale-I labels warped "
                "from project FSL-MNI atlas "
                "to cross-sectional subject T1 "
                "using ANTs SyN",

            "atlas_lookup":
                str(ATLASTSV),

            "subject_t1_atlas":
                str(T1ATLAS),
        },
        indent=2,
    )
    + "\n"
)


print(
    f"PASS {SUB} {SES} "
    f"nodes=416 "
    f"eTIV={etiv:.1f}"
)

PY


echo
echo "======================================================================"
echo "PASS $SUB $SES"
echo "======================================================================"

SLURM

chmod 750 "$WORKER"


echo
echo "======================================================================"
echo "VALIDATE GENERATED SMRI416 WORKER"
echo "======================================================================"

bash -n "$WORKER"

echo "PASS — generated worker syntax."

# =====================================================================
# 4. SUBMIT PILOT
# ======================================================================

N=$(wc -l < "$MAN")

[[ "$N" -eq 229 ]] || {
    echo "STOP — task count is $N, expected 229"
    exit 30
}

echo
echo "======================================================================"
echo "SUBMIT PILOT"
echo "======================================================================"

PILOT=$(
    sbatch \
        --parsable \
        --array=1 \
        --output="$LOG/smri_%A_%a.out" \
        --error="$LOG/smri_%A_%a.err" \
        "$WORKER"
)

PILOT_ID="${PILOT%%;*}"

echo "PILOT_JOB=$PILOT_ID"


# ======================================================================
# 5. QUEUE FULL ARRAY — ONLY AFTER PILOT SUCCESS
# ======================================================================

FULL=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$PILOT_ID" \
        --array=1-"$N"%20 \
        --output="$LOG/smri_%A_%a.out" \
        --error="$LOG/smri_%A_%a.err" \
        "$WORKER"
)

FULL_ID="${FULL%%;*}"

echo
echo "======================================================================"
echo "sMRI MONOPLEX PROCESSING QUEUED"
echo "======================================================================"
echo
echo "PILOT_JOB=$PILOT_ID"
echo "FULL_ARRAY=$FULL_ID"
echo "N_TASKS=$N"
echo
echo "Full array dependency:"
echo "afterok:$PILOT_ID"
echo
echo "CURRENT QUEUE:"
echo

squeue \
    -j "$PILOT_ID,$FULL_ID" \
    -o "%.18i %.24j %.10T %.12M %.35R" \
    || true

echo
echo "======================================================================"
echo "COMMANDS TO CHECK PILOT"
echo "======================================================================"
echo
echo "sacct -j $PILOT_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS"
echo
echo "cat $LOG/smri_${PILOT_ID}_1.out"
echo
echo "cat $LOG/smri_${PILOT_ID}_1.err"



# =====================================================================
# 6. BUILD 416-NODE MORPHOMETRIC-SIMILARITY MATRICES
#    ONLY AFTER ALL RAW EXTRACTIONS PASS
# =====================================================================

NET=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$FULL_ID" \
        --output="$LOG/smri416_network_%j.out" \
        --error="$LOG/smri416_network_%j.err" \
        "$CODE/28a_smri416_build_networks.slurm"
)

NET_ID="${NET%%;*}"


# =====================================================================
# 7. SNAPSHOT EXACT CODE + JOB IDS
# =====================================================================

STAMP=$(date +%Y%m%d_%H%M%S)

SNAPROOT="$BASE/code/multiplex/run_snapshots"

SNAP="$SNAPROOT/${STAMP}_ATLAS416_SMRI"

mkdir -p "$SNAP"

cp -p \
    "$0" \
    "$WORKER" \
    "$CODE/28a_smri416_build_networks.py" \
    "$CODE/28a_smri416_build_networks.slurm" \
    "$MAN" \
    "$SNAP/"

find "$SNAP" \
    -maxdepth 1 \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$SNAP/SHA256SUMS.txt"

cat > "$SNAP/RUN_INFO.txt" <<RUNINFOEOF
pipeline=PREVDEMALS_ATLAS416_SMRI
created=$(date -Is)

atlas=Schaefer400-17N_TianS1-16
nodes=416

pilot_job=$PILOT_ID
raw_full_array_job=$FULL_ID
network_builder_job=$NET_ID

primary_registration_reuse=yes_when_available
RUNINFOEOF


echo
echo "======================================================================"
echo "28A SMRI416 QUEUED"
echo "======================================================================"

echo "Pilot        = $PILOT_ID"
echo "Raw 229      = $FULL_ID"
echo "Network/QC   = $NET_ID"
echo "Snapshot     = $SNAP"

echo
squeue \
    -j "$PILOT_ID,$FULL_ID,$NET_ID" \
    -o "%.18i %.24j %.10T %.12M %.35R" \
    || true
