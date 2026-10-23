#!/bin/bash
set -euo pipefail

# ======================================================================
# PREVDEMALS — FDG PET MONOPLEX
#
# Stage 1:
#   PET whole-cerebellum SUVR + 116 regional values
#
# Stage 2:
#   Session-specific HC Huang 2020 individual metabolic networks
#
# Cross-sectional:
#   M000 / M016 / M032 processed separately
#
# Expected PET visits:
#   M000 = 81
#   M016 = 77
#   M032 = 70
#   TOTAL = 228
# ======================================================================


# ======================================================================
# PATHS
# ======================================================================

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01

PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"

COHORT="$BASE/derivatives/stats/cohort_tables/01_PREVDEMALS_crosssectional_subject_session_cohort.csv"

ATLASDIR="$BASE/atlases/custom/atlas_schaefer100-17N_TianS1-16_merged"

ATLAS="$ATLASDIR/atlas_schaefer100-17N_TianS1-16_merged.nii.gz"

ATLASTSV="$ATLASDIR/atlas_schaefer100-17N_TianS1-16_merged.tsv"

WORKROOT="$BASE/work/monoplex/pet"

MAN="$BASE/derivatives/monoplex/manifest/05_pet_tasks.tsv"

LOG="$BASE/derivatives/monoplex/logs/pet"

CODE="$BASE/code/multiplex/1_monoplex_pipeline"

WORKER="$CODE/04_pet_extract.slurm"

NETWORK="$CODE/04_pet_huang_networks.slurm"


mkdir -p \
    "$WORKROOT" \
    "$LOG" \
    "$CODE" \
    "$(dirname "$MAN")"


# ======================================================================
# SOFTWARE
# ======================================================================

module purge
module load FSL/6.0.7.19
module load ANTs/2.5.4
hash -r

export FSLOUTPUTTYPE=NIFTI_GZ

for X in \
    fslmaths \
    antsRegistrationSyNQuick.sh \
    antsApplyTransforms
do

    command -v "$X" >/dev/null || {
        echo "STOP — missing $X"
        exit 1
    }

done


[[ -s "$ATLAS" ]] || {
    echo "STOP — atlas missing"
    exit 2
}

[[ -s "$ATLASTSV" ]] || {
    echo "STOP — atlas TSV missing"
    exit 2
}


# ======================================================================
# 1. BUILD EXACT PET TASK LIST
# ======================================================================

echo
echo "======================================================================"
echo "BUILD PET TASK LIST"
echo "======================================================================"


"$PY" - "$BASE" "$COHORT" "$MAN" <<'PY'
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
    )

    ses0 = str(
        r["imaging_session"]
    )

    ses = "ses-" + ses0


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


    pets = list(
        petdir.glob(
            f"{sub}_{ses}_trc-FDG_run-1_"
            "space-T1w_desc-preproc_pet.nii.gz"
        )
    )


    # Native-space fMRIPrep T1.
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
                str(r["analysis_group"]),

            "pet":
                str(pets[0]),

            "t1":
                str(t1s[0]),

            "t1mask":
                str(masks[0]),

            "gtm_dseg":
                str(dsegs[0]),

            "gtm_tsv":
                str(dseg_tsvs[0]),
        })

    else:

        missing.append({
            "subject":
                sub,

            "session":
                ses,

            "analysis_group":
                str(r["analysis_group"]),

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


x = pd.DataFrame(rows)

x = (
    x.sort_values(
        [
            "session",
            "subject",
        ]
    )
    .reset_index(drop=True)
)


x.to_csv(
    MAN,
    sep="\t",
    index=False,
)


print("PET READY =", len(x))

print()

print(
    x["session"]
    .value_counts()
    .sort_index()
)


print()
print("NOT PET READY:")

if missing:

    print(
        pd.DataFrame(
            missing
        ).to_string(
            index=False
        )
    )

else:

    print("NONE")


expected = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 70,
}


observed = (
    x["session"]
    .value_counts()
    .to_dict()
)


if len(x) != 228:

    raise RuntimeError(
        f"Expected 228 PET visits; got {len(x)}"
    )


if observed != expected:

    raise RuntimeError(
        f"Expected {expected}; got {observed}"
    )


print()
print("PASS — EXACT 228 PET TASKS.")

PY


# ======================================================================
# 2. WRITE PET RAW-EXTRACTION WORKER
# ======================================================================

cat > "$WORKER" <<'SLURM'
#!/bin/bash

#SBATCH --job-name=PET116
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00

set -euo pipefail


BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01

PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"

MAN="$BASE/derivatives/monoplex/manifest/05_pet_tasks.tsv"

ATLASDIR="$BASE/atlases/custom/atlas_schaefer100-17N_TianS1-16_merged"

ATLAS="$ATLASDIR/atlas_schaefer100-17N_TianS1-16_merged.nii.gz"

ATLASTSV="$ATLASDIR/atlas_schaefer100-17N_TianS1-16_merged.tsv"

WORKROOT="$BASE/work/monoplex/pet"


module purge
module load FSL/6.0.7.19
module load ANTs/2.5.4
hash -r

export FSLOUTPUTTYPE=NIFTI_GZ

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-4}"

export ANTS_RANDOM_SEED=1


# ======================================================================
# TASK ROW
# ======================================================================

LINE=$(
    sed -n \
        "$((SLURM_ARRAY_TASK_ID + 1))p" \
        "$MAN"
)


IFS=$'\t' read -r \
    SUB \
    SES \
    GROUP \
    PET \
    T1 \
    T1MASK \
    GTM_DSEG \
    GTM_TSV \
    <<< "$LINE"


[[ -n "$SUB" ]] || {
    echo "STOP — empty subject"
    exit 10
}


OUT="$PRE/$SUB/$SES/monoplex/pet"

WORK="$WORKROOT/tasks/$SUB/$SES"


mkdir -p \
    "$OUT" \
    "$WORK"


echo "======================================================================"
echo "PET RAW SUVR EXTRACTION"
echo "======================================================================"

echo "subject = $SUB"
echo "session = $SES"
echo "group   = $GROUP"

echo
echo "PET      = $PET"
echo "T1       = $T1"
echo "T1 MASK  = $T1MASK"
echo "GTM DSEG = $GTM_DSEG"
echo "GTM TSV  = $GTM_TSV"


# ======================================================================
# IDEMPOTENT PASS
# ======================================================================

if [[ \
    -s "$OUT/roi_suvr.tsv" \
    && -s "$OUT/qc_raw.json" \
]]
then

    STATUS=$(
        "$PY" - \
            "$OUT/qc_raw.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    q = json.load(f)

print(q.get("status", ""))
PY
    )


    if [[ "$STATUS" == "PASS_RAW_PET" ]]; then

        echo
        echo "SKIP — existing PASS_RAW_PET."

        exit 0

    fi

fi


# ======================================================================
# A. REGISTER PROJECT FSL-MNI SPACE -> SUBJECT T1
# ======================================================================

MNI="$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz"

MNIMASK="$WORK/MNI152_T1_2mm_brain_mask.nii.gz"

PFX="$WORK/${SUB}_${SES}_from-FSLMNI_to-T1_"

AFF="${PFX}0GenericAffine.mat"

WARP="${PFX}1Warp.nii.gz"

ATLAS_T1="$WORK/${SUB}_${SES}_space-T1_atlas116.nii.gz"


if [[ ! -s "$MNIMASK" ]]; then

    fslmaths \
        "$MNI" \
        -bin \
        "$MNIMASK"

fi


if [[ \
    ! -s "$AFF" \
    || ! -s "$WARP" \
]]
then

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
    echo "STOP — MNI->T1 affine missing"
    exit 20
}


[[ -s "$WARP" ]] || {
    echo "STOP — MNI->T1 warp missing"
    exit 20
}


if [[ ! -s "$ATLAS_T1" ]]; then

    antsApplyTransforms \
        -d 3 \
        -i "$ATLAS" \
        -r "$T1" \
        -o "$ATLAS_T1" \
        -n GenericLabel \
        -t "$WARP" \
        -t "$AFF"

fi


[[ -s "$ATLAS_T1" ]] || {
    echo "STOP — T1 atlas missing"
    exit 21
}


# ======================================================================
# B. WHOLE-CEREBELLUM SUVR + 116 ROI EXTRACTION
# ======================================================================

"$PY" - \
    "$SUB" \
    "$SES" \
    "$GROUP" \
    "$PET" \
    "$ATLAS_T1" \
    "$ATLASTSV" \
    "$GTM_DSEG" \
    "$GTM_TSV" \
    "$OUT" <<'PY'

from pathlib import Path

import json
import sys

import nibabel as nib
from nibabel.processing import resample_from_to

import numpy as np
import pandas as pd


SUB = sys.argv[1]
SES = sys.argv[2]
GROUP = sys.argv[3]

PET = Path(sys.argv[4])
ATLAS_T1 = Path(sys.argv[5])
ATLASTSV = Path(sys.argv[6])

GTM_DSEG = Path(sys.argv[7])
GTM_TSV = Path(sys.argv[8])

OUT = Path(sys.argv[9])


# ----------------------------------------------------------------------
# PET
# ----------------------------------------------------------------------

pet_img = nib.load(
    str(PET)
)

pet = pet_img.get_fdata(
    dtype=np.float64
)


if pet.ndim == 4:

    if pet.shape[3] == 1:

        pet = pet[..., 0]

    else:

        raise RuntimeError(
            "Expected static FDG PET; "
            f"found shape {pet.shape}"
        )


if pet.ndim != 3:

    raise RuntimeError(
        f"Unexpected PET shape: {pet.shape}"
    )


if not np.isfinite(
    pet
).any():

    raise RuntimeError(
        "PET contains no finite data."
    )


target = (
    pet.shape,
    pet_img.affine,
)


# ----------------------------------------------------------------------
# RESAMPLE 116 ATLAS -> EXACT PET GRID
# ----------------------------------------------------------------------

atlas_img = nib.load(
    str(ATLAS_T1)
)


atlas_pet_img = resample_from_to(
    atlas_img,
    target,
    order=0,
)


atlas_pet = np.rint(
    atlas_pet_img.get_fdata()
).astype(
    np.int16
)


# ----------------------------------------------------------------------
# RESAMPLE PETPREP GTM SEGMENTATION -> EXACT PET GRID
# ----------------------------------------------------------------------

gtm_img = nib.load(
    str(GTM_DSEG)
)


gtm_pet_img = resample_from_to(
    gtm_img,
    target,
    order=0,
)


gtm = np.rint(
    gtm_pet_img.get_fdata()
).astype(
    np.int32
)


# ----------------------------------------------------------------------
# FIND WHOLE-CEREBELLUM LABEL IDS FROM PETPREP TSV
# ----------------------------------------------------------------------

tab = pd.read_csv(
    GTM_TSV,
    sep="\t",
)


required_names = {
    "Left-Cerebellum-White-Matter",
    "Left-Cerebellum-Cortex",
    "Right-Cerebellum-White-Matter",
    "Right-Cerebellum-Cortex",
    "Vermis",
}


# Find a string column containing our structure names.
name_col = None

for c in tab.columns:

    vals = set(
        tab[c]
        .astype(str)
        .str.strip()
    )

    if len(
        required_names
        & vals
    ) >= 4:

        name_col = c
        break


if name_col is None:

    raise RuntimeError(
        "Could not identify GTM structure-name "
        f"column. Columns: {tab.columns.tolist()}"
    )


# Find numeric label/index column by matching actual segmentation values.
present_gtm = set(
    int(x)
    for x in np.unique(gtm)
)


index_col = None

best_overlap = -1


for c in tab.columns:

    if c == name_col:
        continue

    z = pd.to_numeric(
        tab[c],
        errors="coerce",
    )

    vals = set(
        int(x)
        for x in z.dropna()
    )

    overlap = len(
        vals
        & present_gtm
    )

    if overlap > best_overlap:

        best_overlap = overlap
        index_col = c


if index_col is None:

    raise RuntimeError(
        "Could not identify GTM numeric label column."
    )


names = (
    tab[name_col]
    .astype(str)
    .str.strip()
)


cereb_rows = tab[
    names.isin(
        required_names
    )
].copy()


found_names = set(
    cereb_rows[
        name_col
    ]
    .astype(str)
    .str.strip()
)


missing_names = (
    required_names
    - found_names
)


if missing_names:

    raise RuntimeError(
        "Whole-cerebellum GTM structures "
        f"missing: {sorted(missing_names)}"
    )


cereb_ids = (
    pd.to_numeric(
        cereb_rows[
            index_col
        ],
        errors="raise",
    )
    .astype(int)
    .tolist()
)


cereb_mask = np.isin(
    gtm,
    cereb_ids,
)


n_cereb = int(
    np.count_nonzero(
        cereb_mask
    )
)


if n_cereb < 100:

    raise RuntimeError(
        f"Whole-cerebellum mask too small: "
        f"{n_cereb} voxels"
    )


ref_values = pet[
    cereb_mask
    & np.isfinite(pet)
]


if ref_values.size < 100:

    raise RuntimeError(
        "Too few finite cerebellar PET voxels."
    )


ref_mean = float(
    np.mean(
        ref_values
    )
)


if (
    not np.isfinite(ref_mean)
    or ref_mean <= 0
):

    raise RuntimeError(
        f"Invalid whole-cerebellum mean: "
        f"{ref_mean}"
    )


# ----------------------------------------------------------------------
# SUVR
# ----------------------------------------------------------------------

suvr = (
    pet
    / ref_mean
)


# ----------------------------------------------------------------------
# CANONICAL 116-NODE TABLE
# ----------------------------------------------------------------------

atlas_info = pd.read_csv(
    ATLASTSV,
    sep="\t",
)


if len(atlas_info) != 116:

    raise RuntimeError(
        f"Expected 116 atlas rows; "
        f"got {len(atlas_info)}"
    )


if (
    atlas_info["roi"]
    .astype(int)
    .tolist()
    != list(range(1,117))
):

    raise RuntimeError(
        "Atlas ROI order != 1..116"
    )


present_atlas = set(
    int(x)
    for x in np.unique(
        atlas_pet
    )
    if x > 0
)


missing_nodes = [
    i
    for i in range(1,117)
    if i not in present_atlas
]


if missing_nodes:

    raise RuntimeError(
        "Atlas labels missing in PET grid: "
        f"{missing_nodes}"
    )


# ----------------------------------------------------------------------
# EXTRACT REGIONAL SUVR
# ----------------------------------------------------------------------

rows = []


for _, r in atlas_info.iterrows():

    roi = int(
        r["roi"]
    )

    mask = (
        atlas_pet
        == roi
    )


    values = suvr[
        mask
        & np.isfinite(suvr)
    ]


    if values.size == 0:

        raise RuntimeError(
            f"ROI {roi} has no PET voxels."
        )


    mean_suvr = float(
        np.mean(
            values
        )
    )


    rows.append({
        "roi":
            roi,

        "label":
            r["label"],

        "source":
            r["source"],

        "structure":
            r["structure"],

        "hemisphere":
            r["hemisphere"],

        "network":
            r["network"],

        "n_voxels":
            int(
                values.size
            ),

        "mean_suvr":
            mean_suvr,
    })


roi = pd.DataFrame(
    rows
)


if len(roi) != 116:

    raise RuntimeError(
        "ROI extraction did not produce 116 nodes."
    )


if not np.isfinite(
    roi["mean_suvr"]
).all():

    raise RuntimeError(
        "Non-finite ROI SUVR values."
    )


if (
    roi["mean_suvr"] <= 0
).any():

    raise RuntimeError(
        "Non-positive ROI SUVR values."
    )


# ----------------------------------------------------------------------
# SAVE
# ----------------------------------------------------------------------

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


roi.to_csv(
    OUT
    / "roi_suvr.tsv",
    sep="\t",
    index=False,
)


pd.DataFrame(
    [{
        "subject":
            SUB,

        "session":
            SES,

        "analysis_group":
            GROUP,

        "whole_cerebellum_mean":
            ref_mean,

        "whole_cerebellum_voxels":
            n_cereb,

        "gtm_name_column":
            name_col,

        "gtm_index_column":
            index_col,

        "gtm_cerebellum_ids":
            ",".join(
                str(x)
                for x in cereb_ids
            ),
    }]
).to_csv(
    OUT
    / "reference_region.tsv",
    sep="\t",
    index=False,
)


# Save SUVR image
suvr_img = nib.Nifti1Image(
    suvr.astype(
        np.float32
    ),
    pet_img.affine,
    pet_img.header,
)


nib.save(
    suvr_img,
    OUT
    / "suvr_whole_cerebellum.nii.gz",
)


qc = {
    "subject":
        SUB,

    "session":
        SES,

    "analysis_group":
        GROUP,

    "n_nodes":
        116,

    "reference_region":
        "whole cerebellum",

    "reference_structures":
        sorted(
            required_names
        ),

    "reference_mean":
        ref_mean,

    "reference_voxels":
        n_cereb,

    "roi_min_voxels":
        int(
            roi["n_voxels"].min()
        ),

    "roi_max_voxels":
        int(
            roi["n_voxels"].max()
        ),

    "roi_min_suvr":
        float(
            roi["mean_suvr"].min()
        ),

    "roi_max_suvr":
        float(
            roi["mean_suvr"].max()
        ),

    "status":
        "PASS_RAW_PET",
}


(
    OUT
    / "qc_raw.json"
).write_text(
    json.dumps(
        qc,
        indent=2,
    )
    + "\n"
)


(
    OUT
    / "provenance_raw.json"
).write_text(
    json.dumps(
        {
            "subject":
                SUB,

            "session":
                SES,

            "pet_source":
                str(PET),

            "atlas_source":
                str(ATLAS_T1),

            "atlas_lookup":
                str(ATLASTSV),

            "gtm_segmentation":
                str(GTM_DSEG),

            "reference":
                (
                    "PETPrep GTM whole cerebellum: "
                    "bilateral cerebellar cortex + "
                    "bilateral cerebellar white matter "
                    "+ vermis"
                ),

            "normalization":
                "regional FDG uptake / mean whole-cerebellum uptake",
        },
        indent=2,
    )
    + "\n"
)


print(
    f"PASS {SUB} {SES} "
    f"ref={ref_mean:.6f} "
    f"cereb_vox={n_cereb} "
    f"nodes=116"
)

PY


echo
echo "======================================================================"
echo "PASS RAW PET $SUB $SES"
echo "======================================================================"

SLURM


chmod 750 \
    "$WORKER"


# ======================================================================
# 3. WRITE HUANG NETWORK BUILDER
#
# Runs only after ALL raw PET extraction tasks succeed.
# ======================================================================

cat > "$NETWORK" <<'SLURM'
#!/bin/bash

#SBATCH --job-name=PETHUANG
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail


BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01

PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"

MAN="$BASE/derivatives/monoplex/manifest/05_pet_tasks.tsv"

ATLASTSV="$BASE/atlases/custom/atlas_schaefer100-17N_TianS1-16_merged/atlas_schaefer100-17N_TianS1-16_merged.tsv"

GROUPROOT="$BASE/derivatives/monoplex/pet"


mkdir -p \
    "$GROUPROOT"


"$PY" - \
    "$PRE" \
    "$MAN" \
    "$ATLASTSV" \
    "$GROUPROOT" <<'PY'

from pathlib import Path

import json
import sys

import numpy as np
import pandas as pd


PRE = Path(sys.argv[1])

MAN = Path(sys.argv[2])

ATLASTSV = Path(
    sys.argv[3]
)

GROUPROOT = Path(
    sys.argv[4]
)


tasks = pd.read_csv(
    MAN,
    sep="\t",
)


atlas = pd.read_csv(
    ATLASTSV,
    sep="\t",
)


assert len(atlas) == 116

assert (
    atlas["roi"]
    .astype(int)
    .tolist()
    == list(range(1,117))
)


all_status = []


for ses in [
    "ses-M000",
    "ses-M016",
    "ses-M032",
]:

    s = tasks[
        tasks["session"]
        == ses
    ].copy()


    vectors = []

    meta = []


    for _, r in s.iterrows():

        sub = str(
            r["subject"]
        )

        group = str(
            r["analysis_group"]
        )


        p = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet"
            / "roi_suvr.tsv"
        )


        if not p.exists():

            raise RuntimeError(
                f"Missing PET ROI file: {p}"
            )


        d = pd.read_csv(
            p,
            sep="\t",
        )


        if (
            len(d) != 116
            or
            d["roi"]
            .astype(int)
            .tolist()
            != list(range(1,117))
        ):

            raise RuntimeError(
                f"Bad node ordering: {p}"
            )


        x = (
            d["mean_suvr"]
            .to_numpy(
                dtype=float
            )
        )


        if not np.isfinite(
            x
        ).all():

            raise RuntimeError(
                f"Non-finite SUVR: {p}"
            )


        vectors.append(
            x
        )

        meta.append({
            "subject":
                sub,

            "group":
                group,
        })


    X = np.vstack(
        vectors
    )


    meta = pd.DataFrame(
        meta
    )


    hc_mask = (
        meta["group"]
        == "HC"
    ).to_numpy()


    Xhc = X[
        hc_mask
    ]


    expected_hc = {
        "ses-M000": 33,
        "ses-M016": 31,
        "ses-M032": 28,
    }[ses]


    if Xhc.shape[0] != expected_hc:

        raise RuntimeError(
            f"{ses}: expected {expected_hc} HC, "
            f"got {Xhc.shape[0]}"
        )


    # ================================================================
    # Huang et al. 2020 reference quantities
    # ================================================================

    mu = np.mean(
        Xhc,
        axis=0,
    )


    # Sample standard deviation of HC regional SUVR.
    sd = np.std(
        Xhc,
        axis=0,
        ddof=1,
    )


    if (
        not np.isfinite(sd).all()
        or np.any(sd <= 0)
    ):

        bad = np.where(
            (~np.isfinite(sd))
            | (sd <= 0)
        )[0] + 1

        raise RuntimeError(
            f"{ses}: invalid HC SD nodes "
            f"{bad.tolist()}"
        )


    M_HC = np.corrcoef(
        Xhc,
        rowvar=False,
    )


    if (
        M_HC.shape
        != (116,116)
        or
        not np.isfinite(
            M_HC
        ).all()
    ):

        raise RuntimeError(
            f"{ses}: invalid HC correlation matrix"
        )


    if not np.allclose(
        M_HC,
        M_HC.T,
        atol=1e-12,
    ):

        raise RuntimeError(
            f"{ses}: HC matrix asymmetric"
        )


    # ================================================================
    # Save group reference
    # ================================================================

    gout = (
        GROUPROOT
        / ses
    )

    gout.mkdir(
        parents=True,
        exist_ok=True,
    )


    np.save(
        gout
        / "hc_correlation.npy",
        M_HC,
    )


    pd.DataFrame({
        "roi":
            atlas["roi"].astype(int),

        "label":
            atlas["label"],

        "hc_mean_suvr":
            mu,

        "hc_sd_suvr":
            sd,
    }).to_csv(
        gout
        / "hc_reference.tsv",
        sep="\t",
        index=False,
    )


    # ================================================================
    # Individual Huang networks
    # ================================================================

    for row_i, r in meta.iterrows():

        sub = str(
            r["subject"]
        )

        group = str(
            r["group"]
        )

        x = X[
            row_i
        ]


        delta = (
            x
            - mu
        )


        # Huang 2020 Eq. 2:
        #
        # sp(i,j) = sqrt((si^2 + sj^2)/2)
        #
        # ESD(i,j) =
        # |(xi-mui) - (xj-muj)| / sp(i,j)

        sp = np.sqrt(
            (
                sd[:, None] ** 2
                +
                sd[None, :] ** 2
            )
            / 2.0
        )


        ESD = (
            np.abs(
                delta[:, None]
                -
                delta[None, :]
            )
            / sp
        )


        # Huang Eq. 3.
        #
        # Algebraically identical to tanh(ESD),
        # but this avoids exp overflow.

        R = np.tanh(
            ESD
        )


        # Weight matrix.
        W = (
            1.0
            - R
        )


        # Huang Eq. 4.
        M = (
            W
            * M_HC
        )


        if not np.allclose(
            M,
            M.T,
            atol=1e-12,
        ):

            raise RuntimeError(
                f"{sub}/{ses}: asymmetric Huang matrix"
            )


        if not np.isfinite(
            M
        ).all():

            raise RuntimeError(
                f"{sub}/{ses}: non-finite Huang matrix"
            )


        # ------------------------------------------------------------
        # Native Huang matrix retains its correlation diagonal (=1)
        # and signed HC correlations.
        # ------------------------------------------------------------

        native = M.copy()


        # ------------------------------------------------------------
        # Non-negative multiplex representation:
        #
        # Huang's graph analysis retained positive correlations above
        # a positive threshold. Therefore negative HC correlations are
        # NOT converted into positive similarity.
        #
        # Positive part only, diagonal removed.
        # ------------------------------------------------------------

        integration = np.clip(
            native,
            0.0,
            None,
        )


        np.fill_diagonal(
            integration,
            0.0,
        )


        out = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet"
        )


        np.save(
            out
            / "adjacency_huang_native.npy",
            native,
        )


        np.save(
            out
            / "multiverse_input_positive.npy",
            integration,
        )


        qc = {
            "subject":
                sub,

            "session":
                ses,

            "analysis_group":
                group,

            "reference_group":
                "HC",

            "n_reference_controls":
                int(
                    Xhc.shape[0]
                ),

            "method":
                "Huang et al. 2020 individual metabolic network",

            "native_shape":
                list(
                    native.shape
                ),

            "native_symmetric":
                bool(
                    np.allclose(
                        native,
                        native.T,
                        atol=1e-12,
                    )
                ),

            "native_min":
                float(
                    native.min()
                ),

            "native_max":
                float(
                    native.max()
                ),

            "integration_transform":
                "positive part of Huang matrix; diagonal=0",

            "integration_min":
                float(
                    integration.min()
                ),

            "integration_max":
                float(
                    integration.max()
                ),

            "status":
                "PASS_PET_MONOPLEX",
        }


        (
            out
            / "qc.json"
        ).write_text(
            json.dumps(
                qc,
                indent=2,
            )
            + "\n"
        )


        (
            out
            / "provenance.json"
        ).write_text(
            json.dumps(
                {
                    "subject":
                        sub,

                    "session":
                        ses,

                    "method_reference":
                        (
                            "Huang S-Y et al. "
                            "Front Neurosci. "
                            "2020;14:344. "
                            "doi:10.3389/fnins.2020.00344"
                        ),

                    "reference_group":
                        (
                            "session-specific healthy controls"
                        ),

                    "n_reference_controls":
                        int(
                            Xhc.shape[0]
                        ),

                    "formula":
                        (
                            "sp=sqrt((si^2+sj^2)/2); "
                            "ESD=abs((xi-mui)-(xj-muj))/sp; "
                            "R=tanh(ESD); W=1-R; "
                            "M=W*M_HC"
                        ),

                    "whole_cerebellum_normalization":
                        True,

                    "native_output":
                        "adjacency_huang_native.npy",

                    "multiverse_output":
                        "multiverse_input_positive.npy",
                },
                indent=2,
            )
            + "\n"
        )


        all_status.append({
            "subject":
                sub,

            "session":
                ses,

            "analysis_group":
                group,

            "pet_monoplex_ready":
                True,
        })


    print(
        f"{ses}: "
        f"N={len(s)} "
        f"HC={Xhc.shape[0]} "
        "PASS"
    )


status = pd.DataFrame(
    all_status
)


status.to_csv(
    GROUPROOT
    / "pet_monoplex_status.csv",
    index=False,
)


print()
print(
    status.groupby(
        [
            "session",
            "analysis_group",
        ]
    )
    .size()
)


print()
print(
    "PASS — ALL PET MONOPLEX "
    "NETWORKS GENERATED."
)

PY

SLURM


chmod 750 \
    "$NETWORK"


# ======================================================================
# 4. PILOT RAW PET EXTRACTION
# ======================================================================

N=$(
    "$PY" - "$MAN" <<'PY'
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
PY
)


[[ "$N" -eq 228 ]] || {
    echo "STOP — expected 228 PET tasks, got $N"
    exit 30
}


echo
echo "======================================================================"
echo "SUBMIT PET PILOT"
echo "======================================================================"


PILOT=$(
    sbatch \
        --parsable \
        --array=1 \
        --output="$LOG/pet_%A_%a.out" \
        --error="$LOG/pet_%A_%a.err" \
        "$WORKER"
)


PILOT_ID="${PILOT%%;*}"


# ======================================================================
# 5. FULL PET RAW ARRAY AFTER PILOT SUCCESS
# ======================================================================

FULL=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$PILOT_ID" \
        --array=1-"$N"%20 \
        --output="$LOG/pet_%A_%a.out" \
        --error="$LOG/pet_%A_%a.err" \
        "$WORKER"
)


FULL_ID="${FULL%%;*}"


# ======================================================================
# 6. HUANG NETWORKS AFTER ENTIRE RAW ARRAY SUCCEEDS
# ======================================================================

NET=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$FULL_ID" \
        --output="$LOG/pet_huang_%j.out" \
        --error="$LOG/pet_huang_%j.err" \
        "$NETWORK"
)


NET_ID="${NET%%;*}"


echo
echo "======================================================================"
echo "PET MONOPLEX PIPELINE QUEUED"
echo "======================================================================"

echo
echo "PET_PILOT=$PILOT_ID"
echo "PET_FULL_ARRAY=$FULL_ID"
echo "PET_HUANG_NETWORK_JOB=$NET_ID"
echo "PET_TASKS=$N"

echo
echo "Dependencies:"
echo "  $FULL_ID afterok:$PILOT_ID"
echo "  $NET_ID afterok:$FULL_ID"

echo
echo "Current queue:"
echo

squeue \
    -j "$PILOT_ID,$FULL_ID,$NET_ID" \
    -o "%.18i %.24j %.10T %.12M %.35R" \
    || true

echo
echo "======================================================================"
echo "PILOT CHECK COMMANDS"
echo "======================================================================"

echo
echo "sacct -j $PILOT_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS"

echo
echo "cat $LOG/pet_${PILOT_ID}_1.out"

echo
echo "cat $LOG/pet_${PILOT_ID}_1.err"

