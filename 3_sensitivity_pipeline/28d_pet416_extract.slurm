#!/bin/bash
#SBATCH --job-name=PET416
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
PRE="$ROOT/preprocessed"

MAN="$ROOT/manifests/28d_pet416_tasks.tsv"

ATLAS="$ROOT/atlas/atlas416_space-MNI152NLin2009cAsym_res-02.nii.gz"

ATLASTSV="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged/atlas_schaefer400-17N_TianS1-16_merged.tsv"

LINE=$(
    sed -n \
        "$((SLURM_ARRAY_TASK_ID + 1))p" \
        "$MAN"
)

IFS=$'\t' read -r \
    SUB \
    SES \
    GROUP \
    PET_MNI \
    PET_T1 \
    ASEG \
    <<< "$LINE"

[[ -n "$SUB" && -n "$SES" ]] || {
    echo "STOP — empty manifest row"
    exit 10
}

OUT="$PRE/$SUB/$SES/monoplex/pet"

mkdir -p "$OUT"

# Pilot outputs are reused by the full 228 array.
if [[ -s "$OUT/qc_raw.json" && -s "$OUT/roi_suvr.tsv" ]]; then

    OK=$(
        "$PY" - \
            "$OUT/qc_raw.json" \
            "$OUT/roi_suvr.tsv" <<'PYEOF'
import json
import sys

import pandas as pd

try:
    q = json.load(
        open(sys.argv[1])
    )

    d = pd.read_csv(
        sys.argv[2],
        sep="\t",
    )

    ok = (
        q.get("status")
        == "PASS_RAW_PET416_V4_1"
        and q.get("n_nodes") == 416
        and len(d) == 416
        and d["roi"].astype(int).tolist()
        == list(range(1,417))
    )

    print(
        "1" if ok else "0"
    )

except Exception:
    print("0")
PYEOF
    )

    if [[ "$OK" == "1" ]]; then
        echo "SKIP — existing PASS_RAW_PET416_V4_1"
        exit 0
    fi
fi

PRIMARY_REF="$BASE/derivatives/preprocessed/$SUB/$SES/monoplex/pet/reference_region.tsv"

"$PY" - \
    "$SUB" \
    "$SES" \
    "$GROUP" \
    "$PET_MNI" \
    "$PET_T1" \
    "$ASEG" \
    "$ATLAS" \
    "$ATLASTSV" \
    "$PRIMARY_REF" \
    "$OUT" <<'PYEOF'

from pathlib import Path
import json
import sys

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd


(
    SUB,
    SES,
    GROUP,
    PET_MNI,
    PET_T1,
    ASEG,
    ATLAS,
    ATLASTSV,
    PRIMARY_REF,
    OUT,
) = sys.argv[1:]

OUT = Path(OUT)


def load3d(path):

    img = nib.load(path)

    x = img.get_fdata(
        dtype=np.float64
    )

    if x.ndim == 4:

        if x.shape[3] != 1:
            raise RuntimeError(
                f"Unexpected 4D PET: {x.shape}"
            )

        x = x[...,0]

    if x.ndim != 3:
        raise RuntimeError(
            f"Expected 3D PET; got {x.shape}"
        )

    return img, x


# ------------------------------------------------------------------
# Exact primary V4.1 PET sources
# ------------------------------------------------------------------

mni_img, pet_mni = load3d(
    PET_MNI
)

t1_img, pet_t1 = load3d(
    PET_T1
)


# ------------------------------------------------------------------
# Exact primary V4.1 whole-cerebellum reference
# ------------------------------------------------------------------

aseg_img = nib.load(
    ASEG
)

aseg_t1_img = resample_from_to(
    aseg_img,
    (
        t1_img.shape[:3],
        t1_img.affine,
    ),
    order=0,
)

aseg = np.rint(
    aseg_t1_img.get_fdata()
).astype(np.int32)

cereb_labels = [
    7,
    8,
    46,
    47,
]

missing = [
    lab
    for lab in cereb_labels
    if not np.any(
        aseg == lab
    )
]

if missing:
    raise RuntimeError(
        f"Missing cerebellar aseg labels: {missing}"
    )

cereb = np.isin(
    aseg,
    cereb_labels,
)

refmask = (
    cereb
    & np.isfinite(pet_t1)
    & (pet_t1 > 0)
)

ref_values = pet_t1[
    refmask
]

if ref_values.size < 100:
    raise RuntimeError(
        f"Too few cerebellar PET voxels: {ref_values.size}"
    )

ref_mean = float(
    ref_values.mean()
)

if (
    not np.isfinite(ref_mean)
    or ref_mean <= 0
):
    raise RuntimeError(
        f"Invalid cerebellar reference: {ref_mean}"
    )


# ------------------------------------------------------------------
# Crucial sensitivity check:
# reference normalization MUST reproduce canonical primary exactly.
# ------------------------------------------------------------------

primary_ref = pd.read_csv(
    PRIMARY_REF,
    sep="\t",
)

if len(primary_ref) != 1:
    raise RuntimeError(
        f"Invalid primary reference table: {PRIMARY_REF}"
    )

primary_ref_mean = float(
    primary_ref.iloc[0][
        "reference_mean"
    ]
)

ref_error = abs(
    ref_mean
    - primary_ref_mean
)

ref_tolerance = max(
    1e-8,
    abs(primary_ref_mean)
    * 1e-10,
)

if ref_error > ref_tolerance:
    raise RuntimeError(
        f"{SUB}/{SES}: PET416 reference does not "
        f"reproduce primary V4.1; "
        f"primary={primary_ref_mean}, "
        f"new={ref_mean}, "
        f"error={ref_error}"
    )


# ------------------------------------------------------------------
# Atlas416 MNI2009 -> exact PET MNI grid
# ------------------------------------------------------------------

atlas_img = nib.load(
    ATLAS
)

atlas_pet_img = resample_from_to(
    atlas_img,
    (
        mni_img.shape[:3],
        mni_img.affine,
    ),
    order=0,
)

atlas = np.rint(
    atlas_pet_img.get_fdata()
).astype(np.int32)

present = {
    int(x)
    for x in np.unique(atlas)
    if x > 0
}

missing = sorted(
    set(range(1,417))
    - present
)

if missing:
    raise RuntimeError(
        f"Missing Atlas416 nodes in PET grid: {missing}"
    )


# ------------------------------------------------------------------
# Exact V4.1 SUVR regional extraction
# ------------------------------------------------------------------

suvr = (
    pet_mni
    / ref_mean
)

lut = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if (
    len(lut) != 416
    or lut["roi"]
        .astype(int)
        .tolist()
        != list(range(1,417))
):
    raise RuntimeError(
        "Atlas416 LUT is not exact ROI 1..416."
    )

rows = []

for _, r in lut.iterrows():

    roi_id = int(
        r["roi"]
    )

    mask = (
        (atlas == roi_id)
        & np.isfinite(suvr)
        & (pet_mni > 0)
    )

    values = suvr[
        mask
    ]

    if values.size == 0:
        raise RuntimeError(
            f"ROI {roi_id}: zero positive PET voxels"
        )

    rows.append({
        "roi":
            roi_id,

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
            int(values.size),

        "mean_suvr":
            float(
                values.mean()
            ),
    })


roi = pd.DataFrame(
    rows
)

if len(roi) != 416:
    raise RuntimeError(
        f"Expected 416 ROIs; got {len(roi)}"
    )

if not np.isfinite(
    roi["mean_suvr"]
).all():
    raise RuntimeError(
        "Non-finite regional SUVR."
    )

if (
    roi["mean_suvr"] <= 0
).any():
    raise RuntimeError(
        "Non-positive regional SUVR."
    )

# Keep the exact primary V4.1 minimum-voxel QC rule.
if roi["n_voxels"].min() < 20:
    raise RuntimeError(
        f"Smallest ROI only "
        f"{roi['n_voxels'].min()} voxels"
    )


# ------------------------------------------------------------------
# Write only after complete success
# ------------------------------------------------------------------

roi.to_csv(
    OUT / "roi_suvr.tsv",
    sep="\t",
    index=False,
)

pd.DataFrame([{
    "subject":
        SUB,

    "session":
        SES,

    "analysis_group":
        GROUP,

    "reference_region":
        (
            "bilateral cerebellar cortex "
            "and white matter"
        ),

    "reference_segmentation":
        "FreeSurfer aseg",

    "reference_labels":
        "7,8,46,47",

    "reference_space":
        "T1w",

    "reference_mean":
        ref_mean,

    "reference_voxels":
        int(ref_values.size),

    "primary_reference_mean":
        primary_ref_mean,

    "primary_reference_abs_error":
        ref_error,
}]).to_csv(
    OUT / "reference_region.tsv",
    sep="\t",
    index=False,
)

nib.save(
    nib.Nifti1Image(
        suvr.astype(np.float32),
        mni_img.affine,
        mni_img.header,
    ),
    OUT
    / "suvr_cerebellar_reference.nii.gz",
)

qc = {
    "subject":
        SUB,

    "session":
        SES,

    "analysis_group":
        GROUP,

    "n_nodes":
        416,

    "atlas":
        "Schaefer400-17N + Tian S1-16",

    "regional_space":
        "MNI152NLin2009cAsym",

    "reference_space":
        "T1w",

    "reference_region":
        (
            "bilateral cerebellar cortex "
            "and white matter"
        ),

    "reference_segmentation":
        "FreeSurfer aseg",

    "reference_labels":
        cereb_labels,

    "reference_mean":
        ref_mean,

    "reference_voxels":
        int(ref_values.size),

    "primary_reference_mean":
        primary_ref_mean,

    "primary_reference_abs_error":
        ref_error,

    "roi_min_voxels":
        int(
            roi["n_voxels"].min()
        ),

    "roi_median_voxels":
        float(
            roi["n_voxels"].median()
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

    "method":
        "PET_MNI2009_V4_1_ATLAS416",

    "primary_method":
        "PET_MNI2009_V4_1",

    "sensitivity_change":
        (
            "atlas node resolution only: "
            "Schaefer100+Tian16 -> Schaefer400+Tian16"
        ),

    "status":
        "PASS_RAW_PET416_V4_1",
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

prov = {
    "subject":
        SUB,

    "session":
        SES,

    "pet_mni_source":
        PET_MNI,

    "pet_t1w_source":
        PET_T1,

    "aseg_source":
        ASEG,

    "atlas_mni2009":
        ATLAS,

    "atlas_lookup":
        ATLASTSV,

    "normalization":
        (
            "identical primary PET V4.1 normalization: "
            "subject T1w PET divided by mean bilateral "
            "cerebellar cortex + white matter uptake; "
            "same scalar applied to MNI PET"
        ),

    "reference_labels":
        cereb_labels,

    "regional_extraction":
        "MNI152NLin2009cAsym common-space atlas",

    "sensitivity_change":
        "atlas resolution only",

    "status":
        "PASS_RAW_PET416_V4_1",
}

(
    OUT
    / "provenance_raw.json"
).write_text(
    json.dumps(
        prov,
        indent=2,
    )
    + "\n"
)

print(
    f"PASS PET416 {SUB} {SES} "
    f"nodes=416 "
    f"minvox={roi['n_voxels'].min()} "
    f"ref_error={ref_error:.12g}"
)
PYEOF
