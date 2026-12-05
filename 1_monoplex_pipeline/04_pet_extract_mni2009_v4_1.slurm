#!/bin/bash
#SBATCH --job-name=PET116V4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01

PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"

MAN="$BASE/derivatives/monoplex/manifest/04_pet_mni2009_v4_1_tasks.tsv"

ATLAS="$BASE/derivatives/monoplex/pet_mni2009_v4_1/atlas/atlas116_space-MNI152NLin2009cAsym_res-02.nii.gz"

ATLASTSV="$BASE/atlases/custom/atlas_schaefer100-17N_TianS1-16_merged/atlas_schaefer100-17N_TianS1-16_merged.tsv"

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

[[ -n "$SUB" ]] || {
    echo "STOP — empty manifest row"
    exit 10
}

OUT="$PRE/$SUB/$SES/monoplex/pet_mni2009_v4_1"

mkdir -p "$OUT"

"$PY" - \
    "$SUB" \
    "$SES" \
    "$GROUP" \
    "$PET_MNI" \
    "$PET_T1" \
    "$ASEG" \
    "$ATLAS" \
    "$ATLASTSV" \
    "$OUT" <<'PET_PY_EOF'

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


# ------------------------------------------------------------
# PET data
# ------------------------------------------------------------

mni_img, pet_mni = load3d(
    PET_MNI
)

t1_img, pet_t1 = load3d(
    PET_T1
)


# ------------------------------------------------------------
# Consistent cerebellar reference for ALL 228 scans.
#
# FreeSurfer aseg:
#   7  Left cerebellar WM
#   8  Left cerebellar cortex
#  46  Right cerebellar WM
#  47  Right cerebellar cortex
# ------------------------------------------------------------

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
        f"Too few cerebellar PET voxels: "
        f"{ref_values.size}"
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


# ------------------------------------------------------------
# MNI2009 atlas -> exact PET MNI grid
# ------------------------------------------------------------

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
).astype(np.int16)

present = {
    int(x)
    for x in np.unique(atlas)
    if x > 0
}

missing = sorted(
    set(range(1,117))
    - present
)

if missing:
    raise RuntimeError(
        f"Missing atlas nodes in PET grid: {missing}"
    )


# ------------------------------------------------------------
# SUVR + regional extraction
# ------------------------------------------------------------

suvr = (
    pet_mni
    / ref_mean
)

lut = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if (
    len(lut) != 116
    or lut["roi"]
        .astype(int)
        .tolist()
        != list(range(1,117))
):
    raise RuntimeError(
        "Atlas LUT is not exact ROI 1..116."
    )

rows = []

for _, r in lut.iterrows():

    roi = int(
        r["roi"]
    )

    mask = (
        (atlas == roi)
        & np.isfinite(suvr)
        & (pet_mni > 0)
    )

    values = suvr[
        mask
    ]

    if values.size == 0:
        raise RuntimeError(
            f"ROI {roi}: zero positive PET voxels"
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
            int(values.size),
        "mean_suvr":
            float(values.mean()),
    })


roi = pd.DataFrame(
    rows
)

if len(roi) != 116:
    raise RuntimeError(
        f"Expected 116 ROIs; got {len(roi)}"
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

if roi["n_voxels"].min() < 20:
    raise RuntimeError(
        f"Smallest ROI only "
        f"{roi['n_voxels'].min()} voxels"
    )


# ------------------------------------------------------------
# SAVE ONLY AFTER COMPLETE PASS
# ------------------------------------------------------------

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
    OUT / "suvr_cerebellar_reference.nii.gz",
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
        "PET_MNI2009_V4_1",
    "status":
        "PASS_RAW_PET_V4_1",
}

(
    OUT / "qc_raw.json"
).write_text(
    json.dumps(qc, indent=2)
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
    "normalization":
        (
            "subject T1w PET divided by "
            "mean bilateral cerebellar cortex "
            "+ white matter uptake; same scalar "
            "applied to MNI PET"
        ),
    "reference_labels":
        cereb_labels,
    "regional_extraction":
        "MNI152NLin2009cAsym common-space atlas",
    "status":
        "PASS_RAW_PET_V4_1",
}

(
    OUT / "provenance_raw.json"
).write_text(
    json.dumps(prov, indent=2)
    + "\n"
)

print(
    f"PASS {SUB} {SES} "
    f"nodes=116 "
    f"minvox={roi['n_voxels'].min()} "
    f"ref={ref_mean:.6f}"
)

PET_PY_EOF
