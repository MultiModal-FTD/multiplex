#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
PRE="$ROOT/preprocessed"
LOG="$ROOT/logs/pet"
MANROOT="$ROOT/manifests"

PRIMARY_MAN="$BASE/derivatives/monoplex/manifest/04_pet_mni2009_v4_1_tasks.tsv"
MAN="$MANROOT/28d_pet416_tasks.tsv"

ATLAS="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged/atlas_schaefer400-17N_TianS1-16_merged.nii.gz"
ATLASTSV="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged/atlas_schaefer400-17N_TianS1-16_merged.tsv"

PRIMARY_BRIDGE_WORK="$BASE/work/monoplex/pet_mni2009_v4_1/template_bridge"

AFF="$PRIMARY_BRIDGE_WORK/from-FSLMNI152_to-MNI152NLin2009cAsym_0GenericAffine.mat"
WARP="$PRIMARY_BRIDGE_WORK/from-FSLMNI152_to-MNI152NLin2009cAsym_1Warp.nii.gz"

TARGET="$BASE/atlases/templateflow/MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"

BRIDGE="$CODE/28d_pet416_bridge.slurm"
WORKER="$CODE/28d_pet416_extract.slurm"
HUANG="$CODE/28d_pet416_huang.slurm"
QC="$CODE/28d_pet416_qc.slurm"

mkdir -p \
    "$CODE" \
    "$ROOT" \
    "$PRE" \
    "$LOG" \
    "$MANROOT" \
    "$ROOT/atlas" \
    "$ROOT/pet_huang_reference" \
    "$BASE/code/multiplex/run_snapshots"


###############################################################################
# 1. VERIFY PRIMARY V4.1 SOURCES
###############################################################################

echo
echo "======================================================================"
echo "1. VERIFY PRIMARY PET V4.1 SOURCES"
echo "======================================================================"

for F in \
    "$PRIMARY_MAN" \
    "$ATLAS" \
    "$ATLASTSV" \
    "$AFF" \
    "$WARP" \
    "$TARGET"
do
    [[ -s "$F" ]] || {
        echo "MISSING: $F"
        exit 2
    }
    echo "PRESENT: $F"
done


###############################################################################
# 2. FREEZE EXACT PRIMARY PET MANIFEST
###############################################################################

echo
echo "======================================================================"
echo "2. FREEZE EXACT 228-ROW PRIMARY PET V4.1 MANIFEST"
echo "======================================================================"

cp -p "$PRIMARY_MAN" "$MAN"

"$PY" - "$MAN" <<'PYEOF'
import pandas as pd
import sys

p = sys.argv[1]
d = pd.read_csv(p, sep="\t")

expected_cols = [
    "subject",
    "session",
    "analysis_group",
    "pet_mni",
    "pet_t1w",
    "aseg",
]

print("N       =", len(d))
print("COLUMNS =", d.columns.tolist())

if len(d) != 228:
    raise RuntimeError(
        f"Expected 228 primary PET V4.1 tasks; got {len(d)}"
    )

missing = [
    x for x in expected_cols
    if x not in d.columns
]

if missing:
    raise RuntimeError(
        f"Missing V4.1 manifest columns: {missing}"
    )

observed = (
    d["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

expected = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 70,
}

if observed != expected:
    raise RuntimeError(
        f"Unexpected PET session counts: {observed}"
    )

hc = (
    d[d["analysis_group"] == "HC"]
    ["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

expected_hc = {
    "ses-M000": 33,
    "ses-M016": 31,
    "ses-M032": 28,
}

if hc != expected_hc:
    raise RuntimeError(
        f"Unexpected HC counts: {hc}"
    )

print("SESSION =", observed)
print("HC      =", hc)
print("PASS — exact primary V4.1 PET manifest frozen.")
PYEOF


###############################################################################
# 3. PRESERVE ANY OUTPUT FROM THE OBSOLETE PET416 ATTEMPT
###############################################################################

echo
echo "======================================================================"
echo "3. PRESERVE OBSOLETE PET416 ATTEMPT"
echo "======================================================================"

STAMP=$(date +%Y%m%d_%H%M%S)

PRE_SNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_PET416_PRE_V4_1_REBUILD"

mkdir -p "$PRE_SNAP"

for F in \
    "$CODE/28d_pet416_extract.slurm" \
    "$CODE/28d_pet416_huang.slurm" \
    "$CODE/28d_pet416_qc.slurm" \
    "$CODE/28d_pet416_bridge.slurm"
do
    if [[ -f "$F" ]]; then
        cp -p "$F" "$PRE_SNAP/"
    fi
done

if [[ -d "$PRE" ]]; then

    mapfile -d '' OLDPET < <(
        find "$PRE" \
            -mindepth 4 \
            -maxdepth 4 \
            -type d \
            -path '*/monoplex/pet' \
            -print0
    )

    for D in "${OLDPET[@]:-}"; do

        [[ -n "$D" ]] || continue

        NEW="${D}_obsolete_pre_v4_1_${STAMP}"

        echo "ARCHIVE:"
        echo "  $D"
        echo "  -> $NEW"

        mv "$D" "$NEW"
    done
fi

if [[ -d "$ROOT/pet_huang_reference" ]]; then
    find "$ROOT/pet_huang_reference" \
        -mindepth 1 \
        -maxdepth 1 \
        -print \
        -exec rm -rf {} +
fi

rm -f \
    "$ROOT/28d_pet416_qc_summary.json" \
    "$ROOT/PASS_PET416"


###############################################################################
# 4. BRIDGE 416 ATLAS USING THE EXACT PRIMARY V4.1 TEMPLATE TRANSFORM
###############################################################################

echo
echo "======================================================================"
echo "4. WRITE PET416 MNI2009 ATLAS BRIDGE"
echo "======================================================================"

cat > "$BRIDGE" <<'SLURMEOF'
#!/bin/bash
#SBATCH --job-name=PET416BRIDGE
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

module purge
module load ANTs/2.5.4
hash -r

ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"

ATLAS="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged/atlas_schaefer400-17N_TianS1-16_merged.nii.gz"

TARGET="$BASE/atlases/templateflow/MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"

PRIMARY_WORK="$BASE/work/monoplex/pet_mni2009_v4_1/template_bridge"

AFF="$PRIMARY_WORK/from-FSLMNI152_to-MNI152NLin2009cAsym_0GenericAffine.mat"
WARP="$PRIMARY_WORK/from-FSLMNI152_to-MNI152NLin2009cAsym_1Warp.nii.gz"

OUTDIR="$ROOT/atlas"
OUT="$OUTDIR/atlas416_space-MNI152NLin2009cAsym_res-02.nii.gz"

mkdir -p "$OUTDIR"

for F in "$ATLAS" "$TARGET" "$AFF" "$WARP"
do
    [[ -s "$F" ]] || {
        echo "MISSING: $F"
        exit 2
    }
done

"$PY" - "$ATLAS" <<'PYEOF'
import nibabel as nib
import numpy as np
import sys

a = np.rint(
    nib.load(sys.argv[1]).get_fdata()
).astype(np.int32)

labels = sorted(
    int(x)
    for x in np.unique(a)
    if x > 0
)

if labels != list(range(1,417)):
    raise RuntimeError(
        "Source atlas is not exact ROI 1..416."
    )

print(
    "PASS — source Atlas416 exact labels 1..416."
)
PYEOF

antsApplyTransforms \
    -d 3 \
    -i "$ATLAS" \
    -r "$TARGET" \
    -o "$OUT" \
    -n GenericLabel \
    -t "$WARP" \
    -t "$AFF"

"$PY" - \
    "$OUT" \
    "$ATLAS" \
    "$TARGET" \
    "$AFF" \
    "$WARP" <<'PYEOF'

from pathlib import Path
import json
import sys

import nibabel as nib
import numpy as np

out = Path(sys.argv[1])

img = nib.load(str(out))

a = np.rint(
    img.get_fdata()
).astype(np.int32)

labels = {
    int(x)
    for x in np.unique(a)
    if x > 0
}

expected = set(
    range(1,417)
)

missing = sorted(
    expected - labels
)

extra = sorted(
    labels - expected
)

counts = np.array([
    np.count_nonzero(
        a == roi
    )
    for roi in range(1,417)
])

print("shape      :", a.shape)
print("labels     :", len(labels))
print("missing    :", missing)
print("extra      :", extra)
print("min voxels :", counts.min())
print("median     :", np.median(counts))
print("max        :", counts.max())

if missing or extra:
    raise RuntimeError(
        "Atlas416 MNI2009 bridge lost labels."
    )

if counts.min() < 20:
    raise RuntimeError(
        f"Smallest bridged ROI only {counts.min()} voxels."
    )

prov = {
    "source_atlas":
        sys.argv[2],

    "source_space":
        "FSL MNI152_T1_2mm",

    "target_template":
        sys.argv[3],

    "target_space":
        "MNI152NLin2009cAsym",

    "affine":
        sys.argv[4],

    "warp":
        sys.argv[5],

    "transform_policy":
        (
            "exact primary PET V4.1 template-to-template "
            "transform reused unchanged"
        ),

    "interpolation":
        "GenericLabel",

    "n_nodes":
        416,

    "status":
        "PASS_ATLAS416_MNI2009_BRIDGE",
}

(
    out.parent
    / "atlas416_space-MNI152NLin2009cAsym_res-02.provenance.json"
).write_text(
    json.dumps(
        prov,
        indent=2,
    )
    + "\n"
)

print()
print(
    "PASS — ATLAS416 MNI2009 BRIDGE."
)
PYEOF
SLURMEOF


###############################################################################
# 5. PET416 V4.1 EXTRACTION
###############################################################################

echo
echo "======================================================================"
echo "5. WRITE PET416 V4.1 EXTRACTION"
echo "======================================================================"

cat > "$WORKER" <<'SLURMEOF'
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
SLURMEOF


###############################################################################
# 6. EXACT PRIMARY HUANG METHOD, 416 NODES
###############################################################################

echo
echo "======================================================================"
echo "6. WRITE PET416 HUANG NETWORK JOB"
echo "======================================================================"

cat > "$HUANG" <<'SLURMEOF'
#!/bin/bash
#SBATCH --job-name=PETHUANG416
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

"$PY" - <<'PYEOF'

from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/multiplex/sensitivity/atlas416"
)

PRE = (
    ROOT
    / "preprocessed"
)

MAN = (
    ROOT
    / "manifests"
    / "28d_pet416_tasks.tsv"
)

GROUPROOT = (
    ROOT
    / "pet_huang_reference"
)

tasks = pd.read_csv(
    MAN,
    sep="\t",
)

if len(tasks) != 228:
    raise RuntimeError(
        f"Expected 228 PET416 tasks; got {len(tasks)}"
    )

expected_n = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 70,
}

expected_hc = {
    "ses-M000": 33,
    "ses-M016": 31,
    "ses-M032": 28,
}

status = []

for ses in [
    "ses-M000",
    "ses-M016",
    "ses-M032",
]:

    s = (
        tasks[
            tasks["session"] == ses
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(s) != expected_n[ses]:
        raise RuntimeError(
            f"{ses}: N={len(s)}"
        )

    X = []
    meta = []

    for _, r in s.iterrows():

        sub = str(
            r["subject"]
        )

        out = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet"
        )

        q = json.loads(
            (
                out
                / "qc_raw.json"
            ).read_text()
        )

        if (
            q.get("status")
            != "PASS_RAW_PET416_V4_1"
        ):
            raise RuntimeError(
                f"{sub}/{ses}: "
                "PET416 raw not PASS"
            )

        d = pd.read_csv(
            out
            / "roi_suvr.tsv",
            sep="\t",
        )

        if (
            len(d) != 416
            or d["roi"]
                .astype(int)
                .tolist()
                != list(range(1,417))
        ):
            raise RuntimeError(
                f"{sub}/{ses}: bad PET416 table"
            )

        x = d[
            "mean_suvr"
        ].to_numpy(float)

        if not np.isfinite(x).all():
            raise RuntimeError(
                f"{sub}/{ses}: invalid SUVR"
            )

        X.append(x)

        meta.append({
            "subject":
                sub,

            "analysis_group":
                str(
                    r["analysis_group"]
                ),
        })


    X = np.vstack(
        X
    )

    meta = pd.DataFrame(
        meta
    )

    hc = (
        meta["analysis_group"]
        .eq("HC")
        .to_numpy()
    )

    Xhc = X[
        hc
    ]

    if (
        Xhc.shape[0]
        != expected_hc[ses]
    ):
        raise RuntimeError(
            f"{ses}: HC={Xhc.shape[0]}"
        )


    mu = Xhc.mean(
        axis=0
    )

    sd = Xhc.std(
        axis=0,
        ddof=1,
    )

    if (
        not np.isfinite(sd).all()
        or np.any(sd <= 0)
    ):
        bad = (
            np.where(
                (~np.isfinite(sd))
                | (sd <= 0)
            )[0]
            + 1
        )

        raise RuntimeError(
            f"{ses}: invalid HC SD "
            f"ROIs={bad.tolist()}"
        )


    M_HC = np.corrcoef(
        Xhc,
        rowvar=False,
    )

    if (
        M_HC.shape
        != (416,416)
        or not np.isfinite(
            M_HC
        ).all()
        or not np.allclose(
            M_HC,
            M_HC.T,
            atol=1e-12,
        )
    ):
        raise RuntimeError(
            f"{ses}: invalid HC correlation"
        )


    groupout = (
        GROUPROOT
        / ses
    )

    groupout.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        groupout
        / "hc_correlation.npy",
        M_HC,
    )

    pd.DataFrame({
        "roi":
            np.arange(
                1,
                417,
            ),

        "hc_mean_suvr":
            mu,

        "hc_sd_suvr":
            sd,
    }).to_csv(
        groupout
        / "hc_reference.tsv",
        sep="\t",
        index=False,
    )


    sp = np.sqrt(
        (
            sd[:,None] ** 2
            + sd[None,:] ** 2
        )
        / 2.0
    )


    for i, r in meta.iterrows():

        sub = str(
            r["subject"]
        )

        delta = (
            X[i]
            - mu
        )

        esd = (
            np.abs(
                delta[:,None]
                - delta[None,:]
            )
            / sp
        )

        W = (
            1.0
            - np.tanh(
                esd
            )
        )

        native = (
            W
            * M_HC
        )

        if (
            native.shape
            != (416,416)
            or not np.isfinite(
                native
            ).all()
            or not np.allclose(
                native,
                native.T,
                atol=1e-12,
            )
        ):
            raise RuntimeError(
                f"{sub}/{ses}: invalid Huang matrix"
            )


        integration = np.clip(
            native,
            0.0,
            None,
        )

        np.fill_diagonal(
            integration,
            0.0,
        )

        if (
            not np.isfinite(
                integration
            ).all()
            or np.any(
                integration < -1e-12
            )
            or not np.allclose(
                integration,
                integration.T,
                atol=1e-12,
            )
            or not np.allclose(
                np.diag(
                    integration
                ),
                0.0,
                atol=1e-12,
            )
        ):
            raise RuntimeError(
                f"{sub}/{ses}: invalid positive Huang matrix"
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

        (
            out
            / "qc.json"
        ).write_text(
            json.dumps(
                {
                    "subject":
                        sub,

                    "session":
                        ses,

                    "analysis_group":
                        str(
                            r["analysis_group"]
                        ),

                    "atlas":
                        "Schaefer400-17N + Tian S1-16",

                    "n_nodes":
                        416,

                    "method":
                        "Huang individual metabolic network",

                    "primary_method":
                        "identical PET V4.1 Huang implementation",

                    "reference_group":
                        "session-specific HC",

                    "n_reference_controls":
                        int(
                            Xhc.shape[0]
                        ),

                    "native_shape":
                        [416,416],

                    "native_signed":
                        True,

                    "integration_transform":
                        (
                            "positive part of Huang matrix; "
                            "diagonal set to 0"
                        ),

                    "sensitivity_change":
                        "atlas resolution only",

                    "status":
                        "PASS_PET416",
                },
                indent=2,
            )
            + "\n"
        )

        status.append({
            "subject":
                sub,

            "session":
                ses,

            "analysis_group":
                str(
                    r["analysis_group"]
                ),

            "pet416_ready":
                True,
        })


status = pd.DataFrame(
    status
)

status.to_csv(
    ROOT
    / "28d_pet416_huang_status.tsv",
    sep="\t",
    index=False,
)

print()
print(
    status[
        "session"
    ].value_counts().sort_index()
)

print()
print(
    "PASS — PET416 HUANG NETWORKS FOR ALL 228."
)
PYEOF
SLURMEOF


###############################################################################
# 7. FINAL PET416 QC
###############################################################################

echo
echo "======================================================================"
echo "7. WRITE PET416 FINAL QC"
echo "======================================================================"

cat > "$QC" <<'SLURMEOF'
#!/bin/bash
#SBATCH --job-name=MV_PET416_QC
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"

MAN="$ROOT/manifests/28d_pet416_tasks.tsv"

PRIMARY224="$BASE/derivatives/multiplex/primary_rwrm_v1/00_four_layer_manifest.tsv"

"$PY" - \
    "$ROOT" \
    "$MAN" \
    "$PRIMARY224" <<'PYEOF'

from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(
    sys.argv[1]
)

MAN = Path(
    sys.argv[2]
)

PRIMARY224 = Path(
    sys.argv[3]
)

PRE = (
    ROOT
    / "preprocessed"
)

tasks = pd.read_csv(
    MAN,
    sep="\t",
)

primary = pd.read_csv(
    PRIMARY224,
    sep="\t",
)

if len(tasks) != 228:
    raise RuntimeError(
        f"PET416 manifest N={len(tasks)}"
    )

if len(primary) != 224:
    raise RuntimeError(
        f"Primary frozen manifest N={len(primary)}"
    )

rows = []

for _, r in tasks.iterrows():

    sub = str(
        r["subject"]
    )

    ses = str(
        r["session"]
    )

    out = (
        PRE
        / sub
        / ses
        / "monoplex"
        / "pet"
    )

    rawqc = json.loads(
        (
            out
            / "qc_raw.json"
        ).read_text()
    )

    netqc = json.loads(
        (
            out
            / "qc.json"
        ).read_text()
    )

    if (
        rawqc.get("status")
        != "PASS_RAW_PET416_V4_1"
    ):
        raise RuntimeError(
            f"{sub}/{ses}: bad raw PET416 QC"
        )

    if (
        netqc.get("status")
        != "PASS_PET416"
    ):
        raise RuntimeError(
            f"{sub}/{ses}: bad PET416 network QC"
        )

    roi = pd.read_csv(
        out
        / "roi_suvr.tsv",
        sep="\t",
    )

    if (
        len(roi) != 416
        or roi["roi"]
            .astype(int)
            .tolist()
            != list(range(1,417))
        or not np.isfinite(
            roi["mean_suvr"]
            .to_numpy(float)
        ).all()
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid PET416 regional table"
        )

    for fn in [
        "adjacency_huang_native.npy",
        "multiverse_input_positive.npy",
    ]:

        A = np.asarray(
            np.load(
                out
                / fn
            ),
            dtype=float,
        )

        if (
            A.shape
            != (416,416)
            or not np.isfinite(
                A
            ).all()
            or not np.allclose(
                A,
                A.T,
                atol=1e-10,
            )
        ):
            raise RuntimeError(
                f"{sub}/{ses}: invalid {fn}"
            )

    P = np.asarray(
        np.load(
            out
            / "multiverse_input_positive.npy"
        ),
        dtype=float,
    )

    if (
        np.any(
            P < -1e-12
        )
        or not np.allclose(
            np.diag(P),
            0.0,
            atol=1e-10,
        )
        or float(
            P.sum()
        ) <= 0
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid PET416 integration matrix"
        )

    rows.append({
        "subject":
            sub,

        "session":
            ses,

        "analysis_group":
            str(
                r["analysis_group"]
            ),

        "reference_error":
            float(
                rawqc[
                    "primary_reference_abs_error"
                ]
            ),

        "roi_min_voxels":
            int(
                rawqc[
                    "roi_min_voxels"
                ]
            ),

        "total_positive_weight":
            float(
                P.sum()
            ),
    })


x = pd.DataFrame(
    rows
)

observed = (
    x["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

expected = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 70,
}

if observed != expected:
    raise RuntimeError(
        f"PET416 full session counts: {observed}"
    )


# ------------------------------------------------------------
# Ensure every subject-session from the frozen primary 224
# has a valid PET416 layer.
# ------------------------------------------------------------

ready = set(
    zip(
        x["subject"].astype(str),
        x["session"].astype(str),
    )
)

frozen = set(
    zip(
        primary["subject"].astype(str),
        primary["session"].astype(str),
    )
)

missing224 = sorted(
    frozen - ready
)

if missing224:
    raise RuntimeError(
        f"Missing PET416 for frozen primary visits: {missing224}"
    )


# ------------------------------------------------------------
# Validate all 224 actual matrices one more time
# ------------------------------------------------------------

for sub, ses in frozen:

    p = (
        PRE
        / sub
        / ses
        / "monoplex"
        / "pet"
        / "multiverse_input_positive.npy"
    )

    A = np.load(
        p
    )

    if (
        A.shape
        != (416,416)
        or not np.isfinite(
            A
        ).all()
    ):
        raise RuntimeError(
            f"{sub}/{ses}: frozen-sample PET416 invalid"
        )


summary = {
    "status":
        "PASS_PET416",

    "method":
        "PET_MNI2009_V4_1_ATLAS416",

    "primary_method":
        "PET_MNI2009_V4_1",

    "sensitivity_change":
        (
            "atlas resolution only: "
            "Schaefer100-17N + TianS1-16 "
            "to Schaefer400-17N + TianS1-16"
        ),

    "n_nodes":
        416,

    "pet_ready_total":
        228,

    "pet_ready_session_counts":
        observed,

    "frozen_primary_four_layer_visits_verified":
        224,

    "reference_normalization":
        (
            "identical subject-T1w bilateral "
            "cerebellar cortex + white matter reference"
        ),

    "reference_labels":
        [7,8,46,47],

    "regional_space":
        "MNI152NLin2009cAsym",

    "huang_reference":
        "session-specific HC",

    "huang_reference_hc_counts": {
        "ses-M000": 33,
        "ses-M016": 31,
        "ses-M032": 28,
    },

    "maximum_primary_reference_abs_error":
        float(
            x[
                "reference_error"
            ].max()
        ),

    "minimum_roi_voxels_across_all_scans":
        int(
            x[
                "roi_min_voxels"
            ].min()
        ),

    "matrix_shape":
        [416,416],

    "integration_transform":
        (
            "positive part of signed Huang matrix; "
            "zero diagonal"
        ),
}

(
    ROOT
    / "28d_pet416_qc_summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)

x.to_csv(
    ROOT
    / "28d_pet416_qc_table.tsv",
    sep="\t",
    index=False,
)

(
    ROOT
    / "PASS_PET416"
).write_text(
    "PASS_PET416\n"
)

print()
print("=" * 72)
print("PET416 FINAL QC")
print("=" * 72)

print()
print(
    json.dumps(
        summary,
        indent=2,
    )
)

print()
print(
    "PASS — PET416 READY FOR ATLAS416 MULTIPLEX FREEZE."
)
PYEOF
SLURMEOF


###############################################################################
# 8. SYNTAX CHECK
###############################################################################

echo
echo "======================================================================"
echo "8. SYNTAX CHECK"
echo "======================================================================"

chmod 750 \
    "$BRIDGE" \
    "$WORKER" \
    "$HUANG" \
    "$QC"

bash -n "$BRIDGE"
bash -n "$WORKER"
bash -n "$HUANG"
bash -n "$QC"

echo "PASS — shell syntax."


###############################################################################
# 9. IMMUTABLE PRE-SUBMISSION SNAPSHOT
###############################################################################

echo
echo "======================================================================"
echo "9. SNAPSHOT"
echo "======================================================================"

STAMP2=$(date +%Y%m%d_%H%M%S)

SNAP="$BASE/code/multiplex/run_snapshots/${STAMP2}_PET416_V4_1"

mkdir -p "$SNAP"

cp -p \
    "$BRIDGE" \
    "$WORKER" \
    "$HUANG" \
    "$QC" \
    "$MAN" \
    "$SNAP/"

{
    echo "===== SENSITIVITY FILES ====="
    sha256sum \
        "$BRIDGE" \
        "$WORKER" \
        "$HUANG" \
        "$QC" \
        "$MAN"

    echo
    echo "===== SOURCE ATLAS ====="
    sha256sum \
        "$ATLAS" \
        "$ATLASTSV"

    echo
    echo "===== PRIMARY V4.1 TRANSFORMS ====="
    sha256sum \
        "$AFF" \
        "$WARP"

    echo
    echo "===== PRIMARY V4.1 CODE ====="

    for F in \
        "$BASE/code/multiplex/1_monoplex_pipeline/04_pet_bridge_mni2009_v4_1.slurm" \
        "$BASE/code/multiplex/1_monoplex_pipeline/04_pet_extract_mni2009_v4_1.slurm" \
        "$BASE/code/multiplex/1_monoplex_pipeline/04_pet_huang_mni2009_v4_1.slurm"
    do
        if [[ -s "$F" ]]; then
            sha256sum "$F"
        fi
    done

} > "$SNAP/SHA256SUMS.txt"


###############################################################################
# 10. SUBMIT BRIDGE -> PILOTS -> ALL 228 -> HUANG -> QC
###############################################################################

echo
echo "======================================================================"
echo "10. SUBMIT PET416 V4.1"
echo "======================================================================"

BR=$(
    sbatch \
        --parsable \
        --output="$LOG/bridge_%j.out" \
        --error="$LOG/bridge_%j.err" \
        "$BRIDGE"
)

BR_ID="${BR%%;*}"

PILOT=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$BR_ID" \
        --array=1,36,53,228 \
        --output="$LOG/pilot_%A_%a.out" \
        --error="$LOG/pilot_%A_%a.err" \
        "$WORKER"
)

PILOT_ID="${PILOT%%;*}"

FULL=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$PILOT_ID" \
        --array=1-228%20 \
        --output="$LOG/extract_%A_%a.out" \
        --error="$LOG/extract_%A_%a.err" \
        "$WORKER"
)

FULL_ID="${FULL%%;*}"

HJ=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$FULL_ID" \
        --output="$LOG/huang_%j.out" \
        --error="$LOG/huang_%j.err" \
        "$HUANG"
)

HUANG_ID="${HJ%%;*}"

QJ=$(
    sbatch \
        --parsable \
        --dependency=afterok:"$HUANG_ID" \
        --output="$LOG/qc_%j.out" \
        --error="$LOG/qc_%j.err" \
        "$QC"
)

QC_ID="${QJ%%;*}"


cat > "$SNAP/RUN_INFO.txt" <<EOF
pipeline=ATLAS416_PET_V4_1_SENSITIVITY
created=$(date -Is)

primary_pet_method=PET_MNI2009_V4_1
sensitivity_pet_method=PET_MNI2009_V4_1_ATLAS416

only_intended_change=atlas_resolution_116_to_416

primary_manifest=$PRIMARY_MAN
frozen_manifest=$MAN

primary_template_affine=$AFF
primary_template_warp=$WARP

atlas416_source=$ATLAS
atlas416_lut=$ATLASTSV

pilot_tasks=1,36,53,228

bridge_job=$BR_ID
pilot_job=$PILOT_ID
full_228_job=$FULL_ID
huang_job=$HUANG_ID
qc_job=$QC_ID
EOF


echo
echo "======================================================================"
echo "PET416 V4.1 CHAIN QUEUED"
echo "======================================================================"

echo "Bridge = $BR_ID"
echo "Pilot  = $PILOT_ID"
echo "Full   = $FULL_ID"
echo "Huang  = $HUANG_ID"
echo "QC     = $QC_ID"
echo "Snap   = $SNAP"

echo

squeue \
    -j "$BR_ID,$PILOT_ID,$FULL_ID,$HUANG_ID,$QC_ID" \
    -o "%.20i %.24j %.10T %.12M %.35R"
