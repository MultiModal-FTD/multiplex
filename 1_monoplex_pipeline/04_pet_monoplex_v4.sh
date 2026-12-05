#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"
PRE="$BASE/derivatives/preprocessed"

COHORT="$BASE/derivatives/stats/cohort_tables/01_PREVDEMALS_crosssectional_subject_session_cohort.csv"

CODE="$BASE/code/multiplex/1_monoplex_pipeline"

MAN="$BASE/derivatives/monoplex/manifest/04_pet_mni2009_v4_tasks.tsv"

V4ROOT="$BASE/derivatives/monoplex/pet_mni2009_v4"
LOG="$BASE/derivatives/monoplex/logs/pet_mni2009_v4"

BRIDGE="$CODE/04_pet_bridge_mni2009.slurm"
WORKER="$CODE/04_pet_extract_mni2009_v4.slurm"
NETWORK="$CODE/04_pet_huang_mni2009_v4.slurm"

mkdir -p \
    "$(dirname "$MAN")" \
    "$V4ROOT" \
    "$LOG"


echo "======================================================================"
echo "1. BUILD EXACT PET V4 MANIFEST"
echo "======================================================================"

"$PY" - "$COHORT" "$PRE" "$MAN" <<'PY'
from pathlib import Path
import sys
import pandas as pd

COHORT = Path(sys.argv[1])
PRE = Path(sys.argv[2])
MAN = Path(sys.argv[3])

d = pd.read_csv(
    COHORT,
    low_memory=False,
)

rows = []
missing = []

for _, r in d.iterrows():

    sub = str(r["bids_subject"]).strip()
    if not sub.startswith("sub-"):
        sub = "sub-" + sub

    ses = str(r["imaging_session"]).strip()
    if not ses.startswith("ses-"):
        ses = "ses-" + ses

    group = str(r["analysis_group"])

    petdir = PRE / sub / ses / "pet"

    mni = sorted(
        petdir.glob(
            "*space-MNI152NLin2009cAsym*"
            "desc-preproc_pet.nii.gz"
        )
    )

    t1 = sorted(
        petdir.glob(
            "*space-T1w*"
            "desc-preproc_pet.nii.gz"
        )
    )

    anat = (
        PRE
        / sub
        / ses
        / "anat"
        / "fmriprep"
    )

    gtm = sorted(
        anat.glob(
            "*desc-preproc_seg-gtm_dseg.nii.gz"
        )
    )

    gtm_tsv = sorted(
        anat.glob(
            "*desc-preproc_seg-gtm_dseg.tsv"
        )
    )

    if (
        len(mni) == 1
        and len(t1) == 1
        and len(gtm) == 1
        and len(gtm_tsv) == 1
    ):

        rows.append({
            "subject": sub,
            "session": ses,
            "analysis_group": group,
            "pet_mni": str(mni[0]),
            "pet_t1w": str(t1[0]),
            "gtm_dseg": str(gtm[0]),
            "gtm_tsv": str(gtm_tsv[0]),
        })

    else:

        missing.append({
            "subject": sub,
            "session": ses,
            "group": group,
            "n_mni": len(mni),
            "n_t1w": len(t1),
            "n_gtm": len(gtm),
            "n_gtm_tsv": len(gtm_tsv),
        })


x = (
    pd.DataFrame(rows)
    .sort_values(
        ["session", "subject"]
    )
    .reset_index(drop=True)
)

print("PET V4 READY =", len(x))
print()

print(
    x["session"]
    .value_counts()
    .sort_index()
)

print()
print("EXCLUDED:")
print(
    pd.DataFrame(missing).to_string(
        index=False
    )
    if missing
    else "NONE"
)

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

x.to_csv(
    MAN,
    sep="\t",
    index=False,
)

print()
print("PASS — EXACT 228 PET V4 TASKS.")
PY


echo
echo "======================================================================"
echo "2. WRITE FSL-MNI -> MNI2009 TEMPLATE BRIDGE"
echo "======================================================================"

cat > "$BRIDGE" <<'SLURM'
#!/bin/bash
#SBATCH --job-name=PETBRIDGE
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

module purge
module load FSL/6.0.7.19
module load ANTs/2.5.4
hash -r

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export ANTS_RANDOM_SEED=1

ATLASDIR="$BASE/atlases/custom/atlas_schaefer100-17N_TianS1-16_merged"

ATLAS="$ATLASDIR/atlas_schaefer100-17N_TianS1-16_merged.nii.gz"

TFROOT="$HOME/.cache/templateflow/tpl-MNI152NLin2009cAsym"

TARGET="$TFROOT/tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"

TARGETMASK="$TFROOT/tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz"

SOURCE="$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz"

OUTROOT="$BASE/derivatives/monoplex/pet_mni2009_v4/atlas"
WORK="$BASE/work/monoplex/pet_mni2009_v4/template_bridge"

mkdir -p "$OUTROOT" "$WORK"

SOURCEMASK="$WORK/FSL_MNI152_T1_2mm_brain_mask.nii.gz"

fslmaths \
    "$SOURCE" \
    -bin \
    "$SOURCEMASK"

PFX="$WORK/from-FSLMNI152_to-MNI152NLin2009cAsym_"

AFF="${PFX}0GenericAffine.mat"
WARP="${PFX}1Warp.nii.gz"

OUT="$OUTROOT/atlas116_space-MNI152NLin2009cAsym_res-02.nii.gz"

rm -f \
    "$AFF" \
    "$WARP" \
    "${PFX}InverseWarp.nii.gz" \
    "${PFX}Warped.nii.gz" \
    "${PFX}InverseWarped.nii.gz"

antsRegistrationSyNQuick.sh \
    -d 3 \
    -f "$TARGET" \
    -m "$SOURCE" \
    -o "$PFX" \
    -t s \
    -n "${SLURM_CPUS_PER_TASK:-8}" \
    -p f \
    -x "${TARGETMASK},${SOURCEMASK}"

antsApplyTransforms \
    -d 3 \
    -i "$ATLAS" \
    -r "$TARGET" \
    -o "$OUT" \
    -n GenericLabel \
    -t "$WARP" \
    -t "$AFF"

"$PY" - "$OUT" "$ATLAS" "$TARGET" "$AFF" "$WARP" <<'PY'
from pathlib import Path
import json
import sys

import nibabel as nib
import numpy as np

out = Path(sys.argv[1])

img = nib.load(str(out))

x = np.rint(
    img.get_fdata()
).astype(np.int16)

labels = set(
    int(v)
    for v in np.unique(x)
    if v > 0
)

expected = set(range(1,117))

missing = sorted(expected - labels)
extra = sorted(labels - expected)

counts = np.array([
    np.count_nonzero(x == i)
    for i in range(1,117)
])

print("shape       :", x.shape)
print("labels      :", len(labels))
print("missing     :", missing)
print("extra       :", extra)
print("min voxels  :", counts.min())
print("median      :", np.median(counts))
print("max voxels  :", counts.max())

if missing or extra:
    raise RuntimeError(
        "Template bridge lost or added labels."
    )

if counts.min() < 20:
    raise RuntimeError(
        f"Suspiciously small ROI: {counts.min()} voxels"
    )

prov = {
    "source_atlas": sys.argv[2],
    "source_space":
        "FSL MNI152_T1_2mm",
    "target_template": sys.argv[3],
    "target_space":
        "MNI152NLin2009cAsym",
    "affine": sys.argv[4],
    "warp": sys.argv[5],
    "interpolation":
        "ANTs GenericLabel",
    "n_nodes": 116,
    "status":
        "PASS_ATLAS_MNI2009_BRIDGE",
}

(
    out.parent
    / "atlas116_space-MNI152NLin2009cAsym_res-02.provenance.json"
).write_text(
    json.dumps(
        prov,
        indent=2,
    )
    + "\n"
)

print(
    "PASS — 116-NODE ATLAS BRIDGED "
    "TO MNI152NLin2009cAsym."
)
PY
SLURM


echo
echo "======================================================================"
echo "3. WRITE PET V4 EXTRACTION WORKER"
echo "======================================================================"

cat > "$WORKER" <<'SLURM'
#!/bin/bash
#SBATCH --job-name=PET116V4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

PRE="$BASE/derivatives/preprocessed"

MAN="$BASE/derivatives/monoplex/manifest/04_pet_mni2009_v4_tasks.tsv"

ATLAS="$BASE/derivatives/monoplex/pet_mni2009_v4/atlas/atlas116_space-MNI152NLin2009cAsym_res-02.nii.gz"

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
    GTM \
    GTM_TSV \
    <<< "$LINE"

[[ -n "$SUB" ]] || {
    echo "STOP — empty manifest row"
    exit 10
}

OUT="$PRE/$SUB/$SES/monoplex/pet_mni2009_v4"

mkdir -p "$OUT"

"$PY" - \
    "$SUB" \
    "$SES" \
    "$GROUP" \
    "$PET_MNI" \
    "$PET_T1" \
    "$GTM" \
    "$GTM_TSV" \
    "$ATLAS" \
    "$ATLASTSV" \
    "$OUT" <<'PY'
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
    GTM,
    GTM_TSV,
    ATLAS,
    ATLASTSV,
    OUT,
) = sys.argv[1:]

OUT = Path(OUT)


def load3d(path):
    img = nib.load(str(path))

    x = img.get_fdata(
        dtype=np.float64
    )

    if x.ndim == 4:
        if x.shape[3] != 1:
            raise RuntimeError(
                f"Unexpected 4D shape: {x.shape}"
            )
        x = x[...,0]

    if x.ndim != 3:
        raise RuntimeError(
            f"Expected 3D image; got {x.shape}"
        )

    return img, x


mni_img, pet_mni = load3d(PET_MNI)

t1_img, pet_t1 = load3d(PET_T1)


# ================================================================
# Whole-cerebellum reference in subject T1 PET space
# ================================================================

gtm_img = nib.load(GTM)

gtm_t1_img = resample_from_to(
    gtm_img,
    (
        t1_img.shape[:3],
        t1_img.affine,
    ),
    order=0,
)

gtm = np.rint(
    gtm_t1_img.get_fdata()
).astype(np.int32)

tab = pd.read_csv(
    GTM_TSV,
    sep="\t",
)

present_gtm = set(
    int(x)
    for x in np.unique(gtm)
)

core = {
    "Left-Cerebellum-White-Matter",
    "Left-Cerebellum-Cortex",
    "Right-Cerebellum-White-Matter",
    "Right-Cerebellum-Cortex",
}

name_col = None

for c in tab.columns:

    names = (
        tab[c]
        .astype(str)
        .str.strip()
    )

    if len(
        core
        & set(names)
    ) >= 4:

        name_col = c
        break


if name_col is None:
    raise RuntimeError(
        "Could not identify GTM structure column."
    )


names = (
    tab[name_col]
    .astype(str)
    .str.strip()
)

core_found = set(
    names[names.isin(core)]
)

if core_found != core:
    raise RuntimeError(
        f"Missing cerebellar structures: "
        f"{sorted(core-core_found)}"
    )

vermis_mask_rows = (
    names
    .str.contains(
        "vermis",
        case=False,
        na=False,
    )
)

if not vermis_mask_rows.any():
    raise RuntimeError(
        "No vermis structure found in GTM TSV."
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
        vals & present_gtm
    )

    if overlap > best_overlap:
        best_overlap = overlap
        index_col = c


if index_col is None:
    raise RuntimeError(
        "Could not identify GTM label-ID column."
    )


selected = (
    names.isin(core)
    | vermis_mask_rows
)

cereb_ids = (
    pd.to_numeric(
        tab.loc[selected, index_col],
        errors="raise",
    )
    .astype(int)
    .tolist()
)

cereb_ids = sorted(
    set(cereb_ids)
    & present_gtm
)

cereb = np.isin(
    gtm,
    cereb_ids,
)

ref_values = pet_t1[
    cereb
    & np.isfinite(pet_t1)
    & (pet_t1 > 0)
]

if ref_values.size < 100:
    raise RuntimeError(
        f"Too few cerebellar voxels: "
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
        f"Invalid cerebellar reference: "
        f"{ref_mean}"
    )


# ================================================================
# Correct MNI2009 atlas -> exact MNI PET grid
# ================================================================

atlas_img = nib.load(ATLAS)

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

labels = set(
    int(x)
    for x in np.unique(atlas)
    if x > 0
)

missing = sorted(
    set(range(1,117))
    - labels
)

if missing:
    raise RuntimeError(
        f"Missing atlas nodes in MNI PET grid: "
        f"{missing}"
    )


# ================================================================
# SUVR + regional extraction
# ================================================================

suvr = (
    pet_mni
    / ref_mean
)

info = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if (
    len(info) != 116
    or info["roi"].astype(int).tolist()
    != list(range(1,117))
):
    raise RuntimeError(
        "Bad atlas lookup."
    )


rows = []

for _, r in info.iterrows():

    roi = int(r["roi"])

    mask = (
        (atlas == roi)
        & np.isfinite(suvr)
        & (pet_mni > 0)
    )

    values = suvr[mask]

    if values.size == 0:
        raise RuntimeError(
            f"ROI {roi}: zero positive PET voxels"
        )

    rows.append({
        "roi": roi,
        "label": r["label"],
        "source": r["source"],
        "structure": r["structure"],
        "hemisphere": r["hemisphere"],
        "network": r["network"],
        "n_voxels": int(values.size),
        "mean_suvr": float(values.mean()),
    })


roi = pd.DataFrame(rows)

if len(roi) != 116:
    raise RuntimeError(
        "Did not extract 116 nodes."
    )

if roi["n_voxels"].min() < 20:
    raise RuntimeError(
        f"Smallest ROI has only "
        f"{roi['n_voxels'].min()} voxels"
    )

if not np.isfinite(
    roi["mean_suvr"]
).all():
    raise RuntimeError(
        "Non-finite regional SUVR."
    )


roi.to_csv(
    OUT / "roi_suvr.tsv",
    sep="\t",
    index=False,
)


pd.DataFrame([{
    "subject": SUB,
    "session": SES,
    "analysis_group": GROUP,
    "reference_region":
        "whole cerebellum",
    "reference_image_space":
        "T1w",
    "whole_cerebellum_mean":
        ref_mean,
    "whole_cerebellum_voxels":
        int(ref_values.size),
    "gtm_cerebellum_ids":
        ",".join(
            str(x)
            for x in cereb_ids
        ),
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
    OUT / "suvr_whole_cerebellum.nii.gz",
)


qc = {
    "subject": SUB,
    "session": SES,
    "analysis_group": GROUP,
    "n_nodes": 116,
    "regional_space":
        "MNI152NLin2009cAsym",
    "reference_space":
        "T1w",
    "reference_region":
        "whole cerebellum",
    "reference_mean":
        ref_mean,
    "reference_voxels":
        int(ref_values.size),
    "roi_min_voxels":
        int(roi["n_voxels"].min()),
    "roi_median_voxels":
        float(roi["n_voxels"].median()),
    "roi_max_voxels":
        int(roi["n_voxels"].max()),
    "roi_min_suvr":
        float(roi["mean_suvr"].min()),
    "roi_max_suvr":
        float(roi["mean_suvr"].max()),
    "status":
        "PASS_RAW_PET_V4",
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


prov = {
    "subject": SUB,
    "session": SES,
    "pet_mni_source": PET_MNI,
    "pet_t1w_source": PET_T1,
    "gtm_segmentation": GTM,
    "gtm_lookup": GTM_TSV,
    "atlas_mni2009": ATLAS,
    "regional_extraction":
        (
            "MNI152NLin2009cAsym PET "
            "with atlas transformed once "
            "from project FSL-MNI space "
            "to MNI152NLin2009cAsym"
        ),
    "normalization":
        (
            "MNI PET intensity divided by "
            "whole-cerebellum mean measured "
            "from subject T1w PET"
        ),
    "status":
        "PASS_RAW_PET_V4",
}

(
    OUT / "provenance_raw.json"
).write_text(
    json.dumps(
        prov,
        indent=2,
    )
    + "\n"
)


print(
    f"PASS {SUB} {SES} "
    f"nodes=116 "
    f"minvox={roi['n_voxels'].min()} "
    f"ref={ref_mean:.6f}"
)
PY
SLURM


echo
echo "======================================================================"
echo "4. WRITE HUANG V4 NETWORK BUILDER"
echo "======================================================================"

cat > "$NETWORK" <<'SLURM'
#!/bin/bash
#SBATCH --job-name=PETHUANGV4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

"$PY" - <<'PY'
from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRE = BASE / "derivatives/preprocessed"

MAN = (
    BASE
    / "derivatives/monoplex/manifest"
    / "04_pet_mni2009_v4_tasks.tsv"
)

ROOT = (
    BASE
    / "derivatives/monoplex"
    / "pet_mni2009_v4"
)

tasks = pd.read_csv(
    MAN,
    sep="\t",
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

        sub = str(r["subject"])

        out = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet_mni2009_v4"
        )

        q = json.loads(
            (out / "qc_raw.json").read_text()
        )

        if q.get("status") != "PASS_RAW_PET_V4":
            raise RuntimeError(
                f"{sub}/{ses}: raw PET V4 not PASS"
            )

        d = pd.read_csv(
            out / "roi_suvr.tsv",
            sep="\t",
        )

        if (
            len(d) != 116
            or d["roi"].astype(int).tolist()
            != list(range(1,117))
        ):
            raise RuntimeError(
                f"{sub}/{ses}: bad ROI table"
            )

        x = d["mean_suvr"].to_numpy(float)

        if not np.isfinite(x).all():
            raise RuntimeError(
                f"{sub}/{ses}: invalid SUVR"
            )

        X.append(x)

        meta.append({
            "subject": sub,
            "group":
                str(r["analysis_group"]),
        })


    X = np.vstack(X)

    meta = pd.DataFrame(meta)

    hc = (
        meta["group"]
        .eq("HC")
        .to_numpy()
    )

    Xhc = X[hc]

    if Xhc.shape[0] != expected_hc[ses]:
        raise RuntimeError(
            f"{ses}: HC={Xhc.shape[0]}, "
            f"expected {expected_hc[ses]}"
        )


    mu = Xhc.mean(axis=0)

    sd = Xhc.std(
        axis=0,
        ddof=1,
    )

    if (
        not np.isfinite(sd).all()
        or np.any(sd <= 0)
    ):
        raise RuntimeError(
            f"{ses}: invalid HC SD"
        )


    M_HC = np.corrcoef(
        Xhc,
        rowvar=False,
    )

    if (
        M_HC.shape != (116,116)
        or not np.isfinite(M_HC).all()
        or not np.allclose(
            M_HC,
            M_HC.T,
            atol=1e-12,
        )
    ):
        raise RuntimeError(
            f"{ses}: invalid HC correlation matrix"
        )


    gout = ROOT / ses
    gout.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        gout / "hc_correlation.npy",
        M_HC,
    )

    pd.DataFrame({
        "roi":
            np.arange(1,117),
        "hc_mean_suvr":
            mu,
        "hc_sd_suvr":
            sd,
    }).to_csv(
        gout / "hc_reference.tsv",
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

        sub = str(r["subject"])

        delta = (
            X[i]
            - mu
        )

        ESD = (
            np.abs(
                delta[:,None]
                - delta[None,:]
            )
            / sp
        )

        W = (
            1.0
            - np.tanh(ESD)
        )

        native = (
            W
            * M_HC
        )

        if (
            not np.isfinite(native).all()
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

        out = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet_mni2009_v4"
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
            out / "qc.json"
        ).write_text(
            json.dumps(
                {
                    "subject": sub,
                    "session": ses,
                    "analysis_group":
                        str(r["group"]),
                    "method":
                        (
                            "Huang et al. 2020 "
                            "individual metabolic network"
                        ),
                    "reference_group":
                        "session-specific HC",
                    "n_reference_controls":
                        int(Xhc.shape[0]),
                    "native_shape":
                        [116,116],
                    "native_signed":
                        True,
                    "integration_transform":
                        (
                            "positive part of Huang "
                            "matrix; diagonal=0"
                        ),
                    "status":
                        "PASS_PET_MONOPLEX_V4",
                },
                indent=2,
            )
            + "\n"
        )

        status.append({
            "subject": sub,
            "session": ses,
            "analysis_group":
                str(r["group"]),
            "pet_v4_ready":
                True,
        })


    print(
        f"{ses}: "
        f"N={len(s)} "
        f"HC={Xhc.shape[0]} "
        "PASS"
    )


status = pd.DataFrame(status)

if len(status) != 228:
    raise RuntimeError(
        f"Expected 228 networks; "
        f"got {len(status)}"
    )

status.to_csv(
    ROOT / "pet_monoplex_v4_status.csv",
    index=False,
)

print()
print(
    status.groupby(
        ["session", "analysis_group"]
    ).size()
)

print()
print(
    "PASS — ALL 228 PET V4 "
    "HUANG NETWORKS GENERATED."
)
PY
SLURM


chmod 750 \
    "$BRIDGE" \
    "$WORKER" \
    "$NETWORK"


echo
echo "======================================================================"
echo "5. IDENTIFY THE TWO PREVIOUS FAILURE CASES AS PILOTS"
echo "======================================================================"

PILOTS=$(
    "$PY" - "$MAN" <<'PY'
import pandas as pd
import sys

d = pd.read_csv(
    sys.argv[1],
    sep="\t",
)

targets = [
    ("sub-0010039RA", "ses-M000"),
    ("sub-0010056DR", "ses-M000"),
]

ids = []

for sub, ses in targets:

    hit = d.index[
        (d["subject"] == sub)
        & (d["session"] == ses)
    ].tolist()

    if len(hit) != 1:
        raise RuntimeError(
            f"{sub}/{ses}: manifest hits={hit}"
        )

    # Slurm array IDs are one-based relative
    # to manifest data rows.
    ids.append(str(hit[0] + 1))

print(",".join(ids))
PY
)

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

echo "PILOT TASKS = $PILOTS"
echo "TOTAL TASKS = $N"


echo
echo "======================================================================"
echo "6. SUBMIT V4"
echo "======================================================================"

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
        "$NETWORK"
)

HUANG_ID="${HJ%%;*}"


echo
echo "======================================================================"
echo "PET V4 QUEUED"
echo "======================================================================"
echo
echo "BRIDGE_JOB=$BRIDGE_ID"
echo "PILOT_JOB=$PILOT_ID"
echo "FULL_ARRAY=$FULL_ID"
echo "HUANG_JOB=$HUANG_ID"
echo "PILOT_TASKS=$PILOTS"
echo "PET_TASKS=$N"
echo

squeue \
    -j "$BRIDGE_ID,$PILOT_ID,$FULL_ID,$HUANG_ID" \
    -o "%.20i %.22j %.10T %.12M %.35R" \
    || true

echo
echo "BRIDGE LOG:"
echo "cat $LOG/bridge_${BRIDGE_ID}.out"
echo "cat $LOG/bridge_${BRIDGE_ID}.err"

echo
echo "PILOT LOGS:"
echo "ls -lh $LOG/pilot_${PILOT_ID}_*"
