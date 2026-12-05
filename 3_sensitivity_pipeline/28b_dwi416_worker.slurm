#!/bin/bash
#SBATCH --job-name=DWI416
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

MAN="$BASE/derivatives/multiplex/primary_rwrm_v1/00_four_layer_manifest.tsv"

ATLAS="$BASE/atlases/custom/atlas_schaefer400-17N_TianS1-16_merged/atlas_schaefer400-17N_TianS1-16_merged.nii.gz"

ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"

module purge
module load MRtrix/3.0.5
module load ANTs/2.5.4
hash -r

TASK_ID="${SLURM_ARRAY_TASK_ID:?}"

read -r SUB SES <<EOF
$(
"$PY" - "$MAN" "$TASK_ID" <<'PYEOF'
import pandas as pd
import sys

d = pd.read_csv(sys.argv[1], sep="\t")
task = int(sys.argv[2])

if "task_id" in d.columns:
    x = d[d["task_id"].astype(int) == task]
    if len(x) != 1:
        raise RuntimeError(f"task {task}: expected one row, got {len(x)}")
    r = x.iloc[0]
else:
    r = d.iloc[task - 1]

print(str(r["subject"]), str(r["session"]))
PYEOF
)
EOF

echo "SUB=$SUB"
echo "SES=$SES"

POST="$BASE/derivatives/preprocessed/$SUB/$SES/dwi/posteddy"

BIAS="$POST/bias"
REG="$POST/reg"
TRACT="$POST/tractography"
SIFT="$POST/sift2"

TRACKS="$TRACT/${SUB}_${SES}_desc-iFOD2_ACT_5000000streamlines.tck"
WEIGHTS="$SIFT/${SUB}_${SES}_desc-sift2_weights.txt"

MEAN_B0="$BIAS/${SUB}_${SES}_desc-meanb0.nii.gz"

DWI2T1="$REG/${SUB}_${SES}_from-dwi_to-T1_0GenericAffine.mat"

MNI2T1_PREFIX="$REG/${SUB}_${SES}_from-MNI_to-T1_"
MNI2T1_AFFINE="${MNI2T1_PREFIX}0GenericAffine.mat"
MNI2T1_WARP="${MNI2T1_PREFIX}1Warp.nii.gz"

OUT="$ROOT/preprocessed/$SUB/$SES/monoplex/dwi"

mkdir -p "$OUT"

ATLAS_RAW="$OUT/${SUB}_${SES}_space-dwi_atlas416_raw.nii.gz"
ATLAS_DWI="$OUT/${SUB}_${SES}_space-dwi_atlas416.nii.gz"

SIFT_CSV="$OUT/${SUB}_${SES}_atlas416_desc-sift2_connectome.csv"

for F in \
    "$ATLAS" \
    "$TRACKS" \
    "$WEIGHTS" \
    "$MEAN_B0" \
    "$DWI2T1" \
    "$MNI2T1_AFFINE" \
    "$MNI2T1_WARP"
do
    [[ -s "$F" ]] || {
        echo "MISSING REQUIRED INPUT: $F" >&2
        exit 10
    }
done


echo "============================================================"
echo "MAP ATLAS416 -> NATIVE DWI"
echo "============================================================"

antsApplyTransforms \
    -d 3 \
    -i "$ATLAS" \
    -r "$MEAN_B0" \
    -o "$ATLAS_RAW" \
    -n GenericLabel \
    -t "[$DWI2T1,1]" \
    -t "$MNI2T1_WARP" \
    -t "$MNI2T1_AFFINE"

mrconvert \
    "$ATLAS_RAW" \
    "$ATLAS_DWI" \
    -datatype uint16 \
    -force


echo "============================================================"
echo "VALIDATE NATIVE-DWI ATLAS"
echo "============================================================"

"$PY" - "$ATLAS_DWI" <<'PYEOF'
import nibabel as nib
import numpy as np
import sys

p = sys.argv[1]

img = nib.load(p)
x = np.rint(img.get_fdata()).astype(int)

labels = sorted(
    int(v)
    for v in np.unique(x)
    if v > 0
)

expected = list(range(1,417))

missing = sorted(set(expected) - set(labels))
extra = sorted(set(labels) - set(expected))

print("shape       :", img.shape)
print("labels      :", len(labels))
print("label range :", labels[0], labels[-1])
print("missing     :", missing)
print("extra       :", extra)

if missing or extra:
    raise RuntimeError(
        f"Bad native-DWI atlas; missing={missing}, extra={extra}"
    )

print("PASS — exact labels 1..416 retained.")
PYEOF


echo "============================================================"
echo "TCK2CONNECTOME — SIFT2"
echo "============================================================"

tck2connectome \
    "$TRACKS" \
    "$ATLAS_DWI" \
    "$SIFT_CSV" \
    -tck_weights_in "$WEIGHTS" \
    -assignment_radial_search 4 \
    -symmetric \
    -zero_diagonal \
    -force


echo "============================================================"
echo "BUILD CANONICAL DWI MATRICES"
echo "============================================================"

"$PY" - \
"$SIFT_CSV" \
"$OUT" \
"$SUB" \
"$SES" <<'PYEOF'

from pathlib import Path
import json
import sys

import numpy as np

csv = Path(sys.argv[1])
out = Path(sys.argv[2])
sub = sys.argv[3]
ses = sys.argv[4]

A = np.loadtxt(
    csv,
    delimiter=",",
    dtype=float,
)

if A.shape != (416,416):
    raise RuntimeError(
        f"{sub}/{ses}: unexpected matrix shape {A.shape}"
    )

if not np.isfinite(A).all():
    raise RuntimeError(
        f"{sub}/{ses}: non-finite SIFT2 matrix"
    )

if np.any(A < -1e-12):
    raise RuntimeError(
        f"{sub}/{ses}: negative SIFT2 weight"
    )

if not np.allclose(
    A,
    A.T,
    atol=1e-10,
):
    raise RuntimeError(
        f"{sub}/{ses}: non-symmetric matrix"
    )

if not np.allclose(
    np.diag(A),
    0.0,
    atol=1e-10,
):
    raise RuntimeError(
        f"{sub}/{ses}: nonzero diagonal"
    )

B = np.log1p(A)

np.save(
    out / "adjacency_sift2.npy",
    A,
)

np.save(
    out / "adjacency_log1p_sift2.npy",
    B,
)

strength = A.sum(axis=0)

zero = (
    np.where(
        strength <= 1e-15
    )[0]
    + 1
).astype(int)

qc = {
    "subject": sub,
    "session": ses,
    "atlas": "Schaefer400-17N + Tian S1-16",
    "n_nodes": 416,
    "matrix_shape": [416,416],
    "primary_model": "log1p(SIFT2)",
    "assignment_radial_search_mm": 4,
    "symmetric": True,
    "zero_diagonal": True,
    "n_zero_degree_nodes": int(len(zero)),
    "zero_degree_rois": zero.tolist(),
    "status": "PASS_DWI416",
}

(
    out / "qc.json"
).write_text(
    json.dumps(
        qc,
        indent=2,
    )
    + "\n"
)

prov = {
    "subject": sub,
    "session": ses,
    "tractography":
        "existing primary 5M iFOD2 ACT tractogram",
    "weights":
        "existing primary SIFT2 weights",
    "atlas_mapping":
        (
            "Schaefer400+Tian16 MNI atlas mapped to native DWI "
            "using existing primary MNI->T1 nonlinear transforms "
            "and inverse DWI->T1 affine; GenericLabel interpolation"
        ),
    "connectome":
        (
            "tck2connectome; SIFT2 weights; radial assignment 4 mm; "
            "symmetric; zero diagonal"
        ),
    "integration_model":
        "log1p(SIFT2)",
}

(
    out / "provenance.json"
).write_text(
    json.dumps(
        prov,
        indent=2,
    )
    + "\n"
)

print(
    f"PASS {sub} {ses} "
    f"zero_degree={len(zero)}"
)

PYEOF

echo "PASS $SUB $SES"
