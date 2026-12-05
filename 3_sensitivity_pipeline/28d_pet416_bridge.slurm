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
