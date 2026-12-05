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

SOURCE="$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz"

TFROOT="$HOME/.cache/templateflow/tpl-MNI152NLin2009cAsym"

TARGET="/network/iss/levy/migliaccio/multiscale/data/paris_01/atlases/templateflow/MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"

ATLAS="$BASE/atlases/custom/atlas_schaefer100-17N_TianS1-16_merged/atlas_schaefer100-17N_TianS1-16_merged.nii.gz"

ROOT="$BASE/derivatives/monoplex/pet_mni2009_v4_1"
OUTDIR="$ROOT/atlas"

WORK="$BASE/work/monoplex/pet_mni2009_v4_1/template_bridge"

OUT="$OUTDIR/atlas116_space-MNI152NLin2009cAsym_res-02.nii.gz"

mkdir -p "$OUTDIR" "$WORK"

[[ -s "$SOURCE" ]] || {
    echo "Missing FSL MNI template"
    exit 2
}

[[ -s "$TARGET" ]] || {
    echo "Missing TemplateFlow MNI2009 template"
    exit 2
}

[[ -s "$ATLAS" ]] || {
    echo "Missing project atlas"
    exit 2
}

PFX="$WORK/from-FSLMNI152_to-MNI152NLin2009cAsym_"

AFF="${PFX}0GenericAffine.mat"
WARP="${PFX}1Warp.nii.gz"

antsRegistrationSyNQuick.sh \
    -d 3 \
    -f "$TARGET" \
    -m "$SOURCE" \
    -o "$PFX" \
    -t s \
    -n "${SLURM_CPUS_PER_TASK:-8}"

antsApplyTransforms \
    -d 3 \
    -i "$ATLAS" \
    -r "$TARGET" \
    -o "$OUT" \
    -n GenericLabel \
    -t "$WARP" \
    -t "$AFF"

"$PY" - "$OUT" "$ATLAS" "$TARGET" "$AFF" "$WARP" <<'BRIDGE_PY_EOF'
from pathlib import Path
import json
import sys

import nibabel as nib
import numpy as np

out = Path(sys.argv[1])

img = nib.load(str(out))

a = np.rint(
    img.get_fdata()
).astype(np.int16)

labels = {
    int(x)
    for x in np.unique(a)
    if x > 0
}

expected = set(range(1,117))

missing = sorted(expected - labels)
extra = sorted(labels - expected)

counts = np.array([
    np.count_nonzero(a == roi)
    for roi in range(1,117)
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
        "Atlas bridge did not preserve all 116 labels."
    )

if counts.min() < 20:
    raise RuntimeError(
        f"Suspiciously small bridged ROI: "
        f"{counts.min()} voxels"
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
    "interpolation":
        "GenericLabel",
    "n_nodes":
        116,
    "status":
        "PASS_ATLAS_MNI2009_BRIDGE",
}

(
    out.parent
    / "atlas116_space-MNI152NLin2009cAsym_res-02.provenance.json"
).write_text(
    json.dumps(prov, indent=2)
    + "\n"
)

print()
print("PASS — MNI2009 ATLAS BRIDGE.")
BRIDGE_PY_EOF
