#!/bin/bash
#SBATCH --job-name=MV_SMRI416_NET
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"

"$PY" \
    "$CODE/28a_smri416_build_networks.py"


"$PY" - "$ROOT" <<'PYEOF'

from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(sys.argv[1])

PRE = ROOT / "preprocessed"

paths = sorted(
    PRE.glob(
        "sub-*/ses-*/monoplex/smri/"
        "multiverse_input_positive.npy"
    )
)

if len(paths) != 229:
    raise RuntimeError(
        f"Expected 229 sMRI416 matrices; got {len(paths)}"
    )


session_counts = Counter()

for p in paths:

    subject = next(
        x for x in p.parts
        if x.startswith("sub-")
    )

    session = next(
        x for x in p.parts
        if x.startswith("ses-")
    )

    session_counts[session] += 1

    A = np.asarray(
        np.load(p),
        dtype=float,
    )

    if A.shape != (416,416):
        raise RuntimeError(
            f"{subject}/{session}: shape={A.shape}"
        )

    if not np.isfinite(A).all():
        raise RuntimeError(
            f"{subject}/{session}: non-finite matrix"
        )

    if not np.allclose(
        A,
        A.T,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"{subject}/{session}: non-symmetric"
        )

    if not np.allclose(
        np.diag(A),
        0.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"{subject}/{session}: non-zero diagonal"
        )

    if np.any(A < -1e-12):
        raise RuntimeError(
            f"{subject}/{session}: negative edge"
        )

    if np.any(A > 1.0 + 1e-12):
        raise RuntimeError(
            f"{subject}/{session}: similarity > 1"
        )

    raw = (
        p.parent
        / "roi_volume_raw.tsv"
    )

    d = pd.read_csv(
        raw,
        sep="\t",
    )

    if (
        len(d) != 416
        or
        d["roi"].astype(int).tolist()
        != list(range(1,417))
    ):
        raise RuntimeError(
            f"{subject}/{session}: invalid raw ROI vector"
        )


expected = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 71,
}

if dict(
    sorted(session_counts.items())
) != expected:

    raise RuntimeError(
        f"Unexpected session counts: "
        f"{dict(session_counts)}"
    )


report = {
    "status":
        "PASS_SMRI416",

    "pipeline":
        "PREVDEMALS_ATLAS416_SENSITIVITY",

    "modality":
        "sMRI morphometric similarity",

    "atlas":
        "Schaefer400-17N + Tian S1-16",

    "n_nodes":
        416,

    "n_cortical":
        400,

    "n_subcortical":
        16,

    "n_subject_sessions":
        229,

    "session_counts":
        expected,

    "method":
        (
            "session-specific HC standardized "
            "regional volume residuals"
        ),

    "covariates":
        [
            "age at imaging visit",
            "sex",
            "eTIV",
        ],

    "edge_formula":
        "exp(-(z_i-z_j)^2)",

    "primary_registration_policy":
        (
            "reuse primary MNI-to-cross-sectional-T1 "
            "transform when available; otherwise "
            "recompute with identical ANTs convention"
        ),
}

(
    ROOT
    / "28a_smri416_report.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

(
    ROOT
    / "PASS_28A_SMRI416"
).write_text(
    "PASS_SMRI416\n"
)

print()
print("=" * 72)
print("PASS — sMRI416 COMPLETE")
print("=" * 72)
print("Matrices:", len(paths))
print("Sessions:", dict(sorted(session_counts.items())))

PYEOF
