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
