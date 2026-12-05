#!/bin/bash
#SBATCH --job-name=MV_FMRI416_QC
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"

MAN="$ROOT/manifests/28c_fmri416_manifest.tsv"


"$PY" - \
"$ROOT" \
"$MAN" <<'PYEOF'

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


root = Path(
    sys.argv[1]
)

man = pd.read_csv(
    sys.argv[2],
    sep="\t",
)


rows = []


for _, r in man.iterrows():

    sub = str(
        r["subject"]
    )

    ses = str(
        r["session"]
    )

    d = (
        root
        / "preprocessed"
        / sub
        / ses
        / "monoplex"
        / "fmri"
    )

    rp = (
        d
        / "adjacency_r.npy"
    )

    zp = (
        d
        / "adjacency_z.npy"
    )

    qp = (
        d
        / "qc.json"
    )


    for p in [
        rp,
        zp,
        qp,
    ]:

        if not p.is_file():
            raise RuntimeError(
                f"Missing {p}"
            )


    R = np.asarray(
        np.load(rp),
        dtype=float,
    )

    Z = np.asarray(
        np.load(zp),
        dtype=float,
    )


    for name, A in [
        (
            "r",
            R,
        ),
        (
            "z",
            Z,
        ),
    ]:

        if A.shape != (
            416,
            416,
        ):
            raise RuntimeError(
                f"{sub}/{ses}: {name} shape={A.shape}"
            )

        if not np.isfinite(
            A
        ).all():
            raise RuntimeError(
                f"{sub}/{ses}: {name} nonfinite"
            )

        if not np.allclose(
            A,
            A.T,
            atol=1e-10,
        ):
            raise RuntimeError(
                f"{sub}/{ses}: {name} asymmetric"
            )

        if not np.allclose(
            np.diag(A),
            0.0,
            atol=1e-10,
        ):
            raise RuntimeError(
                f"{sub}/{ses}: {name} diagonal"
            )


    q = json.loads(
        qp.read_text()
    )


    rows.append({
        "subject":
            sub,

        "session":
            ses,

        "n_bold_runs":
            int(
                q[
                    "n_bold_runs"
                ]
            ),

        "min_r":
            float(
                R.min()
            ),

        "max_r":
            float(
                R.max()
            ),

        "min_z":
            float(
                Z.min()
            ),

        "max_z":
            float(
                Z.max()
            ),

        "primary_116_reproduction_error":
            q.get(
                "primary_116_reproduction_max_abs_error"
            ),
    })


x = pd.DataFrame(
    rows
)


if len(x) != 224:
    raise RuntimeError(
        f"Expected 224 visits; got {len(x)}"
    )


expected_sessions = {
    "ses-M000":
        81,

    "ses-M016":
        74,

    "ses-M032":
        69,
}


observed = (
    x["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)


if observed != expected_sessions:

    raise RuntimeError(
        f"Unexpected sessions: {observed}"
    )


x.to_csv(
    root
    / "28c_fmri416_qc.tsv",
    sep="\t",
    index=False,
)


pilot = x[
    x[
        "primary_116_reproduction_error"
    ].notna()
]


if len(
    pilot
) != 2:

    raise RuntimeError(
        "Expected two primary-reproduction pilot records."
    )


if (
    pilot[
        "primary_116_reproduction_error"
    ].astype(float)
    > 1e-7
).any():

    raise RuntimeError(
        "Primary 116-node FC reproduction failed."
    )


report = {
    "status":
        "PASS_FMRI416",

    "n_subject_sessions":
        224,

    "session_counts":
        expected_sessions,

    "n_nodes":
        416,

    "native_matrix":
        "Pearson r",

    "statistical_matrix":
        "Fisher z",

    "multiplex_integration":
        "absolute Fisher z",

    "primary_116_reproduction":
        {
            "n_pilots":
                2,

            "max_abs_error":
                float(
                    pilot[
                        "primary_116_reproduction_error"
                    ]
                    .astype(float)
                    .max()
                ),

            "tolerance":
                1e-7,
        },

    "method":
        (
            "same source-level BOLD-to-FC implementation "
            "as primary analysis; only parcellation changed "
            "from Schaefer100+Tian16 to "
            "Schaefer400+Tian16"
        ),
}


(
    root
    / "28c_fmri416_report.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)


(
    root
    / "PASS_28C_FMRI416"
).write_text(
    "PASS_FMRI416\n"
)


print()
print(
    "=" * 72
)

print(
    "PASS — FMRI416 COMPLETE"
)

print(
    "=" * 72
)

print(
    x["session"]
    .value_counts()
    .sort_index()
)

print()

print(
    "Primary 116 reproduction max error:",
    pilot[
        "primary_116_reproduction_error"
    ]
    .astype(float)
    .max(),
)

PYEOF
