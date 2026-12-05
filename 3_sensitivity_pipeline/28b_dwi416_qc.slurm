#!/bin/bash
#SBATCH --job-name=MV_DWI416_QC
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
MAN="$BASE/derivatives/multiplex/primary_rwrm_v1/00_four_layer_manifest.tsv"

"$PY" - "$ROOT" "$MAN" <<'PYEOF'

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
MAN = Path(sys.argv[2])

m = pd.read_csv(
    MAN,
    sep="\t",
)

expected = set(
    zip(
        m["subject"].astype(str),
        m["session"].astype(str),
    )
)

rows = []

for sub, ses in sorted(expected):

    d = (
        ROOT
        / "preprocessed"
        / sub
        / ses
        / "monoplex"
        / "dwi"
    )

    raw = d / "adjacency_sift2.npy"
    log = d / "adjacency_log1p_sift2.npy"
    qc = d / "qc.json"

    if not raw.is_file():
        raise RuntimeError(
            f"Missing {raw}"
        )

    if not log.is_file():
        raise RuntimeError(
            f"Missing {log}"
        )

    if not qc.is_file():
        raise RuntimeError(
            f"Missing {qc}"
        )

    A = np.load(raw)
    B = np.load(log)

    if A.shape != (416,416):
        raise RuntimeError(
            f"{sub}/{ses}: raw shape {A.shape}"
        )

    if B.shape != (416,416):
        raise RuntimeError(
            f"{sub}/{ses}: log shape {B.shape}"
        )

    err = float(
        np.max(
            np.abs(
                B - np.log1p(A)
            )
        )
    )

    if err > 1e-12:
        raise RuntimeError(
            f"{sub}/{ses}: log1p mismatch {err}"
        )

    q = json.loads(
        qc.read_text()
    )

    rows.append({
        "subject": sub,
        "session": ses,
        "n_zero_degree":
            int(q["n_zero_degree_nodes"]),
        "total_sift2_weight":
            float(A.sum()),
        "log1p_max_error":
            err,
    })


x = pd.DataFrame(rows)

if len(x) != len(expected):
    raise RuntimeError(
        f"Expected {len(expected)} visits; got {len(x)}"
    )

x.to_csv(
    ROOT / "28b_dwi416_qc.tsv",
    sep="\t",
    index=False,
)

report = {
    "status":
        "PASS_DWI416",

    "n_subject_sessions":
        int(len(x)),

    "n_with_zero_degree_nodes":
        int(
            (
                x["n_zero_degree"] > 0
            ).sum()
        ),

    "max_zero_degree_nodes":
        int(
            x["n_zero_degree"].max()
        ),

    "all_log1p_exact":
        bool(
            (
                x["log1p_max_error"]
                <= 1e-12
            ).all()
        ),

    "primary_model":
        "log1p(SIFT2)",
}

(
    ROOT
    / "28b_dwi416_report.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

(
    ROOT
    / "PASS_28B_DWI416"
).write_text(
    "PASS_DWI416\n"
)

print()
print("=" * 72)
print("PASS — DWI416 COMPLETE")
print("=" * 72)
print(x["session"].value_counts().sort_index())
print()
print(
    "Visits with >=1 zero-degree node:",
    (x["n_zero_degree"] > 0).sum(),
)
print(
    "Maximum zero-degree nodes:",
    x["n_zero_degree"].max(),
)

PYEOF
