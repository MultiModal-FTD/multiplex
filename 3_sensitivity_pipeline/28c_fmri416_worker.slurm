#!/bin/bash
#SBATCH --job-name=FMRI416
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"
ROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"

MAN="$ROOT/manifests/28c_fmri416_manifest.tsv"

CFG116="$CODE/28c_primary_config116.json"
CFG416="$CODE/28c_fmri416_config.json"

COMMON="$CODE/28c_common_primary.py"

TASK="${SLURM_ARRAY_TASK_ID:?}"


"$PY" - \
"$TASK" \
"$MAN" \
"$CFG116" \
"$CFG416" \
"$COMMON" \
"$ROOT" <<'PYEOF'

from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd


task = int(
    sys.argv[1]
)

man_path = Path(
    sys.argv[2]
)

cfg116_path = Path(
    sys.argv[3]
)

cfg416_path = Path(
    sys.argv[4]
)

common_path = Path(
    sys.argv[5]
)

root = Path(
    sys.argv[6]
)


# ------------------------------------------------------------
# Load exact primary functional implementation
# ------------------------------------------------------------

spec = importlib.util.spec_from_file_location(
    "primary_common",
    common_path,
)

mod = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    mod
)


# ------------------------------------------------------------
# Task row
# ------------------------------------------------------------

m = pd.read_csv(
    man_path,
    sep="\t",
)

hit = m[
    m["task_id"].astype(int)
    == task
]

if len(hit) != 1:
    raise RuntimeError(
        f"task {task}: manifest matches={len(hit)}"
    )

r = hit.iloc[0]

sub = str(
    r["subject"]
)

ses = str(
    r["session"]
)

bold_files = [
    Path(x)
    for x in str(
        r["bold_files"]
    ).split(";")
    if x
]


for p in bold_files:

    if not p.is_file():
        raise FileNotFoundError(
            p
        )


# ------------------------------------------------------------
# Load original and new configs
# ------------------------------------------------------------

cfg116 = json.loads(
    cfg116_path.read_text()
)

cfg416 = json.loads(
    cfg416_path.read_text()
)


if int(
    cfg116["n_nodes"]
) != 116:
    raise RuntimeError(
        "Primary config is not 116 nodes."
    )


if int(
    cfg416["n_nodes"]
) != 416:
    raise RuntimeError(
        "Sensitivity config is not 416 nodes."
    )


# ------------------------------------------------------------
# PILOT-ONLY PRIMARY REPRODUCTION
#
# This proves our source-level BOLD regeneration is actually
# equivalent to the frozen 116-node primary pipeline.
# ------------------------------------------------------------

primary_reproduction_error = None

if task in {
    1,
    27,
}:

    r116, z116, meta116 = (
        mod.functional_from_bold(
            bold_files,
            cfg116,
        )
    )

    frozen = np.asarray(
        np.load(
            Path(
                r["primary_fmri"]
            )
        ),
        dtype=float,
    )

    if frozen.shape != (
        116,
        116,
    ):
        raise RuntimeError(
            f"{sub}/{ses}: frozen primary shape={frozen.shape}"
        )

    primary_reproduction_error = float(
        np.max(
            np.abs(
                z116
                - frozen
            )
        )
    )

    print(
        "PRIMARY 116 REPRODUCTION MAX ABS ERROR:",
        primary_reproduction_error,
    )

    if primary_reproduction_error > 1e-7:

        raise RuntimeError(
            f"{sub}/{ses}: source-level BOLD pipeline "
            f"does not reproduce frozen primary FC; "
            f"max_abs_error={primary_reproduction_error}"
        )


# ------------------------------------------------------------
# 416-node extraction
# ------------------------------------------------------------

r416, z416, meta416 = (
    mod.functional_from_bold(
        bold_files,
        cfg416,
    )
)


for name, A in [
    (
        "r",
        r416,
    ),
    (
        "z",
        z416,
    ),
]:

    A = np.asarray(
        A,
        dtype=float,
    )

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
            f"{sub}/{ses}: {name} non-finite"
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
            f"{sub}/{ses}: {name} nonzero diagonal"
        )


out = (
    root
    / "preprocessed"
    / sub
    / ses
    / "monoplex"
    / "fmri"
)

out.mkdir(
    parents=True,
    exist_ok=True,
)


np.save(
    out
    / "adjacency_r.npy",
    r416,
)

np.save(
    out
    / "adjacency_z.npy",
    z416,
)


qc = {
    "subject":
        sub,

    "session":
        ses,

    "status":
        "PASS_FMRI416",

    "atlas":
        "Schaefer400-17N + Tian S1-16",

    "n_nodes":
        416,

    "n_edges":
        86320,

    "signed":
        True,

    "symmetric":
        True,

    "zero_diagonal":
        True,

    "native":
        "Pearson r",

    "statistical_matrix":
        "Fisher z",

    "n_bold_runs":
        int(
            len(
                bold_files
            )
        ),

    "primary_116_reproduction_max_abs_error":
        primary_reproduction_error,
}


(
    out
    / "qc.json"
).write_text(
    json.dumps(
        qc,
        indent=2,
    )
    + "\n"
)


prov = {
    "subject":
        sub,

    "session":
        ses,

    "source":
        "preprocessed BOLD",

    "bold_files":
        [
            str(x)
            for x in bold_files
        ],

    "functional_metadata":
        meta416,

    "primary_common_source":
        str(
            common_path
        ),

    "primary_config_source":
        str(
            cfg116_path
        ),

    "atlas416_config":
        str(
            cfg416_path
        ),

    "method":
        (
            "identical primary BOLD-to-FC implementation; "
            "only atlas node resolution changed"
        ),
}


(
    out
    / "provenance.json"
).write_text(
    json.dumps(
        prov,
        indent=2,
    )
    + "\n"
)


print(
    f"PASS {sub} {ses} "
    f"runs={len(bold_files)}"
)

PYEOF
