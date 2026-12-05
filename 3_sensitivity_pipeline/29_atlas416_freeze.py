from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/multiplex/sensitivity/atlas416"
)

PRE = ROOT / "preprocessed"

PRIMARY = (
    BASE
    / "derivatives/multiplex/primary_rwrm_v1"
    / "00_four_layer_manifest.tsv"
)

ATLASTSV = (
    BASE
    / "atlases/custom"
    / "atlas_schaefer400-17N_TianS1-16_merged"
    / "atlas_schaefer400-17N_TianS1-16_merged.tsv"
)

PASS_MARKERS = {
    "smri":
        ROOT / "PASS_28A_SMRI416",

    "dwi":
        ROOT / "PASS_28B_DWI416",

    "fmri":
        ROOT / "PASS_28C_FMRI416",

    "pet":
        ROOT / "PASS_PET416",
}

MAN_OUT = (
    ROOT
    / "29_four_layer416_manifest.tsv"
)

AUDIT_OUT = (
    ROOT
    / "29_zero_degree416_audit.tsv"
)

REPORT_OUT = (
    ROOT
    / "29_atlas416_freeze_report.json"
)

CONFIG_OUT = (
    ROOT
    / "29_multiplex416_config.json"
)

PASS_OUT = (
    ROOT
    / "PASS_29_ATLAS416_FREEZE"
)

FREEZE = (
    ROOT
    / "frozen_4layer_v1"
)

TMP = (
    ROOT
    / f".frozen_4layer_v1.tmp.{os.getpid()}"
)


# ======================================================================
# 1. GLOBAL PREREQUISITES
# ======================================================================

print()
print("=" * 72)
print("STEP 29 — ATLAS416 FOUR-LAYER AUDIT + FREEZE")
print("=" * 72)

for name, path in PASS_MARKERS.items():

    if not path.is_file():
        raise RuntimeError(
            f"Missing {name} PASS marker: {path}"
        )

    print(
        f"{name.upper():5s}: "
        f"{path.read_text().strip()}"
    )


# ======================================================================
# 2. ATLAS CONTRACT
# ======================================================================

lut = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if (
    len(lut) != 416
    or lut["roi"].astype(int).tolist()
    != list(range(1,417))
):
    raise RuntimeError(
        "Atlas416 LUT is not exact ROI 1..416."
    )

label_by_roi = dict(
    zip(
        lut["roi"].astype(int),
        lut["label"].astype(str),
    )
)

print()
print("Atlas LUT: exact ROI 1..416")


# ======================================================================
# 3. PAIRED 224-VISIT COHORT
# ======================================================================

m = pd.read_csv(
    PRIMARY,
    sep="\t",
)

required = {
    "subject",
    "session",
}

missing_cols = (
    required
    - set(m.columns)
)

if missing_cols:
    raise RuntimeError(
        f"Primary manifest missing columns: "
        f"{sorted(missing_cols)}"
    )

if len(m) != 224:
    raise RuntimeError(
        f"Expected frozen primary N=224; got {len(m)}"
    )

expected_sessions = {
    "ses-M000": 81,
    "ses-M016": 74,
    "ses-M032": 69,
}

observed_sessions = (
    m["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

if observed_sessions != expected_sessions:
    raise RuntimeError(
        f"Unexpected 224-session composition: "
        f"{observed_sessions}"
    )

if "task_id" not in m.columns:
    m.insert(
        0,
        "task_id",
        np.arange(
            1,
            len(m) + 1,
        ),
    )

if (
    m["task_id"]
    .astype(int)
    .tolist()
    != list(range(1,225))
):
    raise RuntimeError(
        "Primary task_id is not exact 1..224."
    )

print()
print("Paired sensitivity cohort:", len(m))
print(
    pd.Series(
        observed_sessions
    ).to_string()
)


# ======================================================================
# MATRIX VALIDATION
# ======================================================================

def load_matrix(
    path,
    *,
    allow_negative=False,
):

    path = Path(path)

    if not path.is_file():
        raise RuntimeError(
            f"Missing matrix: {path}"
        )

    A = np.asarray(
        np.load(path),
        dtype=np.float64,
    )

    if A.shape != (416,416):
        raise RuntimeError(
            f"Bad shape {A.shape}: {path}"
        )

    if not np.isfinite(A).all():
        raise RuntimeError(
            f"Non-finite matrix: {path}"
        )

    if not np.allclose(
        A,
        A.T,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"Non-symmetric matrix: {path}"
        )

    if not np.allclose(
        np.diag(A),
        0.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"Non-zero diagonal: {path}"
        )

    if (
        not allow_negative
        and np.any(
            A < -1e-12
        )
    ):
        raise RuntimeError(
            f"Unexpected negative values: {path}"
        )

    return A


def numeric_sha256(A):

    X = np.ascontiguousarray(
        np.asarray(
            A,
            dtype=np.float64,
        )
    )

    return hashlib.sha256(
        X.tobytes()
    ).hexdigest()


# ======================================================================
# 4. TEMPORARY IMMUTABLE FREEZE
# ======================================================================

if TMP.exists():
    shutil.rmtree(TMP)

TMP.mkdir(
    parents=True,
    exist_ok=False,
)

audit_rows = []
manifest_rows = []
all_four_zero = []


for i, r in m.iterrows():

    task = int(
        r["task_id"]
    )

    sub = str(
        r["subject"]
    )

    ses = str(
        r["session"]
    )

    mono = (
        PRE
        / sub
        / ses
        / "monoplex"
    )

    src_smri = (
        mono
        / "smri"
        / "multiverse_input_positive.npy"
    )

    src_dwi = (
        mono
        / "dwi"
        / "adjacency_log1p_sift2.npy"
    )

    src_dwi_raw = (
        mono
        / "dwi"
        / "adjacency_sift2.npy"
    )

    src_fmri = (
        mono
        / "fmri"
        / "adjacency_z.npy"
    )

    src_pet = (
        mono
        / "pet"
        / "multiverse_input_positive.npy"
    )


    # --------------------------------------------------------------
    # Exact modality conventions from primary analysis
    # --------------------------------------------------------------

    A_smri = load_matrix(
        src_smri
    )

    A_dwi = load_matrix(
        src_dwi
    )

    A_dwi_raw = load_matrix(
        src_dwi_raw
    )

    if not np.allclose(
        A_dwi,
        np.log1p(
            A_dwi_raw
        ),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{sub}/{ses}: DWI416 log1p matrix "
            "does not exactly equal log1p(SIFT2)."
        )

    A_fmri_signed = load_matrix(
        src_fmri,
        allow_negative=True,
    )

    A_fmri = np.abs(
        A_fmri_signed
    )

    np.fill_diagonal(
        A_fmri,
        0.0,
    )

    A_pet = load_matrix(
        src_pet
    )


    integration = {
        "smri_morphometric_similarity":
            A_smri,

        "dwi_log1p_sift2":
            A_dwi,

        "fmri_abs_fisher_z":
            A_fmri,

        "pet_positive_huang":
            A_pet,
    }


    # --------------------------------------------------------------
    # Zero-degree audit
    # --------------------------------------------------------------

    zero_sets = {}

    for layer, A in integration.items():

        total = float(
            A.sum()
        )

        if (
            not np.isfinite(total)
            or total <= 0
        ):
            raise RuntimeError(
                f"{sub}/{ses}/{layer}: "
                "entire layer has zero/non-finite weight."
            )

        strength = A.sum(
            axis=0
        )

        zero = (
            np.where(
                strength <= 1e-15
            )[0]
            + 1
        ).astype(int)

        zero_sets[
            layer
        ] = set(
            zero.tolist()
        )

        audit_rows.append({
            "task_id":
                task,

            "subject":
                sub,

            "session":
                ses,

            "layer":
                layer,

            "n_zero_degree":
                int(
                    len(zero)
                ),

            "zero_degree_rois":
                ",".join(
                    map(
                        str,
                        zero,
                    )
                ),

            "zero_degree_labels":
                "|".join(
                    label_by_roi[
                        int(x)
                    ]
                    for x in zero
                ),

            "total_weight":
                total,
        })


    shared = set.intersection(
        *zero_sets.values()
    )

    if shared:

        all_four_zero.append({
            "task_id":
                task,

            "subject":
                sub,

            "session":
                ses,

            "rois":
                sorted(
                    shared
                ),
        })


    # --------------------------------------------------------------
    # Save explicit frozen integration matrices
    # --------------------------------------------------------------

    out = (
        TMP
        / sub
        / ses
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    frozen_paths = {}

    names = {
        "smri":
            A_smri,

        "dwi":
            A_dwi,

        "fmri":
            A_fmri,

        "pet":
            A_pet,
    }

    for name, A in names.items():

        p = (
            out
            / f"{name}_integration.npy"
        )

        np.save(
            p,
            np.asarray(
                A,
                dtype=np.float64,
            ),
        )

        frozen_paths[
            name
        ] = str(
            p
        )


    row = r.to_dict()

    row.update({
        "atlas":
            "Schaefer400-17N_TianS1-16",

        "n_nodes":
            416,

        "smri416_source":
            str(src_smri),

        "dwi416_source":
            str(src_dwi),

        "fmri416_source_signed":
            str(src_fmri),

        "pet416_source":
            str(src_pet),

        "smri416_numeric_sha256":
            numeric_sha256(
                A_smri
            ),

        "dwi416_numeric_sha256":
            numeric_sha256(
                A_dwi
            ),

        "fmri416_abs_numeric_sha256":
            numeric_sha256(
                A_fmri
            ),

        "pet416_numeric_sha256":
            numeric_sha256(
                A_pet
            ),
    })

    manifest_rows.append(
        row
    )


# ======================================================================
# 5. ZERO-DEGREE POLICY
# ======================================================================

audit = pd.DataFrame(
    audit_rows
)

affected = audit[
    audit[
        "n_zero_degree"
    ] > 0
].copy()

if all_four_zero:

    raise RuntimeError(
        "At least one anatomical ROI is zero-degree "
        "in all four Atlas416 modalities:\n"
        + json.dumps(
            all_four_zero,
            indent=2,
        )
    )


# ======================================================================
# 6. ATOMICALLY INSTALL FROZEN TREE
# ======================================================================

if FREEZE.exists():

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = (
        ROOT
        / f"frozen_4layer_v1.pre_{stamp}"
    )

    FREEZE.rename(
        backup
    )

    print()
    print(
        "Previous freeze archived:",
        backup,
    )

TMP.rename(
    FREEZE
)


# ======================================================================
# 7. REWRITE TEMP PATHS -> FINAL FREEZE PATHS
# ======================================================================

frozen_manifest = pd.DataFrame(
    manifest_rows
)

for modality in [
    "smri",
    "dwi",
    "fmri",
    "pet",
]:

    frozen_manifest[
        f"{modality}416_frozen"
    ] = [
        str(
            FREEZE
            / str(row["subject"])
            / str(row["session"])
            / f"{modality}_integration.npy"
        )
        for _, row in frozen_manifest.iterrows()
    ]


# Validate installed freeze itself.

for _, r in frozen_manifest.iterrows():

    for modality in [
        "smri",
        "dwi",
        "fmri",
        "pet",
    ]:

        p = Path(
            r[
                f"{modality}416_frozen"
            ]
        )

        A = load_matrix(
            p
        )

        expected_hash = r[
            (
                "fmri416_abs_numeric_sha256"
                if modality == "fmri"
                else f"{modality}416_numeric_sha256"
            )
        ]

        observed_hash = numeric_sha256(
            A
        )

        if observed_hash != expected_hash:
            raise RuntimeError(
                f"Frozen hash mismatch: {p}"
            )


# ======================================================================
# 8. WRITE FINAL AUDIT + MANIFEST
# ======================================================================

frozen_manifest.to_csv(
    MAN_OUT,
    sep="\t",
    index=False,
)

audit.to_csv(
    AUDIT_OUT,
    sep="\t",
    index=False,
)


affected_by_layer = {
    str(k):
        int(v)
    for k, v in (
        affected[
            "layer"
        ]
        .value_counts()
        .sort_index()
        .items()
    )
}


# ======================================================================
# 9. CONFIG — IDENTICAL MULTIPLEX PARAMETERS
# ======================================================================

config = {
    "pipeline":
        "PREVDEMALS_ATLAS416_SENSITIVITY",

    "purpose":
        "atlas-resolution sensitivity analysis",

    "paired_primary_cohort":
        True,

    "n_subject_sessions":
        224,

    "n_nodes":
        416,

    "atlas":
        "Schaefer400-17N + Tian S1-16",

    "layers": {
        "smri":
            "morphometric similarity",

        "dwi":
            "log1p SIFT2",

        "fmri":
            "absolute Fisher-z",

        "pet":
            "positive Huang matrix",
    },

    "rwrm": {
        "restart_probability":
            0.7,

        "interlayer_delta":
            0.5,

        "equal_modality_prior":
            True,

        "zero_degree_replica_policy":
            (
                "retain anatomical node; zero within-layer "
                "transition; movement proceeds through "
                "identity replica coupling"
            ),
    },

    "embedding": {
        "method":
            "VERSE-NCE from RWR-M",

        "dimension":
            32,

        "top_neighbors":
            20,

        "negative_samples":
            3,
    },

    "graph_densities": [
        0.10,
        0.20,
        0.30,
    ],

    "group_model":
        "session-specific C9 vs HC + age + sex",
}

CONFIG_OUT.write_text(
    json.dumps(
        config,
        indent=2,
    )
    + "\n"
)


# ======================================================================
# 10. FINAL REPORT
# ======================================================================

report = {
    "status":
        "PASS_ATLAS416_FOUR_LAYER_FREEZE",

    "pipeline":
        "PREVDEMALS_ATLAS416_SENSITIVITY",

    "purpose":
        "atlas-resolution sensitivity",

    "paired_to_primary_116_cohort":
        True,

    "n_subject_sessions":
        224,

    "session_counts":
        observed_sessions,

    "n_nodes":
        416,

    "n_subject_session_layers":
        int(
            len(audit)
        ),

    "n_layers_with_at_least_one_zero_degree_node":
        int(
            len(affected)
        ),

    "affected_by_layer":
        affected_by_layer,

    "maximum_zero_degree_nodes_in_one_layer":
        (
            int(
                affected[
                    "n_zero_degree"
                ].max()
            )
            if len(affected)
            else 0
        ),

    "anatomical_nodes_zero_in_all_four_layers":
        all_four_zero,

    "dwi_log1p_verified_against_raw_sift2":
        True,

    "fmri_integration":
        "absolute Fisher-z",

    "pet_integration":
        "positive Huang",

    "zero_degree_policy":
        (
            "retain anatomical node; zero within-layer "
            "transition; identity replica coupling"
        ),

    "freeze_directory":
        str(
            FREEZE
        ),

    "manifest":
        str(
            MAN_OUT
        ),

    "audit":
        str(
            AUDIT_OUT
        ),

    "config":
        str(
            CONFIG_OUT
        ),
}

REPORT_OUT.write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

PASS_OUT.write_text(
    "PASS_ATLAS416_FOUR_LAYER_FREEZE\n"
)


print()
print("=" * 72)
print("ATLAS416 FOUR-LAYER FREEZE COMPLETE")
print("=" * 72)

print()
print(
    json.dumps(
        report,
        indent=2,
    )
)

print()
print(
    "PASS — Atlas416 four-layer inputs "
    "frozen and ready for RWR-M."
)
