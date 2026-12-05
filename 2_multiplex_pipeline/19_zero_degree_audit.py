from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRE = BASE / "derivatives/preprocessed"

INTERSECTION = (
    BASE
    / "derivatives/monoplex/aggregated"
    / "10_four_layer_intersection.csv"
)

ATLASTSV = (
    BASE
    / "atlases/custom"
    / "atlas_schaefer100-17N_TianS1-16_merged"
    / "atlas_schaefer100-17N_TianS1-16_merged.tsv"
)

ROOT = (
    BASE
    / "derivatives/multiplex/primary_rwrm_v1"
)

ROOT.mkdir(parents=True, exist_ok=True)


def norm_sub(x):
    x = str(x).strip()
    return x if x.startswith("sub-") else "sub-" + x


def norm_ses(x):
    x = str(x).strip()
    return x if x.startswith("ses-") else "ses-" + x


d = pd.read_csv(
    INTERSECTION,
    low_memory=False,
)

if "subject" not in d:
    d["subject"] = d["bids_subject"].map(norm_sub)
else:
    d["subject"] = d["subject"].map(norm_sub)

if "session" not in d:
    d["session"] = d["imaging_session"].map(norm_ses)
else:
    d["session"] = d["session"].map(norm_ses)

if len(d) != 224:
    raise RuntimeError(
        f"Expected 224 visits; got {len(d)}"
    )

expected = {
    "ses-M000": 81,
    "ses-M016": 74,
    "ses-M032": 69,
}

observed = (
    d["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

if observed != expected:
    raise RuntimeError(
        f"Unexpected session counts: {observed}"
    )


lut = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if (
    len(lut) != 116
    or lut["roi"].astype(int).tolist()
    != list(range(1, 117))
):
    raise RuntimeError(
        "Atlas LUT is not exact ROI 1..116."
    )

label_by_roi = dict(
    zip(
        lut["roi"].astype(int),
        lut["label"].astype(str),
    )
)


def load_matrix(path, *, allow_negative=False):

    path = Path(path)

    if not path.is_file():
        raise RuntimeError(
            f"Missing matrix: {path}"
        )

    A = np.asarray(
        np.load(path),
        dtype=np.float64,
    )

    if A.shape != (116, 116):
        raise RuntimeError(
            f"Bad shape {A.shape}: {path}"
        )

    if not np.isfinite(A).all():
        raise RuntimeError(
            f"Non-finite values: {path}"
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
        and np.any(A < -1e-12)
    ):
        raise RuntimeError(
            f"Unexpected negative values: {path}"
        )

    return A


rows = []
all_four_zero = []

for _, r in d.iterrows():

    sub = str(r["subject"])
    ses = str(r["session"])

    mono = (
        PRE
        / sub
        / ses
        / "monoplex"
    )

    paths = {
        "smri":
            mono
            / "smri"
            / "multiverse_input_positive.npy",

        "dwi":
            mono
            / "dwi"
            / "adjacency_log1p_sift2.npy",

        "fmri":
            mono
            / "fmri"
            / "adjacency_z.npy",

        "pet":
            mono
            / "pet"
            / "multiverse_input_positive.npy",
    }

    A_smri = load_matrix(
        paths["smri"]
    )

    A_dwi = load_matrix(
        paths["dwi"]
    )

    A_fmri_native = load_matrix(
        paths["fmri"],
        allow_negative=True,
    )

    A_fmri = np.abs(
        A_fmri_native
    )

    np.fill_diagonal(
        A_fmri,
        0.0,
    )

    A_pet = load_matrix(
        paths["pet"]
    )


    # ---------------------------------------------------------------
    # Verify canonical DWI integration copy exactly equals log1p(SIFT2)
    # ---------------------------------------------------------------

    raw_dwi = load_matrix(
        mono
        / "dwi"
        / "adjacency_sift2.npy"
    )

    expected_dwi = np.log1p(
        raw_dwi
    )

    if not np.allclose(
        A_dwi,
        expected_dwi,
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{sub}/{ses}: "
            "DWI log1p matrix does not equal log1p(SIFT2)."
        )


    layers = {
        "smri":
            A_smri,
        "dwi_log1p_sift2":
            A_dwi,
        "fmri_abs_fisher_z":
            A_fmri,
        "pet_positive_huang":
            A_pet,
    }

    zero_sets = {}

    for name, A in layers.items():

        total = float(
            A.sum()
        )

        if (
            not np.isfinite(total)
            or total <= 0
        ):
            raise RuntimeError(
                f"{sub}/{ses}/{name}: "
                "entire integration layer has zero weight."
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

        zero_sets[name] = set(
            zero.tolist()
        )

        rows.append({
            "subject":
                sub,
            "session":
                ses,
            "layer":
                name,
            "n_zero_degree":
                int(len(zero)),
            "zero_degree_rois":
                ",".join(
                    map(str, zero)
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
            "subject":
                sub,
            "session":
                ses,
            "rois":
                sorted(shared),
        })


audit = pd.DataFrame(
    rows
)

audit.to_csv(
    ROOT
    / "00_zero_degree_audit.tsv",
    sep="\t",
    index=False,
)


affected = audit[
    audit["n_zero_degree"] > 0
].copy()

summary = {
    "status":
        (
            "PASS_ZERO_DEGREE_AUDIT"
            if not all_four_zero
            else "FAIL_ALL_FOUR_ZERO"
        ),

    "n_subject_sessions":
        224,

    "n_subject_session_layers":
        int(len(audit)),

    "n_layers_with_at_least_one_zero_degree_node":
        int(len(affected)),

    "affected_by_layer":
        {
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
        },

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
}

(
    ROOT
    / "00_zero_degree_audit_summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 72)
print("ZERO-DEGREE MULTIPLEX AUDIT")
print("=" * 72)

print()
print("Four-layer visits:", 224)
print(
    "Affected subject-session-layers:",
    len(affected),
)

if len(affected):

    print()
    print(
        affected[
            [
                "subject",
                "session",
                "layer",
                "n_zero_degree",
                "zero_degree_rois",
                "zero_degree_labels",
            ]
        ].to_string(
            index=False
        )
    )

print()
print(
    "Affected by layer:"
)
print(
    affected[
        "layer"
    ].value_counts().sort_index()
    if len(affected)
    else "NONE"
)

print()
print(
    "Nodes simultaneously zero in ALL FOUR layers:",
    len(all_four_zero),
)

if all_four_zero:

    print(
        pd.DataFrame(
            all_four_zero
        ).to_string(index=False)
    )

    raise RuntimeError(
        "At least one anatomical node is isolated "
        "in all four modalities."
    )

print()
print(
    "PASS — zero-degree replicas are confined "
    "to individual modalities and can be handled "
    "through multiplex replica coupling."
)
