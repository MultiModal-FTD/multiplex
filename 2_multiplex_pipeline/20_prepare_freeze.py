from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRE = BASE / "derivatives/preprocessed"

AGG = (
    BASE
    / "derivatives/monoplex/aggregated"
)

INTERSECTION = (
    AGG
    / "10_four_layer_intersection.csv"
)

COHORT = (
    BASE
    / "derivatives/stats/cohort_tables"
    / "01_PREVDEMALS_crosssectional_subject_session_cohort.csv"
)

ROOT = (
    BASE
    / "derivatives/multiplex/primary_rwrm_v1"
)

MAN = ROOT / "00_four_layer_manifest.tsv"
CONFIG = ROOT / "00_multiplex_config.json"

ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


def norm_sub(x):
    x = str(x).strip()
    return x if x.startswith("sub-") else "sub-" + x


def norm_ses(x):
    x = str(x).strip()
    return x if x.startswith("ses-") else "ses-" + x


def validate_matrix(
    path,
    *,
    allow_negative,
    label,
):
    path = Path(path)

    if not path.is_file():
        raise RuntimeError(
            f"Missing {label}: {path}"
        )

    A = np.asarray(
        np.load(path),
        dtype=float,
    )

    if A.shape != (116, 116):
        raise RuntimeError(
            f"{label}: bad shape {A.shape}: {path}"
        )

    if not np.isfinite(A).all():
        raise RuntimeError(
            f"{label}: non-finite values: {path}"
        )

    if not np.allclose(
        A,
        A.T,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"{label}: not symmetric: {path}"
        )

    if not np.allclose(
        np.diag(A),
        0.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"{label}: diagonal != 0: {path}"
        )

    if (
        not allow_negative
        and np.any(A < -1e-12)
    ):
        raise RuntimeError(
            f"{label}: negative values: {path}"
        )

    return A


inter = pd.read_csv(
    INTERSECTION,
    low_memory=False,
)

if "subject" not in inter:
    if "bids_subject" in inter:
        inter["subject"] = inter[
            "bids_subject"
        ].map(norm_sub)
    else:
        raise RuntimeError(
            "Intersection has no subject column."
        )
else:
    inter["subject"] = inter[
        "subject"
    ].map(norm_sub)


if "session" not in inter:
    if "imaging_session" in inter:
        inter["session"] = inter[
            "imaging_session"
        ].map(norm_ses)
    else:
        raise RuntimeError(
            "Intersection has no session column."
        )
else:
    inter["session"] = inter[
        "session"
    ].map(norm_ses)


if len(inter) != 224:
    raise RuntimeError(
        f"Expected 224 four-layer visits; got {len(inter)}"
    )

expected_sessions = {
    "ses-M000": 81,
    "ses-M016": 74,
    "ses-M032": 69,
}

observed_sessions = (
    inter["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

if observed_sessions != expected_sessions:
    raise RuntimeError(
        f"Unexpected session counts: {observed_sessions}"
    )


coh = pd.read_csv(
    COHORT,
    low_memory=False,
)

coh["subject"] = coh[
    "bids_subject"
].map(norm_sub)

coh["session"] = coh[
    "imaging_session"
].map(norm_ses)

coh_no_group = coh.drop(
    columns=["analysis_group"],
    errors="ignore",
)

keep = [
    "subject",
    "session",
]

if "analysis_group" in inter:
    keep.append(
        "analysis_group"
    )

m = inter[
    keep
].merge(
    coh_no_group,
    on=["subject", "session"],
    how="left",
    validate="one_to_one",
)


if "analysis_group" not in m:
    m = m.merge(
        coh[
            [
                "subject",
                "session",
                "analysis_group",
            ]
        ],
        on=["subject", "session"],
        how="left",
        validate="one_to_one",
    )


# ---------------------------------------------------------------------------
# Exact imaging age, matching the sMRI procedure.
# ---------------------------------------------------------------------------

dob = pd.to_datetime(
    m["clinical_DOB"].where(
        m["clinical_DOB"].notna(),
        m["DOB"],
    ),
    dayfirst=True,
    errors="coerce",
)

visit = pd.to_datetime(
    m["clinical_Date_of_visit"].where(
        m["clinical_Date_of_visit"].notna(),
        m["Date_of_visit"],
    ),
    dayfirst=True,
    errors="coerce",
)

m["age_years"] = (
    (visit - dob).dt.days
    / 365.2425
)

m["age_source"] = np.where(
    m["age_years"].notna(),
    "exact_DOB_and_visit_date",
    "",
)


# Exact M000 baseline age for controlled follow-up fallback.
base = (
    coh[
        coh["session"] == "ses-M000"
    ]
    .copy()
)

base_dob = pd.to_datetime(
    base["clinical_DOB"].where(
        base["clinical_DOB"].notna(),
        base["DOB"],
    ),
    dayfirst=True,
    errors="coerce",
)

base_visit = pd.to_datetime(
    base["clinical_Date_of_visit"].where(
        base["clinical_Date_of_visit"].notna(),
        base["Date_of_visit"],
    ),
    dayfirst=True,
    errors="coerce",
)

base["baseline_exact_age"] = (
    (base_visit - base_dob).dt.days
    / 365.2425
)

baseline_age = (
    base
    .set_index("subject")
    ["baseline_exact_age"]
    .to_dict()
)

session_months = {
    "ses-M000": 0.0,
    "ses-M016": 16.0,
    "ses-M032": 32.0,
}

for idx in m.index[
    m["age_years"].isna()
]:
    sub = str(
        m.at[idx, "subject"]
    )
    ses = str(
        m.at[idx, "session"]
    )

    b = baseline_age.get(
        sub,
        np.nan,
    )

    if not np.isfinite(b):
        raise RuntimeError(
            f"{sub}/{ses}: no baseline age for fallback"
        )

    m.at[
        idx,
        "age_years",
    ] = (
        float(b)
        + session_months[ses] / 12.0
    )

    m.at[
        idx,
        "age_source",
    ] = (
        "exact_M000_age_plus_nominal_imaging_months"
    )


if m["age_years"].isna().any():
    raise RuntimeError(
        "Age remains missing."
    )


# ---------------------------------------------------------------------------
# Sex.
# ---------------------------------------------------------------------------

sx = (
    m["clinical_Sex"]
    .where(
        m["clinical_Sex"].notna(),
        m["Sex"],
    )
    .astype(str)
    .str.strip()
    .str.upper()
)

m["sex_male"] = sx.map({
    "F": 0.0,
    "FEMALE": 0.0,
    "M": 1.0,
    "MALE": 1.0,
})

if m["sex_male"].isna().any():
    bad = m.loc[
        m["sex_male"].isna(),
        ["subject", "session"],
    ]

    raise RuntimeError(
        "Unresolved sex:\n"
        + bad.to_string(index=False)
    )


# ---------------------------------------------------------------------------
# Freeze exact input paths and validate EVERY integration copy.
# ---------------------------------------------------------------------------

rows = []

for _, r in m.iterrows():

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

    smri = (
        mono
        / "smri"
        / "multiverse_input_positive.npy"
    )

    dwi = (
        mono
        / "dwi"
        / "adjacency_log1p_sift2.npy"
    )

    fmri = (
        mono
        / "fmri"
        / "adjacency_z.npy"
    )

    pet = (
        mono
        / "pet"
        / "multiverse_input_positive.npy"
    )

    A_smri = validate_matrix(
        smri,
        allow_negative=False,
        label="sMRI",
    )

    A_dwi = validate_matrix(
        dwi,
        allow_negative=False,
        label="DWI",
    )

    A_fmri = validate_matrix(
        fmri,
        allow_negative=True,
        label="fMRI",
    )

    A_pet = validate_matrix(
        pet,
        allow_negative=False,
        label="PET",
    )

    integration = [
        A_smri,
        A_dwi,
        np.abs(A_fmri),
        A_pet,
    ]

    names = [
        "smri",
        "dwi_log1p_sift2",
        "fmri_abs_fisher_z",
        "pet_positive_huang",
    ]

    for name, A in zip(
        names,
        integration,
    ):

        total = float(
            A.sum()
        )

        if (
            not np.isfinite(total)
            or total <= 0
        ):
            raise RuntimeError(
                f"{sub}/{ses}/{name}: "
                "entire integration layer has zero weight"
            )

        # A single modality may legitimately contain isolated
        # anatomical replicas, particularly tractography.
        #
        # Do NOT delete the anatomical node and do NOT invent
        # self-edges. Zero within-layer columns are retained and
        # are handled by identity replica coupling in the supra-
        # transition matrix.


    rows.append({
        "subject":
            sub,
        "session":
            ses,
        "analysis_group":
            str(
                r["analysis_group"]
            ),
        "age_years":
            float(
                r["age_years"]
            ),
        "age_source":
            str(
                r["age_source"]
            ),
        "sex_male":
            float(
                r["sex_male"]
            ),
        "smri_path":
            str(smri),
        "dwi_path":
            str(dwi),
        "fmri_z_path":
            str(fmri),
        "pet_path":
            str(pet),
    })


manifest = pd.DataFrame(
    rows
)

manifest.insert(
    0,
    "task_id",
    np.arange(
        1,
        len(manifest) + 1,
    ),
)

manifest = manifest.sort_values(
    [
        "session",
        "subject",
    ]
).reset_index(drop=True)

manifest["task_id"] = np.arange(
    1,
    len(manifest) + 1,
)

if len(manifest) != 224:
    raise RuntimeError(
        "Frozen manifest is not 224 rows."
    )

if int(
    manifest[
        "analysis_group"
    ].isin(
        ["HC", "C9"]
    ).sum()
) != 221:
    raise RuntimeError(
        "Expected 221 HC/C9 visits."
    )

manifest.to_csv(
    MAN,
    sep="\t",
    index=False,
)


config = {
    "pipeline":
        "PREVDEMALS_PRIMARY_RWRM_V1",

    "n_nodes":
        116,

    "n_modalities":
        4,

    "layers": [
        "smri_morphometric_similarity",
        "dwi_log1p_sift2",
        "fmri_absolute_fisher_z",
        "pet_positive_huang",
    ],

    "fMRI_native_retained_signed":
        True,

    "fMRI_integration":
        "absolute Fisher-z",

    "layer_transition_normalization":
        "column stochastic before supra-adjacency",

    "zero_degree_replica_policy":
        (
            "retain anatomical node; zero within-layer "
            "transition; movement proceeds through "
            "identity replica coupling"
        ),

    "equal_modality_priors":
        True,

    "restart_probability_r":
        0.7,

    "interlayer_delta":
        0.5,

    "interlayer_rule":
        "delta/(L-1) identity replica coupling",

    "restart_seed_prior":
        [0.25, 0.25, 0.25, 0.25],

    "rwr_tolerance":
        1e-10,

    "rwr_max_iterations":
        10000,

    "primary_embedding":
        "VERSE-NCE on RWR-M similarity",

    "embedding_dimension":
        32,

    "embedding_top_neighbors":
        20,

    "embedding_negative_samples":
        3,

    "embedding_learning_rate":
        0.01,

    "embedding_positive_updates":
        500000,

    "embedding_self_sampling":
        False,

    "graph_densities": [
        0.10,
        0.20,
        0.30,
    ],

    "graph_thresholding":
        "weighted proportional density",

    "weighted_distance":
        "1 / edge_weight",

    "robustness_metrics": [
        "largest_connected_component_fraction",
        "global_efficiency",
        "algebraic_connectivity",
    ],

    "node_vulnerability":
        "(m(G)-m(G\\i))/m(G)",

    "progressive_attack":
        "static targeted removal by full integrated strength",

    "group_model":
        "within-session OLS: phenotype ~ C9 + age + sex",

    "group_encoding":
        "HC=0, C9=1",

    "stats_covariates": [
        "age_years",
        "sex_male",
    ],

    "technical_covariates":
        [],

    "technical_covariate_note":
        (
            "Current manuscript does not name a common "
            "technical covariate. None invented."
        ),

    "unknown_group_policy":
        (
            "Networks generated and retained; "
            "UNKNOWN excluded from HC-vs-C9 inference."
        ),
}

CONFIG.write_text(
    json.dumps(
        config,
        indent=2,
    )
    + "\n"
)

print()
print("============================================================")
print("FROZEN MULTIPLEX INPUT")
print("============================================================")
print("N =", len(manifest))
print(
    manifest[
        "session"
    ].value_counts().sort_index()
)
print()
print(
    manifest.groupby(
        [
            "session",
            "analysis_group",
        ]
    ).size()
)
print()
print("HC/C9 =", int(
    manifest[
        "analysis_group"
    ].isin(
        ["HC", "C9"]
    ).sum()
))
print()
print("MANIFEST:", MAN)
print("CONFIG  :", CONFIG)
print()
print(
    "PASS — 224 FOUR-LAYER INPUTS "
    "FROZEN AND VALIDATED."
)
