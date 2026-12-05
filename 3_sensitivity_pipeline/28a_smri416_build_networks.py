from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")
PRE = BASE / "derivatives/multiplex/sensitivity/atlas416/preprocessed"

COHORT = (
    BASE
    / "derivatives/stats/cohort_tables"
    / "01_PREVDEMALS_crosssectional_subject_session_cohort.csv"
)

ATLAS = (
    BASE
    / "atlases/custom/atlas_schaefer400-17N_TianS1-16_merged"
    / "atlas_schaefer400-17N_TianS1-16_merged.tsv"
)

GROUPROOT = BASE / "derivatives/multiplex/sensitivity/atlas416/smri"
GROUPROOT.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 71,
}

EXPECTED_HC = {
    "ses-M000": 33,
    "ses-M016": 31,
    "ses-M032": 28,
}


def sub(x):
    x = str(x).strip()
    return x if x.startswith("sub-") else "sub-" + x


def ses(x):
    x = str(x).strip()
    return x if x.startswith("ses-") else "ses-" + x


coh = pd.read_csv(COHORT, low_memory=False)

coh["subject"] = coh["bids_subject"].map(sub)
coh["session"] = coh["imaging_session"].map(ses)

if coh.duplicated(["subject", "session"]).any():
    raise RuntimeError("Duplicate subject/session rows in cohort.")

atlas = pd.read_csv(ATLAS, sep="\t")

if (
    len(atlas) != 416
    or atlas["roi"].astype(int).tolist()
    != list(range(1, 417))
):
    raise RuntimeError("Atlas lookup is not exact ROI 1..116.")


# ================================================================
# Collect exact 229 structural-ready visits
# ================================================================

records = []

for p in sorted(
    PRE.glob(
        "sub-*/ses-*/monoplex/smri/roi_volume_raw.tsv"
    )
):

    subject = next(
        x for x in p.parts
        if x.startswith("sub-")
    )

    session = next(
        x for x in p.parts
        if x.startswith("ses-")
    )

    out = p.parent

    q = json.loads(
        (out / "qc_raw.json").read_text()
    )

    if q.get("status") != "PASS_RAW_FEATURES":
        raise RuntimeError(
            f"{subject}/{session}: raw QC not PASS"
        )

    d = pd.read_csv(
        p,
        sep="\t",
    )

    if (
        len(d) != 416
        or d["roi"].astype(int).tolist()
        != list(range(1,417))
    ):
        raise RuntimeError(
            f"{subject}/{session}: bad ROI ordering"
        )

    volumes = d["volume_mm3"].to_numpy(float)

    if (
        not np.isfinite(volumes).all()
        or np.any(volumes <= 0)
    ):
        raise RuntimeError(
            f"{subject}/{session}: invalid volume"
        )

    cv = pd.read_csv(
        out / "covariates.tsv",
        sep="\t",
    )

    etiv = float(
        cv.loc[0, "eTIV_mm3"]
    )

    records.append({
        "subject": subject,
        "session": session,
        "eTIV_mm3": etiv,
        "volumes": volumes,
    })


raw = pd.DataFrame(records)

observed = (
    raw["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

if len(raw) != 229 or observed != EXPECTED:
    raise RuntimeError(
        f"Expected 229 {EXPECTED}; "
        f"got {len(raw)} {observed}"
    )


# ================================================================
# Attach phenotype/covariates
# ================================================================

m = raw.merge(
    coh,
    on=["subject", "session"],
    how="left",
    validate="one_to_one",
)

if m["analysis_group"].isna().any():
    raise RuntimeError(
        "At least one sMRI visit is missing from cohort."
    )


# Exact age at visit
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

# ----------------------------------------------------------------
# Exactly two follow-up visits lack a usable visit date.
#
# For these ONLY, derive imaging age from the subject's exact
# M000 age and add the nominal imaging interval:
#   M016 -> +16 months
#   M032 -> +32 months
#
# Do not use phenotype M018/M036 here because the covariate is
# intended to represent age at the imaging session.
# ----------------------------------------------------------------

missing_mask = m["age_years"].isna()

missing_pairs = set(
    zip(
        m.loc[missing_mask, "subject"],
        m.loc[missing_mask, "session"],
    )
)

expected_missing = {
    ("sub-0010002VH", "ses-M032"),
    ("sub-0010005MO", "ses-M016"),
}

if missing_pairs != expected_missing:
    raise RuntimeError(
        "Unexpected missing-age set.\n"
        f"Expected: {sorted(expected_missing)}\n"
        f"Observed: {sorted(missing_pairs)}"
    )

base = (
    coh[coh["session"] == "ses-M000"]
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
    base.set_index("subject")
    ["baseline_exact_age"]
    .to_dict()
)

session_months = {
    "ses-M000": 0.0,
    "ses-M016": 16.0,
    "ses-M032": 32.0,
}

for idx in m.index[missing_mask]:

    subject = str(m.at[idx, "subject"])
    session = str(m.at[idx, "session"])

    b = baseline_age.get(subject, np.nan)

    if not np.isfinite(b):
        raise RuntimeError(
            f"{subject}/{session}: "
            "no exact M000 baseline age available"
        )

    age = (
        float(b)
        + session_months[session] / 12.0
    )

    m.at[idx, "age_years"] = age
    m.at[idx, "age_source"] = (
        "exact_M000_age_plus_nominal_imaging_months"
    )

    print(
        "AGE FALLBACK:",
        subject,
        session,
        f"{age:.4f}",
    )

if m["age_years"].isna().any():
    raise RuntimeError(
        "Age remains missing after controlled fallback."
    )

# Sex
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
    raise RuntimeError(
        "Unmapped sex value."
    )


# ================================================================
# Session-specific HC reference models
# ================================================================

status = []

for session in [
    "ses-M000",
    "ses-M016",
    "ses-M032",
]:

    s = (
        m[m["session"] == session]
        .copy()
        .reset_index(drop=True)
    )

    if len(s) != EXPECTED[session]:
        raise RuntimeError(
            f"{session}: wrong N={len(s)}"
        )

    Y = np.vstack(
        s["volumes"].tolist()
    )

    hc = (
        s["analysis_group"]
        .astype(str)
        .eq("HC")
        .to_numpy()
    )

    if hc.sum() != EXPECTED_HC[session]:
        raise RuntimeError(
            f"{session}: HC={hc.sum()}, "
            f"expected {EXPECTED_HC[session]}"
        )


    # ------------------------------------------------------------
    # Center nuisance variables on session-specific HC
    # ------------------------------------------------------------

    age0 = float(
        s.loc[hc, "age_years"].mean()
    )

    sex0 = float(
        s.loc[hc, "sex_male"].mean()
    )

    etiv0 = float(
        s.loc[hc, "eTIV_mm3"].mean()
    )

    D = np.column_stack([
        np.ones(len(s)),
        s["age_years"].to_numpy(float) - age0,
        s["sex_male"].to_numpy(float) - sex0,
        (
            s["eTIV_mm3"].to_numpy(float)
            - etiv0
        ) / 100000.0,
    ])

    Dhc = D[hc]
    Yhc = Y[hc]

    beta, _, rank, _ = np.linalg.lstsq(
        Dhc,
        Yhc,
        rcond=None,
    )

    if rank != 4:
        raise RuntimeError(
            f"{session}: nuisance model rank={rank}"
        )


    # ------------------------------------------------------------
    # HC-adjusted regional volume
    # ------------------------------------------------------------

    residual = (
        Y
        - D @ beta
    )

    rhc = residual[hc]

    ref_mean = rhc.mean(axis=0)

    ref_sd = rhc.std(
        axis=0,
        ddof=1,
    )

    if (
        not np.isfinite(ref_sd).all()
        or np.any(ref_sd <= 0)
    ):
        raise RuntimeError(
            f"{session}: invalid HC residual SD"
        )

    Z = (
        residual
        - ref_mean[None, :]
    ) / ref_sd[None, :]


    # ------------------------------------------------------------
    # Save session HC reference
    # ------------------------------------------------------------

    gout = GROUPROOT / session
    gout.mkdir(
        parents=True,
        exist_ok=True,
    )

    ref = atlas[
        [
            "roi",
            "label",
            "source",
            "structure",
            "hemisphere",
            "network",
        ]
    ].copy()

    ref["beta_intercept"] = beta[0]
    ref["beta_age_per_year"] = beta[1]
    ref["beta_sex_male"] = beta[2]
    ref["beta_eTIV_per_100k_mm3"] = beta[3]
    ref["hc_residual_mean"] = ref_mean
    ref["hc_residual_sd"] = ref_sd

    ref.to_csv(
        gout
        / "hc_morphometric_reference.tsv",
        sep="\t",
        index=False,
    )


    # ------------------------------------------------------------
    # Individual 416 × 416 networks
    # ------------------------------------------------------------

    for i, r in s.iterrows():

        subject = str(
            r["subject"]
        )

        z = Z[i]

        delta = (
            z[:, None]
            - z[None, :]
        )

        A = np.exp(
            -(delta ** 2)
        )

        np.fill_diagonal(
            A,
            0.0,
        )

        if (
            A.shape != (416,416)
            or not np.isfinite(A).all()
            or not np.allclose(A, A.T)
        ):
            raise RuntimeError(
                f"{subject}/{session}: bad matrix"
            )

        out = (
            PRE
            / subject
            / session
            / "monoplex"
            / "smri"
        )

        np.save(
            out
            / "adjacency_morphometric_similarity.npy",
            A,
        )

        # Already non-negative and suitable
        # for MultiVERSE.
        np.save(
            out
            / "multiverse_input_positive.npy",
            A,
        )

        ztab = atlas[
            ["roi", "label"]
        ].copy()

        ztab["adjusted_residual_mm3"] = (
            residual[i]
        )

        ztab["hc_standardized_z"] = z

        ztab.to_csv(
            out / "adjusted_volume_z.tsv",
            sep="\t",
            index=False,
        )

        qc = {
            "subject":
                subject,
            "session":
                session,
            "analysis_group":
                str(r["analysis_group"]),
            "n_nodes":
                416,
            "reference_group":
                "session-specific HC",
            "n_reference_controls":
                int(hc.sum()),
            "covariates":
                [
                    "age at imaging visit",
                    "sex",
                    "eTIV",
                ],
            "age_source":
                str(r["age_source"]),
            "method":
                (
                    "single-feature individual "
                    "morphometric similarity"
                ),
            "edge_formula":
                "exp(-(z_i-z_j)^2)",
            "diagonal":
                0,
            "status":
                "PASS_SMRI_MONOPLEX",
        }

        (
            out / "qc.json"
        ).write_text(
            json.dumps(
                qc,
                indent=2,
            )
            + "\n"
        )

        status.append({
            "subject":
                subject,
            "session":
                session,
            "analysis_group":
                str(r["analysis_group"]),
            "smri_monoplex_ready":
                True,
        })

    print(
        f"{session}: "
        f"N={len(s)} "
        f"HC={hc.sum()} "
        "PASS"
    )


status = pd.DataFrame(status)

status.to_csv(
    GROUPROOT
    / "smri_monoplex_status.csv",
    index=False,
)

if len(status) != 229:
    raise RuntimeError(
        f"Expected 229 matrices; "
        f"got {len(status)}"
    )

print()
print(
    status.groupby(
        ["session", "analysis_group"]
    ).size()
)

print()
print(
    "PASS — ALL 229 sMRI "
    "MONOPLEX MATRICES GENERATED."
)
