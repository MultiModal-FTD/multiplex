from pathlib import Path
import json
import re
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")

PRIMARY = BASE / "derivatives/multiplex/primary_rwrm_v1"
OUT = BASE / "derivatives/multiplex/final_science/phenotype_associations"

PHENO = Path(
    "/network/iss/levy/migliaccio/multiscale/data/"
    "phenotypic/prevdemals/Phenotypic_PrevDemAls_merged.csv"
)

METRICS = [
    "integrated_strength",
    "overlapping_strength",
    "multiplex_participation",
    "eigenvector_centrality",
]

# Imaging -> phenotypic visit correspondence already established for PREVDEMALS.
SESSION_MAP = {
    "ses-M000": "M000",
    "ses-M016": "M018",
    "ses-M032": "M036",
}

# Direction indicates whether larger raw scores mean greater impairment.
# -1 = higher score is better, therefore reverse for impairment-oriented beta.
# +1 = higher score is worse.
PHENOTYPES = {
    # Cognition
    "MATTIS": ("MATTIS", "cognitive", -1),
    "BREF_total": ("BREF_total", "cognitive", -1),
    "TMT_B_minus_A": ("TMT-B-A", "cognitive", +1),
    "Hayling_B_errors": ("Hayling partie B erreurs", "cognitive", +1),
    "Digit_span_backward": ("Empan_chiffres_inverse", "cognitive", -1),
    "RLRI_delayed_recall": ("RLRI_RLD", "cognitive", -1),
    "Benson_recall": ("Rappel_Benson", "cognitive", -1),
    "Animal_fluency": ("FV_Animaux", "cognitive", -1),
    "Boston_naming_34": ("Boston Deno 34 items", "cognitive", -1),
    "Emotion_recognition": ("Score_total_Emotions", "cognitive", -1),

    # Clinical / behavioural / biological
    "CDR_SoB": ("CDR SoB", "clinical", +1),
    "FTLD_NACC": ("FTLD-NACC Global score", "clinical", +1),
    "FBI_total": ("Score Total FBI /72", "clinical", +1),
    "NPI_total": ("SCORE TOTAL NPI /144", "clinical", +1),
    "Starkstein": ("Starkstein sujet", "clinical", +1),
    "NfL": ("NFL Corrected Mean", "biomarker", +1),
}

MIN_N = 20

OUT.mkdir(parents=True, exist_ok=True)


def norm_subject(x):
    x = "" if pd.isna(x) else str(x)
    x = re.sub(r"^sub-", "", x, flags=re.I)
    x = re.sub(r"[^A-Za-z0-9]", "", x)
    return x.upper()


def numeric(s):
    # Handles PREVDEMALS decimal commas and textual missing values.
    x = (
        s.astype(str)
         .str.strip()
         .replace(
            {
                "": np.nan,
                "nan": np.nan,
                "NaN": np.nan,
                "NA": np.nan,
                "N/A": np.nan,
                "NF": np.nan,
                "ND": np.nan,
                "na": np.nan,
                "RAS": np.nan,
            }
         )
         .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(x, errors="coerce")


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)

    ok = np.isfinite(p)

    if ok.any():
        q[ok] = multipletests(
            p[ok],
            alpha=0.05,
            method="fdr_bh",
        )[1]

    return q


metrics_file = PRIMARY / "03_node_metrics_long.csv"

if not metrics_file.exists():
    raise FileNotFoundError(metrics_file)

if not PHENO.exists():
    raise FileNotFoundError(PHENO)

m = pd.read_csv(metrics_file)

required_m = {
    "subject",
    "session",
    "analysis_group",
    "age_years",
    "sex_male",
    "roi",
    *METRICS,
}

missing = required_m - set(m.columns)

if missing:
    raise RuntimeError(
        f"Missing multiplex columns: {sorted(missing)}"
    )

m = m[
    m["analysis_group"].isin(["HC", "C9"])
].copy()

m["subject_key"] = m["subject"].map(norm_subject)
m["phenotype_session"] = m["session"].map(SESSION_MAP)

if m["phenotype_session"].isna().any():
    bad = sorted(
        m.loc[
            m["phenotype_session"].isna(),
            "session",
        ].unique()
    )
    raise RuntimeError(
        f"Unmapped imaging sessions: {bad}"
    )

# Semicolon is the actual PREVDEMALS delimiter.
p = pd.read_csv(
    PHENO,
    sep=";",
    dtype=str,
    low_memory=False,
    encoding="utf-8-sig",
)

for c in ["Subject", "Session"]:
    if c not in p.columns:
        raise RuntimeError(
            f"Phenotype file missing required column: {c}"
        )

p["subject_key"] = p["Subject"].map(norm_subject)
p["Session"] = p["Session"].astype(str).str.strip()

needed_raw = [v[0] for v in PHENOTYPES.values()]

missing_pheno = [
    c for c in needed_raw
    if c not in p.columns
]

if missing_pheno:
    raise RuntimeError(
        "Missing phenotype variables: "
        + ", ".join(missing_pheno)
    )

# Restrict before duplicate audit.
p = p[
    p["Session"].isin(
        sorted(set(SESSION_MAP.values()))
    )
].copy()

dup = (
    p.groupby(
        ["subject_key", "Session"],
        dropna=False,
    )
    .size()
    .reset_index(name="n_rows")
)

dup = dup[dup["n_rows"] > 1]

dup.to_csv(
    OUT / "00_duplicate_subject_session_audit.csv",
    index=False,
)

if len(dup):
    raise RuntimeError(
        f"Duplicate phenotype subject-session rows found: "
        f"{len(dup)}. See duplicate audit."
    )

keep = [
    "subject_key",
    "Session",
    *needed_raw,
]

p = p[keep].copy()

for c in needed_raw:
    p[c] = numeric(p[c])

joined = m.merge(
    p,
    left_on=[
        "subject_key",
        "phenotype_session",
    ],
    right_on=[
        "subject_key",
        "Session",
    ],
    how="left",
    validate="many_to_one",
    indicator=True,
)

# One row per subject-session for audit.
audit = (
    joined[
        [
            "subject",
            "session",
            "analysis_group",
            "subject_key",
            "phenotype_session",
            "_merge",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        ["session", "analysis_group", "subject"]
    )
)

audit.to_csv(
    OUT / "01_subject_session_join_audit.csv",
    index=False,
)

support_rows = []
model_rows = []

for phenotype, (
    raw_col,
    family,
    impairment_direction,
) in PHENOTYPES.items():

    for session in SESSION_MAP:

        ss = joined[
            joined["session"].eq(session)
        ].copy()

        # Support is subject-level, not ROI-level.
        subj_support = (
            ss[
                [
                    "subject",
                    "analysis_group",
                    raw_col,
                ]
            ]
            .drop_duplicates("subject")
        )

        xall = subj_support[raw_col]

        support_rows.append(
            {
                "phenotype": phenotype,
                "raw_column": raw_col,
                "family": family,
                "session": session,
                "n_imaging_subjects": int(
                    subj_support["subject"].nunique()
                ),
                "n_with_phenotype": int(
                    xall.notna().sum()
                ),
                "n_HC_with_phenotype": int(
                    (
                        subj_support[
                            "analysis_group"
                        ].eq("HC")
                        & xall.notna()
                    ).sum()
                ),
                "n_C9_with_phenotype": int(
                    (
                        subj_support[
                            "analysis_group"
                        ].eq("C9")
                        & xall.notna()
                    ).sum()
                ),
                "phenotype_mean": float(
                    xall.mean()
                ) if xall.notna().any() else np.nan,
                "phenotype_sd": float(
                    xall.std(ddof=1)
                ) if xall.notna().sum() > 1 else np.nan,
            }
        )

        for metric in METRICS:

            for roi in range(1, 117):

                z = ss[
                    ss["roi"].eq(roi)
                ][
                    [
                        metric,
                        raw_col,
                        "analysis_group",
                        "age_years",
                        "sex_male",
                    ]
                ].copy()

                z["phenotype"] = numeric(
                    z[raw_col]
                )
                z[metric] = pd.to_numeric(
                    z[metric],
                    errors="coerce",
                )
                z["age_years"] = pd.to_numeric(
                    z["age_years"],
                    errors="coerce",
                )
                z["sex_male"] = pd.to_numeric(
                    z["sex_male"],
                    errors="coerce",
                )

                z = z.replace(
                    [np.inf, -np.inf],
                    np.nan,
                ).dropna(
                    subset=[
                        metric,
                        "phenotype",
                        "analysis_group",
                        "age_years",
                        "sex_male",
                    ]
                )

                n = len(z)
                n_hc = int(
                    z["analysis_group"].eq("HC").sum()
                )
                n_c9 = int(
                    z["analysis_group"].eq("C9").sum()
                )

                row = {
                    "session": session,
                    "phenotype": phenotype,
                    "raw_column": raw_col,
                    "family": family,
                    "metric": metric,
                    "roi": roi,
                    "n": n,
                    "n_HC": n_hc,
                    "n_C9": n_c9,
                    "beta_phenotype": np.nan,
                    "beta_impairment": np.nan,
                    "se": np.nan,
                    "t": np.nan,
                    "p": np.nan,
                    "df": np.nan,
                    "phenotype_direction_for_impairment":
                        impairment_direction,
                }

                if (
                    n < MIN_N
                    or z["phenotype"].nunique() < 3
                    or z["age_years"].nunique() < 2
                ):
                    model_rows.append(row)
                    continue

                ph_sd = z["phenotype"].std(ddof=0)
                age_sd = z["age_years"].std(ddof=0)

                if (
                    not np.isfinite(ph_sd)
                    or ph_sd <= 0
                    or not np.isfinite(age_sd)
                    or age_sd <= 0
                ):
                    model_rows.append(row)
                    continue

                z["phenotype_z"] = (
                    z["phenotype"]
                    - z["phenotype"].mean()
                ) / ph_sd

                z["age_z"] = (
                    z["age_years"]
                    - z["age_years"].mean()
                ) / age_sd

                z["C9"] = (
                    z["analysis_group"].eq("C9")
                ).astype(float)

                X = z[
                    [
                        "phenotype_z",
                        "C9",
                        "age_z",
                        "sex_male",
                    ]
                ]

                X = sm.add_constant(
                    X,
                    has_constant="add",
                )

                try:
                    fit = sm.OLS(
                        z[metric].astype(float),
                        X.astype(float),
                    ).fit()

                    beta = float(
                        fit.params["phenotype_z"]
                    )

                    row.update(
                        {
                            "beta_phenotype": beta,
                            "beta_impairment":
                                beta
                                * impairment_direction,
                            "se": float(
                                fit.bse["phenotype_z"]
                            ),
                            "t": float(
                                fit.tvalues[
                                    "phenotype_z"
                                ]
                            ),
                            "p": float(
                                fit.pvalues[
                                    "phenotype_z"
                                ]
                            ),
                            "df": float(
                                fit.df_resid
                            ),
                        }
                    )

                except Exception:
                    pass

                model_rows.append(row)

models = pd.DataFrame(model_rows)

# FDR family exactly:
# session × phenotype × multiplex metric × 116 ROIs.
models["q_fdr"] = np.nan

for _, idx in models.groupby(
    [
        "session",
        "phenotype",
        "metric",
    ],
    sort=False,
).groups.items():

    idx = list(idx)

    models.loc[
        idx,
        "q_fdr",
    ] = bh(
        models.loc[idx, "p"].to_numpy()
    )

models["fdr_significant"] = (
    models["q_fdr"] < 0.05
)

models = models.sort_values(
    [
        "session",
        "phenotype",
        "metric",
        "roi",
    ]
)

models.to_csv(
    OUT / "02_phenotype_models.csv",
    index=False,
)

support = pd.DataFrame(
    support_rows
).sort_values(
    [
        "family",
        "phenotype",
        "session",
    ]
)

support.to_csv(
    OUT / "03_phenotype_support.csv",
    index=False,
)

sig = models[
    models["fdr_significant"]
].copy()

sig = sig.sort_values(
    [
        "q_fdr",
        "p",
    ]
)

sig.to_csv(
    OUT / "04_fdr_significant_associations.csv",
    index=False,
)

# Compact map table for downstream BrainMaps / manuscript work.
maps = models[
    [
        "session",
        "phenotype",
        "family",
        "metric",
        "roi",
        "n",
        "beta_phenotype",
        "beta_impairment",
        "p",
        "q_fdr",
    ]
].copy()

maps.to_csv(
    OUT / "05_phenotype_regional_gradients.csv",
    index=False,
)

variables = pd.DataFrame(
    [
        {
            "phenotype": k,
            "raw_column": v[0],
            "family": v[1],
            "impairment_direction": v[2],
        }
        for k, v in PHENOTYPES.items()
    ]
)

variables.to_csv(
    OUT / "00_phenotype_variables.tsv",
    sep="\t",
    index=False,
)

report = {
    "status": "PASS_PHENOTYPE_ASSOCIATIONS",
    "primary_source": str(metrics_file),
    "phenotype_source": str(PHENO),
    "imaging_subject_sessions": int(
        audit.shape[0]
    ),
    "session_mapping": SESSION_MAP,
    "n_phenotypes": len(PHENOTYPES),
    "n_cognitive": int(
        sum(
            v[1] == "cognitive"
            for v in PHENOTYPES.values()
        )
    ),
    "n_clinical_or_biomarker": int(
        sum(
            v[1] != "cognitive"
            for v in PHENOTYPES.values()
        )
    ),
    "metrics": METRICS,
    "n_model_rows": int(len(models)),
    "n_finite_models": int(
        np.isfinite(
            models["beta_phenotype"]
        ).sum()
    ),
    "n_fdr_significant": int(
        models[
            "fdr_significant"
        ].sum()
    ),
    "minimum_model_n": MIN_N,
    "model": (
        "regional_metric ~ phenotype_z + C9 "
        "+ age_z + sex_male"
    ),
    "fdr_family": (
        "116 ROIs within each "
        "session x phenotype x metric"
    ),
}

with open(
    OUT / "06_phenotype_report.json",
    "w",
) as f:
    json.dump(
        report,
        f,
        indent=2,
    )

with open(
    OUT / "PASS_09_PHENOTYPE_ASSOCIATIONS",
    "w",
) as f:
    f.write(
        "PASS_PHENOTYPE_ASSOCIATIONS\n"
    )

print("=" * 72)
print("PASS — PHENOTYPE ASSOCIATIONS COMPLETE")
print("=" * 72)
print(json.dumps(report, indent=2))

if len(sig):
    print()
    print("FDR-SIGNIFICANT ASSOCIATIONS")
    print(
        sig[
            [
                "session",
                "phenotype",
                "metric",
                "roi",
                "n",
                "beta_impairment",
                "p",
                "q_fdr",
            ]
        ]
        .head(40)
        .to_string(index=False)
    )
else:
    print()
    print(
        "No phenotype-region associations "
        "survived ROI-wise FDR."
    )
