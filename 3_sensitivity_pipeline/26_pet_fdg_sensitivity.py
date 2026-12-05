#!/usr/bin/env python3

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import (
    pearsonr,
    spearmanr,
    t as tdist,
    ttest_ind,
)


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRIMARY = (
    BASE
    / "derivatives/multiplex/primary_rwrm_v1"
)

OUT = (
    BASE
    / "derivatives/multiplex/sensitivity/pet_fdg"
)

RAW = BASE / "raw"

MAN = (
    PRIMARY
    / "00_four_layer_manifest.tsv"
)

NODE_DATA = (
    PRIMARY
    / "03_node_metrics_long.csv"
)

PRIMARY_STATS = (
    PRIMARY
    / "04_primary_group_stats_node_metrics.csv"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# Require completed frozen primary pipeline.
# ---------------------------------------------------------------------

marker = (
    PRIMARY
    / "STEPS_1_TO_6_COMPLETE"
)

if (
    not marker.is_file()
    or marker.read_text().strip()
    != "PASS_STEPS_1_TO_6"
):
    raise RuntimeError(
        "Primary steps 1-6 are not frozen PASS."
    )


manifest = pd.read_csv(
    MAN,
    sep="\t",
)

nodes = pd.read_csv(
    NODE_DATA,
)

primary = pd.read_csv(
    PRIMARY_STATS,
)


if len(manifest) != 224:
    raise RuntimeError(
        f"Manifest N={len(manifest)}, expected 224."
    )

if len(nodes) != 224 * 116:
    raise RuntimeError(
        f"Node rows={len(nodes)}, expected {224*116}."
    )

if len(primary) != 3 * 4 * 116:
    raise RuntimeError(
        f"Primary stats rows={len(primary)}."
    )


metrics = [
    "integrated_strength",
    "overlapping_strength",
    "multiplex_participation",
    "eigenvector_centrality",
]


# ---------------------------------------------------------------------
# PET metadata extraction.
# ---------------------------------------------------------------------

meta_rows = []

for _, r in manifest.iterrows():

    sub = str(r["subject"])
    ses = str(r["session"])

    petdir = (
        RAW
        / sub
        / ses
        / "pet"
    )

    js = sorted(
        petdir.glob("*_pet.json")
    )

    if len(js) != 1:
        raise RuntimeError(
            f"{sub}/{ses}: expected exactly 1 PET JSON, "
            f"found {len(js)}."
        )

    path = js[0]

    meta = json.loads(
        path.read_text()
    )

    raw_tracer = str(
        meta.get(
            "TracerName",
            "",
        )
    ).strip()

    filename_tracer = ""

    for part in path.name.split("_"):
        if part.startswith("trc-"):
            filename_tracer = (
                part[4:]
            )
            break

    tracer_source = (
        raw_tracer
        or filename_tracer
    )

    if tracer_source.upper().startswith(
        "FDG"
    ):
        tracer_norm = "FDG"
    else:
        tracer_norm = (
            tracer_source
            or "MISSING"
        )

    model_raw = str(
        meta.get(
            "ManufacturersModelName",
            "",
        )
    ).strip()

    model_norm = re.sub(
        r"\s+",
        "",
        model_raw,
    ).upper()

    manufacturer = str(
        meta.get(
            "Manufacturer",
            "",
        )
    ).strip().upper()

    units = str(
        meta.get(
            "Units",
            "",
        )
    ).strip().upper()

    inj = meta.get(
        "InjectionStart"
    )

    scan = meta.get(
        "ScanStart"
    )

    try:
        uptake_sec = (
            float(scan)
            - float(inj)
        )

        if not np.isfinite(
            uptake_sec
        ):
            uptake_sec = np.nan

    except Exception:
        uptake_sec = np.nan

    meta_rows.append({
        "subject":
            sub,

        "session":
            ses,

        "analysis_group":
            str(
                r[
                    "analysis_group"
                ]
            ),

        "json_path":
            str(path),

        "tracer_raw":
            raw_tracer,

        "tracer_filename":
            filename_tracer,

        "tracer_norm":
            tracer_norm,

        "InjectionStart":
            inj,

        "ScanStart":
            scan,

        "uptake_delay_sec":
            uptake_sec,

        "uptake_delay_min":
            (
                uptake_sec / 60.0
                if np.isfinite(
                    uptake_sec
                )
                else np.nan
            ),

        "AcquisitionTime":
            meta.get(
                "AcquisitionTime"
            ),

        "TimeZero":
            meta.get(
                "TimeZero"
            ),

        "FrameDuration":
            str(
                meta.get(
                    "FrameDuration"
                )
            ),

        "Manufacturer":
            manufacturer,

        "Model_raw":
            model_raw,

        "Model_norm":
            model_norm,

        "Units":
            units,
    })


pet = pd.DataFrame(
    meta_rows
)


if len(pet) != 224:
    raise RuntimeError(
        "PET metadata table is not 224 rows."
    )


# ---------------------------------------------------------------------
# Hard identity / scanner gates.
# ---------------------------------------------------------------------

tracers = set(
    pet[
        "tracer_norm"
    ].dropna().unique()
)

if tracers != {"FDG"}:
    raise RuntimeError(
        f"Unexpected biological tracer set: {tracers}"
    )


manufacturers = set(
    pet[
        "Manufacturer"
    ].dropna().unique()
)

if manufacturers != {"SIEMENS"}:
    raise RuntimeError(
        f"Unexpected manufacturer set: {manufacturers}"
    )


models = set(
    pet[
        "Model_norm"
    ].dropna().unique()
)

if len(models) != 1:
    raise RuntimeError(
        f"Multiple normalized scanner models: {models}"
    )


units = set(
    pet[
        "Units"
    ].dropna().unique()
)

if units != {"BQML"}:
    raise RuntimeError(
        f"Unexpected PET units: {units}"
    )


pet.to_csv(
    OUT
    / "00_pet_metadata_224.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Availability summary.
# ---------------------------------------------------------------------

availability = (
    pet
    .groupby(
        [
            "session",
            "analysis_group",
        ],
        dropna=False,
    )
    .agg(
        n_visits=(
            "subject",
            "size",
        ),
        n_uptake_available=(
            "uptake_delay_sec",
            "count",
        ),
        uptake_mean_min=(
            "uptake_delay_min",
            "mean",
        ),
        uptake_sd_min=(
            "uptake_delay_min",
            "std",
        ),
        uptake_min_min=(
            "uptake_delay_min",
            "min",
        ),
        uptake_median_min=(
            "uptake_delay_min",
            "median",
        ),
        uptake_max_min=(
            "uptake_delay_min",
            "max",
        ),
    )
    .reset_index()
)

availability.to_csv(
    OUT
    / "01_uptake_availability_by_session_group.csv",
    index=False,
)


# ---------------------------------------------------------------------
# M032 timing sensitivity population.
# ---------------------------------------------------------------------

m032meta = pet[
    (
        pet["session"]
        == "ses-M032"
    )
    & (
        pet[
            "analysis_group"
        ].isin(
            ["HC", "C9"]
        )
    )
].copy()


if len(m032meta) != 68:
    raise RuntimeError(
        f"M032 HC/C9 N={len(m032meta)}, expected 68."
    )


if (
    m032meta[
        "uptake_delay_sec"
    ].notna().sum()
    != 68
):
    raise RuntimeError(
        "M032 HC/C9 uptake timing is not complete."
    )


# Explicit centering/scaling.
uptake_mean = float(
    m032meta[
        "uptake_delay_sec"
    ].mean()
)

uptake_sd = float(
    m032meta[
        "uptake_delay_sec"
    ].std(
        ddof=1
    )
)

if uptake_sd <= 0:
    raise RuntimeError(
        "No M032 uptake timing variation."
    )


m032meta[
    "uptake_z"
] = (
    (
        m032meta[
            "uptake_delay_sec"
        ]
        - uptake_mean
    )
    / uptake_sd
)


# Group balance in uptake time.
hc_uptake = (
    m032meta.loc[
        m032meta[
            "analysis_group"
        ] == "HC",
        "uptake_delay_min",
    ]
    .to_numpy(float)
)

c9_uptake = (
    m032meta.loc[
        m032meta[
            "analysis_group"
        ] == "C9",
        "uptake_delay_min",
    ]
    .to_numpy(float)
)

tt = ttest_ind(
    c9_uptake,
    hc_uptake,
    equal_var=False,
)

balance = pd.DataFrame([
    {
        "session":
            "ses-M032",

        "n_HC":
            len(hc_uptake),

        "n_C9":
            len(c9_uptake),

        "mean_HC_min":
            float(
                hc_uptake.mean()
            ),

        "mean_C9_min":
            float(
                c9_uptake.mean()
            ),

        "difference_C9_minus_HC_min":
            float(
                c9_uptake.mean()
                - hc_uptake.mean()
            ),

        "welch_t":
            float(tt.statistic),

        "welch_p":
            float(tt.pvalue),
    }
])

balance.to_csv(
    OUT
    / "02_m032_uptake_group_balance.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Statistical utilities.
# ---------------------------------------------------------------------

def bh_fdr(p):

    p = np.asarray(
        p,
        dtype=float,
    )

    out = np.full(
        len(p),
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(
        p
    )

    if not valid.any():
        return out

    pv = p[
        valid
    ]

    order = np.argsort(
        pv
    )

    ranked = pv[
        order
    ]

    m = len(ranked)

    q = (
        ranked
        * m
        / np.arange(
            1,
            m + 1,
        )
    )

    q = np.minimum.accumulate(
        q[::-1]
    )[::-1]

    q = np.minimum(
        q,
        1.0,
    )

    temp = np.empty(
        m,
        dtype=float,
    )

    temp[
        order
    ] = q

    out[
        valid
    ] = temp

    return out


def standardized_age(x):

    age = x[
        "age_years"
    ].to_numpy(
        dtype=float
    )

    sd = age.std(
        ddof=1
    )

    if sd <= 0:
        return np.zeros_like(
            age
        )

    return (
        age
        - age.mean()
    ) / sd


def fit_ols(
    x,
    y,
    *,
    include_uptake=False,
    include_interaction=False,
):

    group = (
        x[
            "analysis_group"
        ]
        .eq("C9")
        .astype(float)
        .to_numpy()
    )

    age = standardized_age(
        x
    )

    sex = x[
        "sex_male"
    ].to_numpy(
        dtype=float
    )

    columns = [
        np.ones(
            len(x)
        ),
        group,
        age,
        sex,
    ]

    names = [
        "intercept",
        "C9",
        "age_z",
        "sex_male",
    ]

    if include_uptake:

        uptake = x[
            "uptake_z"
        ].to_numpy(
            dtype=float
        )

        columns.append(
            uptake
        )

        names.append(
            "uptake_z"
        )

        if include_interaction:

            columns.append(
                group
                * uptake
            )

            names.append(
                "C9_x_uptake_z"
            )

    X = np.column_stack(
        columns
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    beta, _, rank, _ = (
        np.linalg.lstsq(
            X,
            y,
            rcond=None,
        )
    )

    residual = (
        y
        - X @ beta
    )

    df = (
        len(y)
        - rank
    )

    if df <= 0:
        raise RuntimeError(
            "Non-positive residual degrees of freedom."
        )

    sigma2 = (
        np.sum(
            residual ** 2
        )
        / df
    )

    cov = (
        sigma2
        * np.linalg.pinv(
            X.T @ X
        )
    )

    result = {
        "n":
            int(len(y)),

        "rank":
            int(rank),

        "df":
            int(df),
    }

    for j, name in enumerate(
        names
    ):

        se = float(
            np.sqrt(
                max(
                    cov[j, j],
                    0.0,
                )
            )
        )

        b = float(
            beta[j]
        )

        tval = (
            b / se
            if se > 0
            else np.nan
        )

        p = (
            float(
                2.0
                * tdist.sf(
                    abs(tval),
                    df,
                )
            )
            if np.isfinite(
                tval
            )
            else np.nan
        )

        result[
            f"beta_{name}"
        ] = b

        result[
            f"se_{name}"
        ] = se

        result[
            f"t_{name}"
        ] = tval

        result[
            f"p_{name}"
        ] = p

    return result


# ---------------------------------------------------------------------
# Merge M032 metadata into completed node-level multiplex metrics.
# ---------------------------------------------------------------------

m032 = nodes[
    (
        nodes[
            "session"
        ]
        == "ses-M032"
    )
    & (
        nodes[
            "analysis_group"
        ].isin(
            ["HC", "C9"]
        )
    )
].copy()


m032 = m032.merge(
    m032meta[
        [
            "subject",
            "session",
            "uptake_delay_sec",
            "uptake_delay_min",
            "uptake_z",
        ]
    ],
    on=[
        "subject",
        "session",
    ],
    how="left",
    validate="many_to_one",
)


if len(m032) != (
    68
    * 116
):
    raise RuntimeError(
        f"M032 regional rows={len(m032)}."
    )

if m032[
    "uptake_z"
].isna().any():
    raise RuntimeError(
        "Missing M032 uptake timing after merge."
    )


# ---------------------------------------------------------------------
# Reproduce primary M032 model, then add uptake and interaction.
# ---------------------------------------------------------------------

rows = []

for metric in metrics:

    for roi in range(
        1,
        117,
    ):

        x = m032[
            m032[
                "roi"
            ] == roi
        ].copy()

        if len(x) != 68:
            raise RuntimeError(
                f"{metric}/ROI{roi}: N={len(x)}"
            )

        y = x[
            metric
        ].to_numpy(
            dtype=float
        )

        baseline = fit_ols(
            x,
            y,
            include_uptake=False,
        )

        adjusted = fit_ols(
            x,
            y,
            include_uptake=True,
            include_interaction=False,
        )

        interaction = fit_ols(
            x,
            y,
            include_uptake=True,
            include_interaction=True,
        )

        ref = primary[
            (
                primary[
                    "session"
                ]
                == "ses-M032"
            )
            & (
                primary[
                    "metric"
                ]
                == metric
            )
            & (
                primary[
                    "roi"
                ]
                == roi
            )
        ]

        if len(ref) != 1:
            raise RuntimeError(
                f"Primary reference not unique: "
                f"{metric}/ROI{roi}"
            )

        ref = ref.iloc[0]

        rows.append({
            "session":
                "ses-M032",

            "metric":
                metric,

            "roi":
                roi,

            "n":
                68,

            "n_HC":
                int(
                    (
                        x[
                            "analysis_group"
                        ]
                        == "HC"
                    ).sum()
                ),

            "n_C9":
                int(
                    (
                        x[
                            "analysis_group"
                        ]
                        == "C9"
                    ).sum()
                ),

            "primary_beta_C9":
                float(
                    ref[
                        "beta_C9"
                    ]
                ),

            "primary_p_C9":
                float(
                    ref[
                        "p"
                    ]
                ),

            "primary_q_C9":
                float(
                    ref[
                        "q_fdr"
                    ]
                ),

            "refit_primary_beta_C9":
                float(
                    baseline[
                        "beta_C9"
                    ]
                ),

            "refit_primary_p_C9":
                float(
                    baseline[
                        "p_C9"
                    ]
                ),

            "adjusted_beta_C9":
                float(
                    adjusted[
                        "beta_C9"
                    ]
                ),

            "adjusted_se_C9":
                float(
                    adjusted[
                        "se_C9"
                    ]
                ),

            "adjusted_t_C9":
                float(
                    adjusted[
                        "t_C9"
                    ]
                ),

            "adjusted_p_C9":
                float(
                    adjusted[
                        "p_C9"
                    ]
                ),

            "adjusted_beta_uptake_z":
                float(
                    adjusted[
                        "beta_uptake_z"
                    ]
                ),

            "adjusted_p_uptake_z":
                float(
                    adjusted[
                        "p_uptake_z"
                    ]
                ),

            "interaction_beta_C9":
                float(
                    interaction[
                        "beta_C9"
                    ]
                ),

            "interaction_p_C9":
                float(
                    interaction[
                        "p_C9"
                    ]
                ),

            "interaction_beta_uptake_z":
                float(
                    interaction[
                        "beta_uptake_z"
                    ]
                ),

            "interaction_p_uptake_z":
                float(
                    interaction[
                        "p_uptake_z"
                    ]
                ),

            "interaction_beta_C9_x_uptake_z":
                float(
                    interaction[
                        "beta_C9_x_uptake_z"
                    ]
                ),

            "interaction_p_C9_x_uptake_z":
                float(
                    interaction[
                        "p_C9_x_uptake_z"
                    ]
                ),
        })


res = pd.DataFrame(
    rows
)


# ---------------------------------------------------------------------
# Verify our primary-model reproduction before interpreting sensitivity.
# ---------------------------------------------------------------------

res[
    "primary_refit_abs_diff"
] = np.abs(
    res[
        "primary_beta_C9"
    ]
    - res[
        "refit_primary_beta_C9"
    ]
)

max_refit_diff = float(
    res[
        "primary_refit_abs_diff"
    ].max()
)

if max_refit_diff > 1e-10:
    raise RuntimeError(
        "Failed to reproduce primary M032 C9 betas. "
        f"Max abs difference={max_refit_diff}"
    )


# ---------------------------------------------------------------------
# FDR within each metric across 116 regions.
# ---------------------------------------------------------------------

res[
    "adjusted_q_C9"
] = np.nan

res[
    "adjusted_q_uptake_z"
] = np.nan

res[
    "interaction_q_C9"
] = np.nan

res[
    "interaction_q_uptake_z"
] = np.nan

res[
    "interaction_q_C9_x_uptake_z"
] = np.nan


for metric, idx in res.groupby(
    "metric"
).groups.items():

    res.loc[
        idx,
        "adjusted_q_C9",
    ] = bh_fdr(
        res.loc[
            idx,
            "adjusted_p_C9",
        ].to_numpy(float)
    )

    res.loc[
        idx,
        "adjusted_q_uptake_z",
    ] = bh_fdr(
        res.loc[
            idx,
            "adjusted_p_uptake_z",
        ].to_numpy(float)
    )

    res.loc[
        idx,
        "interaction_q_C9",
    ] = bh_fdr(
        res.loc[
            idx,
            "interaction_p_C9",
        ].to_numpy(float)
    )

    res.loc[
        idx,
        "interaction_q_uptake_z",
    ] = bh_fdr(
        res.loc[
            idx,
            "interaction_p_uptake_z",
        ].to_numpy(float)
    )

    res.loc[
        idx,
        "interaction_q_C9_x_uptake_z",
    ] = bh_fdr(
        res.loc[
            idx,
            "interaction_p_C9_x_uptake_z",
        ].to_numpy(float)
    )


res[
    "delta_beta_adjusted_minus_primary"
] = (
    res[
        "adjusted_beta_C9"
    ]
    - res[
        "primary_beta_C9"
    ]
)


res.to_csv(
    OUT
    / "03_m032_regional_fdg_timing_sensitivity.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Concordance of primary and timing-adjusted regional C9 effects.
# ---------------------------------------------------------------------

concordance_rows = []

for metric in metrics:

    x = res[
        res[
            "metric"
        ]
        == metric
    ].copy()

    primary_beta = x[
        "primary_beta_C9"
    ].to_numpy(float)

    adjusted_beta = x[
        "adjusted_beta_C9"
    ].to_numpy(float)

    pearson = pearsonr(
        primary_beta,
        adjusted_beta,
    )

    spearman = spearmanr(
        primary_beta,
        adjusted_beta,
    )

    sign_agreement = float(
        np.mean(
            np.sign(
                primary_beta
            )
            == np.sign(
                adjusted_beta
            )
        )
    )

    concordance_rows.append({
        "metric":
            metric,

        "n_regions":
            116,

        "pearson_r_primary_vs_adjusted":
            float(
                pearson.statistic
            ),

        "pearson_p":
            float(
                pearson.pvalue
            ),

        "spearman_rho_primary_vs_adjusted":
            float(
                spearman.statistic
            ),

        "spearman_p":
            float(
                spearman.pvalue
            ),

        "sign_agreement_fraction":
            sign_agreement,

        "mean_abs_beta_change":
            float(
                np.mean(
                    np.abs(
                        adjusted_beta
                        - primary_beta
                    )
                )
            ),

        "median_abs_beta_change":
            float(
                np.median(
                    np.abs(
                        adjusted_beta
                        - primary_beta
                    )
                )
            ),

        "max_abs_beta_change":
            float(
                np.max(
                    np.abs(
                        adjusted_beta
                        - primary_beta
                    )
                )
            ),

        "n_primary_q_lt_005":
            int(
                (
                    x[
                        "primary_q_C9"
                    ]
                    < 0.05
                ).sum()
            ),

        "n_adjusted_q_lt_005":
            int(
                (
                    x[
                        "adjusted_q_C9"
                    ]
                    < 0.05
                ).sum()
            ),

        "n_interaction_q_lt_005":
            int(
                (
                    x[
                        "interaction_q_C9_x_uptake_z"
                    ]
                    < 0.05
                ).sum()
            ),
    })


concordance = pd.DataFrame(
    concordance_rows
)

concordance.to_csv(
    OUT
    / "04_m032_primary_vs_fdg_adjusted_concordance.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Final report.
# ---------------------------------------------------------------------

session_availability = (
    pet
    .groupby(
        "session"
    )[
        "uptake_delay_sec"
    ]
    .agg(
        [
            "count",
            "mean",
            "std",
            "min",
            "median",
            "max",
        ]
    )
    .reset_index()
)

session_availability[
    [
        "mean",
        "std",
        "min",
        "median",
        "max",
    ]
] = (
    session_availability[
        [
            "mean",
            "std",
            "min",
            "median",
            "max",
        ]
    ]
    / 60.0
)


report = {
    "status":
        "PASS_FDG_ACQUISITION_SENSITIVITY",

    "primary_pipeline":
        "PREVDEMALS_PRIMARY_RWRM_V1",

    "n_four_layer_visits":
        224,

    "tracer_identity":
        {
            "normalized_tracers":
                sorted(
                    tracers
                ),

            "n_FDG":
                int(
                    (
                        pet[
                            "tracer_norm"
                        ]
                        == "FDG"
                    ).sum()
                ),

            "raw_tracer_labels":
                {
                    str(k):
                        int(v)
                    for k, v
                    in pet[
                        "tracer_raw"
                    ]
                    .value_counts(
                        dropna=False
                    )
                    .items()
                },
        },

    "scanner":
        {
            "manufacturers":
                sorted(
                    manufacturers
                ),

            "normalized_models":
                sorted(
                    models
                ),

            "units":
                sorted(
                    units
                ),
        },

    "uptake_availability":
        json.loads(
            session_availability.to_json(
                orient="records"
            )
        ),

    "primary_timing_sensitivity_session":
        "ses-M032",

    "M032_HC_C9_n":
        68,

    "M032_uptake_mean_minutes":
        uptake_mean / 60.0,

    "M032_uptake_sd_minutes":
        uptake_sd / 60.0,

    "M032_uptake_min_minutes":
        float(
            m032meta[
                "uptake_delay_min"
            ].min()
        ),

    "M032_uptake_max_minutes":
        float(
            m032meta[
                "uptake_delay_min"
            ].max()
        ),

    "models":
        {
            "primary":
                "metric ~ C9 + age_z + sex_male",

            "timing_adjusted":
                "metric ~ C9 + age_z + sex_male + uptake_z",

            "interaction":
                (
                    "metric ~ C9 + age_z + sex_male "
                    "+ uptake_z + C9:uptake_z"
                ),
        },

    "primary_refit_max_abs_beta_difference":
        max_refit_diff,

    "regional_concordance":
        json.loads(
            concordance.to_json(
                orient="records"
            )
        ),

    "interpretive_scope":
        {
            "M032":
                (
                    "primary FDG uptake-timing sensitivity; "
                    "complete timing metadata"
                ),

            "M016":
                (
                    "descriptive/exploratory only; "
                    "incomplete timing metadata"
                ),

            "M000":
                (
                    "no inferential timing model; "
                    "timing metadata essentially unavailable"
                ),
        },
}


(
    OUT
    / "05_fdg_sensitivity_report.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)


(
    OUT
    / "PASS_FDG_SENSITIVITY"
).write_text(
    "PASS_FDG_ACQUISITION_SENSITIVITY\n"
)


print()
print("=" * 72)
print("PASS — FDG ACQUISITION SENSITIVITY COMPLETE")
print("=" * 72)

print()
print("Tracer:")
print(
    pet[
        "tracer_norm"
    ].value_counts()
)

print()
print("Timing availability:")
print(
    pet.groupby(
        "session"
    )[
        "uptake_delay_sec"
    ].count()
)

print()
print("M032 HC/C9 N:", 68)
print(
    "M032 uptake range:",
    f"{m032meta['uptake_delay_min'].min():.1f}",
    "to",
    f"{m032meta['uptake_delay_min'].max():.1f}",
    "minutes",
)

print()
print(
    "Primary refit max beta difference:",
    max_refit_diff,
)

print()
print("Concordance:")
print(
    concordance.to_string(
        index=False
    )
)

print()
print(
    "REPORT:",
    OUT
    / "05_fdg_sensitivity_report.json",
)
