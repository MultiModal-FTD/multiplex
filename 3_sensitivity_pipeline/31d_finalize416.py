from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t as tdist


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/multiplex/sensitivity/atlas416/rwrm_v1"
)

MAN = ROOT / "00_four_layer_manifest.tsv"
OUTROOT = ROOT / "subject_session"

manifest = pd.read_csv(
    MAN,
    sep="\t",
)

if len(manifest) != 224:
    raise RuntimeError(
        "Manifest != 224."
    )


def bh_fdr(p):

    p = np.asarray(
        p,
        dtype=float,
    )

    order = np.argsort(
        p
    )

    ranked = p[
        order
    ]

    m = len(p)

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

    out = np.empty(
        m,
        dtype=float,
    )

    out[
        order
    ] = q

    return out


def fit_group(
    x,
    y,
):

    group = (
        x[
            "analysis_group"
        ]
        .eq("C9")
        .astype(float)
        .to_numpy()
    )

    age = x[
        "age_years"
    ].to_numpy(float)

    sd = age.std(
        ddof=1
    )

    if sd > 0:
        age = (
            age
            - age.mean()
        ) / sd
    else:
        age = np.zeros_like(
            age
        )

    sex = x[
        "sex_male"
    ].to_numpy(float)

    X = np.column_stack([
        np.ones(
            len(x)
        ),
        group,
        age,
        sex,
    ])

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

    se = float(
        np.sqrt(
            cov[1, 1]
        )
    )

    tval = (
        float(
            beta[1]
        )
        / se
        if se > 0
        else np.nan
    )

    p = (
        float(
            2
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

    return {
        "beta_C9":
            float(
                beta[1]
            ),
        "se":
            se,
        "t":
            tval,
        "p":
            p,
        "df":
            int(df),
    }


baseline_all = []
vulnerability_all = []
auc_all = []

for _, r in manifest.iterrows():

    sub = str(
        r["subject"]
    )

    ses = str(
        r["session"]
    )

    out = (
        OUTROOT
        / sub
        / ses
    )

    q = json.loads(
        (
            out
            / "graph_qc.json"
        ).read_text()
    )

    if (
        q.get("status")
        != "PASS_GRAPH_ROBUSTNESS"
    ):
        raise RuntimeError(
            f"{sub}/{ses}: bad graph QC"
        )

    common = {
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
        "sex_male":
            float(
                r["sex_male"]
            ),
    }


    b = pd.read_csv(
        out
        / "graph_metrics_by_density.tsv",
        sep="\t",
    )

    for k, v in common.items():
        b[k] = v

    baseline_all.append(
        b
    )


    v = pd.read_csv(
        out
        / "node_vulnerability.tsv",
        sep="\t",
    )

    for k, value in common.items():
        v[k] = value

    vulnerability_all.append(
        v
    )


    a = pd.read_csv(
        out
        / "targeted_attack_auc.tsv",
        sep="\t",
    )

    for k, value in common.items():
        a[k] = value

    auc_all.append(
        a
    )


baseline = pd.concat(
    baseline_all,
    ignore_index=True,
)

vuln = pd.concat(
    vulnerability_all,
    ignore_index=True,
)

auc = pd.concat(
    auc_all,
    ignore_index=True,
)


baseline.to_csv(
    ROOT
    / "05_graph_metrics_by_density.csv",
    index=False,
)

vuln.to_csv(
    ROOT
    / "05_node_vulnerability.csv",
    index=False,
)

auc.to_csv(
    ROOT
    / "05_targeted_attack_auc.csv",
    index=False,
)


# ---------------------------------------------------------------------------
# Vulnerability -> long format.
# ---------------------------------------------------------------------------

vcols = {
    "vulnerability_lcc_fraction":
        "lcc_fraction",

    "vulnerability_global_efficiency":
        "global_efficiency",

    "vulnerability_algebraic_connectivity":
        "algebraic_connectivity",
}

vlong = vuln.melt(
    id_vars=[
        "subject",
        "session",
        "analysis_group",
        "age_years",
        "sex_male",
        "density",
        "roi",
    ],
    value_vars=list(
        vcols.keys()
    ),
    var_name="vulnerability_column",
    value_name="value",
)

vlong["metric"] = (
    vlong[
        "vulnerability_column"
    ]
    .map(
        vcols
    )
)

vlong = vlong.drop(
    columns=[
        "vulnerability_column"
    ]
)


# Mean across the prespecified 10/20/30% density range.
vmean = (
    vlong
    .groupby(
        [
            "subject",
            "session",
            "analysis_group",
            "age_years",
            "sex_male",
            "roi",
            "metric",
        ],
        as_index=False,
    )["value"]
    .mean()
)

vmean[
    "density_label"
] = "mean_10_20_30"

vlong[
    "density_label"
] = vlong[
    "density"
].map(
    lambda x:
    f"{int(round(x*100))}pct"
)

vcombined = pd.concat(
    [
        vlong.drop(
            columns=["density"]
        ),
        vmean,
    ],
    ignore_index=True,
)


# ---------------------------------------------------------------------------
# Node vulnerability HC-vs-C9.
# ---------------------------------------------------------------------------

infer = vcombined[
    vcombined[
        "analysis_group"
    ].isin(
        ["HC", "C9"]
    )
].copy()

rows = []

for (
    ses,
    density_label,
    metric,
    roi,
), x in infer.groupby(
    [
        "session",
        "density_label",
        "metric",
        "roi",
    ]
):

    fit = fit_group(
        x,
        x["value"],
    )

    rows.append({
        "session":
            ses,
        "density":
            density_label,
        "metric":
            metric,
        "roi":
            int(roi),
        "n":
            len(x),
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
        **fit,
    })


vres = pd.DataFrame(
    rows
)

vres[
    "q_fdr"
] = np.nan

for (
    ses,
    density,
    metric,
), idx in vres.groupby(
    [
        "session",
        "density",
        "metric",
    ]
).groups.items():

    vres.loc[
        idx,
        "q_fdr",
    ] = bh_fdr(
        vres.loc[
            idx,
            "p",
        ].to_numpy(float)
    )


vres.to_csv(
    ROOT
    / "06_vulnerability_group_stats.csv",
    index=False,
)


# ---------------------------------------------------------------------------
# System-level graph metrics and attack AUC.
# ---------------------------------------------------------------------------

base_long = baseline.melt(
    id_vars=[
        "subject",
        "session",
        "analysis_group",
        "age_years",
        "sex_male",
        "density",
    ],
    value_vars=[
        "lcc_fraction",
        "global_efficiency",
        "algebraic_connectivity",
    ],
    var_name="metric",
    value_name="value",
)

base_long[
    "analysis_type"
] = "baseline_graph_metric"


auc_long = auc.rename(
    columns={
        "auc_relative":
            "value"
    }
).copy()

auc_long[
    "analysis_type"
] = "targeted_attack_auc"


system = pd.concat(
    [
        base_long,
        auc_long[
            [
                "subject",
                "session",
                "analysis_group",
                "age_years",
                "sex_male",
                "density",
                "metric",
                "value",
                "analysis_type",
            ]
        ],
    ],
    ignore_index=True,
)


system_mean = (
    system
    .groupby(
        [
            "subject",
            "session",
            "analysis_group",
            "age_years",
            "sex_male",
            "metric",
            "analysis_type",
        ],
        as_index=False,
    )["value"]
    .mean()
)

system_mean[
    "density_label"
] = "mean_10_20_30"

system[
    "density_label"
] = system[
    "density"
].map(
    lambda x:
    f"{int(round(x*100))}pct"
)

system_combined = pd.concat(
    [
        system.drop(
            columns=["density"]
        ),
        system_mean,
    ],
    ignore_index=True,
)


sinfer = system_combined[
    system_combined[
        "analysis_group"
    ].isin(
        ["HC", "C9"]
    )
].copy()

srows = []

for (
    ses,
    analysis_type,
    density_label,
    metric,
), x in sinfer.groupby(
    [
        "session",
        "analysis_type",
        "density_label",
        "metric",
    ]
):

    fit = fit_group(
        x,
        x["value"],
    )

    srows.append({
        "session":
            ses,
        "analysis_type":
            analysis_type,
        "density":
            density_label,
        "metric":
            metric,
        "n":
            len(x),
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
        **fit,
    })


sres = pd.DataFrame(
    srows
)

sres[
    "q_fdr"
] = np.nan

for (
    ses,
    analysis_type,
), idx in sres.groupby(
    [
        "session",
        "analysis_type",
    ]
).groups.items():

    sres.loc[
        idx,
        "q_fdr",
    ] = bh_fdr(
        sres.loc[
            idx,
            "p",
        ].to_numpy(float)
    )


sres.to_csv(
    ROOT
    / "06_global_graph_group_stats.csv",
    index=False,
)


# ---------------------------------------------------------------------------
# Final gate.
# ---------------------------------------------------------------------------

primary_stats = pd.read_csv(
    ROOT
    / "04_primary_group_stats_node_metrics.csv"
)

if len(primary_stats) != (
    3
    * 4
    * 416
):
    raise RuntimeError(
        f"Primary stats rows={len(primary_stats)}"
    )

if len(
    manifest[
        manifest[
            "analysis_group"
        ].isin(
            ["HC", "C9"]
        )
    ]
) != 221:
    raise RuntimeError(
        "HC/C9 count is not 221."
    )


report = {
    "status":
        "PASS_ATLAS416_DOWNSTREAM",

    "pipeline":
        "PREVDEMALS_ATLAS416_RWRM_V1",

    "four_layer_subject_sessions":
        224,

    "four_layer_HC_C9":
        221,

    "session_counts": {
        "ses-M000":
            81,
        "ses-M016":
            74,
        "ses-M032":
            69,
    },

    "integration": {
        "smri":
            "morphometric similarity",
        "dwi":
            "log1p SIFT2",
        "fmri":
            "absolute Fisher-z",
        "pet":
            "positive Huang matrix",
        "restart_r":
            0.7,
        "delta":
            0.5,
        "equal_modality_prior":
            True,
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

    "graph_densities":
        [
            0.10,
            0.20,
            0.30,
        ],

    "group_model":
        (
            "session-specific "
            "C9 vs HC + age + sex"
        ),

    "completed_outputs": [
        "RWR-M directional similarity",
        "symmetrized integrated network",
        "d32 embedding",
        "overlapping strength",
        "multiplex participation",
        "integrated strength",
        "eigenvector centrality",
        "regional HC-vs-C9 statistics",
        "LCC robustness",
        "global efficiency robustness",
        "algebraic connectivity robustness",
        "single-node vulnerability",
        "targeted attack curves",
        "targeted attack AUC",
        "graph HC-vs-C9 statistics",
    ],
}

(
    ROOT
    / "31_atlas416_downstream_report.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

(
    ROOT
    / "PASS_31_ATLAS416_DOWNSTREAM"
).write_text(
    "PASS_ATLAS416_DOWNSTREAM\n"
)

print()
print("=" * 70)
print(
    "PASS — ATLAS416 DOWNSTREAM ANALYSIS COMPLETE"
)
print("=" * 70)
print()
print(
    "Four-layer visits : 224"
)
print(
    "HC/C9 inference   : 221"
)
print()
print(
    "Primary node stats:",
    ROOT
    / "04_primary_group_stats_node_metrics.csv"
)
print(
    "Vulnerability:",
    ROOT
    / "06_vulnerability_group_stats.csv"
)
print(
    "Global graph:",
    ROOT
    / "06_global_graph_group_stats.csv"
)
