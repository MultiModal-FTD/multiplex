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

DATA = (
    ROOT
    / "03_node_metrics_long.csv"
)

d = pd.read_csv(
    DATA
)

d = d[
    d[
        "analysis_group"
    ].isin(
        ["HC", "C9"]
    )
].copy()

metrics = [
    "integrated_strength",
    "overlapping_strength",
    "multiplex_participation",
    "eigenvector_centrality",
]


def bh_fdr(p):

    p = np.asarray(
        p,
        dtype=float,
    )

    m = len(p)

    order = np.argsort(
        p
    )

    ranked = p[
        order
    ]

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
        ].eq("C9")
        .astype(float)
        .to_numpy()
    )

    age = x[
        "age_years"
    ].to_numpy(float)

    age_sd = age.std(
        ddof=1
    )

    if age_sd > 0:
        age = (
            age
            - age.mean()
        ) / age_sd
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

    if df <= 0:
        raise RuntimeError(
            "Non-positive residual df."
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
            2.0
            * tdist.sf(
                abs(tval),
                df,
            )
        )
        if np.isfinite(tval)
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


rows = []

for ses in [
    "ses-M000",
    "ses-M016",
    "ses-M032",
]:

    ds = d[
        d["session"] == ses
    ].copy()

    for metric in metrics:

        for roi in range(
            1,
            417,
        ):

            x = ds[
                ds["roi"] == roi
            ].copy()

            if len(x) == 0:
                raise RuntimeError(
                    f"{ses}/{metric}/ROI{roi}: no data"
                )

            y = x[
                metric
            ].to_numpy(float)

            fit = fit_group(
                x,
                y,
            )

            rows.append({
                "session":
                    ses,
                "metric":
                    metric,
                "roi":
                    roi,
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
                "mean_HC":
                    float(
                        x.loc[
                            x[
                                "analysis_group"
                            ]
                            == "HC",
                            metric,
                        ].mean()
                    ),
                "mean_C9":
                    float(
                        x.loc[
                            x[
                                "analysis_group"
                            ]
                            == "C9",
                            metric,
                        ].mean()
                    ),
                **fit,
            })


res = pd.DataFrame(
    rows
)

res["q_fdr"] = np.nan

for (
    ses,
    metric,
), idx in res.groupby(
    [
        "session",
        "metric",
    ]
).groups.items():

    p = res.loc[
        idx,
        "p",
    ].to_numpy(float)

    res.loc[
        idx,
        "q_fdr",
    ] = bh_fdr(
        p
    )


res.to_csv(
    ROOT
    / "04_primary_group_stats_node_metrics.csv",
    index=False,
)

metadata = {
    "status":
        "PASS_ATLAS416_NODE_GROUP_STATS",

    "design":
        "independent cross-sectional models by session",

    "contrast":
        "C9 minus HC",

    "model":
        "metric ~ C9 + age_z + sex_male",

    "unknown_excluded":
        True,

    "fdr":
        (
            "Benjamini-Hochberg within "
            "session x metric across 416 ROIs"
        ),
}

(
    ROOT
    / "04_primary_group_stats_model.json"
).write_text(
    json.dumps(
        metadata,
        indent=2,
    )
    + "\n"
)

print(
    res.groupby(
        [
            "session",
            "metric",
        ]
    )["q_fdr"]
    .apply(
        lambda x:
        int(
            (x < 0.05).sum()
        )
    )
)

print()
print(
    "PASS — PRIMARY HC-VS-C9 "
    "REGIONAL MULTIPLEX MODELS COMPLETE."
)
