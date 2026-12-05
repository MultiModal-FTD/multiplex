from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as tdist


BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")

PRIMARY = BASE / "derivatives/multiplex/primary_rwrm_v1"
RBASE = (
    BASE
    / "derivatives/multiplex/sensitivity/rwr_parameters"
)

variants = pd.read_csv(
    RBASE / "34_variants.tsv",
    sep="\t",
)

metrics = [
    "integrated_strength",
    "overlapping_strength",
    "multiplex_participation",
    "eigenvector_centrality",
]


def bh_fdr(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]

    q = (
        ranked
        * m
        / np.arange(1, m + 1)
    )

    q = np.minimum.accumulate(
        q[::-1]
    )[::-1]

    q = np.minimum(q, 1.0)

    out = np.empty(m)
    out[order] = q
    return out


def fit_group(x, y):

    group = (
        x["analysis_group"]
        .eq("C9")
        .astype(float)
        .to_numpy()
    )

    age = x["age_years"].to_numpy(float)

    sd = age.std(ddof=1)

    if sd > 0:
        age = (
            age - age.mean()
        ) / sd
    else:
        age = np.zeros_like(age)

    sex = x["sex_male"].to_numpy(float)

    X = np.column_stack(
        [
            np.ones(len(x)),
            group,
            age,
            sex,
        ]
    )

    y = np.asarray(y, float)

    beta, _, rank, _ = np.linalg.lstsq(
        X,
        y,
        rcond=None,
    )

    residual = y - X @ beta
    df = len(y) - rank

    sigma2 = np.sum(
        residual ** 2
    ) / df

    cov = sigma2 * np.linalg.pinv(
        X.T @ X
    )

    se = float(
        np.sqrt(
            cov[1, 1]
        )
    )

    tval = (
        float(beta[1]) / se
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
        "beta_C9": float(beta[1]),
        "se": se,
        "t": tval,
        "p": p,
        "df": int(df),
    }


def fit_stats(d):

    d = d[
        d["analysis_group"].isin(
            ["HC", "C9"]
        )
    ].copy()

    rows = []

    for ses in [
        "ses-M000",
        "ses-M016",
        "ses-M032",
    ]:

        ds = d[
            d["session"] == ses
        ]

        for metric in metrics:

            for roi in range(1, 117):

                x = ds[
                    ds["roi"] == roi
                ].copy()

                fit = fit_group(
                    x,
                    x[metric].to_numpy(float),
                )

                rows.append(
                    {
                        "session": ses,
                        "metric": metric,
                        "roi": roi,
                        **fit,
                    }
                )

    res = pd.DataFrame(rows)
    res["q_fdr"] = np.nan

    for (_, _), idx in res.groupby(
        ["session", "metric"]
    ).groups.items():

        res.loc[idx, "q_fdr"] = bh_fdr(
            res.loc[idx, "p"].to_numpy(float)
        )

    return res


def aggregate_variant(root):

    root = Path(root)

    man = pd.read_csv(
        root / "00_four_layer_manifest.tsv",
        sep="\t",
    )

    if len(man) != 224:
        raise RuntimeError(
            f"{root}: manifest N={len(man)}"
        )

    all_nodes = []
    qcrows = []

    for _, r in man.iterrows():

        sub = str(r["subject"])
        ses = str(r["session"])

        out = (
            root
            / "subject_session"
            / sub
            / ses
        )

        q = json.loads(
            (out / "qc.json").read_text()
        )

        if (
            q.get("status")
            != "PASS_MULTIPLEX_RWR_SENS"
        ):
            raise RuntimeError(
                f"{sub}/{ses}: bad status "
                f"{q.get('status')}"
            )

        n = pd.read_csv(
            out / "node_metrics.tsv",
            sep="\t",
        )

        if len(n) != 116:
            raise RuntimeError(
                f"{sub}/{ses}: nodes={len(n)}"
            )

        n.insert(0, "subject", sub)
        n.insert(1, "session", ses)
        n.insert(
            2,
            "analysis_group",
            str(r["analysis_group"]),
        )
        n.insert(
            3,
            "age_years",
            float(r["age_years"]),
        )
        n.insert(
            4,
            "sex_male",
            float(r["sex_male"]),
        )

        all_nodes.append(n)

        qcrows.append(
            {
                "subject": sub,
                "session": ses,
                "rwr_iterations": int(
                    q["rwr_iterations"]
                ),
                "rwr_final_diff": float(
                    q[
                        "rwr_final_max_seed_l2_diff"
                    ]
                ),
                "embedding_spearman": float(
                    q[
                        "embedding_target_cosine_spearman"
                    ]
                ),
            }
        )

    d = pd.concat(
        all_nodes,
        ignore_index=True,
    )

    if len(d) != 224 * 116:
        raise RuntimeError(
            f"{root}: node rows={len(d)}"
        )

    qc = pd.DataFrame(qcrows)

    return d, qc


primary = pd.read_csv(
    PRIMARY / "04_primary_group_stats_node_metrics.csv"
)

comparison_rows = []
qc_rows = []

for _, v in variants.iterrows():

    name = str(v["variant"])
    root = Path(v["root"])

    print()
    print("VARIANT:", name)

    d, qc = aggregate_variant(root)

    d.to_csv(
        root / "35_node_metrics_long.csv",
        index=False,
    )

    stats = fit_stats(d)

    stats.to_csv(
        root / "35_group_stats_node_metrics.csv",
        index=False,
    )

    merged = primary.merge(
        stats,
        on=[
            "session",
            "metric",
            "roi",
        ],
        suffixes=("_primary", "_variant"),
        validate="one_to_one",
    )

    for label, x in [
        ("ALL", merged),
        *[
            (metric, merged[merged["metric"] == metric])
            for metric in metrics
        ],
    ]:

        a = x[
            "beta_C9_primary"
        ].to_numpy(float)

        b = x[
            "beta_C9_variant"
        ].to_numpy(float)

        pearson = float(
            pearsonr(a, b).statistic
        )

        spearman = float(
            spearmanr(a, b).statistic
        )

        comparison_rows.append(
            {
                "variant": name,
                "metric_group": label,
                "n_pairs": len(x),
                "pearson_beta": pearson,
                "spearman_beta": spearman,
                "sign_agreement": float(
                    np.mean(
                        np.sign(a)
                        == np.sign(b)
                    )
                ),
                "mean_abs_beta_difference": float(
                    np.mean(
                        np.abs(a - b)
                    )
                ),
                "significance_agreement": float(
                    np.mean(
                        (
                            x[
                                "q_fdr_primary"
                            ].to_numpy(float)
                            < 0.05
                        )
                        ==
                        (
                            x[
                                "q_fdr_variant"
                            ].to_numpy(float)
                            < 0.05
                        )
                    )
                ),
            }
        )

    qc_rows.append(
        {
            "variant": name,
            "restart_probability_r": float(
                v["restart_probability_r"]
            ),
            "interlayer_delta": float(
                v["interlayer_delta"]
            ),
            "median_rwr_iterations": float(
                qc["rwr_iterations"].median()
            ),
            "max_rwr_iterations": int(
                qc["rwr_iterations"].max()
            ),
            "max_final_diff": float(
                qc["rwr_final_diff"].max()
            ),
            "median_embedding_spearman": float(
                qc["embedding_spearman"].median()
            ),
        }
    )


cmp = pd.DataFrame(comparison_rows)

cmp.to_csv(
    RBASE / "35_rwr_parameter_concordance.csv",
    index=False,
)

qct = pd.DataFrame(qc_rows)

qct.to_csv(
    RBASE / "35_rwr_parameter_qc.csv",
    index=False,
)

overall = cmp[
    cmp["metric_group"] == "ALL"
].copy()

report = {
    "status": "PASS_RWR_PARAMETER_SENSITIVITY",
    "primary": {
        "restart_probability_r": 0.7,
        "interlayer_delta": 0.5,
    },
    "variants": qct.to_dict(
        orient="records"
    ),
    "overall_concordance": overall.to_dict(
        orient="records"
    ),
    "comparison_scope": (
        "same frozen 116-node four-layer cohort; "
        "only restart probability or interlayer coupling changed"
    ),
}

(
    RBASE / "35_rwr_parameter_report.json"
).write_text(
    json.dumps(report, indent=2)
    + "\n"
)

(
    RBASE / "PASS_35_RWR_PARAMETERS"
).write_text(
    "PASS_RWR_PARAMETER_SENSITIVITY\n"
)

print()
print(json.dumps(report, indent=2))
print()
print("PASS — RWR PARAMETER SENSITIVITY COMPLETE.")
