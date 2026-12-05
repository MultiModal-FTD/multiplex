from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")

P = BASE / "derivatives/multiplex/primary_rwrm_v1"
A = BASE / "derivatives/multiplex/sensitivity/atlas416/rwrm_v1"

OUT = (
    BASE
    / "derivatives/multiplex/sensitivity"
    / "atlas_resolution_comparison"
)
OUT.mkdir(parents=True, exist_ok=True)

AT116 = (
    BASE
    / "atlases/custom/atlas_schaefer100-17N_TianS1-16_merged"
    / "atlas_schaefer100-17N_TianS1-16_merged.tsv"
)

AT416 = (
    BASE
    / "atlases/custom/atlas_schaefer400-17N_TianS1-16_merged"
    / "atlas_schaefer400-17N_TianS1-16_merged.tsv"
)

PASS31 = A / "PASS_31_ATLAS416_DOWNSTREAM"

if not PASS31.is_file():
    raise RuntimeError(f"Missing Step31 marker: {PASS31}")

if PASS31.read_text().strip() != "PASS_ATLAS416_DOWNSTREAM":
    raise RuntimeError("Unexpected Step31 marker.")

for f in [
    P / "04_primary_group_stats_node_metrics.csv",
    A / "04_primary_group_stats_node_metrics.csv",
    P / "06_vulnerability_group_stats.csv",
    A / "06_vulnerability_group_stats.csv",
    P / "06_global_graph_group_stats.csv",
    A / "06_global_graph_group_stats.csv",
    AT116,
    AT416,
]:
    if not f.is_file():
        raise RuntimeError(f"Missing required file: {f}")


def load_atlas(path, expected_n):
    a = pd.read_csv(path, sep="\t")

    required = {
        "roi",
        "label",
        "source",
        "structure",
        "hemisphere",
        "network",
    }

    if not required.issubset(a.columns):
        raise RuntimeError(
            f"{path}: metadata columns={list(a.columns)}"
        )

    if len(a) != expected_n:
        raise RuntimeError(
            f"{path}: N={len(a)}, expected {expected_n}"
        )

    if a["roi"].astype(int).tolist() != list(
        range(1, expected_n + 1)
    ):
        raise RuntimeError(f"{path}: ROI ordering invalid")

    return a


a116 = load_atlas(AT116, 116)
a416 = load_atlas(AT416, 416)

c116 = a116[a116["source"] == "Schaefer2018"].copy()
c416 = a416[a416["source"] == "Schaefer2018"].copy()

t116 = a116[a116["source"] != "Schaefer2018"].copy()
t416 = a416[a416["source"] != "Schaefer2018"].copy()

net116 = sorted(c116["network"].dropna().astype(str).unique())
net416 = sorted(c416["network"].dropna().astype(str).unique())

if net116 != net416:
    raise RuntimeError(
        f"Cortical network sets differ:\n116={net116}\n416={net416}"
    )

if len(net116) != 17:
    raise RuntimeError(
        f"Expected 17 cortical networks; got {len(net116)}"
    )

lab116 = sorted(t116["label"].astype(str).tolist())
lab416 = sorted(t416["label"].astype(str).tolist())

if lab116 != lab416:
    raise RuntimeError(
        "Tian label sets are not identical between atlases."
    )

if len(lab116) != 16:
    raise RuntimeError(
        f"Expected 16 Tian labels; got {len(lab116)}"
    )


def regional_node_summary(root, atlas):
    d = pd.read_csv(
        root / "04_primary_group_stats_node_metrics.csv"
    )

    d = d.merge(
        atlas[
            [
                "roi",
                "label",
                "source",
                "structure",
                "network",
            ]
        ],
        on="roi",
        how="left",
        validate="many_to_one",
    )

    cortex = d[
        d["source"] == "Schaefer2018"
    ].copy()

    cortex["significant"] = (
        cortex["q_fdr"].astype(float) < 0.05
    ).astype(float)

    cortex = (
        cortex
        .groupby(
            [
                "session",
                "metric",
                "network",
            ],
            as_index=False,
        )
        .agg(
            beta_C9=("beta_C9", "mean"),
            beta_C9_median=("beta_C9", "median"),
            sig_fraction=("significant", "mean"),
            n_parcels=("roi", "size"),
        )
    )

    tian = d[
        d["source"] != "Schaefer2018"
    ].copy()

    tian = tian[
        [
            "session",
            "metric",
            "label",
            "beta_C9",
            "t",
            "p",
            "q_fdr",
        ]
    ].copy()

    return cortex, tian


def vulnerability_summary(root, atlas):
    d = pd.read_csv(
        root / "06_vulnerability_group_stats.csv"
    )

    d = d.merge(
        atlas[
            [
                "roi",
                "label",
                "source",
                "structure",
                "network",
            ]
        ],
        on="roi",
        how="left",
        validate="many_to_one",
    )

    cortex = d[
        d["source"] == "Schaefer2018"
    ].copy()

    cortex["significant"] = (
        cortex["q_fdr"].astype(float) < 0.05
    ).astype(float)

    cortex = (
        cortex
        .groupby(
            [
                "session",
                "density",
                "metric",
                "network",
            ],
            as_index=False,
        )
        .agg(
            beta_C9=("beta_C9", "mean"),
            beta_C9_median=("beta_C9", "median"),
            sig_fraction=("significant", "mean"),
            n_parcels=("roi", "size"),
        )
    )

    tian = d[
        d["source"] != "Schaefer2018"
    ].copy()

    tian = tian[
        [
            "session",
            "density",
            "metric",
            "label",
            "beta_C9",
            "t",
            "p",
            "q_fdr",
        ]
    ].copy()

    return cortex, tian


def merge_effects(x, y, keys):
    z = x.merge(
        y,
        on=keys,
        how="inner",
        suffixes=("_116", "_416"),
        validate="one_to_one",
    )
    return z


def safe_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    good = np.isfinite(x) & np.isfinite(y)

    x = x[good]
    y = y[good]

    if len(x) < 3:
        return np.nan, np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan

    return (
        float(pearsonr(x, y).statistic),
        float(spearmanr(x, y).statistic),
    )


def concordance_rows(
    d,
    category,
    grouping=None,
):
    rows = []

    groups = [("ALL", d)]

    if grouping is not None:
        for key, x in d.groupby(grouping):
            if not isinstance(key, tuple):
                key = (key,)
            label = "|".join(map(str, key))
            groups.append((label, x))

    for label, x in groups:
        b116 = x["beta_C9_116"].to_numpy(float)
        b416 = x["beta_C9_416"].to_numpy(float)

        pearson, spearman = safe_corr(
            b116,
            b416,
        )

        sign = float(
            np.mean(
                np.sign(b116)
                == np.sign(b416)
            )
        )

        row = {
            "category": category,
            "group": label,
            "n_pairs": int(len(x)),
            "pearson_beta": pearson,
            "spearman_beta": spearman,
            "sign_agreement": sign,
            "mean_abs_beta_difference": float(
                np.mean(
                    np.abs(
                        b116 - b416
                    )
                )
            ),
            "median_abs_beta_difference": float(
                np.median(
                    np.abs(
                        b116 - b416
                    )
                )
            ),
        }

        if (
            "sig_fraction_116" in x.columns
            and "sig_fraction_416" in x.columns
        ):
            row[
                "mean_abs_sig_fraction_difference"
            ] = float(
                np.mean(
                    np.abs(
                        x["sig_fraction_116"].to_numpy(float)
                        - x["sig_fraction_416"].to_numpy(float)
                    )
                )
            )

        if (
            "q_fdr_116" in x.columns
            and "q_fdr_416" in x.columns
        ):
            s116 = (
                x["q_fdr_116"].to_numpy(float) < 0.05
            )
            s416 = (
                x["q_fdr_416"].to_numpy(float) < 0.05
            )

            row["significance_agreement"] = float(
                np.mean(s116 == s416)
            )
            row["n_significant_116"] = int(s116.sum())
            row["n_significant_416"] = int(s416.sum())
            row["n_significant_both"] = int(
                (s116 & s416).sum()
            )

        rows.append(row)

    return rows


# ------------------------------------------------------------------
# Node metrics
# ------------------------------------------------------------------

nc116, nt116 = regional_node_summary(P, a116)
nc416, nt416 = regional_node_summary(A, a416)

node_cortex = merge_effects(
    nc116,
    nc416,
    ["session", "metric", "network"],
)

node_tian = merge_effects(
    nt116,
    nt416,
    ["session", "metric", "label"],
)

node_cortex.to_csv(
    OUT / "32_node_cortex_yeo17_comparison.csv",
    index=False,
)

node_tian.to_csv(
    OUT / "32_node_tian16_comparison.csv",
    index=False,
)


# ------------------------------------------------------------------
# Vulnerability
# ------------------------------------------------------------------

vc116, vt116 = vulnerability_summary(P, a116)
vc416, vt416 = vulnerability_summary(A, a416)

vuln_cortex = merge_effects(
    vc116,
    vc416,
    [
        "session",
        "density",
        "metric",
        "network",
    ],
)

vuln_tian = merge_effects(
    vt116,
    vt416,
    [
        "session",
        "density",
        "metric",
        "label",
    ],
)

vuln_cortex.to_csv(
    OUT / "32_vulnerability_cortex_yeo17_comparison.csv",
    index=False,
)

vuln_tian.to_csv(
    OUT / "32_vulnerability_tian16_comparison.csv",
    index=False,
)


# ------------------------------------------------------------------
# Global graph effects — exact direct comparison
# ------------------------------------------------------------------

g116 = pd.read_csv(
    P / "06_global_graph_group_stats.csv"
)

g416 = pd.read_csv(
    A / "06_global_graph_group_stats.csv"
)

global_graph = merge_effects(
    g116,
    g416,
    [
        "session",
        "analysis_type",
        "density",
        "metric",
    ],
)

global_graph.to_csv(
    OUT / "32_global_graph_comparison.csv",
    index=False,
)


# ------------------------------------------------------------------
# Concordance
# ------------------------------------------------------------------

rows = []

rows += concordance_rows(
    node_cortex,
    "node_cortex_yeo17",
    ["session", "metric"],
)

rows += concordance_rows(
    node_tian,
    "node_tian16",
    ["session", "metric"],
)

rows += concordance_rows(
    vuln_cortex,
    "vulnerability_cortex_yeo17",
    ["session", "density", "metric"],
)

rows += concordance_rows(
    vuln_tian,
    "vulnerability_tian16",
    ["session", "density", "metric"],
)

rows += concordance_rows(
    global_graph,
    "global_graph",
    ["session", "analysis_type", "metric"],
)

summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / "32_atlas_resolution_concordance_summary.csv",
    index=False,
)


def overall(category):
    x = summary[
        (summary["category"] == category)
        & (summary["group"] == "ALL")
    ]

    if len(x) != 1:
        raise RuntimeError(
            f"Missing overall row for {category}"
        )

    r = x.iloc[0]

    return {
        "n_pairs": int(r["n_pairs"]),
        "pearson_beta": (
            None
            if pd.isna(r["pearson_beta"])
            else float(r["pearson_beta"])
        ),
        "spearman_beta": (
            None
            if pd.isna(r["spearman_beta"])
            else float(r["spearman_beta"])
        ),
        "sign_agreement": float(
            r["sign_agreement"]
        ),
        "mean_abs_beta_difference": float(
            r["mean_abs_beta_difference"]
        ),
    }


report = {
    "status": "PASS_ATLAS_RESOLUTION_SENSITIVITY",
    "comparison": (
        "Schaefer100-17N + TianS1-16 versus "
        "Schaefer400-17N + TianS1-16"
    ),
    "paired_primary_cohort": True,
    "n_subject_sessions": 224,
    "hc_c9_subject_sessions": 221,
    "cortical_common_scale": "Yeo-17 network",
    "cortical_aggregation": (
        "mean fitted C9-minus-HC beta across parcels "
        "within each Yeo-17 network"
    ),
    "subcortical_common_scale": "exact Tian S1-16 label",
    "model_already_fitted_at_each_resolution": (
        "session-specific metric ~ C9 + age_z + sex_male"
    ),
    "categories": {
        "node_cortex_yeo17": overall(
            "node_cortex_yeo17"
        ),
        "node_tian16": overall(
            "node_tian16"
        ),
        "vulnerability_cortex_yeo17": overall(
            "vulnerability_cortex_yeo17"
        ),
        "vulnerability_tian16": overall(
            "vulnerability_tian16"
        ),
        "global_graph": overall(
            "global_graph"
        ),
    },
}

(
    OUT / "32_atlas_resolution_report.json"
).write_text(
    json.dumps(report, indent=2)
    + "\n"
)

(
    OUT / "PASS_32_ATLAS_RESOLUTION"
).write_text(
    "PASS_ATLAS_RESOLUTION_SENSITIVITY\n"
)

print(json.dumps(report, indent=2))
print()
print("PASS — ATLAS RESOLUTION SENSITIVITY COMPLETE.")
