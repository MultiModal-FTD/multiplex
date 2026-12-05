from pathlib import Path
import json

import numpy as np
import pandas as pd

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
        f"Manifest N={len(manifest)}"
    )

qc_rows = []
metric_rows = []

for _, r in manifest.iterrows():

    sub = str(r["subject"])
    ses = str(r["session"])

    out = (
        OUTROOT
        / sub
        / ses
    )

    qpath = out / "qc.json"

    if not qpath.is_file():
        raise RuntimeError(
            f"Missing QC: {sub}/{ses}"
        )

    q = json.loads(
        qpath.read_text()
    )

    if (
        q.get("status")
        != "PASS_MULTIPLEX_ATLAS416"
    ):
        raise RuntimeError(
            f"{sub}/{ses}: bad status"
        )

    S = np.asarray(
        np.load(
            out
            / "rwr_similarity_directional.npy"
        ),
        dtype=float,
    )

    Sym = np.asarray(
        np.load(
            out
            / "rwr_similarity_sym.npy"
        ),
        dtype=float,
    )

    G = np.asarray(
        np.load(
            out
            / "rwr_graph_sym_diag0.npy"
        ),
        dtype=float,
    )

    W = np.asarray(
        np.load(
            out
            / "embedding_d32.npy"
        ),
        dtype=float,
    )

    if (
        S.shape != (416, 416)
        or not np.isfinite(S).all()
        or not np.allclose(
            S.sum(axis=0),
            1.0,
            atol=1e-8,
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid directional similarity"
        )

    if (
        Sym.shape != (416, 416)
        or not np.isfinite(Sym).all()
        or not np.allclose(
            Sym,
            Sym.T,
            atol=1e-10,
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid symmetric similarity"
        )

    if (
        G.shape != (416, 416)
        or not np.isfinite(G).all()
        or not np.allclose(
            G,
            G.T,
            atol=1e-10,
        )
        or not np.allclose(
            np.diag(G),
            0.0,
            atol=1e-12,
        )
        or np.any(
            G < -1e-12
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid graph copy"
        )

    if (
        W.shape != (416, 32)
        or not np.isfinite(W).all()
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid embedding"
        )

    nodes = pd.read_csv(
        out
        / "node_metrics.tsv",
        sep="\t",
    )

    if (
        len(nodes) != 416
        or nodes["roi"]
        .astype(int)
        .tolist()
        != list(range(1, 417))
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid node table"
        )

    nodes.insert(
        0,
        "subject",
        sub,
    )

    nodes.insert(
        1,
        "session",
        ses,
    )

    nodes.insert(
        2,
        "analysis_group",
        str(
            r["analysis_group"]
        ),
    )

    nodes.insert(
        3,
        "age_years",
        float(
            r["age_years"]
        ),
    )

    nodes.insert(
        4,
        "sex_male",
        float(
            r["sex_male"]
        ),
    )

    metric_rows.append(
        nodes
    )

    qc_rows.append({
        "subject":
            sub,
        "session":
            ses,
        "analysis_group":
            str(
                r["analysis_group"]
            ),
        "rwr_iterations":
            int(
                q["rwr_iterations"]
            ),
        "rwr_final_diff":
            float(
                q[
                    "rwr_final_max_seed_l2_diff"
                ]
            ),
        "embedding_spearman":
            float(
                q[
                    "embedding_target_cosine_spearman"
                ]
            ),
        "status":
            "PASS",
    })


qc = pd.DataFrame(
    qc_rows
)

metrics = pd.concat(
    metric_rows,
    ignore_index=True,
)

if len(qc) != 224:
    raise RuntimeError(
        f"QC N={len(qc)}"
    )

if len(metrics) != 224 * 416:
    raise RuntimeError(
        f"Metric rows={len(metrics)}"
    )

qc.to_csv(
    ROOT
    / "02_multiplex_subject_qc.csv",
    index=False,
)

metrics.to_csv(
    ROOT
    / "03_node_metrics_long.csv",
    index=False,
)

summary = {
    "status":
        "PASS_MULTIPLEX_QC",

    "n_subject_sessions":
        224,

    "n_nodes":
        416,

    "session_counts":
        qc[
            "session"
        ].value_counts().sort_index().to_dict(),

    "group_counts":
        (
            qc.groupby(
                [
                    "session",
                    "analysis_group",
                ]
            ).size()
            .to_dict()
        ),

    "rwr_iterations_max":
        int(
            qc[
                "rwr_iterations"
            ].max()
        ),

    "rwr_final_diff_max":
        float(
            qc[
                "rwr_final_diff"
            ].max()
        ),

    "embedding_spearman_median":
        float(
            qc[
                "embedding_spearman"
            ].median()
        ),
}

# JSON cannot use tuple dictionary keys.
summary[
    "group_counts"
] = [
    {
        "session":
            ses,
        "analysis_group":
            group,
        "n":
            int(n),
    }
    for (
        ses,
        group,
    ), n in (
        qc.groupby(
            [
                "session",
                "analysis_group",
            ]
        ).size().items()
    )
]

(
    ROOT
    / "02_multiplex_qc_summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)

print()
print(
    qc.groupby(
        [
            "session",
            "analysis_group",
        ]
    ).size()
)

print()
print(
    "Median embedding Spearman:",
    qc[
        "embedding_spearman"
    ].median(),
)

print(
    "Max RWR iterations:",
    qc[
        "rwr_iterations"
    ].max(),
)

print()
print(
    "PASS — ALL 224 PRIMARY "
    "MULTIPLEX OUTPUTS QC VERIFIED."
)
