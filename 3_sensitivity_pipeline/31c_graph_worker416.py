from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import (
    connected_components,
    dijkstra,
)


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/multiplex/sensitivity/atlas416/rwrm_v1"
)

MAN = ROOT / "00_four_layer_manifest.tsv"
CONFIG = ROOT / "00_multiplex_config.json"
OUTROOT = ROOT / "subject_session"

manifest = pd.read_csv(
    MAN,
    sep="\t",
)

cfg = json.loads(
    CONFIG.read_text()
)

task_id = int(
    os.environ[
        "SLURM_ARRAY_TASK_ID"
    ]
)

hit = manifest[
    manifest["task_id"] == task_id
]

if len(hit) != 1:
    raise RuntimeError(
        f"task={task_id}: rows={len(hit)}"
    )

r = hit.iloc[0]

sub = str(r["subject"])
ses = str(r["session"])

out = (
    OUTROOT
    / sub
    / ses
)

Gfull = np.asarray(
    np.load(
        out
        / "rwr_graph_sym_diag0.npy"
    ),
    dtype=float,
)

N = Gfull.shape[0]

if (
    Gfull.shape != (416, 416)
    or not np.isfinite(
        Gfull
    ).all()
    or not np.allclose(
        Gfull,
        Gfull.T,
        atol=1e-10,
    )
    or np.any(
        Gfull < -1e-12
    )
):
    raise RuntimeError(
        "Invalid integrated graph."
    )


densities = [
    float(x)
    for x in cfg[
        "graph_densities"
    ]
]


def threshold_proportional(
    A,
    density,
):

    n = A.shape[0]

    iu = np.triu_indices(
        n,
        1,
    )

    vals = A[
        iu
    ]

    m = len(vals)

    k = int(
        round(
            density
            * m
        )
    )

    k = max(
        1,
        min(
            k,
            m,
        ),
    )

    idx = np.argpartition(
        vals,
        -k,
    )[-k:]

    B = np.zeros_like(
        A
    )

    rows = iu[0][idx]
    cols = iu[1][idx]

    B[
        rows,
        cols,
    ] = vals[
        idx
    ]

    B[
        cols,
        rows,
    ] = vals[
        idx
    ]

    np.fill_diagonal(
        B,
        0.0,
    )

    return B


def graph_metrics(A):

    n = A.shape[0]

    if n < 2:
        return {
            "lcc_fraction":
                0.0,
            "global_efficiency":
                0.0,
            "algebraic_connectivity":
                0.0,
        }

    binary = sparse.csr_matrix(
        (
            A > 0
        ).astype(
            np.int8
        )
    )

    _, labels = connected_components(
        binary,
        directed=False,
    )

    counts = np.bincount(
        labels
    )

    lcc = float(
        counts.max()
        / n
    )

    dist_edge = np.zeros_like(
        A,
        dtype=float,
    )

    pos = A > 0

    dist_edge[
        pos
    ] = (
        1.0
        / A[pos]
    )

    D = dijkstra(
        sparse.csr_matrix(
            dist_edge
        ),
        directed=False,
        unweighted=False,
    )

    mask = (
        np.isfinite(D)
        & (D > 0)
    )

    inv = np.zeros_like(
        D,
        dtype=float,
    )

    inv[
        mask
    ] = (
        1.0
        / D[mask]
    )

    efficiency = float(
        inv.sum()
        / (
            n
            * (n - 1)
        )
    )

    degree = A.sum(
        axis=1
    )

    lap = (
        np.diag(
            degree
        )
        - A
    )

    eigenvalues = np.linalg.eigvalsh(
        lap
    )

    algebraic = float(
        max(
            0.0,
            eigenvalues[1],
        )
    )

    return {
        "lcc_fraction":
            lcc,
        "global_efficiency":
            efficiency,
        "algebraic_connectivity":
            algebraic,
    }


baseline_rows = []
vulnerability_rows = []
curve_rows = []
auc_rows = []

# Static attack order from the full integrated network.
attack_order = np.argsort(
    -Gfull.sum(
        axis=1
    )
)

for density in densities:

    B = threshold_proportional(
        Gfull,
        density,
    )

    base = graph_metrics(
        B
    )

    baseline_rows.append({
        "density":
            density,
        **base,
    })


    # ------------------------------------------------------------------
    # Single-node vulnerability.
    # ------------------------------------------------------------------

    for roi0 in range(N):

        keep = np.ones(
            N,
            dtype=bool,
        )

        keep[
            roi0
        ] = False

        Br = B[
            np.ix_(
                keep,
                keep,
            )
        ]

        removed = graph_metrics(
            Br
        )

        row = {
            "density":
                density,
            "roi":
                roi0 + 1,
        }

        for metric in [
            "lcc_fraction",
            "global_efficiency",
            "algebraic_connectivity",
        ]:

            denom = base[
                metric
            ]

            if abs(
                denom
            ) > 1e-15:

                v = (
                    denom
                    - removed[
                        metric
                    ]
                ) / denom

            else:
                v = np.nan

            row[
                "vulnerability_"
                + metric
            ] = v

        vulnerability_rows.append(
            row
        )


    # ------------------------------------------------------------------
    # Progressive targeted attack.
    #
    # Static ordering by full-network integrated strength.
    # The density-matched graph is fixed before node removal.
    # ------------------------------------------------------------------

    rel_by_metric = {
        "lcc_fraction":
            [],
        "global_efficiency":
            [],
        "algebraic_connectivity":
            [],
    }

    xvals = []

    for k in range(
        0,
        N - 1,
    ):

        removed_nodes = (
            attack_order[
                :k
            ]
        )

        keep = np.ones(
            N,
            dtype=bool,
        )

        keep[
            removed_nodes
        ] = False

        Br = B[
            np.ix_(
                keep,
                keep,
            )
        ]

        gm = graph_metrics(
            Br
        )

        frac_removed = (
            k
            / N
        )

        xvals.append(
            frac_removed
        )

        curve_row = {
            "density":
                density,
            "n_removed":
                k,
            "fraction_removed":
                frac_removed,
        }

        for metric in [
            "lcc_fraction",
            "global_efficiency",
            "algebraic_connectivity",
        ]:

            denom = base[
                metric
            ]

            rel = (
                gm[
                    metric
                ] / denom
                if abs(
                    denom
                ) > 1e-15
                else np.nan
            )

            curve_row[
                metric
            ] = gm[
                metric
            ]

            curve_row[
                "relative_"
                + metric
            ] = rel

            rel_by_metric[
                metric
            ].append(
                rel
            )

        curve_rows.append(
            curve_row
        )


    # Force terminal point at total removal = 1 with robustness 0.
    x_auc = np.asarray(
        xvals + [1.0],
        dtype=float,
    )

    for metric in [
        "lcc_fraction",
        "global_efficiency",
        "algebraic_connectivity",
    ]:

        y = np.asarray(
            rel_by_metric[
                metric
            ]
            + [0.0],
            dtype=float,
        )

        good = np.isfinite(
            y
        )

        auc = float(
            np.trapz(
                y[good],
                x_auc[good],
            )
        )

        auc_rows.append({
            "density":
                density,
            "metric":
                metric,
            "auc_relative":
                auc,
        })


pd.DataFrame(
    baseline_rows
).to_csv(
    out
    / "graph_metrics_by_density.tsv",
    sep="\t",
    index=False,
)

pd.DataFrame(
    vulnerability_rows
).to_csv(
    out
    / "node_vulnerability.tsv",
    sep="\t",
    index=False,
)

pd.DataFrame(
    curve_rows
).to_csv(
    out
    / "targeted_attack_curves.tsv",
    sep="\t",
    index=False,
)

pd.DataFrame(
    auc_rows
).to_csv(
    out
    / "targeted_attack_auc.tsv",
    sep="\t",
    index=False,
)


qc = {
    "subject":
        sub,
    "session":
        ses,
    "densities":
        densities,
    "threshold":
        "weighted proportional density",
    "distance":
        "1/weight",
    "vulnerability":
        "(m(G)-m(G\\i))/m(G)",
    "attack":
        "static targeted integrated-strength ordering",
    "status":
        "PASS_GRAPH_ROBUSTNESS",
}

(
    out
    / "graph_qc.json"
).write_text(
    json.dumps(
        qc,
        indent=2,
    )
    + "\n"
)

print(
    f"PASS GRAPH "
    f"{task_id:03d} "
    f"{sub} {ses}"
)
