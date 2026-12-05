from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/multiplex/sensitivity"
    / "atlas416/rwrm_v1"
)

MAN = (
    ROOT
    / "00_four_layer_manifest.tsv"
)

OUTROOT = (
    ROOT
    / "subject_session"
)

REPORT = (
    ROOT
    / "30_rwrm416_qc_summary.json"
)

TABLE = (
    ROOT
    / "30_rwrm416_qc.tsv"
)

PASS = (
    ROOT
    / "PASS_30_RWRM416"
)


m = pd.read_csv(
    MAN,
    sep="\t",
)

if len(m) != 224:
    raise RuntimeError(
        f"Manifest N={len(m)}, expected 224."
    )


rows = []

for _, r in m.iterrows():

    task = int(
        r["task_id"]
    )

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

    qpath = (
        out
        / "qc.json"
    )

    if not qpath.is_file():
        raise RuntimeError(
            f"Missing QC: task {task} {sub}/{ses}"
        )

    q = json.loads(
        qpath.read_text()
    )

    if (
        q.get("status")
        != "PASS_MULTIPLEX_ATLAS416"
    ):
        raise RuntimeError(
            f"Bad worker status: "
            f"task {task} {sub}/{ses}: "
            f"{q.get('status')}"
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
        S.shape != (416,416)
        or not np.isfinite(S).all()
        or not np.allclose(
            S.sum(axis=0),
            1.0,
            atol=1e-8,
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid directional RWR matrix."
        )

    if (
        Sym.shape != (416,416)
        or not np.isfinite(Sym).all()
        or not np.allclose(
            Sym,
            Sym.T,
            atol=1e-10,
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid symmetric RWR matrix."
        )

    if (
        G.shape != (416,416)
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
            f"{sub}/{ses}: invalid integrated graph."
        )

    if (
        W.shape != (416,32)
        or not np.isfinite(W).all()
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid d32 embedding."
        )

    norms = np.linalg.norm(
        W,
        axis=1,
    )

    if np.any(
        norms <= 0
    ):
        raise RuntimeError(
            f"{sub}/{ses}: zero embedding norm."
        )


    # Exact integration files also required.
    for name in [
        "integration_smri.npy",
        "integration_dwi_log1p_sift2.npy",
        "integration_fmri_abs_fisher_z.npy",
        "integration_pet_positive_huang.npy",
    ]:

        p = out / name

        if not p.is_file():
            raise RuntimeError(
                f"Missing integration copy: {p}"
            )

        A = np.asarray(
            np.load(p),
            dtype=float,
        )

        if (
            A.shape != (416,416)
            or not np.isfinite(A).all()
        ):
            raise RuntimeError(
                f"Invalid integration copy: {p}"
            )


    rows.append({
        "task_id":
            task,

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
                q[
                    "rwr_iterations"
                ]
            ),

        "rwr_final_max_seed_l2_diff":
            float(
                q[
                    "rwr_final_max_seed_l2_diff"
                ]
            ),

        "rwr_column_sum_min":
            float(
                q[
                    "rwr_column_sum_min"
                ]
            ),

        "rwr_column_sum_max":
            float(
                q[
                    "rwr_column_sum_max"
                ]
            ),

        "embedding_target_cosine_spearman":
            float(
                q[
                    "embedding_target_cosine_spearman"
                ]
            ),

        "embedding_norm_min":
            float(
                q[
                    "embedding_norm_min"
                ]
            ),

        "embedding_norm_max":
            float(
                q[
                    "embedding_norm_max"
                ]
            ),
    })


d = pd.DataFrame(
    rows
)

d.to_csv(
    TABLE,
    sep="\t",
    index=False,
)


report = {
    "status":
        "PASS_ATLAS416_RWRM",

    "pipeline":
        "PREVDEMALS_ATLAS416_RWRM_V1",

    "n_subject_sessions":
        224,

    "session_counts":
        (
            m["session"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),

    "n_nodes":
        416,

    "n_modalities":
        4,

    "restart_probability_r":
        0.7,

    "interlayer_delta":
        0.5,

    "restart_seed_prior":
        [0.25,0.25,0.25,0.25],

    "embedding":
        {
            "method":
                "VERSE-NCE from RWR-M similarity",

            "dimension":
                32,

            "top_neighbors":
                20,

            "negative_samples":
                3,

            "learning_rate":
                0.01,

            "positive_updates":
                500000,
        },

    "rwr_iterations_min":
        int(
            d["rwr_iterations"].min()
        ),

    "rwr_iterations_max":
        int(
            d["rwr_iterations"].max()
        ),

    "max_final_seed_l2_diff":
        float(
            d[
                "rwr_final_max_seed_l2_diff"
            ].max()
        ),

    "embedding_target_cosine_spearman_min":
        float(
            d[
                "embedding_target_cosine_spearman"
            ].min()
        ),

    "embedding_target_cosine_spearman_median":
        float(
            d[
                "embedding_target_cosine_spearman"
            ].median()
        ),

    "embedding_target_cosine_spearman_max":
        float(
            d[
                "embedding_target_cosine_spearman"
            ].max()
        ),
}


REPORT.write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

PASS.write_text(
    "PASS_ATLAS416_RWRM\n"
)

print()
print("=" * 72)
print("ATLAS416 RWR-M QC")
print("=" * 72)
print()
print(
    json.dumps(
        report,
        indent=2,
    )
)
print()
print(
    "PASS — all 224 Atlas416 RWR-M + d32 "
    "embedding outputs validated."
)
