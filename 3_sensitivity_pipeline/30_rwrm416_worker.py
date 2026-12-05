from pathlib import Path
import hashlib
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr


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
        f"task_id={task_id}: "
        f"manifest rows={len(hit)}"
    )

r = hit.iloc[0]

sub = str(r["subject"])
ses = str(r["session"])

N = int(
    cfg["n_nodes"]
)

L = int(
    cfg["n_modalities"]
)

delta = float(
    cfg["interlayer_delta"]
)

restart = float(
    cfg["restart_probability_r"]
)

tol = float(
    cfg["rwr_tolerance"]
)

max_iter = int(
    cfg["rwr_max_iterations"]
)

d = int(
    cfg["embedding_dimension"]
)

top_k = int(
    cfg["embedding_top_neighbors"]
)

num_neg = int(
    cfg["embedding_negative_samples"]
)

lr = float(
    cfg["embedding_learning_rate"]
)

embed_steps = int(
    cfg["embedding_positive_updates"]
)

out = (
    OUTROOT
    / sub
    / ses
)

out.mkdir(
    parents=True,
    exist_ok=True,
)


def load_matrix(
    path,
    allow_negative=False,
):
    A = np.asarray(
        np.load(path),
        dtype=np.float64,
    )

    if A.shape != (N, N):
        raise RuntimeError(
            f"Bad matrix shape: {path}: {A.shape}"
        )

    if not np.isfinite(A).all():
        raise RuntimeError(
            f"Non-finite matrix: {path}"
        )

    if not np.allclose(
        A,
        A.T,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"Non-symmetric matrix: {path}"
        )

    if not allow_negative:
        if np.any(A < -1e-12):
            raise RuntimeError(
                f"Negative matrix: {path}"
            )

    A = A.copy()
    np.fill_diagonal(
        A,
        0.0,
    )

    return A


def column_transition(A):
    """
    Convert non-isolated columns to transition probabilities.

    Zero-degree within-layer replicas are allowed.
    Their within-layer transition column remains zero.
    The supra-network identity coupling then allows
    that anatomical replica to switch modalities.

    We deliberately do NOT:
      - delete the ROI,
      - add a self-loop,
      - add epsilon/artificial edges.
    """

    cs = A.sum(
        axis=0
    )

    if np.any(
        cs < -1e-12
    ):
        raise RuntimeError(
            "Negative column strength in "
            "non-negative integration layer."
        )

    T = np.zeros_like(
        A,
        dtype=np.float64,
    )

    nonzero = (
        cs > 1e-15
    )

    T[
        :,
        nonzero,
    ] = (
        A[
            :,
            nonzero,
        ]
        / cs[
            nonzero
        ][None, :]
    )

    if np.any(nonzero):

        check = T[
            :,
            nonzero,
        ].sum(
            axis=0
        )

        if not np.allclose(
            check,
            1.0,
            atol=1e-10,
        ):
            raise RuntimeError(
                "Non-isolated transition columns "
                "are not stochastic."
            )

    return T



A_smri = load_matrix(
    r["smri_path"],
)

A_dwi = load_matrix(
    r["dwi_path"],
)

A_fmri_signed = load_matrix(
    r["fmri_z_path"],
    allow_negative=True,
)

A_fmri = np.abs(
    A_fmri_signed
)

np.fill_diagonal(
    A_fmri,
    0.0,
)

A_pet = load_matrix(
    r["pet_path"],
)

layers = [
    A_smri,
    A_dwi,
    A_fmri,
    A_pet,
]

layer_names = [
    "smri",
    "dwi_log1p_sift2",
    "fmri_abs_fisher_z",
    "pet_positive_huang",
]


# Save exact integration copies.
for name, A in zip(
    layer_names,
    layers,
):
    np.save(
        out
        / f"integration_{name}.npy",
        A,
    )


# ---------------------------------------------------------------------------
# Layer summaries + modality-normalized strengths.
# ---------------------------------------------------------------------------

layer_strengths = []
layer_summary = []

for name, A in zip(
    layer_names,
    layers,
):

    total = float(
        A.sum()
    )

    if total <= 0:
        raise RuntimeError(
            f"{name}: total weight <= 0"
        )

    A_mass = (
        A
        / total
    )

    s = A_mass.sum(
        axis=1
    )

    layer_strengths.append(
        s
    )

    iu = np.triu_indices(
        N,
        1,
    )

    vals = A[iu]

    positive = vals[
        vals > 0
    ]

    layer_summary.append({
        "layer":
            name,
        "total_weight":
            total,
        "density_positive":
            float(
                np.mean(
                    vals > 0
                )
            ),
        "mean_positive_weight":
            float(
                positive.mean()
            )
            if len(positive)
            else np.nan,
        "max_weight":
            float(
                vals.max()
            ),
    })


pd.DataFrame(
    layer_summary
).to_csv(
    out
    / "layer_summary.tsv",
    sep="\t",
    index=False,
)


# ---------------------------------------------------------------------------
# Construct supra transition matrix.
#
# Each individual layer is first column-normalized. This makes the
# block weights exactly interpretable as:
#   within-layer = 1-delta
#   each replica switch = delta/(L-1)
# ---------------------------------------------------------------------------

transitions = [
    column_transition(A)
    for A in layers
]

NL = N * L

supra = np.zeros(
    (NL, NL),
    dtype=np.float64,
)

I = np.eye(
    N,
    dtype=np.float64,
)

for a in range(L):

    aa = slice(
        a * N,
        (a + 1) * N,
    )

    supra[
        aa,
        aa,
    ] = (
        (1.0 - delta)
        * transitions[a]
    )

    for b in range(L):

        if a == b:
            continue

        bb = slice(
            b * N,
            (b + 1) * N,
        )

        supra[
            aa,
            bb,
        ] = (
            delta
            / (L - 1)
            * I
        )


# Numerical guard.
cs = supra.sum(
    axis=0
)

if np.any(
    cs <= 0
):
    raise RuntimeError(
        "Supra transition has zero column."
    )

supra = (
    supra
    / cs[None, :]
)

if not np.allclose(
    supra.sum(axis=0),
    1.0,
    atol=1e-12,
):
    raise RuntimeError(
        "Supra matrix not column stochastic."
    )

M = sparse.csr_matrix(
    supra
)


# ---------------------------------------------------------------------------
# RWR-M.
#
# Run all 116 anatomical seeds simultaneously.
# Restart mass is 1/4 on the seed's four replicas.
# ---------------------------------------------------------------------------

P0 = np.zeros(
    (NL, N),
    dtype=np.float64,
)

for seed in range(N):

    for layer in range(L):

        P0[
            layer * N + seed,
            seed,
        ] = 1.0 / L


P = P0.copy()

converged = False
final_diff = np.inf

for iteration in range(
    1,
    max_iter + 1,
):

    P_new = (
        (1.0 - restart)
        * (M @ P)
        + restart
        * P0
    )

    per_seed_diff = np.linalg.norm(
        P_new - P,
        axis=0,
    )

    final_diff = float(
        per_seed_diff.max()
    )

    P = P_new

    if final_diff < tol:
        converged = True
        break


if not converged:
    raise RuntimeError(
        f"RWR did not converge: "
        f"iter={max_iter}, diff={final_diff}"
    )


# Sum modality replicas back to anatomical nodes.
S = np.zeros(
    (N, N),
    dtype=np.float64,
)

for layer in range(L):

    S += P[
        layer * N:
        (layer + 1) * N,
        :
    ]


if not np.isfinite(S).all():
    raise RuntimeError(
        "Non-finite RWR similarity."
    )

if not np.allclose(
    S.sum(axis=0),
    1.0,
    atol=1e-8,
):
    raise RuntimeError(
        "RWR anatomical probability columns do not sum to 1."
    )


S_sym = (
    S + S.T
) / 2.0

G = S_sym.copy()

np.fill_diagonal(
    G,
    0.0,
)

if np.any(
    G < -1e-12
):
    raise RuntimeError(
        "Negative integrated graph weights."
    )


np.save(
    out
    / "rwr_similarity_directional.npy",
    S,
)

np.save(
    out
    / "rwr_similarity_sym.npy",
    S_sym,
)

np.save(
    out
    / "rwr_graph_sym_diag0.npy",
    G,
)


# ---------------------------------------------------------------------------
# Basic multiplex regional metrics.
# ---------------------------------------------------------------------------

layer_strengths = np.vstack(
    layer_strengths
).T

overlapping_strength = (
    layer_strengths.sum(
        axis=1
    )
)

fraction = (
    layer_strengths
    / overlapping_strength[:, None]
)

participation = (
    L
    / (L - 1.0)
    * (
        1.0
        - np.sum(
            fraction ** 2,
            axis=1,
        )
    )
)

integrated_strength = G.sum(
    axis=1
)

eigvals, eigvecs = np.linalg.eigh(
    G
)

eigenvector = np.abs(
    eigvecs[:, -1]
)

if eigenvector.sum() > 0:
    eigenvector /= (
        eigenvector.sum()
    )


node_metrics = pd.DataFrame({
    "roi":
        np.arange(
            1,
            N + 1,
        ),
    "integrated_strength":
        integrated_strength,
    "overlapping_strength":
        overlapping_strength,
    "multiplex_participation":
        participation,
    "eigenvector_centrality":
        eigenvector,
    "smri_mass_strength":
        layer_strengths[:, 0],
    "dwi_mass_strength":
        layer_strengths[:, 1],
    "fmri_mass_strength":
        layer_strengths[:, 2],
    "pet_mass_strength":
        layer_strengths[:, 3],
})

node_metrics.to_csv(
    out
    / "node_metrics.tsv",
    sep="\t",
    index=False,
)


# ---------------------------------------------------------------------------
# MultiVERSE / VERSE-NCE embedding.
#
# This follows the published implementation logic:
# - RWR similarity distribution
# - top 20 positive neighbors
# - 3 negatives
# - learning rate .01
# - NCE biases log(N), log(N/s)
#
# For this small N=116 setting, self-sampling is explicitly excluded.
# ---------------------------------------------------------------------------

target = S.T.copy()

np.fill_diagonal(
    target,
    0.0,
)

row_sum = target.sum(
    axis=1
)

if np.any(
    row_sum <= 0
):
    raise RuntimeError(
        "Embedding target has zero row."
    )

target = (
    target
    / row_sum[:, None]
)

top_idx = np.zeros(
    (N, top_k),
    dtype=np.int64,
)

top_prob = np.zeros(
    (N, top_k),
    dtype=np.float64,
)

neg_pool = []

all_nodes = np.arange(
    N,
    dtype=np.int64,
)

for u in range(N):

    order = np.argsort(
        -target[u]
    )

    order = order[
        order != u
    ]

    pos = order[
        :top_k
    ]

    prob = target[
        u,
        pos,
    ].copy()

    if prob.sum() <= 0:
        raise RuntimeError(
            f"Node {u}: zero top-neighbor probability."
        )

    prob /= prob.sum()

    top_idx[
        u,
    ] = pos

    top_prob[
        u,
    ] = prob

    mask = np.ones(
        N,
        dtype=bool,
    )

    mask[pos] = False
    mask[u] = False

    pool = all_nodes[
        mask
    ]

    if len(pool) < num_neg:
        raise RuntimeError(
            f"Node {u}: insufficient negative pool."
        )

    neg_pool.append(
        pool
    )


stable_seed = int(
    hashlib.sha256(
        f"{sub}|{ses}|20261126".encode()
    ).hexdigest()[:8],
    16,
)

rng = np.random.default_rng(
    stable_seed
)

W = rng.normal(
    0.0,
    1.0,
    size=(N, d),
).astype(
    np.float64
)

bias_pos = float(
    np.log(N)
)

bias_neg = float(
    np.log(
        N / num_neg
    )
)


def sigmoid_scalar(x):

    if x >= 0:
        return (
            1.0
            / (
                1.0
                + math.exp(-x)
            )
        )

    ex = math.exp(x)

    return (
        ex
        / (1.0 + ex)
    )


def update_pair(
    u,
    v,
    D,
    bias,
):

    wu = W[u].copy()
    wv = W[v].copy()

    score = float(
        np.dot(
            wu,
            wv,
        )
        - bias
    )

    sim = sigmoid_scalar(
        score
    )

    gradient = (
        (D - sim)
        * lr
    )

    new_u = (
        wu
        + gradient
        * wv
    )

    new_v = (
        wv
        + gradient
        * new_u
    )

    W[u] = new_u
    W[v] = new_v


for step in range(
    embed_steps
):

    u = int(
        rng.integers(
            0,
            N,
        )
    )

    v = int(
        rng.choice(
            top_idx[u],
            p=top_prob[u],
        )
    )

    update_pair(
        u,
        v,
        1.0,
        bias_pos,
    )

    pool = neg_pool[u]

    negatives = rng.choice(
        pool,
        size=num_neg,
        replace=False,
    )

    for vneg in negatives:

        update_pair(
            u,
            int(vneg),
            0.0,
            bias_neg,
        )


if not np.isfinite(W).all():
    raise RuntimeError(
        "Embedding contains non-finite values."
    )

norms = np.linalg.norm(
    W,
    axis=1,
)

if np.any(
    norms <= 0
):
    raise RuntimeError(
        "Zero embedding norm."
    )


np.save(
    out
    / "embedding_d32.npy",
    W,
)


# A rotation-invariant QC correlation between graph target and
# cosine similarity in embedding space.
Wn = (
    W
    / norms[:, None]
)

cosine = (
    Wn @ Wn.T
)

mask = ~np.eye(
    N,
    dtype=bool,
)

rho = float(
    spearmanr(
        target[mask],
        cosine[mask],
    ).statistic
)


qc = {
    "subject":
        sub,

    "session":
        ses,

    "analysis_group":
        str(
            r["analysis_group"]
        ),

    "n_nodes":
        N,

    "n_modalities":
        L,

    "layers":
        layer_names,

    "fmri_integration":
        "absolute Fisher-z",

    "restart_probability":
        restart,

    "delta":
        delta,

    "restart_prior":
        [0.25] * 4,

    "rwr_iterations":
        int(iteration),

    "rwr_final_max_seed_l2_diff":
        final_diff,

    "rwr_column_sum_min":
        float(
            S.sum(axis=0).min()
        ),

    "rwr_column_sum_max":
        float(
            S.sum(axis=0).max()
        ),

    "embedding_method":
        "VERSE NCE from RWR-M similarity",

    "embedding_dimension":
        d,

    "embedding_top_neighbors":
        top_k,

    "embedding_negative_samples":
        num_neg,

    "embedding_learning_rate":
        lr,

    "embedding_positive_updates":
        embed_steps,

    "embedding_seed":
        stable_seed,

    "embedding_norm_min":
        float(
            norms.min()
        ),

    "embedding_norm_max":
        float(
            norms.max()
        ),

    "embedding_target_cosine_spearman":
        rho,

    "status":
        "PASS_MULTIPLEX_ATLAS416",
}

(
    out
    / "qc.json"
).write_text(
    json.dumps(
        qc,
        indent=2,
    )
    + "\n"
)

print(
    f"PASS {task_id:03d} "
    f"{sub} {ses} "
    f"RWRiter={iteration} "
    f"diff={final_diff:.3e} "
    f"emb_rho={rho:.4f}"
)
