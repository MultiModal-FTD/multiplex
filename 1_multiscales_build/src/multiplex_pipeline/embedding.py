from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh
from .config import stage_dir


def _normalized_adjacency(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, float)
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    # Spectral embedding on signed networks: normalize by absolute strength.
    deg = np.sum(np.abs(A), axis=1)
    inv = np.zeros_like(deg)
    mask = deg > 0
    inv[mask] = 1.0 / np.sqrt(deg[mask])
    return inv[:, None] * A * inv[None, :]


def supra_spectral_embedding(S: np.ndarray, n_nodes: int, n_layers: int, dim: int, normalized: bool = True) -> np.ndarray:
    M = _normalized_adjacency(S) if normalized else np.nan_to_num(S, nan=0.0)
    n = M.shape[0]
    k = min(max(2, dim + 1), n - 1)
    vals, vecs = eigsh(M, k=k, which="LA")
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    # drop first trivial/global component when possible
    E = vecs[:, 1:dim+1] if vecs.shape[1] > dim else vecs[:, :dim]
    E = E.reshape(n_layers, n_nodes, -1)
    return np.nanmean(E, axis=0)


def embed_multiplexes(cfg: dict) -> pd.DataFrame:
    from .atlas import load_lookup
    src = stage_dir(cfg, "09_multiplex")
    out = stage_dir(cfg, "10_embeddings")
    lookup = load_lookup(cfg)
    n_nodes = len(lookup)
    omega = cfg["multiplex"].get("primary_coupling", 1.0)
    dim = int(cfg["multiplex"]["embedding"].get("dimensions", 16))
    rows = []
    for manifest in sorted(src.glob("sub-*/ses-*/multiplex_manifest.json")):
        import json
        meta = json.loads(manifest.read_text())
        S_path = manifest.parent / f"supra_omega-{omega}.npy"
        if not S_path.exists():
            raise FileNotFoundError(f"Primary coupling supra matrix missing: {S_path}")
        S = np.load(S_path)
        E = supra_spectral_embedding(S, n_nodes=n_nodes, n_layers=int(meta["n_layers"]), dim=dim, normalized=bool(cfg["multiplex"]["embedding"].get("normalized_adjacency", True)))
        subject = manifest.parents[1].name.replace("sub-", "")
        session = manifest.parent.name.replace("ses-", "")
        eout = out / f"sub-{subject}" / f"ses-{session}"
        eout.mkdir(parents=True, exist_ok=True)
        cols = [f"emb_{i+1:02d}" for i in range(E.shape[1])]
        df = pd.concat([lookup[["node_index", "label"]].reset_index(drop=True), pd.DataFrame(E, columns=cols)], axis=1)
        df.to_csv(eout / "roi_multiplex_embedding.tsv", sep="\t", index=False)
        rows.append({"subject": subject, "session": session, "n_nodes": E.shape[0], "embedding_dim": E.shape[1], "omega": omega})
    idx = pd.DataFrame(rows)
    idx.to_csv(out / "embedding_index.tsv", sep="\t", index=False)
    return idx
