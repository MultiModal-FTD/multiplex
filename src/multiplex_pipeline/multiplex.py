from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from .config import stage_dir
from .io_utils import load_matrix, save_matrix, save_json


def _normalize(A: np.ndarray, method: str) -> np.ndarray:
    A = np.nan_to_num(np.asarray(A, float), nan=0.0, posinf=0.0, neginf=0.0)
    if method == "none":
        return A
    if method == "frobenius":
        n = np.linalg.norm(A, ord="fro")
        return A / n if n > 0 else A
    if method == "maxabs":
        n = np.max(np.abs(A))
        return A / n if n > 0 else A
    raise ValueError(f"Unknown layer normalization: {method}")


def qc_normalize_layers(cfg: dict) -> pd.DataFrame:
    from .atlas import load_lookup
    lookup = load_lookup(cfg)
    labels = lookup["label"].astype(str).tolist()
    out = stage_dir(cfg, "08_layer_qc")
    method = cfg["multiplex"].get("normalize_layer_weights", "frobenius")
    rows = []

    # normative layers
    nsrc = stage_dir(cfg, "05_normative_layers")
    for npy in sorted(nsrc.glob("*_similarity.npy")):
        A, _ = load_matrix(npy)
        if A.shape != (len(labels), len(labels)):
            raise ValueError(f"Normative layer wrong shape: {npy} {A.shape}")
        finite = np.isfinite(A)
        coverage = finite.astype(np.uint8)
        B = _normalize(A, method)
        stem = out / "normative" / npy.stem
        save_matrix(B, labels, stem)
        np.save(stem.with_name(stem.name + "_coverage.npy"), coverage)
        rows.append({"scope": "normative", "subject": "", "layer": npy.stem.replace("_similarity", ""), "finite_fraction": float(finite.mean()), "norm": method})

    # patient layers
    psrc = stage_dir(cfg, "07_patient_layers")
    for npy in sorted(psrc.glob("sub-*/ses-*/matrices/*.npy")):
        A, _ = load_matrix(npy)
        if A.shape != (len(labels), len(labels)):
            raise ValueError(f"Patient layer wrong shape: {npy} {A.shape}")
        finite = np.isfinite(A)
        B = _normalize(A, method)
        rel = npy.relative_to(psrc)
        stem = out / "patient" / rel.with_suffix("")
        save_matrix(B, labels, stem)
        np.save(stem.with_name(stem.name + "_coverage.npy"), finite.astype(np.uint8))
        subject = rel.parts[0].replace("sub-", "")
        session = rel.parts[1].replace("ses-", "")
        rows.append({"scope": "patient", "subject": subject, "session": session, "layer": npy.stem, "finite_fraction": float(finite.mean()), "norm": method})

    df = pd.DataFrame(rows)
    df.to_csv(out / "layer_qc.tsv", sep="\t", index=False)
    return df


def supra_adjacency(layers: list[np.ndarray], omega: float) -> np.ndarray:
    if not layers:
        raise ValueError("No layers supplied")
    n = layers[0].shape[0]
    if any(A.shape != (n, n) for A in layers):
        raise ValueError("All multiplex layers must have same shape")
    k = len(layers)
    S = block_diag(*layers).astype(float)
    I = np.eye(n) * float(omega)
    for a in range(k):
        for b in range(a + 1, k):
            r0, r1 = a*n, (a+1)*n
            c0, c1 = b*n, (b+1)*n
            S[r0:r1, c0:c1] = I
            S[c0:c1, r0:r1] = I
    return S


def build_multiplexes(cfg: dict) -> pd.DataFrame:
    out = stage_dir(cfg, "09_multiplex")
    qdir = stage_dir(cfg, "08_layer_qc")
    norm_layers = {}
    if cfg["multiplex"].get("include_normative_layers", True):
        for p in sorted((qdir / "normative").glob("*_similarity.npy")):
            norm_layers[p.stem.replace("_similarity", "")] = np.load(p)
    rows = []
    for subject_dir in sorted((qdir / "patient").glob("sub-*")):
        for session_dir in sorted(subject_dir.glob("ses-*")):
            patient_layers = {p.stem: np.load(p) for p in sorted((session_dir / "matrices").glob("*.npy")) if not p.stem.endswith("_coverage")}
            layers = {}
            if cfg["multiplex"].get("include_patient_layers", True):
                layers.update({f"patient_{k}": v for k, v in patient_layers.items()})
            layers.update({f"norm_{k}": v for k, v in norm_layers.items()})
            if not layers:
                continue
            names = list(layers)
            mats = [layers[n] for n in names]
            s_out = out / subject_dir.name / session_dir.name
            s_out.mkdir(parents=True, exist_ok=True)
            for omega in cfg["multiplex"].get("coupling_values", [1.0]):
                S = supra_adjacency(mats, float(omega))
                np.save(s_out / f"supra_omega-{omega}.npy", S)
            save_json({"layers": names, "n_layers": len(names), "n_nodes": mats[0].shape[0], "coupling_values": cfg["multiplex"].get("coupling_values", [1.0])}, s_out / "multiplex_manifest.json")
            rows.append({"subject": subject_dir.name.replace("sub-", ""), "session": session_dir.name.replace("ses-", ""), "n_layers": len(names), "layers": ";".join(names)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "multiplex_index.tsv", sep="\t", index=False)
    return df
