from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .atlas import load_lookup
from .config import stage_dir
from .io_utils import save_json, save_matrix


def _classify(text: str, cfg: dict) -> list[str]:
    text = text.lower()
    domains = []
    for domain, spec in cfg["neuromaps"]["core_domains"].items():
        if any(re.search(pat, text, flags=re.I) for pat in spec.get("include_regex", [])):
            domains.append(domain)
    return domains


def inventory_neuromaps(cfg: dict) -> pd.DataFrame:
    try:
        from neuromaps.datasets import available_annotations, describe_annotations
    except ImportError as e:
        raise RuntimeError("neuromaps is required. Install the environment before stage 02.") from e
    out = stage_dir(cfg, "02_neuromaps_inventory")
    ann = available_annotations(return_restricted=False)
    if not ann:
        raise RuntimeError("neuromaps returned no available annotations")
    desc = describe_annotations(ann, format="dataframe")
    desc = desc.rename(columns={
        "annot.key": "annotation",
        "full_desc": "description",
        "demographics.N": "N",
        "demographics.age": "age",
    })
    desc["source"] = desc["annotation"].map(lambda x: x[0])
    desc["desc"] = desc["annotation"].map(lambda x: x[1])
    desc["space"] = desc["annotation"].map(lambda x: x[2])
    desc["denres"] = desc["annotation"].map(lambda x: x[3])
    desc["domains"] = desc.apply(lambda r: ";".join(_classify(f"{r['desc']} {r['description']}", cfg)), axis=1)
    desc["keep_core"] = desc["domains"].astype(str).str.len() > 0

    explicit_keep = set(cfg["neuromaps"].get("explicit_keep", []))
    explicit_drop = set(cfg["neuromaps"].get("explicit_drop", []))
    keystr = desc["annotation"].map(lambda x: "|".join(map(str, x)))
    if explicit_keep:
        desc.loc[keystr.isin(explicit_keep), "keep_core"] = True
    if explicit_drop:
        desc.loc[keystr.isin(explicit_drop), "keep_core"] = False
    desc["annotation_key"] = keystr
    desc.drop(columns=["annotation"]).to_csv(out / "neuromaps_inventory.tsv", sep="\t", index=False)
    desc[desc["keep_core"]].to_csv(out / "neuromaps_core_candidates.tsv", sep="\t", index=False)
    save_json({"n_available": len(desc), "n_core_candidates": int(desc["keep_core"].sum())}, out / "inventory_summary.json")
    return desc


def _choose_representations(inv: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Choose one representation for each source+desc using explicit space priority."""
    priority = {space: i for i, space in enumerate(cfg["neuromaps"].get("prefer_spaces", []))}
    cand = inv[inv["keep_core"]].copy()
    cand["space_priority"] = cand["space"].map(lambda x: priority.get(x, 999))
    cand = cand.sort_values(["source", "desc", "space_priority", "denres"])
    return cand.groupby(["source", "desc"], as_index=False).head(1).reset_index(drop=True)


def _fetch_single(row: pd.Series, data_dir: str):
    from neuromaps.datasets import fetch_annotation
    kwargs = {"source": row.source, "desc": row.desc, "space": row.space, "data_dir": data_dir, "return_single": True, "verbose": 0}
    if str(row.space) == "MNI152":
        kwargs["res"] = row.denres
    else:
        kwargs["den"] = row.denres
    return fetch_annotation(**kwargs)


def _parcellate_volume(data, cfg: dict) -> np.ndarray:
    from neuromaps.parcellate import Parcellater
    parc = Parcellater(cfg["atlas"]["labels_nifti"], "MNI152", resampling_target="parcellation")
    vals = parc.fit_transform(data, "MNI152", ignore_background_data=True)
    return np.asarray(vals).squeeze().astype(float)


def _get_schaefer_fslr32k():
    from netneurotools import datasets as nntdata
    from neuromaps.images import dlabel_to_gifti
    atlas = nntdata.fetch_schaefer2018("fslr32k", verbose=0)
    key = "100Parcels17Networks"
    if key not in atlas:
        raise KeyError(f"netneurotools Schaefer atlas missing {key}; available={list(atlas.keys())[:15]}")
    return dlabel_to_gifti(atlas[key])


def _surface_to_fslr32k(data, space: str):
    if space == "fsLR":
        return data
    if space == "fsaverage":
        from neuromaps.transforms import fsaverage_to_fslr
        return fsaverage_to_fslr(data, target_density="32k")
    raise ValueError(f"Unsupported surface space for safe cortical extraction: {space}")


def _parcellate_surface_cortex(data, space: str) -> np.ndarray:
    from neuromaps.parcellate import Parcellater
    surf = _surface_to_fslr32k(data, space)
    parc = Parcellater(_get_schaefer_fslr32k(), "fsLR", resampling_target="parcellation")
    vals = parc.fit_transform(surf, "fsLR", ignore_background_data=True)
    vals = np.asarray(vals).squeeze().astype(float)
    if vals.size != 100:
        raise ValueError(f"Expected 100 Schaefer cortical parcels, got {vals.size}")
    return vals


def fetch_and_parcellate_neuromaps(cfg: dict) -> pd.DataFrame:
    inv_path = stage_dir(cfg, "02_neuromaps_inventory") / "neuromaps_inventory.tsv"
    if not inv_path.exists():
        inventory_neuromaps(cfg)
    inv = pd.read_csv(inv_path, sep="\t")
    selected = _choose_representations(inv, cfg)
    lookup = load_lookup(cfg)
    out = stage_dir(cfg, "03_neuromaps_parcellated")
    values = pd.DataFrame({"node_index": lookup["node_index"].astype(int), "label": lookup["label"].astype(str)})
    audit = []
    data_dir = cfg["neuromaps"]["data_dir"]
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    n_ctx = int(cfg["atlas"]["n_cortical"])
    n_nodes = int(cfg["atlas"]["n_nodes"])

    for _, row in selected.iterrows():
        key = f"{row.source}__{row.desc}".replace("/", "-")
        rec = {"feature": key, "source": row.source, "desc": row.desc, "space": row.space, "denres": row.denres, "domains": row.domains, "status": "failed", "reason": ""}
        try:
            data = _fetch_single(row, data_dir)
            if str(row.space) == "MNI152":
                arr = _parcellate_volume(data, cfg)
                if arr.size != n_nodes:
                    raise ValueError(f"MNI parcellation returned {arr.size}, expected {n_nodes}")
                rec["coverage"] = "cortex+subcortex"
            else:
                if not cfg["neuromaps"].get("use_surface_maps", True):
                    raise RuntimeError("surface maps disabled")
                ctx = _parcellate_surface_cortex(data, str(row.space))
                arr = np.full(n_nodes, np.nan, dtype=float)
                arr[:n_ctx] = ctx
                rec["coverage"] = "cortex-only"
            valid_ctx = np.mean(np.isfinite(arr[:n_ctx]))
            valid_all = np.mean(np.isfinite(arr))
            if valid_ctx < float(cfg["neuromaps"].get("min_valid_cortical_fraction", 0.95)):
                raise ValueError(f"cortical coverage {valid_ctx:.3f} below threshold")
            if str(row.space) == "MNI152" and valid_all < float(cfg["neuromaps"].get("min_valid_total_fraction_volume", 0.90)):
                raise ValueError(f"whole-atlas coverage {valid_all:.3f} below threshold")
            values[key] = arr
            rec.update({"status": "ok", "valid_cortex_fraction": valid_ctx, "valid_total_fraction": valid_all})
        except Exception as e:
            rec["reason"] = f"{type(e).__name__}: {e}"
        audit.append(rec)

    values.to_csv(out / "normative_features_raw.tsv", sep="\t", index=False)
    pd.DataFrame(audit).to_csv(out / "parcellation_audit.tsv", sep="\t", index=False)
    return values


def build_normative_features(cfg: dict) -> pd.DataFrame:
    src = stage_dir(cfg, "03_neuromaps_parcellated") / "normative_features_raw.tsv"
    audit_path = stage_dir(cfg, "03_neuromaps_parcellated") / "parcellation_audit.tsv"
    if not src.exists():
        fetch_and_parcellate_neuromaps(cfg)
    df = pd.read_csv(src, sep="\t")
    audit = pd.read_csv(audit_path, sep="\t")
    out = stage_dir(cfg, "04_normative_features")
    idcols = ["node_index", "label"]
    feature_cols = [c for c in df.columns if c not in idcols]
    # Do not impute across missing anatomical compartments. Standardize per map using available values only.
    z = df[idcols].copy()
    for c in feature_cols:
        x = pd.to_numeric(df[c], errors="coerce").astype(float)
        mu, sd = np.nanmean(x), np.nanstd(x, ddof=0)
        z[c] = (x - mu) / sd if np.isfinite(sd) and sd > 0 else np.nan
    z.to_csv(out / "normative_features_z.tsv", sep="\t", index=False)
    audit[audit["status"] == "ok"].to_csv(out / "feature_manifest.tsv", sep="\t", index=False)
    return z


def build_normative_layers(cfg: dict) -> dict[str, np.ndarray]:
    feat_path = stage_dir(cfg, "04_normative_features") / "normative_features_z.tsv"
    manifest_path = stage_dir(cfg, "04_normative_features") / "feature_manifest.tsv"
    if not feat_path.exists():
        build_normative_features(cfg)
    X = pd.read_csv(feat_path, sep="\t")
    manifest = pd.read_csv(manifest_path, sep="\t")
    labels = X["label"].astype(str).tolist()
    out = stage_dir(cfg, "05_normative_layers")
    layers = {}
    summary = []
    for domain in cfg["normative_layers"]["domains_to_network"]:
        feats = manifest[manifest["domains"].fillna("").str.split(";").map(lambda xs: domain in xs)]["feature"].tolist()
        feats = [f for f in feats if f in X.columns]
        minf = int(cfg["normative_layers"].get("min_features_per_domain", 2))
        if len(feats) < minf:
            summary.append({"domain": domain, "status": "skipped", "n_features": len(feats), "reason": f"< {minf} features"})
            continue
        M = X[feats].to_numpy(float)
        # pairwise Pearson across features, preserving missing compartment coverage via pairwise-complete observations
        n = M.shape[0]
        A = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(i, n):
                mask = np.isfinite(M[i]) & np.isfinite(M[j])
                if mask.sum() < 2 or np.nanstd(M[i, mask]) == 0 or np.nanstd(M[j, mask]) == 0:
                    val = np.nan
                else:
                    val = float(np.corrcoef(M[i, mask], M[j, mask])[0, 1])
                A[i, j] = A[j, i] = val
        if cfg["normative_layers"].get("zero_diagonal", True):
            np.fill_diagonal(A, 0.0)
        save_matrix(A, labels, out / f"{domain}_similarity")
        pd.DataFrame({"feature": feats}).to_csv(out / f"{domain}_features.tsv", sep="\t", index=False)
        layers[domain] = A
        summary.append({"domain": domain, "status": "ok", "n_features": len(feats), "finite_edge_fraction": float(np.mean(np.isfinite(A)))})
    pd.DataFrame(summary).to_csv(out / "normative_layer_summary.tsv", sep="\t", index=False)
    return layers
