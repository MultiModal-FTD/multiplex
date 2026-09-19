from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from .atlas import load_lookup
from .config import stage_dir
from .modeling import atlas_centroids, _domain_feature_map, _safe_metric


def _ridge_spatial_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int) -> np.ndarray:
    pred = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=min(folds, len(np.unique(groups))))
    for tr, te in gkf.split(X, y, groups):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
    return pred


def run_domain_ablation(cfg: dict) -> pd.DataFrame:
    maps = pd.read_csv(stage_dir(cfg, "11_vulnerability") / "vulnerability_maps_long.tsv", sep="\t")
    feats = pd.read_csv(stage_dir(cfg, "04_normative_features") / "normative_features_z.tsv", sep="\t")
    lookup = load_lookup(cfg)
    Xdf = lookup[["node_index", "label"]].merge(feats.drop(columns=["label"], errors="ignore"), on="node_index", validate="one_to_one")
    domains = _domain_feature_map(cfg)
    cent = atlas_centroids(cfg)
    groups_all = KMeans(n_clusters=min(int(cfg["validation"].get("spatial_blocks", 10)), len(cent)), random_state=int(cfg["analysis"]["random_seed"]), n_init=20).fit_predict(cent[["x","y","z"]].to_numpy(float))
    out = stage_dir(cfg, "14_ablation_nulls")
    rows = []
    for (definition, mod, feat), g in maps.groupby(["definition", "modality", "feature"], sort=False):
        ytab = lookup[["node_index"]].merge(g[["node_index", "effect"]], on="node_index", how="left")
        y = ytab["effect"].to_numpy(float)
        valid = np.isfinite(y)
        usable = {d: [c for c in cols if c in Xdf.columns and np.isfinite(Xdf.loc[valid, c]).mean() >= 0.8] for d, cols in domains.items()}
        usable = {d: c for d, c in usable.items() if c}
        if valid.sum() < 25 or len(usable) < 2:
            continue
        def fit(cols):
            XX = Xdf.loc[valid, cols].copy()
            for c in cols:
                XX[c] = XX[c].fillna(XX[c].median())
            pred = _ridge_spatial_cv(XX.to_numpy(float), y[valid], groups_all[valid], int(cfg["validation"]["outer_folds"]))
            return _safe_metric(y[valid], pred)
        allcols = sorted(set(c for cols in usable.values() for c in cols))
        full = fit(allcols)
        rows.append({"definition": definition, "modality": mod, "feature": feat, "model": "full_all_raw_features", "dropped_domain": "", **full})
        for d, dcols in usable.items():
            keep = [c for c in allcols if c not in set(dcols)]
            if not keep:
                continue
            m = fit(keep)
            rows.append({"definition": definition, "modality": mod, "feature": feat, "model": "leave_one_domain_out", "dropped_domain": d, **m, "delta_r2_vs_full": full["r2"] - m["r2"] if np.isfinite(full["r2"]) and np.isfinite(m["r2"]) else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "domain_ablation.tsv", sep="\t", index=False)
    return df


def run_spatial_null_associations(cfg: dict) -> pd.DataFrame:
    """Test vulnerability associations with domain PC1 against Moran spatial nulls.

    This is deliberately an association/null stage, separate from predictive CV.
    It uses neuromaps' volumetric Moran surrogate implementation with the actual
    116-node atlas parcellation.
    """
    try:
        from neuromaps.nulls import moran
    except ImportError as e:
        raise RuntimeError("neuromaps (and optional brainspace dependency) is required for Moran spatial nulls") from e
    maps = pd.read_csv(stage_dir(cfg, "11_vulnerability") / "vulnerability_maps_long.tsv", sep="\t")
    feats = pd.read_csv(stage_dir(cfg, "04_normative_features") / "normative_features_z.tsv", sep="\t")
    lookup = load_lookup(cfg)
    domains = _domain_feature_map(cfg)
    nperm = int(cfg["nulls"].get("n_permutations", 1000))
    seed = int(cfg["analysis"]["random_seed"])
    out = stage_dir(cfg, "14_ablation_nulls")
    rows = []

    # Domain PC1 is outcome-independent and computed once from normative biology.
    domain_scores = {}
    from sklearn.decomposition import PCA
    for d, cols in domains.items():
        cols = [c for c in cols if c in feats.columns]
        if not cols:
            continue
        M = feats[cols].copy()
        # use cortical-only rows when the domain has cortical-only maps; unavailable nodes remain NaN
        valid = M.notna().mean(axis=1) >= 0.8
        if valid.sum() < 20:
            continue
        Mv = M.loc[valid].copy()
        for c in cols:
            Mv[c] = Mv[c].fillna(Mv[c].median())
        score = PCA(n_components=1, random_state=seed).fit_transform(Mv.to_numpy(float)).ravel()
        full = np.full(len(feats), np.nan)
        full[valid.to_numpy()] = score
        domain_scores[d] = full

    for (definition, mod, feat), g in maps.groupby(["definition", "modality", "feature"], sort=False):
        y = lookup[["node_index"]].merge(g[["node_index", "effect"]], on="node_index", how="left")["effect"].to_numpy(float)
        for d, x in domain_scores.items():
            mask = np.isfinite(y) & np.isfinite(x)
            if mask.sum() < 20:
                continue
            r_obs = pearsonr(y[mask], x[mask]).statistic
            # For complete 116-node maps, use the actual combined atlas. For partial/cortical maps,
            # a Moran null on the combined volume would mismatch labels, so we skip rather than fake it.
            if mask.sum() == len(y):
                sur = moran(y, atlas="MNI152", density="2mm", parcellation=cfg["atlas"]["labels_nifti"], n_perm=nperm, seed=seed, n_proc=int(cfg["analysis"].get("n_jobs", 1)))
                sur = np.asarray(sur)
                if sur.shape[0] == len(y):
                    null_r = np.array([pearsonr(sur[:, p], x).statistic for p in range(sur.shape[1])])
                else:
                    null_r = np.array([pearsonr(sur[p], x).statistic for p in range(sur.shape[0])])
                p_spatial = (1 + np.sum(np.abs(null_r) >= abs(r_obs))) / (len(null_r) + 1)
            else:
                p_spatial = np.nan
            rows.append({"definition": definition, "modality": mod, "feature": feat, "domain": d, "n_nodes": int(mask.sum()), "r": r_obs, "p_spatial_moran": p_spatial})
    df = pd.DataFrame(rows)
    df.to_csv(out / "spatial_null_associations.tsv", sep="\t", index=False)
    return df
