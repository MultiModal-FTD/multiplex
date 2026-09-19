from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from .atlas import load_lookup
from .config import stage_dir
from .phenotype import load_cross_sectional_phenotype


def atlas_centroids(cfg: dict) -> pd.DataFrame:
    lookup = load_lookup(cfg)
    img = nib.load(cfg["atlas"]["labels_nifti"])
    dat = np.asarray(img.get_fdata(), int)
    aff = img.affine
    xyz = []
    for node in lookup["node_index"].astype(int):
        vox = np.argwhere(dat == node)
        if vox.size == 0:
            xyz.append((np.nan, np.nan, np.nan))
        else:
            c = vox.mean(axis=0)
            world = nib.affines.apply_affine(aff, c)
            xyz.append(tuple(world))
    out = lookup[["node_index", "label"]].copy()
    out[["x", "y", "z"]] = np.asarray(xyz)
    return out


def _derive_age(ph: pd.DataFrame) -> pd.DataFrame:
    if "Age" in ph.columns:
        return ph
    if "DOB" in ph.columns and "Date_of_visit" in ph.columns:
        dob = pd.to_datetime(ph["DOB"], dayfirst=True, errors="coerce")
        visit = pd.to_datetime(ph["Date_of_visit"], dayfirst=True, errors="coerce")
        ph = ph.copy()
        ph["Age"] = (visit - dob).dt.days / 365.2425
    return ph


def assemble_regional_values(cfg: dict) -> pd.DataFrame:
    """Create subject × ROI regional values for all available patient modalities.

    Node-profile modalities contribute each numeric node attribute. Matrix modalities
    contribute signed and absolute nodal strength. This keeps the outcome definition
    explicit and avoids inventing scalar-to-edge networks.
    """
    lookup = load_lookup(cfg)
    pdir = stage_dir(cfg, "07_patient_layers")
    rows = []
    for sdir in sorted(pdir.glob("sub-*/ses-*")):
        subject = sdir.parent.name.replace("sub-", "")
        session = sdir.name.replace("ses-", "")
        # node attributes
        for f in sorted((sdir / "node_attributes").glob("*.tsv")):
            mod = f.stem
            df = pd.read_csv(f, sep="\t")
            for col in df.columns:
                if col in {"node_index", "label", "label_input"}:
                    continue
                vals = pd.to_numeric(df[col], errors="coerce")
                if vals.notna().sum() == 0:
                    continue
                for node, val in zip(df["node_index"].astype(int), vals):
                    rows.append({"subject": subject, "session": session, "modality": mod, "feature": col, "node_index": node, "value": val})
        # matrices
        for f in sorted((sdir / "matrices").glob("*.npy")):
            mod = f.stem
            A = np.load(f)
            signed = np.nansum(A, axis=1)
            absolute = np.nansum(np.abs(A), axis=1)
            for feature, vals in [("nodal_strength_signed", signed), ("nodal_strength_abs", absolute)]:
                for node, val in zip(lookup["node_index"].astype(int), vals):
                    rows.append({"subject": subject, "session": session, "modality": mod, "feature": feature, "node_index": node, "value": val})
    out = stage_dir(cfg, "11_vulnerability")
    df = pd.DataFrame(rows)
    df.to_csv(out / "regional_values_long.tsv", sep="\t", index=False)
    return df


def _hedges_g(x1: np.ndarray, x0: np.ndarray) -> float:
    x1 = x1[np.isfinite(x1)]; x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return np.nan
    s1, s0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    sp = np.sqrt(((n1-1)*s1 + (n0-1)*s0) / (n1+n0-2))
    if not np.isfinite(sp) or sp == 0:
        return np.nan
    d = (np.mean(x1)-np.mean(x0))/sp
    J = 1 - 3/(4*(n1+n0)-9)
    return float(J*d)


def compute_vulnerability_maps(cfg: dict) -> pd.DataFrame:
    val_path = stage_dir(cfg, "11_vulnerability") / "regional_values_long.tsv"
    if not val_path.exists():
        assemble_regional_values(cfg)
    vals = pd.read_csv(val_path, sep="\t", dtype={"subject": str})
    ph = _derive_age(load_cross_sectional_phenotype(cfg))
    subj_col = cfg["analysis"]["subject_column"]
    status_col = cfg["analysis"].get("status_column", "Statut")
    ph[subj_col] = ph[subj_col].astype(str)
    dat = vals.merge(ph, left_on="subject", right_on=subj_col, how="inner", validate="many_to_one")
    controls = set(map(str, cfg["vulnerability"].get("control_status_values", ["Control"])))
    patients = set(map(str, cfg["vulnerability"].get("patient_status_values", ["Patient", "Presymptomatic"])))
    maps = []

    for (mod, feat, node), g in dat.groupby(["modality", "feature", "node_index"], sort=False):
        # Case-control Hedges g. Direction is retained; downstream can orient outcomes explicitly.
        if status_col in g.columns:
            xp = pd.to_numeric(g.loc[g[status_col].astype(str).isin(patients), "value"], errors="coerce").to_numpy(float)
            xc = pd.to_numeric(g.loc[g[status_col].astype(str).isin(controls), "value"], errors="coerce").to_numpy(float)
            maps.append({"definition": "case_control_effect", "modality": mod, "feature": feat, "node_index": int(node), "effect": _hedges_g(xp, xc), "n": int(np.isfinite(np.r_[xp, xc]).sum())})

        # Disease-severity slope, first usable candidate only, restricted to configured disease-status rows.
        gs = g
        if status_col in g.columns:
            sev_status = set(map(str, cfg["vulnerability"].get("severity_status_values", ["Patient", "Presymptomatic"])))
            gs = g[g[status_col].astype(str).isin(sev_status)].copy()
        for sev in cfg["vulnerability"].get("severity_candidates", []):
            if sev not in gs.columns:
                continue
            y = pd.to_numeric(gs["value"], errors="coerce")
            s = pd.to_numeric(gs[sev].astype(str).str.replace(",", ".", regex=False), errors="coerce")
            X = pd.DataFrame({"severity": s})
            for c in cfg["vulnerability"].get("covariates", []):
                if c not in gs.columns:
                    continue
                if c == "Sex" or gs[c].dtype == object:
                    # low-dimensional dummy encoding; reference level dropped
                    dummies = pd.get_dummies(gs[c].astype(str), prefix=c, drop_first=True, dtype=float)
                    X = pd.concat([X, dummies], axis=1)
                else:
                    X[c] = pd.to_numeric(gs[c], errors="coerce")
            frame = pd.concat([y.rename("y"), X], axis=1).dropna()
            if len(frame) >= max(10, X.shape[1] + 3) and frame["severity"].nunique() >= 3:
                fit = sm.OLS(frame["y"], sm.add_constant(frame.drop(columns="y"), has_constant="add")).fit()
                maps.append({"definition": "disease_severity_slope", "modality": mod, "feature": feat, "node_index": int(node), "effect": float(fit.params.get("severity", np.nan)), "n": int(len(frame)), "severity": sev})
                break

    out = stage_dir(cfg, "11_vulnerability")
    m = pd.DataFrame(maps)
    m.to_csv(out / "vulnerability_maps_long.tsv", sep="\t", index=False)
    return m


def _domain_feature_map(cfg: dict) -> dict[str, list[str]]:
    manifest = pd.read_csv(stage_dir(cfg, "04_normative_features") / "feature_manifest.tsv", sep="\t")
    X = pd.read_csv(stage_dir(cfg, "04_normative_features") / "normative_features_z.tsv", sep="\t")
    out = {}
    for domain in cfg["neuromaps"]["core_domains"]:
        feats = manifest[manifest["domains"].fillna("").str.split(";").map(lambda xs: domain in xs)]["feature"].tolist()
        out[domain] = [f for f in feats if f in X.columns]
    return {k: v for k, v in out.items() if v}


def _safe_metric(y, pred) -> dict:
    mask = np.isfinite(y) & np.isfinite(pred)
    y, pred = np.asarray(y)[mask], np.asarray(pred)[mask]
    if len(y) < 3:
        return {"r2": np.nan, "mae": np.nan, "rmse": np.nan, "pearson": np.nan}
    return {
        "r2": float(r2_score(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "pearson": float(np.corrcoef(y, pred)[0, 1]) if np.std(y) > 0 and np.std(pred) > 0 else np.nan,
    }


def _stacked_spatial_cv(X: pd.DataFrame, y: np.ndarray, domain_cols: dict[str, list[str]], groups: np.ndarray, outer_folds: int, inner_folds: int, seed: int):
    unique_groups = np.unique(groups)
    outer = GroupKFold(n_splits=min(outer_folds, len(unique_groups)))
    pred = np.full(len(y), np.nan)
    fold_rows = []
    for fold, (tr, te) in enumerate(outer.split(X, y, groups=groups), 1):
        train_groups = groups[tr]
        ug = np.unique(train_groups)
        n_inner = min(inner_folds, len(ug))
        if n_inner < 2:
            raise ValueError("Insufficient spatial blocks for leakage-safe stacking")
        inner = GroupKFold(n_splits=n_inner)
        base_oof = np.full((len(tr), len(domain_cols)), np.nan)
        base_test = np.zeros((len(te), len(domain_cols)))
        for d_idx, (domain, cols) in enumerate(domain_cols.items()):
            cols = [c for c in cols if c in X.columns]
            if not cols:
                base_oof[:, d_idx] = 0.0
                base_test[:, d_idx] = 0.0
                continue
            Xt = X.iloc[tr][cols].to_numpy(float)
            Xv = X.iloc[te][cols].to_numpy(float)
            for itr, iva in inner.split(Xt, y[tr], groups=train_groups):
                model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
                model.fit(Xt[itr], y[tr][itr])
                base_oof[iva, d_idx] = model.predict(Xt[iva])
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
            model.fit(Xt, y[tr])
            base_test[:, d_idx] = model.predict(Xv)
        meta = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
        meta.fit(base_oof, y[tr])
        pred[te] = meta.predict(base_test)
        fold_rows.append({"fold": fold, "n_train": len(tr), "n_test": len(te), **_safe_metric(y[te], pred[te])})
    return pred, pd.DataFrame(fold_rows)


def fit_stacked_normative_models(cfg: dict) -> pd.DataFrame:
    maps_path = stage_dir(cfg, "11_vulnerability") / "vulnerability_maps_long.tsv"
    if not maps_path.exists():
        compute_vulnerability_maps(cfg)
    maps = pd.read_csv(maps_path, sep="\t")
    X = pd.read_csv(stage_dir(cfg, "04_normative_features") / "normative_features_z.tsv", sep="\t")
    lookup = load_lookup(cfg)
    X = lookup[["node_index", "label"]].merge(X.drop(columns=["label"], errors="ignore"), on="node_index", validate="one_to_one")
    cent = atlas_centroids(cfg)
    coords = cent[["x", "y", "z"]].to_numpy(float)
    k = min(int(cfg["validation"].get("spatial_blocks", 10)), len(coords))
    groups = KMeans(n_clusters=k, random_state=int(cfg["analysis"]["random_seed"]), n_init=20).fit_predict(np.nan_to_num(coords))
    domains = _domain_feature_map(cfg)
    out = stage_dir(cfg, "12_stacking")
    all_metrics, all_preds = [], []
    for (definition, mod, feat), g in maps.groupby(["definition", "modality", "feature"], sort=False):
        gg = lookup[["node_index", "label"]].merge(g[["node_index", "effect"]], on="node_index", how="left")
        y = gg["effect"].to_numpy(float)
        valid = np.isfinite(y)
        # Only predictors observed for a given anatomical compartment may be used.
        usable_domains = {d: [c for c in cols if c in X.columns and np.isfinite(X.loc[valid, c]).mean() >= 0.8] for d, cols in domains.items()}
        usable_domains = {d: c for d, c in usable_domains.items() if c}
        pred_full = np.full(len(y), np.nan)
        if valid.sum() < 25 or len(usable_domains) < 2:
            continue
        Xv = X.loc[valid].reset_index(drop=True)
        yv = y[valid]
        gv = groups[valid]
        # median imputation is fit from the normative atlas itself (outcome-independent), but only within each selected compartment
        for c in [x for cols in usable_domains.values() for x in cols]:
            Xv[c] = Xv[c].fillna(Xv[c].median())
        p, folds = _stacked_spatial_cv(Xv, yv, usable_domains, gv,
                                       int(cfg["validation"]["outer_folds"]),
                                       int(cfg["validation"]["inner_folds"]),
                                       int(cfg["analysis"]["random_seed"]))
        pred_full[valid] = p
        metric = _safe_metric(y, pred_full)
        tag = f"{definition}__{mod}__{feat}".replace("/", "-")
        folds.to_csv(out / f"{tag}__fold_metrics.tsv", sep="\t", index=False)
        pd.DataFrame({"node_index": lookup["node_index"], "label": lookup["label"], "observed": y, "predicted": pred_full, "spatial_block": groups}).to_csv(out / f"{tag}__predictions.tsv", sep="\t", index=False)
        all_metrics.append({"definition": definition, "modality": mod, "feature": feat, "model": "stacked_domains", "n_nodes": int(valid.sum()), "n_domains": len(usable_domains), **metric})
        all_preds.append({"tag": tag})
    m = pd.DataFrame(all_metrics)
    m.to_csv(out / "stacked_model_metrics.tsv", sep="\t", index=False)
    return m


def compute_resilience(cfg: dict) -> pd.DataFrame:
    """Cross-fitted subject×ROI residual preservation.

    This stage intentionally estimates expected regional values from burden/covariate
    information only. Normative biological predictors are *not* used to construct the
    resilience target, enforcing the anti-circularity rule.
    """
    val_path = stage_dir(cfg, "11_vulnerability") / "regional_values_long.tsv"
    if not val_path.exists():
        assemble_regional_values(cfg)
    vals = pd.read_csv(val_path, sep="\t", dtype={"subject": str})
    ph = _derive_age(load_cross_sectional_phenotype(cfg))
    subj_col = cfg["analysis"]["subject_column"]
    ph[subj_col] = ph[subj_col].astype(str)
    dat = vals.merge(ph, left_on="subject", right_on=subj_col, how="inner", validate="many_to_one")
    status_col = cfg["analysis"].get("status_column", "Statut")
    if status_col in dat.columns:
        keep_status = set(map(str, cfg["vulnerability"].get("severity_status_values", ["Patient", "Presymptomatic"])))
        dat = dat[dat[status_col].astype(str).isin(keep_status)].copy()
    severity = next((s for s in cfg["vulnerability"].get("severity_candidates", []) if s in dat.columns), None)
    if severity is None:
        raise ValueError("No configured disease-severity variable is available; resilience cannot be defined safely")
    out = stage_dir(cfg, "13_resilience")
    rows = []
    seed = int(cfg["analysis"]["random_seed"])
    nfold = int(cfg["resilience"].get("crossfit_folds", 5))
    for (mod, feat, node), g in dat.groupby(["modality", "feature", "node_index"], sort=False):
        y = pd.to_numeric(g["value"], errors="coerce")
        sev = pd.to_numeric(g[severity].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        X = pd.DataFrame({"disease_burden": sev})
        for c in cfg["resilience"].get("burden_covariates", []):
            if c not in g.columns:
                continue
            if c == "Sex" or g[c].dtype == object:
                X = pd.concat([X, pd.get_dummies(g[c].astype(str), prefix=c, drop_first=True, dtype=float)], axis=1)
            else:
                X[c] = pd.to_numeric(g[c], errors="coerce")
        frame = pd.concat([g[["subject"]].reset_index(drop=True), y.reset_index(drop=True).rename("y"), X.reset_index(drop=True)], axis=1).dropna()
        if len(frame) < 20:
            continue
        k = min(nfold, max(2, len(frame)//8))
        cv = KFold(n_splits=k, shuffle=True, random_state=seed)
        expected = np.full(len(frame), np.nan)
        Xmat = frame.drop(columns=["subject", "y"]).to_numpy(float)
        ymat = frame["y"].to_numpy(float)
        for tr, te in cv.split(Xmat):
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(Xmat[tr], ymat[tr])
            expected[te] = model.predict(Xmat[te])
        resilience = expected - ymat
        for subject, obs, exp, res in zip(frame["subject"], ymat, expected, resilience):
            rows.append({"subject": subject, "modality": mod, "feature": feat, "node_index": int(node), "observed": obs, "expected": exp, "resilience": res, "burden_variable": severity})
    res = pd.DataFrame(rows)
    res.to_csv(out / "regional_resilience_crossfit.tsv", sep="\t", index=False)
    return res
