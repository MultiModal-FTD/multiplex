#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SUB_RE = re.compile(r"sub-(?P<subject>[^_/]+)")
SES_RE = re.compile(r"ses-(?P<visit>[^_/]+)")
DESC_RE = re.compile(r"_desc-(?P<desc>[^_]+)_connectome\.csv$")


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    required = ["base_dir", "dwi_root", "out_root", "atlas_tsv", "atlas_nifti", "n_nodes", "visits", "matrix_layers"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"Missing config keys: {missing}")
    for key in ["base_dir", "dwi_root", "out_root", "atlas_tsv", "atlas_nifti"]:
        cfg[key] = str(Path(cfg[key]))
    return cfg


def ensure_dirs(cfg: dict) -> Dict[str, Path]:
    root = Path(cfg["out_root"])
    dirs = {
        "manifest": root / "00_manifest",
        "subject_session": root / "01_subject_session",
        "qc": root / "02_qc",
        "aggregate": root / "03_aggregate",
        "reliability": root / "04_reliability",
        "changes": root / "05_changes",
        "pls": root / "06_pls",
        "tables": root / "07_tables",
        "gamm": root / "08_gamm",
        "logs": root / "logs",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def parse_subject_visit(path: Path) -> Tuple[Optional[str], Optional[str]]:
    text = path.as_posix()
    sm = SUB_RE.search(text)
    vm = SES_RE.search(text)
    return (sm.group("subject") if sm else None, vm.group("visit") if vm else None)


def atlas_table(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["atlas_tsv"])
    if not path.exists():
        raise FileNotFoundError(f"Atlas TSV is required and was not found: {path}")
    df = pd.read_csv(path, sep="\t")
    n_nodes = int(cfg["n_nodes"])
    if len(df) != n_nodes:
        raise ValueError(f"Atlas TSV has {len(df)} rows; expected {n_nodes}: {path}")
    preferred = ["label", "name", "region", "roi", "parcel", "node", "Label", "Name"]
    col = next((c for c in preferred if c in df.columns), None)
    if col is None:
        string_cols = [c for c in df.columns if df[c].dtype == object]
        if not string_cols:
            raise ValueError(f"Cannot identify label column in atlas TSV: {path}")
        col = string_cols[0]
    out = pd.DataFrame({"node": np.arange(n_nodes, dtype=int), "label": df[col].astype(str).values})
    return out


def sanitize_label(s: str) -> str:
    s = re.sub(r"\s+", "_", str(s).strip())
    s = re.sub(r"[^A-Za-z0-9_.-]+", "-", s)
    return s.strip("-_") or "ROI"


def edge_index(cfg: dict) -> pd.DataFrame:
    atlas = atlas_table(cfg)
    ii, jj = np.triu_indices(int(cfg["n_nodes"]), k=1)
    li = atlas.loc[ii, "label"].astype(str).to_numpy()
    lj = atlas.loc[jj, "label"].astype(str).to_numpy()
    return pd.DataFrame({
        "edge_id": np.arange(len(ii), dtype=int),
        "i": ii,
        "j": jj,
        "roi_i": li,
        "roi_j": lj,
        "pair": [f"{sanitize_label(a)}--{sanitize_label(b)}" for a, b in zip(li, lj)],
    })


def load_matrix(path: Path, n_nodes: int) -> np.ndarray:
    arr = np.genfromtxt(path, delimiter=",", dtype=float)
    if arr.ndim == 1:
        arr = np.genfromtxt(path, delimiter=None, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D matrix, got {arr.shape}: {path}")
    while arr.shape[0] and np.isnan(arr[0]).all():
        arr = arr[1:]
    while arr.shape[1] and np.isnan(arr[:, 0]).all():
        arr = arr[:, 1:]
    while arr.shape[0] and np.isnan(arr[-1]).all():
        arr = arr[:-1]
    while arr.shape[1] and np.isnan(arr[:, -1]).all():
        arr = arr[:, :-1]
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (n_nodes, n_nodes):
        raise ValueError(f"Expected {(n_nodes, n_nodes)}, got {arr.shape}: {path}")
    return arr


def qc_matrix(arr: np.ndarray, cfg: dict, layer: str) -> dict:
    n_nodes = int(cfg["n_nodes"])
    shape_ok = arr.shape == (n_nodes, n_nodes)
    finite = bool(np.isfinite(arr).all())
    max_asym = float(np.nanmax(np.abs(arr - arr.T))) if shape_ok else math.inf
    max_diag = float(np.nanmax(np.abs(np.diag(arr)))) if shape_ok else math.inf
    negative_count = int(np.sum(arr < -float(cfg.get("negative_tolerance", 1e-12))))
    ii, jj = np.triu_indices(n_nodes, 1)
    upper = arr[ii, jj] if shape_ok else np.array([])
    density = float(np.mean(np.abs(upper) > 0)) if upper.size else math.nan
    qcp = bool(
        shape_ok and finite
        and max_asym <= float(cfg.get("symmetry_tolerance", 1e-6))
        and max_diag <= float(cfg.get("diagonal_tolerance", 1e-10))
        and negative_count == 0
    )
    return {
        "layer": layer,
        "shape_ok": shape_ok,
        "finite": finite,
        "n_nan": int(np.isnan(arr).sum()),
        "n_inf": int(np.isinf(arr).sum()),
        "max_asymmetry": max_asym,
        "max_abs_diagonal": max_diag,
        "negative_count": negative_count,
        "density_upper": density,
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
        "mean": float(np.nanmean(arr)),
        "qc_pass": qcp,
    }


def transform_structural(arr: np.ndarray, transform: str) -> np.ndarray:
    if transform == "none":
        return arr.copy()
    if transform == "log1p":
        if np.any(arr < 0):
            raise ValueError("log1p requested but matrix has negative values")
        return np.log1p(arr)
    if transform == "sqrt":
        if np.any(arr < 0):
            raise ValueError("sqrt requested but matrix has negative values")
        return np.sqrt(arr)
    raise ValueError(f"Unknown structural transform: {transform}")


def fisher_z_from_r(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    out = np.clip(r, -0.999999, 0.999999)
    z = np.arctanh(out)
    np.fill_diagonal(z, 0.0)
    return z


def r_from_fisher_z(z: np.ndarray) -> np.ndarray:
    r = np.tanh(z)
    np.fill_diagonal(r, 0.0)
    return r


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))


def read_subject_session_npz(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def structural_file_map(cfg: dict) -> Dict[Tuple[str, str], dict]:
    root = Path(cfg["dwi_root"])
    n = int(cfg["n_nodes"])
    visits = set(cfg["visits"])
    desc_to_layer = {v: k for k, v in cfg["matrix_layers"].items()}
    rows: Dict[Tuple[str, str], dict] = {}
    pattern = f"sub-*_ses-*_atlas{n}_desc-*_connectome.csv"
    for p in root.rglob(pattern):
        subject, visit = parse_subject_visit(p)
        m = DESC_RE.search(p.name)
        if not subject or not visit or visit not in visits or not m:
            continue
        desc = m.group("desc")
        if desc not in desc_to_layer:
            continue
        row = rows.setdefault((subject, visit), {"subject": subject, "visit": visit})
        row[desc_to_layer[desc]] = str(p)
    return rows


def choose_space(paths: List[Path], preferences: Sequence[str]) -> List[Path]:
    if not paths:
        return []
    for space in preferences:
        subset = [p for p in paths if f"space-{space}" in p.name]
        if subset:
            return subset
    return paths


def functional_candidates(cfg: dict, subject: str, visit: str) -> dict:
    """Locate functional inputs for one subject/session.

    Supports both conventional fMRIPrep layouts and this project's
    sessionwise layout:

      fmriprep/sessionwise/ses-<VISIT>/sub-<SUBJECT>/ses-<VISIT>/func/
    """
    fcfg = cfg["functional"]
    root = Path(cfg["fmri_root"])

    result = {
        "fc_files": [],
        "timeseries_files": [],
        "bold_files": [],
    }

    if not root.exists():
        return result

    base_candidates = [
        # Current project layout
        root / "sessionwise" / f"ses-{visit}" / f"sub-{subject}" / f"ses-{visit}",
        root / "sessionwise" / f"ses-{visit}" / f"sub-{subject}",

        # Standard fMRIPrep layouts
        root / f"sub-{subject}" / f"ses-{visit}",
        root / f"sub-{subject}",
    ]

    bases = []
    seen = set()

    for b in base_candidates:
        key = b.as_posix()
        if b.exists() and key not in seen:
            bases.append(b)
            seen.add(key)

    if not bases:
        return result

    task = fcfg.get("task")

    for base in bases:

        for pat in fcfg.get("precomputed_fc_patterns", []):
            result["fc_files"].extend(base.rglob(pat))

        for pat in fcfg.get("timeseries_patterns", []):
            result["timeseries_files"].extend(base.rglob(pat))

        result["bold_files"].extend(
            base.rglob(
                fcfg.get(
                    "bold_pattern",
                    "*desc-preproc_bold.nii.gz"
                )
            )
        )

    for key in result:
        vals = sorted(set(Path(x) for x in result[key]))

        vals = [
            x for x in vals
            if parse_subject_visit(x) == (subject, visit)
        ]

        if task:
            vals = [
                x for x in vals
                if f"task-{task}" in x.name
            ]

        result[key] = vals

    result["bold_files"] = choose_space(
        result["bold_files"],
        fcfg.get("space_preference", [])
    )

    # Prefer repaired fMRI where available; retain production for other sessions.
    repair_root = Path(cfg["base_dir"]) / (
        "derivatives/reprocessing/problem_cases/fmri/fmriprep"
    )
    if root != repair_root and repair_root.exists():
        repair_cfg = {**cfg, "fmri_root": str(repair_root)}
        repaired = functional_candidates(repair_cfg, subject, visit)
        if repaired["bold_files"]:
            return repaired

    return result


def find_confounds_for_bold(bold: Path) -> Optional[Path]:
    name = bold.name
    stem = name
    for token in ["_space-", "_desc-preproc_bold.nii.gz", "_bold.nii.gz"]:
        if token in stem:
            stem = stem.split(token)[0]
            break
    candidates = sorted(bold.parent.glob(stem + "*_desc-confounds_timeseries.tsv"))
    if not candidates:
        # fMRIPrep confounds do not carry space entity; match subject/session/task/run prefix.
        parts = [x for x in bold.name.split("_") if x.startswith(("sub-", "ses-", "task-", "run-", "acq-"))]
        prefix = "_".join(parts)
        candidates = sorted(bold.parent.glob(prefix + "*_desc-confounds_timeseries.tsv"))
    return candidates[0] if candidates else None


def select_confounds(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == "none":
        return pd.DataFrame(index=df.index)
    cols: List[str] = []
    if strategy == "motion24_wm_csf_cosine":
        base_motion = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
        suffixes = ["", "_derivative1", "_power2", "_derivative1_power2"]
        for b in base_motion:
            for s in suffixes:
                c = b + s
                if c in df.columns:
                    cols.append(c)
        for b in ["white_matter", "csf"]:
            for s in ["", "_derivative1", "_power2", "_derivative1_power2"]:
                c = b + s
                if c in df.columns:
                    cols.append(c)
        cols.extend([c for c in df.columns if c.startswith("cosine")])
    else:
        raise ValueError(f"Unknown confound strategy: {strategy}")
    out = df.loc[:, list(dict.fromkeys(cols))].copy() if cols else pd.DataFrame(index=df.index)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def functional_from_timeseries(path: Path, cfg: dict) -> Tuple[np.ndarray, np.ndarray, dict]:
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    numeric = df.select_dtypes(include=[np.number])
    n = int(cfg["n_nodes"])
    if numeric.shape[1] != n:
        # Try raw no-header matrix.
        arr = np.genfromtxt(path, delimiter=("\t" if sep == "\t" else ","), dtype=float)
        if arr.ndim != 2 or arr.shape[1] != n:
            raise ValueError(f"Timeseries must have {n} numeric ROI columns, got {numeric.shape[1]}: {path}")
        ts = arr
    else:
        ts = numeric.to_numpy(float)
    if ts.shape[0] < int(cfg["functional"].get("min_timepoints_after_scrub", 100)):
        raise ValueError(f"Too few time points ({ts.shape[0]}): {path}")
    r = np.corrcoef(ts, rowvar=False)
    np.fill_diagonal(r, 0.0)
    z = fisher_z_from_r(r)
    return r, z, {"source": "timeseries", "path": str(path), "n_timepoints": int(ts.shape[0])}


def functional_from_precomputed(path: Path, cfg: dict) -> Tuple[np.ndarray, np.ndarray, dict]:
    arr = load_matrix(path, int(cfg["n_nodes"]))
    # Heuristic: correlation matrices lie in [-1,1]; otherwise assume Fisher-z.
    finite = arr[np.isfinite(arr)]
    if finite.size and finite.min() >= -1.000001 and finite.max() <= 1.000001:
        r = arr.copy()
        np.fill_diagonal(r, 0.0)
        z = fisher_z_from_r(r)
        kind = "pearson_r"
    else:
        z = arr.copy()
        np.fill_diagonal(z, 0.0)
        r = r_from_fisher_z(z)
        kind = "fisher_z"
    return r, z, {"source": "precomputed_fc", "path": str(path), "matrix_kind": kind}


def functional_from_bold(bold_files: Sequence[Path], cfg: dict) -> Tuple[np.ndarray, np.ndarray, dict]:
    try:
        import nibabel as nib
        from nilearn.maskers import NiftiLabelsMasker
    except Exception as exc:
        raise RuntimeError("BOLD-to-FC mode requires nibabel and nilearn") from exc

    fcfg = cfg["functional"]
    atlas = Path(cfg["atlas_nifti"])
    if not atlas.exists():
        raise FileNotFoundError(f"Atlas NIfTI not found: {atlas}")
    run_z = []
    run_meta = []
    for bold in bold_files:
        confounds_path = find_confounds_for_bold(bold)
        if fcfg.get("require_confounds", True) and confounds_path is None:
            raise FileNotFoundError(f"No fMRIPrep confounds found for {bold}")
        conf = None
        sample_mask = None
        if confounds_path is not None:
            cdf = pd.read_csv(confounds_path, sep="\t")
            conf = select_confounds(cdf, fcfg.get("confound_strategy", "motion24_wm_csf_cosine"))
            keep = np.ones(len(cdf), dtype=bool)
            if "framewise_displacement" in cdf.columns:
                fd = pd.to_numeric(cdf["framewise_displacement"], errors="coerce").fillna(0.0).to_numpy()
                keep &= fd <= float(fcfg.get("fd_threshold", 0.5))
            for c in cdf.columns:
                if c.startswith("non_steady_state_outlier") or c.startswith("motion_outlier"):
                    vals = pd.to_numeric(cdf[c], errors="coerce").fillna(0.0).to_numpy()
                    keep &= vals < 0.5
            sample_mask = np.where(keep)[0]
        img = nib.load(str(bold))
        tr = float(img.header.get_zooms()[3])
        masker = NiftiLabelsMasker(
            labels_img=str(atlas),
            resampling_target="data",
            standardize="zscore_sample" if fcfg.get("standardize", True) else False,
            detrend=bool(fcfg.get("detrend", True)),
            high_pass=float(fcfg.get("high_pass_hz", 0.008)) if fcfg.get("high_pass_hz") is not None else None,
            low_pass=float(fcfg.get("low_pass_hz", 0.09)) if fcfg.get("low_pass_hz") is not None else None,
            t_r=tr,
            memory_level=0,
            verbose=0,
        )
        ts = masker.fit_transform(str(bold), confounds=conf, sample_mask=sample_mask)
        if ts.shape[1] != int(cfg["n_nodes"]):
            raise ValueError(f"Atlas extraction returned {ts.shape[1]} ROIs; expected {cfg['n_nodes']}: {bold}")
        min_tp = int(fcfg.get("min_timepoints_after_scrub", 100))
        if ts.shape[0] < min_tp:
            raise ValueError(f"Only {ts.shape[0]} time points remain after scrubbing; require {min_tp}: {bold}")
        r = np.corrcoef(ts, rowvar=False)
        np.fill_diagonal(r, 0.0)
        z = fisher_z_from_r(r)
        run_z.append(z)
        run_meta.append({"bold": str(bold), "confounds": str(confounds_path or ""), "tr": tr, "n_timepoints": int(ts.shape[0])})
    if not run_z:
        raise ValueError("No BOLD runs available")
    if len(run_z) == 1:
        z_mean = run_z[0]
    else:
        weights = np.array([max(m["n_timepoints"] - 3, 1) for m in run_meta], dtype=float)
        z_mean = np.average(np.stack(run_z, axis=0), axis=0, weights=weights)
        np.fill_diagonal(z_mean, 0.0)
    r_mean = r_from_fisher_z(z_mean)
    return r_mean, z_mean, {"source": "preproc_bold", "runs": run_meta, "n_runs": len(run_meta)}


def load_functional_for_subject_session(cfg: dict, subject: str, visit: str, row: Mapping[str, object]) -> Tuple[np.ndarray, np.ndarray, dict]:
    source = cfg["functional"].get("source", "auto")
    fc_files = [Path(x) for x in str(row.get("fc_files", "")).split(";") if x]
    ts_files = [Path(x) for x in str(row.get("timeseries_files", "")).split(";") if x]
    bold_files = [Path(x) for x in str(row.get("bold_files", "")).split(";") if x]
    if source in ("auto", "precomputed") and fc_files:
        # If several matrices exist, require explicit disambiguation rather than silently choosing a run.
        if len(fc_files) != 1:
            raise ValueError(f"Found {len(fc_files)} precomputed FC matrices for sub-{subject} ses-{visit}; expected one")
        return functional_from_precomputed(fc_files[0], cfg)
    if source in ("auto", "timeseries") and ts_files:
        if len(ts_files) != 1:
            raise ValueError(f"Found {len(ts_files)} timeseries files for sub-{subject} ses-{visit}; expected one")
        return functional_from_timeseries(ts_files[0], cfg)
    if source in ("auto", "bold") and bold_files:
        return functional_from_bold(bold_files, cfg)
    raise FileNotFoundError(f"No usable functional input for sub-{subject} ses-{visit}")


def vector_upper(arr: np.ndarray, cfg: dict) -> np.ndarray:
    ii, jj = np.triu_indices(int(cfg["n_nodes"]), 1)
    return arr[ii, jj]


def wide_columns(cfg: dict, prefix: str) -> List[str]:
    e = edge_index(cfg)
    return [f"{prefix}__{p}" for p in e["pair"]]
