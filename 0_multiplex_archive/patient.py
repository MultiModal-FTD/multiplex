from __future__ import annotations
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from .atlas import load_lookup
from .config import stage_dir
from .io_utils import load_matrix, read_node_profile, save_matrix
from .phenotype import load_cross_sectional_phenotype


def _imaging_subject(subject: str) -> str:
    """
    Convert phenotype subject identifiers to the alphanumeric imaging/BIDS
    identifier used in derivative paths.

    Example
    -------
    001-0001BE -> 0010001BE

    The original phenotype identifier is never modified in cohort tables.
    """
    return "".join(ch for ch in str(subject).strip() if ch.isalnum())


def _format_glob(pattern: str, subject: str, session: str) -> str:
    """
    Format a patient-input path.

    Placeholders:
      {subject}            imaging/BIDS ID, e.g. 0010001BE
      {imaging_subject}    same as {subject}
      {phenotype_subject}  original phenotype ID, e.g. 001-0001BE
      {session}            session label, e.g. M000
    """
    imaging_subject = _imaging_subject(subject)

    return pattern.format(
        subject=imaging_subject,
        imaging_subject=imaging_subject,
        phenotype_subject=str(subject),
        session=session,
    )


def inventory_patient_inputs(cfg: dict) -> pd.DataFrame:
    cohort = load_cross_sectional_phenotype(cfg)
    subj_col = cfg["analysis"]["subject_column"]
    session = str(cfg["analysis"]["baseline_session"])
    rows = []
    for _, row in cohort.iterrows():
        subject = str(row[subj_col])
        rec = {
            "subject": subject,
            "imaging_subject": _imaging_subject(subject),
            "session": session,
        }
        complete = True
        for mod, spec in cfg["patient_inputs"]["modalities"].items():
            if not spec.get("enabled", False):
                continue
            pattern = _format_glob(spec["glob"], subject, session)
            matches = sorted(glob.glob(pattern))
            rec[f"{mod}_n"] = len(matches)
            rec[f"{mod}_path"] = matches[0] if len(matches) == 1 else ""
            rec[f"{mod}_pattern"] = pattern
            rec[f"{mod}_status"] = "ok" if len(matches) == 1 else ("missing" if len(matches) == 0 else "ambiguous")
            if len(matches) != 1:
                complete = False
        rec["complete_modalities"] = complete
        rows.append(rec)
    out = stage_dir(cfg, "06_patient_inventory")
    df = pd.DataFrame(rows)
    df.to_csv(out / "patient_input_inventory.tsv", sep="\t", index=False)
    return df


def _align_profile(df: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    id_candidates = [c for c in ["node_index", "label"] if c in df.columns]
    if not id_candidates:
        raise ValueError("Node profile must contain node_index or label")
    if "node_index" in df.columns:
        x = df.copy()
        x["node_index"] = pd.to_numeric(x["node_index"], errors="raise").astype(int)
        if x["node_index"].duplicated().any():
            raise ValueError("Duplicate node_index in node profile")
        x = lookup[["node_index", "label"]].merge(x, on="node_index", how="left", validate="one_to_one", suffixes=("", "_input"))
    else:
        x = df.copy()
        x["label"] = x["label"].astype(str)
        if x["label"].duplicated().any():
            raise ValueError("Duplicate label in node profile")
        x = lookup[["node_index", "label"]].merge(x, on="label", how="left", validate="one_to_one")
    return x


def _profile_similarity(aligned: pd.DataFrame, cfg: dict) -> tuple[np.ndarray | None, pd.DataFrame]:
    ignore = {"node_index", "label", "label_input"}
    numcols = [c for c in aligned.columns if c not in ignore and pd.api.types.is_numeric_dtype(aligned[c])]
    attrs = aligned[["node_index", "label"] + numcols].copy()
    if len(numcols) < 2:
        if cfg["patient_layers"].get("allow_single_feature_as_network", False):
            x = aligned[numcols[0]].to_numpy(float)
            # Explicit, opt-in absolute-difference affinity. Never used by default.
            scale = np.nanstd(x)
            if not np.isfinite(scale) or scale == 0:
                raise ValueError("Cannot build single-feature affinity: zero/invalid variance")
            D = np.abs(x[:, None] - x[None, :]) / scale
            A = np.exp(-0.5 * D**2)
            np.fill_diagonal(A, 0.0)
            return A, attrs
        return None, attrs
    M = aligned[numcols].to_numpy(float)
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
    np.fill_diagonal(A, 0.0)
    return A, attrs


def build_patient_layers(cfg: dict) -> pd.DataFrame:
    inv_path = stage_dir(cfg, "06_patient_inventory") / "patient_input_inventory.tsv"
    if not inv_path.exists():
        inventory_patient_inputs(cfg)
    inv = pd.read_csv(inv_path, sep="\t", dtype={"subject": str, "session": str})
    lookup = load_lookup(cfg)
    labels = lookup["label"].astype(str).tolist()
    n_nodes = len(labels)
    out = stage_dir(cfg, "07_patient_layers")
    audit = []
    allow_unlabeled = bool(cfg["patient_layers"].get("allow_unlabeled_matrices", False))
    for _, rec in inv.iterrows():
        subject, session = str(rec.subject), str(rec.session)
        sdir = out / f"sub-{subject}" / f"ses-{session}"
        (sdir / "matrices").mkdir(parents=True, exist_ok=True)
        (sdir / "node_attributes").mkdir(parents=True, exist_ok=True)
        for mod, spec in cfg["patient_inputs"]["modalities"].items():
            if not spec.get("enabled", False):
                continue
            path = str(rec.get(f"{mod}_path", ""))
            status = str(rec.get(f"{mod}_status", "missing"))
            a = {"subject": subject, "session": session, "modality": mod, "source": path, "status": "failed", "reason": ""}
            if status != "ok" or not path:
                a["reason"] = f"inventory status={status}"
                audit.append(a)
                continue
            try:
                if spec["kind"] == "matrix":
                    A, matrix_labels = load_matrix(path, expected_labels=labels)
                    if matrix_labels is None and not allow_unlabeled:
                        raise ValueError("Unlabeled matrices are rejected by default; provide row/column labels or set allow_unlabeled_matrices=true after verifying canonical order")
                    if A.shape != (n_nodes, n_nodes):
                        raise ValueError(f"Expected {n_nodes}x{n_nodes}, got {A.shape}")
                    if cfg["patient_layers"].get("symmetrize_matrices", True):
                        A = np.nanmean(np.stack([A, A.T]), axis=0)
                    if cfg["patient_layers"].get("zero_diagonal", True):
                        np.fill_diagonal(A, 0.0)
                    save_matrix(A, labels, sdir / "matrices" / mod)
                    a.update({"status": "ok", "representation": "edge_matrix", "finite_fraction": float(np.mean(np.isfinite(A)))})
                elif spec["kind"] == "node_profile":
                    prof = read_node_profile(path)
                    aligned = _align_profile(prof, lookup)
                    A, attrs = _profile_similarity(aligned, cfg)
                    attrs.to_csv(sdir / "node_attributes" / f"{mod}.tsv", sep="\t", index=False)
                    if A is not None:
                        save_matrix(A, labels, sdir / "matrices" / mod)
                        rep = "edge_matrix+node_attributes"
                    else:
                        rep = "node_attributes_only"
                    a.update({"status": "ok", "representation": rep, "finite_fraction": float(np.mean(np.isfinite(A))) if A is not None else np.nan})
                else:
                    raise ValueError(f"Unknown kind={spec['kind']}")
            except Exception as e:
                a["reason"] = f"{type(e).__name__}: {e}"
            audit.append(a)
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(out / "patient_layer_audit.tsv", sep="\t", index=False)
    return audit_df
