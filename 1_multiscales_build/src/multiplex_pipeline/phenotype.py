from __future__ import annotations
from pathlib import Path
import pandas as pd
from .config import stage_dir
from .io_utils import save_json


def load_cross_sectional_phenotype(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["project"]["phenotype_csv"])
    if not path.exists():
        raise FileNotFoundError(f"Phenotype file not found: {path}")
    df = pd.read_csv(path, sep=cfg["project"].get("phenotype_sep", ";"), low_memory=False)
    subj = cfg["analysis"]["subject_column"]
    ses = cfg["analysis"]["session_column"]
    for c in (subj, ses):
        if c not in df.columns:
            raise ValueError(f"Phenotype file missing required column '{c}'")
    if cfg["analysis"].get("baseline_only", True):
        baseline = str(cfg["analysis"]["baseline_session"])
        df = df[df[ses].astype(str) == baseline].copy()
    if df.empty:
        raise ValueError("No phenotype rows remain after cross-sectional baseline selection")
    if df[subj].duplicated().any():
        dup = df.loc[df[subj].duplicated(keep=False), subj].astype(str).unique()[:20]
        raise ValueError(f"Cross-sectional design requires one row per subject; duplicates after baseline filter: {dup.tolist()}")
    return df


def validate_cross_sectional_design(cfg: dict) -> pd.DataFrame:
    out = stage_dir(cfg, "00_validate")
    df = load_cross_sectional_phenotype(cfg)
    subj = cfg["analysis"]["subject_column"]
    ses = cfg["analysis"]["session_column"]
    df.to_csv(out / "cross_sectional_cohort.tsv", sep="\t", index=False)
    save_json({
        "design": "cross_sectional",
        "baseline_session": cfg["analysis"]["baseline_session"],
        "n_subjects": int(df[subj].nunique()),
        "n_rows": int(len(df)),
        "sessions_present": sorted(df[ses].astype(str).unique().tolist()),
    }, out / "design_validation.json")
    return df
