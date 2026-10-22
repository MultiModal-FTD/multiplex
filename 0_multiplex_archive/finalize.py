from __future__ import annotations
import os
from pathlib import Path
import pandas as pd
from .config import workdir, stage_dir
from .io_utils import sha256, save_json


def finalize(cfg: dict) -> pd.DataFrame:
    root = workdir(cfg)
    out = stage_dir(cfg, "15_final")
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or out in p.parents:
            continue
        try:
            digest = sha256(p)
        except Exception:
            digest = ""
        rows.append({"path": str(p.relative_to(root)), "size_bytes": p.stat().st_size, "sha256": digest})
    df = pd.DataFrame(rows)
    df.to_csv(out / "MASTER_ANALYSIS_MANIFEST.tsv", sep="\t", index=False)
    summary = {
        "design": "cross_sectional",
        "atlas": cfg["atlas"]["name"],
        "n_nodes": cfg["atlas"]["n_nodes"],
        "baseline_session": cfg["analysis"]["baseline_session"],
        "n_files": len(df),
    }
    save_json(summary, out / "FINAL_SUMMARY.json")
    return df
