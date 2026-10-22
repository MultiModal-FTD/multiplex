from __future__ import annotations
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from .config import stage_dir
from .io_utils import save_json, sha256


def load_lookup(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["atlas"]["lookup_tsv"])

    if not path.exists():
        raise FileNotFoundError(f"Atlas metadata not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, sep="\t")

    # Canonical atlas metadata uses `roi` for the integer node index.
    # Normalize internally without modifying the source atlas file.
    if "node_index" not in df.columns:
        if "roi" not in df.columns:
            raise ValueError(
                "Atlas metadata must contain either `node_index` or numeric `roi`; "
                f"found={list(df.columns)}"
            )

        roi = pd.to_numeric(df["roi"], errors="coerce")

        if roi.isna().any():
            raise ValueError(
                "`roi` exists but is not a complete numeric node index."
            )

        df = df.rename(columns={"roi": "node_index"})

    if "label" not in df.columns:
        raise ValueError(
            f"Atlas metadata missing `label`; found={list(df.columns)}"
        )

    n_nodes = int(cfg["atlas"]["n_nodes"])

    if len(df) != n_nodes:
        raise ValueError(
            f"Atlas metadata has {len(df)} rows, expected {n_nodes}"
        )

    df["node_index"] = pd.to_numeric(
        df["node_index"], errors="raise"
    ).astype(int)

    if df["node_index"].duplicated().any():
        raise ValueError("Duplicate node_index in atlas metadata")

    if df["label"].astype(str).duplicated().any():
        raise ValueError("Duplicate ROI label in atlas metadata")

    df = df.sort_values("node_index").reset_index(drop=True)

    expected_idx = list(range(1, n_nodes + 1))

    if df["node_index"].tolist() != expected_idx:
        raise ValueError(
            f"Canonical node index must be exactly 1..{n_nodes}"
        )

    return df


def validate_atlas(cfg: dict) -> pd.DataFrame:
    out = stage_dir(cfg, "01_atlas")
    lookup = load_lookup(cfg)
    nifti = Path(cfg["atlas"]["labels_nifti"])
    if not nifti.exists():
        raise FileNotFoundError(f"Merged atlas NIfTI not found: {nifti}")
    img = nib.load(str(nifti))
    vals = np.unique(np.asarray(img.get_fdata(), dtype=int))
    vals = vals[vals > 0]
    expected = np.arange(1, int(cfg["atlas"]["n_nodes"]) + 1)
    if not np.array_equal(vals, expected):
        raise ValueError(f"Atlas label values must be 1..{len(expected)} exactly; got {vals[:20]}... ({len(vals)} labels)")

    structure_col = cfg["atlas"].get("structure_column")
    counts = {}
    if structure_col in lookup.columns:
        s = lookup[structure_col].astype(str).str.lower()
        cortex_values = set(map(str.lower, cfg["atlas"].get("cortical_values", [])))
        sub_values = set(map(str.lower, cfg["atlas"].get("subcortical_values", [])))
        n_ctx = int(s.isin(cortex_values).sum())
        n_sub = int(s.isin(sub_values).sum())
        counts = {"cortical": n_ctx, "subcortical": n_sub}
        if n_ctx and n_ctx != int(cfg["atlas"]["n_cortical"]):
            raise ValueError(f"Lookup reports {n_ctx} cortical nodes, expected {cfg['atlas']['n_cortical']}")
        if n_sub and n_sub != int(cfg["atlas"]["n_subcortical"]):
            raise ValueError(f"Lookup reports {n_sub} subcortical nodes, expected {cfg['atlas']['n_subcortical']}")
        n_ctx_expected = int(cfg["atlas"]["n_cortical"])
        if n_ctx and not s.iloc[:n_ctx_expected].isin(cortex_values).all():
            raise ValueError("Canonical order violation: first 100 nodes must be cortical Schaefer parcels")
        if n_sub and not s.iloc[n_ctx_expected:].isin(sub_values).all():
            raise ValueError("Canonical order violation: final 16 nodes must be Tian S1 subcortical parcels")

    lookup.to_csv(out / "canonical_nodes.tsv", sep="\t", index=False)
    save_json({
        "atlas": cfg["atlas"]["name"],
        "n_nodes": len(lookup),
        "nifti": str(nifti),
        "nifti_sha256": sha256(nifti),
        "lookup_sha256": sha256(cfg["atlas"]["lookup_tsv"]),
        "structure_counts": counts,
    }, out / "atlas_validation.json")
    return lookup
