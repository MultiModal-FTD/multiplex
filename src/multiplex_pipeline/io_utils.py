from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd


def sha256(path: str | Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_json(obj, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_matrix(path: str | Path, expected_labels: Iterable[str] | None = None) -> tuple[np.ndarray, list[str] | None]:
    path = Path(path)
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".npy"):
        arr = np.load(path)
        labels = None
    elif suffixes.endswith(".npz"):
        obj = np.load(path, allow_pickle=True)
        key = "matrix" if "matrix" in obj else obj.files[0]
        arr = obj[key]
        labels = obj["labels"].astype(str).tolist() if "labels" in obj else None
    elif suffixes.endswith((".csv", ".tsv", ".txt")):
        sep = "\t" if path.suffix.lower() == ".tsv" else None
        df = pd.read_csv(path, sep=sep, engine="python", index_col=0)
        labels = df.index.astype(str).tolist()
        if df.shape[0] == df.shape[1] and list(df.columns.astype(str)) == labels:
            arr = df.to_numpy(float)
        else:
            # fallback for unlabeled numeric matrices
            raw = pd.read_csv(path, sep=sep, engine="python", header=None)
            arr = raw.apply(pd.to_numeric, errors="coerce").dropna(how="all").dropna(how="all", axis=1).to_numpy(float)
            labels = None
    else:
        raise ValueError(f"Unsupported matrix format: {path}")
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Matrix must be square, got {arr.shape} from {path}")
    if expected_labels is not None and labels is not None:
        exp = list(map(str, expected_labels))
        if set(labels) != set(exp):
            missing = sorted(set(exp) - set(labels))[:10]
            extra = sorted(set(labels) - set(exp))[:10]
            raise ValueError(f"Label mismatch for {path}; missing={missing}, extra={extra}")
        order = [labels.index(x) for x in exp]
        arr = arr[np.ix_(order, order)]
        labels = exp
    return arr, labels


def save_matrix(arr: np.ndarray, labels: list[str], stem: str | Path):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(stem.with_suffix(".npy"), np.asarray(arr, float))
    pd.DataFrame(arr, index=labels, columns=labels).to_csv(stem.with_suffix(".tsv"), sep="\t")


def read_node_profile(path: str | Path, node_col: str = "node_index") -> pd.DataFrame:
    path = Path(path)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    if node_col not in df.columns and "label" not in df.columns:
        # accept an explicit first-column identifier, inferring numeric index vs string label
        if len(df.columns) > 1:
            first = df.columns[0]
            probe = pd.to_numeric(df[first], errors="coerce")
            target = node_col if probe.notna().mean() > 0.95 else "label"
            df = df.rename(columns={first: target})
        else:
            raise ValueError(f"No node identifier column in {path}")
    return df
