#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import spatial
from scipy.stats import pearsonr, rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

from brainmaps.spatial import (
    load_sphere,
    load_parcellation,
    clean_parcel_name,
    cortical_rows_by_hemi,
    parcel_centroids,
    gen_rotation,
    vasa_spins,
    vector_corr_with_spins,
)



BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")
CODE = Path(__file__).resolve().parent
LEGACY = CODE / "legacy_brainmaps"
ENV_SITE = BASE / "code/envs/brainmaps_neuromaps005_site"

PRIMARY = BASE / "derivatives/multiplex/primary_rwrm_v1"
FINAL = BASE / "derivatives/multiplex/final_science"
PHENO = FINAL / "phenotype_associations"
BM = FINAL / "brainmaps"
INPUTS = BM / "inputs"
SPINS_DIR = BM / "spatial_nulls"
RESULTS = BM / "results"
LOGS = BM / "logs"
PAPER = FINAL / "paper_ready"

N_PERM = 5000
SEED = 20261130

for p in [BM, INPUTS, SPINS_DIR, RESULTS, LOGS, PAPER]:
    p.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def safe_read(path: Path) -> pd.DataFrame:
    attempts = [
        dict(sep="\t"),
        dict(sep=","),
        dict(sep=";"),
    ]
    last = None
    for kw in attempts:
        try:
            d = pd.read_csv(path, low_memory=False, **kw)
            if d.shape[1] > 1:
                return d
        except Exception as e:
            last = e
    raise RuntimeError(f"Could not parse table {path}: {last}")


def norm_text(x) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())


def hemi_code(x) -> str | None:
    s = str(x).strip().lower()
    if s in {"l", "lh", "left"} or s.startswith("left") or s.startswith("lh"):
        return "L"
    if s in {"r", "rh", "right"} or s.startswith("right") or s.startswith("rh"):
        return "R"
    return None


def bh(values):
    p = np.asarray(values, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def candidate_roots():
    roots = []
    der = BASE / "derivatives"
    if der.is_dir():
        for p in der.iterdir():
            if "multiplex" in p.name.lower():
                roots.append(p)
    roots += [
        BASE / "code/multiplex",
        BASE / "atlases",
        Path.home() / "neuromaps-data",
        Path.home() / "nnt-data",
        Path.home() / "netneurotools-data",
        Path.home() / ".cache/neuromaps",
        Path.home() / ".cache/netneurotools",
    ]
    parent = BASE.parent
    if parent.is_dir():
        for p in parent.iterdir():
            if "multiplex" in p.name.lower() and p not in roots:
                roots.append(p)
    out = []
    seen = set()
    for p in roots:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        if p.exists() and str(rp) not in seen:
            out.append(p)
            seen.add(str(rp))
    return out


def exact_named_files(roots, names):
    names = set(names)
    hits = []
    skip = {".git", "__pycache__", "node_modules"}
    for root in roots:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in skip]
            for fn in fns:
                if fn in names:
                    hits.append(Path(dp) / fn)
    return hits


META_NAMES = {
    "roi", "roi_id", "parcel", "parcel_id", "index",
    "label", "name", "source", "structure", "hemisphere",
    "network", "x", "y", "z",
}


def nearby_manifest(matrix_path: Path):
    candidates = []
    for par in [matrix_path.parent, matrix_path.parent.parent]:
        for name in ["feature_manifest.tsv", "feature_manifest.csv"]:
            p = par / name
            if p.is_file():
                candidates.append(p)
    return candidates[0] if candidates else None


def feature_columns(df: pd.DataFrame, path: Path):
    manifest = nearby_manifest(path)
    if manifest:
        try:
            m = safe_read(manifest)
            for c in ["feature", "name", "annotation", "id"]:
                if c in m.columns:
                    vals = [str(x) for x in m[c].dropna()]
                    vals = [x for x in vals if x in df.columns]
                    if len(vals) == 38:
                        return vals, manifest
        except Exception:
            pass

    cols = []
    for c in df.columns:
        if norm_text(c) in META_NAMES:
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().sum() >= 80:
            cols.append(c)
    return cols, manifest


def scan_normative_candidates():
    roots = candidate_roots()
    paths = exact_named_files(
        roots,
        ["normative_features_raw.tsv", "normative_features_z.tsv"],
    )
    rows = []
    candidates = []
    for p in paths:
        try:
            d = safe_read(p)
            feats, man = feature_columns(d, p)
            finite = {}
            for c in feats:
                finite[c] = int(pd.to_numeric(d[c], errors="coerce").notna().sum())
            row = {
                "path": str(p),
                "rows": int(len(d)),
                "columns": int(d.shape[1]),
                "n_feature_columns": int(len(feats)),
                "min_finite_feature": int(min(finite.values())) if finite else 0,
                "feature_manifest": str(man) if man else "",
            }
            rows.append(row)
            candidates.append((p, d, feats, man, row))
        except Exception as e:
            rows.append({
                "path": str(p),
                "rows": -1,
                "columns": -1,
                "n_feature_columns": -1,
                "min_finite_feature": -1,
                "feature_manifest": "",
                "error": repr(e),
            })
    inv = pd.DataFrame(rows)
    inv.to_csv(BM / "00_normative_candidate_inventory.tsv", sep="\t", index=False)
    candidates.sort(
        key=lambda x: (
            x[4]["n_feature_columns"],
            x[4]["min_finite_feature"],
            -abs(x[4]["rows"] - 116),
        ),
        reverse=True,
    )
    return candidates


def discover_atlas_lut() -> Path:
    preferred = BASE / "atlases/custom/atlas_schaefer100-17N_TianS1-16_merged"
    roots = [preferred, BASE / "atlases/custom", BASE / "atlases"]
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for p in list(root.rglob("*.tsv")) + list(root.rglob("*.csv")):
            try:
                d = safe_read(p)
            except Exception:
                continue
            if "roi" not in d.columns or "label" not in d.columns:
                continue
            rr = pd.to_numeric(d["roi"], errors="coerce")
            if len(d) == 116 and rr.tolist() == list(range(1, 117)):
                score = sum(c in d.columns for c in [
                    "source", "structure", "hemisphere", "network"
                ])
                hits.append((score, p, d))
    if not hits:
        raise RuntimeError("Could not locate exact 116-row atlas LUT.")
    hits.sort(key=lambda x: (x[0], str(x[1])), reverse=True)
    return hits[0][1]


def config_candidates():
    roots = [BASE / "code/multiplex"]
    der = BASE / "derivatives"
    if der.exists():
        roots.extend([p for p in der.iterdir() if "multiplex" in p.name.lower()])
    out = []
    for root in roots:
        if not root.exists():
            continue
        for ext in ("*.yaml", "*.yml", "*.json"):
            for p in root.rglob(ext):
                try:
                    if p.stat().st_size > 5_000_000:
                        continue
                    txt = p.read_text(errors="ignore")
                except Exception:
                    continue
                if "neuromaps" in txt and "curated_features" in txt:
                    out.append(p)
    return sorted(set(out))


def parse_config(path: Path):
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("PyYAML unavailable for legacy config") from e
    return yaml.safe_load(path.read_text())


def ensure_neuromaps():
    if str(ENV_SITE) not in sys.path:
        sys.path.insert(0, str(ENV_SITE))
    try:
        import neuromaps
        return True, getattr(neuromaps, "__version__", "unknown"), "existing"
    except Exception:
        pass

    ENV_SITE.mkdir(parents=True, exist_ok=True)
    indexes = [
        "https://www.piwheels.org/simple",
        "https://pypi.org/simple",
    ]
    errors = []
    for idx in indexes:
        cmd = [
            sys.executable, "-m", "pip", "install",
            "--target", str(ENV_SITE),
            "--no-deps",
            "--disable-pip-version-check",
            "--retries", "1",
            "--timeout", "20",
            "--index-url", idx,
            "neuromaps==0.0.5",
        ]
        try:
            cp = subprocess.run(
                cmd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=90,
                check=False,
            )
            errors.append({"index": idx, "returncode": cp.returncode, "tail": cp.stdout[-4000:]})
        except Exception as e:
            errors.append({"index": idx, "error": repr(e)})
        if str(ENV_SITE) not in sys.path:
            sys.path.insert(0, str(ENV_SITE))
        try:
            import importlib
            importlib.invalidate_caches()
            import neuromaps
            write_json(BM / "00_neuromaps_install_attempt.json", errors)
            return True, getattr(neuromaps, "__version__", "unknown"), idx
        except Exception:
            continue

    write_json(BM / "00_neuromaps_install_attempt.json", errors)
    return False, None, "unavailable"


def try_legacy_recovery():
    status = {
        "attempted": False,
        "neuromaps": None,
        "configs": [],
        "errors": [],
    }
    ok, version, where = ensure_neuromaps()
    status["neuromaps"] = {"available": ok, "version": version, "source": where}
    if not ok:
        return status

    cfgs = config_candidates()
    status["configs"] = [str(x) for x in cfgs]
    if not cfgs:
        return status

    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    try:
        from brainmaps import normative
    except Exception as e:
        status["errors"].append(f"legacy import: {e!r}")
        return status

    for cfg_path in cfgs:
        try:
            cfg = parse_config(cfg_path)
            if not isinstance(cfg, dict):
                continue
            nm = cfg.get("neuromaps", {})
            curated = nm.get("curated_features", []) if isinstance(nm, dict) else []
            if len(curated) != 38:
                continue
            status["attempted"] = True
            normative.fetch_and_parcellate_neuromaps(cfg)
            status["successful_config"] = str(cfg_path)
            break
        except Exception as e:
            status["errors"].append(f"{cfg_path}: {e!r}")
    return status


def surface_search_roots(extra=None):
    roots = [
        Path.home() / "nnt-data",
        Path.home() / "netneurotools-data",
        Path.home() / "neuromaps-data",
        Path.home() / ".cache/netneurotools",
        Path.home() / ".cache/neuromaps",
        BASE / "atlases",
    ]
    if extra:
        roots.extend(extra)
    return [p for p in roots if p.exists()]


def detect_hemi_name(name: str):
    s = name.lower()
    if re.search(r"(^|[._-])lh([._-]|$)", s) or "hemi-l" in s or "left" in s:
        return "L"
    if re.search(r"(^|[._-])rh([._-]|$)", s) or "hemi-r" in s or "right" in s:
        return "R"
    return None


def discover_surface_bundle(extra_roots=None):
    roots = surface_search_roots(extra_roots)
    parcels = {"L": [], "R": []}
    spheres = {"L": [], "R": []}
    skip = {".git", "__pycache__", "node_modules"}

    for root in roots:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in skip]
            for fn in fns:
                low = fn.lower()
                p = Path(dp) / fn
                hemi = detect_hemi_name(fn)
                if hemi and (
                    ("schaefer" in low and "100" in low and "17" in low)
                    and (low.endswith(".annot") or low.endswith(".label.gii"))
                ):
                    parcels[hemi].append(p)
                if hemi and (
                    low.endswith(".sphere")
                    or low.endswith(".sphere.reg")
                    or ("sphere" in low and low.endswith(".surf.gii"))
                ):
                    spheres[hemi].append(p)

    # Prefer FreeSurfer annot pairs with directly inferable spheres.
    for lp in parcels["L"]:
        if not lp.name.lower().endswith(".annot"):
            continue
        for rp in parcels["R"]:
            if not rp.name.lower().endswith(".annot"):
                continue
            if lp.parent != rp.parent:
                continue
            surfdir = lp.parent.parent / "surf"
            ls = surfdir / "lh.sphere"
            rs = surfdir / "rh.sphere"
            if ls.is_file() and rs.is_file():
                return {
                    "lh_parcellation": str(lp),
                    "rh_parcellation": str(rp),
                    "lh_sphere": str(ls),
                    "rh_sphere": str(rs),
                    "format": "freesurfer_annot",
                }

    # Otherwise use GIFTI pair and choose a sphere pair by matching vertex count later.
    lg = [p for p in parcels["L"] if p.name.lower().endswith(".label.gii")]
    rg = [p for p in parcels["R"] if p.name.lower().endswith(".label.gii")]
    if lg and rg and spheres["L"] and spheres["R"]:
        for lp in lg:
            for rp in rg:
                try:
                    nl = len(np.asarray(nib.load(str(lp)).agg_data()).squeeze())
                    nr = len(np.asarray(nib.load(str(rp)).agg_data()).squeeze())
                except Exception:
                    continue
                for ls in spheres["L"]:
                    try:
                        dat = nib.load(str(ls)).agg_data()
                        xyz = dat[0] if isinstance(dat, tuple) else dat
                        if len(xyz) != nl:
                            continue
                    except Exception:
                        continue
                    for rs in spheres["R"]:
                        try:
                            dat = nib.load(str(rs)).agg_data()
                            xyz = dat[0] if isinstance(dat, tuple) else dat
                            if len(xyz) != nr:
                                continue
                        except Exception:
                            continue
                        return {
                            "lh_parcellation": str(lp),
                            "rh_parcellation": str(rp),
                            "lh_sphere": str(ls),
                            "rh_sphere": str(rs),
                            "format": "gifti",
                        }
    return None


def stage41_prepare():
    print("=" * 80)
    print("STAGE 41 — RECOVER / VALIDATE 38 BRAINMAPS")
    print("=" * 80)

    atlas_path = discover_atlas_lut()
    atlas = safe_read(atlas_path)
    atlas["roi"] = pd.to_numeric(atlas["roi"], errors="raise").astype(int)
    atlas = atlas.sort_values("roi").reset_index(drop=True)

    candidates = scan_normative_candidates()
    recovery = None

    best = candidates[0] if candidates else None
    if best is None or len(best[2]) < 38:
        recovery = try_legacy_recovery()
        write_json(BM / "00_legacy_recovery_report.json", recovery)
        candidates = scan_normative_candidates()
        best = candidates[0] if candidates else None

    if best is None:
        raise RuntimeError(
            "No normative_features_raw/z table found in multiplex project roots."
        )

    src_path, raw, feats, feature_manifest, meta = best
    if len(feats) != 38:
        raise RuntimeError(
            f"Best BrainMaps matrix has {len(feats)} usable feature columns, not 38. "
            f"See {BM / '00_normative_candidate_inventory.tsv'} and "
            f"{BM / '00_legacy_recovery_report.json'}."
        )

    if "roi" in raw.columns:
        raw["roi"] = pd.to_numeric(raw["roi"], errors="raise").astype(int)
        raw = raw.sort_values("roi").reset_index(drop=True)
        if raw["roi"].tolist() != list(range(1, 117)):
            raise RuntimeError("BrainMaps matrix ROI column is not exact 1..116.")
    else:
        if len(raw) != 116:
            raise RuntimeError(f"BrainMaps matrix has {len(raw)} rows, expected 116.")
        raw = raw.copy()
        raw.insert(0, "roi", np.arange(1, 117))

    norm = raw[["roi", *feats]].copy()
    for c in feats:
        norm[c] = pd.to_numeric(norm[c], errors="coerce")

    cortex = atlas[
        atlas.get("source", pd.Series([""] * len(atlas)))
        .astype(str).str.contains("schaefer", case=False, na=False)
    ]
    if len(cortex) != 100:
        cortex = atlas.iloc[:100].copy()
    cortex_rois = cortex["roi"].astype(int).tolist()

    cmat = norm.set_index("roi").loc[cortex_rois, feats]
    # HILL2010_STAGE41_VALIDATION_PATCH
    bad_cortex = []

    for c in feats:

        x = cmat[c].to_numpy(float)
        finite = np.isfinite(x)

        if finite.all():
            continue

        hill_ok = (
            c == "hill2010__devexp"
            and finite.size == 100
            and not finite[:50].any()
            and finite[50:].all()
        )

        if not hill_ok:
            bad_cortex.append(c)
    if bad_cortex:
        raise RuntimeError(
            "All 38 primary cortical BrainMaps must be finite across the 100 Schaefer "
            f"parcels. Non-finite features: {bad_cortex}"
        )

    atlas_out = INPUTS / "atlas116_lookup.tsv"
    norm_out = INPUTS / "normative_features_116x38.tsv"
    atlas.to_csv(atlas_out, sep="\t", index=False)
    norm.to_csv(norm_out, sep="\t", index=False)

    assoc = {}
    for name in ["parcellation_audit.tsv", "feature_manifest.tsv",
                 "feature_standardization_qc.tsv", "neuromaps_inventory.tsv"]:
        hits = []
        for par in [src_path.parent, src_path.parent.parent]:
            p = par / name
            if p.is_file():
                hits.append(p)
        if hits:
            dst = INPUTS / name
            shutil.copy2(hits[0], dst)
            assoc[name] = str(hits[0])

    extra_roots = [src_path.parent, src_path.parent.parent]
    cfgs = config_candidates()
    for cp in cfgs:
        try:
            cfg = parse_config(cp)
            dd = cfg.get("neuromaps", {}).get("data_dir")
            if dd:
                extra_roots.append(Path(dd))
        except Exception:
            pass

    surface_bundle = discover_surface_bundle(extra_roots)

    manifest = {
        "status": "PASS_BRAINMAP_SOURCE_38",
        "source_matrix": str(src_path),
        "source_matrix_sha256": sha256(src_path),
        "normalized_matrix": str(norm_out),
        "normalized_matrix_sha256": sha256(norm_out),
        "atlas_lut_source": str(atlas_path),
        "atlas_lut": str(atlas_out),
        "atlas_lut_sha256": sha256(atlas_out),
        "n_rois": 116,
        "n_cortex": 100,
        "n_subcortex": 16,
        "n_features": 38,
        "features": feats,
        "associated_files": assoc,
        "surface_bundle": surface_bundle,
        "legacy_recovery": recovery,
    }
    write_json(BM / "01_brainmap_source_manifest.json", manifest)
    (BM / "PASS_41_BRAINMAP_SOURCE").write_text("PASS_BRAINMAP_SOURCE_38\n")

    print(f"PASS — 38 BrainMaps validated: {src_path}")
    if surface_bundle:
        print("PASS — Schaefer-100 surface/sphere bundle found.")
    else:
        print("WARNING — surface bundle not found yet; Stage 42 will stop unless resolved.")
















def stage42_spins():
    print("=" * 80)
    print("STAGE 42 — 5,000 VÁŠA CORTICAL ROTATIONS")
    print("=" * 80)

    manifest = json.loads((BM / "01_brainmap_source_manifest.json").read_text())
    bundle = manifest.get("surface_bundle")
    if not bundle:
        raise RuntimeError(
            "No Schaefer100 surface parcellation/sphere bundle was found. "
            "Stage 41 did not invent spherical coordinates; spatial-null inference "
            "is intentionally blocked."
        )

    atlas = pd.read_csv(INPUTS / "atlas116_lookup.tsv", sep="\t")
    left, right = cortical_rows_by_hemi(atlas)

    ls = Path(bundle["lh_sphere"])
    rs = Path(bundle["rh_sphere"])
    lp = Path(bundle["lh_parcellation"])
    rp = Path(bundle["rh_parcellation"])

    lxyz = load_sphere(ls)
    rxyz = load_sphere(rs)
    llab, lnames = load_parcellation(lp)
    rlab, rnames = load_parcellation(rp)

    lc, lqc = parcel_centroids(lxyz, llab, lnames, left, "L")
    rc, rqc = parcel_centroids(rxyz, rlab, rnames, right, "R")

    coords_df = pd.DataFrame(lqc + rqc).sort_values("roi").reset_index(drop=True)
    coords_df.to_csv(SPINS_DIR / "42_cortical_centroids.tsv", sep="\t", index=False)

    coords = coords_df[["x", "y", "z"]].to_numpy(float)
    hemiid = np.array([0 if x == "L" else 1 for x in coords_df["hemisphere"]], dtype=np.int8)

    if len(coords) != 100 or (hemiid == 0).sum() != 50 or (hemiid == 1).sum() != 50:
        raise RuntimeError("Cortical centroid contract failed.")

    spins = vasa_spins(coords, hemiid, N_PERM, SEED)

    # Hard permutation checks.
    target = np.arange(100)
    for k in range(spins.shape[1]):
        if not np.array_equal(np.sort(spins[:, k]), target):
            raise RuntimeError(f"Spin {k} is not a perfect 100-parcel permutation.")
        if (spins[:50, k] >= 50).any() or (spins[50:, k] < 50).any():
            raise RuntimeError(f"Spin {k} crosses hemispheres.")

    spin_path = SPINS_DIR / "42_vasa_spins_100x5000.npy"
    np.save(spin_path, spins)

    meta = {
        "status": "PASS_VASA_SPINS",
        "method": "Vasa iterative reassignment",
        "implementation": "local reproduction of neuromaps/nulls/spins.py algorithm",
        "n_parcels": 100,
        "n_left": 50,
        "n_right": 50,
        "n_perm": N_PERM,
        "seed": SEED,
        "unique_permutations": int(len({spins[:, k].tobytes() for k in range(N_PERM)})),
        "spins_sha256": sha256(spin_path),
        "centroids_sha256": sha256(SPINS_DIR / "42_cortical_centroids.tsv"),
        "surface_bundle": bundle,
    }
    write_json(SPINS_DIR / "42_vasa_spins_report.json", meta)
    (BM / "PASS_42_VASA_SPINS").write_text("PASS_VASA_SPINS\n")
    print("PASS — 5,000 unique hemisphere-preserving Váša rotations frozen.")





# HILL2010_PARTIAL_SPIN_WRAPPER


def disease_maps():
    node = pd.read_csv(PRIMARY / "04_primary_group_stats_node_metrics.csv")
    node["roi"] = pd.to_numeric(node["roi"], errors="raise").astype(int)
    out = []

    for (ses, metric), g in node.groupby(["session", "metric"], sort=True):
        g = g.sort_values("roi")
        if g["roi"].tolist() != list(range(1, 117)):
            raise RuntimeError(f"Node map {ses}/{metric} is not exact ROI 1..116")
        out.append({
            "source_type": "multiplex_node",
            "session": str(ses),
            "metric": str(metric),
            "density": np.nan,
            "values": g["beta_C9"].to_numpy(float),
        })

    vul = pd.read_csv(PRIMARY / "06_vulnerability_group_stats.csv")
    vul["roi"] = pd.to_numeric(vul["roi"], errors="raise").astype(int)
    vul["density_num"] = pd.to_numeric(vul["density"], errors="coerce")
    vul = vul[np.isclose(vul["density_num"], 0.20, equal_nan=False)].copy()

    for (ses, metric), g in vul.groupby(["session", "metric"], sort=True):
        g = g.sort_values("roi")
        if g["roi"].tolist() != list(range(1, 117)):
            raise RuntimeError(f"Vulnerability map {ses}/{metric} is not exact ROI 1..116")
        out.append({
            "source_type": "vulnerability",
            "session": str(ses),
            "metric": str(metric),
            "density": 0.20,
            "values": g["beta_C9"].to_numpy(float),
        })
    return out


def stage43_inference():
    print("=" * 80)
    print("STAGE 43 — BRAINMAPS SPATIAL-NULL INFERENCE")
    print("=" * 80)

    atlas = pd.read_csv(INPUTS / "atlas116_lookup.tsv", sep="\t")
    atlas["roi"] = pd.to_numeric(atlas["roi"], errors="raise").astype(int)
    norm = pd.read_csv(INPUTS / "normative_features_116x38.tsv", sep="\t")
    norm["roi"] = pd.to_numeric(norm["roi"], errors="raise").astype(int)

    features = [c for c in norm.columns if c != "roi"]
    if len(features) != 38:
        raise RuntimeError(f"Expected 38 BrainMaps, got {len(features)}")

    left, right = cortical_rows_by_hemi(atlas)
    cortex_rois = pd.concat([left, right]).sort_values("roi")["roi"].astype(int).tolist()
    sub_rois = [r for r in range(1, 117) if r not in set(cortex_rois)]
    if len(cortex_rois) != 100 or len(sub_rois) != 16:
        raise RuntimeError("Atlas cortex/subcortex split is not 100/16.")

    spins = np.load(SPINS_DIR / "42_vasa_spins_100x5000.npy")
    if spins.shape != (100, N_PERM):
        raise RuntimeError(f"Unexpected spin shape {spins.shape}")

    nmat = norm.set_index("roi")
    rows = []
    subrows = []

    for dm in disease_maps():
        vals = pd.Series(dm["values"], index=np.arange(1, 117))
        family = f"{dm['source_type']}|{dm['session']}|{dm['metric']}"
        if np.isfinite(dm["density"]):
            family += f"|density={dm['density']:.2f}"

        xctx = vals.loc[cortex_rois].to_numpy(float)
        xsub = vals.loc[sub_rois].to_numpy(float)

        for feature in features:
            yctx = pd.to_numeric(nmat.loc[cortex_rois, feature], errors="coerce").to_numpy(float)
            ysub = pd.to_numeric(nmat.loc[sub_rois, feature], errors="coerce").to_numpy(float)

            base = {
                "family_id": family,
                "source_type": dm["source_type"],
                "session": dm["session"],
                "metric": dm["metric"],
                "density": dm["density"],
                "feature": feature,
                "n_cortex": int(np.isfinite(xctx * yctx).sum()),
            }

            res = vector_corr_with_spins(xctx, yctx, spins)
            if res is None:
                rows.append({
                    **base,
                    "rho_spearman": np.nan,
                    "p_vasa_spearman": np.nan,
                    "null_mean_spearman": np.nan,
                    "null_sd_spearman": np.nan,
                    "z_vasa_spearman": np.nan,
                    "r_pearson": np.nan,
                    "p_vasa_pearson": np.nan,
                    "null_mean_pearson": np.nan,
                    "null_sd_pearson": np.nan,
                    "z_vasa_pearson": np.nan,
                    "spatial_null_status": "NOT_RUN_NONFINITE_CORTEX",
                })
            else:
                rows.append({
                    **base,
                    **res,
                    "spatial_null_status": "PASS_VASA",
                })

            ok = np.isfinite(xsub) & np.isfinite(ysub)
            if ok.sum() >= 8:
                sr = spearmanr(xsub[ok], ysub[ok])
                pr = pearsonr(xsub[ok], ysub[ok])
                subrows.append({
                    "family_id": family,
                    "source_type": dm["source_type"],
                    "session": dm["session"],
                    "metric": dm["metric"],
                    "density": dm["density"],
                    "feature": feature,
                    "n_subcortex": int(ok.sum()),
                    "rho_spearman": float(sr.statistic),
                    "p_naive_spearman": float(sr.pvalue),
                    "r_pearson": float(pr.statistic),
                    "p_naive_pearson": float(pr.pvalue),
                    "inference": "DESCRIPTIVE_ONLY_NO_SPHERICAL_SPIN",
                })
            else:
                subrows.append({
                    "family_id": family,
                    "source_type": dm["source_type"],
                    "session": dm["session"],
                    "metric": dm["metric"],
                    "density": dm["density"],
                    "feature": feature,
                    "n_subcortex": int(ok.sum()),
                    "rho_spearman": np.nan,
                    "p_naive_spearman": np.nan,
                    "r_pearson": np.nan,
                    "p_naive_pearson": np.nan,
                    "inference": "INSUFFICIENT_SUBCORTICAL_SUPPORT",
                })

    res = pd.DataFrame(rows)
    res["q_vasa_spearman"] = np.nan
    res["q_vasa_pearson"] = np.nan

    for fam, idx in res.groupby("family_id", sort=False).groups.items():
        idx = list(idx)
        res.loc[idx, "q_vasa_spearman"] = bh(res.loc[idx, "p_vasa_spearman"])
        res.loc[idx, "q_vasa_pearson"] = bh(res.loc[idx, "p_vasa_pearson"])

    res["fdr_primary"] = res["q_vasa_spearman"] < 0.05
    res["fdr_pearson_sensitivity"] = res["q_vasa_pearson"] < 0.05

    res.to_csv(RESULTS / "43_brainmaps_cortical_vasa_results.csv", index=False)
    sig = res[res["fdr_primary"]].sort_values(
        ["q_vasa_spearman", "p_vasa_spearman"]
    )
    sig.to_csv(RESULTS / "43_brainmaps_cortical_vasa_significant.csv", index=False)

    sub = pd.DataFrame(subrows)
    sub.to_csv(RESULTS / "43_brainmaps_subcortex_descriptive.csv", index=False)

    family_summary = (
        res.groupby(["family_id", "source_type", "session", "metric"], dropna=False)
        .agg(
            n_features=("feature", "size"),
            n_spatial_tested=("p_vasa_spearman", lambda x: int(np.isfinite(x).sum())),
            n_fdr_significant=("fdr_primary", "sum"),
            n_pearson_fdr=("fdr_pearson_sensitivity", "sum"),
        )
        .reset_index()
    )
    family_summary.to_csv(RESULTS / "43_brainmaps_family_summary.csv", index=False)

    report = {
        "status": "PASS_BRAINMAP_INFERENCE",
        "n_normative_maps": 38,
        "n_disease_map_families": int(res["family_id"].nunique()),
        "n_cortical_tests": int(len(res)),
        "n_cortical_spatial_tests": int(np.isfinite(res["p_vasa_spearman"]).sum()),
        "n_primary_spin_fdr_significant": int(res["fdr_primary"].sum()),
        "n_pearson_spin_fdr_significant": int(res["fdr_pearson_sensitivity"].sum()),
        "n_subcortical_descriptive_tests": int(len(sub)),
        "primary_statistic": "Spearman rho",
        "primary_null": "5000 Vasa rotations",
        "primary_fdr_family": "38 normative maps within each disease-map family",
        "pearson_role": "sensitivity",
        "subcortex_role": "descriptive only; no spherical spins",
    }
    write_json(RESULTS / "43_brainmaps_inference_report.json", report)

    # Manuscript-ready auto-summary.
    lines = [
        "BrainMaps spatial-null results",
        "================================",
        f"Primary cortical tests used Spearman correlations with {N_PERM} "
        f"Váša rotations (seed {SEED}) and BH-FDR across 38 normative maps "
        "within each disease-map family.",
        f"{int(res['fdr_primary'].sum())} cortical map correspondences survived "
        "spin-based FDR correction.",
    ]
    if len(sig):
        lines.append("")
        lines.append("Top spin-FDR associations:")
        for _, r in sig.head(20).iterrows():
            lines.append(
                f"- {r['source_type']} | {r['session']} | {r['metric']} | "
                f"{r['feature']}: rho={r['rho_spearman']:.3f}, "
                f"p_spin={r['p_vasa_spearman']:.4g}, "
                f"q_spin={r['q_vasa_spearman']:.4g}"
            )
    else:
        lines.append("No cortical BrainMap correspondence survived spin-based FDR.")
    lines.append("")
    lines.append(
        "Tian-16 subcortical correlations are reported descriptively and were not "
        "subjected to spherical rotation inference."
    )
    (RESULTS / "43_MANUSCRIPT_BRAINMAPS_RESULTS.txt").write_text("\n".join(lines) + "\n")

    (BM / "PASS_43_BRAINMAP_INFERENCE").write_text("PASS_BRAINMAP_INFERENCE\n")
    print(json.dumps(report, indent=2))
    if len(sig):
        print(sig[[
            "source_type", "session", "metric", "feature",
            "rho_spearman", "p_vasa_spearman", "q_vasa_spearman"
        ]].head(30).to_string(index=False))


def copy_if(src: Path, dst: Path):
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def stage44_freeze():
    print("=" * 80)
    print("STAGE 44 — FINAL MULTIPLEX SCIENCE PACKAGE + IMMUTABLE FREEZE")
    print("=" * 80)

    required = [
        PHENO / "PASS_09_PHENOTYPE_ASSOCIATIONS",
        BM / "PASS_41_BRAINMAP_SOURCE",
        BM / "PASS_42_VASA_SPINS",
        BM / "PASS_43_BRAINMAP_INFERENCE",
    ]
    for p in required:
        if not p.is_file():
            raise RuntimeError(f"Missing required PASS marker: {p}")

    if PAPER.exists():
        shutil.rmtree(PAPER)
    (PAPER / "phenotype").mkdir(parents=True)
    (PAPER / "brainmaps").mkdir(parents=True)
    (PAPER / "sensitivity").mkdir(parents=True)

    for name in [
        "00_phenotype_variables.tsv",
        "01_subject_session_join_audit.csv",
        "02_phenotype_models.csv",
        "03_phenotype_support.csv",
        "04_fdr_significant_associations.csv",
        "05_phenotype_regional_gradients.csv",
        "06_phenotype_report.json",
    ]:
        copy_if(PHENO / name, PAPER / "phenotype" / name)

    for p in [
        BM / "01_brainmap_source_manifest.json",
        INPUTS / "atlas116_lookup.tsv",
        INPUTS / "normative_features_116x38.tsv",
        SPINS_DIR / "42_cortical_centroids.tsv",
        SPINS_DIR / "42_vasa_spins_100x5000.npy",
        SPINS_DIR / "42_vasa_spins_report.json",
        RESULTS / "43_brainmaps_cortical_vasa_results.csv",
        RESULTS / "43_brainmaps_cortical_vasa_significant.csv",
        RESULTS / "43_brainmaps_subcortex_descriptive.csv",
        RESULTS / "43_brainmaps_family_summary.csv",
        RESULTS / "43_brainmaps_inference_report.json",
        RESULTS / "43_MANUSCRIPT_BRAINMAPS_RESULTS.txt",
    ]:
        copy_if(p, PAPER / "brainmaps" / p.name)

    sens = BASE / "derivatives/multiplex/sensitivity/manuscript_sensitivity_package"
    if sens.is_dir():
        for p in sens.iterdir():
            if p.is_file():
                shutil.copy2(p, PAPER / "sensitivity" / p.name)

    phrep = json.loads((PHENO / "06_phenotype_report.json").read_text())
    bmrep = json.loads((RESULTS / "43_brainmaps_inference_report.json").read_text())

    methods = f"""Final phenotype and BrainMaps analyses

Phenotype associations
----------------------
Within each imaging session, regional multiplex metrics were modeled as a function
of the standardized phenotype while adjusting for C9 status, standardized age,
and sex. Benjamini-Hochberg FDR correction was applied across 116 regions
separately within each session × phenotype × multiplex-metric family.

BrainMaps annotation
--------------------
Cortical biological annotation was performed on the 100 Schaefer cortical
parcels. For each independently estimated C9 disease-effect or vulnerability map,
Spearman correlations with each of 38 normative BrainMaps were tested against
{N_PERM} hemisphere-preserving Váša spherical rotations (seed {SEED}). The same
frozen rotation matrix was reused for every comparison. Two-sided empirical
p-values were calculated as (1 + number of |rho_null| >= |rho_observed|) /
({N_PERM} + 1), and Benjamini-Hochberg FDR correction was applied across the
38 normative maps within each disease-map family. Pearson correlations evaluated
with the same rotations were retained as a sensitivity analysis. The 16 Tian
subcortical parcels were analyzed separately and descriptively because spherical
rotation nulls are not valid for subcortical anatomy.
"""
    (PAPER / "MANUSCRIPT_METHODS_FINAL_SCIENCE.txt").write_text(methods)

    report = {
        "status": "PASS_FINAL_MULTIPLEX_SCIENCE_FREEZE",
        "phenotype_status": phrep["status"],
        "phenotype_model_rows": phrep["n_model_rows"],
        "phenotype_finite_models": phrep["n_finite_models"],
        "phenotype_fdr_significant": phrep["n_fdr_significant"],
        "brainmaps_status": bmrep["status"],
        "brainmaps_normative_maps": bmrep["n_normative_maps"],
        "brainmaps_disease_map_families": bmrep["n_disease_map_families"],
        "brainmaps_primary_spin_fdr_significant": bmrep["n_primary_spin_fdr_significant"],
        "vasa_permutations": N_PERM,
        "vasa_seed": SEED,
        "paper_ready": str(PAPER),
    }
    write_json(FINAL / "44_final_multiplex_science_report.json", report)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    snap = BASE / f"code/multiplex/run_snapshots/{stamp}_FINAL_MULTIPLEX_SCIENCE"
    snap.mkdir(parents=True, exist_ok=False)

    for p in [
        CODE / "41_44_final_brainmaps.py",
        CODE / "41_44_final_brainmaps.slurm",
        CODE / "45_launch_final_brainmaps.sh",
    ]:
        copy_if(p, snap / p.name)

    input_files = [
        PRIMARY / "03_node_metrics_long.csv",
        PRIMARY / "04_primary_group_stats_node_metrics.csv",
        PRIMARY / "06_vulnerability_group_stats.csv",
        PHENO / "06_phenotype_report.json",
        INPUTS / "atlas116_lookup.tsv",
        INPUTS / "normative_features_116x38.tsv",
        SPINS_DIR / "42_vasa_spins_100x5000.npy",
    ]
    hashrows = []
    for p in input_files:
        if p.is_file():
            hashrows.append({
                "kind": "input",
                "path": str(p),
                "sha256": sha256(p),
                "size_bytes": p.stat().st_size,
            })

    for p in sorted(PAPER.rglob("*")):
        if p.is_file():
            hashrows.append({
                "kind": "paper_ready",
                "path": str(p),
                "sha256": sha256(p),
                "size_bytes": p.stat().st_size,
            })

    hashes = pd.DataFrame(hashrows)
    hashes.to_csv(snap / "SHA256_FINAL_MULTIPLEX_SCIENCE.csv", index=False)
    shutil.copy2(
        snap / "SHA256_FINAL_MULTIPLEX_SCIENCE.csv",
        PAPER / "SHA256_FINAL_MULTIPLEX_SCIENCE.csv",
    )

    report["snapshot"] = str(snap)
    report["snapshot_hashes"] = str(snap / "SHA256_FINAL_MULTIPLEX_SCIENCE.csv")
    write_json(FINAL / "44_final_multiplex_science_report.json", report)
    (FINAL / "PASS_FINAL_MULTIPLEX_SCIENCE_FREEZE").write_text(
        "PASS_FINAL_MULTIPLEX_SCIENCE_FREEZE\n"
    )

    print(json.dumps(report, indent=2))
    print("PASS_FINAL_MULTIPLEX_SCIENCE_FREEZE")


def main():
    if not (PHENO / "PASS_09_PHENOTYPE_ASSOCIATIONS").is_file():
        raise RuntimeError("Step 9 phenotype associations are not complete.")

    if not (BM / "PASS_41_BRAINMAP_SOURCE").is_file():
        stage41_prepare()
    else:
        print("SKIP Stage 41 — PASS marker already present.")

    if not (BM / "PASS_42_VASA_SPINS").is_file():
        stage42_spins()
    else:
        print("SKIP Stage 42 — PASS marker already present.")

    if not (BM / "PASS_43_BRAINMAP_INFERENCE").is_file():
        stage43_inference()
    else:
        print("SKIP Stage 43 — PASS marker already present.")

    if not (FINAL / "PASS_FINAL_MULTIPLEX_SCIENCE_FREEZE").is_file():
        stage44_freeze()
    else:
        print("SKIP Stage 44 — final freeze already present.")
        print((FINAL / "PASS_FINAL_MULTIPLEX_SCIENCE_FREEZE").read_text().strip())


if __name__ == "__main__":
    main()

