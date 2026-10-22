from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from .atlas import load_lookup
from .config import stage_dir
from .io_utils import save_json, save_matrix


# =====================================================================
# INVENTORY / CURATION
# =====================================================================

def _classify(text: str, cfg: dict) -> list[str]:
    text = str(text).lower()
    domains = []

    for domain, spec in cfg["neuromaps"].get("core_domains", {}).items():
        pats = spec.get("include_regex", [])

        if any(re.search(p, text, flags=re.I) for p in pats):
            domains.append(domain)

    return domains


def _curated_map(cfg: dict):
    rows = cfg["neuromaps"].get("curated_features", [])

    out = {}

    for row in rows:
        key = (str(row["source"]), str(row["desc"]))

        if key in out:
            raise ValueError(
                f"Duplicate curated source+desc entry: {key}"
            )

        out[key] = str(row["domain"])

    return out


def inventory_neuromaps(cfg: dict) -> pd.DataFrame:

    try:
        from neuromaps.datasets import (
            available_annotations,
            describe_annotations,
        )
    except ImportError as e:
        raise RuntimeError(
            "neuromaps is required for stage 02"
        ) from e

    out = stage_dir(cfg, "02_neuromaps_inventory")

    ann = available_annotations(return_restricted=False)

    if not ann:
        raise RuntimeError(
            "neuromaps returned no available annotations"
        )

    desc = describe_annotations(
        ann,
        format="dataframe",
    )

    desc = desc.rename(
        columns={
            "annot.key": "annotation",
            "full_desc": "description",
            "demographics.N": "N",
            "demographics.age": "age",
        }
    )

    desc["source"] = desc["annotation"].map(
        lambda x: x[0]
    )

    desc["desc"] = desc["annotation"].map(
        lambda x: x[1]
    )

    desc["space"] = desc["annotation"].map(
        lambda x: x[2]
    )

    desc["denres"] = desc["annotation"].map(
        lambda x: x[3]
    )

    desc["annotation_key"] = desc["annotation"].map(
        lambda x: "|".join(map(str, x))
    )

    selection = cfg["neuromaps"].get(
        "selection",
        "curated",
    )

    if selection == "curated":

        curated = _curated_map(cfg)

        available_pairs = set(
            zip(
                desc["source"].astype(str),
                desc["desc"].astype(str),
            )
        )

        missing = [
            key
            for key in curated
            if key not in available_pairs
        ]

        if missing:
            raise RuntimeError(
                "Configured curated neuromaps features "
                "are not available:\n"
                + "\n".join(
                    f"  {s}|{d}"
                    for s, d in missing
                )
            )

        desc["keep_core"] = [
            (str(s), str(d)) in curated
            for s, d in zip(
                desc["source"],
                desc["desc"],
            )
        ]

        desc["domains"] = [
            curated.get(
                (str(s), str(d)),
                "",
            )
            for s, d in zip(
                desc["source"],
                desc["desc"],
            )
        ]

    else:

        desc["domains"] = desc.apply(
            lambda r: ";".join(
                _classify(
                    f"{r['desc']} "
                    f"{r['description']}",
                    cfg,
                )
            ),
            axis=1,
        )

        desc["keep_core"] = (
            desc["domains"]
            .astype(str)
            .str.len()
            > 0
        )

    desc.drop(
        columns=["annotation"]
    ).to_csv(
        out / "neuromaps_inventory.tsv",
        sep="\t",
        index=False,
    )

    core = desc[
        desc["keep_core"]
    ].copy()

    core.drop(
        columns=["annotation"]
    ).to_csv(
        out / "neuromaps_core_candidates.tsv",
        sep="\t",
        index=False,
    )

    unique_features = (
        core[
            [
                "source",
                "desc",
                "domains",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "domains",
                "source",
                "desc",
            ]
        )
    )

    unique_features.to_csv(
        out / "neuromaps_curated_features.tsv",
        sep="\t",
        index=False,
    )

    save_json(
        {
            "selection": selection,
            "n_available_annotations": len(desc),
            "n_selected_representations": len(core),
            "n_selected_features": len(
                unique_features
            ),
        },
        out / "inventory_summary.json",
    )

    return desc


# =====================================================================
# FETCH / REPRESENTATION SELECTION
# =====================================================================


def _fetch_single(
    row: pd.Series,
    data_dir: str,
):
    import time

    from neuromaps.datasets import (
        fetch_annotation,
    )

    kwargs = {
        "source": row.source,
        "desc": row.desc,
        "space": row.space,
        "data_dir": data_dir,
        "return_single": True,
        "verbose": 0,
    }

    if str(row.space) == "MNI152":
        kwargs["res"] = row.denres
    else:
        kwargs["den"] = row.denres

    last = None

    # OSF occasionally returns transient 403 / proxy failures.
    for attempt, delay in enumerate([0, 3, 8, 15], 1):

        if delay:
            time.sleep(delay)

        try:
            data = fetch_annotation(**kwargs)

            if isinstance(data, list):
                data = tuple(data)

            return data

        except Exception as e:
            last = e

            print(
                f"[neuromaps retry {attempt}/4] "
                f"{row.source}/{row.desc}/"
                f"{row.space}/{row.denres}: "
                f"{type(e).__name__}: {e}"
            )

    raise last

def _resolution_number(x):

    x = str(x).lower()

    m = re.search(
        r"([0-9.]+)",
        x,
    )

    if not m:
        return 999999.0

    return float(m.group(1))


def _best_volume(group):

    g = group[
        group["space"]
        .astype(str)
        .eq("MNI152")
    ].copy()

    if g.empty:
        return None

    # Smaller isotropic voxel size preferred.
    g["_rank"] = g["denres"].map(
        _resolution_number
    )

    return (
        g.sort_values("_rank")
        .iloc[0]
    )



def _surface_rank(row):

    space = str(row.space)
    den = str(row.denres)

    priority = {
        ("fsLR", "32k"): 0,
        ("fsaverage", "10k"): 1,
        ("fsaverage", "41k"): 2,
        ("fsaverage", "164k"): 3,
        ("fsLR", "164k"): 4,
        ("civet", "41k"): 5,
    }

    return priority.get(
        (space, den),
        100,
    )


def _best_surface(group):

    g = group[
        ~group["space"]
        .astype(str)
        .eq("MNI152")
    ].copy()

    g = g[
        g["space"]
        .astype(str)
        .isin(
            [
                "fsLR",
                "fsaverage",
                "civet",
            ]
        )
    ]

    if g.empty:
        return None

    g["_rank"] = g.apply(
        _surface_rank,
        axis=1,
    )

    return (
        g.sort_values(
            [
                "_rank",
                "space",
                "denres",
            ]
        )
        .iloc[0]
    )

def _parcellate_volume(
    data,
    cfg: dict,
) -> np.ndarray:

    from neuromaps.parcellate import (
        Parcellater,
    )

    parc = Parcellater(
        cfg["atlas"]["labels_nifti"],
        "MNI152",
        resampling_target="parcellation",
    )

    vals = parc.fit_transform(
        data,
        "MNI152",
        ignore_background_data=True,
    )

    return (
        np.asarray(vals)
        .squeeze()
        .astype(float)
    )


def _get_schaefer_surface(
    space: str,
    denres: str,
):

    from netneurotools import (
        datasets as nntdata,
    )

    if space == "fsLR":

        from neuromaps.images import (
            dlabel_to_gifti,
        )

        atlas = nntdata.fetch_schaefer2018(
            "fslr32k",
            verbose=0,
        )

        return (
            dlabel_to_gifti(
                atlas[
                    "100Parcels17Networks"
                ]
            ),
            "fsLR",
        )

    if space == "fsaverage":

        from neuromaps.images import (
            annot_to_gifti,
        )

        version_by_density = {
            "10k": "fsaverage5",
            "41k": "fsaverage6",
            "164k": "fsaverage",
        }

        if denres not in version_by_density:
            return None, None

        atlas = nntdata.fetch_schaefer2018(
            version_by_density[denres],
            verbose=0,
        )

        annot = atlas[
            "100Parcels17Networks"
        ]

        return (
            annot_to_gifti(
                tuple(annot)
            ),
            "fsaverage",
        )

    return None, None



def _surface_to_supported(
    data,
    space: str,
    denres: str,
):

    parc, parc_space = (
        _get_schaefer_surface(
            space,
            denres,
        )
    )

    # Already represented in a directly compatible space.
    if parc is not None:
        return (
            data,
            parc,
            parc_space,
            "native",
        )

    from netneurotools import datasets as nntdata
    from neuromaps.images import dlabel_to_gifti

    atlas = nntdata.fetch_schaefer2018(
        "fslr32k",
        verbose=0,
    )

    parc = dlabel_to_gifti(
        atlas["100Parcels17Networks"]
    )

    if space == "fsLR":

        from neuromaps.transforms import (
            fslr_to_fslr,
        )

        surf = fslr_to_fslr(
            data,
            target_density="32k",
        )

        return (
            surf,
            parc,
            "fsLR",
            f"{space}-{denres}->fsLR-32k",
        )

    if space == "civet":

        from neuromaps.transforms import (
            civet_to_fslr,
        )

        surf = civet_to_fslr(
            data,
            target_density="32k",
        )

        return (
            surf,
            parc,
            "fsLR",
            f"{space}-{denres}->fsLR-32k",
        )

    raise ValueError(
        "Unsupported surface representation "
        f"{space} {denres}"
    )

def _parcellate_surface_cortex(
    data,
    space: str,
    denres: str,
) -> tuple[np.ndarray, str]:

    from neuromaps.parcellate import (
        Parcellater,
    )

    surf, parc, target_space, transform = (
        _surface_to_supported(
            data,
            space,
            denres,
        )
    )

    # Native representations have identical topology.
    # Transformed fsLR data are explicitly brought to 32k.
    p = Parcellater(
        parc,
        target_space,
        resampling_target=None,
    )

    vals = p.fit_transform(
        surf,
        target_space,
        ignore_background_data=True,
    )

    vals = (
        np.asarray(vals)
        .squeeze()
        .astype(float)
    )

    if vals.size != 100:
        raise ValueError(
            "Expected 100 Schaefer cortical "
            f"parcels, got {vals.size}"
        )

    return vals, transform


# =====================================================================
# STAGE 03
# =====================================================================

def fetch_and_parcellate_neuromaps(
    cfg: dict,
) -> pd.DataFrame:

    inv_path = (
        stage_dir(
            cfg,
            "02_neuromaps_inventory",
        )
        / "neuromaps_inventory.tsv"
    )

    if not inv_path.exists():
        inventory_neuromaps(cfg)

    inv = pd.read_csv(
        inv_path,
        sep="\t",
    )

    selected = inv[
        inv["keep_core"].astype(bool)
    ].copy()

    lookup = load_lookup(cfg)

    out = stage_dir(
        cfg,
        "03_neuromaps_parcellated",
    )

    values = pd.DataFrame(
        {
            "node_index":
                lookup["node_index"]
                .astype(int),
            "label":
                lookup["label"]
                .astype(str),
        }
    )

    data_dir = cfg["neuromaps"]["data_dir"]

    Path(data_dir).mkdir(
        parents=True,
        exist_ok=True,
    )

    n_ctx = int(
        cfg["atlas"]["n_cortical"]
    )

    n_nodes = int(
        cfg["atlas"]["n_nodes"]
    )

    audit = []

    grouped = selected.groupby(
        [
            "source",
            "desc",
        ],
        sort=True,
    )

    for (source, desc), group in grouped:

        key = (
            f"{source}__{desc}"
            .replace("/", "-")
        )

        domain_values = (
            group["domains"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        domains = ";".join(
            sorted(
                set(
                    ";".join(domain_values)
                    .split(";")
                )
                - {""}
            )
        )

        rec = {
            "feature": key,
            "source": source,
            "desc": desc,
            "domains": domains,
            "status": "failed",
            "coverage": "",
            "cortical_representation": "",
            "subcortical_representation": "",
            "transform": "",
            "reason": "",
        }

        try:

            surf_row = _best_surface(group)
            vol_row = _best_volume(group)

            arr = np.full(
                n_nodes,
                np.nan,
                dtype=float,
            )

            # ------------------------------------------------------
            # Cortical component: prefer native surface annotation.
            # ------------------------------------------------------

            if surf_row is not None:

                surf_data = _fetch_single(
                    surf_row,
                    data_dir,
                )

                ctx, transform = (
                    _parcellate_surface_cortex(
                        surf_data,
                        str(surf_row.space),
                        str(surf_row.denres),
                    )
                )

                arr[:n_ctx] = ctx

                rec[
                    "cortical_representation"
                ] = (
                    f"{surf_row.space}-"
                    f"{surf_row.denres}"
                )

                rec["transform"] = transform

            # ------------------------------------------------------
            # Volumetric component.
            # ------------------------------------------------------

            vol = None

            if vol_row is not None:

                try:

                    vol_data = _fetch_single(
                        vol_row,
                        data_dir,
                    )

                    vol = _parcellate_volume(
                        vol_data,
                        cfg,
                    )

                    if vol.size != n_nodes:
                        raise ValueError(
                            "MNI parcellation returned "
                            f"{vol.size}, "
                            f"expected {n_nodes}"
                        )

                    rec[
                        "subcortical_representation"
                    ] = (
                        f"{vol_row.space}-"
                        f"{vol_row.denres}"
                    )

                except Exception as e:

                    rec["volume_note"] = (
                        f"{type(e).__name__}: {e}"
                    )

                    vol = None

                    # If there is no valid cortical representation,
                    # the feature really has failed.
                    if surf_row is None:
                        raise

            # ------------------------------------------------------
            # Hybrid policy
            # ------------------------------------------------------

            if (
                surf_row is not None
                and vol is not None
            ):

                # Surface data are used for cortex.
                # MNI is used only for Tian subcortex.
                arr[n_ctx:] = vol[n_ctx:]

                rec["coverage"] = "hybrid"

            elif surf_row is not None:

                rec["coverage"] = "cortex-only"

            elif vol is not None:

                arr[:] = vol

                rec["coverage"] = (
                    "cortex+subcortex"
                )

                rec[
                    "cortical_representation"
                ] = (
                    f"{vol_row.space}-"
                    f"{vol_row.denres}"
                )

            else:

                raise ValueError(
                    "No supported representation"
                )

            valid_ctx = float(
                np.mean(
                    np.isfinite(
                        arr[:n_ctx]
                    )
                )
            )

            valid_sub = float(
                np.mean(
                    np.isfinite(
                        arr[n_ctx:]
                    )
                )
            )

            valid_all = float(
                np.mean(
                    np.isfinite(arr)
                )
            )

            min_ctx = float(
                cfg["neuromaps"].get(
                    "min_valid_cortical_fraction",
                    0.95,
                )
            )

            if valid_ctx < min_ctx:
                raise ValueError(
                    "cortical coverage "
                    f"{valid_ctx:.3f} "
                    f"below {min_ctx:.3f}"
                )

            values[key] = arr

            rec.update(
                {
                    "status": "ok",
                    "valid_cortex_fraction":
                        valid_ctx,
                    "valid_subcortex_fraction":
                        valid_sub,
                    "valid_total_fraction":
                        valid_all,
                }
            )

        except Exception as e:

            rec["reason"] = (
                f"{type(e).__name__}: {e}"
            )

        audit.append(rec)

    values.to_csv(
        out / "normative_features_raw.tsv",
        sep="\t",
        index=False,
    )

    audit_df = pd.DataFrame(audit)

    audit_df.to_csv(
        out / "parcellation_audit.tsv",
        sep="\t",
        index=False,
    )

    # Never silently continue with a catastrophically incomplete panel.
    n_requested = selected[
        ["source", "desc"]
    ].drop_duplicates().shape[0]

    n_ok = int(
        audit_df["status"]
        .eq("ok")
        .sum()
    )

    if n_ok < max(
        10,
        int(
            np.ceil(
                0.70 * n_requested
            )
        ),
    ):
        raise RuntimeError(
            f"Only {n_ok}/{n_requested} curated "
            "normative features succeeded. "
            "Inspect parcellation_audit.tsv."
        )

    return values


# =====================================================================
# STAGE 04
# =====================================================================

def build_normative_features(
    cfg: dict,
) -> pd.DataFrame:

    src = (
        stage_dir(
            cfg,
            "03_neuromaps_parcellated",
        )
        / "normative_features_raw.tsv"
    )

    audit_path = (
        stage_dir(
            cfg,
            "03_neuromaps_parcellated",
        )
        / "parcellation_audit.tsv"
    )

    if not src.exists():
        fetch_and_parcellate_neuromaps(
            cfg
        )

    df = pd.read_csv(
        src,
        sep="\t",
    )

    audit = pd.read_csv(
        audit_path,
        sep="\t",
    )

    out = stage_dir(
        cfg,
        "04_normative_features",
    )

    idcols = [
        "node_index",
        "label",
    ]

    feature_cols = [
        c
        for c in df.columns
        if c not in idcols
    ]

    z = df[idcols].copy()

    qc = []

    for c in feature_cols:

        x = pd.to_numeric(
            df[c],
            errors="coerce",
        ).astype(float)

        finite = np.isfinite(x)

        if finite.sum() < 2:
            z[c] = np.nan

            qc.append(
                {
                    "feature": c,
                    "n_finite": int(
                        finite.sum()
                    ),
                    "mean": np.nan,
                    "sd": np.nan,
                }
            )

            continue

        mu = float(
            np.nanmean(x)
        )

        sd = float(
            np.nanstd(
                x,
                ddof=0,
            )
        )

        if (
            np.isfinite(sd)
            and sd > 0
        ):
            z[c] = (
                x - mu
            ) / sd
        else:
            z[c] = np.nan

        qc.append(
            {
                "feature": c,
                "n_finite": int(
                    finite.sum()
                ),
                "mean": mu,
                "sd": sd,
            }
        )

    z.to_csv(
        out / "normative_features_z.tsv",
        sep="\t",
        index=False,
    )

    manifest = audit[
        audit["status"].eq("ok")
    ].copy()

    manifest.to_csv(
        out / "feature_manifest.tsv",
        sep="\t",
        index=False,
    )

    pd.DataFrame(qc).to_csv(
        out / "feature_standardization_qc.tsv",
        sep="\t",
        index=False,
    )

    return z


# =====================================================================
# STAGE 05
# =====================================================================

def build_normative_layers(
    cfg: dict,
) -> dict[str, np.ndarray]:

    feat_path = (
        stage_dir(
            cfg,
            "04_normative_features",
        )
        / "normative_features_z.tsv"
    )

    manifest_path = (
        stage_dir(
            cfg,
            "04_normative_features",
        )
        / "feature_manifest.tsv"
    )

    if not feat_path.exists():
        build_normative_features(
            cfg
        )

    X = pd.read_csv(
        feat_path,
        sep="\t",
    )

    manifest = pd.read_csv(
        manifest_path,
        sep="\t",
    )

    labels = (
        X["label"]
        .astype(str)
        .tolist()
    )

    out = stage_dir(
        cfg,
        "05_normative_layers",
    )

    layers = {}
    summary = []

    domains = cfg[
        "normative_layers"
    ].get(
        "domains_to_network",
        [],
    )

    for domain in domains:

        feats = manifest[
            manifest["domains"]
            .fillna("")
            .str.split(";")
            .map(
                lambda xs:
                    domain in xs
            )
        ]["feature"].tolist()

        feats = [
            f
            for f in feats
            if f in X.columns
        ]

        minf = int(
            cfg[
                "normative_layers"
            ].get(
                "min_features_per_domain",
                2,
            )
        )

        if len(feats) < minf:

            summary.append(
                {
                    "domain": domain,
                    "status": "skipped",
                    "n_features": len(feats),
                    "reason":
                        f"< {minf} features",
                }
            )

            continue

        M = X[feats].to_numpy(float)

        n = M.shape[0]

        A = np.full(
            (n, n),
            np.nan,
            dtype=float,
        )

        for i in range(n):

            for j in range(i, n):

                mask = (
                    np.isfinite(M[i])
                    & np.isfinite(M[j])
                )

                if mask.sum() < 2:
                    val = np.nan

                elif (
                    np.nanstd(
                        M[i, mask]
                    ) == 0
                    or
                    np.nanstd(
                        M[j, mask]
                    ) == 0
                ):
                    val = np.nan

                else:
                    val = float(
                        np.corrcoef(
                            M[i, mask],
                            M[j, mask],
                        )[0, 1]
                    )

                A[i, j] = val
                A[j, i] = val

        if cfg[
            "normative_layers"
        ].get(
            "zero_diagonal",
            True,
        ):
            np.fill_diagonal(
                A,
                0.0,
            )

        save_matrix(
            A,
            labels,
            out /
            f"{domain}_similarity",
        )

        pd.DataFrame(
            {
                "feature": feats
            }
        ).to_csv(
            out /
            f"{domain}_features.tsv",
            sep="\t",
            index=False,
        )

        layers[domain] = A

        summary.append(
            {
                "domain": domain,
                "status": "ok",
                "n_features": len(feats),
                "finite_edge_fraction":
                    float(
                        np.mean(
                            np.isfinite(A)
                        )
                    ),
            }
        )

    pd.DataFrame(
        summary
    ).to_csv(
        out /
        "normative_layer_summary.tsv",
        sep="\t",
        index=False,
    )

    return layers
