BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$BASE/code/multiplex/1_monoplex_pipeline"
PY="$BASE/code/envs/prevdem/bin/python"

cat > "$CODE/05_canonicalize_aggregate_monoplex.py" <<'PY'
#!/usr/bin/env python3

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRE = BASE / "derivatives" / "preprocessed"

CONN = (
    BASE
    / "derivatives"
    / "connectomes"
    / "01_subject_session"
)

COHORT = (
    BASE
    / "derivatives"
    / "stats"
    / "cohort_tables"
    / "01_PREVDEMALS_crosssectional_subject_session_cohort.csv"
)

ATLASTSV = (
    BASE
    / "atlases"
    / "custom"
    / "atlas_schaefer100-17N_TianS1-16_merged"
    / "atlas_schaefer100-17N_TianS1-16_merged.tsv"
)

AGG = (
    BASE
    / "derivatives"
    / "monoplex"
    / "aggregated"
)

AGG.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# COHORT / ATLAS CONTRACT
# ======================================================================

cohort = pd.read_csv(
    COHORT,
    low_memory=False,
)

atlas = pd.read_csv(
    ATLASTSV,
    sep="\t",
)

if len(atlas) != 116:
    raise RuntimeError(
        f"Atlas has {len(atlas)} nodes; expected 116"
    )

if (
    atlas["roi"]
    .astype(int)
    .tolist()
    != list(range(1,117))
):
    raise RuntimeError(
        "Atlas ROI order is not 1..116"
    )

labels = atlas["label"].astype(str).tolist()

iu = np.triu_indices(
    116,
    k=1,
)

if len(iu[0]) != 6670:
    raise RuntimeError(
        "Expected exactly 6670 undirected edges"
    )


# ======================================================================
# EDGE LOOKUP
# ======================================================================

edge_lookup = pd.DataFrame({
    "edge_index":
        np.arange(1, 6671),

    "edge":
        [
            f"edge_{i+1:03d}_{j+1:03d}"
            for i, j
            in zip(iu[0], iu[1])
        ],

    "roi_i":
        iu[0] + 1,

    "roi_j":
        iu[1] + 1,

    "label_i":
        [labels[i] for i in iu[0]],

    "label_j":
        [labels[j] for j in iu[1]],
})

edge_lookup.to_csv(
    AGG / "00_edge_lookup.tsv",
    sep="\t",
    index=False,
)

atlas.to_csv(
    AGG / "00_node_lookup.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# HELPERS
# ======================================================================

def validate_matrix(
    A,
    name,
    allow_negative=True,
):

    A = np.asarray(
        A,
        dtype=float,
    )

    if A.shape != (116,116):
        raise RuntimeError(
            f"{name}: shape={A.shape}"
        )

    if not np.isfinite(A).all():
        raise RuntimeError(
            f"{name}: non-finite values"
        )

    if not np.allclose(
        A,
        A.T,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"{name}: asymmetric"
        )

    if not np.allclose(
        np.diag(A),
        0.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"{name}: non-zero diagonal"
        )

    if (
        not allow_negative
        and np.any(A < -1e-12)
    ):
        raise RuntimeError(
            f"{name}: unexpected negative values"
        )

    return A


def edge_record(
    meta,
    A,
):

    rec = dict(meta)

    vals = A[iu]

    for k, value in enumerate(
        vals,
        start=1,
    ):
        i = iu[0][k-1] + 1
        j = iu[1][k-1] + 1

        rec[
            f"edge_{i:03d}_{j:03d}"
        ] = float(value)

    return rec


def node_record(
    meta,
    values,
):

    x = np.asarray(
        values,
        dtype=float,
    )

    if x.shape != (116,):
        raise RuntimeError(
            f"Node vector shape={x.shape}"
        )

    if not np.isfinite(x).all():
        raise RuntimeError(
            "Non-finite node vector"
        )

    rec = dict(meta)

    for i, value in enumerate(
        x,
        start=1,
    ):
        rec[
            f"roi_{i:03d}"
        ] = float(value)

    return rec


def write_json(
    path,
    obj,
):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
        )
        + "\n"
    )


# ======================================================================
# AGGREGATE STORAGE
# ======================================================================

dwi_sift2 = []
dwi_log1p = []

fmri_r = []
fmri_z = []

smri_volume = []

pet_suvr = []
pet_huang = []
pet_multiverse = []

availability = []


# ======================================================================
# SUBJECT / SESSION LOOP
# ======================================================================

for _, row in cohort.iterrows():

    sub = str(
        row["bids_subject"]
    )

    ses = (
        "ses-"
        + str(
            row["imaging_session"]
        )
    )

    group = str(
        row["analysis_group"]
    )

    meta = {
        "subject": sub,
        "session": ses,
        "analysis_group": group,
    }

    root = (
        PRE
        / sub
        / ses
        / "monoplex"
    )

    dwi_dir = root / "dwi"
    fmri_dir = root / "fmri"
    smri_dir = root / "smri"
    pet_dir = root / "pet"

    dwi_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fmri_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ==============================================================
    # DWI + fMRI SOURCE NPZ
    # ==============================================================

    npz = (
        CONN
        / sub
        / ses
        / f"{sub}_{ses}_atlas116_scfc_connectomes.npz"
    )

    dwi_ok = False
    fmri_ok = False

    if npz.is_file():

        try:

            z = np.load(
                npz,
                allow_pickle=True,
            )

            # ------------------------------------------------------
            # DWI
            # ------------------------------------------------------

            if "sift2" in z:

                sift2 = validate_matrix(
                    z["sift2"],
                    f"{sub}/{ses}/sift2",
                    allow_negative=False,
                )

                if "primary_model" in z:

                    dwi_model = (
                        validate_matrix(
                            z["primary_model"],
                            f"{sub}/{ses}/primary_model",
                            allow_negative=False,
                        )
                    )

                    expected = np.log1p(
                        sift2
                    )

                    err = float(
                        np.max(
                            np.abs(
                                dwi_model
                                - expected
                            )
                        )
                    )

                    if err > 1e-10:
                        raise RuntimeError(
                            f"{sub}/{ses}: "
                            f"primary_model != log1p(sift2); "
                            f"max error={err}"
                        )

                else:

                    dwi_model = np.log1p(
                        sift2
                    )

                    err = 0.0

                np.save(
                    dwi_dir
                    / "adjacency_sift2.npy",
                    sift2,
                )

                np.save(
                    dwi_dir
                    / "adjacency_log1p_sift2.npy",
                    dwi_model,
                )

                write_json(
                    dwi_dir / "qc.json",
                    {
                        **meta,
                        "n_nodes": 116,
                        "n_edges": 6670,
                        "symmetric": True,
                        "zero_diagonal": True,
                        "primary_model":
                            "log1p(SIFT2)",
                        "primary_model_max_error":
                            err,
                        "status":
                            "PASS_DWI_MONOPLEX",
                    },
                )

                write_json(
                    dwi_dir
                    / "provenance.json",
                    {
                        **meta,
                        "source_npz":
                            str(npz),
                        "native_key":
                            "sift2",
                        "integration_source_key":
                            "primary_model",
                        "integration_transform":
                            "log1p(SIFT2)",
                    },
                )

                dwi_sift2.append(
                    edge_record(
                        meta,
                        sift2,
                    )
                )

                dwi_log1p.append(
                    edge_record(
                        meta,
                        dwi_model,
                    )
                )

                dwi_ok = True


            # ------------------------------------------------------
            # fMRI
            # ------------------------------------------------------

            if (
                "fc_r" in z
                and "fc_z" in z
            ):

                rmat = validate_matrix(
                    z["fc_r"],
                    f"{sub}/{ses}/fc_r",
                    allow_negative=True,
                )

                zmat = validate_matrix(
                    z["fc_z"],
                    f"{sub}/{ses}/fc_z",
                    allow_negative=True,
                )

                np.save(
                    fmri_dir
                    / "adjacency_r.npy",
                    rmat,
                )

                np.save(
                    fmri_dir
                    / "adjacency_z.npy",
                    zmat,
                )

                write_json(
                    fmri_dir / "qc.json",
                    {
                        **meta,
                        "n_nodes": 116,
                        "n_edges": 6670,
                        "signed": True,
                        "symmetric": True,
                        "zero_diagonal": True,
                        "native":
                            "Pearson r",
                        "statistical_matrix":
                            "Fisher z",
                        "status":
                            "PASS_FMRI_MONOPLEX",
                    },
                )

                write_json(
                    fmri_dir
                    / "provenance.json",
                    {
                        **meta,
                        "source_npz":
                            str(npz),
                        "pearson_key":
                            "fc_r",
                        "fisher_z_key":
                            "fc_z",
                    },
                )

                fmri_r.append(
                    edge_record(
                        meta,
                        rmat,
                    )
                )

                fmri_z.append(
                    edge_record(
                        meta,
                        zmat,
                    )
                )

                fmri_ok = True

        except Exception as exc:

            print(
                "NPZ WARNING",
                sub,
                ses,
                repr(exc),
            )


    # ==============================================================
    # sMRI RAW NODE FEATURES
    # ==============================================================

    smri_raw_ok = False
    smri_matrix_ok = False

    smri_file = (
        smri_dir
        / "roi_volume_raw.tsv"
    )

    smri_qc = (
        smri_dir
        / "qc_raw.json"
    )

    if (
        smri_file.is_file()
        and smri_qc.is_file()
    ):

        try:

            q = json.loads(
                smri_qc.read_text()
            )

            if (
                q.get("status")
                == "PASS_RAW_FEATURES"
            ):

                d = pd.read_csv(
                    smri_file,
                    sep="\t",
                )

                if (
                    len(d) == 116
                    and
                    d["roi"]
                    .astype(int)
                    .tolist()
                    == list(range(1,117))
                ):

                    smri_volume.append(
                        node_record(
                            meta,
                            d[
                                "volume_mm3"
                            ].to_numpy(float),
                        )
                    )

                    smri_raw_ok = True

        except Exception as exc:

            print(
                "sMRI WARNING",
                sub,
                ses,
                repr(exc),
            )


    # If/when a true sMRI adjacency is produced later,
    # availability will detect it here.
    smri_adj_candidates = [
        smri_dir
        / "adjacency_morphological_similarity.npy",

        smri_dir
        / "adjacency_smri.npy",
    ]

    for candidate in smri_adj_candidates:

        if candidate.is_file():

            try:

                validate_matrix(
                    np.load(candidate),
                    str(candidate),
                    allow_negative=False,
                )

                smri_matrix_ok = True
                break

            except Exception:
                pass


    # ==============================================================
    # PET RAW NODE FEATURES
    # ==============================================================

    pet_raw_ok = False
    pet_huang_ok = False

    pet_roi = (
        pet_dir
        / "roi_suvr.tsv"
    )

    pet_raw_qc = (
        pet_dir
        / "qc_raw.json"
    )

    if (
        pet_roi.is_file()
        and pet_raw_qc.is_file()
    ):

        try:

            q = json.loads(
                pet_raw_qc.read_text()
            )

            if (
                q.get("status")
                == "PASS_RAW_PET"
            ):

                d = pd.read_csv(
                    pet_roi,
                    sep="\t",
                )

                if (
                    len(d) == 116
                    and
                    d["roi"]
                    .astype(int)
                    .tolist()
                    == list(range(1,117))
                ):

                    pet_suvr.append(
                        node_record(
                            meta,
                            d[
                                "mean_suvr"
                            ].to_numpy(float),
                        )
                    )

                    pet_raw_ok = True

        except Exception as exc:

            print(
                "PET RAW WARNING",
                sub,
                ses,
                repr(exc),
            )


    # ==============================================================
    # PET HUANG NETWORK
    # ==============================================================

    hp = (
        pet_dir
        / "adjacency_huang_native.npy"
    )

    mp = (
        pet_dir
        / "multiverse_input_positive.npy"
    )

    if (
        hp.is_file()
        and mp.is_file()
    ):

        try:

            H = np.asarray(
                np.load(hp),
                dtype=float,
            )

            M = validate_matrix(
                np.load(mp),
                str(mp),
                allow_negative=False,
            )

            # Huang native has diagonal = 1,
            # therefore do not use zero-diagonal validator.
            if (
                H.shape != (116,116)
                or
                not np.isfinite(H).all()
                or
                not np.allclose(
                    H,
                    H.T,
                    atol=1e-10,
                )
            ):
                raise RuntimeError(
                    "Invalid Huang native matrix"
                )

            pet_huang.append(
                edge_record(
                    meta,
                    H,
                )
            )

            pet_multiverse.append(
                edge_record(
                    meta,
                    M,
                )
            )

            pet_huang_ok = True

        except Exception as exc:

            print(
                "PET HUANG WARNING",
                sub,
                ses,
                repr(exc),
            )


    # ==============================================================
    # AVAILABILITY
    # ==============================================================

    availability.append({
        **meta,

        "dwi_monoplex":
            dwi_ok,

        "fmri_monoplex":
            fmri_ok,

        "smri_raw_features":
            smri_raw_ok,

        "smri_monoplex":
            smri_matrix_ok,

        "pet_raw_features":
            pet_raw_ok,

        "pet_monoplex":
            pet_huang_ok,

        "four_layer_ready":
            (
                dwi_ok
                and fmri_ok
                and smri_matrix_ok
                and pet_huang_ok
            ),
    })


# ======================================================================
# WRITE AGGREGATED TABLES
# ======================================================================

def save_records(
    records,
    filename,
):

    path = AGG / filename

    if records:

        pd.DataFrame(
            records
        ).to_csv(
            path,
            index=False,
        )

        print(
            f"{filename}: "
            f"{len(records)} rows"
        )

    else:

        # Avoid leaving stale previous aggregation.
        if path.exists():
            path.unlink()

        print(
            f"{filename}: 0 rows"
        )


save_records(
    dwi_sift2,
    "01_dwi_sift2_edges.csv",
)

save_records(
    dwi_log1p,
    "02_dwi_log1p_sift2_edges.csv",
)

save_records(
    fmri_r,
    "03_fmri_pearson_r_edges.csv",
)

save_records(
    fmri_z,
    "04_fmri_fisher_z_edges.csv",
)

save_records(
    smri_volume,
    "05_smri_raw_volume_nodes.csv",
)

save_records(
    pet_suvr,
    "06_pet_suvr_nodes.csv",
)

save_records(
    pet_huang,
    "07_pet_huang_native_edges.csv",
)

save_records(
    pet_multiverse,
    "08_pet_multiverse_positive_edges.csv",
)


# ======================================================================
# MASTER AVAILABILITY
# ======================================================================

av = pd.DataFrame(
    availability
)

av.to_csv(
    AGG
    / "09_monoplex_availability.csv",
    index=False,
)


# ======================================================================
# SUMMARY
# ======================================================================

print()
print("=" * 70)
print("CANONICAL MONOPLEX SUMMARY")
print("=" * 70)

cols = [
    "dwi_monoplex",
    "fmri_monoplex",
    "smri_raw_features",
    "smri_monoplex",
    "pet_raw_features",
    "pet_monoplex",
    "four_layer_ready",
]

for c in cols:

    print(
        f"{c:24s}",
        int(
            av[c].sum()
        ),
        "/",
        len(av),
    )

print()
print("By session:")

for ses, x in av.groupby(
    "session",
    sort=True,
):

    print()
    print(ses)

    for c in cols:

        print(
            f"  {c:22s}",
            int(x[c].sum()),
            "/",
            len(x),
        )

print()
print(
    "Aggregated outputs:",
    AGG,
)

print()
print(
    "PASS — DWI/fMRI promoted to canonical "
    "subject-session monoplex directories."
)
PY

chmod 750 \
  "$CODE/05_canonicalize_aggregate_monoplex.py"

"$PY" \
  "$CODE/05_canonicalize_aggregate_monoplex.py"
