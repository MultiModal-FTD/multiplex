from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd


BASE = Path(sys.argv[1])
DER = BASE / "derivatives"

RAW = BASE / "raw"
CONN = DER / "connectomes" / "01_subject_session"

FS_ROOT = DER / "preproc" / "freesurfer"

PHENO = (
    BASE
    / "phenotypic"
    / "prevdemals"
    / "Phenotypic_PrevDemAls_merged.csv"
)

ATLAS_DIR = (
    BASE
    / "atlases"
    / "custom"
    / "atlas_schaefer100-17N_TianS1-16_merged"
)

ATLAS_TSV = (
    ATLAS_DIR
    / "atlas_schaefer100-17N_TianS1-16_merged.tsv"
)

OUT = DER / "monoplex"
MANIFEST_DIR = OUT / "manifest"
ATLAS_OUT = OUT / "atlas"

MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
ATLAS_OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helpers
# ============================================================

def norm_subject(x):
    if pd.isna(x):
        return None

    s = str(x).strip()

    if not s:
        return None

    s = re.sub(r"\.0$", "", s)

    # Already BIDS-like
    if s.startswith("sub-"):
        return s

    # Exact PREVDEMALS-style numeric+letters identifier
    m = re.search(r"(001\d{4}[A-Za-z]{2})", s)
    if m:
        return "sub-" + m.group(1)

    # Generic long alphanumeric identifier fallback
    m = re.search(r"([0-9]{7}[A-Za-z]{2})", s)
    if m:
        return "sub-" + m.group(1)

    return s


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None


def find_pet_images(sub, ses):
    """
    Prefer promoted/current preprocessed derivatives.
    Legacy preproc is only inspected as a fallback.
    """

    roots = [
        DER / "preprocessed" / sub / ses / "pet",
        DER / "preproc" / "pet" / sub / ses,
    ]

    files = []

    for root in roots:
        if root.exists():
            files.extend(
                p for p in root.rglob("*desc-preproc_pet.nii.gz")
                if p.is_file()
            )

    files = sorted(set(files))

    mni = [
        p for p in files
        if "MNI" in p.name or "mni" in p.name
    ]

    t1 = [
        p for p in files
        if "T1w" in p.name or "space-T1" in p.name
    ]

    return (
        str(mni[0]) if mni else "",
        str(t1[0]) if t1 else "",
        len(files),
    )


def validate_connectome_npz(path):
    result = {
        "npz_exists": False,
        "dwi_ready": False,
        "fmri_ready": False,
        "npz_error": "",
    }

    if not path.exists():
        return result

    result["npz_exists"] = True

    try:
        z = np.load(path, allow_pickle=True)

        if "sift2" in z:
            a = np.asarray(z["sift2"], dtype=float)

            result["dwi_ready"] = (
                a.shape == (116, 116)
                and np.isfinite(a).all()
            )

        if "fc_z" in z:
            a = np.asarray(z["fc_z"], dtype=float)

            result["fmri_ready"] = (
                a.shape == (116, 116)
                and np.isfinite(a).all()
            )

    except Exception as e:
        result["npz_error"] = repr(e)

    return result


# ============================================================
# Atlas contract
# ============================================================

if not ATLAS_TSV.exists():
    raise FileNotFoundError(
        f"Atlas lookup missing: {ATLAS_TSV}"
    )

atlas = pd.read_csv(ATLAS_TSV, sep="\t")

if len(atlas) != 116:
    raise RuntimeError(
        f"Atlas has {len(atlas)} rows; expected 116"
    )

atlas.to_csv(
    ATLAS_OUT / "nodes.tsv",
    sep="\t",
    index=False,
)

atlas_contract = {
    "atlas": "Schaefer100-17N_TianS1-16",
    "n_nodes": 116,
    "source_lookup": str(ATLAS_TSV),
    "source_atlas_directory": str(ATLAS_DIR),
}

with open(
    ATLAS_OUT / "atlas_contract.json",
    "w"
) as f:
    json.dump(
        atlas_contract,
        f,
        indent=2,
    )


# ============================================================
# Raw subject-session universe
# ============================================================

pairs = []

for subdir in sorted(RAW.glob("sub-*")):

    if not subdir.is_dir():
        continue

    for sesdir in sorted(subdir.glob("ses-*")):

        if not sesdir.is_dir():
            continue

        ses = sesdir.name

        if ses not in {
            "ses-M000",
            "ses-M016",
            "ses-M032",
        }:
            continue

        pairs.append(
            {
                "subject": subdir.name,
                "session": ses,
                "raw_session_path": str(sesdir),
            }
        )

manifest = pd.DataFrame(pairs)

if len(manifest) != 230:
    print(
        f"WARNING: raw subject-session count "
        f"is {len(manifest)}, historically 230"
    )


# ============================================================
# Phenotype / genetic group
# ============================================================

manifest["gene"] = ""
manifest["group"] = "UNKNOWN"

if PHENO.exists():

    ph = pd.read_csv(
        PHENO,
        sep=";",
        low_memory=False,
    )

    raw_subjects = set(manifest["subject"])

    candidate_cols = []

    for c in ph.columns:

        vals = ph[c].dropna().map(norm_subject)

        overlap = sum(
            x in raw_subjects
            for x in vals
            if x is not None
        )

        if overlap > 0:
            candidate_cols.append(
                (overlap, c)
            )

    if not candidate_cols:
        raise RuntimeError(
            "Could not identify subject-ID column "
            "in phenotype table"
        )

    candidate_cols.sort(reverse=True)

    overlap, id_col = candidate_cols[0]

    print(
        "Phenotype subject column:",
        id_col,
        "| overlap:",
        overlap,
    )

    gene_col = next(
        (
            c for c in ph.columns
            if c.strip().lower() == "gene"
        ),
        None,
    )

    if gene_col is None:
        raise RuntimeError(
            "Phenotype table has no Gene column"
        )

    tmp = ph[[id_col, gene_col]].copy()

    tmp["subject"] = tmp[id_col].map(norm_subject)

    tmp = tmp[
        tmp["subject"].isin(raw_subjects)
    ]

    gene_map = {}

    for subject, d in tmp.groupby("subject"):

        genes = (
            d[gene_col]
            .dropna()
            .astype(str)
            .str.strip()
        )

        genes = [
            g for g in genes
            if g
            and g.lower() not in {
                "nan",
                "none",
            }
        ]

        unique = sorted(
            set(genes),
            key=str.lower,
        )

        if len(unique) == 1:
            gene_map[subject] = unique[0]

        elif len(unique) > 1:
            raise RuntimeError(
                f"Conflicting Gene values for "
                f"{subject}: {unique}"
            )

    manifest["gene"] = (
        manifest["subject"]
        .map(gene_map)
        .fillna("")
    )

    def group_from_gene(g):
        x = str(g).strip().lower()

        if x == "control":
            return "HC"

        if "c9orf72" in x:
            return "C9"

        return "OTHER_OR_UNKNOWN"

    manifest["group"] = (
        manifest["gene"]
        .map(group_from_gene)
    )

else:
    print(
        "WARNING: phenotype table missing:",
        PHENO,
    )


# ============================================================
# Modality availability
# ============================================================

rows = []

for rec in manifest.to_dict("records"):

    sub = rec["subject"]
    ses = rec["session"]

    # --------------------------------------------------------
    # sMRI
    #
    # Cross-sectional FreeSurfer output is intentional here:
    # each session is an independent cross-sectional analysis.
    # --------------------------------------------------------

    fs_dir = FS_ROOT / f"{sub}_{ses}"

    smri_ready = (
        fs_dir.is_dir()
        and (fs_dir / "mri").is_dir()
        and (fs_dir / "stats").is_dir()
    )

    # --------------------------------------------------------
    # Existing validated DWI / fMRI connectome bundle
    # --------------------------------------------------------

    npz = (
        CONN
        / sub
        / ses
        / f"{sub}_{ses}_atlas116_scfc_connectomes.npz"
    )

    conn_qc = validate_connectome_npz(npz)

    # --------------------------------------------------------
    # PET
    # --------------------------------------------------------

    pet_mni, pet_t1, n_pet = (
        find_pet_images(sub, ses)
    )

    pet_ready = bool(
        pet_mni or pet_t1
    )

    rec.update(
        {
            "smri_ready": bool(smri_ready),
            "freesurfer_dir": (
                str(fs_dir)
                if fs_dir.exists()
                else ""
            ),

            "connectome_npz": (
                str(npz)
                if npz.exists()
                else ""
            ),

            "dwi_ready": bool(
                conn_qc["dwi_ready"]
            ),

            "fmri_ready": bool(
                conn_qc["fmri_ready"]
            ),

            "connectome_npz_error":
                conn_qc["npz_error"],

            "pet_ready": bool(pet_ready),

            "pet_mni_path": pet_mni,

            "pet_t1_path": pet_t1,

            "pet_preproc_candidates":
                int(n_pet),
        }
    )

    missing = []

    for modality in [
        "smri",
        "dwi",
        "fmri",
        "pet",
    ]:
        if not rec[
            f"{modality}_ready"
        ]:
            missing.append(modality)

    rec["missing_modalities"] = (
        ",".join(missing)
    )

    rec["multiplex_ready"] = (
        len(missing) == 0
    )

    rec["group_analysis_ready"] = (
        rec["multiplex_ready"]
        and rec["group"] in {
            "HC",
            "C9",
        }
    )

    rows.append(rec)

manifest = pd.DataFrame(rows)

manifest = manifest.sort_values(
    ["session", "subject"]
).reset_index(drop=True)


# ============================================================
# Create individual output skeleton
# ============================================================

INDIV = DER / "individual"

for rec in manifest.to_dict("records"):

    sub = rec["subject"]
    ses = rec["session"]

    root = INDIV / sub / ses

    for p in [
        root / "monoplex" / "smri",
        root / "monoplex" / "dwi",
        root / "monoplex" / "fmri",
        root / "monoplex" / "pet",
        root / "multiplex",
    ]:
        p.mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# Write manifests
# ============================================================

all_path = (
    MANIFEST_DIR
    / "all_subject_sessions.tsv"
)

manifest.to_csv(
    all_path,
    sep="\t",
    index=False,
)

for ses in [
    "ses-M000",
    "ses-M016",
    "ses-M032",
]:

    d = manifest[
        manifest["session"] == ses
    ].copy()

    d.to_csv(
        MANIFEST_DIR
        / f"{ses}.tsv",
        sep="\t",
        index=False,
    )

    d[
        d["multiplex_ready"]
    ].to_csv(
        MANIFEST_DIR
        / f"{ses}_multiplex_ready.tsv",
        sep="\t",
        index=False,
    )

    d[
        d["group_analysis_ready"]
    ].to_csv(
        MANIFEST_DIR
        / f"{ses}_HC_C9_multiplex_ready.tsv",
        sep="\t",
        index=False,
    )


# ============================================================
# Summary
# ============================================================

print()
print("=" * 78)
print("STAGE 00 CROSS-SECTIONAL MANIFEST")
print("=" * 78)

print()
print("Raw subject-sessions:", len(manifest))

print()
print("RAW SESSION COUNTS")
print(
    manifest["session"]
    .value_counts()
    .sort_index()
)

for modality in [
    "smri",
    "dwi",
    "fmri",
    "pet",
]:

    print()
    print(
        f"{modality.upper()} READY"
    )

    print(
        pd.crosstab(
            manifest["session"],
            manifest[f"{modality}_ready"],
        )
    )

print()
print("MULTIPLEX READY")
print(
    pd.crosstab(
        manifest["session"],
        manifest["multiplex_ready"],
    )
)

print()
print("HC/C9 MULTIPLEX READY")
ready = manifest[
    manifest["group_analysis_ready"]
]

if len(ready):
    print(
        pd.crosstab(
            ready["session"],
            ready["group"],
        )
    )
else:
    print("NONE")

print()
print("MISSING-MODALITY PATTERNS")
print(
    manifest[
        ~manifest["multiplex_ready"]
    ][
        [
            "subject",
            "session",
            "group",
            "missing_modalities",
        ]
    ].to_string(
        index=False
    )
)

print()
print("WROTE:")
print(all_path)

print()
print("Individual outputs:")
print(INDIV)

print()
print("PASS — Stage 00 complete.")
