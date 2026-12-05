#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import shutil

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ATLAS_ROOT = BASE / "atlases"

SCHAEFER_DIR = ATLAS_ROOT / "schaefer"

# Legacy location used by the original atlas-building code.
LEGACY_SCHAEFER_DIR = Path(
    "/network/iss/levy/migliaccio/multiscale/"
    "paris_01/atlases/schaefer"
)

TIAN = (
    ATLAS_ROOT
    / "tian"
    / "Tian2020MSA"
    / "3T"
    / "Subcortex-Only"
    / "Tian_Subcortex_S1_3T.nii.gz"
)

NAME = "atlas_schaefer400-17N_TianS1-16_merged"

OUT = (
    ATLAS_ROOT
    / "custom"
    / NAME
)

SCHAEFER_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def image_labels(path):
    img = nib.load(str(path))

    a = np.rint(
        img.get_fdata()
    ).astype(np.int32)

    return sorted(
        int(x)
        for x in np.unique(a)
        if x > 0
    )


def parse_order_file(path):
    labels = {}

    with open(
        path,
        "r",
        errors="replace",
    ) as f:

        for line in f:
            p = line.strip().split()

            if len(p) < 2:
                continue

            try:
                roi = int(p[0])
            except ValueError:
                continue

            if 1 <= roi <= 400:
                labels[roi] = p[1]

    if set(labels) != set(range(1, 401)):
        return None

    return [
        labels[i]
        for i in range(1, 401)
    ]


def normalize_fetch_labels(raw):
    labels = [
        x.decode("utf-8")
        if isinstance(x, bytes)
        else str(x)
        for x in raw
    ]

    if len(labels) == 401:
        labels = labels[1:]

    if len(labels) != 400:
        raise RuntimeError(
            "Unexpected Schaefer label count from Nilearn: "
            f"{len(labels)}"
        )

    return labels


###############################################################################
# 1. LOCATE EXISTING SCHAEFER-400 SOURCE
###############################################################################

search_roots = [
    SCHAEFER_DIR,
    LEGACY_SCHAEFER_DIR,
]

candidates = []

for root in search_roots:

    if not root.exists():
        continue

    candidates.extend(
        sorted(
            root.rglob(
                "*400Parcels*17Networks*2mm*.nii*"
            )
        )
    )


schaefer_source = None

for p in candidates:

    try:
        labels = image_labels(p)
    except Exception:
        continue

    if labels == list(range(1, 401)):
        schaefer_source = p
        break


###############################################################################
# 2. LOCATE SCHAEFER LABEL ORDER
###############################################################################

schaefer_labels = None
order_source = None

for root in search_roots:

    if not root.exists():
        continue

    for p in sorted(
        root.rglob(
            "*400Parcels*17Networks*order*.txt"
        )
    ):

        parsed = parse_order_file(p)

        if parsed is not None:
            schaefer_labels = parsed
            order_source = p
            break

    if schaefer_labels is not None:
        break


###############################################################################
# 3. FALL BACK TO THE SAME NILEARN FETCH MECHANISM USED FOR SCHAEFER-100
###############################################################################

fetch_error = None

if (
    schaefer_source is None
    or schaefer_labels is None
):

    try:
        from nilearn.datasets import (
            fetch_atlas_schaefer_2018
        )

        fetched = fetch_atlas_schaefer_2018(
            n_rois=400,
            yeo_networks=17,
            resolution_mm=2,
            data_dir=str(SCHAEFER_DIR),
        )

        fetched_source = Path(
            fetched.maps
        )

        fetched_labels = (
            normalize_fetch_labels(
                fetched.labels
            )
        )

        if schaefer_source is None:
            schaefer_source = fetched_source

        if schaefer_labels is None:
            schaefer_labels = fetched_labels
            order_source = "nilearn.fetch_atlas_schaefer_2018"

    except Exception as exc:
        fetch_error = repr(exc)


if schaefer_source is None:
    raise RuntimeError(
        "No valid Schaefer-400 17-network 2-mm atlas "
        "was found locally and Nilearn fetch failed.\n"
        f"Fetch error: {fetch_error}"
    )


if schaefer_labels is None:
    raise RuntimeError(
        "Schaefer-400 image was located but the ordered "
        "400-region label table could not be established.\n"
        f"Fetch error: {fetch_error}"
    )


###############################################################################
# 4. COPY TO CANONICAL PROJECT LOCATION
###############################################################################

canonical_schaefer = (
    SCHAEFER_DIR
    / "Schaefer2018_400Parcels_17Networks_"
      "FSLMNI152_2mm.nii.gz"
)

if (
    schaefer_source.resolve()
    != canonical_schaefer.resolve()
):

    shutil.copy2(
        schaefer_source,
        canonical_schaefer,
    )

schaefer_source = canonical_schaefer


labels_df = pd.DataFrame(
    {
        "roi": np.arange(
            1,
            401,
            dtype=int,
        ),
        "label": schaefer_labels,
    }
)

labels_df.to_csv(
    SCHAEFER_DIR
    / "Schaefer2018_400Parcels_17Networks_labels.csv",
    index=False,
)


###############################################################################
# 5. VALIDATE TIAN
###############################################################################

if not TIAN.exists():
    raise FileNotFoundError(
        f"Missing Tian atlas: {TIAN}"
    )

tian_img = nib.load(
    str(TIAN)
)

tian_data = np.rint(
    tian_img.get_fdata()
).astype(np.int32)

tian_labels = sorted(
    int(x)
    for x in np.unique(
        tian_data
    )
    if x > 0
)

if tian_labels != list(
    range(1, 17)
):
    raise RuntimeError(
        "Tian S1 atlas does not contain "
        "exactly labels 1..16."
    )


###############################################################################
# 6. LOAD / ALIGN SCHAEFER TO THE PRIMARY 2-MM GRID
###############################################################################

sch_img = nib.load(
    str(schaefer_source)
)

grid_match = (
    sch_img.shape
    == tian_img.shape
    and np.allclose(
        sch_img.affine,
        tian_img.affine,
        atol=1e-5,
    )
)

resampled = False

if grid_match:

    sch_work_img = sch_img
    sch_work_path = schaefer_source

else:

    sch_work_img = resample_from_to(
        sch_img,
        (
            tian_img.shape,
            tian_img.affine,
        ),
        order=0,
    )

    sch_work_path = (
        OUT
        / "Schaefer2018_400Parcels_17Networks_"
          "resampled-to-primary-grid.nii.gz"
    )

    nib.save(
        sch_work_img,
        str(sch_work_path),
    )

    resampled = True


sch_data = np.rint(
    sch_work_img.get_fdata()
).astype(np.int32)


sch_labels_after = sorted(
    int(x)
    for x in np.unique(
        sch_data
    )
    if x > 0
)

if sch_labels_after != list(
    range(1, 401)
):
    missing = sorted(
        set(range(1, 401))
        - set(sch_labels_after)
    )

    extra = sorted(
        set(sch_labels_after)
        - set(range(1, 401))
    )

    raise RuntimeError(
        "Schaefer-400 labels were not preserved "
        "on the target grid.\n"
        f"Missing: {missing}\n"
        f"Extra: {extra}"
    )


###############################################################################
# 7. MERGE — SAME SEMANTICS AS PRIMARY 116-NODE ATLAS
###############################################################################

overlap_voxels = int(
    np.count_nonzero(
        (sch_data > 0)
        & (tian_data > 0)
    )
)

merged = sch_data.copy()

tian_mask = (
    tian_data > 0
)

merged[
    tian_mask
] = (
    tian_data[
        tian_mask
    ]
    + 400
)


expected = set(
    range(1, 417)
)

actual = set(
    int(x)
    for x in np.unique(
        merged
    )
    if x > 0
)

missing = sorted(
    expected - actual
)

extra = sorted(
    actual - expected
)

if missing or extra:
    raise RuntimeError(
        "Merged atlas failed 416-label validation.\n"
        f"Missing: {missing}\n"
        f"Extra: {extra}"
    )


counts = np.array(
    [
        np.count_nonzero(
            merged == roi
        )
        for roi in range(
            1,
            417,
        )
    ],
    dtype=int,
)

if np.any(counts == 0):
    raise RuntimeError(
        "At least one merged atlas region "
        "contains zero voxels."
    )


###############################################################################
# 8. WRITE MERGED NIFTI
###############################################################################

atlas_out = (
    OUT
    / f"{NAME}.nii.gz"
)

header = (
    tian_img.header.copy()
)

header.set_data_dtype(
    np.int16
)

merged_img = nib.Nifti1Image(
    merged.astype(
        np.int16
    ),
    affine=tian_img.affine,
    header=header,
)

nib.save(
    merged_img,
    str(atlas_out),
)


###############################################################################
# 9. WRITE NODE METADATA
###############################################################################

metadata = []

for roi, label in enumerate(
    schaefer_labels,
    start=1,
):

    hemi = ""

    if "_LH_" in label:
        hemi = "L"

    elif "_RH_" in label:
        hemi = "R"

    parts = (
        label.split("_")
    )

    network = (
        parts[2]
        if len(parts) >= 3
        else ""
    )

    metadata.append(
        {
            "roi": roi,
            "label": label,
            "source": "Schaefer2018",
            "structure": "cortex",
            "hemisphere": hemi,
            "network": network,
        }
    )


for roi in range(
    1,
    17,
):

    metadata.append(
        {
            "roi": 400 + roi,
            "label": f"TianS1_{roi}",
            "source": "Tian2020",
            "structure": "subcortex",
            "hemisphere": "",
            "network": "Subcortical",
        }
    )


metadata = pd.DataFrame(
    metadata
)

if (
    len(metadata) != 416
    or metadata["roi"].tolist()
    != list(range(1, 417))
):
    raise RuntimeError(
        "Atlas metadata node order is invalid."
    )


metadata_csv = (
    OUT
    / "atlas_metadata.csv"
)

metadata_tsv = (
    OUT
    / f"{NAME}.tsv"
)

metadata.to_csv(
    metadata_csv,
    index=False,
)

metadata.to_csv(
    metadata_tsv,
    sep="\t",
    index=False,
)


###############################################################################
# 10. PROVENANCE / VALIDATION REPORT
###############################################################################

report = {
    "status":
        "PASS_ATLAS416_BUILD",

    "atlas_name":
        NAME,

    "space":
        "FSLMNI152_2mm",

    "n_nodes":
        416,

    "cortical_nodes":
        400,

    "subcortical_nodes":
        16,

    "schaefer_source":
        str(
            schaefer_source
        ),

    "schaefer_order_source":
        str(
            order_source
        ),

    "tian_source":
        str(
            TIAN
        ),

    "target_shape":
        list(
            tian_img.shape
        ),

    "target_zooms":
        [
            float(x)
            for x in
            tian_img.header.get_zooms()[:3]
        ],

    "schaefer_grid_matched_directly":
        bool(
            grid_match
        ),

    "schaefer_resampled":
        bool(
            resampled
        ),

    "schaefer_working_image":
        str(
            sch_work_path
        ),

    "resampling_interpolation":
        (
            "none"
            if not resampled
            else "nearest-neighbour/order=0"
        ),

    "merge_rule":
        (
            "retain Schaefer labels 1..400; "
            "Tian S1 mask overrides cortical image "
            "and is offset to 401..416"
        ),

    "schaefer_tian_overlap_voxels":
        overlap_voxels,

    "min_region_voxels":
        int(
            counts.min()
        ),

    "median_region_voxels":
        float(
            np.median(
                counts
            )
        ),

    "max_region_voxels":
        int(
            counts.max()
        ),

    "sha256": {
        "schaefer":
            sha256(
                schaefer_source
            ),

        "tian":
            sha256(
                TIAN
            ),

        "merged_atlas":
            sha256(
                atlas_out
            ),

        "metadata_csv":
            sha256(
                metadata_csv
            ),
    },

    "fetch_error_if_any":
        fetch_error,
}


report_path = (
    OUT
    / "atlas416_build_report.json"
)

report_path.write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)


(
    OUT
    / "ATLAS416_BUILD_COMPLETE"
).write_text(
    "PASS_ATLAS416_BUILD\n"
)


with open(
    OUT
    / "SHA256SUMS.txt",
    "w",
) as f:

    for p in [
        schaefer_source,
        TIAN,
        atlas_out,
        metadata_csv,
        metadata_tsv,
        report_path,
    ]:
        f.write(
            f"{sha256(p)}  {p}\n"
        )


print()
print("=" * 72)
print("PASS — ATLAS416 BUILD COMPLETE")
print("=" * 72)
print()
print("Atlas:", atlas_out)
print("Metadata:", metadata_csv)
print("Shape:", tian_img.shape)
print("Schaefer direct grid match:", grid_match)
print("Schaefer resampled:", resampled)
print("Schaefer/Tian overlap voxels:", overlap_voxels)
print(
    "Region voxel count min/median/max:",
    int(counts.min()),
    float(np.median(counts)),
    int(counts.max()),
)
print()
print("REPORT:", report_path)
