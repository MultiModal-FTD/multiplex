#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import nibabel as nib
import numpy as np
import pandas as pd


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

OUT = (
    BASE
    / "derivatives/multiplex/sensitivity/atlas416_source_audit"
)

PRIMARY_ATLAS = (
    BASE
    / "atlases/custom"
    / "atlas_schaefer100-17N_TianS1-16_merged"
    / "atlas_schaefer100-17N_TianS1-16_merged.nii.gz"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


if not PRIMARY_ATLAS.is_file():
    raise RuntimeError(
        f"Missing primary atlas: {PRIMARY_ATLAS}"
    )


primary_img = nib.load(
    str(
        PRIMARY_ATLAS
    )
)

primary_shape = tuple(
    primary_img.shape
)

primary_affine = np.asarray(
    primary_img.affine,
    dtype=float,
)

primary_zooms = tuple(
    float(x)
    for x in primary_img.header.get_zooms()[:3]
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(
                chunk
            )

    return h.hexdigest()


search_roots = [
    BASE / "atlases",
    Path.home()
    / ".cache/templateflow",
    Path.home()
    / ".cache/neuromaps",
    Path.home()
    / ".cache/nilearn",
]


search_roots = [
    p
    for p in search_roots
    if p.exists()
]


print()
print("Search roots:")

for p in search_roots:
    print(" ", p)


# ---------------------------------------------------------------------
# Candidate image discovery.
# ---------------------------------------------------------------------

image_paths = set()

tokens = [
    "schaefer",
    "400parcels",
    "tian",
    "tian_s1",
    "tians1",
]


for root in search_roots:

    for pattern in [
        "*.nii",
        "*.nii.gz",
    ]:

        for path in root.rglob(
            pattern
        ):

            name = (
                path.name.lower()
            )

            if any(
                token in name
                for token in tokens
            ):
                image_paths.add(
                    path
                )


rows = []

for path in sorted(
    image_paths,
    key=lambda p:
        str(p),
):

    row = {
        "path":
            str(path),

        "filename":
            path.name,

        "size_bytes":
            int(
                path.stat().st_size
            ),
    }

    try:

        img = nib.load(
            str(path)
        )

        shape = tuple(
            img.shape
        )

        row[
            "shape"
        ] = "x".join(
            str(x)
            for x in shape
        )

        row[
            "ndim"
        ] = len(
            shape
        )

        row[
            "zooms"
        ] = ",".join(
            str(
                float(x)
            )
            for x in (
                img.header.get_zooms()[
                    :min(
                        len(shape),
                        3,
                    )
                ]
            )
        )

        row[
            "grid_matches_primary"
        ] = bool(
            len(shape) == 3
            and shape
            == primary_shape
            and np.allclose(
                img.affine,
                primary_affine,
                atol=1e-5,
            )
        )

        if len(shape) == 3:

            data = np.asanyarray(
                img.dataobj
            )

            finite = np.isfinite(
                data
            )

            if not finite.all():
                row[
                    "load_status"
                ] = "NONFINITE"

            else:

                vals = np.unique(
                    data[
                        data != 0
                    ]
                )

                row[
                    "n_nonzero_labels"
                ] = int(
                    len(vals)
                )

                row[
                    "label_min"
                ] = (
                    float(
                        vals.min()
                    )
                    if len(vals)
                    else np.nan
                )

                row[
                    "label_max"
                ] = (
                    float(
                        vals.max()
                    )
                    if len(vals)
                    else np.nan
                )

                row[
                    "integer_like_labels"
                ] = bool(
                    np.allclose(
                        vals,
                        np.round(
                            vals
                        ),
                        atol=1e-6,
                    )
                )

                row[
                    "load_status"
                ] = "OK"

        else:

            row[
                "n_nonzero_labels"
            ] = np.nan

            row[
                "label_min"
            ] = np.nan

            row[
                "label_max"
            ] = np.nan

            row[
                "integer_like_labels"
            ] = False

            row[
                "load_status"
            ] = "NON3D"

        row[
            "sha256"
        ] = sha256_file(
            path
        )

    except Exception as exc:

        row[
            "load_status"
        ] = (
            "ERROR: "
            + repr(exc)
        )

        row[
            "n_nonzero_labels"
        ] = np.nan

        row[
            "grid_matches_primary"
        ] = False

    rows.append(
        row
    )


inventory = pd.DataFrame(
    rows
)

if len(inventory) == 0:

    inventory = pd.DataFrame(
        columns=[
            "path",
            "filename",
            "n_nonzero_labels",
            "grid_matches_primary",
            "load_status",
        ]
    )


inventory.to_csv(
    OUT
    / "00_atlas_image_candidates.tsv",
    sep="\t",
    index=False,
)


# ---------------------------------------------------------------------
# Candidate classification.
# ---------------------------------------------------------------------

if len(inventory):

    name_lower = (
        inventory[
            "filename"
        ]
        .astype(str)
        .str.lower()
    )

    nlabels = pd.to_numeric(
        inventory[
            "n_nonzero_labels"
        ],
        errors="coerce",
    )

    schaefer400 = inventory[
        (
            nlabels
            == 400
        )
        & (
            name_lower.str.contains(
                "schaefer",
                regex=False,
            )
            |
            name_lower.str.contains(
                "400parcels",
                regex=False,
            )
        )
    ].copy()

    tian16 = inventory[
        (
            nlabels
            == 16
        )
        & (
            name_lower.str.contains(
                "tian",
                regex=False,
            )
        )
    ].copy()

else:

    schaefer400 = inventory.copy()
    tian16 = inventory.copy()


schaefer400.to_csv(
    OUT
    / "01_schaefer400_candidates.tsv",
    sep="\t",
    index=False,
)

tian16.to_csv(
    OUT
    / "02_tian16_candidates.tsv",
    sep="\t",
    index=False,
)


s400_direct = schaefer400[
    schaefer400[
        "grid_matches_primary"
    ]
    == True
].copy()

t16_direct = tian16[
    tian16[
        "grid_matches_primary"
    ]
    == True
].copy()


if (
    len(s400_direct) == 1
    and len(t16_direct) == 1
):

    status = (
        "READY_FOR_DIRECT_416_BUILD"
    )

elif (
    len(schaefer400) >= 1
    and len(tian16) >= 1
):

    status = (
        "SOURCES_FOUND_NEED_SELECTION_OR_RESAMPLING"
    )

elif (
    len(schaefer400) == 0
    and len(tian16) == 0
):

    status = (
        "MISSING_SCHAEFER400_AND_TIAN16_SOURCE"
    )

elif len(schaefer400) == 0:

    status = (
        "MISSING_SCHAEFER400_SOURCE"
    )

else:

    status = (
        "MISSING_TIAN16_SOURCE"
    )


# ---------------------------------------------------------------------
# Look for possible label/LUT companions.
# ---------------------------------------------------------------------

label_rows = []

for root in search_roots:

    for pattern in [
        "*.tsv",
        "*.txt",
        "*.csv",
        "*.lut",
    ]:

        for path in root.rglob(
            pattern
        ):

            name = (
                path.name.lower()
            )

            if any(
                token in name
                for token in tokens
            ):

                label_rows.append({
                    "path":
                        str(path),

                    "filename":
                        path.name,

                    "size_bytes":
                        int(
                            path.stat().st_size
                        ),
                })


labels = pd.DataFrame(
    label_rows
)

labels.to_csv(
    OUT
    / "03_label_file_candidates.tsv",
    sep="\t",
    index=False,
)


report = {
    "status":
        status,

    "purpose":
        (
            "identify exact local sources for "
            "Schaefer400-17N + Tian S1-16 "
            "before building 416-node sensitivity atlas"
        ),

    "primary_reference_atlas":
        str(
            PRIMARY_ATLAS
        ),

    "primary_grid":
        {
            "shape":
                list(
                    primary_shape
                ),

            "zooms":
                list(
                    primary_zooms
                ),

            "affine":
                primary_affine.tolist(),
        },

    "search_roots":
        [
            str(p)
            for p in search_roots
        ],

    "n_image_candidates":
        int(
            len(inventory)
        ),

    "n_schaefer400_candidates":
        int(
            len(schaefer400)
        ),

    "n_schaefer400_direct_grid_candidates":
        int(
            len(s400_direct)
        ),

    "n_tian16_candidates":
        int(
            len(tian16)
        ),

    "n_tian16_direct_grid_candidates":
        int(
            len(t16_direct)
        ),

    "schaefer400_candidates":
        (
            schaefer400[
                [
                    "path",
                    "shape",
                    "zooms",
                    "n_nonzero_labels",
                    "grid_matches_primary",
                    "sha256",
                ]
            ]
            .to_dict(
                orient="records"
            )
            if len(
                schaefer400
            )
            else []
        ),

    "tian16_candidates":
        (
            tian16[
                [
                    "path",
                    "shape",
                    "zooms",
                    "n_nonzero_labels",
                    "grid_matches_primary",
                    "sha256",
                ]
            ]
            .to_dict(
                orient="records"
            )
            if len(
                tian16
            )
            else []
        ),

    "next_action":
        (
            "build merged 416-node atlas directly"
            if status
            == "READY_FOR_DIRECT_416_BUILD"
            else
            (
                "select exact source(s) and determine "
                "nearest-neighbour resampling target "
                "before merge"
            )
        ),
}


(
    OUT
    / "04_atlas416_source_audit.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)


(
    OUT
    / "ATLAS416_SOURCE_AUDIT_COMPLETE"
).write_text(
    status
    + "\n"
)


print()
print("=" * 72)
print("ATLAS 416 SOURCE AUDIT")
print("=" * 72)

print()
print("STATUS:", status)

print()
print(
    "Schaefer400 candidates:",
    len(
        schaefer400
    ),
)

if len(schaefer400):

    print(
        schaefer400[
            [
                "path",
                "shape",
                "n_nonzero_labels",
                "grid_matches_primary",
            ]
        ].to_string(
            index=False
        )
    )


print()
print(
    "Tian16 candidates:",
    len(
        tian16
    ),
)

if len(tian16):

    print(
        tian16[
            [
                "path",
                "shape",
                "n_nonzero_labels",
                "grid_matches_primary",
            ]
        ].to_string(
            index=False
        )
    )


print()
print(
    "REPORT:",
    OUT
    / "04_atlas416_source_audit.json",
)
