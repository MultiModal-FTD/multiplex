from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRE = BASE / "derivatives/preprocessed"

MAN = (
    BASE
    / "derivatives/monoplex/manifest"
    / "04_pet_mni2009_v4_1_tasks.tsv"
)

AGG_SCRIPT = (
    BASE
    / "code/multiplex/1_monoplex_pipeline"
    / "05_canonicalize_aggregate_monoplex.py"
)

AGGROOT = (
    BASE
    / "derivatives/monoplex/aggregated"
)

tasks = pd.read_csv(
    MAN,
    sep="\t",
)

if len(tasks) != 228:
    raise RuntimeError(
        f"Expected 228 PET tasks; found {len(tasks)}"
    )

# ------------------------------------------------------------
# VERIFY ALL PET V4.1 BEFORE PROMOTION
# ------------------------------------------------------------

for _, r in tasks.iterrows():

    sub = str(r["subject"])
    ses = str(r["session"])

    src = (
        PRE
        / sub
        / ses
        / "monoplex"
        / "pet_mni2009_v4_1"
    )

    rawqc = json.loads(
        (src / "qc_raw.json").read_text()
    )

    netqc = json.loads(
        (src / "qc.json").read_text()
    )

    if rawqc.get("status") != "PASS_RAW_PET_V4_1":
        raise RuntimeError(
            f"{sub}/{ses}: bad PET raw QC"
        )

    if netqc.get("status") != "PASS_PET_MONOPLEX_V4_1":
        raise RuntimeError(
            f"{sub}/{ses}: bad PET network QC"
        )

    roi = pd.read_csv(
        src / "roi_suvr.tsv",
        sep="\t",
    )

    if len(roi) != 116:
        raise RuntimeError(
            f"{sub}/{ses}: PET ROI count != 116"
        )

    for fn in [
        "adjacency_huang_native.npy",
        "multiverse_input_positive.npy",
    ]:

        A = np.load(
            src / fn
        )

        if (
            A.shape != (116,116)
            or not np.isfinite(A).all()
            or not np.allclose(
                A,
                A.T,
                atol=1e-10,
            )
        ):
            raise RuntimeError(
                f"{sub}/{ses}: invalid {fn}"
            )

print(
    "PASS — ALL 228 PET V4.1 OUTPUTS VERIFIED."
)

# ------------------------------------------------------------
# PROMOTE PET V4.1 TO CANONICAL monoplex/pet
# ------------------------------------------------------------

for _, r in tasks.iterrows():

    sub = str(r["subject"])
    ses = str(r["session"])

    root = (
        PRE
        / sub
        / ses
        / "monoplex"
    )

    src = (
        root
        / "pet_mni2009_v4_1"
    )

    dst = (
        root
        / "pet"
    )

    legacy = (
        root
        / "pet_pre_v4_1"
    )

    if (
        dst.exists()
        and not legacy.exists()
    ):
        dst.rename(
            legacy
        )

    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
    )

    q = json.loads(
        (dst / "qc_raw.json").read_text()
    )

    q["source_status"] = q["status"]
    q["status"] = "PASS_RAW_PET"
    q["canonicalized_from"] = "pet_mni2009_v4_1"

    (
        dst / "qc_raw.json"
    ).write_text(
        json.dumps(
            q,
            indent=2,
        )
        + "\n"
    )

    q = json.loads(
        (dst / "qc.json").read_text()
    )

    q["source_status"] = q["status"]
    q["status"] = "PASS_PET_MONOPLEX"
    q["canonicalized_from"] = "pet_mni2009_v4_1"

    (
        dst / "qc.json"
    ).write_text(
        json.dumps(
            q,
            indent=2,
        )
        + "\n"
    )

print(
    "PASS — PET V4.1 PROMOTED TO CANONICAL PET."
)

# ------------------------------------------------------------
# RUN CANONICAL AGGREGATOR
# ------------------------------------------------------------

subprocess.run(
    [
        sys.executable,
        str(AGG_SCRIPT),
    ],
    check=True,
)

av = pd.read_csv(
    AGGROOT
    / "09_monoplex_availability.csv"
)

expected = {
    "dwi_monoplex": 228,
    "fmri_monoplex": 225,
    "smri_raw_features": 229,
    "smri_monoplex": 229,
    "pet_raw_features": 228,
    "pet_monoplex": 228,
    "four_layer_ready": 224,
}

print()
print("FINAL MONOPLEX COUNTS")

for col, exp in expected.items():

    obs = int(
        av[col].sum()
    )

    print(
        f"{col:24s} {obs}"
    )

    if obs != exp:
        raise RuntimeError(
            f"{col}: expected {exp}, got {obs}"
        )

four = (
    av[
        av["four_layer_ready"]
    ]
    .copy()
    .reset_index(drop=True)
)

by_session = (
    four["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

expected_sessions = {
    "ses-M000": 81,
    "ses-M016": 74,
    "ses-M032": 69,
}

if by_session != expected_sessions:
    raise RuntimeError(
        f"Unexpected 4-layer sessions: {by_session}"
    )

four.to_csv(
    AGGROOT
    / "10_four_layer_intersection.csv",
    index=False,
)

hc_c9 = four[
    four["analysis_group"].isin(
        ["HC", "C9"]
    )
].copy()

if len(hc_c9) != 221:
    raise RuntimeError(
        f"Expected 221 HC/C9 visits; got {len(hc_c9)}"
    )

hc_c9.to_csv(
    AGGROOT
    / "11_four_layer_intersection_HC_C9.csv",
    index=False,
)

report = {
    "status":
        "PASS_MONOPLEX_FREEZE",
    "dwi":
        228,
    "fmri":
        225,
    "smri":
        229,
    "pet":
        228,
    "four_layer":
        224,
    "four_layer_by_session":
        expected_sessions,
    "four_layer_HC_C9":
        221,
}

(
    AGGROOT
    / "12_monoplex_freeze_report.json"
).write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

print()
print("==============================================")
print("PASS — MONOPLEX DATASET FROZEN")
print("==============================================")
print("Four-layer:", len(four))
print("Sessions:", by_session)
print("HC/C9:", len(hc_c9))
