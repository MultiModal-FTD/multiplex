from pathlib import Path
import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

PRE = BASE / "derivatives/preprocessed"

COHORT = (
    BASE
    / "derivatives/stats/cohort_tables"
    / "01_PREVDEMALS_crosssectional_subject_session_cohort.csv"
)

MAN = (
    BASE
    / "derivatives/monoplex/manifest"
    / "04_pet_mni2009_v4_1_tasks.tsv"
)

d = pd.read_csv(
    COHORT,
    low_memory=False,
)

rows = []
missing = []

for _, r in d.iterrows():

    sub = str(r["bids_subject"]).strip()
    if not sub.startswith("sub-"):
        sub = "sub-" + sub

    ses = str(r["imaging_session"]).strip()
    if not ses.startswith("ses-"):
        ses = "ses-" + ses

    root = PRE / sub / ses
    petdir = root / "pet"

    mni = sorted(
        petdir.glob(
            "*space-MNI152NLin2009cAsym*"
            "desc-preproc_pet.nii.gz"
        )
    )

    t1 = sorted(
        petdir.glob(
            "*space-T1w*"
            "desc-preproc_pet.nii.gz"
        )
    )

    aseg = (
        root
        / "anat"
        / "freesurfer"
        / "mri"
        / "aseg.mgz"
    )

    if (
        len(mni) == 1
        and len(t1) == 1
        and aseg.is_file()
    ):

        rows.append({
            "subject":
                sub,
            "session":
                ses,
            "analysis_group":
                str(r["analysis_group"]),
            "pet_mni":
                str(mni[0]),
            "pet_t1w":
                str(t1[0]),
            "aseg":
                str(aseg),
        })

    else:

        missing.append({
            "subject":
                sub,
            "session":
                ses,
            "analysis_group":
                str(r["analysis_group"]),
            "n_pet_mni":
                len(mni),
            "n_pet_t1w":
                len(t1),
            "aseg":
                aseg.is_file(),
        })


columns = [
    "subject",
    "session",
    "analysis_group",
    "pet_mni",
    "pet_t1w",
    "aseg",
]

x = pd.DataFrame(
    rows,
    columns=columns,
).sort_values(
    ["session", "subject"]
).reset_index(drop=True)


expected = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 70,
}

observed = (
    x["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

print()
print("PET V4.1 READY =", len(x))
print(
    x["session"]
    .value_counts()
    .sort_index()
)

print()
print("EXCLUDED:")
print(
    pd.DataFrame(missing).to_string(index=False)
    if missing
    else "NONE"
)

if len(x) != 228:
    raise RuntimeError(
        f"Expected 228 PET visits; got {len(x)}"
    )

if observed != expected:
    raise RuntimeError(
        f"Expected {expected}; got {observed}"
    )

x.to_csv(
    MAN,
    sep="\t",
    index=False,
)

print()
print("PASS — EXACT 228 PET V4.1 TASKS.")
