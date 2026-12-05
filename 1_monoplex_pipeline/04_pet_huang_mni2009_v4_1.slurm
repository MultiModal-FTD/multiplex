#!/bin/bash
#SBATCH --job-name=PETHUANGV4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

"$PY" - <<'HUANG_PY_EOF'

from pathlib import Path
import json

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

ROOT = (
    BASE
    / "derivatives/monoplex"
    / "pet_mni2009_v4_1"
)

tasks = pd.read_csv(
    MAN,
    sep="\t",
)

expected_n = {
    "ses-M000": 81,
    "ses-M016": 77,
    "ses-M032": 70,
}

expected_hc = {
    "ses-M000": 33,
    "ses-M016": 31,
    "ses-M032": 28,
}

status = []

for ses in [
    "ses-M000",
    "ses-M016",
    "ses-M032",
]:

    s = (
        tasks[
            tasks["session"] == ses
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(s) != expected_n[ses]:
        raise RuntimeError(
            f"{ses}: N={len(s)}"
        )

    X = []
    meta = []

    for _, r in s.iterrows():

        sub = str(
            r["subject"]
        )

        out = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet_mni2009_v4_1"
        )

        q = json.loads(
            (
                out
                / "qc_raw.json"
            ).read_text()
        )

        if (
            q.get("status")
            != "PASS_RAW_PET_V4_1"
        ):
            raise RuntimeError(
                f"{sub}/{ses}: "
                "PET V4.1 raw not PASS"
            )

        d = pd.read_csv(
            out / "roi_suvr.tsv",
            sep="\t",
        )

        if (
            len(d) != 116
            or d["roi"]
                .astype(int)
                .tolist()
                != list(range(1,117))
        ):
            raise RuntimeError(
                f"{sub}/{ses}: bad PET table"
            )

        x = d[
            "mean_suvr"
        ].to_numpy(float)

        if not np.isfinite(x).all():
            raise RuntimeError(
                f"{sub}/{ses}: invalid SUVR"
            )

        X.append(x)

        meta.append({
            "subject":
                sub,
            "analysis_group":
                str(r["analysis_group"]),
        })


    X = np.vstack(X)

    meta = pd.DataFrame(
        meta
    )

    hc = (
        meta["analysis_group"]
        .eq("HC")
        .to_numpy()
    )

    Xhc = X[
        hc
    ]

    if (
        Xhc.shape[0]
        != expected_hc[ses]
    ):
        raise RuntimeError(
            f"{ses}: HC={Xhc.shape[0]}"
        )


    mu = Xhc.mean(
        axis=0
    )

    sd = Xhc.std(
        axis=0,
        ddof=1,
    )

    if (
        not np.isfinite(sd).all()
        or np.any(sd <= 0)
    ):
        raise RuntimeError(
            f"{ses}: invalid HC SD"
        )


    M_HC = np.corrcoef(
        Xhc,
        rowvar=False,
    )

    if (
        M_HC.shape != (116,116)
        or not np.isfinite(
            M_HC
        ).all()
        or not np.allclose(
            M_HC,
            M_HC.T,
            atol=1e-12,
        )
    ):
        raise RuntimeError(
            f"{ses}: invalid HC correlation"
        )


    groupout = (
        ROOT
        / ses
    )

    groupout.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        groupout
        / "hc_correlation.npy",
        M_HC,
    )

    pd.DataFrame({
        "roi":
            np.arange(1,117),
        "hc_mean_suvr":
            mu,
        "hc_sd_suvr":
            sd,
    }).to_csv(
        groupout
        / "hc_reference.tsv",
        sep="\t",
        index=False,
    )


    sp = np.sqrt(
        (
            sd[:,None] ** 2
            + sd[None,:] ** 2
        )
        / 2.0
    )


    for i, r in meta.iterrows():

        sub = str(
            r["subject"]
        )

        delta = (
            X[i]
            - mu
        )

        esd = (
            np.abs(
                delta[:,None]
                - delta[None,:]
            )
            / sp
        )

        W = (
            1.0
            - np.tanh(esd)
        )

        native = (
            W
            * M_HC
        )

        if (
            not np.isfinite(
                native
            ).all()
            or not np.allclose(
                native,
                native.T,
                atol=1e-12,
            )
        ):
            raise RuntimeError(
                f"{sub}/{ses}: invalid Huang matrix"
            )


        integration = np.clip(
            native,
            0.0,
            None,
        )

        np.fill_diagonal(
            integration,
            0.0,
        )


        out = (
            PRE
            / sub
            / ses
            / "monoplex"
            / "pet_mni2009_v4_1"
        )

        np.save(
            out
            / "adjacency_huang_native.npy",
            native,
        )

        np.save(
            out
            / "multiverse_input_positive.npy",
            integration,
        )

        (
            out
            / "qc.json"
        ).write_text(
            json.dumps(
                {
                    "subject":
                        sub,
                    "session":
                        ses,
                    "analysis_group":
                        str(
                            r[
                                "analysis_group"
                            ]
                        ),
                    "method":
                        "Huang individual metabolic network",
                    "reference_group":
                        "session-specific HC",
                    "n_reference_controls":
                        int(Xhc.shape[0]),
                    "native_shape":
                        [116,116],
                    "native_signed":
                        True,
                    "integration_transform":
                        (
                            "positive part of Huang "
                            "matrix; diagonal set to 0"
                        ),
                    "status":
                        "PASS_PET_MONOPLEX_V4_1",
                },
                indent=2,
            )
            + "\n"
        )

        status.append({
            "subject":
                sub,
            "session":
                ses,
            "analysis_group":
                str(
                    r[
                        "analysis_group"
                    ]
                ),
            "pet_monoplex_ready":
                True,
        })


    print(
        f"{ses}: "
        f"N={len(s)} "
        f"HC={Xhc.shape[0]} "
        "PASS"
    )


status = pd.DataFrame(
    status
)

if len(status) != 228:
    raise RuntimeError(
        f"Expected 228 Huang networks; "
        f"got {len(status)}"
    )

status.to_csv(
    ROOT
    / "pet_monoplex_v4_1_status.csv",
    index=False,
)

print()
print(
    status.groupby(
        [
            "session",
            "analysis_group",
        ]
    ).size()
)

print()
print(
    "PASS — ALL 228 PET V4.1 "
    "HUANG NETWORKS GENERATED."
)

HUANG_PY_EOF
