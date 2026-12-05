#!/bin/bash

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

CODE="$BASE/code/multiplex/3_sensitivity_pipeline"

ATLASROOT="$BASE/derivatives/multiplex/sensitivity/atlas416"
RROOT="$ATLASROOT/rwrm_v1"
LOG="$RROOT/logs"

PRIMARY_CODE="$BASE/code/multiplex/2_multiplex_pipeline"

PRIMARY_SNAP="$BASE/code/multiplex/run_snapshots/20261126_202221_MULTIPLEX_STEPS1_6_ZERODEGREEFIX"

SRC_WORKER="$PRIMARY_SNAP/21_rwrm_multiverse_worker.py"
SRC_SLURM="$PRIMARY_SNAP/21_rwrm_multiverse.slurm"
SRC_CONFIG="$PRIMARY_SNAP/00_multiplex_config.json"
SRC_MAN="$PRIMARY_SNAP/00_four_layer_manifest.tsv"

LIVE_WORKER="$PRIMARY_CODE/21_rwrm_multiverse_worker.py"

STEP29_MAN="$ATLASROOT/29_four_layer416_manifest.tsv"
STEP29_AUDIT="$ATLASROOT/29_zero_degree416_audit.tsv"
STEP29_REPORT="$ATLASROOT/29_atlas416_freeze_report.json"
STEP29_PASS="$ATLASROOT/PASS_29_ATLAS416_FREEZE"

WORKER="$CODE/30_rwrm416_worker.py"
SLURM="$CODE/30_rwrm416_worker.slurm"
QC="$CODE/30_rwrm416_qc.py"
QC_SLURM="$CODE/30_rwrm416_qc.slurm"

MAN="$RROOT/00_four_layer_manifest.tsv"
CONFIG="$RROOT/00_multiplex_config.json"


echo "======================================================================"
echo "1. VERIFY FROZEN PRIMARY + STEP29"
echo "======================================================================"

for F in \
    "$SRC_WORKER" \
    "$SRC_SLURM" \
    "$SRC_CONFIG" \
    "$SRC_MAN" \
    "$LIVE_WORKER" \
    "$STEP29_MAN" \
    "$STEP29_AUDIT" \
    "$STEP29_REPORT" \
    "$STEP29_PASS"
do
    [[ -s "$F" ]] || {
        echo "MISSING: $F"
        exit 1
    }
    echo "PRESENT: $F"
done


echo
echo "===== PRIMARY WORKER IMMUTABILITY ====="

H1=$(sha256sum "$SRC_WORKER" | awk '{print $1}')
H2=$(sha256sum "$LIVE_WORKER" | awk '{print $1}')

echo "snapshot = $H1"
echo "live     = $H2"

[[ "$H1" == "$H2" ]] || {
    echo "STOP — live primary worker differs from frozen primary snapshot."
    exit 1
}

echo "PASS — primary worker matches immutable snapshot."


###############################################################################
# 2. BUILD EXACT 416 COMPATIBILITY MANIFEST
###############################################################################

echo
echo "======================================================================"
echo "2. BUILD 416 COMPATIBILITY MANIFEST"
echo "======================================================================"

"$PY" - \
    "$STEP29_MAN" \
    "$SRC_MAN" \
    "$MAN" <<'PYEOF'
from pathlib import Path
import sys

import numpy as np
import pandas as pd

step29 = Path(sys.argv[1])
primary = Path(sys.argv[2])
out = Path(sys.argv[3])

d = pd.read_csv(
    step29,
    sep="\t",
)

p = pd.read_csv(
    primary,
    sep="\t",
)

if len(d) != 224:
    raise RuntimeError(
        f"Step29 manifest N={len(d)}, expected 224."
    )

if len(p) != 224:
    raise RuntimeError(
        f"Primary frozen manifest N={len(p)}, expected 224."
    )

for col in [
    "task_id",
    "subject",
    "session",
    "analysis_group",
    "smri416_frozen",
    "dwi416_frozen",
    "fmri416_frozen",
    "pet416_frozen",
]:
    if col not in d.columns:
        raise RuntimeError(
            f"Missing Step29 column: {col}"
        )

# Paired cohort/order must be identical to primary.
for col in [
    "task_id",
    "subject",
    "session",
]:
    if not (
        d[col].astype(str).to_numpy()
        == p[col].astype(str).to_numpy()
    ).all():
        raise RuntimeError(
            f"Step29 differs from primary order in {col}."
        )

if d["task_id"].astype(int).tolist() != list(range(1,225)):
    raise RuntimeError(
        "task_id is not exact 1..224."
    )

expected_sessions = {
    "ses-M000": 81,
    "ses-M016": 74,
    "ses-M032": 69,
}

observed = (
    d["session"]
    .value_counts()
    .sort_index()
    .to_dict()
)

if observed != expected_sessions:
    raise RuntimeError(
        f"Session counts differ: {observed}"
    )

# IMPORTANT:
# The Step29 manifest inherited the old primary 116 path columns.
# Explicitly overwrite them with the frozen Atlas416 integration inputs.
d["smri_path"] = d["smri416_frozen"]
d["dwi_path"] = d["dwi416_frozen"]

# The primary worker calls abs() on fmri_z_path.
# Step29 froze the already-absolute Fisher-z integration matrix.
# abs(abs(z)) is exactly identical, so this remains the frozen input.
d["fmri_z_path"] = d["fmri416_frozen"]

d["pet_path"] = d["pet416_frozen"]

for col in [
    "smri_path",
    "dwi_path",
    "fmri_z_path",
    "pet_path",
]:
    for x in d[col].astype(str):
        q = Path(x)

        if not q.is_file():
            raise RuntimeError(
                f"Missing frozen 416 input: {q}"
            )

        A = np.asarray(
            np.load(q),
            dtype=np.float64,
        )

        if A.shape != (416,416):
            raise RuntimeError(
                f"Bad Atlas416 matrix shape {A.shape}: {q}"
            )

        if not np.isfinite(A).all():
            raise RuntimeError(
                f"Non-finite Atlas416 matrix: {q}"
            )

out.parent.mkdir(
    parents=True,
    exist_ok=True,
)

d.to_csv(
    out,
    sep="\t",
    index=False,
)

print("N =", len(d))
print("SESSION =", observed)
print(
    "HC/C9 =",
    int(
        d["analysis_group"]
        .isin(["HC","C9"])
        .sum()
    ),
)
print("PASS — Atlas416 compatibility manifest built.")
PYEOF


###############################################################################
# 3. COPY PRIMARY CONFIG; CHANGE ONLY PIPELINE + NODES
###############################################################################

echo
echo "======================================================================"
echo "3. BUILD METHOD-IDENTICAL CONFIG"
echo "======================================================================"

"$PY" - \
    "$SRC_CONFIG" \
    "$CONFIG" <<'PYEOF'
from pathlib import Path
import copy
import json
import sys

src = Path(sys.argv[1])
out = Path(sys.argv[2])

primary = json.loads(
    src.read_text()
)

cfg = copy.deepcopy(
    primary
)

cfg["pipeline"] = (
    "PREVDEMALS_ATLAS416_RWRM_V1"
)

cfg["n_nodes"] = 416

# Prove no other configuration changed.
a = copy.deepcopy(primary)
b = copy.deepcopy(cfg)

for x in [a,b]:
    x.pop("pipeline")
    x.pop("n_nodes")

if a != b:
    raise RuntimeError(
        "Configuration changed beyond pipeline/n_nodes."
    )

if primary["n_nodes"] != 116:
    raise RuntimeError(
        "Frozen primary config does not say n_nodes=116."
    )

required = {
    "restart_probability_r": 0.7,
    "interlayer_delta": 0.5,
    "embedding_dimension": 32,
    "embedding_top_neighbors": 20,
    "embedding_negative_samples": 3,
    "embedding_learning_rate": 0.01,
    "embedding_positive_updates": 500000,
    "rwr_tolerance": 1e-10,
    "rwr_max_iterations": 10000,
}

for k,v in required.items():
    if cfg.get(k) != v:
        raise RuntimeError(
            f"Unexpected {k}: {cfg.get(k)}"
        )

if cfg.get("restart_seed_prior") != [
    0.25,
    0.25,
    0.25,
    0.25,
]:
    raise RuntimeError(
        "Restart seed prior differs from primary."
    )

out.write_text(
    json.dumps(
        cfg,
        indent=2,
    )
    + "\n"
)

print(
    "PASS — config differs from primary only by "
    "pipeline name and n_nodes=416."
)
PYEOF


###############################################################################
# 4. CLONE EXACT FROZEN PRIMARY WORKER
###############################################################################

echo
echo "======================================================================"
echo "4. CLONE EXACT PRIMARY RWR-M WORKER"
echo "======================================================================"

cp -p \
    "$SRC_WORKER" \
    "$WORKER"

"$PY" - \
    "$SRC_WORKER" \
    "$WORKER" <<'PYEOF'
from pathlib import Path
import ast
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

original = src.read_text()
s = dst.read_text()

oldroot = (
    'derivatives/multiplex/primary_rwrm_v1'
)

newroot = (
    'derivatives/multiplex/sensitivity/'
    'atlas416/rwrm_v1'
)

if s.count(oldroot) != 1:
    raise RuntimeError(
        f"Expected exactly one primary root; "
        f"found {s.count(oldroot)}."
    )

s = s.replace(
    oldroot,
    newroot,
    1,
)

# Metadata/status distinction only.
if s.count(
    '"PASS_MULTIPLEX_PRIMARY"'
) != 1:
    raise RuntimeError(
        "Unexpected PASS_MULTIPLEX_PRIMARY count."
    )

s = s.replace(
    '"PASS_MULTIPLEX_PRIMARY"',
    '"PASS_MULTIPLEX_ATLAS416"',
    1,
)

dst.write_text(s)

# Exact-diff proof: only those two substitutions are allowed.
expected = original.replace(
    oldroot,
    newroot,
    1,
).replace(
    '"PASS_MULTIPLEX_PRIMARY"',
    '"PASS_MULTIPLEX_ATLAS416"',
    1,
)

if dst.read_text() != expected:
    raise RuntimeError(
        "Worker differs beyond approved root/status substitutions."
    )

# Behavioral safeguard:
# no integer constant 116 may remain in executable Python.
tree = ast.parse(
    dst.read_text()
)

hardcoded_116 = []

for node in ast.walk(tree):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and node.value == 116
    ):
        hardcoded_116.append(
            getattr(node, "lineno", None)
        )

if hardcoded_116:
    raise RuntimeError(
        "Executable hard-coded integer 116 remains at lines "
        + str(hardcoded_116)
    )

print(
    "PASS — exact frozen primary worker cloned; "
    "only root/status changed."
)
print(
    "PASS — no executable hard-coded integer 116."
)
PYEOF


###############################################################################
# 5. CLONE PRIMARY SLURM WRAPPER
###############################################################################

echo
echo "======================================================================"
echo "5. CLONE PRIMARY SLURM WRAPPER"
echo "======================================================================"

cp -p \
    "$SRC_SLURM" \
    "$SLURM"

"$PY" - "$SLURM" <<'PYEOF'
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()

replacements = [
    (
        "#SBATCH --job-name=MV_RWRM",
        "#SBATCH --job-name=MV416_RWRM",
    ),
    (
        'CODE="$BASE/code/multiplex/2_multiplex_pipeline"',
        'CODE="$BASE/code/multiplex/3_sensitivity_pipeline"',
    ),
    (
        '"$CODE/21_rwrm_multiverse_worker.py"',
        '"$CODE/30_rwrm416_worker.py"',
    ),
]

for old,new in replacements:
    if s.count(old) != 1:
        raise RuntimeError(
            f"Could not uniquely patch SLURM: {old}"
        )
    s = s.replace(old,new,1)

p.write_text(s)

print(
    "PASS — primary SLURM cloned; "
    "resources/method environment unchanged."
)
PYEOF


###############################################################################
# 6. FINAL STEP30 QC
###############################################################################

cat > "$QC" <<'PYEOF'
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/multiplex/sensitivity"
    / "atlas416/rwrm_v1"
)

MAN = (
    ROOT
    / "00_four_layer_manifest.tsv"
)

OUTROOT = (
    ROOT
    / "subject_session"
)

REPORT = (
    ROOT
    / "30_rwrm416_qc_summary.json"
)

TABLE = (
    ROOT
    / "30_rwrm416_qc.tsv"
)

PASS = (
    ROOT
    / "PASS_30_RWRM416"
)


m = pd.read_csv(
    MAN,
    sep="\t",
)

if len(m) != 224:
    raise RuntimeError(
        f"Manifest N={len(m)}, expected 224."
    )


rows = []

for _, r in m.iterrows():

    task = int(
        r["task_id"]
    )

    sub = str(
        r["subject"]
    )

    ses = str(
        r["session"]
    )

    out = (
        OUTROOT
        / sub
        / ses
    )

    qpath = (
        out
        / "qc.json"
    )

    if not qpath.is_file():
        raise RuntimeError(
            f"Missing QC: task {task} {sub}/{ses}"
        )

    q = json.loads(
        qpath.read_text()
    )

    if (
        q.get("status")
        != "PASS_MULTIPLEX_ATLAS416"
    ):
        raise RuntimeError(
            f"Bad worker status: "
            f"task {task} {sub}/{ses}: "
            f"{q.get('status')}"
        )

    S = np.asarray(
        np.load(
            out
            / "rwr_similarity_directional.npy"
        ),
        dtype=float,
    )

    Sym = np.asarray(
        np.load(
            out
            / "rwr_similarity_sym.npy"
        ),
        dtype=float,
    )

    G = np.asarray(
        np.load(
            out
            / "rwr_graph_sym_diag0.npy"
        ),
        dtype=float,
    )

    W = np.asarray(
        np.load(
            out
            / "embedding_d32.npy"
        ),
        dtype=float,
    )


    if (
        S.shape != (416,416)
        or not np.isfinite(S).all()
        or not np.allclose(
            S.sum(axis=0),
            1.0,
            atol=1e-8,
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid directional RWR matrix."
        )

    if (
        Sym.shape != (416,416)
        or not np.isfinite(Sym).all()
        or not np.allclose(
            Sym,
            Sym.T,
            atol=1e-10,
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid symmetric RWR matrix."
        )

    if (
        G.shape != (416,416)
        or not np.isfinite(G).all()
        or not np.allclose(
            G,
            G.T,
            atol=1e-10,
        )
        or not np.allclose(
            np.diag(G),
            0.0,
            atol=1e-12,
        )
        or np.any(
            G < -1e-12
        )
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid integrated graph."
        )

    if (
        W.shape != (416,32)
        or not np.isfinite(W).all()
    ):
        raise RuntimeError(
            f"{sub}/{ses}: invalid d32 embedding."
        )

    norms = np.linalg.norm(
        W,
        axis=1,
    )

    if np.any(
        norms <= 0
    ):
        raise RuntimeError(
            f"{sub}/{ses}: zero embedding norm."
        )


    # Exact integration files also required.
    for name in [
        "integration_smri.npy",
        "integration_dwi_log1p_sift2.npy",
        "integration_fmri_abs_fisher_z.npy",
        "integration_pet_positive_huang.npy",
    ]:

        p = out / name

        if not p.is_file():
            raise RuntimeError(
                f"Missing integration copy: {p}"
            )

        A = np.asarray(
            np.load(p),
            dtype=float,
        )

        if (
            A.shape != (416,416)
            or not np.isfinite(A).all()
        ):
            raise RuntimeError(
                f"Invalid integration copy: {p}"
            )


    rows.append({
        "task_id":
            task,

        "subject":
            sub,

        "session":
            ses,

        "analysis_group":
            str(
                r["analysis_group"]
            ),

        "rwr_iterations":
            int(
                q[
                    "rwr_iterations"
                ]
            ),

        "rwr_final_max_seed_l2_diff":
            float(
                q[
                    "rwr_final_max_seed_l2_diff"
                ]
            ),

        "rwr_column_sum_min":
            float(
                q[
                    "rwr_column_sum_min"
                ]
            ),

        "rwr_column_sum_max":
            float(
                q[
                    "rwr_column_sum_max"
                ]
            ),

        "embedding_target_cosine_spearman":
            float(
                q[
                    "embedding_target_cosine_spearman"
                ]
            ),

        "embedding_norm_min":
            float(
                q[
                    "embedding_norm_min"
                ]
            ),

        "embedding_norm_max":
            float(
                q[
                    "embedding_norm_max"
                ]
            ),
    })


d = pd.DataFrame(
    rows
)

d.to_csv(
    TABLE,
    sep="\t",
    index=False,
)


report = {
    "status":
        "PASS_ATLAS416_RWRM",

    "pipeline":
        "PREVDEMALS_ATLAS416_RWRM_V1",

    "n_subject_sessions":
        224,

    "session_counts":
        (
            m["session"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),

    "n_nodes":
        416,

    "n_modalities":
        4,

    "restart_probability_r":
        0.7,

    "interlayer_delta":
        0.5,

    "restart_seed_prior":
        [0.25,0.25,0.25,0.25],

    "embedding":
        {
            "method":
                "VERSE-NCE from RWR-M similarity",

            "dimension":
                32,

            "top_neighbors":
                20,

            "negative_samples":
                3,

            "learning_rate":
                0.01,

            "positive_updates":
                500000,
        },

    "rwr_iterations_min":
        int(
            d["rwr_iterations"].min()
        ),

    "rwr_iterations_max":
        int(
            d["rwr_iterations"].max()
        ),

    "max_final_seed_l2_diff":
        float(
            d[
                "rwr_final_max_seed_l2_diff"
            ].max()
        ),

    "embedding_target_cosine_spearman_min":
        float(
            d[
                "embedding_target_cosine_spearman"
            ].min()
        ),

    "embedding_target_cosine_spearman_median":
        float(
            d[
                "embedding_target_cosine_spearman"
            ].median()
        ),

    "embedding_target_cosine_spearman_max":
        float(
            d[
                "embedding_target_cosine_spearman"
            ].max()
        ),
}


REPORT.write_text(
    json.dumps(
        report,
        indent=2,
    )
    + "\n"
)

PASS.write_text(
    "PASS_ATLAS416_RWRM\n"
)

print()
print("=" * 72)
print("ATLAS416 RWR-M QC")
print("=" * 72)
print()
print(
    json.dumps(
        report,
        indent=2,
    )
)
print()
print(
    "PASS — all 224 Atlas416 RWR-M + d32 "
    "embedding outputs validated."
)
PYEOF


cat > "$QC_SLURM" <<'SLURMEOF'
#!/bin/bash
#SBATCH --job-name=MV416_RWRM_QC
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"
CODE="$BASE/code/multiplex/3_sensitivity_pipeline"

exec "$PY" \
  "$CODE/30_rwrm416_qc.py"
SLURMEOF


###############################################################################
# 7. SYNTAX + PILOT SELECTION
###############################################################################

echo
echo "======================================================================"
echo "7. SYNTAX + PILOT SELECTION"
echo "======================================================================"

"$PY" -m py_compile \
    "$WORKER" \
    "$QC"

bash -n \
    "$SLURM" \
    "$QC_SLURM"

echo "PASS — Step30 syntax."


PILOTS=$(
    "$PY" - "$STEP29_AUDIT" <<'PYEOF'
import pandas as pd
import sys

a = pd.read_csv(
    sys.argv[1],
    sep="\t",
)

affected = a[
    a["n_zero_degree"] > 0
].copy()

ids = {1}

if len(affected):

    worst = (
        affected
        .sort_values(
            [
                "n_zero_degree",
                "task_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .iloc[0]
    )

    ids.add(
        int(
            worst[
                "task_id"
            ]
        )
    )

smri = affected[
    affected["layer"]
    == "smri_morphometric_similarity"
]

if len(smri):

    ids.add(
        int(
            smri.iloc[0][
                "task_id"
            ]
        )
    )

print(
    ",".join(
        map(
            str,
            sorted(ids),
        )
    )
)
PYEOF
)

echo "PILOT TASKS = $PILOTS"


###############################################################################
# 8. IMMUTABLE SNAPSHOT
###############################################################################

STAMP=$(date +%Y%m%d_%H%M%S)

SNAP="$BASE/code/multiplex/run_snapshots/${STAMP}_ATLAS416_RWRM_V1"

mkdir -p "$SNAP"

cp -p \
    "$SRC_WORKER" \
    "$SRC_SLURM" \
    "$SRC_CONFIG" \
    "$WORKER" \
    "$SLURM" \
    "$QC" \
    "$QC_SLURM" \
    "$MAN" \
    "$CONFIG" \
    "$STEP29_REPORT" \
    "$STEP29_AUDIT" \
    "$SNAP/"

find "$SNAP" \
    -maxdepth 1 \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$SNAP/SHA256SUMS_BEFORE_SUBMISSION.txt"


###############################################################################
# 9. SUBMIT PILOT -> FULL -> QC
###############################################################################

echo
echo "======================================================================"
echo "8. SUBMIT ATLAS416 RWR-M"
echo "======================================================================"

PILOT=$(
    sbatch \
      --parsable \
      --array="$PILOTS" \
      --output="$LOG/pilot_%A_%a.out" \
      --error="$LOG/pilot_%A_%a.err" \
      "$SLURM"
)

PILOT_ID="${PILOT%%;*}"


FULL=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$PILOT_ID" \
      --array=1-224%16 \
      --output="$LOG/rwrm_%A_%a.out" \
      --error="$LOG/rwrm_%A_%a.err" \
      "$SLURM"
)

FULL_ID="${FULL%%;*}"


QCJOB=$(
    sbatch \
      --parsable \
      --dependency=afterok:"$FULL_ID" \
      --output="$LOG/qc_%j.out" \
      --error="$LOG/qc_%j.err" \
      "$QC_SLURM"
)

QC_ID="${QCJOB%%;*}"


cat > "$SNAP/RUN_INFO.txt" <<EOF
pipeline=PREVDEMALS_ATLAS416_RWRM_V1
created=$(date -Is)

paired_primary_cohort=224
atlas_nodes=416

source_primary_snapshot=$PRIMARY_SNAP

restart_probability=0.7
interlayer_delta=0.5
restart_seed_prior=0.25,0.25,0.25,0.25

embedding_dimension=32
embedding_top_neighbors=20
embedding_negative_samples=3
embedding_learning_rate=0.01
embedding_positive_updates=500000

pilot_tasks=$PILOTS

pilot_job=$PILOT_ID
full_job=$FULL_ID
qc_job=$QC_ID
EOF


echo
echo "======================================================================"
echo "ATLAS416 RWR-M CHAIN QUEUED"
echo "======================================================================"

echo "Pilot    = $PILOT_ID"
echo "Full 224 = $FULL_ID"
echo "QC       = $QC_ID"
echo "Snapshot = $SNAP"

echo

squeue \
  -j "$PILOT_ID,$FULL_ID,$QC_ID" \
  -o "%.22i %.22j %.10T %.12M %.35R"
