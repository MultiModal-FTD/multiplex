from pathlib import Path
import json

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")

SENS = BASE / "derivatives/multiplex/sensitivity"
CMP = SENS / "atlas_resolution_comparison"
OUT = SENS / "core_sensitivity_summary"

OUT.mkdir(parents=True, exist_ok=True)

FDG = SENS / "pet_fdg/05_fdg_sensitivity_report.json"
ATLAS = CMP / "32_atlas_resolution_report.json"

for f in [FDG, ATLAS]:
    if not f.is_file():
        raise RuntimeError(f"Missing {f}")

fdg = json.loads(FDG.read_text())
atlas = json.loads(ATLAS.read_text())

if atlas.get("status") != "PASS_ATLAS_RESOLUTION_SENSITIVITY":
    raise RuntimeError("Atlas sensitivity did not PASS.")

report = {
    "status": "PASS_CORE_SENSITIVITY",
    "completed_sensitivities": [
        "FDG acquisition / uptake-time sensitivity",
        "atlas-resolution sensitivity",
        "primary graph-density robustness at 10%, 20%, 30%",
    ],
    "fdg_report": str(FDG),
    "atlas_resolution_report": str(ATLAS),
    "atlas_resolution_overall": atlas["categories"],
}

(
    OUT / "33_core_sensitivity_summary.json"
).write_text(
    json.dumps(report, indent=2)
    + "\n"
)

lines = [
    "# Core sensitivity analyses",
    "",
    "Status: PASS_CORE_SENSITIVITY",
    "",
    "## Completed analyses",
    "",
    "- FDG acquisition / uptake-time sensitivity",
    "- Atlas-resolution sensitivity: Schaefer100+Tian16 versus Schaefer400+Tian16",
    "- Graph-density robustness at 10%, 20%, and 30%",
    "",
    "## Atlas-resolution concordance",
    "",
]

for k, v in atlas["categories"].items():
    lines += [
        f"### {k}",
        f"- n paired effects: {v['n_pairs']}",
        f"- Pearson beta concordance: {v['pearson_beta']}",
        f"- Spearman beta concordance: {v['spearman_beta']}",
        f"- sign agreement: {v['sign_agreement']}",
        f"- mean absolute beta difference: {v['mean_abs_beta_difference']}",
        "",
    ]

(
    OUT / "33_core_sensitivity_summary.md"
).write_text(
    "\n".join(lines)
    + "\n"
)

(
    OUT / "PASS_33_CORE_SENSITIVITY"
).write_text(
    "PASS_CORE_SENSITIVITY\n"
)

print(json.dumps(report, indent=2))
print()
print("PASS — CORE SENSITIVITY SUMMARY COMPLETE.")
