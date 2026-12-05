from pathlib import Path
import json

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")

SENS = BASE / "derivatives/multiplex/sensitivity"

CORE = (
    SENS
    / "core_sensitivity_summary"
    / "33_core_sensitivity_summary.json"
)

RWR = (
    SENS
    / "rwr_parameters"
    / "35_rwr_parameter_report.json"
)

OUT = SENS / "final_sensitivity_bundle"
OUT.mkdir(parents=True, exist_ok=True)

core = json.loads(CORE.read_text())
rwr = json.loads(RWR.read_text())

if core.get("status") != "PASS_CORE_SENSITIVITY":
    raise RuntimeError("Core sensitivity did not PASS.")

if rwr.get("status") != "PASS_RWR_PARAMETER_SENSITIVITY":
    raise RuntimeError("RWR parameter sensitivity did not PASS.")

report = {
    "status": "PASS_FINAL_SENSITIVITY_BUNDLE",
    "completed": [
        "FDG uptake-time sensitivity",
        "atlas resolution 116 versus 416",
        "graph densities 10/20/30 percent",
        "RWR restart probability sensitivity",
        "RWR interlayer coupling sensitivity",
    ],
    "core": core,
    "rwr_parameters": rwr,
}

(
    OUT / "36_final_sensitivity_report.json"
).write_text(
    json.dumps(report, indent=2)
    + "\n"
)

(
    OUT / "FINAL_SENSITIVITY_COMPLETE"
).write_text(
    "PASS_FINAL_SENSITIVITY_BUNDLE\n"
)

print(json.dumps(report, indent=2))
print()
print("PASS — FINAL SENSITIVITY BUNDLE COMPLETE.")
