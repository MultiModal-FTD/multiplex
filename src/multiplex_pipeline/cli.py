from __future__ import annotations
import argparse
from pathlib import Path
from .config import load_config
from .phenotype import validate_cross_sectional_design
from .atlas import validate_atlas
from .normative import inventory_neuromaps, fetch_and_parcellate_neuromaps, build_normative_features, build_normative_layers
from .patient import inventory_patient_inputs, build_patient_layers
from .multiplex import qc_normalize_layers, build_multiplexes
from .embedding import embed_multiplexes
from .modeling import assemble_regional_values, compute_vulnerability_maps, fit_stacked_normative_models, compute_resilience
from .validation import run_domain_ablation, run_spatial_null_associations
from .finalize import finalize

STAGES = {
    "00_validate": validate_cross_sectional_design,
    "01_atlas": validate_atlas,
    "02_neuromaps_inventory": inventory_neuromaps,
    "03_neuromaps_parcellated": fetch_and_parcellate_neuromaps,
    "04_normative_features": build_normative_features,
    "05_normative_layers": build_normative_layers,
    "06_patient_inventory": inventory_patient_inputs,
    "07_patient_layers": build_patient_layers,
    "08_layer_qc": qc_normalize_layers,
    "09_multiplex": build_multiplexes,
    "10_embeddings": embed_multiplexes,
    "11_vulnerability": compute_vulnerability_maps,
    "12_stacking": fit_stacked_normative_models,
    "13_resilience": compute_resilience,
    "14_ablation_nulls": lambda cfg: (run_domain_ablation(cfg), run_spatial_null_associations(cfg)),
    "15_final": finalize,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-sectional normative biological multiplex pipeline")
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.stage == "all":
        for name, fn in STAGES.items():
            print(f"\n=== {name} ===", flush=True)
            fn(cfg)
    else:
        STAGES[args.stage](cfg)


if __name__ == "__main__":
    main()
