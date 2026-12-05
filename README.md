# Multimodal FTD multiplex analysis

Multimodal network construction, random-walk-based
multiplex modelling, regional embedding, graph analysis,
clinical phenotype associations and normative biological
interpretation.

## Current pipeline (November 2026)

| Directory | Analytical component |
|---|---|
| `1_monoplex_pipeline/` | Modality-specific network construction and harmonization |
| `2_multiplex_pipeline/` | Primary RWR-M, embeddings, graph metrics and statistical analyses |
| `3_sensitivity_pipeline/` | Atlas resolution, FDG acquisition and computational sensitivity analyses |
| `4_final_science_pipeline/` | Clinical phenotype associations |
| `4_final_science_pipeline/brainmaps/` | Multiplex-specific normative biological inference |

### Primary methodological framework

- Four imaging-derived network layers: sMRI, DWI, fMRI and FDG-PET.
- Canonical 116-node atlas: Schaefer-100 and Tian S1.
- Random walk with restart on multiplex networks (RWR-M).
- VERSE-based regional embeddings.
- Regional and global graph characterization.
- Clinical phenotype associations.
- Normative biological interpretation using 38 brain annotations.

### Sensitivity analyses

- Alternative 416-node atlas resolution.
- FDG-PET acquisition timing.
- Restart probability and interlayer transition parameters.
- Cross-resolution and computational robustness.

### Shared biological framework

General brain annotation acquisition, parcellation
and spatial statistics are maintained separately in
the brainmaps repository.

### Reproducibility status

The scripts preserve the original HPC-oriented analytical
implementation. Site-specific paths and dependencies
require configuration for independent deployment.

The extracted brainmap modules require end-to-end
validation against the frozen original analyses.

---

## Original cross-sectional framework

# PrevDemAls cross-sectional normative biological multiplex pipeline

This package implements the **cross-sectional** study design discussed in the project planning: a common ROI scaffold is used to integrate patient-derived imaging with normative biological annotations and test regional vulnerability/resilience.

## Locked design choices

- **Design:** cross-sectional, baseline-only by default (`M000`).
- **Canonical atlas:** **Schaefer-100, 17-network cortex + Tian S1, 16 subcortical parcels = 116 nodes**.
- **Node ordering:** first 100 Schaefer cortical nodes, final 16 Tian S1 nodes. Stage 01 fails if the atlas/lookup does not satisfy the canonical 1..116 indexing.
- **Normative backbone:** `neuromaps` is the primary source. Surface and volumetric maps are treated differently; cortical-only maps never receive fabricated Tian values.
- **No Yeo aggregation:** the pipeline preserves ROI-level information. Nothing is collapsed from 116 ROIs to 17 networks.
- **Attributed multiplex:** scalar regional maps remain node attributes. They are only turned into edge layers when a region has a genuinely multivariate biological profile (e.g. receptor profile, transcriptomic profile, metabolism profile).
- **Leakage control:** stacking uses out-of-fold base predictions; outer spatial folds estimate generalization.
- **Resilience target:** expected minus observed regional value, cross-fitted from disease burden/covariates only. Normative biological predictors are not used to construct the resilience target.

## Why the implementation is conservative

The package intentionally refuses several scientifically risky shortcuts:

1. Unlabeled 116×116 matrices are rejected by default. A correct shape is not proof of correct ROI ordering.
2. A single scalar map (for example one thickness map or one FDG value per ROI) is **not** automatically converted into a network. It is retained as a node attribute unless `allow_single_feature_as_network` is explicitly enabled.
3. Surface-only normative maps populate the 100 Schaefer cortical nodes and leave Tian nodes missing unless a valid subcortical representation exists.
4. Missing subcortical coverage is tracked, not imputed from cortical values.
5. Cross-sectional analyses use one baseline observation per subject and reject duplicates after baseline selection.

## Pipeline

```text
00_validate
  cross-sectional cohort validation
      ↓
01_atlas
  validate canonical 116-node atlas + ordering
      ↓
02_neuromaps_inventory
  query current neuromaps annotations + classify biological domains
      ↓
03_neuromaps_parcellated
  fetch selected maps and parcellate into canonical ROI space
      ↓
04_normative_features
  QC + map-wise standardization + feature manifest
      ↓
05_normative_layers
  construct domain similarity layers from multivariate normative profiles
      ↓
06_patient_inventory
  locate exactly one baseline input per subject/modality
      ↓
07_patient_layers
  validate matrices; construct profile-similarity layers where justified;
  retain scalar patient measures as node attributes
      ↓
08_layer_qc
  coverage masks + layer normalization
      ↓
09_multiplex
  patient + normative layer assembly; supra-adjacency for coupling sweep
      ↓
10_embeddings
  supra-spectral ROI embedding
      ↓
11_vulnerability
  case-control regional effects + disease-severity slopes
      ↓
12_stacking
  leakage-safe domain-specific base learners + spatially blocked meta-model
      ↓
13_resilience
  cross-fitted regional expected-vs-observed residual preservation
      ↓
14_ablation_nulls
  leave-one-domain-out ablation + Moran spatial null associations
      ↓
15_final
  master file/hash manifest
```

## Normative domains

The default neuromaps classifier searches for high-value domains discussed for this study:

- morphology / cortical thickness / surface area / expansion
- microstructure / myelin-related organization
- metabolism / perfusion / glucose / aerobic glycolysis / oxygen-related maps
- intersubject variability
- functional gradients / sensory-association hierarchy
- genomics / AHBA-derived gene components
- receptors and transporters
- cytoarchitecture / laminar or cell-density features
- developmental/evolutionary architecture

`02_neuromaps_inventory` does **not** blindly download everything. It first writes a complete inventory plus a curated candidate table. This is deliberate: the exact annotation list in neuromaps evolves over time.

## Patient input contract

The package starts from preprocessed / derived imaging data, not raw scanner files. The path patterns are configured under `patient_inputs.modalities`.

### Direct matrix modality

Examples: resting-state functional connectivity and DTI structural connectivity.

Accepted formats:

- `.npy`
- `.npz`
- labeled `.csv`
- labeled `.tsv`

The preferred format is a labeled TSV with the same 116 canonical labels on rows and columns. Unlabeled arrays are rejected by default.

### Node-profile modality

Examples: structural MRI regional measures and PET regional measures.

TSV/CSV must contain either `node_index` or `label`, followed by one or more numeric regional features.

If >=2 features are available per ROI, the package can build an ROI-profile similarity matrix. If only one feature is available, it remains a node attribute by default.

This is important for sMRI and FDG-PET: a single thickness or uptake value does not become an artificial connectivity matrix without an explicit methodological decision.

## Normative surface handling

For surface annotations, the package converts/uses data in **fsLR 32k** and obtains the Schaefer-100/17-network surface parcellation via `netneurotools`. Only the first 100 canonical cortical nodes are populated.

For MNI152 volumetric annotations, the actual merged 116-node NIfTI is used directly with `neuromaps.parcellate.Parcellater`, allowing valid cortical and subcortical extraction when the annotation has coverage.

## Setup

```bash
cd cross_sectional_multiplex_pack
conda env create -f environment.yml
conda activate multiplex
pip install -e .
```

Set the project root if it differs from the default:

```bash
export PROJECT_ROOT=/network/iss/levy/migliaccio/multiscale/paris_01
```

Before the first production run, edit `config/config.yaml` and set the **real patient derivative globs** for sMRI, fMRI, DTI and PET.

## Preflight

Run the non-destructive validation stages first:

```bash
bin/run_stage.sh 00_validate
bin/run_stage.sh 01_atlas
bin/run_stage.sh 02_neuromaps_inventory
bin/run_stage.sh 06_patient_inventory
```

Inspect:

```text
derivatives/multiplex_cross_sectional/00_validate/cross_sectional_cohort.tsv
derivatives/multiplex_cross_sectional/01_atlas/canonical_nodes.tsv
derivatives/multiplex_cross_sectional/02_neuromaps_inventory/neuromaps_core_candidates.tsv
derivatives/multiplex_cross_sectional/06_patient_inventory/patient_input_inventory.tsv
```

Do not launch the full run until these audits are correct.

## Local sequential run

```bash
bin/run_all.sh config/config.yaml
```

## SLURM chained run

The generic SLURM template deliberately does not hard-code a partition because cluster partition names are site-specific.

```bash
bin/submit_slurm_chain.sh config/config.yaml
```

Each job is submitted with `afterok` dependency on the previous stage.

## Important outputs

```text
00_validate/cross_sectional_cohort.tsv
01_atlas/canonical_nodes.tsv
02_neuromaps_inventory/neuromaps_core_candidates.tsv
03_neuromaps_parcellated/normative_features_raw.tsv
03_neuromaps_parcellated/parcellation_audit.tsv
04_normative_features/normative_features_z.tsv
04_normative_features/feature_manifest.tsv
05_normative_layers/*_similarity.npy
06_patient_inventory/patient_input_inventory.tsv
07_patient_layers/sub-*/ses-M000/
08_layer_qc/layer_qc.tsv
09_multiplex/sub-*/ses-M000/supra_omega-*.npy
10_embeddings/sub-*/ses-M000/roi_multiplex_embedding.tsv
11_vulnerability/vulnerability_maps_long.tsv
12_stacking/stacked_model_metrics.tsv
13_resilience/regional_resilience_crossfit.tsv
14_ablation_nulls/domain_ablation.tsv
14_ablation_nulls/spatial_null_associations.tsv
15_final/MASTER_ANALYSIS_MANIFEST.tsv
```

## Current assumptions that must be checked against the actual derivatives

Only one part of the package cannot be made dataset-specific without seeing the current derivative filenames: the four `patient_inputs.*.glob` patterns. Stage 06 exists specifically to expose this before any data are altered or modelled.

The code does not assume that fMRI exists for every subject. The complete-modality analysis can be defined by the audit table after file inventory.

## Tests

```bash
export PYTHONPATH=$PWD/src
pytest -q
```

The tests currently cover supra-adjacency construction, multiplex embedding dimensions, and baseline-only cross-sectional logic. Production-stage validators provide additional fail-fast checks for atlas integrity, matrix labels, dimensionality, and subject-session uniqueness.
