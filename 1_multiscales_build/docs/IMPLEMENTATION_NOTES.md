# Implementation notes

## What is fully implemented

- cross-sectional baseline cohort enforcement
- canonical 116-node atlas validation
- current neuromaps annotation inventory
- biological-domain classification from map descriptions
- volumetric neuromaps parcellation into the merged 116-node atlas
- surface neuromaps extraction in fsLR32k using Schaefer100/17N cortex
- explicit cortical-only coverage handling for surface maps
- normative feature matrix and provenance/audit tables
- normative biological similarity networks from multivariate domains
- patient matrix/profile discovery and audit
- canonical label reordering and matrix validation
- patient profile-to-similarity construction only when >=2 regional features exist
- preservation of single regional measurements as node attributes
- layer coverage masks and normalization
- supra-adjacency construction over patient + normative edge layers
- interlayer-coupling sweep
- supra-spectral multiplex ROI embedding
- regional case-control vulnerability maps
- regional disease-severity slopes
- leakage-safe nested/spatial domain stacking
- cross-fitted regional resilience targets
- leave-one-domain-out ablation
- neuromaps Moran spatial-null association testing for complete 116-node maps
- final cryptographic output manifest

## Deliberately not guessed

The package does not invent current patient derivative filenames. The sMRI/fMRI/DTI/PET globs in `config/config.yaml` are placeholders under `derivatives/multiplex_inputs/`. Stage 06 is an audit stage; update the four patterns to the real derivative tree before production.

The package also does not force sMRI or PET into edge matrices when only one scalar measurement per ROI is available. They remain node attributes. This is intentional and can be changed only through an explicit config decision.

## Cross-sectional boundary

This repository must not be reused for longitudinal trajectory modelling without creating a separate analysis branch. `analysis.design` is checked and must equal `cross_sectional`; baseline filtering is performed before subject-level modelling.
