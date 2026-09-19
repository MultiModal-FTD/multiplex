# Data contract

## Canonical nodes

All ROI-level patient data must map to the exact `canonical_nodes.tsv` emitted by stage 01.

- nodes 1–100: Schaefer2018, 100 parcels, 17 networks
- nodes 101–116: Tian S1, 16 subcortical parcels

No Yeo-network averaging is performed.

## Matrix TSV example

```text
label<TAB>ROI_001<TAB>ROI_002<...>
ROI_001<TAB>0<TAB>0.2<...>
ROI_002<TAB>0.2<TAB>0<...>
...
```

Row and column labels must be identical as sets to the canonical lookup. The loader reorders them into canonical order after validating exact membership.

## Node-profile TSV example

```text
node_index<TAB>label<TAB>thickness<TAB>surface_area<TAB>volume
1<TAB>...<TAB>...<TAB>...<TAB>...
...
116<TAB>...<TAB>...<TAB>...<TAB>...
```

A single numeric column remains a node attribute. Two or more numeric regional features permit profile-similarity construction.

## Cross-sectional cohort

The phenotype table is filtered to `Session == M000` by default. The resulting subject column must be unique. Longitudinal rows are not used by this package.
