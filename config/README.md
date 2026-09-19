# Configuration notes

This package is **cross-sectional by design**. The default baseline is `M000`, and the pipeline rejects repeated subject-session rows when `baseline_only: true`.

The canonical atlas is **Schaefer-100 (17 networks) + Tian S1 (16 subcortical parcels) = 116 nodes**. Do not change the node ordering after stage 01. All matrices are reindexed to the atlas lookup and validated against it.

Patient input globs are intentionally configurable because the current derivative filenames differ by preprocessing branch. Stage 06 inventories the files and writes an audit table before any modelling starts.
