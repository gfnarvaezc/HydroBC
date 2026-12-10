# Final paper workflow map — December 10, 2026

Private publication candidate. No model formulas, existing scientific core,
trained weights, fold assignments, parameters or selected trials changed.

| Stage | Authoritative source |
| --- | --- |
| Hydrological predictors and training | source/hydrobc/; final-monthly procedures in scripts/paper_workflows/; original frozen configurations and selected trials |
| Temporal experiment | B1_final_* (PRE2006_B1), distinct from FULL_PERIOD |
| Spatial MPEM | C1b_final_monthly_oof.py and C1b_final_derive_scales.py, then C1b_v2_prepare_config.py, C1b_v2_apply.py and C1b_v2_summary.py |
| Temporal MPEM | MPEM_temporal_*.py |
| LOYO input for manuscript Figure 4 | make_paper_figures_ml_mpem.py::fig_s4_anomaly; anomaly_LOYO_ubRMSE_by_group.parquet |
| Final spatial map | frozen_paper/v28/recover_spatial_metadata_v28.py, V28 master/override renderer restricted to Fig07, then qc_spatial_v28.py |
| Remaining figures | archived V24/V28 renderer sources; V24 handles interannual figures and S08 |

Do not use C1b_final_apply_scale.py as the final spatial MPEM. The frozen
renderer reads C1b_final_monthly_spread_calibration/mean_preserving_v2/evaluation.
Final artwork archive WW_HYPE_FIGURES_FINAL_V28 was checked against the manuscript:
20/20 decoded PDF graphic streams matched. Archived Fig09 corresponds to manuscript
Fig8; archived Fig08 to manuscript Fig9. Fig01 and FigS01 retain source-artwork
dependencies; exact V27 source identity remains unresolved.

Six recovered scripts were sourced from the preserved Freja archive SHA-256
7c41c04aeed414b5fed82d5ed7e66eb387ebabade61ee876e573de387897d86c.
Their candidate hashes and original hashes are recorded in RECOVERED_CODE_MANIFEST.json.
Three C1b_v2 scripts differ only in ROOT path expression; the other three are
byte-identical. All six were checked for syntax and source/AST agreement in the
December recovery; synthetic spatial MPEM and LOYO tests passed. No original
research inputs were available for new end-to-end execution. New code rights
review remains pending before public visibility. The October rights decision
applies to the original 30 recovered procedures, not automatically to the new six.

Historical evidence: 24 models matched 13,812 archived holdout/floor predictions;
15 independently rendered figures were pixel-identical, three near-identical,
two artwork dependencies. These historical tests were not repeated here.
A complete independent retraining or raw-hindcast-to-paper run is not established.
The final deposit requires the original model bytes, frozen configs, MPEM factors,
processed tables/geometry where authorized, and one approved catchment fixture.
Use isolated output paths; historical scripts can overwrite outputs and train.
No automatic publication or rerun is authorized by this document.

## Regionalization source recovery

The frozen model-source snapshot contains `build_hydrocluster_split.py` (original
Git blob 2c241dcec15e124857553ed3477a4416517e1694), now in `scripts/paper_workflows/`.
It computes KMeans on the 15 simulated signatures after median imputation and
StandardScaler, selects k=15..25 by silhouette (sample up to 5,000; seed 42), uses
n_init=20 and max_iter=500, then assigns an approximately 20% within-cluster
outer test and five development folds. Archived split metadata records 11,364
stations, selected k=15, silhouette 0.15907737767801 and global test fraction
0.20001759943681802. This is historical metadata, not a new experiment.
The original V3 Figure 1 producer (Git blob 849270128ea50b8c2b05bef93142a05d3e9f3739)
is included separately; it derives display labels without refitting KMeans.
Its geometry root is configured by `HYDROBC_SHAPE_ROOT`. Both scripts use
`HYDROBC_HOME` for their original relative workspace layout. Reverse substitution
of only the path expressions reproduces the retrieved source text exactly.
No observed discharge, station assignment table or geometry was copied.
Original data, ordering, environment and frozen mapping must be checked before
claiming identical cluster/split or Figure 1 regeneration. Figure S1 upstream
source remains unresolved. Rights clearance remains required for eight December
recovered scripts in addition to the earlier recorded approval scope.
