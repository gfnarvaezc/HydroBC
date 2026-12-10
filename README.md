# HydroBC — scientific software 0.16.0 / WW-HYPE paper V2.9

HydroBC provides hydrological descriptors and seasonal streamflow post-processing.
This clean repository has one new root history. It contains software, developer-
authorized paper workflows and synthetic examples; no research datasets or weights.
The repository is public. The copyright holder authorized MIT distribution of
the original software and recovered scientific procedures on 2026-12-10.
Dependencies retain their licenses; model and data rights remain separate.

## Install (Python 3.11, Windows or Linux)

Create an isolated environment: `python3.11 -m venv .venv` on Linux or
`py -3.11 -m venv .venv` on Windows. Use its Python without requiring activation:
`.venv/bin/python` on Linux, `.venv/Scripts/python.exe` on Windows.

```text
python -m pip wheel --no-deps --wheel-dir wheelhouse .
python -m pip install './wheelhouse/hydrobc-0.16.0-py3-none-any.whl[dev,io,ml]' -c environment/portable-python311.txt
python -m pip check
python -m hydrobc.cli --help
python -m hydrobc_portable.build_static --config examples/static-synthetic/paths.json
```

Replace `python` with the environment's executable. The example uses invented
GeoData only, refuses existing output destinations and inspects structured QC.
PASS/CHECK/FAIL are scientific QC states; a zero legacy exit code alone is insufficient.
Plotting adds `.[plot,geo,io]`. Shell/Slurm execution of old jobs requires Linux;
the synthetic/static and native inference interfaces support Windows and Linux.
Never disable institutional application controls to install or run native libraries.

## Models, data and scientific scope

The 24 original JSON models are planned for the combined Zenodo deposit:
12 FULL_PERIOD and 12 PRE2006_B1, one per initialization month. Acquisition links
and DOIs are **not yet issued**. See `docs/DATA_PACKAGES.json` for exact draft
package identities/status when finalized, and `docs/MODEL_FEATURE_CONTRACT.json`
for the authoritative ordered 44 predictors. Do not substitute an older 43-feature
manifest. Model/data rights are separate from the software MIT licence.

The native interface is `hydrobc_portable.model_bundle.load_bundle` / `predict`,
or `python -m hydrobc_portable.model_bundle --help`. Authenticate model/metadata
and input hashes before local inference; preserve feature order, month mapping,
units and approved missing masks. See `docs/OPERATIONAL_USE.md`.

Observed discharge, hindcasts, true residual/target fields, station-level test
subsets, private model weights and unapproved geometry are absent from Git/CI.
Exact original correction-output regression is distinct from observed-reference
skill recomputation: the latter still needs authorized Qobs. No full raw-hindcast-
to-paper end-to-end or independent retraining reproduction is claimed.
B1 uses some retrospective descriptors through 2022, so is not a fully prospective
production validation. MPEM is optional, not established as universally superior.

## Preserved scientific and engineering evidence

All 23 original scientific modules are unchanged. Original 44-feature order,
splits, formulas, training parameters and selected trials (July FULL trial 36)
are preserved. No training or Optuna rerun was performed for release preparation.
All 24 models matched 12,768 original holdout plus 1,044 active-floor cases exactly.
No real predictor-NaN cases were available; synthetic native tests cover them.
XGBoost 3.2.0 is a verified compatibility runtime, not Freja's reported 3.4.2.

Figures: 18 independently rendered, 15 pixel-identical; Fig07 differs by two
pixels and FigS03/FigS04 by one, each channel at most 1/255. Fig01/FigS01 remain
source-artwork dependencies. Final V27 source identity is unresolved; its original
coordinate input is authenticated. See the 20-row status under docs/validation/final.

Accepted code-only CI on 2026-12-10: 243 tests per OS on Ubuntu/Windows, zero
failures or skips (runs 48531815486 and 48532634735, scientific commit 704bf165). The retained
CI is manual-only, SHA-pinned, read-only and synthetic-only, with no caches,
uploads, private data, custom secrets or automatic publishing. Subsequent rights and publication-status changes are documentary only.

## Paper workflows and citation

`scripts/paper_workflows` preserves 28 final/optional/reference procedures;
`scripts/frozen_paper` preserves ten plotting and QC helpers. The prior 94-file export and the checksum-verified December recovery
are their authorities. Only reviewed path roots were relocated; scientific ASTs and
legacy selections are preserved. Set `HYDROBC_HOME` and `HYDROBC_WORKSPACE` to
authorized local roots for legacy workflows. These scripts may train, overwrite
outputs or evaluate restricted data: inspect them first; they are not demo commands.
Use fresh isolated destinations and original inputs. Do not execute training as
part of an inference or publication smoke test. The earlier exporter/manifest
retains its historical pending-author labels; the later owner permission and
code-rights review are recorded separately in `docs/RECOVERED_CODE_RIGHTS_DECISION.json`.

Use CITATION.cff for software 0.16.0; cite the paper separately. No software or
data DOI is invented. A single versioned Zenodo record is planned for code, models, shareable paper
resources and one authorized catchment demonstration; per-file rights remain
separate. No DOI has been issued.

## Final scientific source recovery — 2026-12-10

The spatial MPEM implementation is `C1b_v2_apply.py`, not the earlier
`C1b_final_apply_scale.py`. Use the V2 configuration and summary with the
original OOF lead-factor procedure. The original LOYO table producer is
`make_paper_figures_ml_mpem.py::fig_s4_anomaly`; final Figure 4 reads its
`anomaly_LOYO_ubRMSE_by_group.parquet`. V28 coordinate recovery and QC are
included alongside the frozen renderers. See `docs/FINAL_WORKFLOW_MAP.md`.
The six new files retain original source/AST provenance. Owner MIT authorization
is recorded; complete clean-room execution remains pending.

## Hydrological regionalization source

`source/hydrobc/signatures.py` and the `build-historical` command compute
simulated signatures. `scripts/paper_workflows/build_hydrocluster_split.py`
preserves the original median imputation, standardization, KMeans selection
and 80/20 plus five-fold assignment workflow. Figure 1's presentation-only
cluster relabeling is in `scripts/frozen_paper/v28/make_final_figure01_hydroclusters_v3.py`.
Set `HYDROBC_HOME` to an isolated local workspace with the original relative
layout, and `HYDROBC_SHAPE_ROOT` to authorized geometries for the figure script.
These original workflows write outputs and require authorized inputs; do not
regenerate assignments in the archived training dataset. They are not yet
independently rerun with the original data. See docs/FINAL_WORKFLOW_MAP.md.
