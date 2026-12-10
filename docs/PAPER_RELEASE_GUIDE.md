# Paper V2.9 scientific workflow and source inventory

The independent entry point is the synthetic `build-static` example in README.
It needs no rescue archive, real models or private auditing tools. Use Python
3.11 and a regular-wheel install with the portable constraints. Original plots
also require `.[plot,geo,io]`; original Optuna procedures need `.[optimize,ml]`.
Geospatial native libraries and original shell/Slurm jobs may require Linux.
No scheduler is needed for the synthetic example or portable inference harness.

## Scientific and input/output contracts

1. WW-HYPE GeoData supplies `SUBID`, routing, area, land-cover and descriptor
   fields. The original `build-static` produces a SUBID-indexed NetCDF and
   structured topology QC. The synthetic fixture demonstrates the executable
   subset. The adapter preserves non-path static/mapping/QC parameters.
2. Original preprocessing constructs basin, initial-condition and dynamic
   descriptors from historical simulations and seasonal forecasts, joins station
   and SUBID keys, and uses the original hydrologically stratified station split.
   These steps need authorized inputs and original manifests/spatial resources;
   the static example does not reproduce them.
3. Keep FULL_PERIOD and PRE2006_B1 distinct, with one model per initialization
   month. B1 training covers 1990–2005 and verification 2006–2016 according to
   original eligibility, fold and boundary rules. Year labels alone do not
   reconstruct those rules. Do not regenerate assignments or substitute the
   earlier global trial-30 experiment. July FULL_PERIOD uses trial 36.
4. Model-side metadata, checked against Booster feature names, defines exact
   44-feature order: 45 requested candidates with only DoR excluded. The older
   43-feature monthly manifest is not a deployment schema. Never append/sort
   features or silently impute. Predictors must be numeric; raw `Streamflow`
   is finite nonnegative specific discharge in mm/day. Bind and review each
   predictor NaN mask before inference. No new scaler is introduced.
5. Target: `log1p(qobs) - log1p(qraw)`. Raw flow/model output are float32; the
   unchanged inverse evaluates in float64 with its original float32 upper clip,
   then returns float32. Flooring raises finite negative corrected discharge
   to zero and flags increases; exact zero does not activate a flag. Ensemble
   member correction uses the corrected physical mean shift, not log-residual
   addition to individual discharges.
6. Original predictor/reference Parquet keys are `continent`, `station_id`,
   `subid`, `init_time`, `valid_time`, `lead`. Null/duplicate keys, missing fields,
   infinities, changed order and incorrect family/month identities are rejected.
   Reference columns are `xgb_model_output`, `qbc_unfloored_specific_mmday`,
   `qbc_specific_mmday`, `prediction_floor_applied`; `split` preserves the original
   spatial holdout. Actual tables and fixed case selections remain private.

## Recovered procedures and safe execution boundaries

`RECOVERED_CODE_MANIFEST.json` records imported source/candidate digests and
path-only relocations. The source archive matches its independent preservation
checksum. Original bytes remain privately preserved. All 23 HydroBC modules
are unchanged.

`scripts/paper_workflows` contains monthly preparation, selection collection,
bundle assembly and evaluation procedures. `B1_final_*` preserves the final B1
experiment; `MPEM_temporal_*` and `C1b_final_*` together with `C1b_v2_*` document calibration work. The final spatial MPEM uses `C1b_v2_apply.py`; the earlier apply script is not the final result.
HGTE and older `revision_*` procedures are provenance/reference extensions,
not changes to the accepted core model or recommended default workflows.

Reviewed copies replace institutional ROOT defaults with `HYDROBC_WORKSPACE`;
relocated HOME roots use `HYDROBC_HOME`. These refer to an explicitly prepared
private workspace, never the read-only rescue collection. Original relative
run/config/dataset layouts still apply. These scripts can overwrite outputs,
create symlinks, train or invoke external commands. They document original
procedures; they do not authorize retraining/Optuna or provide a safe automatic
paper rerun. Original formulas, features, folds, parameters and trial selections
are unchanged. Full portable retraining remains unvalidated and needs original
private matrices/configs plus runtime/scheduler adaptation.

## Manuscript figures

The recovered V28 master/override pair matches the previously documented hashes.
V24's distinct master/override/renderer and helpers remain separately versioned.
V28's master lists Fig01–Fig12 and FigS01–FigS07; V24 handles a separate FigS08
workflow and interannual inputs. Matching figure numbers do not prove identical
scientific versions. Final V27 source mapping remains unresolved.

The manuscript has Fig01–Fig12 and FigS01–FigS08. Fig01/FigS01 require prior
artwork and are not independently regenerable. Historical rerendering used frozen processed inputs; later local strict validation recorded 15 pixel-identical and three near-identical independently rendered figures, with two artwork dependencies. This is not a new portable rendering claim. Original plotters take `--root`, `--run`, `--out`
and `--assets` as applicable. They retain original write behavior: use fresh
isolated destinations and inspect rendering QC. Their processed tables,
geometry, basemap and artwork dependencies are excluded from the export.

## Private inference evidence

Private tools under `scripts/release_v29` are optional internal tools. The
builder supports both the earlier 11-column registry and the actually recovered
20-column audit registry cross-checked against Stage 1D/1E. It binds original
source bytes, canonical metadata/trial sidecars, model hashes and sizes; it does
not manufacture an original registry. A separate `metadata_root` keeps generated
crosswalks outside immutable source inputs.

The controlled run checked all 48 original Stage 1F cases, two original summary
checks, eight recovery-member hashes and all 24 model/sidecar/trial identities,
then executed only the eight original January lead-0 cases. The sanitized
aggregate result is under `docs/validation/`. Private controls, case keys, model
hashes and feature vectors are never exported.

See `FINAL_WORKFLOW_MAP.md` for the December source recovery and manuscript
figure-number crosswalk.

The original clustering and split procedure is `scripts/paper_workflows/build_hydrocluster_split.py`.
Its display-label mapping is produced separately by `scripts/frozen_paper/v28/make_final_figure01_hydroclusters_v3.py`.
See the final workflow map for recorded parameter values and remaining checks.
