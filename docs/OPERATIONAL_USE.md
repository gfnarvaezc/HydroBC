# Frozen operational-use contract

Start with authenticated original basin mappings, catchment IDs and units.
Build static/topological descriptors using `hydrobc build-static`, historical
simulation signatures and forecast-aligned initial conditions with unchanged
HydroBC modules. Historical/preprocessing inputs are provider-gated. The native
deployment adapter does not invent missing descriptors or rebuild them from
ensemble means. The SMHI-pending package contains the actual available inputs
and an explicit coverage/missing-input report; consult that report first.

Route initialization month 1–12 to that exact monthly FULL_PERIOD or PRE2006_B1
bundle. Use the 44 names in MODEL_FEATURE_CONTRACT.json in their exact order;
DoR was excluded from the 45 requests. Raw Streamflow is specific discharge in
mm/day, finite and nonnegative. Preserve other predictor NaNs only with an
explicitly reviewed mask; reject infinities, missing/duplicate/null keys and
month/lead/family mismatch. B1 verification must remain within 2006–2016.

The original target is log1p(Qobs)-log1p(Qraw). Invoke the unchanged core inverse
and float32/float64 behavior, then floor at zero; flags mark finite increases,
not exact zero. For raw 25-member corrections, the original training module adds
the physical **unfloored corrected mean minus raw mean** shift to each member,
then floors members separately. Do not add log residuals to members or use the
floored mean shift. Keep original member IDs, dates, leads, SUBIDs and mm/day units.

Predicting correction outputs requires no Qobs. Recomputing frozen observed-
reference metrics requires authorized observations; no observation/true-target
or invertible residual dataset is distributed here. Evaluation-only catchments
do not recreate training, and no retraining is needed to load frozen models.

Use Python 3.11 / XGBoost 3.2.0 / PyArrow 25.0.0 for the tested compatibility
baseline; Freja 3.4.2 is not claimed reproduced. Different inputs, basin mappings,
historical periods, feature engineering, forecast versions or climates require
independent scientific validation. B1 is retrospective in the documented sense.
No universal operational skill or superiority of optional MPEM is established.
