# V2.9 private release candidate — validation and remaining approvals

Candidate prepared 27 October 2026 on `codex/v29-private-release-candidate`.
This branch extends validated `fbb52f3` without reconciling the independent
paper-branch documentation commit or changing main. The intended publication
artifact is a fresh allowlisted export, not this private Git history.

## Completed real-model regression

Exactly one controlled native inference evaluated the original January Stage 1F
four-station lead-0 selection per experiment: FULL_PERIOD and PRE2006_B1.
Before inference, all 24 model SHA/size mappings, canonical ordered feature
schemas, metadata/trial sidecar hashes and original audit round counts were
checked; the Stage 1F container/provenance/eight source members, all 48 original
case audit records and the two verification-summary checks were authenticated.
All selected keys, spatial holdouts, temporal restrictions and required original
Parquet fields were checked. No row substitution, fitting or Optuna run occurred.

Both experiments passed with **exact equality** for model output, unfloored
discharge, final discharge and floor flags: maximum absolute and relative error
zero. The unchanged inference tolerance remained `atol=rtol=1e-5`; passing did
not require it. Input hashes were unchanged. Selected cases had zero predictor
NaNs and zero active floor flags, so this pilot does not establish real-data
coverage of those behaviors. The complete sanitized aggregate report is
`validation/frozen-january-compatibility.json`; private keys, values, weights,
model hashes and execution controls remain outside Git and the export.

Actual native runtime: Windows, Python 3.11.15, HydroBC 0.16.0, NumPy 2.4.6,
pandas 3.0.5, XGBoost 3.2.0, PyArrow 25.0.0. This is compatibility with a frozen
reference, **not reproduction of the Freja XGBoost 3.4.2 runtime**. All 23 original
core Git blobs match the original source snapshot. Existing Windows CRLF
checkout conversion is distinguished from original LF artifact hashes.

## Installation and engineering checks

A fresh Python 3.11 venv successfully installed the regular wheel and declared
dev/io/ml dependencies and passed `pip check`. Its newly downloaded pandas 3.1.0
DLL was then blocked by institutional Windows Application Control. No protection
was disabled. The real inference and local regression checks used the existing
compatible native environment after installing the updated regular wheel with
no dependency/base-environment changes. A successful resolver check alone is not
claimed as a successful clean scientific import.

The compatibility constraints specify pandas 3.0.5 and the verified XGBoost
3.2.0/PyArrow 25.0.0 baseline. Freja's archived version inventory is a reference,
not a cross-platform lock. Expanded code-only cross-platform CI results and final
local test totals are recorded below. No private data is supplied
to CI. Original numerical tests/expectations remain unchanged.

Original P1/P2/P2-C/P3 evidence remains valid within its scope: the previous
Ubuntu 24.04/Windows 2025 run `40572349702` passed all 130 tests, zero skips.
Local symlink tests require privileges absent on this institutional machine;
hosted cross-platform acceptance requires all four to execute. Local synthetic
TEMP/TMP may point to approved writable scratch without changing OS policy.

## Independent expanded engineering validation

Expanded independent CI completed successfully in a single attempt:
[GitHub Actions run 40594445230](https://github.com/gfnarvaezc/wwhype-hydrocluster-postprocessing/actions/runs/40594445230),
validated code commit `25ce2b11ee1a2526c75657d7723e5c0ea5b227ce`.

| Runner | Python | Tests | Subtests | Failures / skips |
| --- | --- | --- | --- | --- |
| Ubuntu 24.04 | 3.11.17 | 233 passed | 22 passed | 0 / 0 |
| Windows 2025 | 3.11.9 | 233 passed | 22 passed | 0 / 0 |

Both jobs passed fresh regular-wheel installation, `pip check`, installed
scientific/native imports and CLI help from an unrelated working directory,
all four actual symlink guards, native XGBoost JSON/TAR loading/prediction,
native PyArrow decoding, NETCDF4 direct/portable scientific comparisons and
Ruff/formatting. No research data, original models, custom secrets, caches or
artifact uploads were used. This was code-only validation; real frozen-model
inference remains the separate controlled Windows result above.

Both CI jobs resolved NumPy 2.4.6, pandas 3.0.5, xarray 2026.9.0, XGBoost 3.2.0,
PyArrow 25.0.0, scikit-learn 1.9.1, netCDF4 1.7.5.1.post1, libnetcdf 4.10.1,
HDF5 2.2.0 and pytest 9.1.1. Python patch versions differ between runners;
the tested contract is Python 3.11, not an identical native-build lockfile.
Local clean pandas DLL restrictions did not reproduce on the hosted Windows
runner. No security controls were altered and no workflow was rerun.

Local expanded checks: **229 passed, four symlink skips** (Windows privilege
error 1314), 22 subtests passed; zero numerical failures. The complete suite
collects 233 tests. Ruff and formatting checks pass for portable adapters,
tests and the four reviewed audit/export tools. The unchanged legacy Fig02
gate is not reformatted; original scientific modules/recovered code formatting
is deliberately preserved. Actionlint accepts the full new CI workflow.
All 30 recovered source pairs have identical non-path ASTs; seven plot/helper
files remain byte-identical and 23 workflows change only path-root expressions.
No real artifact or case-level value is used by the 233 synthetic tests.

## Final history-free export verification

The allowlisted export contains **92 source/documentation/example files plus
two generated release manifests**, with no Git metadata or inherited history.
The file-level manifest marks 30 recovered code files PENDING_REVIEW; restricted
data, real models, station records, geometry and artwork are excluded. A separate
private file-level inventory covers 1,505 preserved file/member records and is
not part of the candidate or Git.

A regular wheel was built from a disposable copy of that export. All 23 core
wheel modules match the original LF snapshot hashes. Installing that wheel in
the compatible isolated native runtime passed `pip check`, native imports and
CLI checks from an unrelated directory. The exported synthetic example ran in
a fresh isolated destination, passed structured QC and produced actual NETCDF4.
The full suite from a fresh export-derived Git checkout with no inherited
history passed 229 tests and 22 subtests, with only the same four local symlink
privilege skips. Hosted Linux/Windows provide the zero-skip results above.
The final follow-up changes after the validated code commit are documentation
and sanitized evidence only; no second Actions run is needed or triggered.

## Human approval before publication

1. Confirm author/license scope for the recovered experiment and V28/V24 plotting
   code marked PENDING_REVIEW in the file-level manifest. Confirm that any new
   basemap, geometry or artwork proposed for a later deposit has provider rights.
   The current export contains no such scientific resources or real weights.
2. Resolve the exact final V27 source identity and complete final 20-figure
   script/input/version crosswalk if the release is to claim complete paper
   rendering. Fig01/FigS01 require legacy artwork rights and cannot be claimed
   independently regenerated. The preserved V24/V28 sources do not fill a missing
   V27 identity by inference. Recover the exact V27 sources/crosswalk before the
   institutional access deadline if they are not already in another authorized
   preservation collection. No raw-hindcast-to-paper rerun is established.
3. Approve the exact clean export and final validation evidence for public
   software release; choose its target clean repository/default-branch CI trigger.
   Do not make the existing private repository/history public. Resolve any
   remaining expanded-CI/platform failures before calling it independently portable.
4. If real data/weights are to be distributed, approve a separate file-level
   provider/licensing decision and distribution plan. Otherwise state explicitly
   that only software/synthetic inputs are public. This is not a code-release
   blocker if the availability statement is honest and approved.
5. After rights, exact candidate and availability wording are approved, authorize
   publication/tagging and only then software/data DOI actions. Fill CITATION
   archive DOI/release date and paper availability URLs from actual published
   records; no placeholders are presented as active links.

No retraining, all-month real-model inference, full ensemble regeneration or
new paper-figure rendering was performed. Optional MPEM and B1's nonprospective
descriptor limitation remain explicit. The candidate's preserved historical
procedures are not a promise of full independent training reproduction.
