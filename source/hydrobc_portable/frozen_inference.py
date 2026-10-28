"""Local-only, hash-bound frozen January regression. No training or extraction."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import stat
import tarfile
import zipfile
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from hydrobc.training import _prediction_from_model_output, apply_prediction_floor

KEYS = ["continent", "station_id", "subid", "init_time", "valid_time", "lead"]
VALUES = ["xgb_model_output", "qbc_unfloored_specific_mmday", "qbc_specific_mmday"]
FLAGS = "prediction_floor_applied"
MAX_BYTES = 256 * 1024 * 1024
ATOL = RTOL = 1e-5


class ContractError(ValueError):
    """A static, non-sensitive validation diagnostic safe for CLI output."""


def require(condition, message):
    if not condition:
        raise ContractError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=unique)


def no_links(path):
    """Inspect existing ancestors before resolving; reject Windows reparse points too."""
    path = Path(os.path.abspath(path))
    for part in [*reversed(path.parents), path]:
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        require(
            not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400),
            "Linked/reparse-point paths are refused",
        )
    return path.resolve()


def overlaps(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def member_name(name):
    require(isinstance(name, str) and bool(name), "Missing archive member name")
    require(
        not name.startswith("/")
        and "\\" not in name
        and not PureWindowsPath(name).drive
        and all(p not in {"", ".", ".."} for p in name.rstrip("/").split("/")),
        "Unsafe archive member name",
    )
    return name


def artifact(root, spec):
    """Read a reviewed regular file/member into bounded memory; never extract."""
    relative = member_name(spec["path"])
    path = no_links(root / relative)
    require(path.is_relative_to(root) and path.is_file(), "Input outside approved root or absent")
    size = path.stat().st_size
    # Archives can be large; hash their compressed bytes without retaining them.
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    require(h.hexdigest() == spec["sha256"], "Input SHA-256 mismatch")
    if "member" not in spec:
        require(size == spec["size_bytes"] and size <= MAX_BYTES, "Input size mismatch/limit")
        data = path.read_bytes()
        require(digest(data) == spec["sha256"], "Input changed during read")
        return data, path
    target = member_name(spec["member"])
    require(0 < spec["member_size_bytes"] <= MAX_BYTES, "Member size limit")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            names = [member_name(e.filename) for e in entries]
            require(len(set(names)) == len(names), "Duplicate archive members")
            require(
                all(
                    stat.S_IFMT(e.external_attr >> 16) in {0, stat.S_IFREG, stat.S_IFDIR}
                    for e in entries
                ),
                "Nonregular ZIP member",
            )
            entry = archive.getinfo(target)
            require(not entry.is_dir(), "Requested member is not regular")
            require(entry.file_size == spec["member_size_bytes"], "Member size mismatch")
            with archive.open(entry) as handle:
                data = handle.read(MAX_BYTES + 1)
    else:
        with tarfile.open(path, "r:*") as archive:
            entries = archive.getmembers()
            names = [member_name(e.name) for e in entries]
            require(len(set(names)) == len(names), "Duplicate archive members")
            require(all(e.isfile() or e.isdir() for e in entries), "Nonregular TAR member")
            entry = archive.getmember(target)
            require(entry.isfile(), "Requested member is not regular")
            require(entry.size == spec["member_size_bytes"], "Member size mismatch")
            with archive.extractfile(entry) as handle:
                data = handle.read(MAX_BYTES + 1)
    require(len(data) == spec["member_size_bytes"], "Member length mismatch")
    require(digest(data) == spec["member_sha256"], "Member SHA-256 mismatch")
    return data, path


def schema(metadata, expected):
    features = metadata["features"]
    requested = metadata["requested_features"]
    require(
        len(features) == len(set(features)) == 44
        and features == expected
        and all(isinstance(f, str) for f in features),
        "Ordered 44-feature schema mismatch",
    )
    require(
        len(requested) == len(set(requested)) == 45
        and requested.count("DoR") == 1
        and [f for f in requested if f != "DoR"] == features
        and metadata["diagnostics"]["excluded_all_missing_features"] == ["DoR"],
        "Requested/excluded feature contract mismatch",
    )
    require(metadata["target_mode"] == "log_residual", "Target mode mismatch")
    require(
        metadata["params"]["objective"] == "reg:pseudohubererror"
        and metadata["diagnostics"]["objective"] == "reg:pseudohubererror",
        "Objective mismatch",
    )
    require("Streamflow" in features, "Raw specific discharge feature absent")
    return features


def normalize_keys(frame):
    require(frame.columns.is_unique, "Duplicate table columns")
    require(all(k in frame for k in KEYS), "Missing case keys")
    frame = frame.copy()
    require(not frame[KEYS].isna().any().any(), "Null case keys")
    for key in ("init_time", "valid_time"):
        frame[key] = pd.to_datetime(frame[key], errors="raise")
        require(frame[key].dt.tz is None, "Timezone convention requires review")
    for key in ("station_id", "subid", "lead"):
        values = pd.to_numeric(frame[key], errors="raise")
        require(
            not pd.api.types.is_bool_dtype(values.dtype)
            and np.isfinite(values).all()
            and (values == np.floor(values)).all(),
            "Invalid keys",
        )
        frame[key] = values.astype("int64")
    require(not frame.duplicated(KEYS).any(), "Duplicate case keys")
    return frame


def select_cases(frame, spec):
    frame = normalize_keys(frame)
    chosen = normalize_keys(pd.DataFrame(spec["case_keys"]))
    require(len(chosen) == 4, "Pilot requires exactly four fixed cases per experiment")
    wanted = pd.MultiIndex.from_frame(chosen[KEYS])
    indexed = frame.set_index(KEYS)
    require(wanted.isin(indexed.index).all(), "Approved cases missing")
    selected = indexed.loc[wanted].reset_index()
    require(
        (selected.continent == "ice-greenland").all()
        and selected.station_id.nunique() == 4
        and (selected.lead == 0).all()
        and (selected.init_time.dt.month == 1).all(),
        "Pilot station/month/lead scope mismatch",
    )
    year = 1990 if spec["experiment"] == "FULL_PERIOD" else 2006
    require((selected.init_time.dt.year == year).all(), "Pilot initialization year mismatch")
    require(selected.init_time.nunique() == 1, "Multiple pilot initializations")
    require(
        (selected.valid_time.dt.to_period("M") == selected.init_time.dt.to_period("M")).all(),
        "Verification month/lead mismatch",
    )
    if spec["experiment"] == "PRE2006_B1":
        require(
            (selected.valid_time >= pd.Timestamp("2006-01-01")).all()
            and (selected.valid_time < pd.Timestamp("2017-01-01")).all(),
            "B1 verification outside temporal holdout",
        )
    require(
        (selected[spec["holdout_column"]] == spec["holdout_value"]).all(),
        "Spatial holdout mismatch",
    )
    return selected


def predictors(frame, features, expected_mask):
    require(all(f in frame for f in features), "Missing predictor")
    matrix = frame.loc[:, features].copy()
    require(list(matrix.columns) == features, "Predictor order mismatch")
    require(
        all(
            pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t)
            for t in matrix.dtypes
        ),
        "Nonnumeric predictor dtype",
    )
    values = matrix.to_numpy(dtype=np.float64)
    require(not np.isinf(values).any(), "Infinite predictor")
    require(
        digest(np.isnan(values).astype("uint8").tobytes()) == expected_mask,
        "Unapproved predictor missing-value mask",
    )
    raw = matrix["Streamflow"].to_numpy(dtype=np.float32)
    require(np.isfinite(raw).all() and (raw >= 0).all(), "Invalid raw specific discharge")
    return matrix


def scientific_outputs(raw, model_output):
    model_output = np.asarray(model_output, dtype=np.float32)
    require(
        model_output.shape == raw.shape and np.isfinite(model_output).all(),
        "Nonfinite/invalid model output",
    )
    before = _prediction_from_model_output(raw, model_output, "log_residual")
    after, _, flags = apply_prediction_floor(before, pd.DataFrame(index=range(len(raw))))
    return dict(zip([*VALUES, FLAGS], [model_output, before, after, flags], strict=True))


def compare(outputs, reference, columns):
    require(set(columns) == {*VALUES, FLAGS}, "Incomplete reference-column mapping")
    result = {}
    for name in [*VALUES, FLAGS]:
        expected = reference[columns[name]].to_numpy()
        actual = outputs[name]
        require(
            expected.shape == actual.shape and np.isfinite(expected).all(),
            "Invalid frozen reference values",
        )
        if name == FLAGS:
            require(np.isin(expected, [0, 1]).all(), "Invalid reference floor flags")
            exact = bool(np.array_equal(actual, expected))
            result[name] = {"exact": exact, "within_tolerance": exact}
        else:
            error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                relative = error / np.abs(expected)
            relative = np.where(error == 0, 0.0, relative)
            relative_defined = bool(np.isfinite(relative).all())
            result[name] = {
                "exact": bool(np.array_equal(actual, expected)),
                "within_tolerance": bool(np.allclose(actual, expected, atol=ATOL, rtol=RTOL)),
                "max_absolute_error": float(error.max()),
                "max_relative_error": float(relative.max()) if relative_defined else None,
                "relative_error_defined": relative_defined,
                "zero_reference_disagreements": int(np.sum((expected == 0) & (error != 0))),
            }
    status = "PASS"
    if not all(r["within_tolerance"] for r in result.values()):
        status = "FAIL"
    elif not all(r["exact"] for r in result.values()):
        status = "REVIEW_REQUIRED"
    return {
        "status": status,
        "comparisons": result,
        "floor_activations": int(np.sum(outputs[FLAGS])),
    }


def load_model(data, features, rounds):
    import xgboost as xgb

    model = xgb.XGBRegressor()
    model.load_model(bytearray(data))
    booster = model.get_booster()
    require(
        booster.feature_names == features and booster.num_features() == 44,
        "Booster feature names/order mismatch",
    )
    require(booster.num_boosted_rounds() == rounds, "Boosting-round mismatch")
    config = json.loads(booster.save_config())
    require(
        config["learner"]["objective"]["name"] == "reg:pseudohubererror",
        "Booster objective mismatch",
    )
    return model


def table(data, columns):
    # Only reviewed Parquet columns are decoded; observation targets are never requested.
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(data), columns=list(dict.fromkeys(columns))).to_pandas()


def validate_identity(spec, record):
    """Bind a pilot to an independently reviewed registry row, not a directory label."""
    require(
        spec["experiment"] == record["experiment"]
        and spec["initialization_month"] == record["initialization_month"] == 1,
        "Registry family/month identity mismatch",
    )
    require(
        spec["selected_trial"] == record["selected_trial"]
        and spec["boosting_rounds"] == record["boosting_rounds"]
        and spec["features"] == record["features"],
        "Registry trial/round/schema mismatch",
    )
    for role in ("model", "metadata"):
        candidate = spec[role]
        expected = record[role]
        require(candidate == expected, "Registry artifact identity mismatch")


def metadata_root(root, manifest):
    """Keep generated audit inputs outside an immutable rescue collection."""
    if "metadata_root" not in manifest:
        return root
    candidate = Path(manifest["metadata_root"])
    require(candidate.is_absolute(), "Metadata root must be native absolute")
    candidate = no_links(candidate)
    require(candidate.is_dir() and not overlaps(candidate, root), "Metadata/input overlap")
    checkout = no_links(Path(manifest["repository_root"]))
    require(not overlaps(candidate, checkout), "Metadata must stay outside checkout")
    return candidate


def read_registry(root, manifest):
    """Verify original register bytes and the reviewed 24-row portable crosswalk.

    The crosswalk's source binding is checked, but its transcription must be
    independently reviewed against the original register before authorization.
    All 24 canonical sidecars are hashed and schema-checked, without inference.
    """
    source, source_path = artifact(root, manifest["registry_source"])
    data, crosswalk_path = artifact(metadata_root(root, manifest), manifest["registry_crosswalk"])
    crosswalk = read_json(data)
    require(
        crosswalk["source_registry_sha256"] == digest(source), "Original registry binding mismatch"
    )
    rows = crosswalk["models"]
    require(len(rows) == 24, "Registry must contain exactly 24 models")
    identities = {(r["experiment"], r["initialization_month"]) for r in rows}
    require(
        identities == {(f, m) for f in ("FULL_PERIOD", "PRE2006_B1") for m in range(1, 13)},
        "Registry family/month coverage mismatch",
    )
    for role in ("model", "metadata"):
        require(
            len({(r[role]["path"], r[role].get("member")) for r in rows}) == 24,
            "Registry reuses artifact identities",
        )
    paths = {source_path, crosswalk_path}
    canonical = manifest["canonical_metadata_tar"]
    for row in rows:
        spec = row["metadata"]
        require(
            spec["path"] == canonical["path"]
            and spec["sha256"] == canonical["sha256"]
            and "member" in spec,
            "Canonical metadata TAR binding mismatch",
        )
        raw, path = artifact(root, spec)
        paths.add(path)
        schema(read_json(raw), row["features"])
    return {(r["experiment"], r["initialization_month"]): r for r in rows}, paths


def validate_stage1f(root, manifest, specs):
    source, source_path = artifact(root, manifest["stage1f_source"])
    data, crosswalk_path = artifact(metadata_root(root, manifest), manifest["stage1f_crosswalk"])
    audit = read_json(data)
    require(audit["source_stage1f_sha256"] == digest(source), "Stage 1F source binding mismatch")
    for spec in specs:
        verified = normalize_keys(pd.DataFrame(audit["verified_keys"][spec["experiment"]]))
        require(len(verified) == 24, "Stage 1F requires 24 original verified keys per experiment")
        allowed = pd.MultiIndex.from_frame(verified[KEYS])
        chosen = pd.MultiIndex.from_frame(normalize_keys(pd.DataFrame(spec["case_keys"]))[KEYS])
        require(chosen.isin(allowed).all(), "Pilot keys were not verified in Stage 1F")
    return {source_path, crosswalk_path}


def prepare(root, spec):
    payload = {}
    paths = set()
    for role in ("model", "metadata", "cases", "reference"):
        payload[role], path = artifact(root, spec[role])
        paths.add(path)
    metadata = read_json(payload["metadata"])
    features = schema(metadata, spec["features"])
    case_columns = [*KEYS, spec["holdout_column"], *features]
    reference_columns = [*KEYS, spec["holdout_column"], *spec["reference_columns"].values()]
    cases = select_cases(table(payload["cases"], case_columns), spec)
    references = select_cases(table(payload["reference"], reference_columns), spec)
    require(cases[KEYS].equals(references[KEYS]), "Reference key alignment mismatch")
    matrix = predictors(cases, features, spec["missing_mask_sha256"])
    model = load_model(payload["model"], features, spec["boosting_rounds"])
    return model, matrix, references, paths


def run(manifest_path, manifest_sha256, approved=False):
    require(
        approved and not os.environ.get("GITHUB_ACTIONS") and not os.environ.get("CI"),
        "Requires explicit approved local execution; CI is refused",
    )
    repository = Path(__file__).resolve().parents[2]
    # Locate the checkout when installed; callers must explicitly bind its root too.
    manifest_path = no_links(Path(manifest_path))
    control = manifest_path.read_bytes()
    require(digest(control) == manifest_sha256, "Control manifest SHA-256 mismatch")
    manifest = read_json(control)
    require(manifest["schema_version"] == 1, "Unknown control schema")
    require(
        all(
            Path(manifest[k]).is_absolute()
            for k in ("repository_root", "private_root", "report_directory")
        ),
        "Control roots must be native absolute paths",
    )
    checkout = no_links(Path(manifest["repository_root"]))
    require((checkout / ".git").exists(), "Repository root must identify the checkout")
    root = no_links(Path(manifest["private_root"]))
    destination = no_links(Path(manifest["report_directory"]))
    for private in (manifest_path, root, destination):
        require(
            not overlaps(private, checkout) and not overlaps(private, repository),
            "Private artifacts/reports must stay outside the code tree",
        )
    require(root.is_dir() and not overlaps(root, destination), "Input/output overlap")
    require(not destination.exists() and destination.parent.is_dir(), "Report root must be fresh")
    specs = manifest["experiments"]
    require(
        len(specs) == 2 and {s["experiment"] for s in specs} == {"FULL_PERIOD", "PRE2006_B1"},
        "Exactly the two January experiments are required",
    )
    require(
        all(type(s["selected_trial"]) is int and s["selected_trial"] >= 0 for s in specs),
        "Original selected-trial binding is required",
    )
    registry, registry_paths = read_registry(root, manifest)
    stage1f_paths = validate_stage1f(root, manifest, specs)
    for spec in specs:
        identity = (spec["experiment"], spec["initialization_month"])
        require(identity in registry, "Pilot missing from registry")
        validate_identity(spec, registry[identity])
    prepared = [prepare(root, spec) for spec in specs]  # Validate both before prediction.
    paths = {manifest_path, *registry_paths, *stage1f_paths}.union(*(item[3] for item in prepared))

    def hashes():
        results = {}
        for path in paths:
            no_links(path)
            h = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                    h.update(block)
            results[path] = h.hexdigest()
        return results

    before = hashes()
    require(before[manifest_path] == manifest_sha256, "Control changed during preparation")
    for role in (
        "registry_source",
        "registry_crosswalk",
        "canonical_metadata_tar",
        "stage1f_source",
        "stage1f_crosswalk",
    ):
        base = metadata_root(root, manifest) if role.endswith("crosswalk") else root
        path = no_links(base / manifest[role]["path"])
        require(before[path] == manifest[role]["sha256"], "Audit input changed during preparation")
    for spec in specs:
        for role in ("model", "metadata", "cases", "reference"):
            path = no_links(root / spec[role]["path"])
            require(before[path] == spec[role]["sha256"], "Input changed during preparation")
    reports = []
    try:
        for spec, (model, matrix, reference, _) in zip(specs, prepared, strict=True):
            outputs = scientific_outputs(
                matrix.Streamflow.to_numpy(dtype=np.float32), model.predict(matrix)
            )
            report = compare(outputs, reference, spec["reference_columns"])
            report.update(
                experiment=spec["experiment"],
                model_sha256=spec["model"].get("member_sha256", spec["model"]["sha256"]),
                metadata_sha256=spec["metadata"].get("member_sha256", spec["metadata"]["sha256"]),
                selected_trial=spec["selected_trial"],
                boosting_rounds=spec["boosting_rounds"],
                cases=len(matrix),
                feature_count=len(matrix.columns),
                feature_order_sha256=digest(json.dumps(list(matrix.columns)).encode()),
                feature_dtypes=[str(dtype) for dtype in matrix.dtypes],
                predictor_nan_count=int(matrix.isna().sum().sum()),
            )
            reports.append(report)
    finally:
        require(hashes() == before, "Input integrity changed during inference")
    status = (
        "FAIL"
        if any(r["status"] == "FAIL" for r in reports)
        else "REVIEW_REQUIRED"
        if any(r["status"] == "REVIEW_REQUIRED" for r in reports)
        else "PASS"
    )
    versions = {
        name: importlib.metadata.version(name)
        for name in ("hydrobc", "numpy", "pandas", "xgboost", "pyarrow")
    }
    report = {
        "status": status,
        "scope": "January ensemble-mean frozen regression only",
        "control_sha256": manifest_sha256,
        "input_hashes_unchanged": True,
        "input_sha256": sorted(set(before.values())),
        "atol": ATOL,
        "rtol": RTOL,
        "python": platform.python_version(),
        "platform": platform.system(),
        "versions": versions,
        "experiments": reports,
    }
    no_links(destination)
    destination.mkdir()  # Exclusive claim; do not reuse even an empty previous destination.
    with (destination / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--approved-local-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run(args.manifest, args.manifest_sha256, args.approved_local_run)
    except Exception as exc:
        # Parser/library errors can contain private paths, values and identifiers.
        message = str(exc) if isinstance(exc, ContractError) else type(exc).__name__
        print(f"FAIL: {message}; inspect privately; no case values logged")
        return 2
    print(report["status"])
    return {"PASS": 0, "FAIL": 1, "REVIEW_REQUIRED": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
