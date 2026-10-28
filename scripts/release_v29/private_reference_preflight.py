"""Manual local metadata inventory only. No dataset extraction or inference (stdlib)."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
import tarfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath

MAX_MEMBERS = 200_000
MAX_METADATA = 1024 * 1024
FAMILIES = ("FULL_PERIOD", "PRE2006_B1")
KEYS = ("continent", "station_id", "subid", "init_time", "valid_time", "lead")


class PreflightError(ValueError):
    """Static diagnostic codes only; never embed private source values."""


def check(ok, code):
    if not ok:
        raise PreflightError(code)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_read(data):
    def unique(items):
        result = {}
        for key, value in items:
            check(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=unique)


def local(path):
    path = Path(os.path.abspath(path))
    for part in [*reversed(path.parents), path]:
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        check(
            not stat.S_ISLNK(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 0x400),
            "LINK_OR_REPARSE_POINT",
        )
    return path.resolve()


def safe_name(name):
    return (
        isinstance(name, str)
        and bool(name)
        and len(name) <= 4096
        and not name.startswith("/")
        and "\\" not in name
        and not PureWindowsPath(name).drive
        and all(p not in {"", ".", ".."} for p in name.rstrip("/").split("/"))
    )


def stage(name):
    f = bool(re.search(r"stage[ _-]*1[ _-]*f(?:[^a-z0-9]|$)", name, re.I))
    g = bool(re.search(r"stage[ _-]*1[ _-]*g(?:[^a-z0-9]|$)", name, re.I))
    return "AMBIGUOUS" if f and g else "1F_NAME_HINT" if f else "1G_NAME_HINT" if g else "GENERIC"


def roles(name):
    text = name.lower()
    found = []
    for role, tokens in {
        "selection_or_verification_metadata": (
            "selection",
            "case_keys",
            "audit",
            "summary",
            "report",
        ),
        "predictor_parquet_name_candidate": ("ml_ensemble_mean", "predictor", "training"),
        "reference_parquet_name_candidate": ("prediction", "verification", "evaluation"),
        "source_or_configuration": (".py", ".sbatch", ".sh", ".yaml", ".yml"),
        "model_registry_or_sidecar_name_candidate": (
            "registry",
            "sidecar",
            "metadata.json",
            "stage1d",
        ),
        "nested_archive_not_inspected": (".tar", ".tgz", ".zip"),
    }.items():
        if any(t in text for t in tokens):
            if "parquet" in role and not text.endswith(".parquet"):
                continue
            found.append(role)
    if stage(name) != "GENERIC":
        found.append("stage_named_candidate")
    return found


def headers(path):
    """Yield headers only. Compressed TAR traversal still decompresses discarded bytes."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            check(len(archive.infolist()) <= MAX_MEMBERS, "MEMBER_COUNT_LIMIT")
            for entry in archive.infolist():
                kind = stat.S_IFMT(entry.external_attr >> 16)
                regular = not entry.is_dir() and kind in {0, stat.S_IFREG}
                yield entry.filename, entry.file_size, regular
    else:
        with tarfile.open(path, "r|*") as archive:
            for index, entry in enumerate(archive):
                check(index < MAX_MEMBERS, "MEMBER_COUNT_LIMIT")
                yield entry.name, entry.size, entry.isfile()


def inventory(paths):
    candidates, counters, archive_hashes = [], Counter(), {}
    for path in paths:
        local(path)
        archive_hashes[path] = file_sha(path)
        seen = set()
        for name, size, regular in headers(path):
            counters["headers_seen"] += 1
            context = (path.name + "/" + name).lower()
            for family, pattern in {
                "training_private": r"training[_-]?private",
                "evaluation_private": r"evaluation[_-]?private",
                "paper_freeze": r"paper[_-]?freeze",
                "source_code": r"source|(?:^|/)src/|code",
            }.items():
                if re.search(pattern, context):
                    counters[f"name_hints_{family}_headers"] += 1
            check(name not in seen, "DUPLICATE_ARCHIVE_MEMBER")
            seen.add(name)
            if not safe_name(name) or not regular:
                counters["unsafe_or_nonregular_headers_not_followed"] += 1
                continue
            detected = roles(name)
            if detected:
                candidates.append(
                    {
                        "candidate_id": sha((path.name + "\0" + name).encode()),
                        "archive": path.name,
                        "member": name,
                        "size_bytes": size,
                        "archive_sha256": archive_hashes[path],
                        "stage_hint": stage(name),
                        "roles": detected,
                    }
                )
    return candidates, counters, archive_hashes


def metadata_bytes(path, candidate):
    check(0 < candidate["size_bytes"] <= MAX_METADATA, "METADATA_SIZE_LIMIT")
    name = candidate["member"]
    check(Path(name).suffix.lower() in {".json", ".csv"}, "ONLY_JSON_CSV_METADATA_ALLOWED")
    check(
        not re.search(r"(?:^|/)(?:model|weights)(?:[_.-]|$)", name, re.I), "MODEL_PAYLOAD_REFUSED"
    )
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            with archive.open(name) as handle:
                data = handle.read(MAX_METADATA + 1)
    else:
        with tarfile.open(path, "r:*") as archive:
            entry = archive.getmember(name)
            check(entry.isfile(), "NONREGULAR_METADATA")
            with archive.extractfile(entry) as handle:
                data = handle.read(MAX_METADATA + 1)
    check(len(data) == candidate["size_bytes"], "METADATA_LENGTH_CHANGED")
    return data


def lookup(value, keys):
    for key in keys:
        value = value[key]
    return value


def selection_summary(data, spec):
    """Discard all source values after validating only explicit, reviewed key fields."""
    check(
        spec["verified_value"] is True or spec["verified_value"] in {"PASS", "VERIFIED"},
        "POSITIVE_VERIFICATION_TOKEN_REQUIRED",
    )
    if spec["format"] == "json":
        obj = json_read(data)
        rows = lookup(obj, spec["rows_path"])
        check(
            lookup(obj, spec["stage_path"]) in {"1F", "Stage 1F", "STAGE1F"}, "NOT_EXPLICIT_STAGE1F"
        )
    else:
        check(spec["format"] == "csv", "UNKNOWN_METADATA_FORMAT")
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        check(
            reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            "DUPLICATE_CSV_COLUMNS",
        )
        rows = list(reader)
        check(
            all(r[spec["stage_column"]] in {"1F", "Stage 1F", "STAGE1F"} for r in rows),
            "NOT_EXPLICIT_STAGE1F",
        )
    check(isinstance(rows, list) and 0 < len(rows) <= 48, "NOT_BOUNDED_STAGE1F_RECORDS")
    fields = spec["fields"]
    check(set(fields) == {*KEYS, "experiment", "verified"}, "EXPLICIT_FIELD_MAP_REQUIRED")
    seen, grouped = set(), defaultdict(list)
    for row in rows:
        value = {key: row[column] for key, column in fields.items()}
        check(all(v is not None and v != "" for v in value.values()), "MISSING_SELECTION_FIELD")
        family = value["experiment"]
        check(
            family in FAMILIES and value["verified"] == spec["verified_value"], "UNVERIFIED_RECORD"
        )
        lead = value["lead"]
        check(
            not isinstance(lead, bool) and str(lead) in {str(n) for n in range(7)}, "INVALID_LEAD"
        )
        lead = int(lead)
        init = datetime.fromisoformat(value["init_time"])
        valid = datetime.fromisoformat(value["valid_time"])
        check(init.tzinfo is None and valid.tzinfo is None, "UNREVIEWED_TIMEZONE")
        check(value["continent"] == "ice-greenland" and init.month == 1, "WRONG_PILOT_SCOPE")
        check(init.year == (1990 if family == "FULL_PERIOD" else 2006), "WRONG_INITIALIZATION_YEAR")
        check(
            (valid.year - init.year) * 12 + valid.month - init.month == lead, "DATE_LEAD_MISMATCH"
        )
        if family == "PRE2006_B1":
            check(datetime(2006, 1, 1) <= valid < datetime(2017, 1, 1), "B1_DATE_OUTSIDE_HOLDOUT")
        key = (family, str(value["station_id"]), str(value["subid"]), init, valid, lead)
        check(key not in seen, "DUPLICATE_SELECTION_KEY")
        seen.add(key)
        grouped[family].append(key)
    result = {}
    for family in FAMILIES:
        items = grouped[family]
        stations = {r[1] for r in items}
        by_init = defaultdict(list)
        for row in items:
            if row[-1] == 0:
                by_init[row[3]].append(row)
        supported = (
            len(items) == 24
            and len(stations) == 4
            and any(len(v) == 4 and len({r[1] for r in v}) == 4 for v in by_init.values())
        )
        result[family] = {
            "verified_records": len(items),
            "distinct_stations": len(stations),
            "lead0_records": sum(len(v) for v in by_init.values()),
            "four_station_single_initialization_lead0_supported": supported,
        }
    return {
        "status": "STRUCTURAL_SUPPORT_REQUIRES_SOURCE_REVIEW"
        if all(v["four_station_single_initialization_lead0_supported"] for v in result.values())
        else "REQUIRED_SUBSET_NOT_ESTABLISHED",
        "experiments": result,
    }


def run(root, destination, archives, plan_path=None):
    check(not os.environ.get("CI") and not os.environ.get("GITHUB_ACTIONS"), "LOCAL_MANUAL_ONLY")
    root, destination = local(root), local(destination)
    repository = Path(__file__).resolve().parents[2]
    for path in (root, destination):
        check(
            not path.is_relative_to(repository) and not repository.is_relative_to(path),
            "OUTSIDE_GIT_REQUIRED",
        )
    check(
        root.is_dir() and destination.parent.is_dir() and not destination.exists(),
        "FRESH_REPORT_REQUIRED",
    )
    check(
        not destination.is_relative_to(root) and not root.is_relative_to(destination),
        "OUTPUT_INPUT_OVERLAP",
    )
    plan = None
    if plan_path:
        plan_path = local(plan_path)
        check(not plan_path.is_relative_to(repository), "PRIVATE_PLAN_OUTSIDE_GIT_REQUIRED")
        check(plan_path.stat().st_size <= MAX_METADATA, "PLAN_SIZE_LIMIT")
        plan_raw = plan_path.read_bytes()
        plan = json_read(plan_raw)
        check(plan["schema_version"] == 1, "UNKNOWN_PLAN_SCHEMA")
    paths = []
    for name in archives:
        check(safe_name(name) and "/" not in name, "EXPLICIT_TOP_LEVEL_ARCHIVE_REQUIRED")
        path = local(root / name)
        check(path.is_file() and path.parent == root, "INVALID_ARCHIVE_INPUT")
        paths.append(path)
    check(0 < len(paths) <= 40 and len(set(paths)) == len(paths), "ARCHIVE_COUNT_OR_DUPLICATE")
    candidates, counters, hashes = inventory(paths)
    checks = []
    for spec in plan["entries"] if plan else []:
        matches = [c for c in candidates if c["candidate_id"] == spec["candidate_id"]]
        check(len(matches) == 1, "UNKNOWN_METADATA_CANDIDATE")
        candidate = matches[0]
        check(candidate["stage_hint"] not in {"1G_NAME_HINT", "AMBIGUOUS"}, "NOT_STAGE1F_CANDIDATE")
        check(
            candidate["archive_sha256"] == spec["archive_sha256"], "ARCHIVE_CHANGED_SINCE_INVENTORY"
        )
        payload = metadata_bytes(root / candidate["archive"], candidate)
        try:
            value = selection_summary(payload, spec)
        except (KeyError, TypeError, ValueError) as error:
            value = {
                "status": "UNRESOLVED_METADATA_SCHEMA",
                "diagnostic": str(error)
                if isinstance(error, PreflightError)
                else type(error).__name__,
            }
        checks.append(value)
        # Digest is local evidence of bytes read, not an invented original source hash.
        candidate["read_metadata_sha256"] = sha(payload)
    check(all(file_sha(local(p)) == h for p, h in hashes.items()), "SOURCE_CONTENT_CHANGED")
    if plan_path:
        check(plan_path.read_bytes() == plan_raw, "PRIVATE_PLAN_CHANGED")
    role_counts = Counter(role for c in candidates for role in c["roles"])
    support = {
        f: any(
            c.get("experiments", {})
            .get(f, {})
            .get("four_station_single_initialization_lead0_supported", False)
            for c in checks
        )
        for f in FAMILIES
    }
    report = {
        "schema_version": 1,
        "mode": "HEADER_ONLY" if not plan else "APPROVED_METADATA_ONLY",
        "archives_checked": len(paths),
        "source_content_unchanged": True,
        "original_archive_hashes_independently_verified": False,
        "header_counts": dict(counters),
        "candidate_role_counts": dict(role_counts),
        "stage_name_hint_counts": dict(Counter(c["stage_hint"] for c in candidates)),
        "selection_checks": checks,
        "lead0_constraint": "UNRESOLVED_PENDING_ORIGINAL_STAGE1F_SOURCE_REVIEW",
        "candidate_structural_lead0_support": support,
        "scientific_datasets_decoded": 0,
        "inference_executed": False,
    }
    destination.mkdir()
    for name, value in [
        ("shareable_summary.json", report),
        ("PRIVATE_MEMBER_MAP_DO_NOT_SHARE.json", candidates),
    ]:
        with (destination / name).open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--report-directory", required=True, type=Path)
    parser.add_argument("--archive", action="append", required=True)
    parser.add_argument("--metadata-plan", type=Path)
    args = parser.parse_args(argv)
    try:
        run(args.root, args.report_directory, args.archive, args.metadata_plan)
    except Exception as error:
        message = str(error) if isinstance(error, PreflightError) else type(error).__name__
        print(f"PREFLIGHT_STOP: {message}; no private values logged")
        return 2
    print("PREFLIGHT_COMPLETE: share only shareable_summary.json after local review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
