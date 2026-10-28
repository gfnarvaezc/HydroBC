"""Manual, standard-library schema inspection. Prints types only; never extracts."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
import tarfile
from pathlib import Path, PureWindowsPath

LIMIT = 2 * 1024 * 1024
MAX_HEADERS = 10_000
MAX_ROWS = 10_000
MAX_DEPTH = 8


class InspectionError(ValueError):
    """Static diagnostic code, never a source value."""


class PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        raise InspectionError("INVALID_COMMAND_ARGUMENTS")


def check(ok, code):
    if not ok:
        raise InspectionError(code)


def local_file(path):
    path = Path(os.path.abspath(path))
    for parent in [*reversed(path.parents), path]:
        info = parent.lstat()
        check(
            not stat.S_ISLNK(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 0x400),
            "LINK_OR_REPARSE_POINT",
        )
    check(path.is_file(), "REGULAR_FILE_REQUIRED")
    return path


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.digest()  # Kept in memory only. Never included in output.


def label(value):
    """Expose field labels, suppress path/date/hash/numeric/dynamic-looking keys."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", value):
        return None
    digits_checked = re.sub(r"sha(?:256|512)", "SHA", value, flags=re.I)
    if re.search(r"\d{3,}", digits_checked) or re.fullmatch(r"[a-fA-F0-9]{24,64}", value):
        return None
    if re.match(
        r"(?:station|site|gauge)_(?!id$|ids$|uid$|count$|name$|code$|key$|keys$)", value, re.I
    ):
        return None
    return value


def union(shapes):
    distinct = {json.dumps(s, sort_keys=True): s for s in shapes}
    return list(distinct.values())


def json_shape(value, depth=0, context=""):
    if depth >= MAX_DEPTH:
        return {"type": "depth_limit"}
    if isinstance(value, dict):
        check(len(value) <= 256, "JSON_OBJECT_WIDTH_LIMIT")
        # Repeated record-valued dictionaries are keyed collections: key values
        # may be identifiers, even when composed solely of alphabetic characters.
        record_map = len(value) > 1 and all(isinstance(v, dict) for v in value.values())
        if record_map:
            keys = [set(v) for v in value.values()]
            record_map = all(k == keys[0] for k in keys)
        keyed_context = bool(re.search(r"station|subid|gauge|site|by_date", context, re.I))
        scalar_map = (
            len(value) > 1
            and all(k.isupper() for k in value)
            and all(not isinstance(v, (dict, list)) for v in value.values())
        )
        if (
            record_map
            or keyed_context
            or scalar_map
            or (value and all(label(k) is None for k in value))
        ):
            return {
                "type": "mapping",
                "entry_count": len(value),
                "keys": "REDACTED",
                "value_schemas": union(json_shape(v, depth + 1) for v in value.values()),
            }
        fields, redacted = {}, []
        for key, item in value.items():
            safe = label(key)
            if safe is None:
                redacted.append(json_shape(item, depth + 1))
            else:
                fields[safe] = json_shape(item, depth + 1, key)
        result = {"type": "object", "field_count": len(value), "fields": fields}
        if redacted:
            result["redacted_key_count"] = len(redacted)
            result["redacted_value_schemas"] = union(redacted)
        return result
    if isinstance(value, list):
        check(len(value) <= MAX_ROWS, "JSON_ARRAY_LENGTH_LIMIT")
        return {
            "type": "array",
            "length": len(value),
            "item_schemas": union(json_shape(v, depth + 1) for v in value),
        }
    return {
        "type": "null"
        if value is None
        else "boolean"
        if isinstance(value, bool)
        else "integer"
        if isinstance(value, int)
        else "number"
        if isinstance(value, float)
        else "string"
    }


def text_type(value):
    if value is None or value.strip().lower() in {"", "null", "none", "nan", "na"}:
        return "null"
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return "boolean_text"
    if re.fullmatch(r"[+-]?\d+", value):
        return "integer_text"
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", value):
        return "number_text"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T].*)?", value):
        return "date_or_datetime_text"
    return "string"


def schema(data, suffix):
    check(len(data) <= LIMIT, "METADATA_SIZE_LIMIT")
    if suffix == ".json":

        def unique(pairs):
            obj = {}
            for key, value in pairs:
                check(key not in obj, "DUPLICATE_JSON_KEY")
                obj[key] = value
            return obj

        return {
            "format": "json",
            "structure": json_shape(json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)),
        }
    check(suffix in {".csv", ".tsv"}, "METADATA_FORMAT_ONLY")
    reader = csv.reader(
        io.StringIO(data.decode("utf-8-sig")), delimiter="\t" if suffix == ".tsv" else ","
    )
    header = next(reader)
    check(0 < len(header) <= 256 and len(set(header)) == len(header), "INVALID_CSV_HEADER")
    inferred, count = [set() for _ in header], 0
    for row in reader:
        check(count < MAX_ROWS and len(row) == len(header), "CSV_ROW_WIDTH_OR_COUNT_LIMIT")
        for index, cell in enumerate(row):
            inferred[index].add(text_type(cell))
        count += 1
    return {
        "format": "csv" if suffix == ".csv" else "tsv",
        "row_count": count,
        "column_count": len(header),
        "columns": [
            {
                "name": label(name) or f"REDACTED_COLUMN_{i + 1}",
                "inferred_types": sorted(inferred[i]),
            }
            for i, name in enumerate(header)
        ],
    }


def inspect(tar_path, registry_paths):
    check(not os.environ.get("CI") and not os.environ.get("GITHUB_ACTIONS"), "MANUAL_LOCAL_ONLY")
    tar_path = local_file(tar_path)
    registries = [local_file(p) for p in registry_paths]
    for path in registries:
        check(
            path.stat().st_size <= LIMIT and path.suffix.lower() in {".csv", ".tsv", ".json"},
            "SMALL_REGISTRY_METADATA_ONLY",
        )
        check(path.name.lower() not in {"model.json", "weights.json"}, "MODEL_PAYLOAD_REFUSED")
    paths = [tar_path, *registries]
    check(len(set(paths)) == len(paths), "DUPLICATE_INPUT")
    before = {p: fingerprint(p) for p in paths}
    inspected, headers, seen, skipped = [], 0, set(), 0
    with tarfile.open(tar_path, "r|*") as archive:
        for entry in archive:
            headers += 1
            check(headers <= MAX_HEADERS, "ARCHIVE_HEADER_LIMIT")
            name = entry.name.removeprefix("./")
            check(name not in seen, "DUPLICATE_ARCHIVE_MEMBER")
            seen.add(name)
            safe = (
                not name.startswith("/")
                and "\\" not in name
                and not PureWindowsPath(name).drive
                and all(k not in {"", ".", ".."} for k in name.rstrip("/").split("/"))
            )
            eligible = (
                safe
                and entry.isfile()
                and (name.startswith("STAGE1F/") or name == "PROVENANCE_PRIVATE.json")
            )
            suffix = Path(name).suffix.lower()
            if not eligible or suffix not in {".csv", ".json"} or entry.size > LIMIT:
                skipped += 1
                continue
            check(
                Path(name).name.lower() not in {"model.json", "weights.json"},
                "MODEL_PAYLOAD_REFUSED",
            )
            with archive.extractfile(entry) as stream:
                data = stream.read(LIMIT + 1)
            check(len(data) == entry.size, "METADATA_LENGTH_MISMATCH")
            inspected.append(
                {"source": f"TAR_METADATA_{len(inspected) + 1}", "schema": schema(data, suffix)}
            )
    registry_reports = [
        {"source": f"REGISTRY_METADATA_{i + 1}", "schema": schema(p.read_bytes(), p.suffix.lower())}
        for i, p in enumerate(registries)
    ]
    check(
        all(fingerprint(local_file(p)) == expected for p, expected in before.items()),
        "INPUT_CHANGED",
    )
    return {
        "purpose": "SCHEMA_INSPECTION_ONLY",
        "source_contents_unchanged": True,
        "archive_header_count": headers,
        "unread_payload_count": skipped,
        "tar_metadata_schemas": inspected,
        "registry_schemas": registry_reports,
        "values_printed": False,
        "datasets_extracted": False,
        "inference_executed": False,
        "field_names_may_be_redacted": True,
    }


def main(argv=None):
    parser = PrivateParser(prog="inspect_private_schemas.py", description=__doc__)
    parser.add_argument("--tar", required=True, type=Path)
    parser.add_argument("--registry", action="append", default=[], type=Path)
    try:
        args = parser.parse_args(argv)
        report = inspect(args.tar, args.registry)
    except Exception as error:
        code = str(error) if isinstance(error, InspectionError) else type(error).__name__
        print(json.dumps({"status": "SCHEMA_INSPECTION_STOP", "diagnostic": code}))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
