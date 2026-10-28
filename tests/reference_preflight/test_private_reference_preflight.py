"""Independent invented archive/metadata checks; no native science dependencies."""

import copy
import csv
import importlib.util
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "scripts/release_v29/private_reference_preflight.py"
SPEC = importlib.util.spec_from_file_location("private_reference_preflight", TOOL)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


@pytest.fixture(autouse=True)
def synthetic_local_environment(monkeypatch):
    # Tests use generated metadata only; production CI refusal is checked separately.
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)


def records(lead0=True):
    rows = []
    for family, year in [("FULL_PERIOD", 1990), ("PRE2006_B1", 2006)]:
        for lead in range(6) if lead0 else range(1, 7):
            for station in range(4):
                rows.append(
                    {
                        "experiment": family,
                        "continent": "ice-greenland",
                        "station_id": f"INVENTED_SECRET_STATION_{station}",
                        "subid": station,
                        "init_time": f"{year}-01-01",
                        "valid_time": f"{year}-{lead + 1:02}-01",
                        "lead": lead,
                        "verified": True,
                    }
                )
    return rows


def schema():
    return {
        "format": "json",
        "rows_path": ["verified_cases"],
        "stage_path": ["stage"],
        "fields": {k: k for k in [*tool.KEYS, "experiment", "verified"]},
        "verified_value": True,
    }


def payload(rows=None, stage="1F"):
    return json.dumps(
        {"stage": stage, "verified_cases": records() if rows is None else rows}
    ).encode()


def archive(root, kind="tar", name="training_private_synthetic.tar", entries=None):
    path = root / name
    entries = entries or {
        "stage1f/selection.json": payload(),
        "stage1g/audit.json": b"{}",
        "dataset/ml_ensemble_mean_toy.parquet": b"NOT_REAL_PARQUET",
        "evaluation/predictions_toy.parquet": b"NOT_REAL_PARQUET",
        "source/stage1f_compare.py": b'raise RuntimeError("never execute")',
    }
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as handle:
            for member, data in entries.items():
                handle.writestr(member, data)
    else:
        with tarfile.open(path, "w:gz") as handle:
            for member, data in entries.items():
                info = tarfile.TarInfo(member)
                info.size = len(data)
                handle.addfile(info, io.BytesIO(data))
    return path


def test_24_cases_four_stations_does_not_imply_lead_zero():
    result = tool.selection_summary(payload(records(False)), schema())
    assert result["status"] == "REQUIRED_SUBSET_NOT_ESTABLISHED"
    for family in tool.FAMILIES:
        row = result["experiments"][family]
        assert row["verified_records"] == 24 and row["distinct_stations"] == 4
        assert row["lead0_records"] == 0
        assert row["four_station_single_initialization_lead0_supported"] is False


def test_exact_lead_zero_structure_still_requires_source_review():
    result = tool.selection_summary(payload(), schema())
    assert result["status"] == "STRUCTURAL_SUPPORT_REQUIRES_SOURCE_REVIEW"
    assert all(r["lead0_records"] == 4 for r in result["experiments"].values())


@pytest.mark.parametrize(
    "stage,expected",
    [
        ("stage1f/audit.json", "1F_NAME_HINT"),
        ("stage_1g/audit.json", "1G_NAME_HINT"),
        ("stage1f/stage1g.json", "AMBIGUOUS"),
        ("predictions.parquet", "GENERIC"),
    ],
)
def test_stage_identification_is_only_a_name_hint(stage, expected):
    assert tool.stage(stage) == expected


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/private", "a\\b", "x//y"])
def test_unsafe_archive_names(name):
    assert not tool.safe_name(name)


@pytest.mark.parametrize(
    "failure",
    [
        "stage1g",
        "duplicate",
        "unverified",
        "missing_key",
        "bad_date",
        "b1_date",
        "wrong_month",
        "fractional_lead",
        "false_verification_token",
    ],
)
def test_invalid_original_metadata_cannot_establish_support(failure):
    rows, spec, stage = records(), schema(), "1F"
    if failure == "stage1g":
        stage = "1G"
    elif failure == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif failure == "unverified":
        rows[0]["verified"] = False
    elif failure == "missing_key":
        del rows[0]["station_id"]
    elif failure == "bad_date":
        rows[0]["valid_time"] = "not a timestamp"
    elif failure == "b1_date":
        rows[24]["valid_time"] = "2005-01-01"
    elif failure == "wrong_month":
        rows[0]["init_time"] = "1990-02-01"
    elif failure == "fractional_lead":
        rows[0]["lead"] = 0.5
    else:
        spec["verified_value"] = False
    with pytest.raises((tool.PreflightError, KeyError, ValueError)):
        tool.selection_summary(payload(rows, stage), spec)


def test_csv_metadata_uses_explicit_stage_and_field_map():
    rows = records()
    for row in rows:
        row.update(stage="1F", verified="PASS")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    spec = schema() | {"format": "csv", "stage_column": "stage", "verified_value": "PASS"}
    assert tool.selection_summary(out.getvalue().encode(), spec)["status"].startswith("STRUCTURAL")


@pytest.mark.parametrize("kind", ["tar", "zip"])
def test_header_only_never_opens_dataset_or_metadata_payload(tmp_path, monkeypatch, kind):
    root = tmp_path / "invented rescue"
    root.mkdir()
    path = archive(root, kind)
    before = path.read_bytes()

    def forbidden(*args):
        raise AssertionError("Header-only pass must never request member payloads")

    monkeypatch.setattr(tool, "metadata_bytes", forbidden)
    result = tool.run(root, tmp_path / "fresh report", [path.name])
    assert result["mode"] == "HEADER_ONLY"
    assert result["scientific_datasets_decoded"] == 0
    assert result["lead0_constraint"].startswith("UNRESOLVED")
    assert path.read_bytes() == before
    report = (tmp_path / "fresh report/shareable_summary.json").read_text()
    for forbidden_value in [
        str(root),
        path.name,
        "selection.json",
        "INVENTED_SECRET_STATION",
        "1990-01-01",
    ]:
        assert forbidden_value not in report
    assert (tmp_path / "fresh report/PRIVATE_MEMBER_MAP_DO_NOT_SHARE.json").is_file()


def test_manually_selected_metadata_yields_only_aggregate_report(tmp_path):
    root = tmp_path / "invented rescue"
    root.mkdir()
    path = archive(root)
    candidates, _, _ = tool.inventory([path])
    candidate = next(c for c in candidates if c["member"] == "stage1f/selection.json")
    plan = {
        "schema_version": 1,
        "entries": [
            schema()
            | {
                "candidate_id": candidate["candidate_id"],
                "archive_sha256": candidate["archive_sha256"],
            }
        ],
    }
    plan_path = tmp_path / "private plan.json"
    plan_path.write_text(json.dumps(plan))
    before = path.read_bytes()
    report = tool.run(root, tmp_path / "metadata report", [path.name], plan_path)
    assert all(report["candidate_structural_lead0_support"].values())
    assert report["lead0_constraint"].startswith("UNRESOLVED")
    assert report["original_archive_hashes_independently_verified"] is False
    serialized = json.dumps(report)
    for value in ["INVENTED_SECRET_STATION", "1990-01-01", str(root), candidate["member"]]:
        assert value not in serialized
    assert path.read_bytes() == before


def test_stage1g_cannot_be_selected_as_stage1f(tmp_path):
    root = tmp_path / "invented rescue"
    root.mkdir()
    path = archive(root)
    candidates, _, _ = tool.inventory([path])
    candidate = next(c for c in candidates if c["stage_hint"] == "1G_NAME_HINT")
    plan = {"schema_version": 1, "entries": [schema() | candidate]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(tool.PreflightError, match="NOT_STAGE1F"):
        tool.run(root, tmp_path / "report", [path.name], plan_path)


def test_nonregular_and_traversal_headers_are_not_followed(tmp_path):
    path = tmp_path / "links.tar"
    with tarfile.open(path, "w") as handle:
        entry = tarfile.TarInfo("stage1f-link.json")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "/outside"
        handle.addfile(entry)
        entry = tarfile.TarInfo("../stage1f-escape.json")
        entry.size = 2
        handle.addfile(entry, io.BytesIO(b"{}"))
    candidates, counts, _ = tool.inventory([path])
    assert not candidates
    assert counts["unsafe_or_nonregular_headers_not_followed"] == 2


def test_existing_output_is_never_reused(tmp_path):
    root = tmp_path / "rescue"
    root.mkdir()
    path = archive(root)
    output = tmp_path / "report"
    output.mkdir()
    with pytest.raises(tool.PreflightError, match="FRESH_REPORT"):
        tool.run(root, output, [path.name])
    assert not list(output.iterdir())


def test_changed_archive_is_detected(tmp_path, monkeypatch):
    root = tmp_path / "rescue"
    root.mkdir()
    path = archive(root)
    original = tool.inventory

    def mutate(paths):
        result = original(paths)
        path.write_bytes(b"modified invented archive")
        return result

    monkeypatch.setattr(tool, "inventory", mutate)
    with pytest.raises(tool.PreflightError, match="SOURCE_CONTENT_CHANGED"):
        tool.run(root, tmp_path / "report", [path.name])
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("name", ["dataset.parquet", "model.json"])
def test_scientific_payloads_refused_for_metadata_read(tmp_path, name):
    candidate = {"member": name, "size_bytes": 5}
    with pytest.raises(tool.PreflightError):
        tool.metadata_bytes(tmp_path / "never opened", candidate)


def test_ci_blocked_before_any_path_access(monkeypatch):
    monkeypatch.setenv("CI", "true")
    with pytest.raises(tool.PreflightError, match="LOCAL_MANUAL_ONLY"):
        tool.run("never opened", "never written", ["never opened.tar"])


def test_plan_cannot_silently_read_changed_archive(tmp_path):
    root = tmp_path / "rescue"
    root.mkdir()
    path = archive(root)
    candidates, _, _ = tool.inventory([path])
    candidate = next(c for c in candidates if c["member"] == "stage1f/selection.json")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    schema()
                    | {"candidate_id": candidate["candidate_id"], "archive_sha256": "0" * 64}
                ],
            }
        )
    )
    with pytest.raises(tool.PreflightError, match="ARCHIVE_CHANGED"):
        tool.run(root, tmp_path / "report", [path.name], plan_path)


def test_metadata_size_limit_precedes_payload_read(tmp_path):
    candidate = {"member": "stage1f/report.json", "size_bytes": tool.MAX_METADATA + 1}
    with pytest.raises(tool.PreflightError, match="SIZE_LIMIT"):
        tool.metadata_bytes(tmp_path / "never opened", candidate)


def test_duplicate_archive_members_are_not_ambiguous(tmp_path):
    path = tmp_path / "duplicate.tar"
    with tarfile.open(path, "w") as handle:
        for _ in range(2):
            entry = tarfile.TarInfo("stage1f/selection.json")
            entry.size = 2
            handle.addfile(entry, io.BytesIO(b"{}"))
    with pytest.raises(tool.PreflightError, match="DUPLICATE_ARCHIVE"):
        tool.inventory([path])


def test_crosswalk_schema_is_definition_only_and_internal_refs_resolve():
    path = TOOL.parents[2] / "docs/schemas/private_reference_crosswalks.schema.json"
    schema = json.loads(path.read_text())
    assert schema["$defs"]["features"]["minItems"] == schema["$defs"]["features"]["maxItems"] == 44
    assert schema["$defs"]["registry"]["properties"]["models"]["minItems"] == 24
    assert schema["$defs"]["stage1f"]["properties"]["verified_keys"]["required"] == list(
        tool.FAMILIES
    )

    def visit(value):
        if isinstance(value, dict):
            if "$ref" in value:
                assert value["$ref"].startswith("#/$defs/")
                assert value["$ref"].split("/")[-1] in schema["$defs"]
            assert "default" not in value
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(schema)
