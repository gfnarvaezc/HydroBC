"""Schema-only tests on invented metadata; no private records or scientific imports."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "scripts/release_v29/inspect_private_schemas.py"
SPEC = importlib.util.spec_from_file_location("inspect_private_schemas", TOOL)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


@pytest.fixture(autouse=True)
def synthetic_environment(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)


def fixture_tar(tmp_path):
    path = tmp_path / "NEVER_PRINT_SOURCE_NAME.tar.gz"
    entries = {
        "STAGE1F/cases_PRIVATE.csv": b"experiment,station_id,init_time,case_pass,delta\n"
        b"SECRET_FAMILY,987654321,1990-01-01,True,0.25\n",
        "STAGE1F/summary_PRIVATE.json": json.dumps(
            {
                "status": "SECRET_PASS_VALUE",
                "n_cases": 1,
                "cases": [{"station_id": 987654321, "valid_time": "1990-01-01"}],
            }
        ).encode(),
        "PROVENANCE_PRIVATE.json": json.dumps(
            {
                "source_path": "/PRIVATE_LOCATION/SECRET.csv",
                "sha256": "f" * 64,
                "files": {"/PRIVATE_LOCATION/987654321.csv": {"size_bytes": 123}},
            }
        ).encode(),
        "FULL_PERIOD/predictors.parquet": b"DO_NOT_DECODE_SCIENTIFIC_DATA",
        "PRE2006_B1/model.json": b"DO_NOT_READ_MODEL_WEIGHTS",
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def test_csv_header_and_inferred_types_without_values():
    data = b"case_pass,station_id,init_time,residual,missing\nTrue,987654321,1990-01-01,0.125,\n"
    result = module.schema(data, ".csv")
    assert result["row_count"] == 1
    assert result["columns"] == [
        {"name": "case_pass", "inferred_types": ["boolean_text"]},
        {"name": "station_id", "inferred_types": ["integer_text"]},
        {"name": "init_time", "inferred_types": ["date_or_datetime_text"]},
        {"name": "residual", "inferred_types": ["number_text"]},
        {"name": "missing", "inferred_types": ["null"]},
    ]
    text = json.dumps(result)
    for value in ["987654321", "1990-01-01", "0.125"]:
        assert value not in text


def test_json_structure_preserves_keys_not_scalar_values():
    result = module.schema(b'{"case_pass":true,"count":48,"models":[{"trial":36}]}', ".json")
    fields = result["structure"]["fields"]
    assert fields["case_pass"] == {"type": "boolean"}
    assert fields["count"] == {"type": "integer"}
    assert fields["models"]["length"] == 1
    assert fields["models"]["item_schemas"][0]["fields"]["trial"] == {"type": "integer"}
    assert "48" not in json.dumps(result) and "36" not in json.dumps(result)


@pytest.mark.parametrize(
    "key",
    [
        "987654321",
        "1990-01-01",
        "/PRIVATE/path",
        "C:\\PRIVATE\\path",
        "f" * 64,
        "station_SECRET_ALPHA",
    ],
)
def test_sensitive_dynamic_keys_are_redacted(key):
    result = module.json_shape({key: "PRIVATE_VALUE"})
    serialized = json.dumps(result)
    assert key not in serialized
    assert "PRIVATE_VALUE" not in serialized


def test_alphabetic_record_identifiers_are_not_printed():
    result = module.json_shape(
        {"SECRET_ALPHA": {"case_pass": True}, "SECRET_BETA": {"case_pass": False}}
    )
    assert result["type"] == "mapping"
    assert "SECRET_ALPHA" not in json.dumps(result)
    assert "SECRET_BETA" not in json.dumps(result)


def test_identifier_maps_and_hash_field_labels():
    scalar = module.json_shape({"PRIVATE_ALPHA": 0.25, "PRIVATE_BETA": 0.5})
    assert scalar["keys"] == "REDACTED"
    nested = module.json_shape({"by_station": {"privatealpha": 1, "privatebeta": 2}})
    assert "privatealpha" not in json.dumps(nested)
    assert "privatebeta" not in json.dumps(nested)
    fields = module.json_shape({"model_sha256": "a" * 64})["fields"]
    assert fields["model_sha256"] == {"type": "string"}
    assert "a" * 64 not in json.dumps(fields)


def test_tar_and_registry_schema_report_has_no_private_values(tmp_path):
    path = fixture_tar(tmp_path)
    registry = tmp_path / "NEVER_PRINT_REGISTRY_NAME.json"
    registry.write_text(
        json.dumps({"models": [{"experiment": "PRIVATE_FAMILY", "month": 7, "sha256": "a" * 64}]})
    )
    before = path.read_bytes(), registry.read_bytes()
    report = module.inspect(path, [registry])
    assert report["archive_header_count"] == 5
    assert len(report["tar_metadata_schemas"]) == 3
    assert len(report["registry_schemas"]) == 1
    text = json.dumps(report)
    for forbidden in [
        str(tmp_path),
        path.name,
        registry.name,
        "SECRET_FAMILY",
        "987654321",
        "1990-01-01",
        "PRIVATE_LOCATION",
        "f" * 64,
        "a" * 64,
        "DO_NOT_DECODE",
        "DO_NOT_READ_MODEL",
        "PRIVATE_FAMILY",
    ]:
        assert forbidden not in text
    assert before == (path.read_bytes(), registry.read_bytes())
    assert len(list(tmp_path.iterdir())) == 2  # No extraction/report files created.


def test_cli_outputs_only_sanitized_json(tmp_path, capsys):
    path = fixture_tar(tmp_path)
    assert module.main(["--tar", str(path)]) == 0
    stdout = capsys.readouterr().out
    assert json.loads(stdout)["purpose"] == "SCHEMA_INSPECTION_ONLY"
    assert path.name not in stdout and str(tmp_path) not in stdout


def test_private_parser_exception_is_not_printed(tmp_path, capsys):
    path = tmp_path / "PRIVATE_BAD_SOURCE.tar"
    with tarfile.open(path, "w") as archive:
        data = b'{"PRIVATE_IDENTIFIER": unquoted_PRIVATE_VALUE}'
        entry = tarfile.TarInfo("STAGE1F/bad.json")
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
    assert module.main(["--tar", str(path)]) == 2
    output = capsys.readouterr().out
    assert "PRIVATE_" not in output
    assert str(tmp_path) not in output


def test_command_line_errors_never_echo_private_arguments(capsys):
    assert module.main(["--tar", "PRIVATE_SOURCE_PATH", "--unexpected", "PRIVATE_STATION_ID"]) == 2
    output = capsys.readouterr()
    assert "PRIVATE_" not in output.out + output.err
    assert "INVALID_COMMAND_ARGUMENTS" in output.out


def test_duplicate_json_and_csv_headers_fail():
    with pytest.raises(module.InspectionError):
        module.schema(b'{"a":1,"a":2}', ".json")
    with pytest.raises(module.InspectionError):
        module.schema(b"a,a\n1,2\n", ".csv")


def test_payload_bounds_and_unknown_formats_fail():
    with pytest.raises(module.InspectionError):
        module.schema(b"x" * (module.LIMIT + 1), ".json")
    with pytest.raises(module.InspectionError):
        module.schema(b"not parquet", ".parquet")


def test_ci_refusal_precedes_any_private_access(monkeypatch):
    monkeypatch.setenv("CI", "true")
    with pytest.raises(module.InspectionError, match="MANUAL_LOCAL_ONLY"):
        module.inspect("never opened", [])


def test_input_mutation_detected(tmp_path, monkeypatch):
    path = fixture_tar(tmp_path)
    original = module.schema

    def mutate(*args):
        result = original(*args)
        path.write_bytes(b"modified invented source")
        return result

    monkeypatch.setattr(module, "schema", mutate)
    with pytest.raises((module.InspectionError, tarfile.TarError)):
        module.inspect(path, [])
