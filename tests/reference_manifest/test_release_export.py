"""History/data exclusion and original-source integrity in the publication export."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "candidate_export", ROOT / "scripts/release_v29/export_public_candidate.py"
)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def test_export_has_no_history_private_data_or_real_weights(tmp_path):
    destination = tmp_path / "clean candidate with spaces"
    result = exporter.export(ROOT, destination)
    assert not result["publication_approved"]
    assert not result["inherited_git_history"]
    assert result["pending_code_files"] == 38
    names = [p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()]
    assert not any(
        name.startswith((".git/", "provenance/", "derived_data/", "figures/")) for name in names
    )
    assert not any(name.endswith((".parquet", ".nc", ".tar.gz", ".gpkg")) for name in names)
    assert not any("_PRIVATE" in name for name in names)
    assert len(list((destination / "source/hydrobc").rglob("*.py"))) == 23
    assert (destination / "RELEASE_FILE_MANIFEST.csv").is_file()


def test_export_refuses_existing_or_overlapping_destinations(tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        exporter.export(ROOT, tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        exporter.export(ROOT, ROOT / "unapproved-export")


def test_export_allowlist_excludes_unrelated_scientific_paths():
    names = exporter.selected_files(ROOT)
    assert names
    assert not any("training.py.before_" in name for name in names)
    assert not any(name.startswith(("metadata/", "configs/", "provenance/")) for name in names)
    assert all(
        Path(name).suffix in {".py", ".md", ".txt", ".json", ".toml", ".cff", ".yml", ""}
        or name == ".gitignore"
        for name in names
    )


def test_all_23_core_modules_match_original_snapshot_digests():
    manifest = json.loads((ROOT / "docs/SCIENTIFIC_CORE_SHA256.json").read_text())
    assert len(manifest["modules"]) == 23
    for record in manifest["modules"]:
        raw = (ROOT / record["path"]).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]


def test_all_recovered_sources_match_reviewed_code_manifest():
    import ast

    manifest = json.loads((ROOT / "docs/RECOVERED_CODE_MANIFEST.json").read_text())
    assert len(manifest["source_files"]) == 38
    for record in manifest["source_files"]:
        raw = (ROOT / record["path"]).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == record["candidate_sha256"]
        ast.parse(raw)
        assert record["rights"] == "PENDING_AUTHOR_SCOPE_REVIEW"


def test_export_does_not_silently_accept_recovered_source_changes(tmp_path, monkeypatch):
    manifest_path = ROOT / "docs/RECOVERED_CODE_MANIFEST.json"
    original = Path.read_text

    def changed(path, *args, **kwargs):
        text = original(path, *args, **kwargs)
        if path == manifest_path:
            value = json.loads(text)
            value["source_files"][0]["candidate_sha256"] = "0" * 64
            return json.dumps(value)
        return text

    monkeypatch.setattr(Path, "read_text", changed)
    with pytest.raises(ValueError, match="manifest mismatch"):
        exporter.export(ROOT, tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()
