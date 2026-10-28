"""Synthetic coverage for the recovered audit schema and immutable input root."""

import csv
import io
import json
import tarfile
from pathlib import Path

import pytest
import test_build_private_inference_manifest as baseline
from test_build_private_inference_manifest import (
    FEATURES,
    builder,
    csv_bytes,
    sha,
    tar_bytes,
)

sources = baseline.sources

# Independent original recovered header, not generated from the adapter mapping.
AUDIT_HEADER = (
    "experiment,month,frozen_model_sha256,frozen_model_bytes,metadata_sha256,"
    "optuna_selected_trial_sha256,selected_trial,selected_trial_params_match_metadata,"
    "selected_trial_agrees_stage1d,feature_count,feature_order_sha256,excluded_candidate,"
    "training_target,target_mode,objective,tree_count,tree_count_matches_stage1e,"
    "training_rows,selection_rule,early_stopping_strategy"
).split(",")


def audit_sources(sources):
    plan, _, _, _, _, execute, root = sources
    original = list(csv.DictReader(io.StringIO((root / "registry.csv").read_text())))
    with tarfile.open(root / "canonical.tar.gz") as archive:
        members = {e.name: archive.extractfile(e).read() for e in archive.getmembers()}
    rows = []
    for old, slot in zip(original, plan["models"], strict=True):
        metadata = json.loads(members[slot["metadata_member"]])
        metadata["target"] = "synthetic_target"
        members[slot["metadata_member"]] = json.dumps(metadata).encode()
        trial = json.dumps(
            {"synthetic_trial": old["selected_trial_in_original_freja_audit"]}
        ).encode()
        trial_member = slot["metadata_member"] + ".trial.json"
        members[trial_member] = trial
        slot["selected_trial_member"] = trial_member
        rows.append(
            {
                "experiment": old["experiment"],
                "month": old["initialization_month"],
                "frozen_model_sha256": old["model_sha256"],
                "frozen_model_bytes": old["model_bytes"],
                "metadata_sha256": sha(members[slot["metadata_member"]]),
                "optuna_selected_trial_sha256": sha(trial),
                "selected_trial": old["selected_trial_in_original_freja_audit"],
                "selected_trial_params_match_metadata": "True",
                "selected_trial_agrees_stage1d": "True",
                "feature_count": "44",
                "feature_order_sha256": old["ordered_features_sha256"],
                "excluded_candidate": "DoR",
                "training_target": "synthetic_target",
                "target_mode": "log_residual",
                "objective": "reg:pseudohubererror",
                "tree_count": "2",
                "tree_count_matches_stage1e": "True",
                "training_rows": "100",
                "selection_rule": "synthetic",
                "early_stopping_strategy": "synthetic",
            }
        )
    canonical = tar_bytes(members)
    (root / "canonical.tar.gz").write_bytes(canonical)
    plan["canonical_metadata_tar"].update(sha256=sha(canonical), size_bytes=len(canonical))

    def save():
        data = csv_bytes(rows, AUDIT_HEADER)
        (root / "registry.csv").write_bytes(data)
        plan["registry_source"].update(sha256=sha(data), size_bytes=len(data))

    save()
    return plan, rows, save, execute, root


def test_recovered_audit_schema_and_external_metadata_root(sources):
    plan, _, _, execute, root = audit_sources(sources)
    plan["external_metadata"] = True
    plan["output_directory"] = str(root.parent / "external metadata")
    before = {p.name: sha(p.read_bytes()) for p in root.iterdir()}
    report = execute()
    assert report["model_predictions_executed"] == 0
    assert before == {p.name: sha(p.read_bytes()) for p in root.iterdir()}
    control = json.loads(
        (Path(plan["output_directory"]) / "inference_control_PRIVATE.json").read_text()
    )
    assert control["metadata_root"] == plan["output_directory"]
    records, _ = builder.frozen.read_registry(root, control)
    builder.frozen.validate_stage1f(root, control, control["experiments"])
    assert len(records) == 24
    assert all(r["features"] == FEATURES and "selected_trial_source" in r for r in records.values())


@pytest.mark.parametrize("fault", ["metadata", "trial", "rounds", "target", "verified"])
def test_recovered_audit_identity_guards(sources, fault):
    _, rows, save, execute, _ = audit_sources(sources)
    if fault == "metadata":
        rows[0]["metadata_sha256"] = "0" * 64
    elif fault == "trial":
        rows[0]["optuna_selected_trial_sha256"] = "0" * 64
    elif fault == "rounds":
        rows[0]["tree_count"] = "9"
    elif fault == "target":
        rows[0]["training_target"] = "wrong"
    else:
        rows[0]["selected_trial_agrees_stage1d"] = "False"
    save()
    with pytest.raises(builder.frozen.ContractError):
        execute()


@pytest.mark.parametrize("fault", ["relative", "overlap", "checkout"])
def test_external_metadata_paths_are_explicit_and_isolated(sources, fault):
    plan, _, _, _, _, _, root = sources
    manifest = {
        "repository_root": plan["repository_root"],
        "metadata_root": {
            "relative": "relative metadata",
            "overlap": str(root),
            "checkout": plan["repository_root"],
        }[fault],
    }
    with pytest.raises(builder.frozen.ContractError):
        builder.frozen.metadata_root(root, manifest)
