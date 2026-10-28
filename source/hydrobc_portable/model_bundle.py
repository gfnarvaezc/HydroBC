"""Native frozen-model deployment with hash-bound identity and explicit input contracts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import frozen_inference as fi


def compact_feature_hash(features):
    return hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest()


@dataclass
class FrozenMonthlyModel:
    """An existing model, never fitted or reconfigured by this interface."""

    model: object
    identity: dict
    features: list[str]

    def predict(self, frame, *, missing_mask_sha256=None):
        frame = fi.normalize_keys(frame)
        fi.require(not frame.empty, "Empty prediction input")
        month = self.identity["initialization_month"]
        fi.require(frame.init_time.dt.month.eq(month).all(), "Initialization/model month mismatch")
        if "initial_month" in frame:
            fi.require(
                frame.initial_month.eq(month).all(), "Explicit initialization month mismatch"
            )
        delta = (
            (frame.valid_time.dt.year - frame.init_time.dt.year) * 12
            + frame.valid_time.dt.month
            - frame.init_time.dt.month
        )
        fi.require(
            delta.eq(frame.lead).all() and frame.lead.between(0, 6).all(),
            "Verification month/lead mismatch",
        )
        if self.identity["experiment"] == "PRE2006_B1":
            fi.require(
                frame.valid_time.ge(pd.Timestamp("2006-01-01")).all()
                and frame.valid_time.lt(pd.Timestamp("2017-01-01")).all(),
                "B1 verification outside temporal holdout",
            )
        # Default is no missing predictors; original NaNs require an explicitly bound mask.
        expected = missing_mask_sha256 or fi.digest(
            np.zeros((len(frame), len(self.features)), dtype="uint8").tobytes()
        )
        matrix = fi.predictors(frame, self.features, expected)
        values = fi.scientific_outputs(
            matrix.Streamflow.to_numpy(dtype=np.float32), self.model.predict(matrix)
        )
        output = frame[fi.KEYS].copy()
        # Retain the original physical mean required by the frozen member-shift routine.
        output["Streamflow"] = matrix.Streamflow.to_numpy(dtype=np.float32)
        for name, value in values.items():
            output[name] = value
        return output


def load_bundle(directory, expected_manifest_sha256):
    """Load only regular local files, authenticated against a reviewed bundle manifest."""
    root = fi.no_links(Path(directory))
    fi.require(root.is_dir(), "Bundle directory absent")
    manifest = fi.no_links(root / "bundle.json")
    fi.require(manifest.stat().st_size <= 2 * 1024 * 1024, "Bundle manifest size limit")
    raw = manifest.read_bytes()
    fi.require(fi.digest(raw) == expected_manifest_sha256, "Bundle manifest identity mismatch")
    card = fi.read_json(raw)
    fi.require(card["schema_version"] == 1, "Unknown model bundle schema")
    fi.require(
        card["experiment"] in {"FULL_PERIOD", "PRE2006_B1"}
        and type(card["initialization_month"]) is int
        and 1 <= card["initialization_month"] <= 12,
        "Invalid model family/month",
    )
    fi.require(
        not (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
        or card.get("synthetic") is True,
        "Original model bundles are local-only",
    )
    fi.require(
        card["input_units"] == "mm/day" and card["target_mode"] == "log_residual",
        "Model units/target contract mismatch",
    )
    metadata, _ = fi.artifact(root, card["metadata"])
    metadata = fi.read_json(metadata)
    features = fi.schema(metadata, metadata["features"])
    fi.require(
        compact_feature_hash(features) == card["ordered_features_sha256"],
        "Ordered model feature identity mismatch",
    )
    rounds = card["boosting_rounds"]
    fi.require(
        type(rounds) is int
        and rounds > 0
        and rounds == metadata["params"]["n_estimators"]
        and metadata["diagnostics"]["best_iteration"] + 1 == rounds,
        "Model metadata round-count mismatch",
    )
    model, _ = fi.artifact(root, card["model"])
    native = fi.load_model(model, features, rounds)
    return FrozenMonthlyModel(native, card, features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--missing-mask-sha256")
    args = parser.parse_args()
    try:
        source = fi.no_links(args.input)
        destination = fi.no_links(args.output_directory)
        bundle = fi.no_links(args.bundle)
        fi.require(
            not destination.exists() and destination.parent.is_dir(),
            "Output directory must be fresh",
        )
        fi.require(
            not fi.overlaps(destination, bundle)
            and not destination.is_relative_to(source)
            and not source.is_relative_to(destination),
            "Input/output overlap",
        )
        fi.require(
            not any((p / ".git").exists() for p in [destination, *destination.parents]),
            "Private prediction outputs must stay outside Git",
        )
        fi.require(
            source.is_file() and source.stat().st_size <= fi.MAX_BYTES,
            "Predictor input size limit; use bounded monthly/batch inputs",
        )
        data = source.read_bytes()
        fi.require(fi.digest(data) == args.input_sha256, "Predictor input identity mismatch")
        model = load_bundle(bundle, args.bundle_sha256)
        frame = fi.table(data, [*fi.KEYS, *model.features])
        output = model.predict(frame, missing_mask_sha256=args.missing_mask_sha256)
        fi.require(fi.digest(source.read_bytes()) == args.input_sha256, "Input changed")
        destination.mkdir()
        output.to_parquet(destination / "predictions_PRIVATE.parquet", index=False)
        report = {
            "status": "PASS",
            "cases": len(output),
            "features": len(model.features),
            "experiment": model.identity["experiment"],
            "initialization_month": model.identity["initialization_month"],
            "input_units": "mm/day",
            "source_unchanged": True,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("hydrobc", "numpy", "pandas", "xgboost", "pyarrow")
            },
        }
        (destination / "summary.json").write_text(json.dumps(report, indent=2))
    except Exception as error:
        message = str(error) if isinstance(error, fi.ContractError) else type(error).__name__
        print(json.dumps({"status": "FAIL", "diagnostic": message}))
        return 2
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
