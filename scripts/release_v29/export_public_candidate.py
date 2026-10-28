"""Create a fresh code-only, history-free PRIVATE candidate; never publish it."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
from pathlib import Path

ROOT_FILES = ("README.md", "pyproject.toml", "LICENSE", "NOTICE.md", "CITATION.cff", ".gitignore")
DOCS = (
    "docs/PAPER_RELEASE_GUIDE.md",
    "docs/RELEASE_VALIDATION.md",
    "docs/RECOVERED_CODE_MANIFEST.json",
    "docs/SCIENTIFIC_CORE_SHA256.json",
    "docs/schemas/private_reference_crosswalks.schema.json",
    "docs/validation/frozen-january-compatibility.json",
    "environment/freja-reference-versions.txt",
    "environment/portable-python311.txt",
)
TOOLS = (
    "build_private_inference_manifest.py",
    "inspect_private_schemas.py",
    "private_reference_preflight.py",
    "export_public_candidate.py",
)
EXAMPLES = (
    "examples/portable/synthetic-paths.json",
    "examples/portable/synthetic-directory.json",
    "examples/portable/input data/toy_values.json",
    "examples/static-synthetic/paths.json",
    "examples/static-synthetic/input data/static-science.json",
    "examples/static-synthetic/input data/GeoData synthetic.txt",
)
CI = ".github/workflows/hydrobc-release-candidate.yml"


def no_links(path):
    path = Path(os.path.abspath(path))
    for ancestor in [*reversed(path.parents), path]:
        try:
            info = ancestor.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Linked/reparse export paths refused")
    return path.resolve()


def selected_files(root):
    names = {*ROOT_FILES, *DOCS, *EXAMPLES, CI}
    names.update("scripts/release_v29/" + name for name in TOOLS)
    for prefix in (
        "source/hydrobc",
        "source/hydrobc_portable",
        "tests",
        "scripts/frozen_paper",
        "scripts/paper_workflows",
    ):
        for path in (root / prefix).rglob("*.py"):
            names.add(path.relative_to(root).as_posix())
    return sorted(names)


def export(root, destination):
    root, destination = no_links(root), no_links(destination)
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError("Export destination must be fresh with an existing parent")
    if destination.is_relative_to(root) or root.is_relative_to(destination):
        raise ValueError("Export and checkout must not overlap")
    files = selected_files(root)
    if len([p for p in files if p.startswith("source/hydrobc/")]) != 23:
        raise ValueError("Exactly the 23 scientific modules are required")
    recovered = json.loads((root / "docs/RECOVERED_CODE_MANIFEST.json").read_text())
    recovered = {record["path"]: record for record in recovered["source_files"]}
    blobs, manifest = {}, []
    for relative in files:
        path = no_links(root / relative)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Missing allowlisted regular file")
        data = path.read_bytes()
        if relative.endswith(".py"):
            data = data.replace(b"\r\n", b"\n")
        # Prevent actual account/institution roots; synthetic foreign-path tests remain valid.
        if re.search(
            rb"(?i)(?:[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][a-z0-9_.-]+|"
            rb"(?<![a-z0-9])/(?:home|scratch|nobackup|proj)/[a-z0-9_.-]+)",
            data,
        ):
            raise ValueError("Private absolute path detected; review source locally")
        if relative in recovered:
            if hashlib.sha256(data).hexdigest() != recovered[relative]["candidate_sha256"]:
                raise ValueError("Recovered source manifest mismatch")
        blobs[relative] = data
        manifest.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "asset_class": "RECOVERED_CODE"
                if relative in recovered
                else "SYNTHETIC_INPUT"
                if relative.startswith("examples/")
                else "SANITIZED_EVIDENCE"
                if relative.startswith("docs/validation/")
                else "SOFTWARE",
                "rights": "PENDING_REVIEW" if relative in recovered else "CLEARED",
                "provenance": "PRESERVATION_VERIFIED_AUTHOR_SCOPE_PENDING"
                if relative in recovered
                else "REPOSITORY_MIT_OR_NEW_SYNTHETIC_ENGINEERING",
            }
        )
    # All validation precedes the exclusive output claim; there is no Git history.
    no_links(destination)
    destination.mkdir()
    for relative, data in blobs.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, manifest[0].keys())
    writer.writeheader()
    writer.writerows(manifest)
    (destination / "RELEASE_FILE_MANIFEST.csv").write_text(output.getvalue(), encoding="utf-8")
    excluded = {
        "publication_approved": False,
        "inherited_git_history": False,
        "excluded_restricted_asset_classes": [
            "observed_discharge",
            "raw_or_processed_hindcasts",
            "private_training_tables",
            "real_model_weights",
            "station_case_predictions",
            "evaluation_tables",
            "unreviewed_geometries",
            "original_figure_artwork",
            "private_audit_manifests",
        ],
        "pending_code_files": len(recovered),
        "source_files": len(manifest),
        "note": "Private review candidate; source-license scope is not cleared by hashes.",
    }
    (destination / "RELEASE_BOUNDARY.json").write_text(json.dumps(excluded, indent=2) + "\n")
    return excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = export(args.source_root, args.destination)
    except (OSError, ValueError) as error:
        # Only static diagnostics, never source content or a source path.
        print(
            json.dumps(
                {
                    "status": "EXPORT_STOP",
                    "diagnostic": str(error)
                    if isinstance(error, ValueError)
                    else type(error).__name__,
                }
            )
        )
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
