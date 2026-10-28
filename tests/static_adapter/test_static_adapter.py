"""External-adapter checks and a real frozen-CLI comparison on invented GeoData."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from hydrobc_portable.build_static import classify_static_qc, prepare_static, run_static


class SyntheticStaticFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hydrobc static ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        examples = Path(__file__).resolve().parents[2] / "examples/static-synthetic"
        self.inputs = self.root / "input data"
        self.inputs.mkdir()
        for name in ("GeoData synthetic.txt", "static-science.json"):
            (self.inputs / name).write_bytes((examples / "input data" / name).read_bytes())
        self.path_config = self.root / "portable paths.json"
        self.paths = json.loads((examples / "paths.json").read_text())
        self.paths["output_root"] = "wrapper output"
        self.save_paths()
        self.science_path = self.inputs / "static-science.json"
        self.science = yaml.safe_load(self.science_path.read_text())

    def save_paths(self):
        self.path_config.write_text(json.dumps(self.paths), encoding="utf-8")

    def hashes(self):
        return {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [self.path_config, *self.inputs.iterdir()]
            if p.is_file()
        }


class AdapterPreparationTests(SyntheticStaticFixture):
    def test_preparation_changes_only_the_three_declared_paths(self):
        before = self.hashes()
        invocation = prepare_static(self.path_config)
        expected = copy.deepcopy(self.science)
        expected["paths"]["geodata"]["synthetic"] = str(self.inputs / "GeoData synthetic.txt")
        expected["paths"]["outputs"]["static"] = str(self.root / "wrapper output/static")
        expected["paths"]["outputs"]["qc"] = str(self.root / "wrapper output/qc")
        self.assertEqual(invocation.effective_config, expected)
        self.assertEqual(invocation.command[1:4], ("-m", "hydrobc.cli", "build-static"))
        self.assertEqual(self.hashes(), before)
        self.assertFalse((self.root / "wrapper output").exists())

    def test_existing_even_empty_run_root_is_refused(self):
        output = self.root / "wrapper output"
        output.mkdir()
        with self.assertRaisesRegex(FileExistsError, "nonexistent output root"):
            prepare_static(self.path_config)
        self.assertEqual(list(output.iterdir()), [])

    def test_frozen_qc_filename_convention_is_required(self):
        self.paths["outputs"]["qc"] = "qc/other.json"
        self.save_paths()
        with self.assertRaisesRegex(ValueError, "QC filename"):
            prepare_static(self.path_config)
        self.assertFalse((self.root / "wrapper output").exists())

    def test_missing_geodata_fails_before_writes(self):
        (self.inputs / "GeoData synthetic.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing input 'geodata'"):
            prepare_static(self.path_config)
        self.assertFalse((self.root / "wrapper output").exists())

    def test_unsafe_continent_label_is_refused(self):
        with self.assertRaisesRegex(ValueError, "filename-safe"):
            prepare_static(self.path_config, continent="../escape")

    def test_optional_mapping_rewrites_only_one_additional_path(self):
        self.science["static_descriptors"].update(
            merged_landcover_enabled=True, merged_landcover_mapping="toy mapping.json"
        )
        self.science_path.write_text(json.dumps(self.science), encoding="utf-8")
        mapping = self.inputs / "toy mapping.json"
        mapping.write_text("{}", encoding="utf-8")  # Path-role test, not a valid science mapping.
        self.paths["inputs"]["landcover_mapping"] = {"path": mapping.name, "kind": "file"}
        self.save_paths()
        effective = prepare_static(self.path_config).effective_config
        restored = copy.deepcopy(effective)
        restored["paths"] = self.science["paths"]
        restored["static_descriptors"]["merged_landcover_mapping"] = "toy mapping.json"
        self.assertEqual(restored, self.science)
        self.assertEqual(effective["static_descriptors"]["merged_landcover_mapping"], str(mapping))

    def test_failed_child_is_reported_and_cannot_be_rerun_over_same_root(self):
        before = self.hashes()
        fake = subprocess.CompletedProcess(
            [], 7, stdout="synthetic stdout", stderr="synthetic error"
        )
        with patch("hydrobc_portable.build_static.subprocess.run", return_value=fake):
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                run_static(self.path_config)
        self.assertEqual(caught.exception.returncode, 7)
        self.assertEqual(caught.exception.stderr, "synthetic error")
        self.assertEqual(self.hashes(), before)
        with self.assertRaises(FileExistsError):
            run_static(self.path_config)

    def test_input_hash_guard_detects_a_child_mutating_a_temporary_fixture(self):
        def mutate(*args, **kwargs):
            (self.inputs / "GeoData synthetic.txt").write_text(
                "injected mutation", encoding="utf-8"
            )
            return subprocess.CompletedProcess([], 0, stdout="", stderr="")

        with patch("hydrobc_portable.build_static.subprocess.run", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "input changed"):
                run_static(self.path_config)


class ScientificComparisonTests(SyntheticStaticFixture):
    def test_direct_legacy_and_portable_static_outputs(self):
        # Import here: a dependency/runtime failure is an ERROR, never a skipped science check.
        import numpy as np
        import xarray as xr

        before = self.hashes()
        direct_root = self.root / "direct output"
        direct_root.mkdir()
        direct = copy.deepcopy(self.science)
        direct["paths"]["geodata"]["synthetic"] = str(self.inputs / "GeoData synthetic.txt")
        direct["paths"]["outputs"]["static"] = str(direct_root / "static")
        direct["paths"]["outputs"]["qc"] = str(direct_root / "qc")
        direct_config = direct_root / "direct.yaml"
        direct_config.write_text(yaml.safe_dump(direct, sort_keys=False), encoding="utf-8")
        legacy = subprocess.run(
            [
                sys.executable,
                "-m",
                "hydrobc.cli",
                "build-static",
                "--config",
                str(direct_config),
                "--continent",
                "synthetic",
            ],
            cwd=direct_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        wrapped = run_static(self.path_config)
        self.assertEqual(wrapped.process.returncode, 0, wrapped.process.stderr)
        self.assertEqual(wrapped.qc_status, "PASS")
        wrapper_root = self.root / "wrapper output"
        with xr.open_dataset(direct_root / "static/static_descriptors_synthetic.nc") as a:
            legacy_ds = a.load()
        with xr.open_dataset(wrapper_root / "static/static_descriptors_synthetic.nc") as b:
            portable_ds = b.load()
        if os.environ.get("HYDROBC_EXPECT_NETCDF4") == "1":
            import netCDF4

            for root in (direct_root, wrapper_root):
                with netCDF4.Dataset(root / "static/static_descriptors_synthetic.nc") as dataset:
                    self.assertEqual(dataset.data_model, "NETCDF4")

        # Compare every decoded coordinate, data variable, dtype, attribute and NaN mask.
        xr.testing.assert_identical(legacy_ds, portable_ds)
        for name in legacy_ds.variables:
            if np.issubdtype(legacy_ds[name].dtype, np.number):
                np.testing.assert_array_equal(
                    np.isnan(legacy_ds[name].values), np.isnan(portable_ds[name].values)
                )
                np.testing.assert_allclose(
                    legacy_ds[name].values,
                    portable_ds[name].values,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
        np.testing.assert_array_equal(portable_ds.subid, [30, 10, 20, 40])
        np.testing.assert_array_equal(portable_ds.slc_class, [1, 2])
        expected = {
            "maindown": [-9999, 30, 30, -9999],
            "network_id": [30, 30, 30, 40],
            "area_local_km2": [3, 1, 2, 4],
            "area_model_km2": [6, 1, 2, 4],
            "elev_mean_basin": [70 / 3, 10, 20, 40],
            "slope_mean_local": [3, 1, np.nan, np.nan],
            "slope_mean_basin": [2.5, 1, np.nan, np.nan],
            "longitude": [2, 0, 1, 3],
            "latitude": [12, 10, 11, 13],
            "haroid": [9003, 9001, 9002, 9004],
            "slc_fraction_basin": [[7 / 24, 17 / 24], [1, 0], [0, 1], [0.5, 0.5]],
        }
        for name, values in expected.items():
            np.testing.assert_allclose(
                portable_ds[name].values, values, rtol=1e-7, atol=3e-6, equal_nan=True
            )

        reports = []
        for root in (direct_root, wrapper_root):
            reports.append(json.loads((root / "qc/topology_static_qc_synthetic.json").read_text()))
        self.assertEqual(reports[0]["geodata"], reports[1]["geodata"])
        self.assertEqual(set(reports[0]), set(reports[1]))
        for root, report in zip((direct_root, wrapper_root), reports, strict=True):
            self.assertEqual(report["output"], str(root / "static/static_descriptors_synthetic.nc"))
            self.assertEqual(
                report["topology"],
                {
                    "n_subbasins": 4,
                    "n_terminal_subbasins": 2,
                    "n_networks": 2,
                    "n_invalid_downstream": 0,
                    "n_cycle_nodes": 0,
                },
            )
            self.assertEqual(report["thresholds"], self.science["qc"]["topology"])
            self.assertEqual(report["static_qc"]["area_within_tolerance_fraction"], 1)
            self.assertEqual(report["static_qc"]["slc_within_tolerance_fraction"], 1)
        for key in ("continent", "topology", "thresholds"):
            self.assertEqual(reports[0][key], reports[1][key])
        self.assertEqual(set(reports[0]["static_qc"]), set(reports[1]["static_qc"]))
        for key, value in reports[0]["static_qc"].items():
            np.testing.assert_allclose(value, reports[1]["static_qc"][key], rtol=0, atol=0)
        effective = yaml.safe_load((wrapper_root / "effective.yaml").read_text())
        effective["paths"] = self.science["paths"]
        self.assertEqual(effective, self.science)
        self.assertEqual(self.hashes(), before)
        artifact_hashes = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in wrapper_root.rglob("*")
            if p.is_file()
        }
        with self.assertRaises(FileExistsError):
            run_static(self.path_config)
        self.assertEqual(
            artifact_hashes,
            {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in wrapper_root.rglob("*")
                if p.is_file()
            },
        )

    def test_check_is_structured_qc_not_a_process_failure(self):
        import numpy as np
        import xarray as xr

        fixture = self.inputs / "GeoData synthetic.txt"
        fixture.write_text(
            fixture.read_text().replace("3000000\t3000000\t6", "3000000\t2000000\t6"),
            encoding="utf-8",
        )
        before = self.hashes()
        direct_root = self.root / "direct CHECK output"
        direct_root.mkdir()
        direct = copy.deepcopy(self.science)
        direct["paths"]["geodata"]["synthetic"] = str(fixture)
        direct["paths"]["outputs"]["static"] = str(direct_root / "static")
        direct["paths"]["outputs"]["qc"] = str(direct_root / "qc")
        config = direct_root / "direct.yaml"
        config.write_text(yaml.safe_dump(direct), encoding="utf-8")
        legacy = subprocess.run(
            [
                sys.executable,
                "-m",
                "hydrobc.cli",
                "build-static",
                "--config",
                str(config),
                "--continent",
                "synthetic",
            ],
            cwd=direct_root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        report = json.loads((direct_root / "qc/topology_static_qc_synthetic.json").read_text())
        self.assertEqual(report["static_qc"]["area_within_tolerance_fraction"], 0.75)
        wrapped = run_static(self.path_config)
        self.assertEqual(wrapped.process.returncode, 0)
        self.assertEqual(wrapped.qc_status, "CHECK")
        for key in ("topology", "thresholds"):
            self.assertEqual(report[key], wrapped.qc_report[key])
        for key, value in report["static_qc"].items():
            np.testing.assert_allclose(value, wrapped.qc_report["static_qc"][key], rtol=0, atol=0)
        with xr.open_dataset(direct_root / "static/static_descriptors_synthetic.nc") as a:
            with xr.open_dataset(
                self.root / "wrapper output/static/static_descriptors_synthetic.nc"
            ) as b:
                xr.testing.assert_identical(a.load(), b.load())
        self.assertEqual(self.hashes(), before)
        self.paths["output_root"] = "separate CHECK CLI output"
        self.save_paths()
        cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "hydrobc_portable.build_static",
                "--config",
                str(self.path_config),
            ],
            cwd=direct_root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(cli.returncode, 3, cli.stderr)
        self.assertIn("Adapter status: CHECK", cli.stdout)

    def test_invalid_topology_fails_both_commands_without_scientific_outputs(self):
        fixture = self.inputs / "GeoData synthetic.txt"
        fixture.write_text(fixture.read_text().replace("30\t-9999", "30\t10"), encoding="utf-8")
        before = self.hashes()
        direct_root = self.root / "direct FAIL output"
        direct_root.mkdir()
        direct = copy.deepcopy(self.science)
        direct["paths"]["geodata"]["synthetic"] = str(fixture)
        direct["paths"]["outputs"]["static"] = str(direct_root / "static")
        direct["paths"]["outputs"]["qc"] = str(direct_root / "qc")
        config = direct_root / "direct.yaml"
        config.write_text(yaml.safe_dump(direct), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "hydrobc.cli",
            "build-static",
            "--config",
            str(config),
            "--continent",
            "synthetic",
        ]
        legacy = subprocess.run(command, cwd=direct_root, capture_output=True, text=True)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("directed cycle", legacy.stderr)
        wrapped = subprocess.run(
            [
                sys.executable,
                "-m",
                "hydrobc_portable.build_static",
                "--config",
                str(self.path_config),
            ],
            cwd=direct_root,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(wrapped.returncode, 0)
        self.assertIn("Adapter status: FAIL", wrapped.stderr)
        for root in (direct_root, self.root / "wrapper output"):
            self.assertFalse(list(root.rglob("*.nc")))
            self.assertFalse(list(root.rglob("topology_static_qc_*.json")))
        self.assertEqual(self.hashes(), before)


class QCStatusTests(unittest.TestCase):
    def report(self):
        return {
            "topology": {
                "n_subbasins": 4,
                "n_terminal_subbasins": 2,
                "n_networks": 2,
                "n_invalid_downstream": 0,
                "n_cycle_nodes": 0,
            },
            "static_qc": {"area_within_tolerance_fraction": 1, "slc_within_tolerance_fraction": 1},
        }

    def test_valid_complete_qc_passes(self):
        self.assertEqual(classify_static_qc(self.report()), "PASS")

    def test_valid_incomplete_qc_requires_review(self):
        report = self.report()
        report["static_qc"]["slc_within_tolerance_fraction"] = 0.5
        self.assertEqual(classify_static_qc(report), "CHECK")

    def test_missing_or_nonfinite_qc_cannot_pass(self):
        with self.assertRaises(ValueError):
            classify_static_qc({})
        for value in (float("nan"), 1.1, True):
            report = self.report()
            report["static_qc"]["area_within_tolerance_fraction"] = value
            with self.assertRaises(ValueError):
                classify_static_qc(report)


if __name__ == "__main__":
    unittest.main()
