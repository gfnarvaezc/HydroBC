"""Standard-library tests: synthetic files only, no frozen scientific imports."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hydrobc_portable import resolve_config, write_plan


class PortablePathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hydrobc paths ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config_dir = self.root / "config files"
        self.config_dir.mkdir()
        self.source = self.root / "input data"
        self.source.mkdir()
        self.fixture = self.source / "numbers.json"
        self.fixture.write_text('{"synthetic": [0, 1, 2]}\n', encoding="utf-8")
        self.output = self.root / "run output"
        self.config_path = self.config_dir / "paths.json"
        self.config = {
            "schema_version": 1,
            "input_root": "../input data",
            "output_root": "../run output",
            "inputs": {"toy": {"path": "numbers.json", "kind": "file"}},
            "outputs": {"plan": "plans/resolved paths.json"},
        }
        self.save()

    def save(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def symlink(self, link, target, *, directory=False):
        try:
            link.symlink_to(target, target_is_directory=directory)
        except (OSError, NotImplementedError) as exc:
            if os.name == "nt":
                self.skipTest(f"Host does not permit symlinks: {exc}")
            raise

    def test_relative_roots_and_spaces_are_config_relative(self):
        plan = resolve_config(self.config_path)
        self.assertEqual(plan.input_root, self.source)
        self.assertEqual(plan.output_root, self.output)
        self.assertEqual(plan.inputs["toy"], self.fixture)
        self.assertEqual(plan.outputs["plan"], self.output / "plans/resolved paths.json")

    def test_preflight_is_read_only(self):
        before = self.fixture.read_bytes(), self.config_path.read_bytes()
        resolve_config(self.config_path)
        self.assertFalse(self.output.exists())
        self.assertEqual(before, (self.fixture.read_bytes(), self.config_path.read_bytes()))

    def test_native_absolute_roots_and_entries(self):
        self.config["input_root"] = str(self.source)
        self.config["output_root"] = str(self.output)
        self.config["inputs"]["toy"]["path"] = str(self.fixture)
        self.config["outputs"]["plan"] = str(self.output / "absolute.json")
        self.save()
        plan = resolve_config(self.config_path)
        self.assertEqual(plan.inputs["toy"], self.fixture)
        self.assertEqual(plan.outputs["plan"], self.output / "absolute.json")

    def test_root_overrides_do_not_change_the_config(self):
        alternate = self.root / "alternate input"
        alternate.mkdir()
        (alternate / "numbers.json").write_text("{}", encoding="utf-8")
        before = self.config_path.read_bytes()
        plan = resolve_config(
            self.config_path, input_root="../alternate input", output_root="../alternate output"
        )
        self.assertEqual(plan.input_root, alternate)
        self.assertEqual(plan.output_root, self.root / "alternate output")
        self.assertEqual(self.config_path.read_bytes(), before)

    def test_missing_input_fails_before_creating_outputs(self):
        self.fixture.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing input 'toy'"):
            resolve_config(self.config_path)
        self.assertFalse(self.output.exists())

    def test_missing_input_root(self):
        self.config["input_root"] = "../absent"
        self.save()
        with self.assertRaisesRegex(NotADirectoryError, "Input root"):
            resolve_config(self.config_path)

    def test_input_kind_checked_and_directory_supported(self):
        self.config["inputs"]["toy"]["kind"] = "directory"
        self.save()
        with self.assertRaisesRegex(ValueError, "not a directory"):
            resolve_config(self.config_path)
        self.config["inputs"]["toy"]["path"] = "."
        self.save()
        self.assertEqual(resolve_config(self.config_path).inputs["toy"], self.source)

    def test_input_path_cannot_escape_root(self):
        outside = self.root / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        for value in ("../outside.json", str(outside)):
            with self.subTest(value=value):
                self.config["inputs"]["toy"]["path"] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "escapes the input root"):
                    resolve_config(self.config_path)

    def test_output_path_cannot_escape_root(self):
        for value in ("../outside.json", str(self.fixture), "."):
            with self.subTest(value=value):
                self.config["outputs"]["plan"] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "below the output root"):
                    resolve_config(self.config_path)
        self.assertFalse(self.output.exists())

    def test_roots_cannot_overlap_in_either_direction(self):
        for destination in (self.source, self.source / "nested", self.root):
            with self.subTest(destination=destination):
                self.config["output_root"] = str(destination)
                self.save()
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    resolve_config(self.config_path)

    def test_output_root_cannot_contain_config(self):
        self.config["output_root"] = str(self.config_dir)
        self.save()
        with self.assertRaisesRegex(ValueError, "configuration file"):
            resolve_config(self.config_path)

    def test_output_root_cannot_be_a_file(self):
        blocked = self.root / "not a directory"
        blocked.write_text("untouched", encoding="utf-8")
        self.config["output_root"] = str(blocked)
        self.save()
        with self.assertRaisesRegex(NotADirectoryError, "Output root"):
            resolve_config(self.config_path)

    def test_existing_outputs_are_not_overwritten(self):
        target = self.output / "plans/resolved paths.json"
        target.parent.mkdir(parents=True)
        target.write_text("preserve this", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "refusing overwrite"):
            resolve_config(self.config_path)
        self.assertEqual(target.read_text(), "preserve this")

    def test_output_parent_cannot_be_a_file(self):
        self.output.mkdir()
        (self.output / "plans").write_text("preserve this", encoding="utf-8")
        with self.assertRaisesRegex(NotADirectoryError, "non-directory parent"):
            resolve_config(self.config_path)
        self.assertEqual((self.output / "plans").read_text(), "preserve this")

    def test_conflicting_output_files_are_rejected(self):
        for value in ("plans/resolved paths.json", "plans/resolved paths.json/child.json", "plans"):
            with self.subTest(value=value):
                self.config["outputs"]["other"] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "coincide or contain"):
                    resolve_config(self.config_path)

    def test_unknown_schema_fields_and_duplicate_keys_are_rejected(self):
        self.config["unexpected"] = "typo"
        self.save()
        with self.assertRaisesRegex(ValueError, "exactly"):
            resolve_config(self.config_path)
        self.config_path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate configuration key"):
            resolve_config(self.config_path)

    def test_invalid_schema_and_path_types(self):
        for version in (True, "1", 2):
            with self.subTest(version=version):
                self.config["schema_version"] = version
                self.save()
                with self.assertRaisesRegex(ValueError, "schema_version"):
                    resolve_config(self.config_path)
        self.config["schema_version"] = 1
        self.config["outputs"]["plan"] = None
        self.save()
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            resolve_config(self.config_path)

    def test_ambiguous_or_foreign_windows_paths_are_rejected(self):
        values = ("C:relative", "\\relative") if os.name == "nt" else ("C:/data", "a\\b")
        for value in values:
            with self.subTest(value=value):
                self.config["input_root"] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "Windows paths"):
                    resolve_config(self.config_path)

    def test_windows_filename_aliases_are_rejected_on_every_host(self):
        for value in ("file.json:metadata", "CON", "nul.txt", "COM1.json", "LPT¹", "name. "):
            with self.subTest(value=value):
                self.config["outputs"]["plan"] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "not portable to Windows"):
                    resolve_config(self.config_path)

    def test_windows_device_namespaces_are_rejected(self):
        self.config["output_root"] = r"\\?\C:\device"
        self.save()
        with self.assertRaisesRegex(ValueError, "device namespaces"):
            resolve_config(self.config_path)

    def test_plan_path_mappings_cannot_be_mutated(self):
        plan = resolve_config(self.config_path)
        with self.assertRaises(TypeError):
            plan.outputs["plan"] = self.fixture
        with self.assertRaises(TypeError):
            plan.inputs["toy"] = self.root

    def test_write_rejects_changed_configuration(self):
        plan = resolve_config(self.config_path)
        self.config["outputs"]["plan"] = "different.json"
        self.save()
        with self.assertRaisesRegex(ValueError, "Path plan changed"):
            write_plan(plan, "plan")
        self.assertFalse(self.output.exists())

    def test_input_symlink_cannot_escape_root(self):
        target = self.root / "outside.json"
        target.write_text("{}", encoding="utf-8")
        self.symlink(self.source / "linked.json", target)
        self.config["inputs"]["toy"]["path"] = "linked.json"
        self.save()
        with self.assertRaisesRegex(ValueError, "escapes the input root"):
            resolve_config(self.config_path)

    def test_dangling_output_symlink_is_not_followed(self):
        self.output.mkdir()
        self.symlink(self.output / "linked.json", self.output / "absent.json")
        self.config["outputs"]["plan"] = "linked.json"
        self.save()
        with self.assertRaisesRegex(FileExistsError, "symlink"):
            resolve_config(self.config_path)
        self.assertFalse((self.output / "absent.json").exists())

    def test_write_rejects_retargeted_output_ancestor(self):
        plan = resolve_config(self.config_path)
        self.output.mkdir()
        self.symlink(self.output / "plans", self.source, directory=True)
        with self.assertRaisesRegex(ValueError, "below the output root"):
            write_plan(plan, "plan")
        self.assertFalse((self.source / "resolved paths.json").exists())

    def test_write_plan_creates_only_named_output_and_preserves_inputs(self):
        before = self.fixture.read_bytes()
        plan = resolve_config(self.config_path)
        target = write_plan(plan, "plan")
        self.assertEqual(target, self.output / "plans/resolved paths.json")
        self.assertEqual(json.loads(target.read_text())["inputs"]["toy"], str(self.fixture))
        self.assertEqual(self.fixture.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            write_plan(plan, "plan")

    def test_unknown_write_target_has_no_side_effects(self):
        plan = resolve_config(self.config_path)
        with self.assertRaisesRegex(ValueError, "Unknown plan output"):
            write_plan(plan, "absent")
        self.assertFalse(self.output.exists())

    def test_cli_from_unrelated_working_directory(self):
        unrelated = self.root / "unrelated cwd"
        unrelated.mkdir()
        result = subprocess.run(
            [sys.executable, "-m", "hydrobc_portable", "--config", str(self.config_path)],
            cwd=unrelated,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["input_root"], str(self.source))
        self.assertFalse(self.output.exists())

    def test_cli_missing_input_is_clear_and_does_not_write(self):
        self.fixture.unlink()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "hydrobc_portable",
                "--config",
                str(self.config_path),
                "--write-plan",
                "plan",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing input 'toy'", result.stderr)
        self.assertFalse(self.output.exists())

    def test_symlink_cannot_redirect_output_into_inputs(self):
        self.output.mkdir()
        link = self.output / "plans"
        self.symlink(link, self.source, directory=True)
        with self.assertRaisesRegex(ValueError, "below the output root"):
            resolve_config(self.config_path)


if __name__ == "__main__":
    unittest.main()
