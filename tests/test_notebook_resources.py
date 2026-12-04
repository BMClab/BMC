"""Notebooks declare readdata and resolve repository files cleanly."""

import ast
import re
import tempfile
import tomllib
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from readdata import repo_file as _repo_file

ROOT = Path(__file__).resolve().parents[1]
BMC_BASE_URL = "https://raw.githubusercontent.com/BMClab/BMC/master/"
repo_file = partial(_repo_file, base_url=BMC_BASE_URL)


def resource_import_cells():
    """Load actual notebook resolver cells without running their other examples."""
    for path in sorted((ROOT / "notebooks").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        if not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "repo_file"
            for node in ast.walk(tree)
        ):
            continue
        cells = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_"
            and any(
                isinstance(item, ast.ImportFrom) and item.module == "readdata"
                for item in ast.walk(node)
            )
        ]
        if len(cells) != 1:
            raise AssertionError(
                f"{path.name} must import readdata in one cell"
            )
        cell = cells[0]
        cell.decorator_list = []
        yield path, text, ast.unparse(cell)


class NotebookResourceImportTests(unittest.TestCase):
    def test_every_resource_notebook_declares_readdata_and_exports_repo_file(self):
        checked = 0
        for path, text, code in resource_import_cells():
            with self.subTest(notebook=path.name):
                block = re.search(
                    r"^# /// script\n(.*?)^# ///$", text, re.MULTILINE | re.DOTALL
                )
                self.assertIsNotNone(block, f"{path.name} needs PEP 723 script metadata")
                metadata = tomllib.loads(
                    "\n".join(
                        line.removeprefix("#").lstrip()
                        for line in block[1].splitlines()
                    )
                )
                deps = metadata.get("dependencies", [])
                self.assertTrue(
                    any(dep.startswith("readdata") for dep in deps),
                    f"{path.name} must declare readdata in script dependencies",
                )
                namespace = {}
                exec(code, namespace)  # noqa: S102 - Exercise the actual repository notebook cell.
                (resolver,) = namespace["_"]()
                self.assertTrue(callable(resolver))
                checked += 1
        self.assertGreater(checked, 0)


class NotebookResourceTests(unittest.TestCase):
    def test_course_notebook_finds_repository_data_without_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "data").mkdir()
            wanted = root / "data" / "example.txt"
            wanted.write_text("measured data")
            course = root / "courses" / "example"
            course.mkdir(parents=True)
            with patch("marimo.notebook_dir", return_value=course):
                self.assertEqual(repo_file("data/example.txt"), wanted)

    def test_rejects_escape_from_repository(self):
        with self.assertRaises(ValueError):
            repo_file("../outside.txt")

    def test_missing_notebook_location_does_not_prevent_remote_fallback(self):
        response = SimpleNamespace(status=200, data=b"1,2\n")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("marimo.notebook_dir", return_value=None),
            patch("pathlib.Path.cwd", return_value=Path(folder)),
            patch("tempfile.gettempdir", return_value=folder),
            patch("urllib3.request", return_value=response),
        ):
            result = repo_file("data/example with spaces.csv")
            self.assertEqual(result.read_bytes(), b"1,2\n")

    def test_failed_download_does_not_create_cached_file(self):
        response = SimpleNamespace(status=404, data=b"not found")
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch("marimo.notebook_dir", return_value=None),
                patch("pathlib.Path.cwd", return_value=Path(folder)),
                patch("tempfile.gettempdir", return_value=folder),
                patch("urllib3.request", return_value=response),
                self.assertRaises(OSError),
            ):
                repo_file("data/nonexistent.csv")
            self.assertFalse(list(Path(folder).rglob("*.csv")))
