"""Tests for the tool that runs the test files side by side, on made-up folders of them."""

from __future__ import annotations

import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import run_tests

CASE = "import unittest\n\n\nclass One(unittest.TestCase):\n"
PASSES = CASE + "    def test_a(self) -> None:\n        pass\n\n    def test_b(self) -> None:\n        pass\n"
FAILS = CASE + "    def test_c(self) -> None:\n        self.fail('as it should')\n"
SKIPS = CASE + "    @unittest.skip('not here')\n    def test_d(self) -> None:\n        pass\n"
THREADS = "import os\n" + CASE + "    def test_e(self) -> None:\n        self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '1')\n"


class RunTests(unittest.TestCase):
    def said(self, files: dict[str, str]) -> tuple[str, str | None]:
        """What is printed for a folder of these files, and what it fails with."""
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()) as out:
            folder = Path(name) / "tests"
            folder.mkdir()
            for file, text in files.items():
                (folder / file).write_text(text, encoding="utf-8")
            try:
                run_tests.main(["--tests", str(folder), "--jobs", "2"])
            except SystemExit as stop:
                return out.getvalue(), str(stop.code)
        return out.getvalue(), None

    def test_every_test_of_every_file_is_run_and_told(self) -> None:
        out, stop = self.said({"test_one.py": PASSES, "test_two.py": THREADS, "helper.py": "raise ImportError\n"})
        self.assertIsNone(stop)
        self.assertEqual(sorted(re.findall(r"^(test_\w) .*\.\.\. ok$", out, re.MULTILINE)), ["test_a", "test_b", "test_e"])
        self.assertIn("3 tests in 2 files", out)

    def test_one_file_that_fails_fails_the_run_and_the_others_are_still_run(self) -> None:
        out, stop = self.said({"test_one.py": PASSES, "test_two.py": FAILS, "test_three.py": "raise ImportError('gone')\n", "test_four.py": "import os\nos._exit(3)\n"})
        self.assertEqual(stop, "failed: test_four.py, test_three.py, test_two.py")
        self.assertIn("as it should", out)
        self.assertIn("gone", out)
        self.assertIn("test_one.py: passed", out)

    def test_a_file_with_no_test_in_it_and_a_folder_with_no_file_fail(self) -> None:
        self.assertEqual(self.said({"test_one.py": PASSES, "test_none.py": "x = 1\n"})[1], "failed: test_none.py")
        self.assertIn("no test files", self.said({})[1] or "")

    def test_a_skipped_test_is_told_as_the_checks_look_for_it(self) -> None:
        out, stop = self.said({"test_one.py": SKIPS})
        self.assertIsNone(stop)
        self.assertIn("... skipped", out)


if __name__ == "__main__":
    unittest.main()
