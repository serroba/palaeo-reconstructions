import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import explore

ROOT = Path(__file__).resolve().parents[1]


def make_recipe(target):
    """The Blender arguments a Makefile target runs, with its variables expanded."""
    text = (ROOT / "Makefile").read_text()
    variables = dict(re.findall(r"^(\w+) \??= (.*)$", text, re.MULTILINE))
    line = re.search(rf"^{re.escape(target)}:.*\n\t(.*)$", text, re.MULTILINE)[1]
    while "$(" in line:
        line = re.sub(r"\$\((\w+)\)", lambda m: variables[m[1]], line)
    words = shlex.split(line)[1:]
    return words[:-1] if words[-1] == "--" else words


class ExploreTests(unittest.TestCase):
    def test_names_are_unique_and_never_look_like_numbers(self):
        keys = [e.key for e in explore.ENTRIES]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse([k for k in keys if k.isdigit() or k != k.lower()])

    def test_everything_listed_in_a_fresh_checkout_can_be_opened(self):
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.split("\n")
        for entry in explore.ENTRIES:
            with self.subTest(entry.key):
                if entry.recipe or entry.copy_of or entry.optional:
                    # Generated on demand, so it must stay out of version control.
                    self.assertTrue(entry.path.startswith("build/"))
                    self.assertTrue(entry.optional or entry.blender)
                else:
                    self.assertTrue((ROOT / entry.path).is_file())
                    if tracked != [""]:
                        self.assertIn(entry.path, tracked)
                for source in (entry.copy_of, entry.guide, *entry.recipe[:1]):
                    self.assertTrue(not source or (ROOT / source).is_file())

    def test_studies_are_built_exactly_as_the_makefile_builds_them(self):
        built = [e for e in explore.ENTRIES if e.recipe]
        self.assertTrue(built)
        for entry in built:
            with self.subTest(entry.key):
                command = explore.build_command("blender", entry)
                self.assertEqual(command[1:], make_recipe(entry.make))
                self.assertIn("--disable-autoexec", command)

    def test_the_master_is_opened_as_a_copy_that_keeps_local_edits(self):
        entry = explore.choose("rex")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            master = root / entry.copy_of
            master.parent.mkdir(parents=True)
            master.write_bytes(b"master")
            copy = explore.prepare(entry, None, root=root)
            self.assertNotEqual(copy, master)
            self.assertEqual(copy.read_bytes(), b"master")

            copy.write_bytes(b"edited")
            later = master.stat().st_mtime + 10
            os.utime(copy, (later, later))
            self.assertEqual(explore.prepare(entry, None, root=root).read_bytes(), b"edited")
            self.assertEqual(
                explore.prepare(entry, None, rebuild=True, root=root).read_bytes(), b"master"
            )

            master.write_bytes(b"updated")
            os.utime(master, (later + 10, later + 10))
            self.assertEqual(explore.prepare(entry, None, root=root).read_bytes(), b"updated")
            self.assertEqual(master.read_bytes(), b"updated")

    def test_optional_entries_appear_only_once_built(self):
        listed = explore.visible()
        for entry in explore.ENTRIES:
            if entry.optional:
                self.assertEqual(entry in listed, (ROOT / entry.path).is_file())
            else:
                self.assertIn(entry, listed)
        self.assertIs(explore.choose("1"), listed[0])
        self.assertIsNone(explore.choose("0"))
        self.assertIsNone(explore.choose(str(len(listed) + 1)))

    def test_a_named_blender_must_exist(self):
        with mock.patch.dict(os.environ, {"BLENDER": "/nowhere/blender"}):
            with self.assertRaises(SystemExit):
                explore.find_blender()
            self.assertEqual(explore.find_blender(sys.executable), sys.executable)

    def test_missing_blender_explains_the_install_and_opens_nothing(self):
        options = mock.Mock(blender=None, rebuild=False, path=False)
        with (
            mock.patch.object(explore, "find_blender", return_value=None),
            mock.patch.object(explore, "show") as show,
            mock.patch("builtins.print") as said,
        ):
            self.assertEqual(explore.open_entry(explore.choose("rex"), options), 1)
        show.assert_not_called()
        self.assertIn("blender.org/download", said.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
