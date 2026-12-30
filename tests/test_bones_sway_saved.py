"""The saved table of how two animals carry their weight over their feet against itself, the walk it was read from and what the pages say."""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v23"


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def pendulum(beat: float) -> float:
    return 1.0 - 1.0 / math.cosh(beat / 2.0)


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v23/sway.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.bird, cls.run_of_it, cls.rex = (cls.table["walks"][name] for name in ("walk", "run", "rex"))

    bird: dict[str, Any]
    run_of_it: dict[str, Any]
    rex: dict[str, Any]

    def test_each_share_is_what_its_own_numbers_give(self) -> None:
        for name, one in self.table["walks"].items():
            with self.subTest(walk=name):
                self.assertAlmostEqual(one["beat"], one["step_s"] * math.sqrt(9.81 / one["height_m"]), places=4)
                self.assertAlmostEqual(one["pendulum"], pendulum(one["beat"]), places=5)
                for share, step in zip(one["pendulum_of_each"], one["steps_s"], strict=True):
                    self.assertAlmostEqual(share, pendulum(step * math.sqrt(9.81 / one["height_m"])), places=5)
                self.assertAlmostEqual(one["sway_heights"], one["sway_m"] / one["height_m"], places=5)
                if one["share"] is not None:
                    self.assertAlmostEqual(one["share"], one["sway_m"] / one["between_m"], places=4)
                low, middle, high = one["inside"]["in_m"]
                self.assertTrue(low <= middle <= high)
        self.assertIsNone(self.run_of_it["share"])
        self.assertLess(abs(self.run_of_it["between_m"]), 0.05 * self.run_of_it["height_m"])

    def test_the_tyrannosaurus_is_the_one_the_walk_was_saved_with(self) -> None:
        saved = read("v21/let_out.json")["walks"]["own.under"]
        self.assertAlmostEqual(self.rex["between_m"], saved["track_m"], places=4)
        # Fractions of a second between 319 frames, against the count of the frames with one foot down.
        self.assertAlmostEqual(self.rex["one_foot"]["time"], saved["one_down"] / 318, places=2)
        self.assertEqual((self.table["source"]["rex"]["study"], self.table["source"]["rex"]["name"]), ("bones-v21", "own.under"))
        self.assertEqual(self.table["source"]["bird"], read("v20/bird.json")["source"])
        self.assertAlmostEqual(self.rex["step_s"], 3.25)

    def test_the_two_walk_unlike_each_other(self) -> None:
        self.assertEqual((self.bird["inside"]["one_foot"], self.rex["inside"]["one_foot"]), (0.0, 1.0))
        self.assertLess(self.bird["inside"]["in_m"][2], 0.0)
        self.assertEqual(self.rex["one_foot"]["way"], 0.0)
        self.assertAlmostEqual(self.rex["share"], 1.0, delta=0.03)
        shares = [self.bird["share"], *self.table["hangs_on"].values()]
        low, high = self.bird["pendulum_of_each"]
        for share in shares:
            self.assertTrue(low < share < high, share)
        self.assertGreater(self.bird["one_foot"]["way"], 0.75)

    def test_the_page_says_what_the_table_holds(self) -> None:
        bird, rex = self.bird, self.rex
        rows = {
            "Weight's height": (f"{bird['height_m']:.3f} m", f"{rex['height_m']:.2f} m"),
            "Between the feet's lines": (f"{1000 * bird['between_m']:.0f} mm", f"{1000 * rex['between_m']:.0f} mm"),
            "Weight goes from side to side": (f"{1000 * bird['sway_m']:.0f} mm", f"{1000 * rex['sway_m']:.0f} mm"),
            "As a share of the way between the feet": (f"{bird['share']:.2f}", f"{rex['share']:.2f}"),
            "A falling body at the same pace": (f"{bird['pendulum']:.2f}", f"{rex['pendulum']:.2f}"),
            "Time spent on one foot": (percent(bird["one_foot"]["time"]), percent(rex["one_foot"]["time"])),
            "Way ahead made on one foot": (percent(bird["one_foot"]["way"]), percent(rex["one_foot"]["way"])),
            "One step takes": (f"{bird['step_s']:.2f} s", f"{rex['step_s']:.2f} s"),
        }
        for name, (first, second) in rows.items():
            self.assertIn(f"| {name} | {first} | {second} |", self.page)
        self.assertIn(f"It goes {percent(bird['share'])} of the way", self.page)
        self.assertIn(f"makes {percent(bird['one_foot']['way'])} of its way ahead while on one foot", self.page)
        self.assertIn(f"would go {percent(bird['pendulum'])} of the way at the bird's pace", self.page)
        self.assertIn(f"would go {percent(rex['pendulum'])} of the way", self.page)
        out = [-1000 * part for part in bird["inside"]["in_m"]]
        self.assertIn(f"weight is {out[2]:.0f} to {out[0]:.0f} mm outside the bones of its toes, and {out[1]:.0f} mm at the middle moment", self.page)
        self.assertIn(f"{rex['sway_heights']:.2f} of it and {bird['sway_heights']:.2f}", self.page)
        self.assertIn(f"It now goes {rex['sway_m']:.2f} m", self.page)
        hangs, agree = self.table["hangs_on"], self.table["agree"]
        self.assertIn(f"By the way the weight went it is {bird['share']:.2f}, and by the way the feet went {hangs['ahead_by_the_feet']:.2f}. With the feet's lines taken at the base of the toes it is {hangs['lines_at_the_joint']:.2f}", self.page)
        for share in ("down_from_0.02", "down_from_0.15"):
            self.assertAlmostEqual(hangs[share], bird["share"], places=2)
        self.assertIn("They took {:.2f} and {:.2f} s, and a pendulum gives {:.2f} and {:.2f}".format(*bird["steps_s"], *bird["pendulum_of_each"]), self.page)
        self.assertIn(f"the weight goes {1000 * agree['from_forces_m']:.1f} mm, and from the bones {1000 * agree['from_bones_m']:.1f} mm", self.page)
        self.assertGreater(agree["alike"], 0.99)

    def test_the_paces_are_told_as_they_are_worked_out(self) -> None:
        paces = self.table["paces"]
        self.assertEqual([paces[name]["steps_a_second"] for name in ("slowest", "likeliest", "quickest")], [0.41, 0.66, 0.84])
        self.assertAlmostEqual(paces["filmed"]["share"], self.rex["pendulum"], places=5)
        for name, one in paces.items():
            self.assertAlmostEqual(one["share"], pendulum(math.sqrt(9.81 / self.rex["height_m"]) / one["steps_a_second"]), places=4)
            self.assertAlmostEqual(one["sway_m"], one["share"] * self.rex["between_m"], places=4)
            said = f"{one['steps_a_second']:.2f}{', as filmed' if name == 'filmed' else ''}"
            self.assertIn(f"| {said} | {one['share']:.2f} | {one['sway_m']:.2f} m |", self.page)
        self.assertIn(f"{percent(paces['quickest']['share'])} to {percent(paces['slowest']['share'])}", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        told = [percent(self.bird["share"]), percent(self.bird["one_foot"]["way"]), percent(self.bird["pendulum"]), percent(self.rex["one_foot"]["way"])]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v23/README.md" in one)
            for number in told:
                self.assertRegex(line, rf"(?<!\d){number}")
        for page in ("v5", "v11", "v20", "v22"):
            self.assertIn("[Bones V23](../v23/README.md)", (BONES / page / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v23/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v23/*.json", "docs/bones/v23/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))
        self.assertIn("bones-sway-check", (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
        checked = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones_sway.py", "tools/bones/sway.py"):
            self.assertIn(name, checked)

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("walk", "pace"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)
        self.assertIn("`tools/bones/sway.py`", self.page)
        self.assertTrue((ROOT / "tools" / "bones" / "sway.py").is_file())


if __name__ == "__main__":
    unittest.main()
