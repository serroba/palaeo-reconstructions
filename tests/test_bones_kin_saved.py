"""What Bones V32's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import statistics
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v32"
MIDDLE = "**{}**"


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v32/kin.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.all, cls.animals, cls.bird = cls.table["all"], cls.table["animals"], cls.table["tinamou"]

    all: dict[str, Any]
    animals: dict[str, Any]
    bird: dict[str, Any]

    def test_told_their_own_walks_they_are_as_the_last_study_told_them(self) -> None:
        before = read("v29/few.json")
        legs = before["legs"]
        self.assertAlmostEqual(self.all["own"]["steps"], legs["alligator.down"]["told"]["knee"], delta=1.01e-4)
        self.assertEqual((self.all["own"]["not_found"], self.table["steps"], self.table["moments"]), (legs["alligator.down"]["told"]["not_found"], legs["alligator.down"]["legs"], legs["alligator.down"]["moments"]))
        self.assertAlmostEqual(self.bird["knee"]["own"], legs["tinamou.walk.down"]["told"]["knee"], delta=1.01e-4)
        self.assertAlmostEqual(self.bird["none"]["own"], legs["tinamou.walk.down"]["none"]["knee"], delta=1.01e-4)
        self.assertEqual(self.table["source"], {"bird": before["source"]["bird"], "alligator": before["source"]["alligator"]})

    def test_every_animals_row_is_the_tables(self) -> None:
        for one in self.animals.values():
            knee = one["knee"]
            weight = f"{one['weight_kg']:.2g}" if one["weight_kg"] < 1 else f"{one['weight_kg']:.1f}" if one["weight_kg"] < 100 else f"{one['weight_kg']:.0f}"
            self.assertIn(row(f"{weight} kg", one["steps"], *(f"{knee[way]:.2f}" for way in ("own", "sized", "kin", "line")), f"{one['none']['sized']:.2f}"), self.page)
        middle = [*(self.all[way]["knee"] for way in ("own", "sized", "kin", "line")), self.table["none"]["sized"]]
        self.assertIn(row(MIDDLE.format("The middle one"), self.table["steps"], *(MIDDLE.format(f"{one:.2f}") for one in middle)), self.page)
        self.assertEqual(len(self.animals), 8)
        self.assertEqual(sum(one["steps"] for one in self.animals.values()), self.table["steps"])
        # The middle one is the middle of the rows.
        for way in ("own", "sized", "kin", "line"):
            self.assertAlmostEqual(self.all[way]["knee"], statistics.median(one["knee"][way] for one in self.animals.values()), delta=2e-4)

    def test_the_result_is_the_tables(self) -> None:
        sized, own, none, line = (f"{one:.2f}" for one in (self.all["sized"]["knee"], self.all["own"]["knee"], self.table["none"]["sized"], self.all["line"]["knee"]))
        self.assertIn(f"The knee then comes out {sized} of a thigh off, and {own} when an alligator is told its own walk. A pose picked by no rule is {none} off, and in all eight the relatives' was nearer than that. Told a walking bird's numbers instead, the knee is {line} off", self.page)
        self.assertEqual(self.table["nearer"]["none"], 8)
        self.assertIn(f"A bird told the alligators' is {self.bird['knee']['line']:.2f} off, where its own walk puts it {self.bird['knee']['own']:.2f} off", self.page)
        self.assertIn(f"Without the animal's size the knee is {self.all['kin']['knee']:.2f} off", self.page)
        # Worse than chance: each line's walk on the other's leg, against a pose by no rule told the animal's own line's.
        self.assertGreater(self.all["line"]["knee"], self.table["none"]["sized"])
        self.assertGreater(self.bird["knee"]["line"], self.bird["none"]["own"])
        hips = [one["numbers"]["hip"] for one in self.animals.values()]
        self.assertIn(f"the hip is {min(hips[:3]):.2f} to {max(hips[:3]):.2f} of the leg's length up in the three smallest and {hips[-1]:.2f} in the largest", self.page)
        whole = [one["hips"] for one in read("v19/gator.json")["steps"]["animals"].values()]
        self.assertIn(f"Bones V19 had the knee about {statistics.median(whole):.1f} off", self.page)

    def test_its_size_helps_those_that_are_said(self) -> None:
        helped = [one["knee"]["kin"] - one["knee"]["sized"] for one in self.animals.values()]
        self.assertIn("**Its size helps five of the eight.** It helps the largest and the three smallest", self.page)
        self.assertEqual((self.table["nearer"]["kin"], sum(one > 0 for one in helped)), (5, 5))
        self.assertTrue(all(one > 0.02 for one in (*helped[:3], helped[-1])))
        self.assertTrue(all(abs(one) < 0.04 for one in helped[3:-1]))

    def test_one_of_the_birds_numbers_at_a_time_is_the_tables(self) -> None:
        said = {"None": "sized", "How far out the foot is set": "line_aside", "How far ahead of the hip the foot is set": "line_ahead", "How long the stride is": "line_stride", "How long the foot is down": "line_down"}
        for name, way in said.items():
            self.assertIn(row(name, f"{self.all[way]['knee']:.2f}", self.all[way]["not_found"]), self.page)
        self.assertIsNone(self.all["line_hip"]["knee"])
        self.assertIn(row("How high the hip is", "does not reach", self.all["line_hip"]["not_found"]), self.page)
        self.assertIn(f"Moments at which the leg does not reach, of {self.table['moments']}", self.page)
        self.assertEqual(sum(one["knee"]["line_hip"] is None for one in self.animals.values()), 5)
        self.assertIn("In five of the eight it does not reach", self.page)

    def test_by_what_to_measure_is_the_tables(self) -> None:
        unlike, rises = self.table["unlike"], self.table["rises"]
        self.assertIn(row("Stride, most over least", f"{unlike['stride']['leg']:.2f}", f"{unlike['stride']['hip']:.2f}"), self.page)
        self.assertIn(row("How far out the foot is set, most over least", f"{unlike['aside']['leg']:.2f}", f"{unlike['aside']['hip']:.2f}"), self.page)
        self.assertIn(f"| Hip's height, most over least | {unlike['hip']['leg']:.2f} | |", self.page)
        self.assertIn(f"goes up by {rises['all']['tenfold']:.2f} for a leg ten times as long, and by {rises['but_the_largest']['tenfold']:.2f} without the largest animal", self.page)

    def test_what_it_does_not_show_is_the_tables(self) -> None:
        *small, large = self.animals.values()
        self.assertEqual((large["steps"], [one["weight_kg"] > 5.7 for one in small]), (1, [False] * 7))
        self.assertIn(f"Its knee is {large['knee']['sized']:.2f} off, hardly nearer than by no rule", self.page)
        self.assertLess(large["none"]["sized"] - large["knee"]["sized"], 0.05)
        self.assertLess(abs(large["knee"]["own"] - large["knee"]["line"]), 0.01)
        stride = self.table["stride"]
        self.assertIn(f"the relatives' numbers put the knee {stride['sized']['air']:.2f} off in the air, and the bird's {stride['line']['air']:.2f}", self.page)
        self.assertIn(f"every one of {stride['moments']} moments", self.page)

    def test_how_near_it_came_is_what_was_said_of_what_was_expected(self) -> None:
        self.assertIn(f"Yes, {self.all['kin']['knee']:.2f} |", self.page)
        self.assertTrue(0.35 <= self.all["kin"]["knee"] <= 0.45)
        self.assertGreater(self.all["kin"]["knee"] - self.all["sized"]["knee"], 0.02)
        self.assertIn(f"**Not settled**: {self.all['by_hip']['knee']:.2f} by the middle animal, but {self.all['by_hip']['steps']:.2f} against {self.all['kin']['steps']:.2f} by the middle step", self.page)
        self.assertTrue(self.all["by_hip"]["knee"] > self.all["kin"]["knee"] and self.all["by_hip"]["steps"] < self.all["kin"]["steps"])
        large = list(self.animals.values())[-1]["knee"]
        self.assertIn(f"| Yes, {large['kin']:.2f} to {large['sized']:.2f} |", self.page)
        self.assertGreater(large["kin"] - large["sized"], 0.1)

    def test_the_other_pages_say_the_same(self) -> None:
        roadmap, readme = ((ROOT / path).read_text(encoding="utf-8") for path in ("ROADMAP.md", "README.md"))
        sized, none, line, turned = f"{self.all['sized']['knee']:.2f}", f"{self.table['none']['sized']:.2f}", f"{self.all['line']['knee']:.2f}", f"{self.bird['knee']['line']:.2f}"
        self.assertIn(f"The knee comes out {sized} of a thigh's length off", readme)
        self.assertIn(f"By no rule it is {none} off, and told a bird's walk {line}. A bird told the alligators' is {turned} off", readme)
        self.assertIn(f"comes out {sized} of a thigh off, as it does told the animal's own walk, where no rule has it {none} off. Told a walking bird's numbers it is {line} off, and a bird told the alligators' {turned}", roadmap)
        for text in (roadmap, readme):
            self.assertIn("docs/bones/v32/README.md", text)
        for path in ("CREDITS.md", "REUSE.toml"):
            self.assertIn("docs/bones/v32/", (ROOT / path).read_text(encoding="utf-8"), path)
        self.assertIn("(../v32/README.md)", (BONES / "v29" / "README.md").read_text(encoding="utf-8"))

    def test_every_picture_and_link_is_there(self) -> None:
        self.assertEqual({path.name for path in FOLDER.glob("*.webp")}, {"nearest.webp", "alligator.webp", "height.webp"})
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
