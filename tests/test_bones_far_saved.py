"""What Bones V33's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import math
import re
import statistics
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v33"


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def weighed(kilograms: float) -> str:
    return f"{kilograms:.2g} kg" if kilograms < 1 else f"{kilograms:.1f} kg" if kilograms < 100 else f"{kilograms:.0f} kg"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table, cls.before = read("v33/far.json"), read("v32/kin.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.living = {name: cls.table["living"][name] for name in cls.before["animals"]}
        cls.made, cls.knee = cls.table["deinosuchus"], cls.table["knee"]
        cls.ways = [cls.made[way] for way in ("low", "high", "line")]

    before: dict[str, Any]
    living: dict[str, Any]
    made: dict[str, Any]
    knee: dict[str, Any]
    ways: list[dict[str, Any]]

    def test_told_uncut_they_are_as_the_last_study_had_them(self) -> None:
        self.assertEqual(self.knee["sized"]["animals"], {name: one["knee"]["sized"] for name, one in self.before["animals"].items()})
        self.assertEqual(self.knee["sized"]["knee"], self.before["all"]["sized"]["knee"])
        self.assertEqual(self.knee["sized"]["not_found"], self.before["all"]["sized"]["not_found"])
        self.assertEqual(self.table["source"], self.before["source"])

    def test_every_animals_row_is_the_tables(self) -> None:
        rows = [row(weighed(self.before["animals"][name]["weight_kg"]), *(f"{one[way]:.2f}" for way in ("stride", "relatives", "longest"))) for name, one in self.living.items()]
        self.assertEqual(len(rows), 8)
        self.assertIn("\n".join(rows), self.page)
        for way in ("longest", "relatives"):
            self.assertAlmostEqual(self.table["miss"][way], statistics.median(abs(math.log(one[way] / one["stride"])) for one in self.living.values()), delta=4e-4)
        self.assertEqual(self.table["miss"]["nearer"], 4)
        near, by = (math.expm1(self.table["miss"][way]) for way in ("longest", "relatives"))
        self.assertIn(f"{near:.0%} off against {by:.0%}, but it is nearer in only four of the eight", self.page)
        walk, run = (self.table["living"][f"tinamou.{gait}"] for gait in ("walk", "run"))
        self.assertIn(f"the tinamou took {walk['stride']:.2f} where its leg reaches {walk['longest_own']:.2f} walking, and {run['stride']:.2f} where it reaches {run['longest_own']:.2f} running", self.page)

    def test_what_the_limit_does_is_the_tables(self) -> None:
        for name, way in (("as the others', as in Bones V32", "sized"), ("as the others', but no longer than the leg reaches", "cut"), ("as long as the leg reaches", "far")):
            self.assertIn(row(name, f"{self.knee[way]['knee']:.2f}", self.knee[way]["not_found"]), self.page)
            self.assertAlmostEqual(self.knee[way]["knee"], statistics.median(self.knee[way]["animals"].values()), delta=2e-4)
        self.assertIn(f"of {self.before['moments']} |", self.page)
        self.assertIn(f"where {self.knee['sized']['not_found']} of {self.before['moments']} were lost before", self.page)
        self.assertIn(f"The middle animal's is {self.knee['cut']['knee']:.2f} of a thigh off, and {self.knee['sized']['knee']:.2f} before", self.page)
        was, now = self.knee["sized"]["animals"], self.knee["cut"]["animals"]
        changed = {name for name in was if was[name] != now[name]}
        self.assertEqual(changed, {name for name, one in self.living.items() if one["longest"] < one["relatives"]})
        nearer = sorted((name for name in changed if now[name] < was[name]), key=lambda name: was[name], reverse=True)
        (worse,) = changed - set(nearer)
        self.assertEqual((len(changed), len(nearer), self.before["animals"][worse]["weight_kg"]), (3, 2, 140.0))
        self.assertIn("cut the stride of three animals. The knee came nearer in two of them, " + " and ".join(f"{was[name]:.2f} to {now[name]:.2f}" for name in nearer) + ".", self.page)
        self.assertIn(f"In the 140 kg one it went from {was[worse]:.2f} to {now[worse]:.2f}, which is farther than by no rule", self.page)
        self.assertGreater(now[worse], self.before["animals"][worse]["none"]["sized"])

    def test_the_enlarged_legs_walks_are_the_tables(self) -> None:
        low, high, line = self.ways
        self.assertIn(
            f"takes strides of {low['stride_m']:.2f} m with its hips at {low['hip_m']:.2f} m and of {high['stride_m']:.2f} m with them at {high['hip_m']:.2f} m. At the {line['hip_m']:.2f} m that its size alone would give, no more than {line['stride_m']:.2f} m is left",
            self.page,
        )
        self.assertIn(row("Hip's height, as a share of the leg", *(f"{one['hip']:.2f}" for one in self.ways)), self.page)
        self.assertIn(row("Hip's height, m", *(f"{one['hip_m']:.2f}" for one in self.ways)), self.page)
        self.assertIn(row("Longest stride it reaches, m", *(f"{one['longest'] * self.made['leg_m']:.2f}" for one in self.ways)), self.page)
        self.assertIn(row(f"Moments of {self.made['moments']} it would reach at the alligators' stride, uncut", *(one["uncut"] for one in self.ways)), self.page)
        self.assertIn(f"| Thigh from plumb, halfway through the step | {low['thigh']:.0f}° | {high['thigh']:.0f}° | |", self.page)
        self.assertIn(f"| Knee bent then | {low['knee']:.0f}° | {high['knee']:.0f}° | |", self.page)
        # Low is the middle living alligator's and high the largest one's.
        hips = [one["hip"] for one in self.living.values()]
        self.assertAlmostEqual(low["hip"], statistics.median(hips), delta=2e-4)
        self.assertEqual(high["hip"], hips[-1])
        self.assertGreater(line["hip"], max(hips))
        for one in self.ways:
            # Every one is cut by its reach and not by the others' stride.
            self.assertEqual(one["stride"], one["longest"])
            self.assertLess(one["longest"], self.made["relatives_stride"])

    def test_what_is_said_of_the_enlarged_leg_is_the_tables(self) -> None:
        scales = self.made["scales"]
        self.assertIn(f"a Deinosuchus of {self.made['weight_kg']:,.0f} kg", self.page)
        self.assertIn(f"enlarged to {self.made['weight_kg'] / 1000:.1f} tonnes", self.page)
        self.assertIn(f"the body {scales['Body']:.1f} times, the thigh {scales['Thigh_proximal']:.1f}, the shank {scales['Crus']:.1f} and the foot {scales['Pes_digit']:.1f}", self.page)
        self.assertIn(f"The leg is {self.made['leg_m']:.2f} m long", self.page)
        thigh, ends = self.table["recorded_thigh"], [one["at_an_end"] for one in self.ways[:2]]
        self.assertIn(f"theirs is {thigh['least']:.0f}° to {thigh['most']:.0f}° from plumb", self.page)
        self.assertTrue(all(thigh["least"] < one["thigh"] < thigh["most"] for one in self.ways[:2]))
        self.assertIn(f"for more than {max(ends):.0%} of the time", self.page)
        self.assertIn(f"go up to {100 * max(one['under_m'] for one in self.ways[:2]):.0f} cm into the ground", self.page)
        self.assertIn(f"by up to {max(one['quickest'] for one in self.ways[:2]):.2f} of a thigh in 1/{self.made['moments']} of a stride", self.page)
        self.assertIn(f"never went faster than {self.table['recorded_quickest']:.2f}", self.page)
        large = list(self.living.values())[-1]
        self.assertIn(f"took a stride of {large['stride']:.2f} where the rule, told all its other numbers, has {large['longest_own']:.2f} as the longest", self.page)

    def test_a_taller_leg_steps_shorter_all_along_the_line(self) -> None:
        reached = [one for one in self.table["curve"].values() if one is not None]
        self.assertEqual(reached, sorted(reached, reverse=True))
        self.assertEqual([height for height, one in self.table["curve"].items() if one is None], ["0.95"])
        self.assertIn(f"falls from {self.table['curve']['0.30']:.1f} at a height of 0.3 to {self.table['curve']['0.90']:.1f} at 0.9", self.page)

    def test_how_near_it_came_is_what_was_said_of_what_was_expected(self) -> None:
        _, high, line = self.ways
        self.assertIn(f"| Yes, {line['hip']:.2f} and {high['hip']:.2f} |", self.page)
        self.assertIn(f"| **No** to the first: {high['uncut']} of {self.made['moments']}. Yes to the second: {line['uncut']} |", self.page)
        self.assertLess(high["uncut"], self.made["moments"])
        self.assertIn(f"| Yes, none and {self.knee['sized']['knee'] - self.knee['cut']['knee']:.2f} |", self.page)
        self.assertEqual(self.knee["cut"]["not_found"], 0)
        self.assertIn(f"| **No**, {high['longest']:.2f}. Yes, {line['longest']:.2f} |", self.page)
        self.assertFalse(1.5 <= high["longest"] <= 1.7)
        self.assertLess(line["longest"], 1.0)

    def test_the_other_pages_say_the_same(self) -> None:
        roadmap, readme = ((ROOT / path).read_text(encoding="utf-8") for path in ("ROADMAP.md", "README.md"))
        low, high, line = self.ways
        cut, was, lost = f"{self.knee['cut']['knee']:.2f}", f"{self.knee['sized']['knee']:.2f}", self.knee["sized"]["not_found"]
        self.assertIn(f"strides of {low['stride_m']:.2f} m with its hips at {low['hip_m']:.2f} m and of {high['stride_m']:.2f} m with them at {high['hip_m']:.2f} m", readme)
        self.assertIn(f"{cut} of a thigh's length off where they were {was}", readme)
        self.assertIn(f"loses none of the {lost} moments of {self.before['moments']} it lost before, and the middle animal's knee is {cut} of a thigh off and not {was}", roadmap)
        self.assertIn(f"{low['stride_m']:.2f} m with its hips at {low['hip_m']:.2f} m, {high['stride_m']:.2f} m at {high['hip_m']:.2f} m, and only {line['stride_m']:.2f} m at the {line['hip_m']:.2f} m its size alone would give", roadmap)
        for text in (roadmap, readme):
            self.assertIn("docs/bones/v33/README.md", text)
        for path in ("CREDITS.md", "REUSE.toml"):
            self.assertIn("docs/bones/v33/", (ROOT / path).read_text(encoding="utf-8"), path)
        self.assertIn("(../v33/README.md)", (BONES / "v32" / "README.md").read_text(encoding="utf-8"))

    def test_every_picture_and_link_is_there(self) -> None:
        self.assertEqual({path.name for path in FOLDER.glob("*.webp")}, {"deinosuchus.webp", "reach.webp"})
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
