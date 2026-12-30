"""What Bones V34's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import statistics
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v34"


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def weighed(kilograms: float) -> str:
    return f"{kilograms:.2g} kg" if kilograms < 1 else f"{kilograms:.1f} kg" if kilograms < 100 else f"{kilograms:.0f} kg"


class Saved(unittest.TestCase):
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table, cls.kin, cls.far = read("v34/roll.json"), read("v32/kin.json"), read("v33/far.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.names = list(cls.kin["animals"])
        cls.toes, cls.rolls = cls.table["knee"]["toes"], cls.table["knee"]["rolls"]
        cls.large = cls.table["deinosuchus"]

    table: dict[str, Any]
    kin: dict[str, Any]
    far: dict[str, Any]
    names: list[str]
    toes: dict[str, Any]
    rolls: dict[str, Any]
    large: dict[str, Any]

    def weight(self, name: str) -> str:
        return weighed(self.kin["animals"][name]["weight_kg"])

    def test_with_the_old_foot_it_is_as_the_last_two_studies_had_it(self) -> None:
        self.assertEqual(self.toes["sized"]["animals"], {name: one["knee"]["sized"] for name, one in self.kin["animals"].items()})
        self.assertEqual(self.toes["own"]["animals"], {name: one["knee"]["own"] for name, one in self.kin["animals"].items()})
        for way in ("sized", "cut"):
            self.assertEqual({name: self.toes[way][name] for name in ("knee", "animals", "not_found")}, self.far["knee"][way])
        for name in self.names:
            was = self.far["living"][name]
            self.assertEqual(self.table["stride"][name]["toes"], {"kin": was["longest"], "own": was["longest_own"]})
            self.assertEqual(self.table["stride"][name]["took"], was["stride"])
        for way in ("low", "high", "line"):
            for name in ("hip", "hip_m", "longest", "stride", "stride_m"):
                self.assertEqual(self.large["toes"][way][name], self.far["deinosuchus"][way][name], (way, name))
        self.assertEqual(self.table["source"], self.far["source"])

    def test_where_the_feet_turn_is_the_tables(self) -> None:
        points = self.table["point"]
        said = {**{name: self.weight(name) for name in self.names}, "tinamou.walk": "Tinamou, walking", "tinamou.run": "Tinamou, running"}
        rows = [row(words, f"{points[name]['ahead']:.2f}", f"{points[name]['strays']:.3f}", f"{points[name]['base_strays']:.3f}") for name, words in said.items()]
        self.assertIn("\n".join(rows), self.page)
        self.assertAlmostEqual(points["middle"], statistics.median(points[name]["ahead"] for name in self.names), delta=1e-4)
        self.assertIn(f"{points['middle']:.2f} of the leg's length ahead of their base", self.page)
        ends = sorted(points[name]["ahead"] for name in self.names)
        self.assertIn(f"eight alligators' feet turned from {ends[0]:.2f} to {ends[-1]:.2f} of a leg ahead", self.page)
        strays, base = (statistics.median(points[name][which] for name in self.names) for which in ("strays", "base_strays"))
        self.assertIn("strays about two thirds as far as the base of the toes in the middle alligator", self.page)
        self.assertAlmostEqual(strays / base, 2 / 3, delta=0.03)

    def test_the_knees_are_the_tables(self) -> None:
        near = self.table["knee"]["nearer"]
        for words, way in (("the others' walks and its size, as in Bones V32", "sized"), ("the same, held to its leg's reach, as in Bones V33", "cut"), ("its own eight numbers", "own")):
            self.assertIn(row(words, f"{self.toes[way]['knee']:.2f}", f"{self.rolls[way]['knee']:.2f}", f"{near[way]} of 8"), self.page)
            self.assertEqual(near[way], sum(self.rolls[way]["animals"][name] < self.toes[way]["animals"][name] for name in self.names))
            self.assertAlmostEqual(self.rolls[way]["knee"], statistics.median(self.rolls[way]["animals"].values()), delta=2e-4)
        self.assertIn(f"| the first, in a pose picked by no rule | {self.toes['sized']['none']:.2f} | {self.rolls['sized']['none']:.2f} | |", self.page)
        self.assertIn(f"Bones V32 picked others and had {self.kin['none']['sized']:.2f}", self.page)
        self.assertIn(f"The middle animal's is {self.rolls['sized']['knee']:.2f} of a thigh off, and {self.toes['sized']['knee']:.2f} before", self.page)
        self.assertIn(f"fails to reach at {self.rolls['sized']['not_found']} moments of {self.kin['moments']}, and at {self.toes['sized']['not_found']} before", self.page)
        large = self.names[-1]
        self.assertEqual(self.weight(large), "140 kg")
        self.assertIn(
            f"gains as the others do, {self.toes['sized']['animals'][large]:.2f} to {self.rolls['sized']['animals'][large]:.2f}. Held to its reach it was {self.toes['cut']['animals'][large]:.2f} off and is now {self.rolls['cut']['animals'][large]:.2f}",
            self.page,
        )

    def test_the_knee_over_the_point_is_the_tables(self) -> None:
        where = self.table["where"]
        gator, walk, run = (where[name] for name in ("alligator", "tinamou.walk", "tinamou.run"))
        self.assertEqual(gator["0.00"], self.toes["sized"]["knee"])
        flat = [knee for by, knee in gator.items() if float(by) >= 0.05]
        self.assertEqual(len(flat), 5)
        self.assertIn(f"from 0.05 to 0.25 of a leg ahead, the middle knee is {min(flat):.2f} to {max(flat):.2f} off", self.page)
        self.assertIn(f"falls from {gator['-0.05']:.2f} just behind the base of the toes to {gator['0.10']:.2f} a tenth of a leg ahead", self.page)
        for name, one in (("A walking bird's line rises", walk), ("a running bird's", run)):
            self.assertEqual(list(one.values()), sorted(one.values()))
            self.assertIn(f"{name} from {one['-0.05']:.2f} to {one['0.25']:.2f}".lower(), self.page.lower())
        self.assertIn(f"{walk['0.00']:.2f} of a thigh off with the foot turning at the base of its toes and {walk['0.10']:.2f} with it turning under them", self.page)

    def test_the_strides_are_the_tables(self) -> None:
        strides = self.table["stride"]
        rows = [row(self.weight(name), f"{strides[name]['took']:.2f}", f"{strides[name]['toes']['own']:.2f}", f"{strides[name]['rolls']['own']:.2f}") for name in self.names]
        self.assertIn("\n".join(rows), self.page)
        over = {foot: [name for name in self.names if strides[name]["took"] > strides[name][foot]["own"]] for foot in ("toes", "rolls")}
        self.assertIn("Four of the eight took a longer stride than the old foot allows. With the new one only the 140 kg animal did.", self.page)
        self.assertEqual((len(over["toes"]), over["rolls"]), (4, [self.names[-1]]))

    def test_the_enlarged_leg_is_the_tables(self) -> None:
        was, now = self.large["toes"], self.large["rolls"]
        for words, name, form, size in (("Hip's height, m", "hip_m", ".2f", 1), ("Stride, m", "stride_m", ".2f", 1), ("Toes go into the ground by, cm", "under_m", ".0f", 100)):
            self.assertIn(row(words, *(format(size * one[way][name], form) for way in ("low", "high") for one in (was, now))), self.page)
        self.assertIn(f"| Moments of {self.large['moments']} at which the leg does not reach | 0 | 2, in the air | 0 | 0 |", self.page)
        self.assertEqual([(one[way]["lost_down"], one[way]["lost_air"]) for way in ("low", "high") for one in (was, now)], [(0, 0), (0, 2), (0, 0), (0, 0)])
        for way in ("low", "high"):
            self.assertGreater(now[way]["hip"], was[way]["hip"])

    def test_the_step_with_its_swing_is_the_tables(self) -> None:
        step = self.table["step"]
        self.assertIn(f"the knee goes from {step['toes']['air']:.2f} to {step['rolls']['air']:.2f} off", self.page)
        self.assertIn(f"go {step['recorded']['under']:.2f} of a leg into the ground in its authors' model. The rule's go {step['toes']['under']:.2f} with the old foot and {step['rolls']['under']:.2f} with the new one", self.page)
        self.assertIn(f"by up to {step['rolls']['quickest']:.2f} of a thigh from one of the step's {step['moments']} moments", self.page)
        self.assertIn(f"where the old foot had {step['toes']['quickest']:.2f} and the living leg {step['recorded']['quickest']:.2f}", self.page)

    def test_how_near_it_came_is_what_was_said_of_what_was_expected(self) -> None:
        gain = self.toes["sized"]["knee"] - self.rolls["sized"]["knee"]
        self.assertGreater(gain, 0.03)
        self.assertEqual(self.table["knee"]["nearer"]["sized"], 8)
        self.assertIn(f"| Yes, {gain:.2f} and all eight |", self.page)
        self.assertIn(f"| Yes, {self.rolls['sized']['not_found']} |", self.page)
        large = self.table["stride"][self.names[-1]]["rolls"]["own"]
        self.assertLess(large, 1.9)
        self.assertIn(f"| **No**, {large:.2f} |", self.page)
        was, now = self.large["toes"]["high"], self.large["rolls"]["high"]
        self.assertGreater(now["longest"], 1.7)
        self.assertIn(f"| Yes, {now['longest']:.2f} |", self.page)
        self.assertGreater(now["under_m"], 0.5 * was["under_m"])
        self.assertIn(f"| **No**, {100 * now['under_m']:.0f} cm for {100 * was['under_m']:.0f} |", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        roadmap, readme = ((ROOT / path).read_text(encoding="utf-8") for path in ("ROADMAP.md", "README.md"))
        ahead, now, was = f"{self.table['point']['middle']:.2f}", f"{self.rolls['sized']['knee']:.2f}", f"{self.toes['sized']['knee']:.2f}"
        for text, said in ((readme, f"the middle one's {now} of a thigh's length off where it was {was}"), (roadmap, f"the middle one's {now} of a thigh off and not {was}")):
            self.assertIn(f"turns about a point under its toes, {ahead} of the leg's length ahead of their base", text)
            self.assertIn(said, text)
            self.assertIn("docs/bones/v34/README.md", text)
        self.assertIn(f"at {self.rolls['sized']['not_found']} moments of {self.kin['moments']} and not {self.toes['sized']['not_found']}", roadmap)
        self.assertIn(f"strides of {self.large['rolls']['high']['stride_m']:.2f} m with its hips high, where it took {self.large['toes']['high']['stride_m']:.2f} m", roadmap)
        for path in ("CREDITS.md", "REUSE.toml"):
            self.assertIn("docs/bones/v34/", (ROOT / path).read_text(encoding="utf-8"), path)
        self.assertIn("(../v34/README.md)", (BONES / "v33" / "README.md").read_text(encoding="utf-8"))

    def test_every_picture_and_link_is_there(self) -> None:
        self.assertEqual({path.name for path in FOLDER.glob("*.webp")}, {"alligator.webp", "where.webp"})
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
