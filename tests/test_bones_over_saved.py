"""What Bones V31's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v31"
GAITS, PARTS = ("walk", "run"), ("down", "air")


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def signed(value: float) -> str:
    return f"{value:.2f}".replace("-", "−")


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v31/over.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def off(self, way: str) -> list[float]:
        """Walking with the foot down and in the air, and running."""
        return [self.table["knee"][gait][part]["off"][way] for gait in GAITS for part in PARTS]

    def test_an_even_pace_and_the_hips_own_way_are_the_last_studys(self) -> None:
        legs = read("v29/few.json")["legs"]
        for gait in GAITS:
            for part in PARTS:
                for here, there in {"even": "told", "hip": "ahead", "none": "none"}.items():
                    self.assertAlmostEqual(self.table["knee"][gait][part]["off"][here], legs[f"tinamou.{gait}.{part}"][there]["knee"], delta=1.01e-4)
        fell = read("v24/fall.json")
        self.assertEqual(self.table["source"]["tyrannosaurus"], {"table": fell["version"], "walk": "strides", "poses_sha256": fell["source"]["poses_sha256"]})
        self.assertEqual(self.table["source"]["bird"], read("v20/bird.json")["source"])

    def test_how_far_off_the_knee_is_is_the_tables(self) -> None:
        said = {
            "At an even pace": "even", "As a falling body": "falls", "As a falling body, only ahead": "falls_ahead", "As a standing body": "stands", "As a standing body, only ahead": "stands_ahead",
            "Ahead as the bird's weight went": "weight", "Ahead as the hips themselves went": "hip", "At an even pace, and the leg by no rule": "none",
        }  # fmt: skip
        self.assertEqual(set(said.values()), set(self.table["knee"]["walk"]["down"]["off"]))
        for name, way in said.items():
            self.assertIn(row(name, *(f"{one:.2f}" for one in self.off(way))), self.page)

    def test_the_result_is_the_tables(self) -> None:
        falls, even, stands, none = (self.off(way) for way in ("falls", "even", "stands", "none"))
        self.assertIn(f"Its knee is {falls[0]:.2f} of a thigh off while the foot is on the ground, where an even pace has it {even[0]:.2f} off, and {falls[1]:.2f} while it is in the air, where an even pace has it {even[1]:.2f}", self.page)
        self.assertIn(f"Standing puts the knee {stands[0]:.2f} off in the walk and {stands[2]:.2f} in the run, twice as far as a pose picked by no rule", self.page)
        for k in (0, 2):
            self.assertAlmostEqual(stands[k] / none[k], 2.0, delta=0.1)
        # Running, it makes no difference.
        self.assertTrue(all(abs(falls[k] - even[k]) < 0.01 for k in (2, 3)))
        # All that is gained is gained to the side, and is as much as the recorded way to the side gives.
        self.assertTrue(all(abs(one - other) < 0.002 for one, other in zip(self.off("falls_ahead"), even, strict=True)))
        side = [read("v29/few.json")["legs"][f"tinamou.walk.{part}"]["side"]["knee"] for part in PARTS]
        self.assertIn(f"the hips gave a knee {side[0]:.2f} and {side[1]:.2f} off in Bones V29, which is no nearer", self.page)
        self.assertTrue(falls[0] < side[0] and falls[1] < side[1])
        self.assertIn(f"What falling gains with the foot down is a {('hundredth', 'fiftieth')[round(100 * (even[0] - falls[0])) - 1]} of a thigh", self.page)

    def test_the_counts_are_the_tables(self) -> None:
        down, air = (self.table["knee"]["walk"][part] for part in PARTS)
        self.assertIn(f"at {down['nearer']['falls']} of the {down['moments']} moments asked with the foot down and at {air['nearer']['falls']} of {air['moments']} with it in the air", self.page)
        words = {0: "none", 4: "4"}
        self.assertIn(f"Standing does at {words[down['nearer']['stands']]} and at {words[air['nearer']['stands']]}", self.page)

    def test_how_far_the_hips_go_is_the_tables(self) -> None:
        goes = self.table["goes"]
        for name, way in {"A falling body": "falls", "A standing body": "stands", "The bird's hips": "hip"}.items():
            self.assertIn(row(name, *(f"{goes[gait][way][axis]:.2f}" for gait in GAITS for axis in (0, 1))), self.page)
        walk, run = (goes[gait]["alike"] for gait in GAITS)
        self.assertIn(f"go together**, {walk['side'][0]:.2f} and {walk['side'][1]:.2f} by its two legs", self.page)
        self.assertLess(max(run["side"]), 0.2)
        self.assertIn(f"{signed(walk['ahead'][0])} and {signed(walk['ahead'][1])} walking and {signed(run['ahead'][0])} and {signed(run['ahead'][1])} running", self.page)
        self.assertEqual(sum(one > 0.5 for one in (*walk["ahead"], *run["ahead"])), 1)
        self.assertIn("**No**: one leg in four", self.page)
        self.assertAlmostEqual(goes["walk"]["falls"][0], 1 / 20, delta=0.002)
        numbers = read("v29/few.json")["numbers"]
        self.assertIn(f"would have to leap {numbers['tinamou.run']['stride'] / 2:.1f} hip heights", self.page)
        high = {gait: 1000 * numbers[f"tinamou.{gait}"]["hip"] for gait in GAITS}
        self.assertIn(f"A falling body's whole sway here is {high['walk'] * goes['walk']['falls'][1]:.0f} mm", self.page)
        self.assertIn(f"whose hips go {high['walk'] * goes['walk']['stands'][0]:.0f} mm ahead of and behind an even pace", self.page)
        self.assertEqual({round(high["walk"] * one) for one in goes["walk"]["loose"]}, {3})
        self.assertTrue(all(5.0 < high["run"] * one < 6.0 for one in goes["run"]["loose"]))
        self.assertIn("otherwise by 3 mm in the walk and just under 6 mm in the run", self.page)

    def test_the_tyrannosaurus_is_the_tables(self) -> None:
        rex, goes = self.table["tyrannosaurus"], self.table["goes"]
        for name, one in rex["paces"].items():
            self.assertIn(row(f"Falling, {name}", one["steps_a_second"], *(f"{100 * rex['hip_m'] * far:.0f} cm" for far in one["falls"]), f"{one['strides_in']:.1f} times"), self.page)
        self.assertIn(f"| Standing | any | {100 * rex['hip_m'] * rex['stands'][0]:.0f} cm | {100 * rex['hip_m'] * rex['stands'][1]:.0f} cm |", self.page)
        self.assertIn(f"would fall {goes['walk']['strides_in']:.1f} times in one of its strides, and the running one's {goes['run']['strides_in']:.1f}", self.page)
        nearest = min(rex["paces"], key=lambda name: abs(rex["paces"][name]["strides_in"] - goes["walk"]["strides_in"]))
        self.assertEqual(nearest, "quickest")
        self.assertGreater(rex["paces"]["likeliest"]["strides_in"], goes["walk"]["strides_in"])

    def test_how_near_it_came_is_what_was_said_of_what_was_expected(self) -> None:
        falls, even, hip = (self.off(way) for way in ("falls", "even", "hip"))
        self.assertTrue(0.145 <= falls[0] <= 0.17 and falls[0] < even[0])
        self.assertIn(f"Walking yes, {falls[0]:.2f}. Running {falls[2]:.2f}, **no** nearer", self.page)
        self.assertIn(f"Yes: {hip[0]:.2f} and {hip[2]:.2f} with that", self.page)
        goes = self.table["goes"]
        self.assertIn(f"**No**: {goes['walk']['falls'][0]:.2f} where they went {goes['walk']['hip'][0]:.2f}, and {goes['run']['falls'][0]:.2f} where they went {goes['run']['hip'][0]:.2f}", self.page)
        self.assertTrue(all(goes[gait]["hip"][0] > 2 * goes[gait]["falls"][0] for gait in GAITS))

    def test_the_other_pages_say_the_same(self) -> None:
        falls, even, stands = (self.off(way) for way in ("falls", "even", "stands"))
        roadmap, readme = ((ROOT / path).read_text(encoding="utf-8") for path in ("ROADMAP.md", "README.md"))
        self.assertIn(f"{falls[0]:.2f} of a thigh's length off with the foot down and {falls[1]:.2f} with it in the air, where an even pace has it {even[0]:.2f} and {even[1]:.2f} off", readme)
        self.assertIn(f"puts it {stands[0]:.2f} off, worse than chance", readme)
        self.assertIn(f"{falls[0]:.2f} of a thigh off with the foot down and {falls[1]:.2f} with it in the air, where an even pace has it {even[0]:.2f} and {even[1]:.2f} off", roadmap)
        self.assertIn(f"the knee is {stands[0]:.2f} off walking and {stands[2]:.2f} running, twice as far as by no rule", roadmap)
        for text in (roadmap, readme):
            self.assertIn("docs/bones/v31/README.md", text)
        for path in ("CREDITS.md", "REUSE.toml"):
            self.assertIn("docs/bones/v31/", (ROOT / path).read_text(encoding="utf-8"), path)
        for older in ("v24", "v29"):
            self.assertIn("(../v31/README.md)", (BONES / older / "README.md").read_text(encoding="utf-8"), older)

    def test_every_picture_and_link_is_there(self) -> None:
        self.assertEqual({path.name for path in FOLDER.glob("*.webp")}, {"tinamou.webp", "nearest.webp"})
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
