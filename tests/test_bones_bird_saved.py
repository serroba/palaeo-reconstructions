"""The saved table of the bird study against itself, the alligator study's table and what the pages say."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v20"
ROWS = {"As written": "upright", "Let out at the hip": "hips", "Every joint at its middle": "middle"}


class Saved(unittest.TestCase):
    table: dict[str, Any]
    other: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((FOLDER / "bird.json").read_text(encoding="utf-8"))
        cls.other = json.loads((ROOT / "docs" / "bones" / "v19" / "gator.json").read_text(encoding="utf-8"))
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def test_the_page_gives_the_numbers(self) -> None:
        ground = self.table["ground"]
        for said, name in ROWS.items():
            gaits, nearer = ground[name]["gaits"], ground[name]["nearer"]
            counts = " | ".join(f"{nearer[gait]} of {ground['moments_of'][gait]}" for gait in ("walk", "run"))
            self.assertIn(f"| {said} | {gaits['walk']:.2f} | {gaits['run']:.2f} | {counts} |", self.page)
        none = ground["none"]["gaits"]
        self.assertIn(f"| A pose picked by no rule | {none['walk']:.2f} | {none['run']:.2f} | | |", self.page)
        self.assertIn(f"which is {1000 * self.table['read']['thigh_m']:.0f} mm", self.page)
        air = self.table["air"]
        self.assertIn(f"{air['hips']['knee']:.2f} against {air['upright']['knee']:.2f}, where no rule is {air['none']['knee']:.2f} off", self.page)

    def test_the_finding_holds(self) -> None:
        ground = self.table["ground"]
        for name in ground["hips"]["cases"]:
            self.assertLess(ground["hips"]["cases"][name], min(ground["upright"]["cases"][name], ground["none"]["cases"][name]))
        self.assertLess(ground["upright"]["gaits"]["walk"], 0.7 * ground["none"]["gaits"]["walk"])
        self.assertGreater(ground["upright"]["gaits"]["run"], 0.95 * ground["none"]["gaits"]["run"])
        steps = self.other["steps"]
        self.assertLess(steps["hips"]["knee"], min(steps["upright"]["knee"], steps["none"]["knee"]))
        self.assertEqual((ground["not_found"], self.table["air"]["not_found"]), (0, 0))
        self.assertEqual((ground["moments"], self.table["air"]["moments"]), (96, 48))

    def test_each_mean_is_of_its_own_four(self) -> None:
        for part in ("ground", "air", "other_bird"):
            for name in (*ROWS.values(), "none"):
                one = self.table[part][name]
                self.assertAlmostEqual(one["knee"], sum(one["cases"].values()) / 4, places=3)
                for gait, at in one["gaits"].items():
                    self.assertAlmostEqual(at, (one["cases"][f"{gait} right"] + one["cases"][f"{gait} left"]) / 2, places=3)

    def test_the_other_birds_ranges_are_told_with_what_they_miss(self) -> None:
        other = self.table["other_bird"]
        reached = sum(other["moments_of"].values())
        self.assertEqual(other["not_found"], 3 * (other["moments"] - reached))
        self.assertIn(f"In {other['moments'] - reached} of the {other['moments']} moments", self.page)
        knees = [other[name]["knee"] for name in ("upright", "hips", "none")]
        self.assertIn("at the {} moments that can be reached, the rule does no better than chance over both gaits: {:.2f} as written and {:.2f} let out, against {:.2f} by no rule".format(reached, *knees), self.page)
        upright, hips = other["upright"]["gaits"], other["hips"]["gaits"]
        self.assertIn(f"in the run there, {upright['run']:.2f} to {hips['run']:.2f}, and not in the walk, {upright['walk']:.2f} to {hips['walk']:.2f}", self.page)

    def test_the_two_hips(self) -> None:
        lean = {}
        for name, ranges in (("bird", self.table["ranges"]["file"]["walk"]), ("alligator", self.other["ranges"])):
            tilt, turn = (sum(ranges[joint]) / 2 for joint in ("hip_abduction", "hip_rotation"))
            lean[name] = f"tilted out {tilt:.0f}° and turned out {turn:.0f}°"
        self.assertIn(f"| The hip leans toward | {lean['alligator']} | {lean['bird']} |", self.page)
        steps, ground = self.other["steps"], self.table["ground"]
        gaits = [f"{gait} {ground['upright']['gaits'][gait]:.2f} against {ground['none']['gaits'][gait]:.2f}" for gait in ("walk", "run")]
        self.assertIn(f"| As written, against no rule | {steps['upright']['knee']:.2f} against {steps['none']['knee']:.2f} | {', '.join(gaits)} |", self.page)
        self.assertIn(f"| Let out at the hip | {steps['hips']['knee']:.2f} | walk {ground['hips']['gaits']['walk']:.2f}, run {ground['hips']['gaits']['run']:.2f} |", self.page)
        self.assertIn(f"the difference is {100 * self.other['tyrannosaurus']['knee_from_upright_m']['hips']:.0f} cm at the knee", self.page)

    def test_what_hangs_on_the_middles(self) -> None:
        moved = self.table["moved"]
        inward, outward = moved["joints"]["hip_rotation"]
        self.assertIn(f"{moved['moved_deg']:.0f}° farther out takes the miss from {moved['as_it_is']:.2f} to {outward:.2f}, and {moved['moved_deg']:.0f}° inward takes it to {inward:.2f}", self.page)
        ends = [at for pair in moved["joints"].values() for at in pair]
        self.assertEqual((min(ends), max(ends)), (outward, inward))
        turned = [ends for ranges in self.table["ranges"]["other_bird"].values() for ends in ranges["hip_rotation"]]
        self.assertIn(f"turned out by {min(turned):.0f}° to {max(turned):.0f}°", self.page)

    def test_the_thigh_and_the_reading(self) -> None:
        ground = self.table["ground"]
        self.assertIn("{:.0f}° and {:.0f}° from straight down where the filmed thigh is at {:.0f}°".format(ground["hips"]["thigh_from_down_deg"], ground["upright"]["thigh_from_down_deg"], ground["filmed_thigh_from_down_deg"]), self.page)
        pressed = self.table["read"]["pressed"].values()
        self.assertLess(max(one["middle_mm"] for one in pressed), 0.3)
        self.assertLess(max(one["farthest_mm"] for one in pressed), 4.0)
        self.assertIn("within 0.3 mm of the toes' bones as read here at the middle moment of every leg, and within 4 mm at the worst", self.page)
        adjusted = self.table["adjusted"].values()
        self.assertIn(f"by about {min(adjusted):.2f} to {max(adjusted):.2f} of a thigh", self.page)
        self.assertIn(f"In {100 * self.table['asked']['outside']['file']:.0f}% of the moments", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        ground = self.table["ground"]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v20/README.md" in one)
            for way in ("upright", "none", "hips"):
                for gait in ("walk", "run"):
                    self.assertIn(f"{ground[way]['gaits'][gait]:.2f}", line)
        self.assertIn("[Bones V20](../v20/README.md)", (ROOT / "docs" / "bones" / "v19" / "README.md").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("leg", "lines"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
