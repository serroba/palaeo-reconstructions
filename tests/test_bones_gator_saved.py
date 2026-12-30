"""The saved table of the alligator study against itself, the standing study's table and what the pages say."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v19"
ROWS = {"As written": "upright", "Let out at the hip": "hips", "Every joint at its middle": "middle"}


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((FOLDER / "gator.json").read_text(encoding="utf-8"))
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def test_the_page_gives_the_steps_numbers(self) -> None:
        steps = self.table["steps"]
        for said, name in ROWS.items():
            one = steps[name]
            self.assertIn(f"| {said} | {one['knee']:.2f} | {one['ankle']:.2f} | {one['worst_step_knee']:.2f} | {one['steps_nearer_than_none']} |", self.page)
        none, loose = steps["none"], steps["loose"]
        self.assertIn(f"| A pose picked by no rule | {none['knee']:.2f} | {none['ankle']:.2f} | {none['worst_step_knee']:.2f} | |", self.page)
        self.assertIn(f"| The recording's own looseness | {loose['knee']:.2f} | {loose['ankle']:.2f} | | |", self.page)
        thighs = [steps[name]["thigh_from_down_deg"] for name in ("upright", "recorded", "hips")]
        self.assertIn("{:.0f}° from straight down, where the recorded thigh is at {:.0f}° and the leg let out at {:.0f}°".format(*thighs), self.page)
        self.assertIn(f"in {steps['hips']['steps_nearer_than_none']} of the {self.table['asked']['steps']} steps", self.page)

    def test_the_finding_holds(self) -> None:
        steps = self.table["steps"]
        self.assertLess(steps["hips"]["knee"], 0.6 * steps["upright"]["knee"])
        self.assertLess(steps["upright"]["knee"], steps["none"]["knee"])
        self.assertLess(steps["loose"]["knee"], steps["hips"]["knee"])
        for one in steps["animals"].values():
            self.assertLess(one["hips"], min(one["upright"], one["none"]))
        self.assertEqual(len(steps["animals"]), self.table["asked"]["animals"])
        self.assertEqual(sum(one["steps"] for one in steps["animals"].values()), self.table["asked"]["steps"])
        weights = [one["weight_kg"] for one in steps["animals"].values()]
        self.assertEqual(weights, sorted(weights))

    def test_what_is_left_over_is_as_the_page_says(self) -> None:
        joints = self.table["steps"]["joints"]
        self.assertIn(f"bends the knee {joints['Knee_Flexion']['hips'][1]:.0f}° too far, lifts the heel {-joints['foot_lift']['hips'][1]:.0f}° too high and turns the leg out {-joints['hip_rotation']['hips'][1]:.0f}° too little", self.page)

    def test_the_swing(self) -> None:
        swing = self.table["swing"]
        self.assertEqual(sum(swing["moments"].values()), 68)
        self.assertIn(f"equally well, {swing['air']['upright']:.2f} and {swing['air']['hips']:.2f}", self.page)
        self.assertLess(swing["ground"]["hips"], 0.7 * swing["ground"]["upright"])
        self.assertIn(f"jumps up to {swing['jumps']['hips']:.1f} of a thigh, and the recorded one {swing['jumps']['recorded']:.1f}", self.page)

    def test_the_hips_of_the_two_lines(self) -> None:
        tilt, turn = (sum(self.table["ranges"][name]) / 2 for name in ("hip_abduction", "hip_rotation"))
        self.assertIn(f"tilted out {tilt:.0f}° and turned out {turn:.0f}°", self.page)
        rex = self.table["tyrannosaurus"]
        self.assertIn(f"moves the knee {100 * rex['knee_from_upright_m']['hips']:.0f} cm on a thigh of {rex['thigh_m']:.2f} m", self.page)
        for name in ("hip_abduction", "hip_rotation"):
            self.assertLess(abs(rex["poses"]["upright"][name]), 1.0)

    def test_the_tyrannosaurus_stands_as_it_did(self) -> None:
        folded = json.loads((ROOT / "docs" / "bones" / "v3" / "stand.json").read_text(encoding="utf-8"))["poses"]["folded"]["values"]
        for name, at in self.table["tyrannosaurus"]["poses"]["upright"].items():
            self.assertAlmostEqual(at, folded[name], delta=0.02)

    def test_the_middles_and_the_reading(self) -> None:
        moved = self.table["moved"]
        ends = [at for pair in moved["joints"].values() for at in pair]
        self.assertIn(f"by {moved['moved_deg']:.0f}° takes the miss from {moved['as_it_is']:.2f} to between {min(ends):.2f} and {max(ends):.2f}. The knee's matters most", self.page)
        self.assertIn(max(ends), moved["joints"]["Knee_Flexion"])
        self.assertIn(min(ends), moved["joints"]["Knee_Flexion"])
        read, animals = self.table["read"]["animals"], self.table["steps"]["animals"]
        small = {name for name in animals if animals[name]["weight_kg"] < 0.3}
        self.assertEqual(len(small), 3)
        for names, wide in ((set(read) - small, (0.3, 0.6)), (small, (1.6, 1.8))):
            middles = [read[name]["off_deg"][0] for name in names]
            self.assertEqual((round(min(middles), 1), round(max(middles), 1)), wide)
            self.assertIn(f"{wide[0]}° to {wide[1]}°", self.page)
        worst = max(read, key=lambda name: read[name]["off_deg"][1])
        self.assertIn(worst, small)
        self.assertIn(f"The worst is {read[worst]['off_deg'][1]:.0f}°", self.page)
        self.assertGreater(min(one["least_left_over"] for one in read.values()), 0.0)

    def test_what_was_not_found_is_told(self) -> None:
        steps = self.table["steps"]
        self.assertIn(f"In {steps['not_found']} of {3 * steps['moments']:,} no answer", self.page)
        self.assertIn(f"At {100 * self.table['asked']['outside']:.1f}% of the moments", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        steps = self.table["steps"]
        for name in ("README.md", "ROADMAP.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            line = next(one for one in text.splitlines() if "docs/bones/v19/README.md" in one)
            for way in ("upright", "none", "hips"):
                self.assertIn(f"{steps[way]['knee']:.2f}", line)
        self.assertIn("[Bones V19](../v19/README.md)", (ROOT / "docs" / "bones" / "v3" / "README.md").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("leg", "animals"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
