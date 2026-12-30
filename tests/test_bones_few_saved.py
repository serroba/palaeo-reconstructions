"""The saved table of the leg told eight numbers against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v29"
KINDS = ("alligator", "tinamou.walk", "tinamou.run")
FULL, TOLD, OURS = "full", "told", "ours"


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def signed(value: float) -> str:
    return f"{value:.2f}".replace("-", "−").replace("−0.00", "0.00")


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v29/few.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def knees(self, way: str, part: str = "down") -> list[float]:
        return [self.table["legs"][f"{kind}.{part}"][way]["knee"] for kind in KINDS]

    def test_told_everything_it_is_as_far_off_as_the_older_studies_found(self) -> None:
        source = self.table["source"]
        self.assertEqual((source["bird"], source["alligator"]), (read("v20/bird.json")["source"], read("v19/gator.json")["source"]))
        fell = read("v24/fall.json")
        self.assertEqual(source["tyrannosaurus"], {"table": fell["version"], "walk": "strides", "poses_sha256": fell["source"]["poses_sha256"]})
        birds, steps = read("v20/bird.json")["ground"]["hips"]["gaits"], read("v19/gator.json")["steps"]["hips"]["knee"]
        for now, was in zip(self.knees(FULL), (steps, birds["walk"], birds["run"]), strict=True):
            self.assertAlmostEqual(now, was, delta=0.01)
        self.assertIn("to within a hundredth of a thigh", self.page)

    def test_the_eight_numbers_and_the_lift_are_the_last_studys(self) -> None:
        numbers, high = self.table["numbers"], read("v28/pass.json")["living"]
        self.assertEqual(set(numbers["alligator"]), {"hip", "stride", "down", "aside", "ahead", "tilt", "lift", "out", "between"})
        for kind, legs in (("tinamou.walk", ("tinamou.walk.right", "tinamou.walk.left")), ("alligator", ("alligator.walk.right",))):
            whole = [max(high[leg], key=lambda one: one["whole"]) for leg in legs]
            for key in ("lift", "out"):
                self.assertAlmostEqual(numbers[kind][key], sum(one[key] for one in whole) / len(whole), delta=0.02)
        said = (("Stride", "stride"), ("Foot set to the outside of the hip", "aside"), ("Foot ahead of the hip, halfway through its time down", "ahead"), ("Lifted", "lift"), ("Out of its straight way", "out"))
        order = (*KINDS, "tyrannosaurus")
        for name, key in said:
            self.assertIn(row(name, *(signed(numbers[kind][key]) for kind in order)), self.page)
        self.assertIn(row("Height of the hip", *(f"{100 * numbers[kind]['hip']:.1f} cm" for kind in order)), self.page)
        self.assertIn(row("Share of it a foot is down", *(f"{100 * numbers[kind]['down']:.0f}%" for kind in order)), self.page)
        self.assertAlmostEqual(numbers["tyrannosaurus"]["lift"] * numbers["tyrannosaurus"]["hip"], 0.15, delta=0.01)

    def test_the_page_gives_what_each_thing_costs(self) -> None:
        said = {"Nothing more": TOLD, "How the body turned": "turned", "Where the hip went": "carried", "Only ahead": "ahead", "Only up and down": "up", "Only to the side": "side", "Where the foot went": "stepped", "Both, and how it turned: everything": FULL}
        for name, way in said.items():
            self.assertIn(row(name, *(f"{knee:.2f}" for knee in self.knees(way))), self.page)
        for name, way in {"Its own eight numbers": TOLD, "How long the foot is down, our Tyrannosaurus's": "supposed_down", "How far ahead it is set, our Tyrannosaurus's": "supposed_ahead", "All four, our Tyrannosaurus's": OURS, "No rule": "none"}.items():
            self.assertIn(row(name, *(f"{knee:.2f}" for knee in self.knees(way))), self.page)
        # Ahead is what matters most of the three directions, for the walkers. To the running bird the side matters as much.
        ahead, up, side = (self.knees(way) for way in ("ahead", "up", "side"))
        for k in (0, 1):
            self.assertLess(ahead[k], min(up[k], side[k]) - 0.01)
        self.assertLess(abs(ahead[2] - side[2]), 0.005)
        self.assertLess(ahead[2], up[2] - 0.03)

    def test_the_result_is_the_tables(self) -> None:
        full, told, none = (self.knees(way) for way in (FULL, TOLD, "none"))
        self.assertIn(f"{told[0]:.2f} of a thigh's length from where it was in alligators, where it was {full[0]:.2f} told everything", self.page)
        self.assertIn(f"In a walking bird it is {told[1]:.2f}, where it was {full[1]:.2f}, and in a running one {told[2]:.2f}, where it was {full[2]:.2f}", self.page)
        self.assertIn(f"A pose picked by no rule is {none[0]:.2f}, {none[1]:.2f} and {none[2]:.2f} off", self.page)
        self.assertIn("0.16 to 0.36 of a thigh off", self.page.splitlines()[0])
        # Halfway for the alligators and a third of the way for the walking bird.
        for k, share in ((0, 0.5), (1, 1 / 3)):
            self.assertAlmostEqual((told[k] - full[k]) / (none[k] - full[k]), share, delta=0.05)
        for part in ("down", "air"):
            for one, other in zip(self.knees(TOLD, part), self.knees("none", part), strict=True):
                self.assertLess(one, other)
        air = self.knees(TOLD, "air")
        self.assertTrue(air[0] > told[0] and air[1] > told[1] and air[2] < told[2])
        self.assertIn(f"{air[2]:.2f} in the air and {told[2]:.2f} on the ground", self.page)
        thigh = 1.22
        self.assertIn(f"thigh is {thigh} m", self.page)
        self.assertIn(f"some {100 * thigh * told[1]:.0f} to {100 * thigh * told[0]:.0f} cm", self.page)

    def test_the_counts_are_the_tables(self) -> None:
        legs = self.table["legs"]
        steps, walk, run = (legs[f"{kind}.down"] for kind in KINDS)
        self.assertIn(f"{steps['none']['legs_nearer']} of {steps['legs']} steps, {walk['none']['nearer']} of {walk['moments']} moments walking, {run['none']['nearer']} of {run['moments']} running", self.page)
        self.assertIn(f"the leg cannot reach in {steps[TOLD]['not_found']} of {steps['moments']} moments. Told how it rolled, in {steps['stepped']['not_found']}.", self.page)
        self.assertEqual((steps["legs"], read("v19/gator.json")["asked"]["steps"]), (50, 51))

    def test_one_number_matters_more_than_the_rest(self) -> None:
        told, ahead, down, none = (self.knees(way) for way in (TOLD, "supposed_ahead", "supposed_down", "none"))
        # To the alligators it is worth nothing, to the walking bird more than the rule is.
        self.assertLess(abs(ahead[0] - told[0]), 0.01)
        self.assertAlmostEqual(ahead[1] / none[1], 2.0, delta=0.15)
        self.assertGreater(ahead[2], none[2])
        self.assertLess(max(abs(one - other) for one, other in zip(down, told, strict=True)), 0.03)
        self.assertIn(f"the walking bird's knee is {ahead[1]:.2f} of a thigh off, twice as far as by no rule", self.page)
        self.assertIn(f"where our Tyrannosaurus's is {-self.table['numbers']['tyrannosaurus']['ahead']:.2f} behind", self.page)
        walk, gator = (self.table["numbers"][kind]["between"]["ahead"] for kind in ("tinamou.walk", "alligator"))
        self.assertIn(f"it is {walk[0]:.2f} hip heights ahead of the hip in one of the walking bird's legs and {walk[1]:.2f} in the other", self.page)
        self.assertIn(f"from {-gator[0]:.2f} behind to {gator[1]:.2f} ahead, and {-self.table['numbers']['alligator']['ahead']:.2f} behind in the middle one", self.page)
        self.assertLess(self.table["numbers"]["alligator"]["ahead"], 0.0)

    def test_the_sways_are_the_tables(self) -> None:
        strays = self.table["strays"]
        gator, whole, walk, run = (strays[kind] for kind in ("alligator", "alligator.air", "tinamou.walk", "tinamou.run"))
        self.assertTrue(all(len(one) == 10 for kind in strays.values() for one in kind.values()))
        self.assertEqual((max(gator["hip_ahead"]), gator["hip_ahead"][4]), (0.075, -0.123))
        self.assertIn("up to 0.075 hip heights ahead of an even pace early in its foot's time down and falls 0.12 behind it by the middle", self.page)
        self.assertEqual((round(walk["hip_out"][3], 2), round(gator["hip_out"][3], 2)), (0.04, 0.07))
        for one in (min(walk["hip_out"]), min(whole["hip_out"])):
            self.assertAlmostEqual(one, -0.11, delta=0.015)
        self.assertLess(max(abs(one) for one in run["hip_out"][:5]), 0.01)
        self.assertEqual([round(one, 2) for one in gator["foot_ahead"][7:9]], [0.2, 0.36])
        self.assertEqual([round(one, 2) for one in gator["foot_up"][7:9]], [0.14, 0.2])
        self.assertEqual(round(max(run["foot_ahead"]), 2), 0.17)
        self.assertIn("up to 0.17 hip heights ahead of the even way. The walking bird's keeps to within 0.06 of it", self.page)
        self.assertLess(max(abs(one) for one in walk["foot_ahead"]), 0.06)

    def test_the_other_pages_say_the_same(self) -> None:
        told = self.knees(TOLD)
        said = f"{told[0]:.2f} of a thigh's length off in alligators, {told[1]:.2f} in a walking bird and {told[2]:.2f} in a running one"
        for path in ("README.md", "ROADMAP.md"):
            text = (ROOT / path).read_text(encoding="utf-8")
            self.assertIn("docs/bones/v29/README.md", text, path)
            self.assertIn(said, text, path)
        for path in ("CREDITS.md", "REUSE.toml"):
            self.assertIn("docs/bones/v29/", (ROOT / path).read_text(encoding="utf-8"), path)
        for older in ("v19", "v20"):
            self.assertIn("(../v29/README.md)", (BONES / older / "README.md").read_text(encoding="utf-8"))

    def test_what_an_earlier_draft_had_is_still_told(self) -> None:
        self.assertIn("The knee had come out 0.18 off for the walking bird and 0.37 for the running one", self.page)
        self.assertIn("comes round after 177 of its 201 moments", self.page)

    def test_every_picture_and_link_is_there(self) -> None:
        self.assertEqual({path.name for path in FOLDER.glob("*.webp")}, {"alligator.webp", "tinamou.webp", "worth.webp"})
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)

    def test_nothing_in_the_table_is_missing_or_past_all_measure(self) -> None:
        def looked(one: Any) -> None:
            if isinstance(one, dict):
                for more in one.values():
                    looked(more)
            elif isinstance(one, float):
                self.assertTrue(math.isfinite(one))

        looked(self.table)


if __name__ == "__main__":
    unittest.main()
