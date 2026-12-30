"""The saved table of the leg let out at the hip against itself, the tables of the studies it stands on and what the pages say."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v21"
ROWS = {"As written": "upright", "As far as the tinamou": "tinamou", "By its own file": "own", "As far as the alligator": "alligator"}
FEET = {"under": 0, "set_in": 2}


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v21/let_out.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def told(self, lean: str, feet: str) -> Any:
        return self.table["walks"][f"{lean}.{feet}"]

    def test_every_walk_was_found_and_keeps_its_weight_over_its_feet(self) -> None:
        self.assertEqual(list(self.table["walks"]), [f"{lean}.{feet}" for lean in ("upright", "own", "tinamou", "alligator") for feet in FEET])
        for name, one in self.table["walks"].items():
            with self.subTest(walk=name):
                self.assertEqual((one["asked"], one["found"], one["frames"], one["gave_out"]), (319, 319, 319, None))
                self.assertLess(one["off_target_m"], 1e-5)
                self.assertGreater(one["least_inside_m"], -1e-6)
                counts = one["crossing"]
                self.assertEqual(counts["by_bone"]["pubis3"], counts["pelvis"])
                self.assertEqual([count for bone, count in counts["by_bone"].items() if bone != "pubis3"], [0, 0, 0, 0])
                for floor in counts["by_floor_m"].values():
                    self.assertEqual((floor["legs_through_frames"], floor["pelvis_through_frames"]), (counts["legs"], counts["pelvis"]))
                self.assertLessEqual(max(counts["by_leg"].values()), counts["pelvis"])
                self.assertGreaterEqual(sum(counts["by_leg"].values()), counts["pelvis"])
                self.assertGreaterEqual(counts["neither"], 319 - counts["legs"] - counts["pelvis"])
        self.assertIn("all 319 frames, with the weight over the feet", self.page)

    def test_the_rule_as_written_is_the_walk_saved_before(self) -> None:
        walks, crossed = read("v11/walk.json")["track"]["series"]["wide_midline"]["walks"], read("v12/clear.json")["walks"]
        for feet, at in FEET.items():
            mine, theirs, counted = self.told("upright", feet), walks[at], crossed[f"wide_midline.{at}"]
            self.assertAlmostEqual(mine["carried_m"], theirs["carried_m"], places=4)
            self.assertAlmostEqual(mine["track_m"], theirs["track_m"], places=4)
            have = [mine["crossing"][key] for key in ("legs", "pelvis", "neither")]
            self.assertEqual(have, [counted["legs"]["through_frames"], counted["pelvis"]["through_frames"], counted["clear_frames"]])
            self.assertEqual(self.table["control"][feet], {"walk": f"wide_midline.{at}", "differs": None, "crosses_as_counted": have})

    def test_the_amounts_are_the_other_animals_own(self) -> None:
        for animal, ranges in (("alligator", read("v19/gator.json")["ranges"]), ("tinamou", read("v20/bird.json")["ranges"]["file"]["walk"])):
            for turn, value in self.table["leans"][animal].items():
                self.assertAlmostEqual(value, sum(ranges[turn]) / 2, places=2)
        self.assertEqual(self.table["leans"]["upright"], {"hip_abduction": 0.0, "hip_rotation": 0.0})
        for turn, value in self.table["leans"]["own"].items():
            self.assertAlmostEqual(value, sum(self.told("own", "under")["joints"][turn]["range"]) / 2, places=4)

    def test_the_page_gives_the_counts(self) -> None:
        for said, lean in ROWS.items():
            tilt, turn = (round(self.table["leans"][lean][name], 1) for name in ("hip_abduction", "hip_rotation"))
            counts = " | ".join(str(self.told(lean, feet)["crossing"]["pelvis"]) for feet in FEET)
            self.assertIn(f"| {said} | {tilt:g}°, {turn:g}° | {counts} |", self.page)
        under = {lean: self.told(lean, "under")["crossing"] for lean in ROWS.values()}
        self.assertIn(f"passes through the pubis in {under['upright']['pelvis']} of those frames", self.page)
        self.assertIn(f"that falls to {under['own']['pelvis']}. Leaning as far as the alligators' it is none, and only as far as the bird's it hardly changes, {under['tinamou']['pelvis']}.", self.page)
        legs = {lean: self.told(lean, "set_in")["crossing"]["legs"] for lean in ROWS.values()}
        self.assertIn(f"{legs['upright']} as written, and {legs['own']}, {legs['tinamou']} and {legs['alligator']}", self.page)
        self.assertEqual({one["legs"] for one in under.values()}, {0})
        for one in under.values():
            self.assertEqual(one["by_leg"]["left"], 0)

    def test_the_finding_holds_wherever_the_pubis_is_put(self) -> None:
        for feet in FEET:
            moved = {lean: self.told(lean, feet)["crossing"]["pubis_moved"] for lean in ROWS.values()}
            self.assertEqual([one["by_m"] for one in moved["own"]], [-0.01, -0.02, -0.03, -0.04])
            for as_written, own, farther in zip(moved["upright"], moved["own"], moved["alligator"], strict=True):
                self.assertLess(own["through"], as_written["through"])
                self.assertLess(farther["through"], own["through"])
        said = {lean: [one["through"] for one in self.told(lean, "under")["crossing"]["pubis_moved"]] for lean in ("own", "upright")}
        own, written = ("{}, {}, {} and {}".format(*said[lean]) for lean in ("own", "upright"))
        self.assertIn(f"it is {own} against {written}", self.page)
        clear = {feet: [one["by_m"] for one in self.told("alligator", feet)["crossing"]["pubis_moved"] if not one["through"]] for feet in FEET}
        self.assertEqual(clear, {"under": [-0.01, -0.02], "set_in": [-0.01, -0.02, -0.03]})
        self.assertIn("stays clear up to 2 cm with the feet under the hips and up to 3 cm with them set in", self.page)
        left, right = self.table["pubis"]["sideways_m"]
        self.assertIn(f"reaching {100 * right:.1f} cm to the right of the middle and {-100 * left:.1f} cm to the left", self.page)
        self.assertAlmostEqual((left + right) / 2, 0.02, delta=0.001)

    def test_the_page_says_what_the_hip_and_the_knee_do(self) -> None:
        def most(lean: str, joint: str) -> tuple[float, float]:
            both = [self.told(lean, "under")["joints"][f"{joint}{side}"]["used"] for side in ("", "_L")]
            return min(low for low, _ in both), max(high for _, high in both)

        self.assertIn(f"it opens by up to {most('own', 'hip_abduction')[1]:.0f}°, where it opened by up to {most('upright', 'hip_abduction')[1]:.0f}° before", self.page)
        opened = max(one["joints"][f"hip_abduction{side}"]["used"][1] for one in self.table["walks"].values() for side in ("", "_L"))
        for page in (self.page, (ROOT / "ROADMAP.md").read_text(encoding="utf-8")):
            self.assertIn(f"the hip never opens by more than {opened:.0f}°", page)
        self.assertIn(f"tilts by up to {-most('upright', 'knee_varus')[0]:.0f}° in the rest", self.page)
        low, high = most("alligator", "knee_varus")
        self.assertIn(f"tilted by at least {-most('own', 'knee_varus')[1]:.0f}° in every frame, and by {-high:.0f}° to {-low:.0f}° with the alligator's amount", self.page)
        joint = self.told("upright", "under")["joints"]["knee_varus"]
        self.assertIn(f"The joint file allows {-joint['range'][0]:.0f}°", self.page)
        self.assertAlmostEqual(joint["at_an_end"] / 319, 0.5, delta=0.05)

    def test_the_page_says_how_far_the_body_is_carried(self) -> None:
        said = [f"{self.told('own', feet)['carried_m']:.3f} m where it was {self.told('upright', feet)['carried_m']:.3f} m" for feet in FEET]
        self.assertIn(f"{said[0]}, and {said[1]} with the feet set in", self.page)
        self.assertIn(f"with the hips {self.table['hips_m']:.3f} m apart", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        counts = [str(self.told(lean, "under")["crossing"]["pelvis"]) for lean in ("upright", "own", "tinamou")]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v21/README.md" in one)
            for count in (*counts, "319"):
                self.assertRegex(line, rf"\b{count}\b")
        for page in ("v11", "v12", "v19", "v20"):
            self.assertIn("[Bones V21](../v21/README.md)", (BONES / page / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v21/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v21/*.json", "docs/bones/v21/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("walks", "close"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
