"""The saved table of the rounding study against itself, the skin study's table and what the pages say."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v18"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((FOLDER / "round.json").read_text(encoding="utf-8"))
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.last = json.loads((ROOT / "docs" / "bones" / "v16" / "skin.json").read_text(encoding="utf-8"))

    def test_it_is_the_skin_studys_skin_and_walk(self) -> None:
        source, last = dict(self.table["source"]), dict(self.last["source"])
        self.assertEqual(source.pop("tables"), {"skin": self.last["version"]})
        last.pop("tables")
        self.assertEqual(source, last)
        self.assertEqual(self.table["walk"]["before"], self.last["cases"]["set_out"])
        self.assertEqual(self.table["walk"]["after"]["set_out_m"], self.table["walk"]["before"]["set_out_m"])
        self.assertIn(f"each leg set {self.table['walk']['after']['set_out_m']:.2f} m farther out", self.page)

    def test_the_belly_is_rounder_and_as_deep(self) -> None:
        belly, line = self.table["belly"], self.table["line"]
        for when in ("at_rest", "walking"):
            for one, other in zip(belly[when]["before"], belly[when]["after"], strict=True):
                self.assertLess(other, one / 10)
        self.assertLess(line["up_most_m"], 0.03)
        self.assertLess(line["down_most_m"], 0.005)
        lost = 1 - self.table["volume_m3"][1] / self.table["volume_m3"][0]
        self.assertTrue(0 < lost < 0.01)
        for said in (
            f"from {100 * belly['walking']['before'][1]:.1f}% to {100 * belly['walking']['after'][1]:.1f}% of the belly's sides",
            f"by {1000 * line['up_middle_m']:.0f} mm in the middle and by {1000 * line['up_most_m']:.0f} mm at most",
            f"holds {100 * lost:.2f}% less",
        ):
            self.assertIn(said, self.page)

    def test_the_page_gives_the_tables_numbers(self) -> None:
        made, belly, skin, moved = (self.table[name] for name in ("made", "belly", "skin", "moved"))
        rows = (
            ("Triangles", *(f"{many:,}" for many in made["triangles"])),
            ("The middle one of the belly's sides", *(f"{100 * side:.1f} cm" for side in belly["side_m"])),
            ("Belly bent by more than 30°, at rest", *(f"{100 * belly['at_rest'][name][1]:.1f}%" for name in ("before", "after"))),
            ("Belly bent by more than 30°, most in the walk", *(f"{100 * belly['walking'][name][1]:.1f}%" for name in ("before", "after"))),
            ("Whole skin bent by more than 30°, at rest", *(f"{100 * skin[name][1]:.1f}%" for name in ("before", "after"))),
            ("What the skin holds, at rest", *(f"{many:.2f} m³" for many in self.table["volume_m3"])),
        )
        for row in rows:
            self.assertIn("| " + " | ".join(row) + " |", self.page)
        self.assertEqual(belly["bent_over_deg"][1], 30.0)
        self.assertIn(f"by {1000 * moved['middle_m']:.0f} mm in the middle and by {1000 * moved['nine_tenths_m']:.0f} mm or less for nine tenths", self.page)
        self.assertTrue(moved["most_on"].startswith("DEF-tail"))
        self.assertIn(f"One on the tail, where the triangles are largest, moved {1000 * moved['most_m']:.0f} mm", self.page)

    def test_the_tips_are_the_ones_the_page_names(self) -> None:
        tips = self.table["made"]["tips"]
        count = {part: sum(part in name for name in tips) for part in ("finger", "toe", "tail", "hip_helper.L")}
        self.assertEqual(count, {"finger": 4, "toe": 8, "tail": 1, "hip_helper.L": 1})
        self.assertIn(f"{len(tips)} points have less than {self.table['made']['tip_deg']:.0f}° of skin about them", self.page)
        self.assertEqual(self.table["made"]["left_alone"], ["DEF-head", "DEF-jaw"])

    def test_the_bones_come_as_far_out_as_the_page_says(self) -> None:
        one, other = (self.table["walk"][name]["outside"] for name in ("before", "after"))
        for bone in ("thigh.R", "thigh.L"):
            self.assertEqual((one[bone]["farthest_m"], other[bone]["farthest_m"]), (0.0, 0.0))
        rows = {"Right shank": "shin.R", "Right metatarsus": "metatarsus.R", "Right toes": "toes.R", "Left shank": "shin.L", "Left metatarsus": "metatarsus.L", "Left toes": "toes.L", "Hip bones": "hips"}
        self.assertEqual(set(rows.values()) | {"thigh.R", "thigh.L"}, set(other))
        for said, bone in rows.items():
            self.assertIn(f"| {said} | {100 * one[bone]['farthest_m']:.1f} cm | {100 * other[bone]['farthest_m']:.1f} cm |", self.page)
        more = max(other[bone]["farthest_m"] - one[bone]["farthest_m"] for bone in rows.values())
        self.assertIn(f"come up to {1000 * more:.0f} mm farther through", self.page)

    def test_the_legs_cross_at_the_feet_alone(self) -> None:
        one, other = (self.table["walk"][name]["through"] for name in ("before", "after"))
        for found in (one, other):
            self.assertEqual((found["frames"], found["thighs"], found["shanks"], found["any"]), (319, 0, 0, found["feet"]))
        self.assertIn(f"in {other['any']} frames and not {one['any']}, still at the feet alone", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        sharp = [f"{100 * self.table['belly']['walking'][name][1]:.1f}%" for name in ("before", "after")]
        for name in ("README.md", "ROADMAP.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            line = next(one for one in text.splitlines() if "docs/bones/v18/README.md" in one)
            self.assertIn(f"from {sharp[0]} to {sharp[1]}", line)
        last = (ROOT / "docs" / "bones" / "v17" / "README.md").read_text(encoding="utf-8")
        self.assertIn("[Bones V18](../v18/README.md)", last)
        self.assertNotIn("flat facets", last)

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("corners", "walk"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
