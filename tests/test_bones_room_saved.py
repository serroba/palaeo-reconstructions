"""The saved table of the belly that makes room for the knees against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v27"
WALKS = {"was": "Old walk", "now": "New walk"}


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def cm(metres: float, places: int = 1) -> str:
    return f"{100 * metres:.{places}f} cm"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v27/room.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def test_the_skin_the_bones_and_the_walks_are_the_last_studies_own(self) -> None:
        told = read("v26/go_over.json")
        for what in ("leg", "adult", "poses_sha256"):
            self.assertEqual(self.table["source"][what], told["source"][what])
        self.assertEqual(self.table["source"]["tables"], {"told": told["version"]})
        self.assertEqual(self.table["walks"], told["walks"])
        self.assertEqual(self.table["sunk"]["was"], told["sunk"])
        self.assertEqual(self.table["folded"]["was"], {name: told["folded"][name] for name in WALKS})

    def test_no_knee_is_in_the_belly_and_every_frame_was_asked(self) -> None:
        for name in WALKS:
            now = self.table["sunk"]["now"]["set_out"][name]
            self.assertEqual((now["frames"], now["sunk"], now["deep_m"], now["area_m2"]), (157, 0, [0.0, 0.0], [0.0, 0.0]))
        self.assertEqual({(one["sunk"], one["deep_m"][1]) for one in self.table["sunk"]["now"]["artist"].values()}, {(0, 0.0)})

    def test_the_page_gives_what_each_step_does(self) -> None:
        sunk, past = self.table["sunk"], self.table["belly"]["past_m"]
        for name, said in WALKS.items():
            each = [sunk["was"]["set_out"][name], sunk["legs"][name], sunk["now"]["set_out"][name]]
            self.assertIn(row(f"{said}: frames", *(f"{one['sunk']} of 157" for one in each)), self.page)
            self.assertIn(row(f"{said}: deepest", *(cm(one["deep_m"][1]) for one in each[:2]), "none"), self.page)
        for side, said in (("R", "right"), ("L", "left")):
            self.assertIn(row(f"How far the belly is past the {said} leg", cm(past["was"][side]), cm(past["legs"][side]), f"clear by {cm(self.table['belly']['left_m'])}"), self.page)

    def test_the_page_gives_what_the_belly_gave(self) -> None:
        belly = self.table["belly"]
        self.assertIn(f"by {cm(belly['drawn_in_m'])} on each side at the most, where it was {100 * belly['wide_m']['was']:.0f} cm wide and is now {100 * belly['wide_m']['now']:.0f}.", self.page)
        self.assertIn(f"drawn in by up to {cm(belly['drawn_in_m'])} on a copy", self.page.splitlines()[0])
        self.assertIn(f"{belly['ahead_m']:.2f} m ahead of the hips and {-belly['above_m']:.2f} m below them", self.page)
        self.assertIn(f"gives {cm(belly['drawn_in_m'])} where it gave", self.page)
        self.assertEqual((belly["reach_m"], belly["frames"]), (0.45, 2 * 53 + 1))

    def test_the_page_says_how_the_legs_differed(self) -> None:
        inward, moved = self.table["legs"]["inward_m"], self.table["legs"]["moved_m"]
        near = [k for k, level in enumerate(self.table["legs"]["below_the_knee_m"]) if abs(level) < 0.2]
        right, left = ([round(100 * inward["was"][side][k]) for k in near] for side in ("R", "L"))
        self.assertEqual(len(set(right)), 1)
        self.assertIn(f"the right leg's skin reaches {right[0]} cm inward of the knee joint and the left one's {min(left)} to {max(left)}", self.page)
        for k in near:
            self.assertAlmostEqual(inward["now"]["R"][k], inward["now"]["L"][k], delta=0.005)
        self.assertIn(f"by {cm(moved['R'])} on the right at the most and by less than a millimetre on the left", self.page)
        self.assertLess(moved["L"], 1e-3)

    def test_the_page_gives_what_it_costs(self) -> None:
        was, now = (self.table["bones"][name] for name in ("was", "now"))
        hips, whole = self.table["hip_bones"], self.table["whole"]
        for said, before, after in (
            ("Frames of 157 with a hip bone in a knee's or shank's skin, right leg", hips["was"]["R"], hips["now"]["R"]),
            ("The same, left leg", hips["was"]["L"], hips["now"]["L"]),
            ("Thighs' skin folded into the animal, at the worst frame", *(f"{100 * self.table['folded'][name]['now'][1]:.1f}%" for name in ("was", "now"))),
            ("Points of the right shin outside the skin, at the most", *(f"{100 * one['shin.R']['outside']:.1f}%" for one in (was, now))),
            ("Points of the hip bones outside the skin, at the most", *(f"{100 * one['hips']['outside']:.1f}%" for one in (was, now))),
            ("The farthest hip bone outside the skin", *(cm(one["hips"]["far_m"]) for one in (was, now))),
            ("Frames of 157 in which the feet's skins meet", *(self.table["through"][name]["feet"] for name in ("was", "now"))),
            ("What the closed skin holds", *(f"{whole['holds_m3'][name]:.2f} m³" for name in ("was", "now"))),
        ):
            self.assertIn(row(said, before, after), self.page)
        for bone, one in was.items():
            if bone not in ("shin.R", "hips"):
                self.assertEqual(one, now[bone])
        self.assertEqual(was["shin.R"]["far_m"], now["shin.R"]["far_m"])
        self.assertIn(f"but for the pubis, by {1000 * (now['hips']['far_m'] - was['hips']['far_m']):.0f} mm", self.page)
        self.assertIn(f"Yes: {cm(now['hips']['far_m'] - was['hips']['far_m'])}, and {100 * (now['shin.R']['outside'] - was['shin.R']['outside']):.1f} points", self.page)

    def test_the_page_gives_what_was_moved_and_pulled(self) -> None:
        whole = self.table["whole"]
        lost = 1 - whole["holds_m3"]["now"] / whole["holds_m3"]["was"]
        self.assertIn(f"The animal loses {100 * lost:.1f}% of its volume", self.page)
        self.assertIn(row("Less than 1% of the volume is lost", f"Yes, {100 * lost:.1f}%"), self.page)
        self.assertIn(f"over {whole['moved_m2']:.1f} of its {whole['of_m2']:.1f} m². Of all of it, {100 * whole['pulled']:.1f}% is pulled and {100 * whole['squeezed']:.1f}% squeezed by more than a tenth. The longest triangle is {whole['longest']:.2f} times", self.page)

    def test_the_page_says_what_is_left_with_the_hips_as_scanned(self) -> None:
        was, now = ([self.table["sunk"][name]["as_scanned"][walk] for walk in WALKS] for name in ("was", "now"))
        self.assertEqual({one["sunk"] for one in (*was, *now)}, {157})
        self.assertIn(f"in all 157 frames of both walks, {cm(now[0]['deep_m'][1])} deep at the most on the old and {100 * now[1]['deep_m'][1]:.1f} on the new, where it was {100 * was[0]['deep_m'][1]:.1f} and {100 * was[1]['deep_m'][1]:.1f}", self.page)
        self.assertIn(f"still in the belly, up to {cm(now[1]['deep_m'][1])} deep, and this does not mend that", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        belly, whole = self.table["belly"], self.table["whole"]["holds_m3"]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v27/README.md" in one)
            self.assertIn(f"by {cm(belly['drawn_in_m'])} on each side at the most, to {100 * belly['wide_m']['now']:.0f} cm where it was {100 * belly['wide_m']['was']:.0f} wide", line)
            self.assertRegex(line, rf"\b{self.table['sunk']['was']['set_out']['now']['sunk']}\b")
            self.assertIn(f"{100 * (1 - whole['now'] / whole['was']):.1f}% of its volume", line)
            self.assertIn("The skin in use is unchanged", line)
        self.assertIn(f"That leaves {self.table['sunk']['legs']['now']['sunk']} frames", line)
        self.assertIn(f"in {self.table['hip_bones']['was']['R']} frames", line)
        self.assertIn(f"up to {cm(self.table['sunk']['now']['as_scanned']['now']['deep_m'][1])} deep", line)
        self.assertIn("[Bones V27](../v27/README.md)", (BONES / "v26" / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v27/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v27/*.json", "docs/bones/v27/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("belly", "front"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
