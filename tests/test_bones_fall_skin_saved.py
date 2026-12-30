"""The saved table of the skin on the walk that keeps going against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v25"
USED, SAME, LONG = WALKS = ("stands", "likeliest", "strides")
PARTS = {"shank": "shin", "metatarsus": "metatarsus", "toes": "toes"}


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v25/fall_skin.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def far(self, bone: str) -> list[float]:
        return [self.table["as_scanned"][name]["outside"][bone]["farthest_m"] for name in WALKS]

    def meets(self, part: str, case: str = "as_scanned") -> list[int]:
        return [self.table[case][name]["through"][part] if case == "as_scanned" else self.table[case][name][part] for name in WALKS]

    def test_the_walks_are_the_ones_the_last_study_holds(self) -> None:
        fell = read("v24/fall.json")
        self.assertEqual(self.table["source"]["poses_sha256"], fell["source"]["poses_sha256"])
        for name in WALKS:
            mine = self.table["walks"][name]
            self.assertEqual((mine["step_m"], mine["steps_a_second"], mine["frames"]), (fell["walks"][name]["step_m"], fell["walks"][name]["steps_a_second"], 157))
        self.assertIn("step of {:.2f} m and with a published one of {:.2f} m".format(*(self.table["walks"][name]["step_m"] for name in (SAME, LONG))), self.page)
        self.assertIn("A stride takes {:.1f} seconds on the walk in use and {:.1f} on the new ones".format(*(2 / self.table["walks"][name]["steps_a_second"] for name in (USED, SAME))), self.page)

    def test_the_walk_in_use_is_the_one_the_skin_was_hung_on_before(self) -> None:
        told = read("v22/new_walk.json")
        self.assertEqual((self.table["skin"], self.table["source"]["adult"], self.table["source"]["leg"]), (told["skin"], told["source"]["adult"], told["source"]["leg"]))
        self.assertAlmostEqual(self.table["set_out"]["each_leg_out_m"], told["hips"]["each_leg_out_m"], places=6)
        whole = told["cases"]["as_scanned"]["now"]
        for bone, one in self.table["as_scanned"][USED]["outside"].items():
            self.assertLessEqual(one["farthest_m"], whole["outside"][bone]["farthest_m"] + 1e-6, bone)
        for part in ("thighs", "shanks", "feet"):
            self.assertLessEqual(self.meets(part)[0], whole["through"][part])

    def test_the_page_gives_how_far_each_bone_comes_out(self) -> None:
        self.assertEqual({far for side in "RL" for far in self.far(f"thigh.{side}")}, {0.0})
        self.assertIn(row("Thighs", "inside", "inside", "inside"), self.page)
        for said, side in (("Right", "R"), ("Left", "L")):
            for name, part in PARTS.items():
                self.assertIn(row(f"{said} {name}", *(f"{100 * far:.1f} cm" for far in self.far(f"{part}.{side}"))), self.page)
        self.assertIn(row("Hip bones", *(f"{100 * far:.1f} cm" for far in self.far("hips"))), self.page)
        more = [far[k] - far[0] for side in "RL" for part in PARTS.values() for far in [self.far(f"{part}.{side}")] for k in (1, 2)]
        self.assertIn(f"no other leg bone comes out more than {1000 * max(more):.0f} mm farther", self.page)
        self.assertLess(max(more), 0.01)
        used, _, longer = self.far("hips")
        self.assertIn(f"the pubis comes {100 * (longer - used):.1f} cm farther out", self.page)

    def test_the_page_gives_where_the_skins_meet(self) -> None:
        for part in ("thighs", "shanks", "feet"):
            self.assertIn(row(f"Hips as scanned: {part}", *self.meets(part)), self.page)
            self.assertIn(row(f"Each leg 12 cm farther out: {part}", *self.meets(part, "set_out")), self.page)
        used, same, longer = self.meets("shanks")
        self.assertLess(longer, used)
        self.assertLess(used, same)
        self.assertIn(f"in {longer} of a stride's 157 frames, where the walk in use has {used}. With the project's own step it is {same}", self.page)
        self.assertTrue(self.page.splitlines()[0].endswith(f"meet in {longer} frames of a stride where it was {used}"))
        # With each leg 2 cm out no shanks meet, on any walk.
        columns = self.table["apart"]["columns"]
        self.assertEqual({(first := self.table["apart"][name]["rows"][0])[columns.index("shanks")] + round(first[0] - 0.02, 9) for name in WALKS}, {0})

    def test_the_shanks_meet_in_one_half_of_the_stride(self) -> None:
        for name in WALKS:
            first, last = self.table["when"][name]["shanks"][0][0], self.table["when"][name]["shanks"][-1][1]
            # Within the 79 frames that end at frame 130, about the right foot's swing, whose middle is frame 118.
            self.assertTrue(130 - 79 < first <= last < 130, name)

    def test_the_runs_add_up_to_the_counts(self) -> None:
        for name in WALKS:
            for part, runs in self.table["when"][name].items():
                self.assertEqual(sum(last - first + 1 for first, last in runs), self.table["as_scanned"][name]["through"][part])

    def test_a_foot_is_up_for_longer_and_the_feet_meet_in_as_large_a_share_of_it(self) -> None:
        up = [self.table["walks"][name]["frames"] - self.table["walks"][name]["both_down"] for name in (USED, SAME)]
        self.assertIn(f"{up[1]} frames of the stride where it was {up[0]}", self.page)
        self.assertEqual([round(10 * feet / one) for feet, one in zip(self.meets("feet"), up, strict=False)], [6, 6])
        self.assertIn("in six of ten on both walks", self.page)

    def test_the_page_gives_how_far_the_skin_is_pulled(self) -> None:
        told = self.table["pulled"]
        for said, one in (("Walk in use", told[USED]), ("Keeps going, 1.01 m", told[SAME]), ("Keeps going, 1.94 m", told[LONG]), ("The artist's own walk, moved by the artist's own rig", told["artist"]["walk"])):
            self.assertIn(row(said, f"{100 * one['leg']['pulled'][1]:.1f}%", f"{100 * one['leg']['squeezed'][1]:.1f}%"), self.page)
        for way, most in (("pulled", 1), ("squeezed", 0)):
            self.assertEqual(sum(told[name]["leg"][way][1] > told["artist"]["walk"]["leg"][way][1] for name in WALKS), most)

    def test_no_lifted_foot_goes_under_where_it_stood(self) -> None:
        self.assertEqual({one["frames"] for name in WALKS for one in self.table["lifted"][name].values()}, {0})
        self.assertIn("A lifted foot's skin never goes lower", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        counts = self.meets("shanks")
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v25/README.md" in one)
            for count in counts:
                self.assertRegex(line, rf"\b{count}\b")
        for page in ("v22", "v24"):
            self.assertIn("[Bones V25](../v25/README.md)", (BONES / page / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v25/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v25/*.json", "docs/bones/v25/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("walk", "legs"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
