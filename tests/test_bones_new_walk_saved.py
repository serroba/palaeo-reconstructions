"""The saved table of the walk moved over against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v22"
NAMES = {"thigh": "thigh", "shank": "shin", "metatarsus": "metatarsus", "toes": "toes"}


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v22/new_walk.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def pair(self, case: str) -> tuple[Any, Any]:
        both = self.table["cases"][case]
        return both["before"], both["now"]

    def test_the_walks_are_the_ones_the_earlier_tables_hold(self) -> None:
        before, now = (self.table["walks"][key] for key in ("before", "now"))
        walked, let_out = read("v11/walk.json"), read("v21/let_out.json")
        self.assertEqual((before["study"], before["name"]), (walked["version"], "wide_midline.0"))
        self.assertEqual((now["study"], now["name"]), (let_out["version"], "own.under"))
        self.assertEqual(before["carried_m"], walked["cases"]["wide_midline"]["carried_m"])
        self.assertEqual((now["carried_m"], now["sha256_of_matrices"]), (let_out["walks"]["own.under"]["carried_m"], let_out["source"]["poses_sha256"]))
        self.assertEqual(before["sha256_of_matrices"], read("v18/round.json")["source"]["poses"]["sha256_of_matrices"])
        self.assertIn(f"leans the hip out by {let_out['leans']['own']['hip_abduction']:g}°", self.page)
        self.assertEqual(let_out["leans"]["own"]["hip_rotation"], 0.0)
        self.assertEqual(self.table["source"]["tables"], {"walked": "bones-v11", "let_out": "bones-v21", "rounded": "bones-v18", "weighed": "bones-v15"})

    def test_the_old_walk_comes_out_as_the_rounding_study_saved_it(self) -> None:
        def near(one: Any, other: Any, at: str) -> None:
            if isinstance(one, dict):
                self.assertEqual(set(one), set(other), at)
                for key, value in one.items():
                    near(value, other[key], f"{at}.{key}")
            elif isinstance(one, list):
                self.assertEqual(len(one), len(other), at)
                for k, value in enumerate(one):
                    near(value, other[k], f"{at}.{k}")
            elif isinstance(one, float):
                self.assertAlmostEqual(one, other, places=5, msg=at)
            else:
                self.assertEqual(one, other, at)

        rounded = read("v18/round.json")
        near(self.table["cases"]["set_out"]["before"], rounded["walk"]["after"], "walk")
        self.assertEqual(self.table["skin"], {"points": rounded["made"]["points"][1], "triangles": rounded["made"]["triangles"][1]})
        self.assertAlmostEqual(self.table["hips"]["each_leg_out_m"], (self.table["hips"]["rig_m"] - self.table["hips"]["bones_m"]) / 2, places=5)
        self.assertIn(f"{100 * self.table['hips']['each_leg_out_m']:.0f} cm is how much farther out the artist's own hips are", self.page)

    def test_nothing_that_would_speak_against_moving_was_found(self) -> None:
        for case in ("as_scanned", "set_out"):
            before, now = self.pair(case)
            for name, bone in now["outside"].items():
                was = before["outside"][name]["farthest_m"]
                with self.subTest(case=case, bone=name):
                    if name.startswith("thigh"):
                        self.assertEqual((was, bone["farthest_m"]), (0.0, 0.0))
                    else:
                        self.assertLess(bone["farthest_m"] - was, 0.01)
                        self.assertGreater(bone["farthest_m"], 0.0)
            for part, count in now["through"].items():
                self.assertLessEqual(count, before["through"][part], part)

    def test_the_page_gives_how_far_each_bone_comes_out(self) -> None:
        before, now = self.pair("as_scanned")
        aside, too = self.pair("set_out")
        self.assertIn("| Thighs | inside | inside |", self.page)
        for side, letter in (("Right", "R"), ("Left", "L")):
            for said, part in list(NAMES.items())[1:]:
                was, being = (f"{100 * one['outside'][f'{part}.{letter}']['farthest_m']:.1f} cm" for one in (before, now))
                self.assertIn(f"| {side} {said} | {was} | {being} |", self.page)
                # How far out a leg is set moves a bone and the skin that hangs on it alike.
                self.assertAlmostEqual(now["outside"][f"{part}.{letter}"]["farthest_m"], too["outside"][f"{part}.{letter}"]["farthest_m"], places=4)
        for said, one, other in (("hips as scanned", before, now), ("each leg 12 cm farther out", aside, too)):
            was, being = (f"{100 * row['outside']['hips']['farthest_m']:.1f} cm" for row in (one, other))
            self.assertIn(f"| Hip bones, {said} | {was} | {being} |", self.page)
        worse = now["outside"]["hips"]["farthest_m"] - before["outside"]["hips"]["farthest_m"]
        for text in (self.page, (ROOT / "ROADMAP.md").read_text(encoding="utf-8")):
            self.assertIn(f"come {1000 * worse:.0f} mm farther out", text)

    def test_the_page_gives_where_the_skins_meet(self) -> None:
        for said, case in (("Hips as scanned", "as_scanned"), ("Each leg 12 cm farther out", "set_out")):
            before, now = (one["through"] for one in self.pair(case))
            self.assertEqual((before["frames"], now["frames"]), (319, 319))
            for part in ("thighs", "shanks", "feet"):
                self.assertIn(f"| {said}: {part} | {before[part]} | {now[part]} |", self.page)
        apart = self.table["apart"]
        columns = apart["columns"]
        clean = {key: next(row[0] for row in apart[key]["rows"] if row[columns.index("shanks")] == 0) for key in ("before", "now")}
        self.assertIn(f"each leg {100 * clean['now']:.0f} cm farther out where it took {100 * clean['before']:.0f} cm", self.page)
        self.assertEqual({apart[key]["clear"]["each_leg_out_m"] for key in ("before", "now")}, {0.35})
        self.assertEqual({apart[key]["clear"]["any"] for key in ("before", "now")}, {0})
        self.assertIn("each still has to go 0.35 m out", self.page)

    def test_the_page_says_how_much_wider_the_animal_is(self) -> None:
        low, middle, high = self.table["knees"]["wider"]
        self.assertIn(f"{100 * low:.0f} to {100 * high:.0f} cm wider across them", self.page)
        self.assertTrue(low <= middle <= high)
        for before, now in zip(self.table["knees"]["before"], self.table["knees"]["now"], strict=True):
            self.assertGreater(now - before, 0.04)
        self.assertLess(self.table["farther"]["toes.R"][1], self.table["farther"]["thigh.R"][1])

    def test_the_tails_answer_is_what_it_was(self) -> None:
        before, now, weighed = self.table["tail"]["before"], self.table["tail"]["now"], read("v15/weight.json")
        self.assertAlmostEqual(before["no_tail_ahead_of_feet_m"], weighed["no_tail"]["middle"]["ahead_of_feet_m"], places=6)
        for way, was in before["ways"].items():
            being = now["ways"][way]
            self.assertEqual((was["stopped_by"], was["meets_a_leg"]), (being["stopped_by"], being["meets_a_leg"]))
            self.assertFalse(being["meets_a_leg"])
            self.assertAlmostEqual(was["turned_deg"], being["turned_deg"], places=1)
        right, left = (abs(now["ways"][way]["weight_moved_m"][2]) for way in ("right", "left"))
        self.assertIn(f"{right:.2f} m to the right or {left:.2f} m to the left, where one foot is {now['one_foot']['needs_m']:.2f} m away", self.page)
        self.assertIn(f"falls {now['no_tail_ahead_of_feet_m']:.2f} m ahead of the feet", self.page)
        self.assertEqual([now["one_foot"][side] for side in ("right", "left")], [None, None])

    def test_the_other_pages_say_the_same(self) -> None:
        (before, now) = (one["through"]["shanks"] for one in self.pair("as_scanned"))
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v22/README.md" in one)
            for count in (before, now, 319):
                self.assertRegex(line, rf"\b{count}\b")
        for page in ("v11", "v15", "v16", "v17", "v18", "v21"):
            self.assertIn("[Bones V22](../v22/README.md)", (BONES / page / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v22/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v22/*.json", "docs/bones/v22/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))
        self.assertIn(f"{now} frames where it was {before}", self.page)

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("walk", "legs"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)
        self.assertTrue((ROOT / "tools" / "bones" / "walks.py").is_file())
        self.assertIn("`tools/bones/walks.py`", self.page)


if __name__ == "__main__":
    unittest.main()
