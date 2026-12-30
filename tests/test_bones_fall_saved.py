"""The saved table of a walk that keeps going over each foot against itself, the tables it leans on and what the pages say."""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v24"
ORDER = ("stands", "falls", "slowest", "likeliest", "quickest", "strides")


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def row(name: str, cells: list[str]) -> str:
    return f"| {name} | {' | '.join(cells)} |"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    walks: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v24/fall.json")
        cls.walks = cls.table["walks"]
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def test_every_frame_of_every_walk_was_found_and_the_control_is_the_walk_in_use(self) -> None:
        self.assertEqual(tuple(self.walks), ORDER)
        for name, one in self.walks.items():
            with self.subTest(walk=name):
                self.assertEqual((one["gave_out"], one["found"]), (None, one["asked"]))
                self.assertLess(one["off_target_m"], 1e-4)
                self.assertEqual({one["crossing"]["of"], one["felt"]["of"]}, {157})
                self.assertEqual(one["crossing"]["legs"], 0)
                self.assertAlmostEqual(one["frame_s"] * 78 * one["steps_a_second"], 1.0, places=4)
        control = self.table["control"]
        self.assertEqual((control["walk"], control["crosses_as_counted"]), ("own.under", True))
        self.assertLess(control["off_m"], 1e-5)
        saved = read("v21/let_out.json")["walks"]["own.under"]
        self.assertEqual(self.walks["stands"]["asked"], saved["asked"])
        self.assertLessEqual(self.walks["stands"]["crossing"]["pelvis"], saved["crossing"]["pelvis"])

    def test_the_numbers_it_was_given_are_the_other_studies(self) -> None:
        sway = read("v23/sway.json")
        self.assertAlmostEqual(self.table["one_foot"], sway["walks"]["walk"]["one_foot"]["time"], places=5)
        self.assertAlmostEqual(self.table["height_m"], sway["walks"]["rex"]["height_m"], places=5)
        self.assertAlmostEqual(self.table["step_m"], read("v11/walk.json")["track"]["step_m"], places=5)
        self.assertEqual([self.walks[name]["steps_a_second"] for name in ORDER[2:]], [0.41, 0.66, 0.84, 0.66])
        self.assertEqual({name: self.walks[name]["step_m"] for name in ORDER}, {**dict.fromkeys(ORDER[:5], 1.01), "strides": 1.94})
        for name in ("bird", "paces"):
            self.assertEqual(self.table["source"][name], sway["source"][name])
        self.assertEqual(self.table["source"]["tables"], {"stood": "bones-v3", "walked": "bones-v11", "joined": "bones-v10", "let_out": "bones-v21", "swayed": "bones-v23"})

    def test_a_falling_body_sways_as_a_pendulum_of_its_pace_does(self) -> None:
        for name in ORDER[1:]:
            one = self.walks[name]
            beat = math.sqrt(9.81 / one["stride"]["height_m"]) / one["steps_a_second"]
            self.assertAlmostEqual(one["stride"]["pendulum"], 1 - 1 / math.cosh(beat / 2), places=4)
            self.assertAlmostEqual(one["stride"]["share"], one["stride"]["pendulum"], delta=0.02)

    def test_the_rule_is_nearer_the_bird_than_a_straight_line_and_that_nearer_than_the_rule_in_use(self) -> None:
        bird = self.table["bird"]
        self.assertLess(3 * bird["falls"]["off_m"][0], bird["straight"]["off_m"][0])
        self.assertLess(2 * bird["straight"]["off_m"][0], bird["stands"]["off_m"][0])
        self.assertLess(bird["falls"]["off_m"][1], 0.005)
        for key, name in (("stands", "The rule in use"), ("falls", "The new rule"), ("straight", "A straight line down the middle, at an even pace")):
            self.assertIn(row(name, [f"{1000 * part:.1f} mm" for part in bird[key]["off_m"]]), self.page)
        way = read("v23/sway.json")["walks"]["walk"]["one_foot"]["way"]
        self.assertIn(f"The new rule puts {percent(bird['falls']['one_foot']['way'])} of the bird's way ahead on one foot, and it was {percent(way)}", self.page)
        ahead, aside = bird["felt"]["off_ahead_m"], bird["felt"]["off_aside_m"]
        self.assertIn(f"It puts the press {1000 * ahead[0]:.0f} mm from where they felt it at the median ahead and {1000 * aside[0]:.1f} mm to the side, and {1000 * ahead[1]:.0f} mm at the most", self.page)

    def test_the_page_says_of_each_walk_what_the_table_holds(self) -> None:
        def cells(tell: Any) -> list[str]:
            return [tell(self.walks[name]) for name in ORDER]

        for name, tell in (
            ("One step", lambda one: f"{one['step_m']:.2f} m"),
            ("Speed", lambda one: f"{one['stride']['speed_m_s']:.2f} m/s"),
            ("Time on one foot", lambda one: percent(one["stride"]["one_foot"]["time"])),
            ("Way ahead made on one foot", lambda one: percent(one["stride"]["one_foot"]["way"])),
            ("Weight goes from side to side", lambda one: f"{100 * one['stride']['sway_m']:.0f} cm"),
            ("Frames in which the ground would have to press outside the feet", lambda one: str(one["felt"]["outside"])),
            ("Frames in which a leg bone passes through the pubis", lambda one: str(one["crossing"]["pelvis"])),
            ("Fastest joint", lambda one: f"{one['quickest']['deg_a_second']:.0f}°/s"),
        ):
            self.assertIn(row(name, cells(tell)), self.page)
        stands, likely, strides = (self.walks[name] for name in ("stands", "likeliest", "strides"))
        self.assertIn(f"in {stands['felt']['outside']} frames, by as much as {-stands['felt']['inside_m'][1]:.2f} m", self.page)
        hurried = self.table["hurried"]
        self.assertIn(f"Hurried to {hurried['steps_a_second']} steps a second it would be {hurried['outside']} frames and {-hurried['inside_m'][1]:.1f} m", self.page)
        moved = {name: {shift["by_m"]: shift["through"] for shift in self.walks[name]["crossing"]["pubis_moved"]} for name in ORDER}
        self.assertEqual([moved["likeliest"][by] for by in (-0.01, -0.02, -0.03)], [0, 0, 0])
        self.assertIn(f"with 4 cm it is {moved['likeliest'][-0.04]} against {moved['stands'][-0.04]}", self.page)
        self.assertIn(f"The longer steps are at {moved['strides'][-0.03]} with 3 cm and {moved['strides'][-0.04]} with 4", self.page)
        self.assertGreater(strides["quickest"]["deg_a_second"], 2 * likely["quickest"]["deg_a_second"])
        self.assertIn("ankle", strides["quickest"]["joint"])
        press = [max(self.walks[name]["felt"]["off_ahead_m"][1] for name in names) for names in (("likeliest",), ("strides",))]
        self.assertIn(f"moves the press by up to {100 * press[0]:.0f} cm from where the rule has it, and by {100 * press[1]:.0f} cm with the longer steps", self.page)
        high = {name: self.walks[name]["height_m"][1] - self.walks[name]["height_m"][0] for name in ORDER}
        self.assertLess(max(high[name] for name in ORDER[1:5]), 0.0035)
        self.assertAlmostEqual(high["strides"], 0.005, delta=0.0005)
        self.assertAlmostEqual(max(self.walks[name]["from_ever_m"] for name in ORDER), 0.05, delta=0.005)

    def test_the_result_is_told_as_it_was_found(self) -> None:
        stands, likely, bird = self.walks["stands"], self.walks["likeliest"], self.table["bird"]
        reach = {name: one["step_m"] for name, one in self.table["longest"].items()}
        self.assertFalse(any(one["stopped_by_the_search"] for one in self.table["longest"].values()))
        self.assertGreater(reach["likeliest"], self.walks["strides"]["step_m"])
        way, sway = percent(likely["stride"]["one_foot"]["way"]), [f"{100 * one['stride']['sway_m']:.0f}" for one in (likely, stands)]
        off = [f"{1000 * bird[name]['off_m'][0]:.1f}" for name in ("falls", "stands")]
        self.assertIn(f"makes {way} of its way ahead on one foot where it made none, and it sways {sway[0]} cm where it swayed {sway[1]}", self.page)
        self.assertEqual(stands["stride"]["one_foot"]["way"], 0.0)
        self.assertIn(f"the new rule is {off[0]} mm off at the median and the old one {off[1]} mm", self.page)
        self.assertIn(f"up to {reach['likeliest']:.2f} m, where {reach['stands']:.2f} m was the most", self.page)
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v24/README.md" in one)
            for said in (f"{way} of its way ahead on one foot", f"{sway[0]} cm", f"{off[0]} mm", f"{off[1]} mm", "This study did not change the walk in use"):
                self.assertIn(said, line)
        self.assertIn(f"its longest step is {reach['likeliest']:.2f} m where it was {reach['stands']:.2f}", line)
        self.assertIn(f"in {stands['felt']['outside']} of a stride's 157 frames, and the new one in {likely['felt']['outside']}", line)

    def test_the_page_says_which_walk_was_in_use_and_which_is_now(self) -> None:
        self.assertIn("BEFORE, NOW = LET_OUT, KEEPS_GOING", (ROOT / "tools" / "bones" / "walks.py").read_text(encoding="utf-8"))
        self.assertIn("The walk in use on this page is the one of [Bones V21](../v21/README.md)", self.page)
        self.assertIn("[Bones V26](../v26/README.md)", self.page)

    def test_the_study_is_named_where_it_has_to_be(self) -> None:
        for page in ("v5", "v22", "v23"):
            self.assertIn("[Bones V24](../v24/README.md)", (BONES / page / "README.md").read_text(encoding="utf-8"))
        credits = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
        self.assertIn("docs/bones/v24/README.md", credits)
        self.assertIn("10.1109/robot.2003.1241826", credits)
        self.assertIn('path = ["docs/bones/v24/*.json", "docs/bones/v24/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))
        self.assertIn("bones-fall-check", (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
        checked = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones_fall.py", "tools/bones/fall.py"):
            self.assertIn(name, checked)

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("walk", "bird", "strides"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)
        self.assertIn("`tools/bones/fall.py`", self.page)
        self.assertTrue((ROOT / "tools" / "bones" / "fall.py").is_file())


if __name__ == "__main__":
    unittest.main()
