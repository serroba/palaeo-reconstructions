"""The saved table of the tail swung as a chain, and what the pages say of it.

No deposit is read and nothing is swung: the table is held to itself, to
the tables of the studies it reads, and to the pages that tell of it.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_tail_sweep as tool
from bones import sweep

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v14"
SAID = {"least": "least", "mean": "mean", "most": "greatest"}
# How closely a number written with six figures agrees with one worked out again from others written so.
CLOSE = 2e-5


def read(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return found


def whole(value: float) -> int:
    """A number of degrees as the pages write it: a half goes up."""
    return math.floor(value + 0.5)


class Saved(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read(FOLDER / "sweep.json")
        cls.drawn = read(FOLDER / "drawn.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.tables = {name: read(path) for name, path in (("joints", tool.JOINTS), ("sides", tool.SIDES), ("ups", tool.UPS), ("join", tool.JOIN), ("stood", tool.STOOD))}
        cls.own = tool.limits(cls.tables, cls.table["tail"]["joints"])

    def test_it_was_written_from_the_tables_it_names(self) -> None:
        table, tables = self.table, self.tables
        self.assertEqual(list(table), ["about", "version", "source", "plan", "tail", "ways"])
        self.assertEqual((table["version"], table["about"]), (tool.VERSION, tool.ABOUT))
        # The archive each was read from, as the earlier tables name it.
        for name, told in (("tail", tables["joints"]["source"]["tail"]), ("leg", tables["stood"]["source"])):
            self.assertEqual(table["source"][name], {key: told[key] for key in table["source"][name]})
            self.assertLessEqual({"doi", "file", "bytes", "sha256", "licence"}, set(table["source"][name]))
        self.assertEqual(table["source"]["tables"], {name: one["version"] for name, one in tables.items()})
        for name in ("sides", "ups", "join"):
            self.assertEqual(tables[name]["source"]["tail"]["sha256"], table["source"]["tail"]["sha256"])
        self.assertEqual(tables["join"]["source"]["leg"]["sha256"], table["source"]["leg"]["sha256"])

    def test_the_plan_is_the_tools(self) -> None:
        plan = self.table["plan"]
        self.assertEqual((plan["shares_tried"], plan["step"], plan["found_within"]), (round(1 / sweep.STEP) + 1, sweep.STEP, sweep.WITHIN))
        self.assertEqual((plan["parts_apart"], plan["limits"], plan["rows"], plan["main_row"]), (sweep.APART, tool.LIMITS, list(tool.ROWS), tool.MAIN))
        ground = tool.ground(self.tables["join"], self.tables["stood"])
        self.assertEqual(list(plan["ground_m"]), list(ground))
        for name, level in ground.items():
            self.assertAlmostEqual(plan["ground_m"][name], level, delta=CLOSE)

    def test_the_tail_at_rest_is_the_joints_tables(self) -> None:
        tail = self.table["tail"]
        self.assertEqual((tail["joints"], tail["parts"]), (len(self.tables["joints"]["joints"]), len(self.tables["joints"]["joints"]) + 1))
        for name, level in self.table["plan"]["ground_m"].items():
            self.assertAlmostEqual(tail["rest_above_ground_m"][name], tail["lowest_m"] - level, delta=CLOSE)
        self.assertGreater(tail["rest_above_ground_m"]["at_rest"], tail["rest_above_ground_m"]["walked"])
        self.assertTrue(0 <= tail["neighbours_crossing"] <= tail["joints"])

    def test_each_swing_agrees_with_itself_and_with_the_limits(self) -> None:
        joints = self.table["tail"]["joints"]
        for name, (_, axis) in tool.WAYS.items():
            told = self.table["ways"][name]
            self.assertEqual(told["reach_along"], tool.AXES[axis])
            path = np.asarray(told["path_m"])
            self.assertEqual(path.shape, (tool.STEPS + 1, 3))
            np.testing.assert_array_equal(path[0], 0.0)
            np.testing.assert_allclose(path[-1], told[tool.MAIN]["whole"]["tip_moved_m"], atol=CLOSE)
            for row in tool.ROWS:
                with self.subTest(way=name, row=row):
                    one, angles = told[row], self.own[name][row]
                    self.assertAlmostEqual(one["turned_deg"], float(angles.sum()), delta=1e-3)
                    self.assertEqual(one["half_by_joint"], tool.half(angles))
                    far = one["farthest"]
                    self.assertAlmostEqual(far["turned_deg"], far["share"] * one["turned_deg"], delta=1e-3)
                    self.assertAlmostEqual(far["reach_m"], abs(far["tip_moved_m"][axis]), delta=CLOSE)
                    self.assertGreaterEqual(far["reach_m"], abs(one["whole"]["tip_moved_m"][axis]) - CLOSE)
                    self.assertTrue(0 <= one["whole"]["neighbours_crossing"] <= joints)
                    for found in (one["meets"], *one["ground"].values()):
                        if found is not None:
                            self.assertTrue(0.0 <= found["clear_to_share"] < found["share"] <= 1.0)
                            self.assertLessEqual(found["share"] - found["clear_to_share"], sweep.WITHIN + CLOSE)
                            self.assertAlmostEqual(found["turned_deg"], found["share"] * one["turned_deg"], delta=1e-3)
                    if one["meets"] is not None:
                        for first, second, crossing, cut in one["meets"]["parts"]:
                            self.assertGreaterEqual(second - first, sweep.APART)
                            self.assertGreater(crossing, 0)
                            self.assertGreater(cut, self.table["plan"]["graze_floor_m"])
                    if name != "down":
                        self.assertEqual(one["ground"], {"walked": None, "at_rest": None})
                    elif one["ground"]["walked"] is not None and one["ground"]["at_rest"] is not None:
                        # The lower ground is reached later.
                        self.assertLess(one["ground"]["walked"]["share"], one["ground"]["at_rest"]["share"])
            # The place written for the mean limits' farthest reach is the place on the path at that share.
            far = told[tool.MAIN]["farthest"]
            step = far["share"] * tool.STEPS
            if abs(step - round(step)) < 1e-9:
                np.testing.assert_allclose(path[round(step)], far["tip_moved_m"], atol=CLOSE)

    def test_one_angle_at_every_joint_agrees_with_the_limits(self) -> None:
        joints = self.table["tail"]["joints"]
        for name in tool.WAYS:
            told = self.table["ways"][name]
            equal, by_limits = told["equal"], told[tool.MAIN]["farthest"]
            with self.subTest(way=name):
                each = equal["farthest"]["each_joint_deg"]
                self.assertAlmostEqual(each, equal["farthest"]["turned_deg"] / joints, delta=1e-4)
                # No limit lies within a thousandth of a degree of the angle, so no count hangs on how the angle was rounded.
                for row in tool.ROWS:
                    self.assertGreater(float(np.abs(self.own[name][row] - each).min()), 1e-3)
                    self.assertEqual(equal["joints_with_less"][row], int((self.own[name][row] < each).sum()))
                same = equal["same_turn"]
                self.assertAlmostEqual(same["turned_deg"], by_limits["turned_deg"], delta=1e-3)
                self.assertAlmostEqual(same["each_joint_deg"], same["turned_deg"] / joints, delta=1e-4)
                self.assertAlmostEqual(same["from_the_tip_by_limits_m"], float(np.linalg.norm(np.asarray(same["tip_moved_m"]) - np.asarray(by_limits["tip_moved_m"]))), delta=CLOSE)

    def test_what_the_picture_tool_found_is_what_the_table_holds(self) -> None:
        drawn, ways = self.drawn, self.table["ways"]
        parts = self.table["tail"]["parts"]
        met = [way for way in ("right", "left") if ways[way][tool.MAIN]["meets"] is not None]
        # A tail at rest and one swung each way in each of two pictures, and one for each side on which the tail meets itself.
        tails = 6 + len(met)
        self.assertEqual((drawn["version"], drawn["faults"]), (self.table["version"], 0))
        self.assertEqual((drawn["tails"], drawn["parts"]), (tails, tails * parts))
        self.assertEqual(drawn["path_marks"], len(tool.WAYS) * (tool.STEPS + 1))
        self.assertEqual(drawn["dots"], len(tool.WAYS) + sum(1 for way in tool.WAYS if ways[way][tool.MAIN]["meets"] is not None))
        self.assertEqual(drawn["lines"], len(self.table["plan"]["ground_m"]))
        self.assertEqual(drawn["red_parts"], sum(len({part for pair in ways[way][tool.MAIN]["meets"]["parts"] for part in pair[:2]}) for way in met))
        for name in ("sides", "ups", "meets"):
            self.assertTrue((FOLDER / f"{name}.webp").is_file())
            self.assertIn(f"]({name}.webp)", self.page)

    def test_the_pages_tables_are_the_table(self) -> None:
        ways = self.table["ways"]
        for name in tool.WAYS:
            for row in tool.ROWS:
                one = ways[name][row]
                far = one["farthest"]
                cells = [f"{name.title()}, {SAID[row]}", f"{whole(one['turned_deg'])}°", str(one["half_by_joint"]), f"{far['reach_m']:.2f} m", f"{whole(far['turned_deg'])}°", f"{far['share']:.2f}"]
                found = [one["meets"]] if name in ("right", "left") else list(one["ground"].values())
                cells += ["none" if at is None else f"{whole(at['turned_deg'])}°" for at in found]
                with self.subTest(way=name, row=row):
                    self.assertIn("| " + " | ".join(cells) + " |", self.page)

    def test_what_the_page_says_is_what_the_table_holds(self) -> None:
        table, ways = self.table, self.table["ways"]
        mean = {name: ways[name][tool.MAIN] for name in tool.WAYS}
        far = {name: one["farthest"] for name, one in mean.items()}
        equal = {name: ways[name]["equal"] for name in tool.WAYS}
        whole_at = {name: one["whole"]["tip_moved_m"] for name, one in mean.items()}
        ground, above = table["plan"]["ground_m"], table["tail"]["rest_above_ground_m"]
        low = {row: [equal[name]["joints_with_less"][row] for name in tool.WAYS] for row in tool.ROWS}
        self.assertEqual(low["mean"][1], 0)
        reach = {name: sorted(ways[name][row]["farthest"]["reach_m"] for row in tool.ROWS) for name in ("right", "left")}
        said = [
            f"the tip swings {far['right']['reach_m']:.2f} m to the right and {far['left']['reach_m']:.2f} m to the left with the joints turned {whole(far['right']['turned_deg'])}° and {whole(far['left']['turned_deg'])}° in all",
            f"passes through its own hip at {whole(mean['right']['meets']['turned_deg'])}° and {whole(mean['left']['meets']['turned_deg'])}°, and swung down it reaches the ground at {whole(mean['down']['ground']['walked']['turned_deg'])}°",
            f"the tip reaches {far['right']['reach_m']:.2f} m to the right when the joints have turned {whole(far['right']['turned_deg'])}° in all, which is {far['right']['share']:.2f} of what they could, and {far['left']['reach_m']:.2f} m to the left at {whole(far['left']['turned_deg'])}°",
            f"the reach is between {reach['right'][0]:.2f} m and {reach['right'][-1]:.2f} m to the right and between {reach['left'][0]:.2f} m and {reach['left'][-1]:.2f} m to the left",
            f"with the joints turned {whole(mean['right']['meets']['turned_deg'])}° to the right and {whole(mean['left']['meets']['turned_deg'])}° to the left",
            f"when the joints have turned {whole(mean['down']['ground']['walked']['turned_deg'])}° in all with the hips as high as the published legs walked, and {whole(mean['down']['ground']['at_rest']['turned_deg'])}° with those legs straight",
            f"the tip ends {whole_at['right'][0]:.2f} m forward of where the scan has it and {whole_at['right'][2]:.2f} m to the right, beside the hip, and {whole_at['left'][0]:.2f} m forward and {-whole_at['left'][2]:.2f} m to the left",
            f"the part behind joint {mean['right']['meets']['parts'][0][1]} to the right and with the part behind joint {mean['left']['meets']['parts'][0][1]} to the left",
            f"they come at {mean['right']['meets']['share']:.3f} and {mean['left']['meets']['share']:.3f} of the limits",
            f"made by joint {mean['down']['half_by_joint']} going down and by joint {mean['up']['half_by_joint']} going up, where to the sides it is made by joint {mean['right']['half_by_joint']}",
            f"the tip rises only {far['up']['reach_m']:.2f} m where it goes {far['right']['reach_m']:.2f} m to the side",
            f"The ground lies {-ground['walked']:.2f} m below the scan's origin with the hips as the legs walked and {-ground['at_rest']:.2f} m below with the legs straight",
            f"is {above['walked']:.2f} m and {above['at_rest']:.2f} m above those two",
            f"at {equal['right']['farthest']['reach_m']:.2f} m to the right and {equal['left']['farthest']['reach_m']:.2f} m to the left with {equal['right']['farthest']['each_joint_deg']:.2f}° and {equal['left']['farthest']['each_joint_deg']:.2f}° at every joint",
            f"it is {equal['down']['farthest']['reach_m']:.2f} m and {equal['up']['farthest']['reach_m']:.2f} m, with {equal['down']['farthest']['each_joint_deg']:.2f}° and {equal['up']['farthest']['each_joint_deg']:.2f}° at every joint",
            f"By the mean limits {low['mean'][0]} joint to the right, none to the left, {low['mean'][2]} down and {low['mean'][3]} up cannot turn that far. By the least limits {low['least'][0]}, {low['least'][1]}, {low['least'][2]} and {low['least'][3]} cannot",
            (
                f"puts the tip {equal['right']['same_turn']['from_the_tip_by_limits_m']:.2f} m and {equal['left']['same_turn']['from_the_tip_by_limits_m']:.2f} m from where those limits put it to the sides, "
                f"and {equal['down']['same_turn']['from_the_tip_by_limits_m']:.2f} m and {equal['up']['same_turn']['from_the_tip_by_limits_m']:.2f} m from it down and up"
            ),
            f"At {table['tail']['neighbours_crossing']} of the {table['tail']['joints']} joints the two parts cross where the scan has them",
            f"they cross at {mean['right']['whole']['neighbours_crossing']} joints to the right, {mean['left']['whole']['neighbours_crossing']} to the left, {mean['down']['whole']['neighbours_crossing']} down and {mean['up']['whole']['neighbours_crossing']} up",
            f"The tail is {table['tail']['parts']} parts: the hip, and {table['tail']['joints']} vertebrae",
            f"bent each of the scanned tail's {table['tail']['joints']} joints alone",
            f"Each copy of the tail is {table['tail']['parts']} objects",
            f"{self.drawn['tails']} tails of {self.drawn['parts']} parts, {self.drawn['path_marks']} marks on the tips' paths, {self.drawn['dots']} dots and {self.drawn['lines']} ground lines",
            f"Blender {self.drawn['blender']} builds the pictures",
        ]
        for one in said:
            with self.subTest(said=one[:60]):
                self.assertIn(one, self.page)

    def test_what_the_page_says_does_not_happen_does_not(self) -> None:
        ways = self.table["ways"]
        # By the least limits nothing crosses to either side, and down and up nothing crosses by any limits.
        for name in ("right", "left"):
            self.assertIsNone(ways[name]["least"]["meets"])
        for name in ("down", "up"):
            for row in tool.ROWS:
                self.assertIsNone(ways[name][row]["meets"])
        self.assertIn("By the least limits nothing of the kind happens at any share. Down and up, no two parts that are not neighbours cross at any share of any limits tried.", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        ways = self.table["ways"]
        far = {name: ways[name][tool.MAIN]["farthest"] for name in tool.WAYS}
        met = {name: whole(ways[name][tool.MAIN]["meets"]["turned_deg"]) for name in ("right", "left")}
        down = whole(ways["down"][tool.MAIN]["ground"]["walked"]["turned_deg"])
        front = (ROOT / "README.md").read_text(encoding="utf-8")
        roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
        self.assertIn(
            f"the tip swings {far['right']['reach_m']:.2f} m to the right and {far['left']['reach_m']:.2f} m to the left, the joints then turned {whole(far['right']['turned_deg'])}° and {whole(far['left']['turned_deg'])}° in all. "
            f"Turned further the tail curls until it passes through its own hip, at {met['right']}° and {met['left']}°, and swung down it reaches the ground at {down}°",
            front,
        )
        self.assertIn("](docs/bones/v14/README.md) |", front)
        self.assertIn(
            f"To the sides the tip is farthest out, {far['right']['reach_m']:.2f} m and {far['left']['reach_m']:.2f} m, when the joints have turned {whole(far['right']['turned_deg'])}° and {whole(far['left']['turned_deg'])}° in all, "
            f"which is {far['right']['share']:.2f} of what the mean limits allow",
            roadmap,
        )
        self.assertIn(f"passes through its own hip at {met['right']}° and {met['left']}°, and by the least limits it never does", roadmap)
        self.assertIn(f"a corner of the tail lies below the ground at {down}° with the hips as the published legs walked", roadmap)
        for name in ("v7", "v8"):
            self.assertIn("[Bones V14](../v14/README.md), added on 29 December 2026", (ROOT / "docs" / "bones" / name / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
