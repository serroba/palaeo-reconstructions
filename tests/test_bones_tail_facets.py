"""The tool that says how far a tail's joints bend once the facets of their zygapophyses are looked at.

It is tried on a made-up tail of a hip and three vertebrae in a line. The
first joint has a pair of facets on both sides, the second on the left
alone and the third on neither. Where each stops has a closed form. No
scan is read, and the turns the range tool would have measured are made
up as numbers.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from math import asin, atan, degrees, hypot
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_tail_facets as tool
import test_bones_facets as made
from bones import bend, facets
from bones.table import tidy
from test_bones_facets import BACK, GAP, HIGH, LONG, LOW, OVER, PLACE, TILT, WIDE

# How far the bar of each vertebra reaches forward of its joint's centre. The second overlaps the bar in front of it
# by 0.425 of the gap, which is a pair with the least overlap as it is and none with the least set to a half.
FIRST, SECOND = 0.035, 0.012
NAMES = [way.name for way in bend.WAYS]
# Which tail a table is of, the tables it was made from by name, and how the bones were posed.
SOURCE = {"tail": {"doi": "made up"}, "joints": "folder/joints.json", "turns": "folder/turns.json", "posed": "every bone as made up"}
COUNT = bend.steps()
# The faces of a block whose two ends are diamonds, each with a corner up, down, right and left: two triangles towards
# the tip, two towards the hip, then the four sides. An end has one highest corner, so its marks are not left to chance.
FACES = np.array([[0, 1, 2], [0, 1, 3], [4, 5, 6], [4, 5, 7], [0, 2, 6], [0, 6, 4], [2, 1, 5], [2, 5, 6], [1, 3, 7], [1, 7, 5], [3, 0, 4], [3, 4, 7]])
TIPWARD, HIPWARD = np.array([0, 1]), np.array([2, 3])
# The joints lie a vertebra and a gap apart, down the tail.
APART = np.array([-(LONG + GAP), 0.0, 0.0])


def block(from_x: float, to_x: float, high: float = HIGH, wide: float = WIDE, middle: float = 0.0) -> np.ndarray:
    return np.array([[x, y + middle, z] for x in (from_x, to_x) for y, z in ((high, 0.0), (-high, 0.0), (0.0, wide), (0.0, -wide))])


def centrum(joint: int) -> np.ndarray:
    """The block behind a joint, numbered from nought. The hip is the block behind a joint before the first."""
    return block(-GAP / 2 - LONG, -GAP / 2) + joint * APART


def plate(side: int) -> np.ndarray:
    """The underside alone of the bar of a vertebra in front, so that its rearmost corner near a process is at one height."""
    bar = made.bar(BACK, BACK + 0.08, OVER, side)
    kept: np.ndarray = bar[np.isclose(bar[:, 1], OVER)]
    return kept


def tail() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The made-up tail as the file the tools hand over, and the table that tells of its joints."""
    own = {
        # Each block's eight corners come first, so that the faces of its ends find them.
        "hip": [centrum(-1), plate(-1), plate(1)],
        "vertebra_1": [centrum(0), *(made.bar(FIRST - 0.10, FIRST, LOW, side) for side in (-1, 1)), plate(-1) + APART],
        "vertebra_2": [centrum(1), made.bar(SECOND - 0.10, SECOND, LOW, -1) + APART],
        "vertebra_3": [centrum(2)],
        "chevron_1": [block(-0.37, -0.35, 0.06, 0.02, -0.14)],
    }
    holds = [["hip"], ["vertebra_1"], ["vertebra_2", "chevron_1"], ["vertebra_3"]]
    centres = np.array([k * APART for k in range(3)]) @ TILT.T + PLACE
    held: dict[str, np.ndarray] = {"centres": centres, "axes": np.stack([TILT] * 3), "allow": np.array(10.0), "holds": np.array(json.dumps(holds))}
    for name, parts in own.items():
        held[f"{name}.points"], held[f"{name}.faces"] = np.concatenate(parts) @ TILT.T + PLACE, FACES
    for k, link in enumerate(holds):
        held[f"{link[0]}.back"] = TIPWARD
        if k:
            held[f"{link[0]}.front"] = HIPWARD
    table = {"joints": [[*centre, GAP] for centre in centres.tolist()], "model": {"allow_deg": 10.0}, "source": {"tail": {"doi": "made up"}}}
    return held, table


def turned() -> dict[str, np.ndarray]:
    """The turns as the range tool would save them: no bone overlaps, but for two turns.

    Bent down with its chevron, the third joint overlaps from the fifth
    step. Turned right with the narrower gap, the first joint overlaps at
    the tenth step, and that turn was measured no farther.
    """
    alone, both = np.zeros((3, len(NAMES), 2, COUNT + 1)), np.zeros((3, len(NAMES), 2, COUNT + 1))
    both[2, NAMES.index("down"), :, 5:] = 0.01
    for kept in (alone, both):
        kept[0, NAMES.index("right"), 0, 10] = 0.02
        kept[0, NAMES.index("right"), 0, 11:] = np.nan
    return {"ways": np.array(NAMES), "gap_wider_by": np.array(bend.SPACINGS), "step_deg": np.array(bend.STEP), "alone": alone, "both": both}


def rims_stop(strain: float, wider: float, out: float = HIGH) -> float:
    """The angle at which the rims on the inside of a bend have closed by a share of the gap, with the gap wider by a share."""
    gap = GAP * (1 + wider)
    return degrees(2 * (atan(gap / 2 / out) - asin((1 - strain) * gap / (2 * hypot(gap / 2, out)))))


def by_facets(name: str, reach: float, back: float = BACK) -> list[float]:
    """Where the made-up facets stop each of a side's eight runs. The rims would stop every one of them later."""
    stops = []
    for wider, _, strain in bend.runs():
        stops.append(made.last_step(made.stops_at(name, strain, wider, reach, back)))
        if stops[-1] >= made.last_step(rims_stop(strain, wider)):
            raise AssertionError("the made-up facets must stop a bend before the rims do")
    return stops


def by_rims(out: float = HIGH) -> list[float]:
    return [made.last_step(rims_stop(strain, wider, out)) for wider, _, strain in bend.runs()]


def row(stops: list[float], by: str) -> list[float | int]:
    return [min(stops), float(np.mean(stops)), max(stops), *(len(stops) if stop == by else 0 for stop in facets.STOPS)]


class Files(unittest.TestCase):
    """A folder with the made-up tail's bones, its turns and its two tables."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        held, self.table = tail()
        self.shapes, self.sweeps = self.folder / "tail.npz", self.folder / "sweeps.npz"
        np.savez_compressed(self.shapes, **held)
        self.save(turned())
        self.pairs, self.bones = tool.read(self.shapes, self.table)

    def save(self, kept: dict[str, np.ndarray]) -> None:
        np.savez_compressed(self.sweeps, **kept)

    def turns(self) -> list[tool.Turns]:
        return tool.measured(self.sweeps, self.pairs)


class MeasuredTest(Files):
    def test_every_joint_has_each_way_with_each_gap_alone_and_with_its_chevrons(self) -> None:
        turns = self.turns()
        self.assertEqual(len(turns), 3)
        for one in turns:
            self.assertEqual(list(one), NAMES)
            for kept in one.values():
                self.assertEqual(list(kept), list(bend.SPACINGS))
        down = turns[2]["down"][bend.SPACINGS[0]]
        np.testing.assert_array_equal(down[0].overlap, np.zeros(COUNT + 1))
        np.testing.assert_array_equal(down[1].overlap, [0.0] * 5 + [0.01] * (COUNT - 4))

    def test_a_turn_measured_no_farther_is_read_as_far_as_it_went(self) -> None:
        turns = self.turns()
        for one in turns[0]["right"][bend.SPACINGS[0]]:
            np.testing.assert_array_equal(one.overlap, [0.0] * 10 + [0.02])
            # The rims are worked out for every step all the same.
            self.assertEqual(len(one.squeeze), COUNT + 1)
        self.assertEqual(len(turns[0]["right"][bend.SPACINGS[1]][0].overlap), COUNT + 1)

    def test_the_rims_are_worked_out_again_with_each_gap(self) -> None:
        turns = self.turns()
        for j, pair in enumerate(self.pairs):
            for way in bend.WAYS:
                for wider in bend.SPACINGS:
                    squeeze, stretch = bend.strained(pair, way, wider, COUNT)
                    for one in turns[j][way.name][wider]:
                        np.testing.assert_array_equal(one.squeeze, squeeze)
                        np.testing.assert_array_equal(one.stretch, stretch)
        # Over the first ten degrees, rims farther apart at rest have closed by a smaller share at each angle.
        narrow, wide = (turns[1]["down"][wider][0].squeeze[1:21] for wider in bend.SPACINGS)
        self.assertTrue(np.all(wide < narrow))

    def test_turns_that_are_not_these_joints_turned_these_ways_are_refused(self) -> None:
        kept = turned()
        wrong = [
            {**kept, "ways": np.array(NAMES[::-1])},
            {**kept, "gap_wider_by": np.array(bend.SPACINGS[::-1])},
            {**kept, "step_deg": np.array(1.0)},
            {**kept, "alone": kept["alone"][:2]},
            {**kept, "both": kept["both"][..., :-1]},
        ]
        for one in wrong:
            self.save(one)
            with self.assertRaisesRegex(SystemExit, "does not hold these joints turned these ways"):
                self.turns()

    def test_a_turn_with_a_step_missing_is_refused(self) -> None:
        for name, at in (("alone", 0), ("both", 7)):
            kept = turned()
            kept[name][1, 3, 1, at] = np.nan
            self.save(kept)
            with self.subTest(kept=name, step=at), self.assertRaisesRegex(SystemExit, "a step missing before its last"):
                self.turns()


class BeforeTest(Files):
    def test_the_range_studys_rows_are_made_again_a_row_to_a_joint(self) -> None:
        was = tool.before(self.turns())
        self.assertEqual(list(was), list(bend.KINDS))
        for kind in bend.KINDS:
            self.assertEqual(list(was[kind]), NAMES)
            for name in NAMES:
                self.assertEqual(len(was[kind][name]), 3)
        # No bone overlaps and the three joints are alike, so the rims stop every bend at the same angles.
        rims = by_rims()
        for j in range(3):
            self.assertEqual(was["reach"]["up"][j], [min(rims), float(np.mean(rims)), max(rims), 0, 8, 0, 0])
        self.assertLess(min(rims), max(rims))
        sideways = by_rims(WIDE)
        self.assertEqual(was["reach"]["left"][1], [min(sideways), float(np.mean(sideways)), max(sideways), 0, 8, 0, 0])

    def test_the_turn_with_the_chevrons_is_the_second_of_each_pair(self) -> None:
        was = tool.before(self.turns())
        self.assertEqual(was["with_chevrons"]["down"][2], [2.0, 2.0, 2.0, 8, 0, 0, 0])
        self.assertEqual(was["reach"]["down"][2][3:], [0, 8, 0, 0])
        self.assertEqual(was["bones_alone"]["down"][2], [45.0, 45.0, 45.0, 4])

    def test_a_turn_measured_no_farther_stops_where_its_overlap_did(self) -> None:
        was = tool.before(self.turns())
        sideways = by_rims(WIDE)
        self.assertGreater(min(sideways), 4.5)
        # The four runs with the narrower gap stop at the ninth step, and the four with the wider where the rims do.
        wider = sideways[4:]
        self.assertEqual(was["reach"]["right"][0], [4.5, float(np.mean([4.5] * 4 + wider)), max(wider), 4, 4, 0, 0])
        self.assertEqual(was["reach"]["right"][1][3:], [0, 8, 0, 0])


class StudyTest(Files):
    def setUp(self) -> None:
        super().setUp()
        self.measured = self.turns()
        self.was = tool.before(self.measured)

    def test_the_marks_of_each_side_are_given_where_they_were_found(self) -> None:
        rest = tool.study(self.pairs, self.bones, self.measured, self.was)["rest"]
        self.assertEqual([[side is not None for side in joint] for joint in rest], [[True, True], [True, False], [False, False]])
        for j, (joint, reach) in enumerate(zip(rest[:2], (FIRST, SECOND), strict=True)):
            for row_, side in zip(joint, (-1, 1), strict=True):
                if row_ is None:
                    continue
                self.assertAlmostEqual(row_[0], reach - BACK)
                tip, rear = ((np.array(mark) - PLACE) @ TILT - j * APART for mark in (row_[2:5], row_[5:8]))
                self.assertAlmostEqual(float(tip[0]), reach)
                self.assertAlmostEqual(float(rear[0]), BACK)
                self.assertGreater(side * float(tip[2]), 0)
                self.assertGreater(side * float(rear[2]), 0)
        # Four rows of four corners reach forward of the first joint, and two of the second.
        self.assertEqual([rest[0][0][1], rest[1][0][1]], [16, 8])

    def test_each_joint_stops_where_its_closed_form_puts_it(self) -> None:
        made_ = tool.study(self.pairs, self.bones, self.measured, self.was)
        for name in facets.BENDS:
            with self.subTest(bend=name):
                first, second, rims = by_facets(name, FIRST), by_facets(name, SECOND), by_rims()
                self.assertEqual(made_["reach"][name], [row(first + first, "facets"), row(second, "facets"), row(rims, "squeezed")])
                self.assertEqual(made_["by_side"][name], [[float(np.mean(first))] * 2, [float(np.mean(second)), None], [None, None]])
                self.assertIsNone(made_["facets_alone"][name][2])
                self.assertEqual(made_["facets_alone"][name][0][3], 0)
                # Less overlap at rest is passed sooner.
                self.assertLess(max(second), min(first))
        self.assertEqual(made_["with_chevrons"]["down"][2], [2.0, 2.0, 2.0, 8, 0, 0, 0, 0])
        self.assertEqual(made_["with_chevrons"]["up"], made_["reach"]["up"])

    def test_what_the_joints_come_to_is_set_beside_the_range_studys(self) -> None:
        series = tool.study(self.pairs, self.bones, self.measured, self.was)["series"]
        self.assertEqual((series["joints"], series["sides_found"], series["none_found_at"], series["one_found_at"], series["runs"]), (3, [1, 1, 1], [3], [2], 32))
        rims = float(np.mean(by_rims()))
        for name in facets.BENDS:
            now = float(np.mean(by_facets(name, FIRST))) + float(np.mean(by_facets(name, SECOND))) + rims
            self.assertAlmostEqual(series["reach_summed"][name][1], now)
            self.assertAlmostEqual(series["reach_summed_before"][name][1], 3 * rims)
            self.assertEqual(series["fewer_degrees"][name], 2)
        self.assertAlmostEqual(series["with_chevrons_summed_before"]["down"][1], 2 * rims + 2.0)
        # The least and the greatest overlap at rest are shares of the gap of the joint each is at.
        self.assertAlmostEqual(series["least_overlap_at_rest"][0], (SECOND - BACK) / GAP)
        self.assertEqual(series["least_overlap_at_rest"][1], 2)
        self.assertAlmostEqual(series["greatest_overlap_at_rest"][0], (FIRST - BACK) / GAP)
        self.assertEqual(series["greatest_overlap_at_rest"][1], 1)

    def test_the_two_shares_the_marks_are_found_with_can_be_set(self) -> None:
        nearer = tool.study(self.pairs, self.bones, self.measured, self.was, near=0.25)
        # With less taken for near, the mark in front of the first joint is a centimetre farther forward.
        self.assertAlmostEqual(nearer["rest"][0][0][0], FIRST - (BACK + 0.01))
        self.assertAlmostEqual(nearer["rest"][1][0][0], SECOND - BACK)
        self.assertEqual(nearer["reach"]["down"][0], row(by_facets("down", FIRST, BACK + 0.01) * 2, "facets"))
        stricter = tool.study(self.pairs, self.bones, self.measured, self.was, least=0.5)
        self.assertEqual(stricter["series"]["sides_found"], [1, 0, 2])
        self.assertEqual(stricter["reach"]["down"][1], row(by_rims(), "squeezed"))

    def test_the_answer_is_tried_with_each_share_lower_and_higher(self) -> None:
        tried = tool.steadiness(self.pairs, self.bones, self.measured, self.was)
        self.assertEqual({setting: list(values) for setting, values in tried.items()}, {"near": ["0.25", "1"], "least": ["0.125", "0.5"]})
        rims = float(np.mean(by_rims()))
        first, second = (float(np.mean(by_facets("down", reach))) for reach in (FIRST, SECOND))
        nearer = float(np.mean(by_facets("down", FIRST, BACK + 0.01)))
        wanted = {("near", "0.25"): ([1, 1, 1], nearer + second + rims), ("near", "1"): ([1, 1, 1], first + second + rims), ("least", "0.125"): ([1, 1, 1], first + second + rims), ("least", "0.5"): ([1, 0, 2], first + 2 * rims)}
        for (setting, value), (sides, down) in wanted.items():
            with self.subTest(setting=setting, value=value):
                self.assertEqual(tried[setting][value]["sides_found"], sides)
                self.assertEqual(list(tried[setting][value]["reach_summed"]), list(facets.BENDS))
                self.assertAlmostEqual(tried[setting][value]["reach_summed"]["down"], down)
        self.assertNotAlmostEqual(nearer, first)

    def test_the_table_says_what_it_was_made_with(self) -> None:
        table = tool.whole(self.pairs, self.bones, self.measured, self.was, SOURCE)
        self.assertEqual(list(table), ["about", "version", "source", "rule", "bends", "rest", "reach", "facets_alone", "with_chevrons", "by_side", "series", "steadiness"])
        self.assertEqual(table["version"], "bones-v8")
        self.assertEqual(table["source"], {"tail": {"doi": "made up"}, "joints": "folder/joints.json", "turns": "folder/turns.json"})
        # What it was made from is told with the tables' own names and with how the bones were posed, and nothing is left to be filled in.
        about = table["about"]
        self.assertEqual(about["from"], "the joints of folder/joints.json and the turns folder/turns.json was made from, with every bone as made up")
        self.assertTrue(about["runs"].startswith("eight to a side found, as in folder/turns.json, with a run's share"))
        self.assertEqual(about["before"], "the same joints in folder/turns.json, with the facets not looked at")
        self.assertEqual(list(about), list(tool.ABOUT))
        self.assertFalse([key for key, says in about.items() if "{" in says or "}" in says])
        self.assertEqual({key for key, says in tool.ABOUT.items() if "{" in says}, {"from", "runs", "before"})
        rule = table["rule"]
        self.assertEqual((rule["step_deg"], rule["cap_deg"], rule["runs_a_side"], rule["near"], rule["least"]), (0.5, 45.0, 8, 0.5, 0.25))
        self.assertEqual((rule["gap_wider_by"], rule["overlap_may_grow_by"], rule["rims_and_facets_may_move_by"]), ([-0.1, 0.1], [0.0025, 0.005], [0.45, 0.55]))
        self.assertEqual((rule["sides"], rule["stops"]), (["left", "right"], ["overlap", "squeezed", "stretched", "facets", "nothing"]))
        self.assertEqual(rule["looked_at_in_order"], {"down": ["overlap", "facets", "squeezed", "stretched"], "up": ["overlap", "squeezed", "stretched", "facets"]})
        self.assertEqual(table["bends"], [["down", "down", 1, "the tip drops"], ["up", "down", -1, "the tip lifts"]])
        # Every number is written to four figures.
        plain = tool.study(self.pairs, self.bones, self.measured, self.was)
        self.assertEqual(table["reach"], tidy(plain["reach"]))
        self.assertEqual(table["rest"], tidy(plain["rest"]))
        self.assertNotEqual(table["rest"], plain["rest"])


class MainTest(Files):
    def setUp(self) -> None:
        super().setUp()
        self.joints, self.range, self.out = self.folder / "tail.json", self.folder / "range.json", self.folder / "v8" / "facets.json"
        self.joints.write_text(json.dumps(self.table), encoding="utf-8")
        self.rows = tidy(tool.before(self.turns()))
        self.range.write_text(json.dumps(self.rows), encoding="utf-8")

    def run_tool(self, *more: str) -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            tool.main(["--shapes", str(self.shapes), "--sweeps", str(self.sweeps), "--joints", str(self.joints), "--range", str(self.range), "--out", str(self.out), *more])
        return said.getvalue()

    def test_the_table_is_written_and_read_back_the_same(self) -> None:
        said = self.run_tool()
        self.assertIn("3 joints · a pair of marks on both sides of 1, on one side of 1 and on neither of 1", said)
        self.assertIn("wrote facets.json", said)
        table = json.loads(self.out.read_text(encoding="utf-8"))
        # Tables that lie outside the repository are told of by their names alone, and bones that no table says were moved as the scan has them.
        source = {"tail": {"doi": "made up"}, "joints": "tail.json", "turns": "range.json", "posed": tool.AS_SCANNED}
        self.assertEqual(table, tool.whole(self.pairs, self.bones, self.turns(), tool.before(self.turns()), source))
        self.assertTrue(table["about"]["from"].endswith("with every bone where the scan has it"))
        written = self.out.read_bytes()
        self.assertIn("agrees with facets.json", self.run_tool("--verify"))
        self.assertEqual(self.out.read_bytes(), written)

    def test_a_tail_whose_table_says_it_was_posed_is_told_of_as_posed(self) -> None:
        self.run_tool()
        plain = json.loads(self.out.read_text(encoding="utf-8"))
        self.joints.write_text(json.dumps({**self.table, "pose": {"share": 0.5, "says": "every bone moved half of the way"}}), encoding="utf-8")
        self.run_tool()
        posed = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(posed["about"]["from"], "the joints of tail.json and the turns range.json was made from, with every bone moved half of the way")
        # Nothing else is changed by being told so.
        self.assertEqual({key: value for key, value in posed.items() if key != "about"}, {key: value for key, value in plain.items() if key != "about"})
        self.assertEqual({key: says for key, says in posed["about"].items() if key != "from"}, {key: says for key, says in plain["about"].items() if key != "from"})

    def test_the_sums_said_are_the_tables(self) -> None:
        said = self.run_tool()
        series = json.loads(self.out.read_text(encoding="utf-8"))["series"]
        down, up = (series["reach_summed"][name][1] for name in facets.BENDS)
        was_down, was_up = (series["reach_summed_before"][name][1] for name in facets.BENDS)
        self.assertIn(f"{down:.0f}° down and not {was_down:.0f}°, {up:.0f}° up and not {was_up:.0f}°", said)
        self.assertLess(down, was_down)

    def test_a_saved_table_that_differs_fails_the_check(self) -> None:
        self.run_tool()
        table = json.loads(self.out.read_text(encoding="utf-8"))
        table["reach"]["up"][1][1] += 0.5
        self.out.write_text(json.dumps(table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "differs from the saved table at"):
            self.run_tool("--verify")

    def test_turns_that_the_range_table_was_not_made_from_are_refused(self) -> None:
        self.rows["reach"]["left"][2][1] += 0.5
        self.range.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "the turns in sweeps.npz are not the ones range.json was made from"):
            self.run_tool()
        self.assertFalse(self.out.exists())

    def test_bones_that_are_not_the_tables_joints_are_refused(self) -> None:
        self.table["joints"][1][0] += 0.01
        self.joints.write_text(json.dumps(self.table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "bones tail facets: the joints in tail.npz are not the ones the table holds"):
            self.run_tool()


if __name__ == "__main__":
    unittest.main()
