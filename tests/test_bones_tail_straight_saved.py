"""The saved tables of the scanned tail set straight by a rule and bent again, and what the page says of them.

No scan is read and nothing is bent: the tables are held to themselves,
to each other, to the joints, range and facets studies they follow, and
to the page that tells of them.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bones import bend, facets, straight
from test_bones_tail_straight import WEDGE

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v9"


def read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return found


MAIN = read("docs/bones/v9/straight.json")
POSED = {name: read(f"docs/bones/v9/{name}.json") for name in straight.SHARES}
RANGES = {"as_it_lies": read("docs/bones/v7/range.json"), **{name: read(f"docs/bones/v9/{name}-range.json") for name in straight.SHARES}}
FACETS = {"as_it_lies": read("docs/bones/v8/facets.json"), **{name: read(f"docs/bones/v9/{name}-facets.json") for name in straight.SHARES}}
JOINTS = read("docs/bones/v6/tail.json")
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
SERIES = MAIN["series"]
BY = MAIN["posed"]["area"]
NAMES = ("as_it_lies", "half", "whole")
SIDEWAYS, UP_DOWN = ("right", "left"), ("down", "up")
# How far four significant figures of each of many rows can put a sum or a median out.
WITHIN = 0.002
# The works the page names, each as the page names it, and the number it is linked by.
WORKS = {
    "Stevens (2013)": ["10.1371/journal.pone.0078572"],
    "Jones, Brocklehurst and Pierce (2021)": ["10.1093/iob/obab026"],
    "Jones, Angielczyk and Pierce (2024)": ["10.1098/rspb.2024.0820"],
    "Díez Díaz and others (2025)": ["10.1098/rsos.250851"],
    "Lowes and others (2026)": ["10.1111/joa.70179"],
    # The paper, and the scan deposited with it.
    "van Bijlert, van Soest and Schulp (2021)": ["10.1098/rsos.201441", "10.6084/m9.figshare.14387081.v1"],
}
# The two sentences the page says twice: once in its result and once where the figure is come to.
TWICE = ("A vertebra's own two ends are ", "it is the front ends that lean: by ")


def tenth(value: float) -> str:
    """An angle as the page writes one: to a tenth of a degree, a half going up."""
    return f"{math.floor(10 * value + 0.5) / 10:.1f}°"


def whole(value: float) -> str:
    """An angle as the page writes a sum: to a whole degree, a half going up."""
    return f"{math.floor(value + 0.5):.0f}°"


def cm(value: float) -> str:
    """A length as the page writes one: metres as centimetres to a tenth, a half going up."""
    return f"{math.floor(1000 * value + 0.5) / 10:.1f} cm"


def metres(value: float) -> str:
    return f"{math.floor(10 * value + 0.5) / 10:.1f} m"


def middle(values: list[float]) -> list[float | int]:
    return [statistics.median(values), max(values), values.index(max(values)) + 1]


def summed(name: str) -> dict[str, list[float]]:
    """The least, the mean and the greatest sum along the tail from one pose: to the sides by the range rule, down and up with the facets."""
    return {**{way: RANGES[name]["series"]["reach_summed"][way] for way in SIDEWAYS}, **{way: FACETS[name]["series"]["reach_summed"][way] for way in UP_DOWN}}


class MainTableTest(unittest.TestCase):
    def test_it_is_made_from_the_joints_study(self) -> None:
        self.assertEqual(MAIN["version"], "bones-v9")
        self.assertEqual(MAIN["source"], {"tail": JOINTS["source"]["tail"], "joints": "docs/bones/v6/tail.json"})
        self.assertEqual(MAIN["rule"], {"measures": ["area", "edge"], "posed_by": "area", "shares": dict(straight.SHARES), "near": facets.NEAR, "least": facets.LEAST})
        self.assertEqual(straight.SHARES, {"half": 0.5, "whole": 1.0})
        self.assertEqual((SERIES["vertebrae"], SERIES["joints"]), (41, 41))
        self.assertEqual({key for key in MAIN["about"] if key.endswith("_row")}, {"hip_end_row", "ends_row", "moves_row"})

    def test_every_vertebra_and_every_joint_has_its_row(self) -> None:
        self.assertEqual(len(MAIN["hip_end"]), 1)
        self.assertEqual([len(row) for row in MAIN["ends"]], [8] * 41)
        self.assertEqual(list(MAIN["moves"]), ["area", "edge"])
        for rows in MAIN["moves"].values():
            self.assertEqual([len(row) for row in rows], [3] * 41)
            for swing, turn, step in rows:
                self.assertTrue(0 <= swing <= 90 and 0 <= turn <= 90 and 0 <= step < 0.05, (swing, turn, step))
        for row in MAIN["ends"]:
            self.assertTrue(all(0 <= value <= 30 for value in row[:4]), row)

    def test_how_far_a_joints_ends_are_from_parallel_is_what_the_joints_study_measured(self) -> None:
        # The joints study found each end's direction with its own code. This found it again from the patches that study saved.
        for mine, theirs in zip(MAIN["moves"]["area"], JOINTS["joints"], strict=True):
            self.assertAlmostEqual(mine[1], theirs[5], delta=WITHIN * max(1.0, theirs[5]))
        self.assertEqual(SERIES["turn"]["area"][1:], JOINTS["series"]["most_wedged"])

    def test_how_far_the_middle_goes_is_a_chord_of_the_round_it_swings_on(self) -> None:
        for measure, rows in MAIN["moves"].items():
            for (swing, _, step), joint in zip(rows, JOINTS["joints"], strict=True):
                with self.subTest(measure=measure):
                    self.assertAlmostEqual(step, 2 * joint[3] * math.sin(math.radians(swing) / 2), delta=2e-5)

    def test_a_vertebras_own_ends_are_from_parallel_by_what_they_close_below_and_to_the_side(self) -> None:
        for own, _, below, right in (row[2:6] for row in MAIN["ends"]):
            # For angles this small the two closings are the two parts of the one angle.
            self.assertAlmostEqual(math.hypot(below, right), own, delta=0.3)

    def test_a_vertebras_closing_below_is_its_two_ends_leans_together(self) -> None:
        for row in MAIN["ends"]:
            self.assertAlmostEqual(row[6] + row[7], row[4], delta=3 * WITHIN * max(1.0, abs(row[6]), abs(row[7])))
        front, back = SERIES["front_ends_lean"], SERIES["back_ends_lean"]
        self.assertAlmostEqual(front[0], sum(row[6] for row in MAIN["ends"]), delta=41 * WITHIN)
        self.assertAlmostEqual(back[0], sum(row[7] for row in MAIN["ends"]), delta=41 * WITHIN)
        self.assertEqual((front[1], back[1]), (sum(row[6] > 0 for row in MAIN["ends"]), sum(row[7] > 0 for row in MAIN["ends"])))
        self.assertAlmostEqual(front[0] + back[0], SERIES["close_below_summed"], delta=0.1)
        # The closing is the front ends': the back ends lean as often one way as the other and sum to next to nothing.
        self.assertGreater(front[1], 30)
        self.assertLess(abs(back[0]), 0.02 * front[0])
        self.assertLess(abs(2 * back[1] - 41), 8)

    def test_the_summary_is_what_the_arithmetic_makes_of_the_rows(self) -> None:
        ends, moves = MAIN["ends"], MAIN["moves"]
        for key, column in (("measures_differ_front", 0), ("measures_differ_back", 1)):
            found = middle([row[column] for row in ends])
            self.assertAlmostEqual(SERIES[key][0], found[0], delta=WITHIN)
            self.assertEqual(SERIES[key][1:], found[1:])
        for measure, column in (("area", 2), ("edge", 3)):
            found = middle([row[column] for row in ends])
            self.assertAlmostEqual(SERIES["own_ends_from_parallel"][measure][0], found[0], delta=WITHIN)
            self.assertEqual(SERIES["own_ends_from_parallel"][measure][1:], found[1:])
        below = [row[4] for row in ends]
        self.assertEqual((SERIES["close_below"], SERIES["close_above"]), (sum(value > 0 for value in below), sum(value < 0 for value in below)))
        self.assertEqual(SERIES["close_below"] + SERIES["close_above"], 41)
        self.assertAlmostEqual(SERIES["close_below_summed"], sum(below), delta=41 * WITHIN)
        self.assertAlmostEqual(SERIES["close_right_summed"], sum(row[5] for row in ends), delta=41 * WITHIN)
        for key, column in (("swing", 0), ("turn", 1), ("step", 2)):
            for measure in ("area", "edge"):
                found = middle([row[column] for row in moves[measure]])
                self.assertAlmostEqual(SERIES[key][measure][0], found[0], delta=WITHIN * max(1.0, found[0]))
                self.assertEqual(SERIES[key][measure][1:], found[1:])
        for measure in ("area", "edge"):
            self.assertAlmostEqual(SERIES["turn_summed"][measure], sum(row[1] for row in moves[measure]), delta=41 * WITHIN)
        apart = middle([abs(mine[1] - theirs[1]) for mine, theirs in zip(moves["area"], moves["edge"], strict=True)])
        self.assertAlmostEqual(SERIES["turn_measures_differ"][0], apart[0], delta=0.02)
        # Each of the two is itself rounded to four figures.
        self.assertAlmostEqual(SERIES["turn_measures_differ"][1], apart[1], delta=0.02)
        self.assertEqual(SERIES["turn_measures_differ"][2], apart[2])

    def test_as_it_lies_the_tail_is_the_one_the_studies_before_measured(self) -> None:
        lies = BY["as_it_lies"]
        self.assertEqual(lies, MAIN["posed"]["edge"]["as_it_lies"])
        self.assertEqual((lies["tip_moves"], lies["last_vertebra_turned"], lies["most_turned"]), (0.0, 0.0, [0.0, 1]))
        np.testing.assert_allclose(lies["tip"], JOINTS["vertebrae"][-1][4:7], atol=1e-4)
        bends = [row[7:9] for row in JOINTS["joints"][1:]]
        for key, column in (("bent_down", 0), ("bent_right", 1)):
            self.assertAlmostEqual(lies[key][0], sum(row[column] for row in bends), delta=41 * WITHIN)
            self.assertAlmostEqual(lies[key][1], sum(abs(row[column]) for row in bends), delta=41 * WITHIN)
        self.assertEqual(lies["closest_ends"], JOINTS["series"]["closest_ends"])
        # The facets study's rule finds the pairs of marks it found.
        self.assertEqual(lies["sides_found"], FACETS["as_it_lies"]["series"]["sides_found"])
        self.assertEqual(lies["none_found_at"], FACETS["as_it_lies"]["series"]["none_found_at"])

    def test_the_farther_the_rule_is_followed_the_farther_the_tail_goes(self) -> None:
        for measure, poses in MAIN["posed"].items():
            with self.subTest(measure=measure):
                self.assertEqual(list(poses), list(NAMES))
                for key in ("tip_moves", "last_vertebra_turned"):
                    self.assertLess(poses["as_it_lies"][key], poses["half"][key])
                    self.assertLess(poses["half"][key], poses["whole"][key])
                for key in ("bent_down", "bent_right"):
                    for column in (0, 1):
                        self.assertLess(abs(poses["as_it_lies"][key][column]), abs(poses["half"][key][column]))
                        self.assertLess(abs(poses["half"][key][column]), abs(poses["whole"][key][column]))
                    for pose in poses.values():
                        self.assertLessEqual(abs(pose[key][0]), pose[key][1] + WITHIN)
                # Down, and to the animal's left.
                self.assertGreater(poses["whole"]["bent_down"][0], 150.0)
                self.assertLess(poses["whole"]["bent_right"][0], 0.0)
                for pose in poses.values():
                    both, one, none = pose["sides_found"]
                    self.assertEqual(both + one + none, 41)
                    self.assertEqual(len(pose["none_found_at"]), none)
                    self.assertGreater(pose["closest_ends"][0], 0.0)
                self.assertGreater(poses["whole"]["tip_moves"], 5.0)
                self.assertGreater(poses["whole"]["last_vertebra_turned"], 150.0)

    def test_the_tail_bends_down_by_about_what_its_vertebrae_close_below(self) -> None:
        # Ends set parallel at every joint leave the tail bent by what each vertebra's own two ends are from parallel.
        self.assertAlmostEqual(BY["whole"]["bent_down"][0], SERIES["close_below_summed"], delta=12.0)
        self.assertAlmostEqual(BY["whole"]["bent_right"][0], SERIES["close_right_summed"], delta=12.0)
        self.assertGreater(SERIES["close_below"], 4 * SERIES["close_above"])


class PosedTableTest(unittest.TestCase):
    def test_each_says_how_it_was_posed_and_comes_to_what_the_main_table_says(self) -> None:
        for name, share in straight.SHARES.items():
            table = POSED[name]
            with self.subTest(pose=name):
                self.assertEqual(list(table), ["about", "version", "source", "pose", "joints", "axes", "placed", "series", "model"])
                self.assertEqual(table["version"], "bones-v9")
                self.assertEqual(table["source"], {**MAIN["source"], "posed_by": "docs/bones/v9/straight.json"})
                self.assertEqual((table["pose"]["share"], table["pose"]["by"]), (share, "area"))
                self.assertIn("half of the way" if name == "half" else "all of the way", table["pose"]["says"])
                self.assertEqual(table["series"], BY[name])
                self.assertEqual(table["model"], JOINTS["model"])
                self.assertEqual([len(row) for row in table["joints"]], [9] * 41)
                self.assertEqual([len(row) for row in table["axes"]], [6] * 41)
                self.assertEqual([len(row) for row in table["placed"]], [2] * 41)
                self.assertEqual(table["joints"][0][7:], [None, None])

    def test_the_gaps_are_kept_and_the_ends_are_as_far_from_parallel_as_the_share_leaves_them(self) -> None:
        for name, share in straight.SHARES.items():
            for mine, theirs in zip(POSED[name]["joints"], JOINTS["joints"], strict=True):
                with self.subTest(pose=name):
                    self.assertAlmostEqual(mine[3], theirs[3], delta=WITHIN * theirs[3])
                    self.assertAlmostEqual(mine[5], (1 - share) * theirs[5], delta=WITHIN * max(1.0, theirs[5]))
        # Two ends set parallel are written as parallel.
        self.assertEqual({row[5] for row in POSED["whole"]["joints"]}, {0.0})

    def test_a_joints_axes_are_square_and_of_one_length(self) -> None:
        for table in POSED.values():
            for row in table["axes"]:
                fore, up = np.array(row[:3]), np.array(row[3:])
                self.assertAlmostEqual(float(np.linalg.norm(fore)), 1.0, delta=1e-3)
                self.assertAlmostEqual(float(np.linalg.norm(up)), 1.0, delta=1e-3)
                self.assertAlmostEqual(float(fore @ up), 0.0, delta=1e-3)

    def test_what_a_posed_tail_comes_to_is_what_its_rows_hold(self) -> None:
        for name, table in POSED.items():
            with self.subTest(pose=name):
                comes, turned = table["series"], [row[0] for row in table["placed"]]
                self.assertEqual(comes["last_vertebra_turned"], turned[-1])
                self.assertEqual(comes["most_turned"], [max(turned), turned.index(max(turned)) + 1])
                bends = [row[7:9] for row in table["joints"][1:]]
                for key, column in (("bent_down", 0), ("bent_right", 1)):
                    self.assertAlmostEqual(comes[key][0], sum(row[column] for row in bends), delta=41 * WITHIN)
                    self.assertAlmostEqual(comes[key][1], sum(abs(row[column]) for row in bends), delta=41 * WITHIN)
                close = [row[4] for row in table["joints"]]
                self.assertEqual(comes["closest_ends"], [min(close), close.index(min(close)) + 1])
                # A vertebra turned about a joint behind the hip goes no farther than a round of that turn would carry it.
                self.assertTrue(all(far > 0 for _, far in table["placed"]))
        # Half of the way, every vertebra is turned about half as far.
        for half, all_ in zip(POSED["half"]["placed"], POSED["whole"]["placed"], strict=True):
            self.assertAlmostEqual(half[0], all_[0] / 2, delta=0.06 * max(1.0, all_[0]))


class BentTableTest(unittest.TestCase):
    def test_each_is_made_by_the_tools_of_the_studies_before_from_the_posed_tail(self) -> None:
        for name in straight.SHARES:
            told, bent, posed = RANGES[name], FACETS[name], POSED[name]
            with self.subTest(pose=name):
                self.assertEqual((told["version"], bent["version"]), ("bones-v7", "bones-v8"))
                self.assertEqual(told["source"], {"tail": JOINTS["source"]["tail"], "found_by": f"docs/bones/v9/{name}.json"})
                self.assertEqual(bent["source"], {"tail": JOINTS["source"]["tail"], "joints": f"docs/bones/v9/{name}.json", "turns": f"docs/bones/v9/{name}-range.json"})
                self.assertEqual(told["about"]["from"], f"the joints of docs/bones/v9/{name}.json, with {posed['pose']['says']}")
                self.assertEqual(bent["about"]["from"], f"the joints of docs/bones/v9/{name}.json and the turns docs/bones/v9/{name}-range.json was made from, with {posed['pose']['says']}")
                self.assertIn(f"as in docs/bones/v9/{name}-range.json", bent["about"]["runs"])
                self.assertEqual(bent["about"]["before"], f"the same joints in docs/bones/v9/{name}-range.json, with the facets not looked at")
                # The rule is the one the scan was bent by, and nothing of it is changed for a posed tail.
                self.assertEqual(told["rule"], RANGES["as_it_lies"]["rule"])
                self.assertEqual(bent["rule"], FACETS["as_it_lies"]["rule"])
                self.assertEqual(told["ways"], RANGES["as_it_lies"]["ways"])
                self.assertEqual(list(told), list(RANGES["as_it_lies"]))
                self.assertEqual(list(bent), list(FACETS["as_it_lies"]))
                self.assertEqual({key: says for key, says in told["about"].items() if key != "from"}, {key: says for key, says in RANGES["as_it_lies"]["about"].items() if key != "from"})
                self.assertEqual((told["series"]["joints"], bent["series"]["joints"]), (41, 41))

    def test_the_tables_of_the_scan_as_it_lies_still_say_that_no_bone_was_moved(self) -> None:
        self.assertEqual(RANGES["as_it_lies"]["about"]["from"], "the joints of docs/bones/v6/tail.json, with every bone where the scan has it: no bone is set straight first")
        self.assertEqual(FACETS["as_it_lies"]["about"]["from"], "the joints of docs/bones/v6/tail.json and the turns docs/bones/v7/range.json was made from, with every bone where the scan has it")

    def test_every_joint_has_its_rows_and_every_reach_is_a_number_of_half_degrees_within_the_cap(self) -> None:
        for name in straight.SHARES:
            told, bent = RANGES[name], FACETS[name]
            self.assertEqual(len(told["rest"]), 41)
            for way in bend.WAYS:
                self.assertEqual(len(told["reach"][way.name]), 41)
                for row in told["reach"][way.name]:
                    self.assertEqual(sum(row[3:7]), told["rule"]["runs"])
                    self.assertTrue(0 <= row[0] <= row[1] <= row[2] <= bend.CAP)
                    self.assertEqual((2 * row[0]) % 1, 0.0)
            for way in UP_DOWN:
                self.assertEqual(len(bent["reach"][way]), 41)
                for row, was in zip(bent["reach"][way], told["reach"][way], strict=True):
                    self.assertTrue(0 <= row[0] <= row[1] <= row[2] <= bend.CAP)
                    # The limit on the zygapophyses takes degrees off a joint and adds none.
                    self.assertLessEqual(row[1], was[1] + WITHIN)

    def test_the_two_tools_find_the_same_pairs_of_marks_on_a_posed_tail(self) -> None:
        # The straightening tool counts the pairs on the tail it poses, and the facets tool finds them again on the tail it is handed.
        for name in NAMES:
            with self.subTest(pose=name):
                self.assertEqual(FACETS[name]["series"]["sides_found"], BY[name]["sides_found"])
                self.assertEqual(FACETS[name]["series"]["none_found_at"], BY[name]["none_found_at"])
                self.assertEqual([k + 1 for k, row in enumerate(FACETS[name]["rest"]) if row == [None, None]], BY[name]["none_found_at"])

    def test_the_facets_table_is_made_from_its_own_range_table(self) -> None:
        for name in straight.SHARES:
            self.assertEqual(FACETS[name]["series"]["reach_summed_before"], {way: RANGES[name]["series"]["reach_summed"][way] for way in UP_DOWN})
            self.assertEqual(FACETS[name]["series"]["with_chevrons_summed_before"], {way: RANGES[name]["series"]["with_chevrons_summed"][way] for way in UP_DOWN})

    def test_the_gap_a_joint_is_bent_with_is_the_posed_tails(self) -> None:
        for name in straight.SHARES:
            for rest, joint in zip(RANGES[name]["rest"], POSED[name]["joints"], strict=True):
                # The rims' marks lie about a gap apart, give or take how the ends lean and how wide they are.
                self.assertTrue(all(0 < far < 6 * joint[3] for far in rest[3:]), (rest, joint[3]))


def listed(numbers: list[int]) -> str:
    """Numbers as the page lists them."""
    words = [str(number) for number in numbers]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def reach(name: str, way: str) -> list[float]:
    """Each joint's bend one way from one pose: to the sides by the range rule, down and up with the facets."""
    return [row[1] for row in (FACETS if way in UP_DOWN else RANGES)[name]["reach"][way]]


def laps(name: str) -> list[float]:
    """How far the two marks of each side with a pair overlap before anything is turned."""
    return [side[0] for joint in FACETS[name]["rest"] for side in joint if side]


def in_both() -> list[tuple[float, float]]:
    """The overlap of the marks, as the scan has it and posed all of the way, on each side with a pair in both."""
    return [(lies[0], posed[0]) for one, other in zip(FACETS["as_it_lies"]["rest"], FACETS["whole"]["rest"], strict=True) for lies, posed in zip(one, other, strict=True) if lies and posed]


def changed(way: str) -> list[float]:
    return [abs(posed - lies) for lies, posed in zip(reach("as_it_lies", way), reach("whole", way), strict=True)]


def sides_apart(name: str) -> list[float]:
    return [abs(right - left) for right, left in zip(reach(name, "right"), reach(name, "left"), strict=True)]


def bends_rows() -> list[str]:
    """The rows of the page's table of sums."""
    said = {"right": "To the right", "left": "To the left", "down": "Down", "up": "Up"}
    rows = []
    for way in (*SIDEWAYS, *UP_DOWN):
        cells = [f"{whole(mean)} ({whole(least)} to {whole(greatest)})" for least, mean, greatest in (summed(name)[way] for name in NAMES)]
        rows.append(f"| {said[way]} | " + " | ".join(cells) + " |")
    rows.extend(f"| {said[way]}, with the chevrons | " + " | ".join(whole(FACETS[name]["series"]["with_chevrons_summed"][way][1]) for name in NAMES) + " |" for way in UP_DOWN)
    rows.extend(f"| {said[way]}, zygapophyses not looked at | " + " | ".join(whole(FACETS[name]["series"]["reach_summed_before"][way][1]) for name in NAMES) + " |" for way in UP_DOWN)
    return rows


def pose_rows() -> list[str]:
    """The rows of the page's table of what the tail comes to."""
    rows = []
    for measure, says in (("area", "by area"), ("edge", "by edge")):
        for name, pose in (("as_it_lies", "As the scan has it"), ("half", f"Half of the way, {says}"), ("whole", f"All of the way, {says}")):
            if name == "as_it_lies" and measure == "edge":
                continue
            told = MAIN["posed"][measure][name]
            both, one, none = told["sides_found"]
            turned = "—" if name == "as_it_lies" else f"{whole(told['most_turned'][0])}, vertebra {told['most_turned'][1]}"
            rows.append(
                f"| {pose} | {metres(told['tip_moves'])} | {whole(told['last_vertebra_turned'])} | {turned} | {whole(told['bent_down'][0])} | {whole(told['bent_down'][1])}"
                f" | {whole(-told['bent_right'][0])} | {whole(told['bent_right'][1])} | {both}, {one} and {none} | {cm(told['closest_ends'][0])}, joint {told['closest_ends'][1]} |"
            )
    return rows


def figures() -> list[str]:
    """Every sentence of the page that states a figure of the tables."""
    lies, half, all_ = (BY[name] for name in NAMES)
    edge = MAIN["posed"]["edge"]["whole"]
    turn, swing, step, own = SERIES["turn"], SERIES["swing"]["area"], SERIES["step"]["area"], SERIES["own_ends_from_parallel"]
    apart, front, back = SERIES["turn_measures_differ"], SERIES["measures_differ_front"], SERIES["measures_differ_back"]
    sums = {name: summed(name) for name in NAMES}
    pairs = in_both()
    above = [k + 1 for k, row in enumerate(MAIN["ends"]) if row[4] < 0]
    rest = [RANGES[name]["series"] for name in NAMES]
    bent = [FACETS[name]["series"] for name in NAMES]
    told = [RANGES[name]["series"]["median_reach"] for name in NAMES]
    gaps = {name: sides_apart(name) for name in NAMES}
    most = {way: (max(changed(way)), changed(way).index(max(changed(way))) + 1) for way in (*UP_DOWN, *SIDEWAYS)}
    share = {way: round(100 * abs(sums["whole"][way][1] / sums["as_it_lies"][way][1] - 1)) for way in (*SIDEWAYS, *UP_DOWN)}
    return [
        f"bent each of the scanned tail's {SERIES['joints']} joints from where the scan's authors put its bones",
        f"Each figure is the mean of a joint's runs summed over the {SERIES['joints']} joints, with the least and the greatest in brackets.",
        f"Two ways of measuring the same end give answers {tenth(front[0])} apart at the median for a front end and {tenth(back[0])} for a back end.",
        f"The tip ends {metres(all_['tip_moves'])} from where the scan has it, and the last vertebra is turned {whole(all_['last_vertebra_turned'])}.",
        f"The tail is bent down by {whole(all_['bent_down'][0])} in all, where the scan has it bent down by {whole(lies['bent_down'][0])}, and to the left by {whole(-all_['bent_right'][0])}, where the scan has {whole(-lies['bent_right'][0])}.",
        f"Followed half of the way, the tip is {metres(half['tip_moves'])} from where the scan has it and the last vertebra is turned {whole(half['last_vertebra_turned'])}.",
        f"A vertebra's own two ends are {tenth(own['area'][0])} from parallel at the median, and in {SERIES['close_below']} of the {SERIES['vertebrae']} vertebrae they are closer together below than above.",
        f"That closing sums to {whole(SERIES['close_below_summed'])} along the tail, and ends set parallel at every joint leave the tail bent by it.",
        f"it is the front ends that lean: by {whole(SERIES['front_ends_lean'][0])} in all, and the back ends by {tenth(abs(SERIES['back_ends_lean'][0]))} the other way.",
        f"by {cm(statistics.median(laps('whole')))} at the median and not {cm(statistics.median(laps('as_it_lies')))}, and by less on {sum(posed < scan for scan, posed in pairs)} of the {len(pairs)} sides with a pair in both.",
        f"A pair is found on both sides of {all_['sides_found'][0]} joints and not {lies['sides_found'][0]}.",
        f"The bones pass through each other at {rest[2]['overlap_at_rest']} joints before anything is bent, and not {rest[0]['overlap_at_rest']}.",
        f"and by as much as {whole(most['down'][0])} down, at joint {most['down'][1]}, {whole(most['up'][0])} up, at joint {most['up'][1]}, {whole(most['right'][0])} to the right, at joint {most['right'][1]}, and {whole(most['left'][0])} to the left, at joint {most['left'][1]}.",
        f"As the scan has it the two sums are {whole(sums['as_it_lies']['right'][1])} and {whole(sums['as_it_lies']['left'][1])}. Posed all of the way they are {whole(sums['whole']['right'][1])} and {whole(sums['whole']['left'][1])}.",
        (f"Joint by joint the two differ by {tenth(statistics.median(gaps['as_it_lies']))} at the median in the scan's pose and {tenth(statistics.median(gaps['whole']))} in the rule's,"
        f" by {tenth(statistics.mean(gaps['as_it_lies']))} and {tenth(statistics.mean(gaps['whole']))} at the mean, and by {tenth(max(gaps['as_it_lies']))} and {tenth(max(gaps['whole']))} at the most."),
        f"{share['right']}% more to the right, {share['left']}% less to the left, {share['down']}% less down and {share['up']}% less up",
        f"By the other measure of an end the tail curls further: the tip ends {metres(edge['tip_moves'])} away, the tail is bent down by {whole(edge['bent_down'][0])} in all, and a pair of marks is found on both sides of {edge['sides_found'][0]} joints.",
        f"As the scan lies, the two ends that face each other at a joint are {tenth(turn['area'][0])} from parallel at the median and {tenth(turn['area'][1])} at the most, at joint {turn['area'][2]}.",
        f"By the edge they are {tenth(turn['edge'][0])} at the median and {tenth(turn['edge'][1])} at the most, at joint {turn['edge'][2]}.",
        f"The two measures put a joint's ends {tenth(apart[0])} apart at the median and {tenth(apart[1])} at the most, at joint {apart[2]}.",
        f"Summed along the tail the ends are {whole(SERIES['turn_summed']['area'])} from parallel by area and {whole(SERIES['turn_summed']['edge'])} by the edge.",
        f"The two measures of one end differ by {tenth(front[0])} at the median for a front end and {tenth(front[1])} at the most, at vertebra {front[2]}.",
        f"For a back end they differ by {tenth(back[0])} and {tenth(back[1])}, at vertebra {back[2]}, and for the hip part's end by {tenth(MAIN['hip_end'][0])}.",
        f"the line between the two ends' middles swings by {tenth(swing[0])} at the median and {tenth(swing[1])} at the most, at joint {swing[2]}, and the middle of the end behind goes {cm(step[0])} at the median and {cm(step[1])} at the most, at joint {step[2]}.",
        f"At the most they are {tenth(own['area'][1])} from parallel, at vertebra {own['area'][2]}. By the edge they are {tenth(own['edge'][0])} at the median and {tenth(own['edge'][1])} at the most, at vertebra {own['edge'][2]}.",
        f"The {SERIES['close_above']} whose ends close above are vertebrae {listed(above)}.",
        f"To the side the closings sum to {whole(-SERIES['close_right_summed'])} towards the animal's left",
        f"The front end leans so in {SERIES['front_ends_lean'][1]} of the {SERIES['vertebrae']} vertebrae and the back end in {SERIES['back_ends_lean'][1]}.",
        (f"At the median a joint bends {tenth(bent[0]['median_reach']['down'])} down and {tenth(bent[0]['median_reach']['up'])} up as the scan has it,"
        f" {tenth(bent[1]['median_reach']['down'])} and {tenth(bent[1]['median_reach']['up'])} half of the way, and {tenth(bent[2]['median_reach']['down'])} and {tenth(bent[2]['median_reach']['up'])} all of the way."),
        f"To the right and to the left the medians are {tenth(told[0]['right'])} and {tenth(told[0]['left'])}, {tenth(told[1]['right'])} and {tenth(told[1]['left'])}, and {tenth(told[2]['right'])} and {tenth(told[2]['left'])}.",
        "The zygapophyses stop " + ", ".join(f"{one['reach_stopped_by']['down'][3]} of {one['runs']} runs down and {one['reach_stopped_by']['up'][3]} up" for one in bent[:2])
        + f", and {bent[2]['reach_stopped_by']['down'][3]} of {bent[2]['runs']} runs down and {bent[2]['reach_stopped_by']['up'][3]} up, in the same order of poses.",
        f"Before anything is bent the two vertebrae of a joint pass through each other at {listed([one['overlap_at_rest'] for one in rest])} joints, and by more than the larger allowance at {listed([one['past_the_larger_allowance_at_rest'] for one in rest])}.",
        f"No pair is found at joints {listed(lies['none_found_at'])} as the scan has it, at {listed(half['none_found_at'])} half of the way, and at {listed(all_['none_found_at'])} all of the way.",
        f"A pair of marks is found on both sides of {listed([BY[name]['sides_found'][0] for name in NAMES])} joints, on one side of {listed([BY[name]['sides_found'][1] for name in NAMES])} and on neither side of {listed([BY[name]['sides_found'][2] for name in NAMES])}.",
        f"The most turned vertebra is vertebra {all_['most_turned'][1]}, at {whole(all_['most_turned'][0])}",
    ]


def title() -> str:
    all_ = BY["whole"]
    return (
        f"its tip ends {metres(all_['tip_moves'])} from where the scan has it and its last vertebra is turned {whole(all_['last_vertebra_turned'])},"
        f" because the front ends of its vertebrae lean, {whole(SERIES['front_ends_lean'][0])} in all; bent again from that pose its joints sum to"
        f" {whole(summed('whole')['down'][1])} down and {whole(summed('whole')['up'][1])} up, where from the scan's own pose they sum to"
        f" {whole(summed('as_it_lies')['down'][1])} and {whole(summed('as_it_lies')['up'][1])}"
    )


class PageTest(unittest.TestCase):
    def test_the_title_states_the_tables_figures(self) -> None:
        first = PAGE.splitlines()[0]
        self.assertTrue(first.startswith("# Bones V9 · Set straight by a rule, the two centrum ends at each joint parallel and in line, the scanned tail curls down under itself: "))
        self.assertIn(title(), first)
        self.assertIn("the rule's pose is not the starting pose of the studies read and is not known to be a pose a tail was held in", first)

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_tables_hold(self) -> None:
        for figure in figures():
            with self.subTest(figure=figure):
                # A sentence said twice is said the same both times: one of the two with another figure in it would be found here.
                self.assertEqual(PAGE.count(figure), 2 if figure.startswith(TWICE) else 1)
        for start in TWICE:
            self.assertEqual(PAGE.count(start), 2)

    def test_the_page_is_dated_and_says_what_it_is(self) -> None:
        self.assertEqual(PAGE.splitlines()[2], "28 December 2026 · One published scan of a hip and tail · Bones moved by a rule and bent again, nothing fitted, nothing published · Specialist review pending")
        self.assertIn("- NumPy, and Blender 5.2.3 LTS for the bending and the pictures.", PAGE)
        self.assertIn(
            f"one with a vertebra made {whole(WEDGE)} shorter below, which must bend the tail down by {whole(WEDGE)} and say that it is the front end that leans.",
            PAGE,
        )

    def test_each_work_is_named_by_its_authors_and_year_and_linked_by_its_own_number(self) -> None:
        # Every year in brackets on the page belongs to one of the works, named in full.
        self.assertEqual(len(re.findall(r"\(\d{4}\)", PAGE)), sum(PAGE.count(name) for name in WORKS))
        links = re.findall(r"\[doi:([^\]]+)\]\(https://doi\.org/([^)]+)\)", PAGE)
        self.assertEqual((PAGE.count("doi:"), PAGE.count("doi.org")), (len(links), len(links)))
        for text, target in links:
            self.assertEqual(text, target)
        self.assertEqual(sorted(target for _, target in links), sorted(number for numbers in WORKS.values() for number in numbers))
        for name, numbers in WORKS.items():
            self.assertGreaterEqual(PAGE.count(name), 2)
            for number in numbers:
                self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", PAGE)
        # The scan and its paper are the ones the tables were made from.
        scan = MAIN["source"]["tail"]
        self.assertEqual([scan["paper"], scan["doi"]], WORKS["van Bijlert, van Soest and Schulp (2021)"])

    def test_the_page_says_whose_bones_these_are_and_on_what_terms(self) -> None:
        scan = MAIN["source"]["tail"]
        self.assertIn("RGM.792000", scan["what"])
        self.assertIn("BHI 3033", scan["other_specimen"])
        self.assertIn(
            "the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which."
            f" {scan['licence']['figshare']} by both the record of its DOI and the deposit's own page.",
            PAGE,
        )
        self.assertIn("- **Two specimens in one mesh.** Which bones are from BHI 3033 is not marked.", PAGE)
        self.assertEqual((PAGE.count("RGM.792000"), PAGE.count("BHI 3033"), PAGE.count("CC BY 4.0")), (1, 2, 2))

    def test_every_row_of_the_pages_tables_is_what_the_tables_hold(self) -> None:
        for row in (*bends_rows(), *pose_rows()):
            with self.subTest(row=row):
                self.assertIn(row, PAGE)
        self.assertEqual(sum(line.startswith("| ") for line in PAGE.splitlines()), len(bends_rows()) + len(pose_rows()) + 2)

    def test_the_sums_move_by_less_than_their_own_runs_differ_and_single_joints_by_more(self) -> None:
        self.assertIn("the sums along the tail move by less than their own runs differ", PAGE)
        for way in (*SIDEWAYS, *UP_DOWN):
            least, mean, greatest = summed("as_it_lies")[way]
            for name in straight.SHARES:
                with self.subTest(way=way, pose=name):
                    self.assertLess(abs(summed(name)[way][1] - mean), min(mean - least, greatest - mean))
            # A joint's own change is 2° to 3° at the median, give or take a rounding.
            self.assertTrue(1.5 <= statistics.median(changed(way)) < 3.5, way)
        self.assertIn("a joint's bend changes by 2° to 3° at the median each way", PAGE)
        self.assertIn("Every line is longer than the difference between the bars of its group.", PAGE)
        for way in (*SIDEWAYS, *UP_DOWN):
            means = [summed(name)[way][1] for name in NAMES]
            for name in NAMES:
                self.assertGreater(summed(name)[way][2] - summed(name)[way][0], max(means) - min(means))

    def test_right_and_left_are_no_more_alike_from_the_rules_pose(self) -> None:
        self.assertIn("The rule's pose does no better by this test than the pose the scan's authors gave the tail, and in the sums it does worse.", PAGE)
        apart = {name: abs(summed(name)["right"][1] - summed(name)["left"][1]) for name in NAMES}
        self.assertGreater(apart["whole"], 5 * apart["as_it_lies"])
        self.assertGreater(apart["half"], 2 * apart["as_it_lies"])
        # Joint by joint the median is the smaller and the mean and the greatest are not.
        self.assertLess(statistics.median(sides_apart("whole")), statistics.median(sides_apart("as_it_lies")))
        self.assertGreater(statistics.mean(sides_apart("whole")), statistics.mean(sides_apart("as_it_lies")))
        self.assertGreater(max(sides_apart("whole")), max(sides_apart("as_it_lies")))

    def test_the_second_condition_gets_worse_as_the_first_is_set(self) -> None:
        self.assertIn("The rule sets the ends parallel, and the overlap of the zygapophyses gets worse as it does.", PAGE)
        medians = [statistics.median(laps(name)) for name in NAMES]
        self.assertGreater(medians[0], medians[1])
        self.assertGreater(medians[1], medians[2])
        both = [BY[name]["sides_found"][0] for name in NAMES]
        self.assertGreater(both[0], both[1])
        self.assertGreater(both[1], both[2])
        through = [RANGES[name]["series"]["overlap_at_rest"] for name in NAMES]
        self.assertLess(through[0], through[2])
        self.assertLess(RANGES["as_it_lies"]["series"]["past_the_larger_allowance_at_rest"], RANGES["whole"]["series"]["past_the_larger_allowance_at_rest"])

    def test_what_the_page_says_its_pictures_show_is_what_the_tables_hold(self) -> None:
        area, edge = ([row[1] for row in MAIN["moves"][measure]] for measure in ("area", "edge"))
        below = [row[4] for row in MAIN["ends"]]
        sums = {name: summed(name) for name in NAMES}
        for said in (
            f"![Two charts of the tail's {SERIES['joints']} joints and vertebrae, numbered from the hip.",
            f"how far the tail is bent down in all: {listed_degrees([BY[name]['bent_down'][0] for name in NAMES])}.",
            (f"The bars of {sum(2 <= turn <= 10 for turn in area)} joints are between 2° and 10°, joint {SERIES['turn']['area'][2]} stands at {whole(SERIES['turn']['area'][1])},"
            f" and the tick stands above the bar at {sum(other > mine for mine, other in zip(area, edge, strict=True))} of the {SERIES['joints']} joints,"
            f" up to {whole(SERIES['turn']['edge'][1])} at joint {SERIES['turn']['edge'][2]}."),
            (f"{SERIES['close_below']} blue bars above the line, for vertebrae whose ends are closer together below, rising to {whole(max(below))} at vertebra {below.index(max(below)) + 1},"
            f" and four amber bars below it, at vertebrae {listed([k + 1 for k, value in enumerate(below) if value < 0])}."),
            f"To the right the bars rise from {whole(sums['as_it_lies']['right'][1])} to {whole(sums['half']['right'][1])} and {whole(sums['whole']['right'][1])}.",
            f"To the left they fall from {whole(sums['as_it_lies']['left'][1])} to {whole(sums['half']['left'][1])} and {whole(sums['whole']['left'][1])}.",
            f"Down they stand at {listed_degrees([sums[name]['down'][1] for name in NAMES])}, and up at {listed_degrees([sums[name]['up'][1] for name in NAMES])}.",
        ):
            with self.subTest(said=said):
                self.assertIn(said, PAGE)
        self.assertEqual(SERIES["close_above"], 4)
        # The tip set half of the way is about three metres off, below and in front of where it was.
        self.assertAlmostEqual(BY["half"]["tip_moves"], 3.0, delta=0.5)
        lies, half = (np.array(BY[name]["tip"]) for name in ("as_it_lies", "half"))
        up = np.array(JOINTS["axes"][0][3:6])
        fore = np.array(JOINTS["axes"][0][:3])
        self.assertLess(float((half - lies) @ up), -1.0)
        self.assertGreater(float((half - lies) @ fore), 0.5)

    def test_the_pictures_the_page_shows_are_saved_beside_it(self) -> None:
        shown = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["posed.webp", "ends.webp", "bent.webp"])
        for name in shown:
            self.assertGreater((FOLDER / name).stat().st_size, 10_000)
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), sorted(["README.md", "straight.json", *(f"{name}{kind}.json" for name in straight.SHARES for kind in ("", "-range", "-facets")), *shown]))

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target in re.findall(r"\]\(([^)]+)\)", PAGE):
            with self.subTest(target=target):
                if target.startswith("https://"):
                    self.assertRegex(target, r"^https://doi\.org/10\.\d{4,}/\S+$")
                else:
                    self.assertTrue((FOLDER / target.split("#")[0]).exists())

    def test_the_commands_the_page_gives_are_recipes(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        given = re.findall(r"just (bones-[a-z-]+)", PAGE)
        self.assertEqual(
            sorted(set(given)),
            ["bones-tail", "bones-tail-facets", "bones-tail-range", "bones-tail-range-check", "bones-tail-straight", "bones-tail-straight-bent", "bones-tail-straight-view"],
        )
        for name in set(given):
            self.assertRegex(recipes, rf"(?m)^{name}[ :]")
        for line in ("just bones-tail-straight --build build/bones/v9", "just bones-tail-straight-bent half", "just bones-tail-straight-bent whole", "just bones-tail-straight-view --publish docs/bones/v9 --film"):
            self.assertIn(f"```bash\n{line}\n```", PAGE)
        # Each recipe runs the tool the page names, on the tail the page's tables were made from, and writes where those tables are.
        posed, table = "build/bones/v9/{{ POSE }}", "docs/bones/v9/{{ POSE }}"
        bent = (
            "bones-tail-straight-bent POSE *FLAGS:\n"
            f"    {{{{ HEADLESS }}}} tools/bones_tail_range.py -- --shapes {posed}.npz --table {table}.json --out {table}-range.json --sweeps {posed}-sweeps.npz {{{{ FLAGS }}}}\n"
            f"    {{{{ PYTHON }}}} -I tools/bones_tail_facets.py --shapes {posed}.npz --sweeps {posed}-sweeps.npz --joints {table}.json --range {table}-range.json --out {table}-facets.json {{{{ FLAGS }}}}\n"
        )
        for recipe in (
            "bones-tail-straight *FLAGS:\n    {{ PYTHON }} -I tools/bones_tail_straight.py {{ FLAGS }}\n",
            bent,
            "bones-tail-straight-view *FLAGS:\n    {{ HEADLESS }} tools/bones_tail_straight_view.py -- {{ FLAGS }}\n",
        ):
            self.assertIn(recipe, recipes)
        for name in straight.SHARES:
            for kind in ("", "-range", "-facets"):
                self.assertTrue((FOLDER / f"{name}{kind}.json").exists())

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for said in (
            "is not known to be a pose a tail was held in",
            "Not known to be a pose a tail was held in",
            "nothing here shows that a tail was held so",
            "Not by the one rule that could be written down",
            "It is half of a starting pose",
            "Whether the lean is the animal's cannot be told here",
            "Nobody who knows these bones has looked",
            "The rule itself comes from no source",
            "Neither was read, and nothing here rests on them",
            "was not read: it is a separate file of the deposit that was not downloaded",
            "Two measures, not the truth",
            "The condition on the zygapophyses is not attempted",
            "BHI 3033",
            "Specialist review pending",
            "Not reviewed by a specialist",
            "No endorsement by the authors of any work or program named on this page is implied",
        ):
            with self.subTest(said=said):
                self.assertIn(said, PAGE)
        self.assertNotIn("CHECKS_PARAGRAPH", PAGE)
        self.assertNotIn("PENDING", PAGE)
        self.assertNotRegex(PAGE.lower(), r"\n#+ *(next steps|what comes next|to do)")

    def test_what_the_page_names_it_names_the_same_throughout(self) -> None:
        # A pose is half of the way or all of the way, and an end is measured by area or by the edge.
        self.assertNotRegex(PAGE, r"halfway|half-way|fully posed|the whole way")
        self.assertEqual(MAIN["rule"]["posed_by"], "area")
        self.assertIn("The tail is posed by area.", PAGE)
        self.assertIn("The tail was posed and bent again by area only.", PAGE)

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        all_, sums = BY["whole"], {name: summed(name) for name in NAMES}
        quoted = {
            ROOT / "README.md": [
                f"the tip ends {metres(all_['tip_moves'])} from where the scan has it and the last vertebra is turned {whole(all_['last_vertebra_turned'])}",
                f"the front ends of {SERIES['front_ends_lean'][1]} of its {SERIES['vertebrae']} vertebrae lean, {whole(SERIES['front_ends_lean'][0])} in all",
                f"its joints sum to {whole(sums['whole']['down'][1])} down and {whole(sums['whole']['up'][1])} up and not {whole(sums['as_it_lies']['down'][1])} and {whole(sums['as_it_lies']['up'][1])}",
                "docs/bones/v9/README.md", "`just bones-tail-straight`", "`just bones-tail-straight-bent`", "`just bones-tail-straight-view`",
            ],
            ROOT / "ROADMAP.md": [
                f"the tip ends {metres(all_['tip_moves'])} from where the scan has it and the last vertebra is turned {whole(all_['last_vertebra_turned'])}",
                f"in {SERIES['close_below']} of the {SERIES['vertebrae']} vertebrae the two ends are closer together below than above, {whole(SERIES['close_below_summed'])} in all",
                f"the front ends lean by {whole(SERIES['front_ends_lean'][0])} in all and the back ends by {tenth(abs(SERIES['back_ends_lean'][0]))} the other way",
                f"by {cm(statistics.median(laps('whole')))} at the median and not {cm(statistics.median(laps('as_it_lies')))}",
                f"a pair is found on both sides of {all_['sides_found'][0]} joints and not {BY['as_it_lies']['sides_found'][0]}",
                (f"{whole(sums['whole']['right'][1])} to the right and not {whole(sums['as_it_lies']['right'][1])}, {whole(sums['whole']['left'][1])} to the left and not {whole(sums['as_it_lies']['left'][1])},"
                f" {whole(sums['whole']['down'][1])} down and not {whole(sums['as_it_lies']['down'][1])}, and {whole(sums['whole']['up'][1])} up and not {whole(sums['as_it_lies']['up'][1])}"),
                "docs/bones/v9/README.md",
            ],
            ROOT / "CREDITS.md": [
                "The [tail straightening study](docs/bones/v9/README.md)", "doi:10.1371/journal.pone.0078572", "doi:10.1111/joa.70179", "The film stays under `build/`, outside the repository.",
            ],
            ROOT / "docs" / "bones" / "v8" / "README.md": ["[Bones V9](../v9/README.md)"],
        }
        for path, wanted in quoted.items():
            text = path.read_text(encoding="utf-8")
            for one_said in wanted:
                with self.subTest(path=path.name, one=one_said):
                    self.assertIn(one_said, text)

    def test_the_licence_notes_cover_the_tables_and_the_pictures(self) -> None:
        notes = (ROOT / "REUSE.toml").read_text(encoding="utf-8")
        self.assertIn('path = ["docs/bones/v9/*.json", "docs/bones/v9/*.webp"]', notes)
        types = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones/straight.py", "tools/bones_tail_straight.py"):
            self.assertIn(name, types)

    def test_the_film_is_said_to_stay_out_of_the_repository_and_does(self) -> None:
        said = next(line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if line.startswith("The [tail straightening study](docs/bones/v9/README.md)"))
        self.assertIn("The film stays under `build/`, outside the repository.", said)
        self.assertEqual([path.name for path in FOLDER.iterdir() if path.suffix in (".mp4", ".mov", ".gif")], [])
        self.assertNotIn(".mp4", PAGE)


def listed_degrees(values: list[float]) -> str:
    words = [whole(value) for value in values]
    return ", ".join(words[:-1]) + " and " + words[-1]


if __name__ == "__main__":
    unittest.main()
