"""The saved table of how far each joint of the scanned tail turns, and what the page says of it.

No scan is read and nothing is bent: the table is held to itself, to the
joints it was bent at, and to the page that tells of it.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import bend
from bones.table import tidy

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v7"
TABLE = json.loads((FOLDER / "range.json").read_text(encoding="utf-8"))
JOINTS = json.loads((ROOT / "docs" / "bones" / "v6" / "tail.json").read_text(encoding="utf-8"))
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
WAYS = [way.name for way in bend.WAYS]
KINDS = ("reach", "bones_alone", "rims_alone", "with_chevrons")
SERIES = TABLE["series"]


def near(mine: float, theirs: float) -> bool:
    """Whether two figures agree as far as four significant figures of each of many rows can say."""
    return abs(mine - theirs) <= 0.002 * max(1.0, abs(theirs))


class TableTest(unittest.TestCase):
    def test_it_is_bent_from_the_joints_of_the_sixth_study_and_the_same_scan(self) -> None:
        self.assertEqual(TABLE["version"], "bones-v7")
        self.assertEqual(TABLE["source"], {"tail": JOINTS["source"]["tail"], "found_by": "docs/bones/v6/tail.json"})
        self.assertEqual(SERIES["joints"], len(JOINTS["joints"]))
        self.assertEqual(SERIES["joints"], 41)

    def test_the_rule_is_the_experiments_own(self) -> None:
        rule = TABLE["rule"]
        self.assertEqual((rule["step_deg"], rule["cap_deg"]), (0.5, 45.0))
        self.assertEqual(rule["gap_wider_by"], [-0.1, 0.1])
        self.assertEqual(rule["overlap_may_grow_by"], [0.0025, 0.005])
        self.assertEqual(rule["rims_may_close_or_open_by"], [0.45, 0.55])
        self.assertEqual(rule["runs"], 8)
        self.assertEqual(rule["marks"], list(bend.MARKS))
        self.assertEqual(rule["stops"], list(bend.STOPS))
        self.assertEqual(TABLE["ways"], [[way.name, way.turn, way.sign, way.says] for way in bend.WAYS])
        self.assertEqual({key for key in TABLE["about"] if key.endswith("_row")}, {"rest_row", "reach_row", "bones_alone_row", "rims_alone_row", "with_chevrons_row"})

    def test_every_joint_has_a_row_for_every_way(self) -> None:
        self.assertEqual(len(TABLE["rest"]), 41)
        for kind, width in zip(KINDS, (7, 4, 3, 7), strict=True):
            self.assertEqual(list(TABLE[kind]), WAYS)
            for name in WAYS:
                with self.subTest(kind=kind, way=name):
                    self.assertEqual([len(row) for row in TABLE[kind][name]], [width] * 41)

    def test_at_rest_an_overlap_is_a_share_and_the_marks_lie_apart(self) -> None:
        for joint, (alone, both, area, *apart) in enumerate(TABLE["rest"], start=1):
            with self.subTest(joint=joint):
                self.assertGreaterEqual(alone, 0.0)
                self.assertLess(alone, 0.1)
                self.assertGreaterEqual(both + 1e-12, alone)
                self.assertGreater(area, 0.0)
                self.assertEqual(len(apart), 4)
                self.assertGreater(min(apart), 0.0)
        # The first joint has no chevron and no vertebra in front, and the bones shrink towards the tip.
        self.assertEqual(TABLE["rest"][0][0], TABLE["rest"][0][1])
        self.assertGreater(TABLE["rest"][1][2], TABLE["rest"][-1][2])

    def test_the_marks_lie_about_as_far_apart_as_the_gap_the_joints_were_measured_with(self) -> None:
        for joint, (row, measured) in enumerate(zip(TABLE["rest"], JOINTS["joints"], strict=True), start=1):
            gap, nearest = measured[3], measured[4]
            with self.subTest(joint=joint):
                # No corner of one end is nearer a corner of the other than the two ends' nearest corners.
                self.assertGreaterEqual(min(row[3:]) + 1e-6, nearest)
                self.assertLess(max(row[3:]), 4 * gap)

    def test_every_reach_is_a_number_of_half_degrees_within_the_cap(self) -> None:
        for kind in KINDS:
            for name in WAYS:
                for joint, row in enumerate(TABLE[kind][name], start=1):
                    least, mean, greatest = row[:3]
                    with self.subTest(kind=kind, way=name, joint=joint):
                        self.assertEqual((least * 2) % 1, 0.0)
                        self.assertEqual((greatest * 2) % 1, 0.0)
                        self.assertLessEqual(0.0, least)
                        self.assertLessEqual(least, mean + 1e-9)
                        self.assertLessEqual(mean, greatest + 1e-9)
                        self.assertLessEqual(greatest, 45.0)

    def test_what_stopped_the_runs_adds_up_to_the_runs(self) -> None:
        for kind in ("reach", "with_chevrons"):
            for name in WAYS:
                for joint, row in enumerate(TABLE[kind][name], start=1):
                    with self.subTest(kind=kind, way=name, joint=joint):
                        self.assertEqual(sum(row[3:]), 8)
                        self.assertTrue(all(isinstance(count, int) and count >= 0 for count in row[3:]))
                        # A run that nothing stopped went to the cap, and no other did.
                        self.assertEqual(row[2] == 45.0, row[6] > 0)
                        self.assertEqual(row[0] == 45.0, row[6] == 8)
        for name in WAYS:
            for joint, row in enumerate(TABLE["bones_alone"][name], start=1):
                with self.subTest(way=name, joint=joint):
                    self.assertIn(row[3], range(5))
                    self.assertEqual(row[2] == 45.0, row[3] > 0)

    def test_a_roll_squeezes_nothing(self) -> None:
        for name in ("roll_right", "roll_left"):
            for row in TABLE["reach"][name]:
                self.assertEqual(row[4], 0)

    def test_with_every_limit_a_joint_goes_as_far_as_the_nearer_of_its_two_limits_lets_it(self) -> None:
        for name in WAYS:
            rows = zip(TABLE["reach"][name], TABLE["bones_alone"][name], TABLE["rims_alone"][name], strict=True)
            for joint, (both, bones, rims) in enumerate(rows, start=1):
                with self.subTest(way=name, joint=joint):
                    # Each run stops at the nearer limit, so the least of all runs is the lesser of the two leasts.
                    self.assertEqual(both[0], min(bones[0], rims[0]))
                    self.assertLessEqual(both[2], min(bones[2], rims[2]))
                    self.assertLessEqual(both[1], min(bones[1], rims[1]) + 0.006)
                    if both[3] == 0:
                        # Where no run was stopped by overlap, the rims alone give the same answer.
                        self.assertEqual(both[:3], rims)
                    if both[4] + both[5] == 0 and both[6] == 0:
                        self.assertEqual(both[:3], bones[:3])

    def test_the_summary_is_what_the_arithmetic_makes_of_the_rows(self) -> None:
        mine = tidy(bend.along(TABLE["rest"], {kind: TABLE[kind] for kind in bend.KINDS}, [row[3] for row in JOINTS["joints"]]))
        self.assertEqual(KINDS, bend.KINDS)
        self.assertEqual(sorted(mine), sorted(SERIES))
        # The rows are saved to four figures. A count, a joint's number, a sum of whole half degrees and the least or greatest
        # of the rows come out the same to the last figure. A sum of 41 means may be 0.3 out, and a median of an even number
        # of them, a difference of two or a share of a gap one part in a hundred.
        loose = {f"{kind}_summed": 0.3 for kind in KINDS} | {"sides_differ": 0.011, "median_reach_by_overlap_at_rest": 0.011, "closest_marks_at_rest": 0.001}
        for key, saved in SERIES.items():
            with self.subTest(key=key):
                self.assertLessEqual(furthest(mine[key], saved), loose.get(key, 0.0))
        for kind in KINDS:
            for name, (least, _, greatest) in SERIES[f"{kind}_summed"].items():
                with self.subTest(kind=kind, name=name):
                    self.assertEqual([mine[f"{kind}_summed"][name][0], mine[f"{kind}_summed"][name][2]], [least, greatest])

    def test_what_is_said_of_the_whole_tail_is_what_its_rows_come_to(self) -> None:
        over = [row[0] for row in TABLE["rest"]]
        self.assertEqual(SERIES["overlap_at_rest"], sum(1 for share in over if share > 0))
        self.assertEqual(SERIES["past_the_smaller_allowance_at_rest"], sum(1 for share in over if share > 0.0025))
        self.assertEqual(SERIES["past_the_larger_allowance_at_rest"], sum(1 for share in over if share > 0.005))
        self.assertEqual(SERIES["most_overlap_at_rest"], [max(over), over.index(max(over)) + 1])
        self.assertEqual(SERIES["more_overlap_with_chevrons"], sum(1 for row in TABLE["rest"] if row[1] > row[0]))
        for kind in KINDS:
            for name in WAYS:
                for column in range(3):
                    with self.subTest(kind=kind, way=name, column=column):
                        self.assertTrue(near(SERIES[f"{kind}_summed"][name][column], sum(row[column] for row in TABLE[kind][name])))
        for name in WAYS:
            means = [row[1] for row in TABLE["reach"][name]]
            with self.subTest(way=name):
                self.assertEqual(SERIES["least_reach"][name], [min(means), means.index(min(means)) + 1])
                self.assertEqual(SERIES["greatest_reach"][name], [max(means), means.index(max(means)) + 1])
                self.assertEqual(SERIES["stopped_by"][name], [sum(row[column] for row in TABLE["reach"][name]) for column in range(3, 7)])
                self.assertEqual(sum(SERIES["stopped_by"][name]), 8 * 41)
                self.assertEqual(SERIES["bones_alone_unstopped"][name], sum(row[3] for row in TABLE["bones_alone"][name]))
                both = list(zip(TABLE["with_chevrons"][name], TABLE["reach"][name], strict=True))
                self.assertEqual(SERIES["fewer_degrees_with_chevrons"][name], sum(1 for with_, without in both if with_[1] < without[1]))
                self.assertEqual(SERIES["more_degrees_with_chevrons"][name], sum(1 for with_, without in both if with_[1] > without[1]))
                self.assertTrue(near(SERIES["median_reach"][name], statistics.median(means)))
                clear = [statistics.median([mean for mean, row in zip(means, TABLE["rest"], strict=True) if (row[0] == 0) == wanted]) for wanted in (True, False)]
                self.assertTrue(all(near(mine, theirs) for mine, theirs in zip(SERIES["median_reach_by_overlap_at_rest"][name], clear, strict=True)))

    def test_how_far_a_joints_two_sides_differ_is_what_its_rows_come_to(self) -> None:
        for said, one, other in (("to_the_sides", "right", "left"), ("rolled", "roll_right", "roll_left")):
            apart = [abs(a[1] - b[1]) for a, b in zip(TABLE["reach"][one], TABLE["reach"][other], strict=True)]
            median, greatest, joint = SERIES["sides_differ"][said]
            with self.subTest(said=said):
                self.assertTrue(near(median, statistics.median(apart)))
                self.assertTrue(near(greatest, max(apart)))
                self.assertTrue(near(apart[joint - 1], max(apart)))

    def test_the_closest_marks_are_the_closest_of_the_rows(self) -> None:
        nearest = [min(row[3:]) / measured[3] for row, measured in zip(TABLE["rest"], JOINTS["joints"], strict=True)]
        share, joint = SERIES["closest_marks_at_rest"]
        self.assertTrue(near(share, min(nearest)))
        self.assertEqual(joint, nearest.index(min(nearest)) + 1)


SHOWN = (1, 2, 3, 4, 5, 10, 12, 15, 20, 25, 30, 35, 40, 41)
SAID = {"right": "To the right", "left": "To the left", "down": "Down", "up": "Up", "roll_right": "Rolled to the right", "roll_left": "Rolled to the left"}


def furthest(mine: Any, theirs: Any) -> float:
    """The most that two tables of numbers differ by anywhere, or infinity if they are not laid out alike."""
    if isinstance(mine, dict) and isinstance(theirs, dict) and sorted(mine) == sorted(theirs):
        return max((furthest(mine[key], theirs[key]) for key in mine), default=0.0)
    if isinstance(mine, list) and isinstance(theirs, list) and len(mine) == len(theirs):
        return max((furthest(one, other) for one, other in zip(mine, theirs, strict=True)), default=0.0)
    if all(isinstance(one, int | float) and not isinstance(one, bool) for one in (mine, theirs)):
        return float(abs(mine - theirs))
    return 0.0 if mine == theirs else float("inf")


# What Díez Díaz et al. (2025) give for the first 18 tail vertebrae of a sauropod, summed, in whole degrees: the least and the greatest of their models.
SAUROPOD = {"side": (42, 79), "up": (82, 108), "down": (44, 53)}


def tenth(value: float) -> str:
    """An angle as the page writes one joint's: to a tenth of a degree, a half going up."""
    return f"{math.floor(10 * value + 0.5) / 10:.1f}°"


def whole(value: float) -> str:
    """An angle as the page writes a sum: to a whole degree, a half going up."""
    return f"{math.floor(value + 0.5):.0f}°"


def half(value: float) -> str:
    return f"{value:.1f}°"


def percent(share: float) -> str:
    return "none" if share == 0 else f"{100 * share:.2f}%"


def joint_rows() -> list[str]:
    rows = []
    for joint in SHOWN:
        between = "the hip part and vertebra 1" if joint == 1 else f"vertebrae {joint - 1} and {joint}"
        reach, hung = TABLE["reach"], TABLE["with_chevrons"]
        cells = [str(joint), between, percent(TABLE["rest"][joint - 1][0])]
        cells += [tenth(reach[name][joint - 1][1]) for name in ("right", "left", "down")]
        cells += [tenth(hung["down"][joint - 1][1])]
        cells += [tenth(reach[name][joint - 1][1]) for name in ("up", "roll_right", "roll_left")]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def way_rows() -> list[str]:
    summed, hung, bones, rims = (SERIES[f"{kind}_summed"] for kind in KINDS[:1] + ("with_chevrons", "bones_alone", "rims_alone"))
    return [
        f"| {SAID[name]} | {tenth(SERIES['median_reach'][name])} | {whole(summed[name][1])} | {half(summed[name][0])} to {half(summed[name][2])}"
        f" | {whole(hung[name][1])} | {whole(bones[name][1])} | {whole(rims[name][1])} |"
        for name in WAYS
    ]


def stop_rows() -> list[str]:
    return [f"| {SAID[name]} | " + " | ".join(str(count) for count in SERIES["stopped_by"][name]) + " |" for name in WAYS]


def steady_rows() -> list[str]:
    rows = []
    for name in WAYS:
        spread = statistics.median([row[2] - row[0] for row in TABLE["reach"][name]])
        clear, over = SERIES["median_reach_by_overlap_at_rest"][name]
        rows.append(f"| {SAID[name]} | {half(spread)} | {tenth(clear)} | {tenth(over)} |")
    return rows


def figures() -> list[str]:
    """Every figure the page states in a sentence, as the page writes it."""
    median, summed, hung, bones, rims = SERIES["median_reach"], SERIES["reach_summed"], SERIES["with_chevrons_summed"], SERIES["bones_alone_summed"], SERIES["rims_alone_summed"]
    stop, by, sides = SERIES["stopped_by"], SERIES["median_reach_by_overlap_at_rest"], SERIES["sides_differ"]
    runs = 8 * SERIES["joints"]
    # The 17 joints between the first 18 vertebrae.
    first = {name: sum(row[1] for row in TABLE["reach"][name][1:18]) for name in WAYS}
    first_hung = sum(row[1] for row in TABLE["with_chevrons"]["down"][1:18])
    far_rolls = [row[1] for name in ("roll_right", "roll_left") for row in TABLE["reach"][name][20:37]]
    spread = {name: statistics.median([row[2] - row[0] for row in TABLE["reach"][name]]) for name in WAYS}
    hung_down = TABLE["with_chevrons"]["down"]
    share, worst = SERIES["most_overlap_at_rest"]
    close_share, close = SERIES["closest_marks_at_rest"]
    capped = [joint for joint, row in enumerate(TABLE["reach"]["roll_right"], start=1) if row[1] == 45.0]
    return [
        (f"At the median a joint turns {tenth(median['right'])} to the right, {tenth(median['left'])} to the left, {tenth(median['down'])} down, {tenth(median['up'])} up,"
        f" and {tenth(median['roll_right'])} and {tenth(median['roll_left'])} in a roll."),
        f"that is {whole(summed['right'][1])} to the right, {whole(summed['left'][1])} to the left, {whole(summed['down'][1])} down and {whole(summed['up'][1])} up.",
        f"A bend up is stopped by overlapping bone in {stop['up'][0]} of {runs} runs.",
        f"A bend down is stopped by the rims in {stop['down'][1] + stop['down'][2]} and by nothing before 45° in {stop['down'][3]}:",
        f"a bend down stops sooner at {SERIES['fewer_degrees_with_chevrons']['down']} joints and the bends down sum to {whole(hung['down'][1])}, not {whole(summed['down'][1])}.",
        (f"At {SERIES['overlap_at_rest']} of the {SERIES['joints']} joints the two vertebrae already pass through each other before anything is turned,"
        f" at {SERIES['past_the_larger_allowance_at_rest']} of them by more than the experiment lets an overlap grow in a turn."),
        f"Where they overlap, a bend up stops at a median of {tenth(by['up'][1])}; where they do not, at {tenth(by['up'][0])}.",
        f"The right and the left of one joint differ by {tenth(sides['to_the_sides'][0])} at the median,",
        f"sum to {whole(first['right'])} and {whole(first['left'])} to the sides, {whole(first['up'])} up and {whole(first['down'])} down, or {whole(first_hung)} down with the chevrons.",
        f"What stopped the {runs} runs each way, eight at each of {SERIES['joints']} joints:",
        f"Overlapping bone stops {stop['right'][0]} and {stop['left'][0]} of the runs and the rims all but {stop['right'][3] + stop['left'][3]} of the rest.",
        f"The bones alone would let the joints go {whole(bones['right'][1])} and {whole(bones['left'][1])} in all and the rims alone {whole(rims['right'][1])} and {whole(rims['left'][1])}:",
        f"Bone stops it: {stop['up'][0]} of {runs} runs. The rims alone would let the joints go {whole(rims['up'][1])} in all, and with the bones the sum is {whole(summed['up'][1])}.",
        f"The bones alone would let the joints go {whole(bones['down'][1])} in all, and {SERIES['bones_alone_unstopped']['down']} of their {4 * SERIES['joints']} runs reach 45° with nothing in the way.",
        (f"Bone stops {stop['roll_right'][0]} and {stop['roll_left'][0]} of the runs. From joint 21 to joint 37 no roll is more than {tenth(max(far_rolls))}, and half are {tenth(statistics.median(far_rolls))} or less."
        f" At {len(capped)} joints a roll to the right reaches 45°. Two of them are joints 3 and 4, the two whose vertebrae overlap most at rest: see below."),
        f"No joint behind joint {max(joint for joint, row in enumerate(TABLE['rest'], start=1) if row[0] > 0)} overlaps. The hip part and the first vertebra do not.",
        (f"With the chevrons a bend down stops sooner at {SERIES['fewer_degrees_with_chevrons']['down']} joints, and at the median joint after {tenth(statistics.median([row[1] for row in hung_down]))}"
        f" and not {tenth(median['down'])}. Overlapping bone then stops {sum(row[3] for row in hung_down)} of the {runs} runs down."
        f" To the sides the chevrons take {whole(summed['right'][1] - hung['right'][1])} and {whole(summed['left'][1] - hung['left'][1])} off the sums."),
        f"A bend up comes out larger with the chevrons at {SERIES['more_degrees_with_chevrons']['up']} joints, {whole(hung['up'][1])} in all against {whole(summed['up'][1])}.",
        f"and at {SERIES['more_overlap_with_chevrons']} joints a chevron already overlaps the vertebra in front of it,",
        (f"At {SERIES['overlap_at_rest']} of the {SERIES['joints']} joints the two vertebrae pass through each other as the scan has them:"
        f" at {SERIES['past_the_smaller_allowance_at_rest']} by more than the smaller allowance and at {SERIES['past_the_larger_allowance_at_rest']} by more than the larger."
        f" The most is {percent(share)} of their surface, at joint {worst}."),
        f"where the vertebrae overlap at rest a bend up stops at a median of {tenth(by['up'][1])}, and where they do not at {tenth(by['up'][0])}.",
        f"Joints 3 and 4 roll 45° to the right, and {tenth(TABLE['reach']['roll_left'][2][1])} and {tenth(TABLE['reach']['roll_left'][3][1])} to the left:",
        f"The eight runs of a joint lie {half(spread['up'])} to {half(spread['down'])} apart at the median for a bend, and {half(spread['roll_right'])} to {half(spread['roll_left'])} for a roll.",
        (f"To the sides it is {tenth(sides['to_the_sides'][0])} at the median and {tenth(sides['to_the_sides'][1])} at the most, at joint {sides['to_the_sides'][2]}."
        f" In a roll it is {tenth(sides['rolled'][0])} at the median and {tenth(sides['rolled'][1])} at joint {sides['rolled'][2]}."
        f" The sums of the two sides are {whole(abs(summed['left'][1] - summed['right'][1]))} apart:"),
        f"At joint {close} the nearest pair of marks is {close_share:.2f} of the gap apart.",
        f"whose vertebrae overlap at {SERIES['overlap_at_rest']} joints.",
        f"gave the scanned tail of one Tyrannosaurus {SERIES['joints']} joints, and ended by saying that how far any of them could turn was not measured.",
        f"Three charts of the tail's {SERIES['joints']} joints, numbered from the hip.",
        f"grey where nothing stopped the turn before {TABLE['rule']['cap_deg']:g}°.",
        f"| Way | The bones overlap | The rims close too far | The rims open too far | Nothing before {TABLE['rule']['cap_deg']:g}° |",
        # Every joint but the first lies between two vertebrae, whose surfaces are closed.
        f"both gave the same overlap at rest at all {SERIES['joints'] - 1} joints between closed bones.",
        f"and at joint {SERIES['joints']} nothing stops most turns.",
        f"the tallest {percent(share)} at joint {worst}, nine bars red for more than 0.5%, and none behind joint 33.",
    ]


class PageTest(unittest.TestCase):
    def test_the_title_states_the_tables_figures(self) -> None:
        title, median = PAGE.split("\n", 1)[0], SERIES["median_reach"]
        for said in (
            "# Bones V7 · ",
            (f"each of the scanned tail's {SERIES['joints']} joints turns, at the median, {tenth(median['right'])} to the right, {tenth(median['left'])} to the left,"
            f" {tenth(median['down'])} down, {tenth(median['up'])} up and {tenth(median['roll_right'])} and {tenth(median['roll_left'])} in a roll"),
            "counted with the chevrons the bends down come to less than half",
            "the experiment's limit on the zygapophyses is not applied so bends down and up are too large",
            f"at {SERIES['overlap_at_rest']} joints the scan's two vertebrae already pass through each other before anything is turned",
        ):
            with self.subTest(said=said):
                self.assertIn(said, title)
        self.assertLess(SERIES["with_chevrons_summed"]["down"][1], SERIES["reach_summed"]["down"][1] / 2)

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        for row in (*joint_rows(), *way_rows(), *stop_rows(), *steady_rows()):
            with self.subTest(row=row):
                self.assertIn(row, PAGE)
        # And the page has no row of its own making: every row that begins with a joint's number or a way's name is one of these.
        mine = [line for line in PAGE.splitlines() if re.match(r"\| (\d+|To the|Down|Up|Rolled) ", line)]
        self.assertEqual(sorted(mine), sorted([*joint_rows(), *way_rows(), *stop_rows(), *steady_rows()]))

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_table_holds(self) -> None:
        for figure in figures():
            with self.subTest(figure=figure):
                self.assertIn(figure, PAGE)

    def test_what_the_page_says_of_single_joints_is_so(self) -> None:
        over = [row[0] for row in TABLE["rest"]]
        # No joint behind joint 33 overlaps, the hip part and the first vertebra do not, and nine are past the larger allowance.
        self.assertEqual(max(joint for joint, share in enumerate(over, start=1) if share > 0), 33)
        self.assertEqual(over[0], 0.0)
        self.assertEqual(SERIES["past_the_larger_allowance_at_rest"], 9)
        # Joints 3 and 4 are the two whose vertebrae overlap most, and both roll to the cap one way.
        self.assertEqual(sorted(sorted(range(1, 42), key=lambda joint: over[joint - 1])[-2:]), [3, 4])
        for joint in (3, 4):
            self.assertEqual(TABLE["reach"]["roll_right"][joint - 1][:3], [45.0, 45.0, 45.0])
        # Bends up here over the first 18 vertebrae are within the sauropod's 82° to 108°, and those to a side and down are more than twice its most.
        first = {name: sum(row[1] for row in TABLE["reach"][name][1:18]) for name in WAYS}
        self.assertTrue(SAUROPOD["up"][0] <= first["up"] <= SAUROPOD["up"][1])
        self.assertGreater(min(first["right"], first["left"]), 2 * SAUROPOD["side"][1])
        self.assertGreater(sum(row[1] for row in TABLE["with_chevrons"]["down"][1:18]), 2 * SAUROPOD["down"][1])
        # At the last joint nothing stops most turns.
        self.assertGreaterEqual(sum(1 for name in WAYS if TABLE["reach"][name][-1][6] >= 4), 4)
        # One joint's figure for one side is good to about five degrees.
        self.assertTrue(4.0 <= SERIES["sides_differ"]["to_the_sides"][0] <= 6.0)

    def test_the_rule_the_page_describes_is_the_rule_the_table_was_made_by(self) -> None:
        rule = TABLE["rule"]
        self.assertEqual((rule["step_deg"], rule["runs"], rule["gap_wider_by"], len(TABLE["ways"]), len(rule["marks"])), (0.5, 8, [-0.1, 0.1], 6, 4))
        small, large = (f"{100 * share:g}%" for share in rule["overlap_may_grow_by"])
        tight, loose = (f"{100 * share:g}%" for share in rule["rims_may_close_or_open_by"])
        for said in (
            "A turn goes half a degree at a time, six ways: to the right and the left, down and up, and rolled each way.",
            f"If nothing has stopped it at {rule['cap_deg']:g}° it is stopped there.",
            f"A turn stops when that share has grown by more than an allowance, {small} or {large}, from what it was before the turn.",
            "Four marks are put on each of the two facing centrum ends: at its top, its bottom, its right and its left.",
            f"the share being {tight} or {loose} either way.",
            "each turn is made eight times: with the gap between the two bones a tenth narrower and a tenth wider, the smaller and the larger allowance, and the tighter and the looser rims.",
            "Each joint was bent six ways, and eight times each way",
            f"Fourteen of the {SERIES['joints']}.",
            f"An angle of {rule['cap_deg']:.1f}° means nothing stopped the turn.",
            f"nine bars red for more than {large}",
        ):
            with self.subTest(said=said):
                self.assertIn(said, PAGE)
        self.assertEqual(len(SHOWN), 14)
        self.assertEqual(SERIES["past_the_larger_allowance_at_rest"], 9)

    def test_what_the_page_takes_from_other_studies_is_as_they_give_it(self) -> None:
        for doi in ("10.1093/iob/obab026", "10.1098/rspb.2024.0820", "10.1098/rsos.250851", "10.6084/m9.figshare.14387081.v1"):
            with self.subTest(doi=doi):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi})", PAGE)
        self.assertEqual(TABLE["source"]["tail"]["doi"], "10.6084/m9.figshare.14387081.v1")
        side, up, down = SAUROPOD["side"], SAUROPOD["up"], SAUROPOD["down"]
        self.assertIn(
            f"A study of the first 18 tail vertebrae of a sauropod from its bones alone (Díez Díaz et al. 2025) gives {side[0]}° to {side[1]}° to a side,"
            f" {up[0]}° to {up[1]}° up and {down[0]}° to {down[1]}° down, by where the centre of a joint is put.",
            PAGE,
        )
        self.assertIn("For scale, the 17 joints between the first 18 vertebrae here sum to", PAGE)
        self.assertIn("Set beside it, the bends up here are about as large, and those to the sides and down several times as large.", PAGE)

    def test_what_the_page_says_its_pictures_show_is_what_the_table_holds(self) -> None:
        reach = TABLE["reach"]
        sides = [row[1] for name in ("right", "left") for row in reach[name]]
        self.assertIn("Bars to the sides are mostly 10° to 20°.", PAGE)
        self.assertGreater(sum(1 for mean in sides if 10 <= mean <= 20), len(sides) / 2)
        self.assertIn("Bars up are short and red near the hip and longer behind joint 18;", PAGE)
        near, far = reach["up"][:18], reach["up"][18:]
        self.assertLess(statistics.median(row[1] for row in near), statistics.median(row[1] for row in far) / 2)
        self.assertGreater(sum(row[3] for row in near), 0.9 * 8 * len(near))
        self.assertIn("bars down are longer, mostly blue and amber, with a tick across each where the chevron stops it sooner.", PAGE)
        self.assertGreater(SERIES["median_reach"]["down"], SERIES["median_reach"]["up"])
        self.assertGreater(sum(1 for row in reach["down"] if row[4] + row[5] > row[3] + row[6]), SERIES["joints"] / 2)
        self.assertIn("Rolls are short and red from joint 21 to joint 37, and long or grey at some joints near the hip and at the tip.", PAGE)
        rolls = [row for name in ("roll_right", "roll_left") for row in reach[name][20:37]]
        self.assertGreater(sum(1 for row in rolls if row[3] >= 5), 0.9 * len(rolls))
        self.assertIn("Vertebrae 2 and 3 drawn four times: both from the right side, both from above, vertebra 3 alone from in front and vertebra 2 alone from behind.", PAGE)
        self.assertEqual(SERIES["most_overlap_at_rest"][1], 3)
        self.assertIn("The second picture shows that joint", PAGE)

    def test_what_the_page_names_it_names_the_same_throughout(self) -> None:
        self.assertIn("\n28 December 2026 · One published scan of a hip and tail · Blender 5.2.3 LTS · No bone moved, nothing fitted, nothing published · Specialist review pending\n", PAGE)
        named = {
            r"Brocklehurst and Pierce \((\d+)\)": ("2021", 4),
            r"Angielczyk and Pierce \(?(\d+)\)?": ("2024", 2),
            r"Schulp \((\d+)\)": ("2021", 2),
            r"Díez Díaz (?:et al\.|and others) \(?(\d+)\)?": ("2025", 3),
            r"CC BY (\d+\.\d+)": ("4.0", 2),
            r"BHI (\d+)": ("3033", 2),
            r"RGM\.(\d+)": ("792000", 1),
            r"Blender (\d+\.\d+\.\d+)": ("5.2.3", 2),
            r"`--only ([\d,]+)`": ("1,3,20", 2),
        }
        for pattern, (wanted, times) in named.items():
            with self.subTest(pattern=pattern):
                self.assertEqual(re.findall(pattern, PAGE), [wanted] * times)

    def test_the_pictures_the_page_shows_are_saved_beside_it(self) -> None:
        shown = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["reach.webp", "overlap.webp", "bent.webp"])
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), ["README.md", "bent.webp", "overlap.webp", "range.json", "reach.webp"])

    def test_every_link_of_the_page_to_a_file_leads_to_one(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", PAGE):
            if not target.startswith("http"):
                with self.subTest(target=target):
                    self.assertTrue((FOLDER / target).exists())

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for said in (
            "The limit on the zygapophyses is not applied",
            "No bone is set straight first",
            "has not been tested on such an animal",
            "it is no way a tail was held",
            "Specialist review pending",
            "Not reviewed by a specialist",
            "BHI 3033",
            "It was not run, and none of it is in this repository",
            "it tests nothing here",
        ):
            with self.subTest(said=said):
                self.assertIn(said, PAGE)
        self.assertNotIn("CHECKS_GO_HERE", PAGE)
        self.assertNotRegex(PAGE.lower(), r"\n#+ *(next steps|what comes next|to do)")

    def test_what_the_page_takes_from_the_joints_study_is_what_that_study_says(self) -> None:
        theirs = (ROOT / "docs" / "bones" / "v6" / "README.md").read_text(encoding="utf-8")
        for said in ("16.3°", "39 corners", "../v7/README.md"):
            with self.subTest(said=said):
                self.assertIn(said, theirs)
        self.assertIn("up to 16.3° from parallel", PAGE)
        self.assertIn("the last 39 corners in all", PAGE)

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        median, summed = SERIES["median_reach"], SERIES["reach_summed"]
        medians = f"{tenth(median['right'])} to the right, {tenth(median['left'])} to the left, {tenth(median['down'])} down and {tenth(median['up'])} up"
        sums = ", ".join(whole(summed[name][1]) for name in ("right", "left", "down"))
        quoted = {
            ROOT / "README.md": [
                medians, f"at {SERIES['overlap_at_rest']} of the {SERIES['joints']} joints", "docs/bones/v7/README.md",
                "`just bones-tail-range`", "`just bones-tail-range-check`", "`just bones-tail-range-view`",
            ],
            ROOT / "ROADMAP.md": [
                medians, f"the bends sum to {sums} and {whole(summed['up'][1])}", f"the bends down sum to {whole(SERIES['with_chevrons_summed']['down'][1])}",
                f"at {SERIES['overlap_at_rest']} joints", "docs/bones/v7/README.md",
            ],
        }
        for path, wanted in quoted.items():
            text = path.read_text(encoding="utf-8")
            for one in wanted:
                with self.subTest(path=path.name, one=one):
                    self.assertIn(one, text)

    def test_the_credits_name_the_scan_the_method_and_what_was_only_read(self) -> None:
        mine = [line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if line.startswith("The [tail range study](docs/bones/v7/README.md)")]
        self.assertEqual(len(mine), 1)
        for said in (
            "van Bijlert, van Soest and Schulp (2021)",
            "[doi:10.1093/iob/obab026](https://doi.org/10.1093/iob/obab026)",
            "[AutoBend](https://github.com/katrinajones/AutoBend), published under the GPL-3.0, was read for its definitions and not run",
            "no code, figure or data of theirs is used or copied",
            "[doi:10.1098/rsos.250851](https://doi.org/10.1098/rsos.250851)",
            "The film stays under `build/`, outside the repository.",
        ):
            with self.subTest(said=said):
                self.assertIn(said, mine[0])


if __name__ == "__main__":
    unittest.main()
