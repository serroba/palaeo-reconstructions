"""The saved table of how far the scanned tail's joints bend with their zygapophyses counted, and what the page says of it.

No scan is read and nothing is bent: the table is held to itself, to the
joints it was found at, to the range study's table it was made from, and
to the page that tells of it.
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

from bones import bend, facets
from bones.table import differing

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v8"
TABLE = json.loads((FOLDER / "facets.json").read_text(encoding="utf-8"))
RANGE = json.loads((ROOT / "docs" / "bones" / "v7" / "range.json").read_text(encoding="utf-8"))
JOINTS = json.loads((ROOT / "docs" / "bones" / "v6" / "tail.json").read_text(encoding="utf-8"))
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
VIEW = (ROOT / "tools" / "bones_tail_facets_view.py").read_text(encoding="utf-8")
SERIES = TABLE["series"]
BENDS = list(facets.BENDS)
SAID = {"down": "Down", "up": "Up"}
GAPS = [row[3] for row in JOINTS["joints"]]
# The joints the page's table of joints shows.
SHOWN = (1, 2, 3, 4, 5, 10, 11, 13, 15, 18, 20, 25, 30, 33, 35, 40)
# What Díez Díaz et al. (2025) give for the first 18 tail vertebrae of a sauropod, summed, in whole degrees: the least and the greatest of their models.
SAUROPOD = {"up": (82, 108), "down": (44, 53)}
# How far four significant figures of each of many rows can put a sum or a mean out.
WITHIN = 0.002


def tenth(value: float) -> str:
    """An angle as the page writes one joint's: to a tenth of a degree, a half going up."""
    return f"{math.floor(10 * value + 0.5) / 10:.1f}°"


def whole(value: float) -> str:
    """An angle as the page writes a sum: to a whole degree, a half going up."""
    return f"{math.floor(value + 0.5):.0f}°"


def half(value: float) -> str:
    return f"{value:.1f}°"


def cm(value: float) -> str:
    """A length as the page writes one: metres as centimetres to a tenth, a half going up."""
    return f"{math.floor(1000 * value + 0.5) / 10:.1f} cm"


def listed(numbers: Any) -> str:
    numbers = [str(number) for number in numbers]
    return numbers[0] if len(numbers) == 1 else ", ".join(numbers[:-1]) + " and " + numbers[-1]


def own(joint: int, mark: Any) -> Any:
    """A mark in its joint's own axes: how far forward of the joint's centre, how far above it and how far to the animal's right."""
    row, axes = JOINTS["joints"][joint - 1], JOINTS["axes"][joint - 1]
    fore, up = np.array(axes[:3]), np.array(axes[3:])
    return (np.array(mark) - np.array(row[:3])) @ np.column_stack([fore, up, np.cross(fore, up)])


def sides(joint: int) -> list[Any]:
    """The rows at rest of the sides of a joint that have a pair of marks."""
    return [side for side in TABLE["rest"][joint - 1] if side is not None]


def most(row: Any) -> str:
    """What stopped most of a joint's runs, as the chart colours its bar: where two stopped as many, the one named first."""
    counts = [int(count) for count in row[3:8]]
    return str(facets.STOPS[counts.index(max(counts))])


def mostly(name: str, stop: str) -> list[int]:
    return [joint for joint, row in enumerate(TABLE["reach"][name], start=1) if most(row) == stop]


def tried() -> dict[str, list[float]]:
    """The sums of each bend with what is near and the least overlap each set lower and higher."""
    return {name: [found["reach_summed"][name] for setting in TABLE["steadiness"].values() for found in setting.values()] for name in BENDS}


def joint_rows() -> list[str]:
    rows = []
    for joint in SHOWN:
        between = "the hip part and vertebra 1" if joint == 1 else f"vertebrae {joint - 1} and {joint}"
        cells = [str(joint), between] + ["none" if side is None else cm(side[0]) for side in TABLE["rest"][joint - 1]]
        cells += [tenth(RANGE["reach"]["down"][joint - 1][1]), tenth(TABLE["reach"]["down"][joint - 1][1]), tenth(TABLE["with_chevrons"]["down"][joint - 1][1])]
        cells += [tenth(RANGE["reach"]["up"][joint - 1][1]), tenth(TABLE["reach"]["up"][joint - 1][1])]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def bend_rows() -> list[str]:
    summed, before, hung, hung_before = (SERIES[key] for key in ("reach_summed", "reach_summed_before", "with_chevrons_summed", "with_chevrons_summed_before"))
    return [
        f"| {SAID[name]} | {tenth(SERIES['median_reach_before'][name])} | {tenth(SERIES['median_reach'][name])} | {whole(before[name][1])} | {whole(summed[name][1])}"
        f" | {half(summed[name][0])} to {half(summed[name][2])} | {whole(hung_before[name][1])} | {whole(hung[name][1])} | {whole(SERIES['facets_alone_summed'][name][1])} |"
        for name in BENDS
    ]


def stop_rows() -> list[str]:
    rows = [f"| {SAID[name]} | " + " | ".join(str(count) for count in SERIES["reach_stopped_by"][name]) + " |" for name in BENDS]
    return rows + [f"| {SAID[name]}, with the chevrons | " + " | ".join(str(count) for count in SERIES["with_chevrons_stopped_by"][name]) + " |" for name in BENDS]


def steady_rows() -> list[str]:
    both, one, none = SERIES["sides_found"]
    summed = SERIES["reach_summed"]
    rows = [f"| As run: near {TABLE['rule']['near']:g}, least {TABLE['rule']['least']:g} | {both} | {one} | {none} | {whole(summed['down'][1])} | {whole(summed['up'][1])} |"]
    for setting, says in (("near", "Near"), ("least", "Least")):
        for value, found in TABLE["steadiness"][setting].items():
            rows.append(f"| {says} {value} | " + " | ".join(str(count) for count in found["sides_found"]) + f" | {whole(found['reach_summed']['down'])} | {whole(found['reach_summed']['up'])} |")
    return rows


def figures() -> list[str]:
    """Every figure the page states in a sentence, as the page writes it."""
    both, one, none = SERIES["sides_found"]
    summed, before, hung, hung_before = (SERIES[key] for key in ("reach_summed", "reach_summed_before", "with_chevrons_summed", "with_chevrons_summed_before"))
    stop, hung_stop = SERIES["reach_stopped_by"], SERIES["with_chevrons_stopped_by"]
    median, median_before = SERIES["median_reach"], SERIES["median_reach_before"]
    alone, differ, by_side = SERIES["facets_alone_summed"], SERIES["sides_differ"], SERIES["summed_by_side"]
    runs, cap = SERIES["runs"], f"{TABLE['rule']['cap_deg']:g}°"
    # The 17 joints between the first 18 vertebrae.
    first = {name: sum(row[1] for row in TABLE["reach"][name][1:18]) for name in BENDS}
    first_was = {name: sum(row[1] for row in RANGE["reach"][name][1:18]) for name in BENDS}
    first_hung = sum(row[1] for row in TABLE["with_chevrons"]["down"][1:18])
    near_hip = {name: [row[1] for joint, row in enumerate(TABLE["reach"][name][:18], start=1) if joint not in SERIES["none_found_at"]] for name in BENDS}
    spread = {name: statistics.median([row[2] - row[0] for row in TABLE["reach"][name]]) for name in BENDS}
    laps = [side[0] for joint in TABLE["rest"] for side in joint if side]
    least_share, least_at = SERIES["least_overlap_at_rest"]
    most_share, most_at = SERIES["greatest_overlap_at_rest"]
    twice = sum(1 for joint in range(18) if RANGE["reach"]["down"][joint][1] > 2 * TABLE["reach"]["down"][joint][1])
    sums = tried()
    return [
        f"a pair on both sides of {both} joints, on one side of {one} and on neither side of {none}.",
        (f"With the limit applied the bends down sum along the tail to {whole(summed['down'][1])} and not {whole(before['down'][1])},"
        f" and the bends up to {whole(summed['up'][1])} and not {whole(before['up'][1])}."),
        f"the bends down sum to {whole(hung['down'][1])} and not {whole(hung_before['down'][1])}.",
        f"At the median a joint bends {tenth(median['down'])} down and not {tenth(median_before['down'])}, and {tenth(median['up'])} up and not {tenth(median_before['up'])}.",
        (f"The zygapophyses stop {stop['down'][3]} of the {runs} runs down and {stop['up'][3]} of those up."
        f" A bend down comes out smaller at {SERIES['fewer_degrees']['down']} joints and a bend up at {SERIES['fewer_degrees']['up']}."),
        (f"the 17 joints between the first 18 vertebrae sum to {whole(first['down'])} down and not {whole(first_was['down'])},"
        f" and to {whole(first['up'])} up and not {whole(first_was['up'])}."),
        (f"Where a pair was found among the first 18 joints, a joint bends {tenth(min(near_hip['down']))} to {tenth(max(near_hip['down']))} down"
        f" and {tenth(min(near_hip['up']))} to {tenth(max(near_hip['up']))} up."),
        f"At {none} joints no pair is found and the limit is not applied at all.",
        f"Here the overlap at rest is whatever the scan's articulation has, {cm(min(laps))} to {cm(max(laps))}, and a joint is let slide by a share of that.",
        f"The joint that bends down least, joint {SERIES['least_reach']['down'][1]} at {tenth(SERIES['least_reach']['down'][0])}, is the joint whose marks overlap least.",
        f"gives {SAUROPOD['down'][0]}° to {SAUROPOD['down'][1]}° down and {SAUROPOD['up'][0]}° to {SAUROPOD['up'][1]}° up, by where the centre of a joint is put.",
        f"The 17 joints between the first 18 vertebrae here now sum to {whole(first['down'])} down, or {whole(first_hung)} with the chevrons, and {whole(first['up'])} up.",
        f"[Bones V7](../v7/README.md) gave {whole(first_was['down'])} down for the same joints.",
        f"A chart of the tail's {SERIES['joints']} joints, numbered from the hip.",
        f"and grey where nothing stopped the bend before {cap}.",
        f"which is amber, and at {twice} of the first 18 the paler bar behind reaches more than twice as far.",
        f"Above the line {len(mostly('up', 'overlap'))} bars are red and {len(mostly('up', 'facets'))} green: joints {listed(mostly('up', 'facets'))}.",
        (f"forward under the hip part and up again in front of it, {whole(hung_before['down'][1])} in all, and the copy bent up coils into a spiral over the tail,"
        f" {whole(hung_before['up'][1])} in all."),
        f"stays behind the hip part, {whole(hung['down'][1])} in all, and the copy bent up is a more open spiral, {whole(hung['up'][1])} in all.",
        f"{runs} runs for each bend in all.",
        f"within {TABLE['rule']['near']:g} of the joint's gap of any of its corners.",
        f"if they overlap along the tail by at least {TABLE['rule']['least']:g} of the gap.",
        f"A pair was found on both sides of {both} joints. It was found on one side only of joints {listed(SERIES['one_found_at'])}, and on neither side of joints {listed(SERIES['none_found_at'])}.",
        (f"The pairs found overlap by {cm(min(laps))} to {cm(max(laps))}: by {least_share:.2f} of the joint's gap at the least, at joint {least_at},"
        f" and {most_share:.2f} at the most, at joint {most_at}."),
        f"Sixteen of the {SERIES['joints']}.",
        f"What stopped the {runs} runs of each bend:",
        f"| Bend | The bones overlap | The rims close too far | The rims open too far | The zygapophyses slide too far | Nothing before {cap} |",
        (f"The zygapophyses stop {stop['down'][3]} of {runs} runs, and most of the runs at {SERIES['stopped_mostly_by_facets']['down']} joints."
        f" The most taken off one joint is {tenth(SERIES['most_taken_off']['down'][0])}, at joint {SERIES['most_taken_off']['down'][1]}."
        f" With the chevrons counted, overlapping bone stops {hung_stop['down'][0]} runs and the zygapophyses {hung_stop['down'][3]}:"),
        (f"Overlapping bone still stops most runs, {stop['up'][0]} of {runs}, and the zygapophyses {stop['up'][3]}, most of the runs at {SERIES['stopped_mostly_by_facets']['up']} joints."
        f" The most taken off one joint is {tenth(SERIES['most_taken_off']['up'][0])}, at joint {SERIES['most_taken_off']['up'][1]}."),
        f"the bends up come out larger with the chevrons, {whole(hung['up'][1])} against {whole(summed['up'][1])}, which is the rule and not the bones.",
        f"With no other limit they let the {both + one} joints that have a pair go {whole(alone['down'][1])} down and {whole(alone['up'][1])} up in all.",
        (f"Of the {4 * (2 * both + one)} runs each way, {SERIES['facets_alone_unstopped']['down']} down and {SERIES['facets_alone_unstopped']['up']} up are never stopped"
        f" and are counted at the {cap} a bend is given up at."),
        (f"the bends down sum to between {whole(min(sums['down']))} and {whole(max(sums['down']))} and the bends up to between {whole(min(sums['up']))} and {whole(max(sums['up']))}."),
        f"The runs of a joint lie {half(spread['down'])} apart at the median for a bend down and {half(spread['up'])} for a bend up.",
        (f"Over the {both} joints with a pair on both sides, the two sides differ by {tenth(differ['down'][0])} at the median for a bend down"
        f" and {tenth(differ['down'][1])} at the most, at joint {differ['down'][2]}."
        f" For a bend up they differ by {tenth(differ['up'][0])} at the median and {tenth(differ['up'][1])} at the most, at joint {differ['up'][2]}."),
        (f"the bends down would sum to {whole(by_side['down'][0])} and the bends up to {whole(by_side['up'][0])}."
        f" With the right first they would sum to {whole(by_side['down'][1])} and {whole(by_side['up'][1])}."),
        f"**{none} joints have no limit.** Joints {listed(SERIES['none_found_at'])} are bent as in [Bones V7](../v7/README.md).",
        f"The sums move by up to {whole(max(abs(found - summed['down'][1]) for found in sums['down']))} down when each is halved or doubled.",
        f"bent each of the scanned tail's {SERIES['joints']} joints by two of the three limits of a published experiment,",
    ]


class TableTest(unittest.TestCase):
    def test_it_is_made_from_the_joints_and_the_turns_of_the_two_studies_before_it(self) -> None:
        self.assertEqual(TABLE["version"], "bones-v8")
        self.assertEqual(TABLE["source"], {"tail": JOINTS["source"]["tail"], "joints": "docs/bones/v6/tail.json", "turns": "docs/bones/v7/range.json"})
        self.assertEqual(TABLE["source"]["tail"], RANGE["source"]["tail"])
        self.assertEqual(SERIES["joints"], len(JOINTS["joints"]))
        self.assertEqual(SERIES["joints"], 41)

    def test_the_rule_is_the_experiments_and_the_two_shares_are_the_modules(self) -> None:
        rule, theirs = TABLE["rule"], RANGE["rule"]
        self.assertEqual((rule["step_deg"], rule["cap_deg"]), (theirs["step_deg"], theirs["cap_deg"]))
        self.assertEqual(rule["gap_wider_by"], theirs["gap_wider_by"])
        self.assertEqual(rule["overlap_may_grow_by"], theirs["overlap_may_grow_by"])
        self.assertEqual(rule["rims_and_facets_may_move_by"], theirs["rims_may_close_or_open_by"])
        self.assertEqual(rule["runs_a_side"], theirs["runs"])
        self.assertEqual((rule["near"], rule["least"]), (facets.NEAR, facets.LEAST))
        self.assertEqual(rule["sides"], [name for name, _ in facets.SIDES])
        self.assertEqual(rule["stops"], list(facets.STOPS))
        self.assertEqual(rule["looked_at_in_order"], {name: list(order) for name, order in facets.ORDER.items()})
        self.assertEqual(TABLE["bends"], [[turn.name, turn.turn, turn.sign, turn.says] for turn in map(facets.way, BENDS)])
        self.assertEqual({key for key in TABLE["about"] if key.endswith("_row")}, {"rest_row", "reach_row", "facets_alone_row", "with_chevrons_row", "by_side_row"})
        # A run with the gap a tenth wider draws the marks that much apart before anything is turned.
        self.assertGreater(rule["least"], max(rule["gap_wider_by"]))

    def test_every_joint_has_a_row_for_each_bend(self) -> None:
        self.assertEqual(len(TABLE["rest"]), 41)
        for kind, width in (("reach", 8), ("with_chevrons", 8), ("facets_alone", 4), ("by_side", 2)):
            self.assertEqual(list(TABLE[kind]), BENDS)
            for name in BENDS:
                with self.subTest(kind=kind, name=name):
                    self.assertEqual(len(TABLE[kind][name]), 41)
                    self.assertEqual({len(row) for row in TABLE[kind][name] if row is not None}, {width})
        for row in TABLE["rest"]:
            self.assertEqual(len(row), 2)
            self.assertEqual({len(side) for side in row if side is not None} - {8}, set())

    def test_a_pair_of_marks_overlaps_by_the_least_and_lies_where_the_rule_puts_it(self) -> None:
        for joint, row in enumerate(TABLE["rest"], start=1):
            for (name, sign), side in zip(facets.SIDES, row, strict=True):
                if side is None:
                    continue
                with self.subTest(joint=joint, side=name):
                    lap, corners, tip, rear = side[0], side[1], own(joint, side[2:5]), own(joint, side[5:8])
                    self.assertGreaterEqual(lap, facets.LEAST * GAPS[joint - 1] * (1 - WITHIN))
                    # A mark's place is kept to four figures of metres, a millimetre where the tail lies metres from where it is measured from.
                    self.assertAlmostEqual(lap, float(tip[0] - rear[0]), delta=2e-3)
                    self.assertEqual(corners, int(corners))
                    self.assertGreaterEqual(corners, 1)
                    # The mark behind is on the process: forward of the joint's centre, above it, and on its own side.
                    self.assertGreater(tip[0], 0)
                    self.assertGreater(tip[1], 0)
                    self.assertGreater(sign * tip[2], 0)

    def test_what_stopped_a_joints_runs_adds_up_to_its_runs(self) -> None:
        for kind in ("reach", "with_chevrons"):
            for name in BENDS:
                for joint, row in enumerate(TABLE[kind][name], start=1):
                    with self.subTest(kind=kind, name=name, joint=joint):
                        self.assertEqual(sum(row[3:8]), 8 * max(len(sides(joint)), 1))
                        self.assertTrue(all(count == int(count) and count >= 0 for count in row[3:8]))
                self.assertEqual(sum(SERIES[f"{kind}_stopped_by"][name]), SERIES["runs"])
        self.assertEqual(SERIES["runs"], 8 * sum(max(len(sides(joint)), 1) for joint in range(1, 42)))

    def test_every_reach_is_a_number_of_half_degrees_within_the_cap(self) -> None:
        cap = TABLE["rule"]["cap_deg"]
        for kind in ("reach", "with_chevrons", "facets_alone"):
            for name in BENDS:
                for joint, row in enumerate(TABLE[kind][name], start=1):
                    if row is None:
                        continue
                    with self.subTest(kind=kind, name=name, joint=joint):
                        least, mean, greatest = row[:3]
                        self.assertEqual((2 * least) % 1, 0)
                        self.assertEqual((2 * greatest) % 1, 0)
                        self.assertLessEqual(0, least)
                        self.assertLessEqual(least, mean)
                        self.assertLessEqual(mean, greatest)
                        self.assertLessEqual(greatest, cap)

    def test_no_joint_bends_further_than_it_did_with_the_facets_not_looked_at(self) -> None:
        for kind in ("reach", "with_chevrons"):
            for name in BENDS:
                for joint, (now, then) in enumerate(zip(TABLE[kind][name], RANGE[kind][name], strict=True), start=1):
                    with self.subTest(kind=kind, name=name, joint=joint):
                        for column in range(3):
                            self.assertLessEqual(now[column], then[column])
                        # Nothing stops fewer of a joint's runs than it did, counted by the side.
                        self.assertLessEqual(now[7], then[6] * max(len(sides(joint)), 1))

    def test_a_joint_with_no_pair_has_the_range_studys_own_row(self) -> None:
        self.assertEqual(SERIES["none_found_at"], [joint for joint in range(1, 42) if not sides(joint)])
        self.assertEqual(SERIES["one_found_at"], [joint for joint in range(1, 42) if len(sides(joint)) == 1])
        for joint in SERIES["none_found_at"]:
            for name in BENDS:
                with self.subTest(joint=joint, name=name):
                    for kind in ("reach", "with_chevrons"):
                        then = RANGE[kind][name][joint - 1]
                        self.assertEqual(TABLE[kind][name][joint - 1], [*then[:6], 0, then[6]])
                    self.assertIsNone(TABLE["facets_alone"][name][joint - 1])
                    self.assertEqual(TABLE["by_side"][name][joint - 1], [None, None])

    def test_a_joints_reach_is_the_mean_of_its_sides_and_no_more_than_its_facets_alone_allow(self) -> None:
        for name in BENDS:
            for joint in range(1, 42):
                found = TABLE["rest"][joint - 1]
                by_side, reach, alone = (TABLE[kind][name][joint - 1] for kind in ("by_side", "reach", "facets_alone"))
                with self.subTest(name=name, joint=joint):
                    self.assertEqual([side is None for side in by_side], [side is None for side in found])
                    self.assertEqual(alone is None, not sides(joint))
                    if alone is None:
                        continue
                    self.assertAlmostEqual(reach[1], statistics.mean(side for side in by_side if side is not None), delta=WITHIN * max(1.0, reach[1]))
                    # A run with every limit goes no further than the same run with the facets the only limit.
                    for column in range(3):
                        self.assertLessEqual(reach[column], alone[column] * (1 + WITHIN))
                    self.assertLessEqual(alone[3], 4 * len(sides(joint)))
                    self.assertEqual(alone[2] == TABLE["rule"]["cap_deg"], alone[3] > 0)

    def test_the_summary_is_what_the_arithmetic_makes_of_the_rows(self) -> None:
        rows = {kind: TABLE[kind] for kind in (*facets.KINDS, "by_side")}
        before = {kind: {name: RANGE[kind][name] for name in BENDS} for kind in ("reach", "with_chevrons")}
        self.assertIsNone(differing(facets.along(TABLE["rest"], rows, before, GAPS), SERIES, within=WITHIN))

    def test_what_it_was_before_is_the_range_studys_table(self) -> None:
        for kind in ("reach", "with_chevrons"):
            for name in BENDS:
                with self.subTest(kind=kind, name=name):
                    self.assertIsNone(differing(SERIES[f"{kind}_summed_before"][name], RANGE["series"][f"{kind}_summed"][name], within=WITHIN))
        self.assertIsNone(differing(SERIES["median_reach_before"], {name: RANGE["series"]["median_reach"][name] for name in BENDS}, within=WITHIN))

    def test_the_shares_the_marks_are_found_with_are_each_tried_lower_and_higher(self) -> None:
        self.assertEqual({setting: [float(value) for value in found] for setting, found in TABLE["steadiness"].items()}, {setting: list(values) for setting, values in facets.TRIED.items()})
        for setting, values in facets.TRIED.items():
            self.assertLess(values[0], TABLE["rule"][setting])
            self.assertGreater(values[1], TABLE["rule"][setting])
            for value, found in TABLE["steadiness"][setting].items():
                with self.subTest(setting=setting, value=value):
                    self.assertEqual(sum(found["sides_found"]), SERIES["joints"])
                    for name in BENDS:
                        self.assertLess(found["reach_summed"][name], SERIES["reach_summed_before"][name][1])
        # A lower least overlap leaves more pairs, and a higher one fewer.
        lower, higher = (TABLE["steadiness"]["least"][f"{value:g}"]["sides_found"] for value in facets.TRIED["least"])
        self.assertLess(lower[2], SERIES["sides_found"][2])
        self.assertGreater(higher[2], SERIES["sides_found"][2])


class PageTest(unittest.TestCase):
    def test_the_title_states_the_tables_figures(self) -> None:
        title = PAGE.split("\n", 1)[0]
        both, one, none = SERIES["sides_found"]
        summed, before = SERIES["reach_summed"], SERIES["reach_summed_before"]
        for said in (
            "# Bones V8 · ",
            "on marks found from the bones and not placed by hand",
            f"the scanned tail's bends down sum to {whole(summed['down'][1])} and not {whole(before['down'][1])}, and its bends up to {whole(summed['up'][1])} and not {whole(before['up'][1])}",
            f"with the chevrons counted the bends down sum to {whole(SERIES['with_chevrons_summed']['down'][1])}",
            f"the zygapophyses stop {SERIES['reach_stopped_by']['down'][3]} of {SERIES['runs']} runs down",
            f"a pair of marks is found on both sides of {both} joints, on one side of {one} and on neither side of {none}",
            "near the hip the marks are the least sure",
            "the overlap they are measured from is the scan's and not that of a pose set straight",
        ):
            with self.subTest(said=said):
                self.assertIn(said, title)

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        wanted = [*joint_rows(), *bend_rows(), *stop_rows(), *steady_rows()]
        for row in wanted:
            with self.subTest(row=row):
                self.assertIn(row, PAGE)
        # And the page has no row of its own making: every row that begins with a joint's number, a bend's name or a setting is one of these.
        mine = [line for line in PAGE.splitlines() if re.match(r"\| (\d+|Down|Up|As run|Near|Least)[ ,:]", line)]
        self.assertEqual(sorted(mine), sorted(wanted))

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_table_holds(self) -> None:
        for figure in figures():
            with self.subTest(figure=figure):
                self.assertIn(figure, PAGE)

    def test_what_the_page_says_of_the_joints_behind_the_thirteenth_vertebra_is_what_the_tables_hold(self) -> None:
        # The scan's authors report no pronounced zygapophyseal joints behind about the 13th caudal: joints 14 to 41 here, if the numbering is theirs.
        summed = SERIES["reach_summed"]
        for name in BENDS:
            self.assertAlmostEqual(sum(row[1] for row in TABLE["reach"][name]), summed[name][1], delta=41 * WITHIN)
        behind = {name: sum(row[1] for row in TABLE["reach"][name][13:]) for name in BENDS}
        left_off = {name: sum(row[1] for row in TABLE["reach"][name][:13]) + sum(row[1] for row in RANGE["reach"][name][13:]) for name in BENDS}
        self.assertIn(
            f"Those joints give {whole(behind['down'])} of the {whole(summed['down'][1])} down and {whole(behind['up'])} of the {whole(summed['up'][1])} up."
            f" With the limit left off them the sums would be {whole(left_off['down'])} down and {whole(left_off['up'])} up.",
            PAGE,
        )
        self.assertIn("the limit is applied at joints 14 to 41 to processes that may never have met as a joint", PAGE)
        self.assertIn("which was not checked", PAGE)
        for name in BENDS:
            self.assertGreater(left_off[name], summed[name][1])
            self.assertLess(left_off[name], SERIES["reach_summed_before"][name][1])

    def test_what_the_page_says_of_the_joint_that_bends_least_is_so(self) -> None:
        least_share, least_at = SERIES["least_overlap_at_rest"]
        laps = {(joint, side[0]) for joint in range(1, 42) for side in sides(joint)}
        self.assertEqual(SERIES["least_reach"]["down"][1], least_at)
        self.assertEqual(min(laps, key=lambda found: found[1])[0], least_at)
        self.assertAlmostEqual(least_share, min(lap / GAPS[joint - 1] for joint, lap in laps), delta=WITHIN)

    def test_what_the_page_says_of_single_joints_by_eye_is_what_the_marks_come_to(self) -> None:
        # Where a side's mark in front lies across the middle of the joint from its own process.
        across: dict[int, float] = {}
        for joint, row in enumerate(TABLE["rest"], start=1):
            for (_, sign), side in zip(facets.SIDES, row, strict=True):
                if side is not None and sign * own(joint, side[5:8])[2] < 0:
                    across[joint] = max(across.get(joint, 0.0), abs(float(own(joint, side[5:8])[2])))
        self.assertIn(f"At joints {listed(sorted(across))} one side's mark in front lies across the middle from its own process, by {cm(max(across.values()))} at the most:", PAGE)
        self.assertLess(max(across), 13)
        # Joint 2, left: the mark in front lies to the side of the mark behind, as far back and as high as the right side's.
        left, right = TABLE["rest"][1]
        aside = abs(float(own(2, left[5:8])[2] - own(2, left[2:5])[2]))
        down = TABLE["by_side"]["down"][1]
        self.assertIn(f"- **Joint 2, left.** The mark in front lies {cm(aside)} to the side of the mark behind, on another part of the bone.", PAGE)
        self.assertIn("and at joint 2 one is on another part of the bone.", PAGE)
        self.assertIn(f"The two sides give {tenth(down[0])} and {tenth(down[1])} down.", PAGE)
        self.assertLess(float(np.abs(own(2, left[5:8])[:2] - own(2, right[5:8])[:2]).max()), 0.005)
        self.assertGreater(aside, 5 * abs(float(own(2, right[5:8])[2] - own(2, right[2:5])[2])))
        # Joint 3: the process found is much of the front of the arch, and its overlaps are the largest near the hip.
        left, right = TABLE["rest"][2]
        self.assertIn(f"- **Joint 3.** The process found has {left[1]} corners on the left and {right[1]} on the right, much of the front of the arch, and the overlaps, {cm(left[0])} and {cm(right[0])}, are the largest near the hip.", PAGE)
        near_hip = [side[0] for joint in range(1, 19) for side in sides(joint)]
        self.assertEqual(sorted(near_hip)[-2:], sorted([left[0], right[0]]))
        self.assertEqual(sorted(side[1] for joint in range(1, 42) for side in sides(joint))[-2:], sorted([left[1], right[1]]))
        # Joint 18: shorter on the right, by both marks.
        left, right = TABLE["rest"][17]
        tips, rears = [float(own(18, side[2:5])[0]) for side in (left, right)], [float(own(18, side[5:8])[0]) for side in (left, right)]
        down = TABLE["by_side"]["down"][17]
        self.assertIn(
            f"- **Joint 18.** The marks overlap by {cm(right[0])} on the right and {cm(left[0])} on the left. On the right the process of the vertebra behind reaches about {100 * (tips[0] - tips[1]):.0f} cm less far forward,"
            f" and the mark in front lies about {100 * (rears[1] - rears[0]):.0f} cm less far back. The right side bends {tenth(down[1])} down and the left {tenth(down[0])}.",
            PAGE,
        )
        self.assertGreater(tips[0], tips[1])
        self.assertGreater(rears[1], rears[0])
        # Joint 1: a pair on the left alone, against the hip part.
        self.assertIn("- **Joint 1.** The bone in front is the hip part, which is the sacrum and the pelvis in one surface. A pair is found on the left alone,", PAGE)
        self.assertEqual([side is None for side in TABLE["rest"][0]], [False, True])
        # What was seen by eye is said of the same joints wherever it is said: joint 13, with no pair, lies between the two stretches,
        # and every mark that lies across the middle is in the nearer one.
        self.assertIn("From joint 14 back they sit where a reader would put them.", PAGE)
        self.assertIn("- **From joint 14 back.** The vertebra behind sends a long process forward on each side,", PAGE)
        self.assertIn("- **Joints 2 to 12.** The processes are short and stout and stand between tall spines.", PAGE)
        self.assertTrue(all(2 <= joint <= 12 for joint in across))
        # Joint 13 keeps the range study's figure, and its neighbours do not.
        reach = TABLE["reach"]["down"]
        self.assertIn(f"Its neighbours bend {tenth(reach[11][1])} and {tenth(reach[13][1])} down and it bends {tenth(reach[12][1])}, as in [Bones V7](../v7/README.md).", PAGE)
        self.assertEqual(reach[12][:3], RANGE["reach"]["down"][12][:3])
        self.assertIn(13, SERIES["none_found_at"])
        self.assertIn("- **Joints with none.** At joint 13 what reaches forward over the joint is one corner on the left and three on the right,", PAGE)
        self.assertIn("At joints 39 and 41 no corner of the vertebra behind reaches forward over the joint, and at joint 40 the marks overlap by less than the least.", PAGE)
        self.assertIn("The last vertebrae have few triangles: the last has 39 corners in all.", PAGE)
        self.assertIn("The last vertebrae have few triangles: the last has 39 corners", (ROOT / "docs" / "bones" / "v6" / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(SERIES["none_found_at"], [13, 39, 40, 41])
        # Halve the least and joint 13 has a pair on both sides: two more joints have both, and two fewer have none.
        halved = TABLE["steadiness"]["least"]["0.125"]["sides_found"]
        self.assertEqual((halved[0] - SERIES["sides_found"][0], SERIES["sides_found"][2] - halved[2]), (2, 2))

    def test_what_the_page_says_its_pictures_show_is_what_the_table_holds(self) -> None:
        # The first picture: the twelve joints the tool draws, and which of their sides have no pair.
        shown = [int(number) for number in re.search(r'^SHOWN = "([\d,]+)"$', VIEW, re.MULTILINE).group(1).split(",")]  # type: ignore[union-attr]
        self.assertEqual(len(shown), 12)
        self.assertIn("Twelve joints of the tail, each drawn twice from the side with the hip to the right: its right side above and its left side, mirrored, below.", PAGE)
        rest = TABLE["rest"]
        no_right = [joint for joint in shown if rest[joint - 1][1] is None and rest[joint - 1][0] is not None]
        no_left = [joint for joint in shown if rest[joint - 1][0] is None and rest[joint - 1][1] is not None]
        neither = [joint for joint in shown if not sides(joint)]
        self.assertIn(f"The right side of joints {listed(no_right)}, the left side of joint {listed(no_left)} and both sides of joints {listed(neither)} have no balls and say no pair.", PAGE)
        self.assertEqual(len(no_left), 1)
        self.assertIn("At joints 3 and 7, near the hip, the two balls sit close together between tall spines. From joint 18 back the red ball sits at the tip of a long finger of bone", PAGE)
        self.assertTrue({3, 7, 18} <= set(shown))
        self.assertTrue(all(len(sides(joint)) == 2 for joint in (3, 7, 18)))
        # The second: what colour each bar is.
        self.assertEqual(mostly("down", "facets"), [joint for joint in range(1, 21) if joint != 13] + [26, 27, 29, 30, 31, 33, 34, 35])
        self.assertEqual(mostly("down", "stretched"), [13, 21, 22, 23, 24, 25, 28, 32, 36])
        self.assertEqual(mostly("down", "squeezed"), [37, 38])
        self.assertEqual(mostly("down", "nothing"), [39, 40, 41])
        self.assertIn("Below the line the bars of joints 1 to 20 are green, all but joint 13's, which is amber,", PAGE)
        self.assertIn("From joint 21 to joint 36 the bars below the line are longer, and amber or green; joints 37 and 38 are blue and the last three grey.", PAGE)
        self.assertIn("A tick across each bar below the line marks the same bend with the chevron counted.", PAGE)
        self.assertEqual(len(mostly("down", "facets")), SERIES["stopped_mostly_by_facets"]["down"])
        self.assertEqual(len(mostly("up", "facets")), SERIES["stopped_mostly_by_facets"]["up"])
        near, far = ([TABLE["reach"]["down"][joint - 1][1] for joint in joints] for joints in (range(1, 21), range(21, 37)))
        self.assertLess(statistics.median(near), statistics.median(far) / 3)
        # The third: the tails are bent with the chevrons counted, and the one with the zygapophyses looked at turns through less than a circle going down.
        hung, hung_before = SERIES["with_chevrons_summed"], SERIES["with_chevrons_summed_before"]
        self.assertGreater(hung_before["down"][1], 360)
        self.assertLess(hung["up"][1], hung_before["up"][1])

    def test_the_rule_the_page_describes_is_the_rule_the_table_was_made_by(self) -> None:
        rule = TABLE["rule"]
        self.assertEqual(rule["rims_and_facets_may_move_by"], [0.45, 0.55])
        self.assertIn("The share is the one the same run holds the rims to, 45% or 55%, as the authors vary the two together.", PAGE)
        self.assertEqual(rule["gap_wider_by"], [-0.1, 0.1])
        self.assertIn("with the gap between the bones a tenth narrower and a tenth wider, the smaller and the larger allowance for overlapping bone, and the tighter and the looser share.", PAGE)
        self.assertEqual(rule["runs_a_side"], 8)
        self.assertIn("Each side with a pair of marks is run eight times,", PAGE)
        self.assertIn("A joint with a pair on both sides has sixteen runs, and a joint with none keeps its eight runs of the other two limits:", PAGE)
        self.assertEqual(rule["looked_at_in_order"]["down"].index("facets"), 1)
        self.assertEqual(rule["looked_at_in_order"]["up"].index("facets"), 3)
        self.assertIn("in a bend down the zygapophyses before the rims, and in a bend up after them.", PAGE)
        self.assertIn("The least must be more than a tenth:", PAGE)
        self.assertEqual((facets.way("down").says, facets.way("up").says), ("the tip drops", "the tip lifts"))
        self.assertEqual(bend.STEP, rule["step_deg"])

    def test_what_the_page_takes_from_other_studies_is_as_they_give_it(self) -> None:
        theirs = (ROOT / "docs" / "bones" / "v7" / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"{SAUROPOD['up'][0]}° to {SAUROPOD['up'][1]}° up and {SAUROPOD['down'][0]}° to {SAUROPOD['down'][1]}° down, by where the centre of a joint is put.", theirs)
        self.assertIn("A study of the first 18 tail vertebrae of a sauropod from its bones alone (Díez Díaz et al. 2025) gives", theirs)
        self.assertIn("For scale, a study of the first 18 tail vertebrae of a sauropod from its bones alone (Díez Díaz et al. 2025) gives", PAGE)
        for doi in ("10.1093/iob/obab026", "10.1098/rspb.2024.0820", "10.1098/rsos.250851", "10.6084/m9.figshare.14387081.v1"):
            with self.subTest(doi=doi):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi})", PAGE)
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi})", theirs)
        self.assertEqual(TABLE["source"]["tail"]["doi"], "10.6084/m9.figshare.14387081.v1")
        self.assertIn("**The limit on the zygapophyses is not applied.**", theirs)
        self.assertIn("- **The limit on the zygapophyses has since been applied.** [Bones V8](../v8/README.md)", theirs)
        self.assertIn("Its figures are not how far a tail bent either: see its limits.", theirs)

    def test_what_the_page_names_it_names_the_same_throughout(self) -> None:
        self.assertIn("\n28 December 2026 · One published scan of a hip and tail · No bone bent again, nothing fitted, nothing published · Specialist review pending\n", PAGE)
        named = {
            r"Brocklehurst and Pierce \((\d+)\)": ("2021", 3),
            r"Angielczyk and Pierce \(?(\d+)\)?": ("2024", 1),
            r"Schulp \((\d+)\)": ("2021", 2),
            r"Díez Díaz (?:et al\.|and others) \(?(\d+)\)?": ("2025", 2),
            r"CC BY (\d+\.\d+)": ("4.0", 2),
            r"BHI (\d+)": ("3033", 2),
            r"RGM\.(\d+)": ("792000", 1),
            r"Blender (\d+\.\d+\.\d+)": ("5.2.3", 1),
        }
        for pattern, (wanted, times) in named.items():
            with self.subTest(pattern=pattern):
                self.assertEqual(re.findall(pattern, PAGE), [wanted] * times)

    def test_the_pictures_the_page_shows_are_saved_beside_it(self) -> None:
        shown = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["marks.webp", "reach.webp", "bent.webp"])
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), ["README.md", "bent.webp", "facets.json", "marks.webp", "reach.webp"])

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", PAGE):
            if not target.startswith("http"):
                with self.subTest(target=target):
                    self.assertTrue((FOLDER / target).exists())
        headings = {re.sub(r"[^a-z0-9 -]", "", line.lstrip("# ").lower()).replace(" ", "-") for line in PAGE.splitlines() if line.startswith("## ")}
        inside = re.findall(r"\]\(#([^)]+)\)", PAGE)
        self.assertEqual(sorted(set(inside)), ["how-steady-the-answer-is", "the-marks-by-eye"])
        for anchor in inside:
            with self.subTest(anchor=anchor):
                self.assertIn(anchor, headings)

    def test_the_commands_the_page_gives_are_recipes(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        for command in ("just bones-tail-range --verify --sweeps build/bones/v7/sweeps.npz", "just bones-tail-facets", "just bones-tail-facets-view --publish docs/bones/v8 --every --film"):
            with self.subTest(command=command):
                self.assertIn(f"```bash\n{command}\n```", PAGE)
                self.assertIn(f"\n{command.split()[1]} *FLAGS:\n", recipes)
        self.assertIn("    {{ PYTHON }} -I tools/bones_tail_facets.py {{ FLAGS }}\n", recipes)
        self.assertIn("    {{ HEADLESS }} tools/bones_tail_facets_view.py -- {{ FLAGS }}\n", recipes)
        for flag in ('"--sweeps"', '"--verify"'):
            self.assertIn(flag, (ROOT / "tools" / "bones_tail_range.py").read_text(encoding="utf-8"))
        for flag in ('"--publish"', '"--every"', '"--film"'):
            self.assertIn(flag, VIEW)

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for said in (
            "The marks are found, not placed",
            "No bone is set straight first",
            "has not been tested on such an animal",
            "it is no way a tail was held",
            "Specialist review pending",
            "Not reviewed by a specialist",
            "Nobody who knows these bones has placed or checked a mark",
            "A short process and a broken one cannot be told apart",
            "come from no source",
            "BHI 3033",
            "It was not run, and none of it is in this repository",
            "it tests nothing here",
            "It could not be checked by eye",
        ):
            with self.subTest(said=said):
                self.assertIn(said, PAGE)
        self.assertNotIn("CHECKS_PARAGRAPH", PAGE)
        self.assertNotIn("PENDING", PAGE)
        self.assertNotRegex(PAGE.lower(), r"\n#+ *(next steps|what comes next|to do)")

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        both, one, none = SERIES["sides_found"]
        summed, before, hung, hung_before = (SERIES[key] for key in ("reach_summed", "reach_summed_before", "with_chevrons_summed", "with_chevrons_summed_before"))
        stop, sums = SERIES["reach_stopped_by"], tried()
        down = f"{whole(summed['down'][1])} and not {whole(before['down'][1])}"
        up = f"{whole(summed['up'][1])} and not {whole(before['up'][1])}"
        quoted = {
            ROOT / "README.md": [
                f"the bends down sum along the tail to {down} and the bends up to {up}, and with the chevrons counted the bends down sum to {whole(hung['down'][1])}.",
                f"A pair of marks is found on both sides of {both} of the {SERIES['joints']} joints, on one side of {one} and on neither side of {none}.",
                "docs/bones/v8/README.md", "`just bones-tail-facets`", "`just bones-tail-facets-view`", "`bones-tail-range --sweeps`",
            ],
            ROOT / "ROADMAP.md": [
                f"a pair on both sides of {both} joints, on one side of {one} and on neither side of {none}.",
                f"{SERIES['runs']} runs for each bend",
                f"The bends down now sum along the tail to {down}, and the bends up to {up}.",
                f"With the chevrons counted the bends down sum to {whole(hung['down'][1])} and not {whole(hung_before['down'][1])}.",
                f"At the median a joint bends {tenth(SERIES['median_reach']['down'])} down and {tenth(SERIES['median_reach']['up'])} up.",
                f"The zygapophyses stop {stop['down'][3]} of the {SERIES['runs']} runs down and {stop['up'][3]} of those up.",
                f"the bends down sum to between {whole(min(sums['down']))} and {whole(max(sums['down']))}.",
                "docs/bones/v8/README.md",
            ],
        }
        for path, wanted in quoted.items():
            text = path.read_text(encoding="utf-8")
            for one_said in wanted:
                with self.subTest(path=path.name, one=one_said):
                    self.assertIn(one_said, text)

    def test_the_credits_name_the_scan_the_method_and_what_was_only_read(self) -> None:
        mine = [line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if line.startswith("The [tail facets study](docs/bones/v8/README.md)")]
        self.assertEqual(len(mine), 1)
        for said in (
            "van Bijlert, van Soest and Schulp (2021)",
            "[doi:10.1093/iob/obab026](https://doi.org/10.1093/iob/obab026)",
            "[AutoBend](https://github.com/katrinajones/AutoBend), published under the GPL-3.0, was read for its definitions and not run",
            "no code, figure or data of theirs is used or copied",
            "[doi:10.1098/rsos.250851](https://doi.org/10.1098/rsos.250851)",
            "The film and the sheets of every joint stay under `build/`, outside the repository.",
        ):
            with self.subTest(said=said):
                self.assertIn(said, mine[0])
        annotated = (ROOT / "REUSE.toml").read_text(encoding="utf-8")
        self.assertIn('path = ["docs/bones/v8/*.json", "docs/bones/v8/*.webp"]', annotated)


if __name__ == "__main__":
    unittest.main()
