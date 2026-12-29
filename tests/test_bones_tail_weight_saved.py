"""The saved table of the tail's weight, and what the pages say of it.

No deposit is read and nothing is swung: the table is held to itself, to
the tables of the studies it reads, and to the pages that tell of it.
"""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_tail_sweep as swept
import bones_tail_weight as tool

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v15"
SAID = {"least": "least", "mean": "mean", "most": "greatest"}
SIDES = ("right", "left")
# How closely a number written with six figures agrees with one worked out again from others written so.
CLOSE = 2e-5


def read(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return found


def whole(value: float) -> int:
    """A number of degrees or kilograms as the pages write it: a half goes up."""
    return math.floor(value + 0.5)


def percent(share: float) -> str:
    return f"{share * 100.0:.4g}%"


def turn(found: dict[str, Any] | None) -> str:
    return "never" if found is None else f"{whole(found['turned_deg'])}°"


class Saved(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read(FOLDER / "weight.json")
        cls.drawn = read(FOLDER / "drawn.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        paths = (("joints", swept.JOINTS), ("sides", swept.SIDES), ("ups", swept.UPS), ("swung", tool.SWUNG), ("weighed", tool.WEIGHED), ("walked", tool.WALKED))
        cls.tables = {name: read(path) for name, path in paths}
        cls.shares = {name: one["share"] for name, one in cls.table["tail"]["tails"].items()}

    def test_it_was_written_from_the_tables_it_names(self) -> None:
        table, tables = self.table, self.tables
        found = ["plan", "published", "animal", "tail", "rest_of_body", "no_tail", "ways", "one_foot", "carried", "steeper", "two_ways_within_m"]
        self.assertEqual(list(table), ["about", "version", "source", *found])
        self.assertEqual((table["version"], table["about"]), (tool.VERSION, tool.ABOUT))
        for name, told in (("tail", tables["joints"]["source"]["tail"]), ("leg", tables["weighed"]["source"])):
            self.assertEqual(table["source"][name], {key: told[key] for key in table["source"][name]})
            self.assertLessEqual({"doi", "file", "bytes", "sha256", "licence"}, set(table["source"][name]))
        self.assertEqual(table["source"]["tables"], {name: one["version"] for name, one in tables.items()})
        self.assertEqual(table["source"]["stance"], f"build/bones/v11/film.npz, the first frame of {tool.STANCE}")

    def test_the_plan_and_the_published_tails_are_the_tools(self) -> None:
        table = self.table
        plan = {"shares_tried": tool.SHARES + 1, "limits": swept.LIMITS, "rows": list(swept.ROWS), "main_row": tool.MAIN, "main_tail": tool.TAIL, "spread": "hull volume"}
        self.assertEqual(table["plan"], plan)
        self.assertEqual(table["published"], tool.PUBLISHED)
        rows = table["published"]["rows"]
        self.assertEqual(self.shares, {"light": min(row[3] for row in rows), "middle": self.shares["middle"], "heavy": max(row[3] for row in rows)})
        # The two rows either side of the middle of eight.
        middle = sorted(row[3] for row in rows)[3:5]
        self.assertAlmostEqual(self.shares["middle"], sum(middle) / 2.0, delta=1e-9)
        self.assertEqual((len(rows), len({row[0] for row in rows})), (8, 4))
        # The page says the two heaviest are both of the leg model's animal.
        self.assertEqual([row[0] for row in sorted(rows, key=lambda row: row[3])[-2:]], ["MOR", "MOR"])
        self.assertIn("MOR 555", table["source"]["leg"]["what"])
        self.assertIn("The two heaviest are both of MOR 555, the animal this leg model is of.", self.page)

    def test_the_animal_is_the_one_the_earlier_studies_stood(self) -> None:
        animal, segments = self.table["animal"], self.tables["weighed"]["weight"]["segments"]
        case = self.tables["walked"]["cases"][tool.CASE]
        self.assertAlmostEqual(animal["total_kg"], sum(one["mass_kg"] for one in segments.values()), delta=1e-6)
        self.assertAlmostEqual(animal["lump_kg"], max(one["mass_kg"] for one in segments.values()), delta=1e-9)
        lines, ends = case["feet"]["lines_z"].values(), case["feet"]["pes_m"]
        across, along = [corner[1] for corner in animal["outline"]], [corner[0] for corner in animal["outline"]]
        np.testing.assert_allclose([min(across), max(across), min(along), max(along)], [min(lines), max(lines), min(ends), max(ends)], atol=CLOSE)
        x, _, z = animal["weight"]
        self.assertAlmostEqual(animal["inside_m"], min(x - min(along), max(along) - x, z - min(across), max(across) - z), delta=CLOSE)
        self.assertAlmostEqual(animal["weight_ahead_of_hips_m"], x - animal["hips"][0], delta=CLOSE)

    def test_the_tails_weight_and_the_rests_make_the_animals(self) -> None:
        table = self.table
        animal, tail = table["animal"], table["tail"]
        held = np.asarray(tail["held"])
        self.assertEqual((tail["parts"], held.shape), (len(self.tables["joints"]["joints"]), (len(self.tables["joints"]["joints"]), 4)))
        self.assertAlmostEqual(float(held[:, 0].sum()), 1.0, delta=CLOSE)
        self.assertAlmostEqual(tail["behind_thirteenth"], float(held[13:, 0].sum()), delta=CLOSE)
        self.assertAlmostEqual(tail["behind_hips_m"], animal["hips"][0] - tail["centre"][0], delta=CLOSE)
        weight, centre = np.asarray(animal["weight"]), np.asarray(tail["centre"])
        for name, share in self.shares.items():
            with self.subTest(tail=name):
                rest, gone = table["rest_of_body"][name], table["no_tail"][name]
                self.assertAlmostEqual(tail["tails"][name]["kg"], share * animal["total_kg"], delta=5e-3)
                self.assertAlmostEqual(rest["kg"] + tail["tails"][name]["kg"], animal["lump_kg"], delta=1e-2)
                self.assertAlmostEqual(rest["ahead_of_hips_m"], rest["centre"][0] - animal["hips"][0], delta=CLOSE)
                np.testing.assert_allclose(gone["weight"], (weight - share * centre) / (1.0 - share), atol=CLOSE)
                self.assertAlmostEqual(gone["moved_m"], gone["weight"][0] - weight[0], delta=CLOSE)
                self.assertAlmostEqual(gone["ahead_of_feet_m"], gone["weight"][0] - max(corner[0] for corner in animal["outline"]), delta=CLOSE)
        # The lump less one tail and with it again is one lump, whichever tail it was.
        lumps = [(table["rest_of_body"][name]["kg"] * np.asarray(table["rest_of_body"][name]["centre"]) + tail["tails"][name]["kg"] * centre) / animal["lump_kg"] for name in self.shares]
        self.assertEqual(table["two_ways_within_m"], tool.SAME)
        for other in lumps[1:]:
            np.testing.assert_allclose(other, lumps[0], atol=CLOSE)

    def test_each_swing_agrees_with_itself_and_with_the_swing_study(self) -> None:
        shares, swung = self.shares, self.tables["swung"]["ways"]
        for name, (_, axis) in swept.WAYS.items():
            self.assertEqual(self.table["ways"][name]["reach_along"], swept.AXES[axis])
            for row in swept.ROWS:
                with self.subTest(way=name, row=row):
                    one, told = self.table["ways"][name][row], swung[name][row]
                    self.assertAlmostEqual(one["turned_deg"], told["turned_deg"], delta=1e-3)
                    self.assertIsNone(one["leg"])
                    end = one["stopped"]
                    if end["by"] == tool.OWN:
                        self.assertAlmostEqual(end["share"], told["meets"]["clear_to_share"], delta=CLOSE)
                    elif end["by"] == tool.LIMIT:
                        self.assertEqual((end["share"], told["meets"]), (1, None))
                    else:
                        self.assertEqual(end["by"], tool.GROUND)
                        # The swing study asked the same ground without the scan's lean, which is worth a few millimetres.
                        self.assertAlmostEqual(end["share"], told["ground"]["walked"]["share"], delta=5e-3)
                    for found in (end, one["farthest"], one["quarter_turn"], one["tip_farthest"]):
                        if found is None:
                            continue
                        self.assertLessEqual(found["share"], end["share"] + CLOSE)
                        self.assertAlmostEqual(found["turned_deg"], found["share"] * one["turned_deg"], delta=2e-3)
                        for tail, way in found["weight_moved_m"].items():
                            np.testing.assert_allclose(way, shares[tail] * np.asarray(found["tail_moved_m"]), atol=CLOSE)
                        self.assertLessEqual(abs(found["tail_moved_m"][axis]), abs(one["farthest"]["tail_moved_m"][axis]) + CLOSE)
                    self.assertAlmostEqual(one["quarter_turn"]["turned_deg"], tool.QUARTER, delta=1e-3)
                    for found in one["leaves_feet"].values():
                        if found is not None:
                            self.assertAlmostEqual(found["turned_deg"], found["share"] * one["turned_deg"], delta=2e-3)
                            self.assertLessEqual(found["share"], end["share"] + CLOSE)
                    if one["tip_farthest"] is not None:
                        self.assertAlmostEqual(one["tip_farthest"]["share"], told["farthest"]["share"], delta=CLOSE)

    def test_the_path_in_the_table_is_the_main_swings(self) -> None:
        for name in swept.WAYS:
            told = self.table["ways"][name]
            path = np.asarray(told["tail_path"])
            with self.subTest(way=name):
                np.testing.assert_array_equal(path[0], 0.0)
                np.testing.assert_allclose(path[1:-1, 0], [tool.EVERY * k / tool.SHARES for k in range(1, len(path) - 1)], atol=CLOSE)
                self.assertAlmostEqual(path[-1, 0], told[tool.MAIN]["stopped"]["share"], delta=CLOSE)
                np.testing.assert_allclose(path[-1, 1:], told[tool.MAIN]["stopped"]["tail_moved_m"], atol=CLOSE)
                # Every joint turns evenly, so the way bends evenly: no place on it stands out from those either side.
                self.assertLess(float(np.abs(np.diff(path[:-1, 1:], n=3, axis=0)).max()), 0.005)

    def reach(self, side: str, share: float, axis: int = 3) -> float:
        """How far to its side, or forward, a share of the main swing carries the tail's weight, between the steps the table holds."""
        path = np.asarray(self.table["ways"][side]["tail_path"])
        return float(np.interp(share, path[:, 0], np.abs(path[:, axis])))

    def test_one_foot_is_reached_where_the_path_reaches_it(self) -> None:
        feet = self.table["one_foot"]
        case = self.tables["walked"]["cases"][tool.CASE]
        lines = list(case["feet"]["lines_z"].values())
        np.testing.assert_allclose([one["lines_apart_m"] for one in feet], [abs(lines[0] - lines[1]), *tool.TRACKS], atol=CLOSE)
        for one in feet:
            self.assertAlmostEqual(one["needs_m"], one["lines_apart_m"] / 2.0, delta=CLOSE)
            for side in SIDES:
                main = self.table["ways"][side][tool.MAIN]
                for tail, share in self.shares.items():
                    with self.subTest(lines=one["lines_apart_m"], side=side, tail=tail):
                        found = one[side][tail]
                        if found is None:
                            self.assertLess(share * abs(main["farthest"]["tail_moved_m"][2]), one["needs_m"])
                            continue
                        self.assertAlmostEqual(found["turned_deg"], found["share"] * main["turned_deg"], delta=2e-3)
                        # Straight lines between every fifth step are within a few millimetres of the way itself.
                        self.assertGreater(share * self.reach(side, found["share"]), one["needs_m"] - 2e-3)
                        self.assertLess(share * self.reach(side, found["share"] - 0.02), one["needs_m"])
                        self.assertAlmostEqual(found["forward_m"], share * self.reach(side, found["share"], 1), delta=2e-3)

    def test_what_is_left_for_the_pelvis_is_the_tables_sum(self) -> None:
        carried, case = self.table["carried"], self.tables["walked"]["cases"][tool.CASE]
        apart = self.table["one_foot"][0]["lines_apart_m"]
        self.assertAlmostEqual(carried["pelvis_m"], case["carried_m"], delta=CLOSE)
        self.assertAlmostEqual(carried["weight_follows"], apart / case["carried_m"], delta=CLOSE)
        for tail, share in self.shares.items():
            left = sum(max(0.0, apart / 2.0 - share * abs(self.table["ways"][side][tool.MAIN]["farthest"]["tail_moved_m"][2])) for side in SIDES)
            self.assertAlmostEqual(carried["with_tail_m"][tail], left / carried["weight_follows"], delta=CLOSE)

    def test_the_steeper_tail_ends_its_swings_where_the_other_does(self) -> None:
        steeper = self.table["steeper"]
        self.assertEqual({key: steeper[key] for key in tool.STEEPER}, tool.STEEPER)
        held = np.asarray(self.table["tail"]["held"])[:, 0] ** steeper["power"]
        self.assertAlmostEqual(float(held[steeper["behind"] :].sum() / held.sum()), steeper["share"], delta=CLOSE)
        self.assertLess(steeper["behind_hips_m"], self.table["tail"]["behind_hips_m"])
        for name in swept.WAYS:
            far = steeper["ways"][name]["farthest"]
            self.assertLessEqual(far["share"], self.table["ways"][name][tool.MAIN]["stopped"]["share"] + CLOSE)
            np.testing.assert_allclose(far["weight_moved_m"]["middle"], self.shares["middle"] * np.asarray(far["tail_moved_m"]), atol=CLOSE)
            self.assertEqual(steeper["ways"][name]["leaves_feet"], {"middle": None})

    def test_what_the_picture_tool_found_is_what_the_table_holds(self) -> None:
        drawn, parts = self.drawn, self.table["tail"]["parts"] + 1
        self.assertEqual((drawn["version"], drawn["faults"]), (self.table["version"], 0))
        self.assertEqual((drawn["tails"], drawn["parts"]), (4, 4 * parts))
        self.assertEqual((drawn["leg_bones"], drawn["dots"], drawn["lines"]), (18, 24, 11))
        # The tail's own way to each side from above, and the animal's over the feet for each of three tails.
        steps = sum(len(self.table["ways"][side]["tail_path"]) for side in SIDES)
        self.assertGreater(drawn["path_marks"], 3 * steps)
        for name in ("side", "above", "feet"):
            self.assertTrue((FOLDER / f"{name}.webp").is_file())
            self.assertIn(f"]({name}.webp)", self.page)

    def test_the_pages_tables_are_the_table(self) -> None:
        table = self.table
        for name, share in self.shares.items():
            rest = table["rest_of_body"][name]
            cells = [name.title(), percent(share), f"{table['tail']['tails'][name]['kg']:,.0f} kg", f"{rest['kg']:,.0f} kg", f"{rest['ahead_of_hips_m']:.2f} m", f"{table['no_tail'][name]['ahead_of_feet_m']:.2f} m"]
            with self.subTest(tail=name):
                self.assertIn("| " + " | ".join(cells) + " |", self.page)
        for name, (_, axis) in swept.WAYS.items():
            for row in swept.ROWS:
                one = table["ways"][name][row]
                far = one["farthest"]
                cells = [f"{name.title()}, {SAID[row]}", turn(one["stopped"]), one["stopped"]["by"], f"{abs(far['tail_moved_m'][axis]):.2f} m", turn(far)]
                cells += [f"{abs(far['weight_moved_m'][tail][axis]):.2f} m" for tail in tool.TAILS]
                with self.subTest(way=name, row=row):
                    self.assertIn("| " + " | ".join(cells) + " |", self.page)
        for one in table["one_foot"]:
            cells = [f"{one['lines_apart_m']:.2f} m", f"{one['needs_m']:.3f} m", *(turn(one[side][tail]) for tail in tool.TAILS for side in SIDES)]
            with self.subTest(lines=one["lines_apart_m"]):
                self.assertIn("| " + " | ".join(cells) + " |", self.page)

    def test_what_the_page_says_is_what_the_table_holds(self) -> None:
        table, drawn, shares = self.table, self.drawn, self.shares
        main = {side: table["ways"][side][tool.MAIN] for side in SIDES}
        far = {side: {tail: abs(way[2]) for tail, way in main[side]["farthest"]["weight_moved_m"].items()} for side in SIDES}
        ahead = {side: main[side]["farthest"]["weight_moved_m"]["middle"][0] for side in SIDES}
        quarter = {side: abs(main[side]["quarter_turn"]["weight_moved_m"]["middle"][2]) for side in SIDES}
        tip = {side: abs(main[side]["tip_farthest"]["weight_moved_m"]["middle"][2]) for side in SIDES}
        animal, tail, gone, steeper, carried = table["animal"], table["tail"], table["no_tail"], table["steeper"], table["carried"]
        needs, apart = table["one_foot"][0]["needs_m"], table["one_foot"][0]["lines_apart_m"]
        leaves = {side: main[side]["leaves_feet"]["heavy"] for side in SIDES}
        self.assertEqual(f"{quarter['right']:.2f}", f"{quarter['left']:.2f}")
        self.assertEqual(f"{tip['right']:.2f}", f"{tip['left']:.2f}")
        self.assertEqual(f"{far['right']['heavy']:.2f}", f"{far['left']['heavy']:.2f}")
        self.assertAlmostEqual(quarter["right"] / needs, 1.0 / 3.0, delta=0.03)
        held = np.asarray(tail["held"])[:, 0]
        # The vertebra behind which the hulls put most nearly the share that paper gives its last three segments.
        nearest = min(range(len(held)), key=lambda k: abs(float(held[k:].sum()) - steeper["share"]))
        hips = self.tables["walked"]["hips"]["scanned_m"]
        said = [
            (f"a tail of {percent(shares['middle'])} of the animal carries the whole Tyrannosaurus's weight {far['right']['middle']:.2f} m to the right or {far['left']['middle']:.2f} m to the left, "
            f"where one foot is {needs:.2f} m away; with no tail the weight would fall {gone['middle']['ahead_of_feet_m']:.2f} m ahead of the feet"),
            f"give the tail between {percent(shares['light'])} and {percent(shares['heavy'])} of the body, with a median of {percent(shares['middle'])}, which is {tail['tails']['middle']['kg']:,.0f} kg here",
            (f"it carries the animal's weight {far['right']['middle']:.2f} m to the right or {far['left']['middle']:.2f} m to the left. The feet's lines are {apart:.2f} m apart, so to stand on one foot the weight has to go {needs:.2f} m. "
            f"The lightest tail carries it {far['right']['light']:.2f} m or {far['left']['light']:.2f} m, and the heaviest {far['right']['heavy']:.2f} m either way"),
            f"with the joints turned {turn(main['right']['farthest'])} and {turn(main['left']['farthest'])} in all",
            f"With the joints turned {whole(tool.QUARTER)}° in all, the middle tail carries the weight {quarter['right']:.2f} m to either side",
            f"once the joints have turned {turn(leaves['right'])} to the right or {turn(leaves['left'])} to the left",
            f"it would leave the weight {gone['middle']['ahead_of_feet_m']:.2f} m ahead of the front of the feet, and between {gone['light']['ahead_of_feet_m']:.2f} m and {gone['heavy']['ahead_of_feet_m']:.2f} m over the three tails",
            f"{abs(main['left']['farthest']['tail_moved_m'][2]):.2f} m to the left and {main['right']['farthest']['tail_moved_m'][2]:.2f} m to the right",
            f"holds {animal['lump_kg']:,.0f} kg of the animal's {animal['total_kg']:,.0f} kg",
            f"the hull round it is of the {tail['parts']} hulls together",
            f"the tail's own mass centre {tail['behind_hips_m']:.2f} m behind the hips",
            f"gave the last three segments of their tail {percent(steeper['share'])} of its mass. By the hulls that much lies behind the {nearest}th vertebra",
            f"The {steeper['behind']}th was chosen",
            f"with its hips {hips:.3f} m apart",
            f"At the tip's farthest the middle tail has carried the animal's weight {tip['right']:.2f} m to either side",
            f"at which its tip is, {turn(main['right']['tip_farthest'])} and {turn(main['left']['tip_farthest'])}",
            f"the middle tail has carried it {ahead['right']:.2f} m or {ahead['left']:.2f} m ahead. The weight starts {max(corner[0] for corner in animal['outline']) - animal['weight'][0]:.3f} m behind the front of the feet",
            f"carried the pelvis {carried['pelvis_m']:.3f} m from side to side",
            f"would still have to be carried {carried['with_tail_m']['light']:.3f} m with the light tail, {carried['with_tail_m']['middle']:.3f} m with the middle one and not at all with the heavy one",
            f"weighed by its hull to the power {steeper['power']:.2f}, so that {percent(steeper['share'])} of the tail lies behind the {steeper['behind']}th vertebra where the hulls put {tail['behind_thirteenth'] * 100.0:.1f}%",
            (f"the tail's own centre is {steeper['behind_hips_m']:.2f} m behind the hips and the middle tail carries the weight {steeper['ways']['right']['farthest']['weight_moved_m']['middle'][2]:.3f} m to the right "
            f"and {-steeper['ways']['left']['farthest']['weight_moved_m']['middle'][2]:.3f} m to the left"),
            f"Swinging {tail['tails']['middle']['kg']:,.0f} kg takes time",
            f"{drawn['tails']} tails of {drawn['parts']} parts, {drawn['leg_bones']} leg bones, {drawn['dots']} dots, {drawn['path_marks']} marks on the weights' paths and {drawn['lines']} lines",
            f"Blender {drawn['blender']} builds the pictures",
        ]
        for one in said:
            with self.subTest(said=one[:60]):
                self.assertIn(one, self.page)

    def test_what_the_page_says_does_not_happen_does_not(self) -> None:
        for name in swept.WAYS:
            for row in swept.ROWS:
                leaves = self.table["ways"][name][row]["leaves_feet"]
                with self.subTest(way=name, row=row):
                    self.assertIsNone(leaves["light"])
                    self.assertIsNone(leaves["middle"])
                    self.assertEqual(leaves["heavy"] is None, name in ("down", "up"))
        self.assertEqual(self.table["carried"]["with_tail_m"]["heavy"], 0)
        # Which limits are used moves the middle tail's reach to a side by less than a centimetre, and which tail more than doubles it.
        for side in SIDES:
            reach = [abs(self.table["ways"][side][row]["farthest"]["weight_moved_m"]["middle"][2]) for row in swept.ROWS]
            self.assertLess(max(reach) - min(reach), 0.01)
        self.assertGreater(self.shares["heavy"], 2.0 * self.shares["light"])
        self.assertIn("The two feet hold the light and the middle tail through every swing tried.", self.page)
        self.assertIn("Swung down or up, no tail does.", self.page)
        self.assertIn("No bone of the tail crosses a bone of a leg in any swing before something else has ended it.", self.page)

    def test_the_trackway_is_the_walking_studys(self) -> None:
        apart = self.tables["walked"]["trackway"]["lines_apart_m"]
        self.assertIn(f"has the lines of its feet about {apart:.2f} m apart", self.page)
        self.assertTrue(self.table["one_foot"][-1]["lines_apart_m"] < apart < self.table["one_foot"][-2]["lines_apart_m"])

    def test_the_other_pages_say_the_same(self) -> None:
        table, shares = self.table, self.shares
        far = {side: {tail: abs(way[2]) for tail, way in table["ways"][side][tool.MAIN]["farthest"]["weight_moved_m"].items()} for side in SIDES}
        needs, gone, carried = table["one_foot"][0]["needs_m"], table["no_tail"]["middle"]["ahead_of_feet_m"], table["carried"]
        front = (ROOT / "README.md").read_text(encoding="utf-8")
        roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
        self.assertIn(
            f"{percent(shares['middle'])} of the animal, carries the whole animal's weight {far['right']['middle']:.2f} m to the right or {far['left']['middle']:.2f} m to the left at most, where one foot is {needs:.2f} m away", front
        )
        self.assertIn(f"With no tail the weight would fall {gone:.2f} m ahead of the feet", front)
        self.assertAlmostEqual(far["right"]["light"] / needs, 0.55, delta=0.05)
        self.assertGreater(far["right"]["heavy"], needs)
        self.assertIn("](docs/bones/v15/README.md) |", front)
        for one in (
            f"A tail of {percent(shares['middle'])} of the animal carries its weight {far['right']['middle']:.2f} m to the right or {far['left']['middle']:.2f} m to the left at most, where one foot is {needs:.2f} m away",
            f"The lightest carries it {far['right']['light']:.2f} m or {far['left']['light']:.2f} m and the heaviest {far['right']['heavy']:.2f} m, past the foot",
            f"Of the {carried['pelvis_m']:.3f} m that walk carried its pelvis, {carried['with_tail_m']['light']:.3f} m, {carried['with_tail_m']['middle']:.3f} m and nothing would be left",
            f"With no tail the weight would fall {gone:.2f} m ahead of the feet",
        ):
            with self.subTest(said=one[:60]):
                self.assertIn(one, roadmap)
        for name in ("v4", "v11", "v14"):
            self.assertIn("[Bones V15](../v15/README.md), added on 29 December 2026", (ROOT / "docs" / "bones" / name / "README.md").read_text(encoding="utf-8"))

    def test_the_recipes_the_page_names_exist(self) -> None:
        recipes = set(re.findall(r"^(bones-[a-z-]+)", (ROOT / "justfile").read_text(encoding="utf-8"), re.MULTILINE))
        self.assertLessEqual(set(re.findall(r"just (bones-[a-z-]+)", self.page)), recipes)


if __name__ == "__main__":
    unittest.main()
