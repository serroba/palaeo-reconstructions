"""The saved tables of the leg weighed over its planted feet, and every figure its page states.

Nothing is read from the archive here, and neither the solver nor Blender is
run: the archive is not in the repository. These tests read the two tables
saved beside the page and check that they hang together, that they stand on
the standing study before them, and that each row and each figure on the
page is what the tables hold.
"""

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs" / "bones" / "v4"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
FOLD = ("hip_extension", "knee_angle", "ankle_angle", "mtp_angle", "phalanx_angle")
SIDEWAYS = ("toe_roll", "knee_varus", "hip_abduction", "hip_rotation")
SEGMENTS = ("femur", "tibiotarsus", "meta", "phalanx1", "pes")
POSES = {
    "rest": "As the file rests it",
    "steadiest": "Folded, the weight over the middle of the feet",
    "lowest": "As low as the hips go",
    "forward_edge": "The farthest forward",
    "back_edge": "The farthest back on the part of the toes always down",
    "back_edge_flat": "The farthest back, toes flat",
    "too_far": "The standing study's hips forward",
}
# The standing study's named poses with the hips over the feet, and the two with the hips far from them.
OVER = ("rest", "folded", "nearest_rest", "low", "lowest_in_plane", "lowest")
MARKS = {"#": "every_pose", "o": "some_pose_on_pes", "f": "only_toes_flat", "-": "no_pose"}


def degrees(value: float, places: int = 1) -> str:
    return f"{value:.{places}f}°".replace("-", "−")


def metres(length: float, places: int = 3) -> str:
    return f"{length:.{places}f} m".replace("-", "−")


def micrometres(length: float) -> str:
    return f"{1e6 * length:.2g}"


def thousands(count: float) -> str:
    return f"{count:,.0f}"


def moved(by: list[float]) -> str:
    parts = [f"{metres(abs(by[0]))} {'forward' if by[0] > 0 else 'back'}"] if by[0] else []
    parts += [f"{metres(abs(by[1]))} {'up' if by[1] > 0 else 'down'}"] if by[1] else []
    return ", ".join(parts) or "not moved"


def falls(forward: float) -> str:
    """Where the weight falls, from the front of the feet."""
    return f"{metres(abs(forward))} {'ahead of' if forward > 0 else 'behind'} it"


def inside(by: float) -> str:
    return metres(by) if by >= 0 else f"outside, by {metres(-by)}"


def touched(pose: dict[str, Any]) -> str:
    return f"{metres(-pose['covers'][0])}{', toes flat' if pose['toes_flat'] else ''}"


def mass_rows(table: dict[str, Any]) -> list[str]:
    weight = table["weight"]
    rows = [f"| `pelvis` | {thousands(weight['segments']['pelvis']['mass_kg'])} kg | one | {100 * weight['segments']['pelvis']['mass_kg'] / weight['total_kg']:.1f}% |"]
    for name in SEGMENTS:
        mass = weight["segments"][name]["mass_kg"]
        rows.append(f"| `{name}` | {thousands(mass)} kg | one in each leg | {100 * 2 * mass / weight['total_kg']:.1f}% |")
    return rows


def edge_rows(table: dict[str, Any]) -> list[str]:
    edges = table["edges"]
    own = edges["at_own_height"]
    return [
        f"| Forward | the folded height | the part of the toes that is always down | {metres(own['forward']['on_pes'])} | {metres(own['forward']['reach_m'])} |",
        f"| Back | the folded height | the part of the toes that is always down | {metres(own['back']['on_pes'])} | {metres(own['back']['reach_m'])} |",
        f"| Back | the folded height | the toes, kept flat | {metres(own['back']['toes_flat'])} | {metres(own['back']['reach_m'])} |",
        f"| Straight down | rest | the part of the toes that is always down | {metres(edges['down']['on_pes'])} | {metres(edges['down']['reach_m'])} |",
    ]


def rule_rows(table: dict[str, Any]) -> list[str]:
    rule, back = table["rule"], table["feet"]["pes_m"][0]
    said = {
        "rest_rule": "The standing study's rule nearest rest, the knee bent back",
        "fold_rule": "The standing study's rule nearest the middle of the folding ranges",
        "farthest_back": "Found here: the weight as far back as it goes",
        "farthest_forward": "Found here: the weight as far forward as it goes",
    }
    rows = []
    for key, name in said.items():
        within = min(rule[key] - back, -rule[key])
        rows.append(f"| {name} | {falls(rule[key])} | {metres(within) + ' inside it' if within >= 0 else metres(-within) + ' behind it'} |")
    return rows


def pose_rows(table: dict[str, Any]) -> list[str]:
    rest = table["stance"]["rests_at"][1]
    rows = []
    for key, name in POSES.items():
        pose = table["poses"][key]
        rows.append(f"| {name} | {moved(pose['by'])} | {metres(rest + pose['by'][1])} | {falls(pose['weight'][0])} | {touched(pose)} | {inside(pose['inside_m'])} |")
    return rows


def fold_rows(table: dict[str, Any]) -> list[str]:
    return [f"| {name} | " + " | ".join(degrees(table["poses"][key]["values"][turn]) for turn in FOLD) + " |" for key, name in POSES.items()]


def check_rows(table: dict[str, Any], played: dict[str, Any]) -> list[str]:
    reader, worst, frames = table["reader"], played["played"]["worst_m"], played["played"]["frames"]
    return [
        (
            f"| The solver's poses, read from the ground under the right foot as the joint file is written | {reader['poses']} |"
            f" pelvis {micrometres(reader['worst_pelvis_m'])}, the other ground {micrometres(reader['worst_planted_m'])} |"
        ),
        f"| The weight summed down each leg from the pelvis, against the weight from that reading | {reader['poses']} | {micrometres(reader['worst_weight_m'])} |",
        f"| The saved Blender file, opened again: the two ground bones against where they are planted | {frames} | {micrometres(worst['planted'])} |",
        f"| The same file: every corner of every bone mesh against the reader | {frames} | {micrometres(worst['corner'])} |",
    ]


class SavedBalanceTest(unittest.TestCase):
    table: dict[str, Any]
    played: dict[str, Any]
    stood: dict[str, Any]
    found: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((REVIEW / "balance.json").read_text(encoding="utf-8"))
        cls.played = json.loads((REVIEW / "played.json").read_text(encoding="utf-8"))
        cls.stood = json.loads(STOOD.read_text(encoding="utf-8"))
        cls.found = json.loads(FOUND.read_text(encoding="utf-8"))
        cls.page = (REVIEW / "README.md").read_text(encoding="utf-8")

    def test_the_tables_name_the_archive_the_first_study_read(self) -> None:
        leg = self.found["sources"]["leg"]
        for table in (self.table, self.played):
            self.assertEqual(table["version"], "bones-v4")
            self.assertEqual(table["source"]["sha256"], leg["sha256"])
            self.assertEqual(table["source"]["doi"], "10.6084/m9.figshare.4982492.v1")
        self.assertEqual(self.table["source"]["bytes"], leg["bytes"])
        self.assertEqual(self.table["source"]["licence"], {"datacite": "CC-BY-4.0", "figshare": "none stated", "readme": "none stated", "read_on": "2026-12-27"})
        self.assertIn(f"`{leg['sha256'][:8]}…{leg['sha256'][-8:]}`", self.page)
        self.assertIn(f"{leg['bytes']:,} bytes", self.page)

    def test_the_stance_and_the_solver_are_the_standing_studys(self) -> None:
        self.assertEqual(self.table["stance"], self.stood["stance"])
        self.assertEqual(self.table["solver"]["scipy"], self.stood["solver"]["scipy"])
        self.assertEqual(self.table["solver"]["held_m"], self.stood["solver"]["held_m"])
        self.assertEqual(self.table["reader"]["read_from"], self.stood["reader"]["read_from"])

    def test_the_weight_is_the_sum_of_its_segments(self) -> None:
        weight = self.table["weight"]
        segments = weight["segments"]
        self.assertEqual(len(segments), 11)
        self.assertEqual(sum(one["mass_kg"] for one in segments.values()), weight["total_kg"])
        for name in SEGMENTS:
            self.assertEqual(segments[name]["mass_kg"], segments[f"{name}_L"]["mass_kg"])
        leg = sum(segments[name]["mass_kg"] for name in SEGMENTS)
        self.assertEqual(weight["legs_kg"], {"ground": leg, "ground2": leg})
        self.assertEqual(weight["total_kg"], segments["pelvis"]["mass_kg"] + 2 * leg)
        # The one mass centre is the mean of the segments' own, each by its mass.
        for axis in range(3):
            mean = sum(one["mass_kg"] * one["at_rest"][axis] for one in segments.values()) / weight["total_kg"]
            self.assertAlmostEqual(mean, weight["at_rest"][axis], delta=1e-6)
        self.assertEqual(weight["at_rest"], self.table["at_rest"]["weight"])
        self.assertEqual(weight["at_rest"], self.table["poses"]["rest"]["weight"])

    def test_a_foot_is_a_line_from_its_joints(self) -> None:
        feet = self.table["feet"]
        self.assertEqual(feet["marks"], {"ground": ["foot", "phalanx_1", "mtp"], "ground2": ["foot_L", "phalanx_1_L", "mtp_L"]})
        back, front = feet["pes_m"]
        self.assertEqual(front, 0.0)
        self.assertLess(feet["toes_m"][0], back)
        self.assertEqual(feet["toes_m"][1], front)
        self.assertAlmostEqual(feet["middle_m"], 0.5 * (back + front))
        self.assertEqual(feet["lines_z"], {name: at[2] for name, at in self.table["stance"]["planted"].items()})

    def test_every_pose_is_judged_by_where_its_weight_falls(self) -> None:
        feet = self.table["feet"]
        for name, pose in {**self.table["stood"], **self.table["poses"], "at_rest": self.table["at_rest"]}.items():
            with self.subTest(pose=name):
                back, front = pose["covers"]
                forward = pose["weight"][0]
                self.assertAlmostEqual(pose["inside_m"], min(forward - back, front - forward), delta=1e-6)
                self.assertAlmostEqual(front, 0.0, delta=1e-6)
                self.assertAlmostEqual(back, feet["toes_m"][0] if pose["toes_flat"] else feet["pes_m"][0], delta=1e-5)
                if "side_covers" in pose:
                    left, right = pose["side_covers"]
                    self.assertAlmostEqual(pose["side_inside_m"], min(pose["weight"][2] - left, right - pose["weight"][2]), delta=1e-6)

    def test_at_rest_the_weight_is_just_inside_the_part_always_down(self) -> None:
        rest, feet = self.table["at_rest"], self.table["feet"]
        self.assertTrue(rest["toes_flat"])
        self.assertAlmostEqual(rest["inside_pes_m"], rest["weight"][0] - feet["pes_m"][0], delta=1e-6)
        self.assertGreater(rest["inside_pes_m"], 0.0)
        self.assertLess(rest["inside_pes_m"], 0.02)
        self.assertEqual(self.table["poses"]["rest"]["by"], [0.0, 0.0, 0.0])
        self.assertTrue(all(value == 0.0 for value in self.table["poses"]["rest"]["values"].values()))

    def test_across_the_animal_the_file_does_not_agree_with_itself(self) -> None:
        side, weight = self.table["sideways"], self.table["weight"]
        self.assertEqual(side["weight_z"], weight["at_rest"][2])
        self.assertEqual(side["feet_z"], [-0.16, 0.0])
        # The weight falls outside the left foot's line, and the body's mass centre beyond the left hip.
        self.assertAlmostEqual(side["inside_m"], side["weight_z"] - side["feet_z"][0], delta=1e-7)
        self.assertLess(side["inside_m"], 0.0)
        self.assertAlmostEqual(side["from_midway_m"], abs(side["weight_z"] - sum(side["feet_z"]) / 2), delta=1e-7)
        self.assertAlmostEqual(side["hips_apart_m"], side["hips_z"][0] - side["hips_z"][1])
        self.assertEqual(side["body_centre_z"], weight["segments"]["pelvis"]["at_rest"][2])
        self.assertAlmostEqual(side["from_right_hip_m"], side["hips_z"][0] - side["body_centre_z"])
        self.assertAlmostEqual(side["beyond_left_hip_m"], side["hips_z"][1] - side["body_centre_z"])
        self.assertGreater(side["beyond_left_hip_m"], 0.0)
        self.assertAlmostEqual(side["hips_apart_if_centred_m"], 2 * side["from_right_hip_m"])
        self.assertEqual(side["reach_right_m"], self.stood["edges"]["from_own_height"]["right"]["reached"])
        # No pose of the standing study that keeps its hips midway has its weight between the feet's lines.
        for name in ("rest", "folded", "nearest_rest", "low", "lowest_in_plane", "lowest", "forward", "back"):
            self.assertLess(self.table["stood"][name]["side_inside_m"], 0.0)

    def test_the_map_counts_what_its_rows_hold(self) -> None:
        chart, before = self.table["map"], self.stood["reach"]
        rows = chart["rows"]
        self.assertEqual(len(rows), chart["high"][1] - chart["high"][0] + 1)
        self.assertEqual({len(row) for row in rows}, {chart["across"][1] - chart["across"][0] + 1})
        self.assertEqual(set("".join(rows)), {*MARKS, "+", "."})
        counted = {key: sum(row.count(mark) for row in rows) for mark, key in MARKS.items()}
        self.assertEqual(counted, {key: chart[key] for key in MARKS.values()})
        self.assertEqual(sum(counted.values()), chart["places"])
        self.assertEqual(chart["balanced"], chart["places"] - chart["no_pose"])
        self.assertEqual(sum(row.count("+") for row in rows), chart["out_of_plane"]["places"])
        self.assertLessEqual(chart["out_of_plane"]["over_the_feet"], chart["out_of_plane"]["held"])
        # The places are the standing study's: every place it held in plane, and each it held only out of plane.
        self.assertEqual(chart["cell_m"], before["cell_m"])
        self.assertEqual(chart["places"], before["held"]["in_plane"])
        self.assertEqual(chart["places"] + chart["out_of_plane"]["places"], before["held"]["every"])
        for mine, theirs in zip(rows, before["rows"], strict=True):
            self.assertEqual(["#" if mark in MARKS else mark for mark in mine], list(theirs))
        self.assertEqual(chart["ended"], {"middle": chart["places"], "back": chart["places"], "forward": chart["places"], "flat": chart["ended"]["flat"]})
        self.assertGreaterEqual(chart["ended"]["flat"], chart["only_toes_flat"])

    def test_the_balanced_places_are_one_column_over_the_feet(self) -> None:
        chart = self.table["map"]
        over = [(chart["across"][0] + c, chart["high"][1] - r) for r, row in enumerate(chart["rows"]) for c, mark in enumerate(row) if mark in "#of"]
        self.assertEqual(len(over), chart["balanced"])
        across = [place[0] for place in over]
        high = [place[1] for place in over]
        # Within half a metre of rest fore and aft, and from the top of the map down to the lowest the hips go.
        self.assertEqual((min(across), max(across)), (-3, 5))
        self.assertEqual((max(high), min(high)), (1, -9))
        every = [(chart["across"][0] + c, chart["high"][1] - r) for r, row in enumerate(chart["rows"]) for c, mark in enumerate(row) if mark == "#"]
        self.assertEqual((min(a for a, _ in every), max(a for a, _ in every)), (0, 4))
        # Each row of the column is unbroken.
        for row in chart["rows"]:
            marks = [c for c, mark in enumerate(row) if mark in "#of"]
            if marks:
                self.assertEqual(marks, list(range(marks[0], marks[-1] + 1)))
        spread = chart["spread"]
        self.assertAlmostEqual(spread["most_m"], spread["forward"] - spread["back"], delta=1e-6)

    def test_the_edges_agree_with_the_map_and_with_the_standing_study(self) -> None:
        edges, before, own = self.table["edges"], self.stood["edges"], self.table["edges"]["at_own_height"]
        self.assertEqual(own["drop_m"], self.stood["own_height"]["drop_m"])
        self.assertEqual(own["forward"]["reach_m"], before["from_own_height"]["forward"]["reached"])
        self.assertEqual(own["back"]["reach_m"], before["from_own_height"]["back"]["reached"])
        self.assertEqual(edges["down"]["reach_m"], before["down"]["in_plane"]["reached"])
        # The weight gives out long before the feet are lost fore and aft, and not at all straight down.
        self.assertLess(own["forward"]["on_pes"], 0.3 * own["forward"]["reach_m"])
        self.assertLess(own["back"]["on_pes"], own["back"]["toes_flat"])
        self.assertLess(own["back"]["toes_flat"], 0.25 * own["back"]["reach_m"])
        self.assertAlmostEqual(edges["down"]["on_pes"], edges["down"]["reach_m"], delta=2 * edges["fine_m"])
        for key, edge in (("forward_edge", own["forward"]["on_pes"]), ("back_edge", -own["back"]["on_pes"]), ("back_edge_flat", -own["back"]["toes_flat"])):
            pose = self.table["poses"][key]
            self.assertEqual(pose["by"], [edge, -own["drop_m"], 0.0])
            self.assertGreaterEqual(pose["inside_m"], 0.0)
            self.assertLess(pose["inside_m"], 2 * edges["fine_m"])
        self.assertEqual(self.table["poses"]["lowest"]["by"], [0.0, -edges["down"]["on_pes"], 0.0])
        self.assertFalse(self.table["poses"]["forward_edge"]["toes_flat"])
        self.assertTrue(self.table["poses"]["back_edge_flat"]["toes_flat"])

    def test_the_pose_moves_the_weight_under_the_same_hips(self) -> None:
        rule, stood, feet = self.table["rule"], self.table["stood"], self.table["feet"]
        self.assertEqual(rule["drop_m"], self.stood["own_height"]["drop_m"])
        self.assertAlmostEqual(rule["rest_rule"], stood["nearest_rest"]["weight"][0], delta=1e-6)
        self.assertAlmostEqual(rule["fold_rule"], stood["folded"]["weight"][0], delta=1e-6)
        self.assertLessEqual(rule["farthest_back"], min(rule["rest_rule"], rule["fold_rule"]))
        self.assertGreaterEqual(rule["farthest_forward"], max(rule["rest_rule"], rule["fold_rule"]))
        # The knee bent back puts the weight behind the part of the toes that is always down, and the fold keeps it inside.
        self.assertLess(rule["rest_rule"], feet["pes_m"][0])
        self.assertGreater(rule["fold_rule"], feet["pes_m"][0])
        self.assertIn(f"{metres(rule['farthest_forward'] - rule['farthest_back'])} apart", self.page)

    def test_the_standing_studys_poses_are_weighed_as_saved(self) -> None:
        stood = self.table["stood"]
        self.assertEqual(set(stood), set(self.stood["poses"]))
        for name, pose in stood.items():
            self.assertEqual((pose["by"], pose["turn"]), (self.stood["poses"][name]["by"], self.stood["poses"][name]["turn"]))
        for name in OVER:
            self.assertGreater(stood[name]["inside_m"], 0.2)
        self.assertLess(stood["forward"]["inside_m"], -0.5)
        self.assertLess(stood["back"]["inside_m"], -0.5)
        too_far = self.table["poses"]["too_far"]
        self.assertEqual(too_far["values"], self.stood["poses"]["forward"]["values"])
        self.assertEqual((too_far["weight"], too_far["inside_m"]), (stood["forward"]["weight"], stood["forward"]["inside_m"]))
        self.assertIn(
            f"the weight falls {metres(stood['forward']['weight'][0])} ahead of the feet in one and {metres(stood['back']['covers'][0] - stood['back']['weight'][0])} behind them in the other",
            self.page,
        )

    def test_every_pose_keeps_inside_the_ranges_with_each_leg_in_its_plane(self) -> None:
        for name, pose in self.table["poses"].items():
            values = pose["values"]
            self.assertEqual(len(values), 18)
            for turn in (*FOLD, *SIDEWAYS):
                self.assertAlmostEqual(values[turn], values[f"{turn}_L"], delta=1e-3, msg=name)
            for turn in SIDEWAYS:
                self.assertAlmostEqual(values[turn], 0.0, delta=0.2, msg=name)
            self.assertGreaterEqual(values["knee_angle"], -10.0 - 1e-6)
            self.assertLessEqual(values["knee_angle"], 90.0 + 1e-6)
            self.assertGreaterEqual(values["phalanx_angle"], -45.0 - 1e-6)
            self.assertLessEqual(values["phalanx_angle"], 1e-6)
            self.assertGreaterEqual(values["ankle_angle"], -90.0 - 1e-6)
            self.assertLessEqual(values["ankle_angle"], 1e-6)
        # The farthest forward is found with the knee bent back to the end of its range.
        self.assertAlmostEqual(self.table["poses"]["forward_edge"]["values"]["knee_angle"], -10.0, delta=0.05)
        self.assertAlmostEqual(self.table["poses"]["steadiest"]["weight"][0], self.table["feet"]["middle_m"], delta=1e-3)

    def test_the_two_checks_with_no_solver_found_nothing_outside(self) -> None:
        scouts, drawn = self.table["scouts"], self.table["drawn"]
        self.assertEqual(scouts["poses"], 7 * 19 * 13 * 14)
        self.assertEqual(list(scouts["stepped"].values()), [7, 19, 13, 14])
        self.assertLess(scouts["level"], scouts["poses"])
        self.assertLess(scouts["feet_kept_m"], 1e-9)
        self.assertEqual(drawn["hinges"], list(scouts["stepped"]))
        self.assertGreater(drawn["poses"], drawn["level"])
        self.assertGreater(drawn["level"], drawn["placed"])
        self.assertEqual((drawn["outside"], drawn["worst_outside_m"]), (0, 0.0))
        self.assertLess(drawn["feet_kept_m"], 1e-9)
        for said in (
            f"{thousands(drawn['poses'])} poses",
            f"{thousands(drawn['level'])} of them leave the pelvis level",
            f"{thousands(drawn['placed'])} of those have solved places on all four sides",
            f"within {1000 * drawn['allowed_m']:.0f} mm",
            f"{thousands(scouts['poses'])} poses",
            f"{thousands(scouts['level'])} leave the pelvis level",
        ):
            self.assertIn(said, self.page)

    def test_the_film_is_the_standing_studys_way_weighed(self) -> None:
        film, played = self.table["film"], self.played["played"]
        self.assertEqual(film["fps"], self.stood["film"]["fps"])
        self.assertEqual(film["frames"], 1 + round(film["fps"] * sum(stop["seconds"] for stop in film["stops"])))
        self.assertLess(film["over_the_feet"], film["frames"])
        self.assertEqual(film["stops"][0]["by"], self.table["poses"]["steadiest"]["by"])
        self.assertEqual(film["stops"][-1]["by"], film["stops"][0]["by"])
        self.assertLess(film["most_between_frames_deg"], 1.0)
        self.assertEqual(played["film"], [1, film["frames"]])
        for said in (
            f"{film['frames'] / film['fps']:.1f} seconds, {film['frames']} frames",
            f"in {film['over_the_feet']} of them the weight falls over what the feet touch",
        ):
            self.assertIn(said, self.page)

    def test_every_pose_was_read_back_and_played(self) -> None:
        reader, played = self.table["reader"], self.played["played"]
        self.assertEqual(reader["poses"], self.table["film"]["frames"] + len(self.table["poses"]))
        self.assertEqual(played["frames"], reader["poses"])
        self.assertEqual(list(played["poses"]), list(self.table["poses"]))
        self.assertEqual(list(played["poses"].values()), list(range(self.table["film"]["frames"] + 1, reader["poses"] + 1)))
        for worst in (reader["worst_pelvis_m"], reader["worst_planted_m"], reader["worst_weight_m"]):
            self.assertLess(worst, self.table["solver"]["held_m"])
        self.assertLess(max(played["worst_m"].values()), played["tolerance_m"])
        self.assertEqual((played["bones"], played["drivers"], played["constraints"], played["meshes"], played["keyed"]), (13, 18, 0, 14, 25))
        # No pose here says where its feet are, so the table explains none.
        self.assertNotIn("feet", self.played["about"])

    def test_the_page_states_what_the_tables_hold(self) -> None:
        table, played = self.table, self.played["played"]
        for row in (*mass_rows(table), *edge_rows(table), *rule_rows(table), *pose_rows(table), *fold_rows(table), *check_rows(table, self.played)):
            with self.subTest(row=row):
                self.assertIn(row, self.page)
        chart, weight, rest, side, own = table["map"], table["weight"], table["at_rest"], table["sideways"], table["edges"]["at_own_height"]
        title = self.page.splitlines()[0]
        self.assertTrue(title.startswith("# Bones V4 · "))
        for said in (
            f"of the {chart['places']} places",
            f"{chart['balanced']} keep its {thousands(weight['total_kg'])} kg over the feet",
            f"{metres(own['forward']['on_pes'], 2)} forward and {metres(own['back']['toes_flat'], 2)} back",
        ):
            self.assertIn(said, title)
        for said in (
            f"{thousands(weight['total_kg'])} kg",
            f"{thousands(weight['legs_kg']['ground'])} kg to each leg",
            f"{chart['every_pose']} of the {chart['places']}",
            f"At {chart['some_pose_on_pes']} more",
            f"At {chart['only_toes_flat']} more",
            f"At the other {chart['no_pose']}",
            f"{chart['out_of_plane']['places']} places it held only by taking a leg out of its plane",
            f"{chart['out_of_plane']['over_the_feet']} of them keep the weight over the feet",
            f"{metres(chart['spread']['most_m'])} at most",
            f"{metres(-rest['weight'][0])} behind the front of the feet",
            f"{metres(rest['inside_pes_m'])} inside the back end of the part of the toes that is always down",
            f"{metres(-side['inside_m'])} outside the line of the left foot",
            f"{metres(side['hips_apart_m'], 2)} apart",
            f"{metres(side['from_right_hip_m'])} to the left of the right hip",
            f"{metres(side['beyond_left_hip_m'])} beyond the left one",
            f"{metres(side['hips_apart_if_centred_m'])} apart",
            f"{metres(side['reach_right_m'])} to either side",
            f"SciPy {table['solver']['scipy']}",
            f"Blender {played['blender']}",
            f"through {played['frames']} frames",
            f"within {micrometres(played['worst_m']['planted'])} micrometres of where they are planted",
        ):
            with self.subTest(said=said):
                self.assertIn(said, self.page)
        self.assertEqual(self.page.count(f"{metres(own['drop_m'])} below where the file rests them"), 1)

    def test_the_pictures_are_beside_the_page(self) -> None:
        for name in ("weight.webp", "balance.webp"):
            data = (REVIEW / name).read_bytes()
            self.assertEqual((data[:4], data[8:12]), (b"RIFF", b"WEBP"))
            self.assertIn(f"]({name})", self.page)
        self.assertIsNone(re.search(r"\]\((?!https?://|#|\.\./|balance\.|played\.|weight\.)[^)]*\)", self.page))

    def test_every_link_of_the_page_to_a_file_leads_to_one(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", self.page):
            if target.startswith("http"):
                continue
            with self.subTest(link=target):
                self.assertTrue((REVIEW / target).resolve().exists())
        self.assertEqual(sorted(path.name for path in REVIEW.iterdir()), ["README.md", "balance.json", "balance.webp", "played.json", "weight.webp"])

    def test_the_page_says_what_this_is_not_and_draws_no_plan(self) -> None:
        for said in (
            "Specialist review pending",
            "Standing still only",
            "It is needed for standing and it is not enough",
            "Nothing here asks what force a joint or a muscle would need",
            "Across the animal the file does not agree with itself",
            "It is this study's reading and no source's",
            "The deposit does not say where its masses come from",
            "That paper was not read",
            "Those two were not read",
            "are a search's answers",
            "A foot here is a line",
            "It is the solver's extreme and not a stance",
            "It is not a gait",
            "No pose in it was measured",
            "OpenSim was not run",
            "The adult's rig of 84 bones is untouched",
            "licence is not settled",
            "No specialist has reviewed this",
        ):
            with self.subTest(said=said):
                self.assertIn(said, self.page)
        self.assertNotRegex(self.page, r"(?im)^#+ .*next steps")

    def test_the_readme_the_roadmap_and_the_page_before_point_here_with_the_same_figures(self) -> None:
        table, played = self.table, self.played["played"]
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
        credits = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
        own = table["edges"]["at_own_height"]
        for text in (readme, roadmap):
            self.assertIn("(docs/bones/v4/README.md)", text)
            self.assertIn(f"{thousands(table['weight']['total_kg'])} kg", text)
            self.assertIn(f"{table['map']['balanced']} of the {table['map']['places']} places", text)
            self.assertIn(f"{metres(own['forward']['on_pes'], 2)} forward and {metres(own['back']['toes_flat'], 2)} back", text)
            self.assertIn(f"{played['frames']} frames", text)
            self.assertIn(f"{micrometres(played['worst_m']['planted'])} micrometres", text)
            self.assertIn(f"{metres(table['rule']['farthest_forward'] - table['rule']['farthest_back'], 2)}", text)
        for said in (
            f"{table['map']['every_pose']} of them in every pose found",
            f"{metres(own['forward']['reach_m'], 2)} and {metres(own['back']['reach_m'], 2)}",
            f"{thousands(table['drawn']['poses'])} poses made with no solver found none outside",
        ):
            self.assertIn(said, roadmap)
        self.assertIn("(docs/bones/v4/README.md)", credits)
        for recipe in ("bones-balance", "bones-balance-play", "bones-balance-view"):
            self.assertIn(f"| `just {recipe}` |", readme)
        before = (ROOT / "docs" / "bones" / "v3" / "README.md").read_text(encoding="utf-8")
        # Once at the top, among the page's own links, and once where it says what it left out.
        self.assertIn("[Bones V4: this stance weighed](../v4/README.md)", before.split("\n## ")[0])
        self.assertEqual(before.count("(../v4/README.md)"), 2)


if __name__ == "__main__":
    unittest.main()
