"""The saved tables of the leg stood on two planted feet, and every figure its page states.

Nothing is read from the archive here, and neither the solver nor Blender is
run: the archive is not in the repository. These tests read the two tables
saved beside the page and check that they hang together, that they stand on
the two bones studies before them, and that each row and each figure on the
page is what the tables hold.
"""

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs" / "bones" / "v3"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
RIG = ROOT / "docs" / "bones" / "v2" / "rig.json"
# The joints that fold a leg in its own plane, from the hip down, and the ones that take it out of that plane.
FOLD = ("hip_extension", "knee_angle", "ankle_angle", "mtp_angle", "phalanx_angle")
SIDEWAYS = ("toe_roll", "knee_varus", "hip_abduction", "hip_rotation")
# The poses with both legs alike and in their own planes, as the page's table lists them.
ALIKE = {
    "rest": "As the file rests it",
    "folded": "Folded: nearest the middle of the folding ranges",
    "nearest_rest": "The same hips, nearest rest",
    "low": "Low",
    "lowest_in_plane": "Lowest with each leg in its own plane",
    "forward": "Hips forward",
    "back": "Hips back",
}
EDGES = {
    "forward": "Forward",
    "back": "Back",
    "right": "To its right",
    "left": "To its left",
    "yaw_right": "Turned to its right, about up",
    "yaw_left": "Turned to its left, about up",
    "pitch_up": "Front tipped up",
    "pitch_down": "Front tipped down",
    "roll_right": "Rolled to its right",
    "roll_left": "Rolled to its left",
}
BESIDE = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def degrees(value: float, places: int = 1) -> str:
    return f"{value:.{places}f}°".replace("-", "−")


def metres(length: float, places: int = 3) -> str:
    return f"{length:.{places}f} m".replace("-", "−")


def micrometres(length: float) -> str:
    return f"{1e6 * length:.2g}"


def thousands(count: int) -> str:
    return f"{count:,}"


def stopped(names: list[str]) -> str:
    """The coordinates at an end of their range, a pair of legs said once."""
    said = []
    for name in names:
        stem = name.removesuffix("_L")
        if name.endswith("_L") and stem in names:
            continue
        if f"{stem}_L" in names and not name.endswith("_L"):
            said.append(f"`{stem}` of both legs")
        else:
            said.append(f"`{stem}` of the {'left' if name.endswith('_L') else 'right'} leg")
    return ", ".join(said) or "nothing"


def edge_rows(table: dict[str, Any]) -> list[str]:
    edges = table["edges"]
    rows = [
        f"| Straight down, each leg in its own plane | rest | {metres(edges['down']['in_plane']['reached'])} | {stopped(edges['down']['in_plane']['at_an_end'])} |",
        f"| Straight down, every coordinate free | rest | {metres(edges['down']['every']['reached'])} | {stopped(edges['down']['every']['at_an_end'])} |",
        f"| Straight up | rest | {metres(edges['up']['reached'])} | {stopped(edges['up']['at_an_end'])} |",
    ]
    for name, said in EDGES.items():
        one = edges["from_own_height"][name]
        far = degrees(one["reached"]) if "_" in name else metres(one["reached"])
        rows.append(f"| {said} | the folded pose | {far} | {stopped(one['at_an_end'])} |")
    return rows


def moved(by: list[float]) -> str:
    said = [f"{metres(abs(part))} {words[part < 0]}" for part, words in zip(by, (("forward", "back"), ("up", "down"), ("right", "left")), strict=True) if part]
    return ", ".join(said) or "not moved"


def pose_rows(table: dict[str, Any]) -> list[str]:
    rows = []
    for name, said in ALIKE.items():
        one = table["poses"][name]
        up = table["stance"]["rests_at"][1] + one["by"][1]
        turns = " | ".join(degrees(one["values"][fold]) for fold in FOLD)
        rows.append(f"| {said} | {moved(one['by'])} | {metres(up)} | {turns} |")
    return rows


def rule_rows(table: dict[str, Any]) -> list[str]:
    """The two rules at the same hips: what each leans toward and the right leg's folding turns it chooses."""
    said = {"hip_extension": "hip", "knee_angle": "knee", "ankle_angle": "ankle", "mtp_angle": "toe base"}
    lean, rows = table["solver"]["lean"], []
    for name, rule, which in (("folded", "Nearest the middle of the folding ranges", "fold"), ("nearest_rest", "Nearest rest", "rest")):
        one = table["poses"][name]
        toward = ", ".join(f"{word} {degrees(lean[which][turn], 1).replace('.0°', '°')}" for turn, word in said.items())
        turns = " | ".join(degrees(one["values"][turn]) + (", its end" if turn in one["at_an_end"] else "") for turn in FOLD[:4])
        rows.append(f"| {rule} | {toward}, and the rest where they rest | {turns} |")
    return rows


def side_rows(table: dict[str, Any]) -> list[str]:
    rows = []
    for name, said in (("right", "Hips to its right"), ("left", "Hips to its left"), ("lowest", "Lowest of all")):
        one = table["poses"][name]
        for leg, end in (("right", ""), ("left", "_L")):
            turns = " | ".join(degrees(one["values"][turn + end]) for turn in SIDEWAYS)
            rows.append(f"| {said} | {moved(one['by'])} | {leg} | {turns} |")
    return rows


def check_rows(table: dict[str, Any], played: dict[str, Any]) -> list[str]:
    reader, worst = table["reader"], played["played"]["worst_m"]
    return [
        f"| The solver's poses, read from the ground under the right foot as the joint file is written | {reader['poses']} | pelvis {micrometres(reader['worst_pelvis_m'])}, the other ground {micrometres(reader['worst_planted_m'])} |",
        f"| The saved Blender file, opened again: the two ground bones against where they are planted | {played['played']['frames']} | {micrometres(worst['planted'])} |",
        f"| The same file: every corner of every bone mesh against the reader | {played['played']['frames']} | {micrometres(worst['corner'])} |",
    ]


def marked(table: dict[str, Any], marks: str) -> set[tuple[int, int]]:
    reach = table["reach"]
    return {(reach["across"][0] + along, reach["high"][1] - down) for down, row in enumerate(reach["rows"]) for along, mark in enumerate(row) if mark in marks}


class SavedStandTest(unittest.TestCase):
    table: dict[str, Any]
    played: dict[str, Any]
    found: dict[str, Any]
    rig: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((REVIEW / "stand.json").read_text(encoding="utf-8"))
        cls.played = json.loads((REVIEW / "played.json").read_text(encoding="utf-8"))
        cls.found = json.loads(FOUND.read_text(encoding="utf-8"))
        cls.rig = json.loads(RIG.read_text(encoding="utf-8"))
        cls.page = (REVIEW / "README.md").read_text(encoding="utf-8")

    def test_the_tables_name_the_archive_the_first_study_read(self) -> None:
        source = self.found["sources"]["leg"]
        for key in ("doi", "file", "bytes", "sha256", "licence"):
            self.assertEqual(self.table["source"][key], source[key])
        for key in ("doi", "file", "sha256"):
            self.assertEqual(self.played["source"][key], source[key])
        self.assertEqual(self.table["version"], "bones-v3")
        self.assertEqual(self.played["version"], "bones-v3")
        self.assertIn(source["sha256"][:8], self.page)
        self.assertIn(f"{source['bytes']:,} bytes", self.page)

    def test_the_stance_is_the_armatures_pelvis_over_its_two_grounds(self) -> None:
        stance, bones = self.table["stance"], self.rig["rig"]["bones"]
        self.assertEqual(stance["moved"], "pelvis")
        self.assertEqual(sorted(stance["planted"]), ["ground", "ground2"])
        for name, at in [("pelvis", stance["rests_at"]), *stance["planted"].items()]:
            for mine, theirs in zip(at, bones[name]["head"], strict=True):
                self.assertAlmostEqual(mine, theirs, places=6)
        # The pelvis is turned about its own origin set sideways to midway between the feet.
        middle = sum(at[2] for at in stance["planted"].values()) / 2
        self.assertEqual(stance["turned_about"][:2], stance["rests_at"][:2])
        self.assertAlmostEqual(stance["turned_about"][2], middle, places=6)
        self.assertIn(f"{100 * abs(stance['rests_at'][2] - middle):.0f} cm", self.table["about"]["moved"])

    def test_each_leg_has_three_coordinates_to_spare(self) -> None:
        coordinates = self.rig["rig"]["coordinates"]
        for spare in self.table["spare"].values():
            self.assertEqual((spare["coordinates"], spare["fixed_by_planting"]), (9, 6))
        self.assertEqual(len(coordinates), 18)
        self.assertEqual(sorted(coordinates), sorted([*FOLD, *SIDEWAYS, *(f"{name}_L" for name in (*FOLD, *SIDEWAYS))]))
        # Said twice on the page, once in the result and once where the method is set out.
        self.assertIn("Each leg has nine coordinates between its ground and the pelvis. Planting the ground fixes six, and three are to spare", self.page)
        self.assertIn("Each leg has nine coordinates between its ground and the pelvis. Planting the ground fixes six of them", self.page)
        self.assertIn("Three are to spare.", self.page)

    def test_the_map_counts_what_its_rows_hold(self) -> None:
        reach = self.table["reach"]
        rows, across, high = reach["rows"], reach["across"], reach["high"]
        self.assertEqual({len(row) for row in rows}, {across[1] - across[0] + 1})
        self.assertEqual(len(rows), high[1] - high[0] + 1)
        self.assertEqual(sum(row.count("#") for row in rows), reach["held"]["in_plane"])
        self.assertEqual(sum(row.count("#") + row.count("+") for row in rows), reach["held"]["every"])
        self.assertEqual(set("".join(rows)), set("#+."))
        # The rows are trimmed to one blank cell around what was found, and nothing found touches the box that was searched.
        self.assertEqual(set(rows[0] + rows[-1] + "".join(row[0] + row[-1] for row in rows)), {"."})
        self.assertEqual(reach["at_the_box"], 0)
        box = [round(edge / reach["cell_m"]) for edge in reach["box_m"]]
        self.assertEqual(reach["cells"], (box[1] - box[0] + 1) * (box[3] - box[2] + 1))
        self.assertTrue(box[0] < across[0] and across[1] < box[1] and box[2] < high[0] and high[1] < box[3])
        self.assertIn((0, 0), marked(self.table, "#"))
        # The arch as the page describes it: how far back and forward it reaches, and how low each end comes.
        every, up = marked(self.table, "#+"), self.table["stance"]["rests_at"][1]
        behind, ahead = -min(across for across, _ in every), max(across for across, _ in every)
        low = {end: up + reach["cell_m"] * min(high for across, high in every if sign * across > 20) for end, sign in (("front", 1), ("back", -1))}
        self.assertIn(f"reaching {metres(behind * reach['cell_m'], 1)} behind and {metres(ahead * reach['cell_m'], 1)} in front of where the hips rest", self.page)
        self.assertIn(f"lowest at its front end, where the hips are {metres(low['front'], 1)} above the ground, and at its back end they are {metres(low['back'], 1)} above it", self.page)
        self.assertLess(low["front"], low["back"])

    def test_the_map_is_one_piece_through_sides_and_corners(self) -> None:
        for marks in ("#", "#+"):
            cells = marked(self.table, marks)
            seen, waiting = {(0, 0)}, [(0, 0)]
            while waiting:
                here = waiting.pop()
                for step in BESIDE:
                    beside = (here[0] + step[0], here[1] + step[1])
                    if beside in cells and beside not in seen:
                        seen.add(beside)
                        waiting.append(beside)
            self.assertEqual(seen, cells)

    def test_the_stepped_poses_fall_on_the_map(self) -> None:
        reach = self.table["reach"]
        sampled = reach["sampled"]
        poses = 1
        for count in sampled["stepped"].values():
            poses *= count
        self.assertEqual(sampled["poses"], poses)
        self.assertEqual(sampled["cells_held"], reach["held"]["in_plane"])
        self.assertLess(sampled["level"], sampled["poses"])
        # A pose outside lies at the rim: nearer a marked cell than two cells are apart.
        self.assertLess(sampled["outside"], 0.001 * sampled["level"])
        self.assertLess(sampled["farthest_outside_m"], 2 * reach["cell_m"])
        self.assertGreater(sampled["cells_reached"], 0.99 * sampled["cells_held"])
        said = (
            f"{thousands(sampled['poses'])} poses. {thousands(sampled['level'])} of them leave the pelvis level with the hip inside its range. "
            f"{sampled['outside']} of those have hips with no marked place at any corner of their cell, the farther {metres(sampled['farthest_outside_m'])} from a marked place"
        )
        self.assertIn(said, self.page)
        self.assertIn(f"{sampled['cells_reached']} of the {sampled['cells_held']} marked places have a stepped pose in a cell they are a corner of", self.page)

    def test_the_edges_agree_with_the_map_and_with_each_other(self) -> None:
        edges, cell = self.table["edges"], self.table["reach"]["cell_m"]
        flat, every = marked(self.table, "#"), marked(self.table, "#+")
        for found, cells in ((edges["down"]["in_plane"], flat), (edges["down"]["every"], every)):
            lowest = min(high for across, high in cells if across == 0)
            self.assertTrue(-lowest * cell <= found["reached"] < (1 - lowest) * cell)
        highest = max(high for across, high in every if across == 0)
        self.assertTrue(highest * cell <= edges["up"]["reached"] < (highest + 1) * cell)
        own = edges["from_own_height"]
        for one, other, fine in (("right", "left", edges["fine_m"]), ("yaw_right", "yaw_left", edges["fine_deg"]), ("roll_right", "roll_left", edges["fine_deg"])):
            self.assertLessEqual(abs(own[one]["reached"] - own[other]["reached"]), fine)
            # What stops one is the other leg's coordinate of what stops the other.
            swapped = sorted(name[:-2] if name.endswith("_L") else f"{name}_L" for name in own[one]["at_an_end"])
            self.assertEqual(swapped, sorted(own[other]["at_an_end"]))
        for found in (edges["down"]["in_plane"], edges["down"]["every"], edges["up"], *own.values()):
            self.assertFalse(found["stopped_by_the_search"])
            self.assertTrue(found["at_an_end"])
        self.assertLess(edges["down"]["in_plane"]["reached"], edges["down"]["every"]["reached"])

    def test_the_folded_pose_is_where_the_rule_itself_puts_the_hips(self) -> None:
        own, folded, stance = self.table["own_height"], self.table["poses"]["folded"], self.table["stance"]
        self.assertEqual(folded["by"], [0.0, -own["drop_m"], 0.0])
        self.assertAlmostEqual(own["hip_height_m"], stance["rests_at"][1] - own["drop_m"], places=3)
        self.assertAlmostEqual(own["rest_hip_height_m"], stance["rests_at"][1], places=3)
        self.assertEqual(own["departs"], folded["departs"])
        # Nearer the pose it leans toward than at any other pose of the table that the same rule chose.
        for name, one in self.table["poses"].items():
            if one["lean"] == "fold" and name != "folded":
                self.assertGreater(one["departs"], folded["departs"])
        lean = self.table["solver"]["lean"]["fold"]
        ranges = self.rig["rig"]["coordinates"]
        self.assertEqual(sorted(lean), sorted(name + end for name in FOLD[:4] for end in ("", "_L")))
        for name, at in lean.items():
            self.assertEqual(at, sum(ranges[name]["range"]) / 2)

    def test_two_rules_hold_the_same_hips_with_different_knees(self) -> None:
        poses, ranges = self.table["poses"], self.rig["rig"]["coordinates"]
        folded, nearest = poses["folded"], poses["nearest_rest"]
        self.assertEqual(folded["by"], nearest["by"])
        self.assertEqual((folded["lean"], nearest["lean"]), ("fold", "rest"))
        self.assertTrue(folded["chosen"] and nearest["chosen"])
        self.assertGreater(folded["values"]["knee_angle"], 30.0)
        self.assertAlmostEqual(nearest["values"]["knee_angle"], ranges["knee_angle"]["range"][0], places=3)
        self.assertEqual(nearest["at_an_end"], ["knee_angle", "knee_angle_L"])
        self.assertEqual(folded["at_an_end"], [])
        title = self.page.splitlines()[0]
        self.assertIn(f"one rule folds the knee {degrees(folded['values']['knee_angle'], 0)} forward and another bends it {degrees(-nearest['values']['knee_angle'], 0)} back", title)

    def test_every_pose_keeps_inside_the_ranges_and_its_legs_are_as_the_page_says(self) -> None:
        ranges = self.rig["rig"]["coordinates"]
        for name, one in self.table["poses"].items():
            with self.subTest(pose=name):
                self.assertEqual(sorted(one["values"]), sorted(ranges))
                for coordinate, at in one["values"].items():
                    low, high = ranges[coordinate]["range"]
                    self.assertTrue(low - 1e-6 <= at <= high + 1e-6)
                if name in ALIKE:
                    for coordinate in (*FOLD, *SIDEWAYS):
                        self.assertAlmostEqual(one["values"][coordinate], one["values"][f"{coordinate}_L"], places=3)
                    for coordinate in SIDEWAYS:
                        self.assertAlmostEqual(one["values"][coordinate], 0.0, delta=0.2)
        self.assertIn("In every pose above, these four coordinates are within a fifth of a degree of zero", self.page)
        for coordinate in SIDEWAYS:
            self.assertEqual(self.table["poses"]["lowest_in_plane"]["values"][coordinate], 0.0)
        # A pose shifted to one side is the pose shifted to the other with the legs exchanged.
        right, left = self.table["poses"]["right"], self.table["poses"]["left"]
        self.assertEqual(right["by"][2], -left["by"][2])
        for coordinate in (*FOLD, *SIDEWAYS):
            self.assertAlmostEqual(right["values"][coordinate], left["values"][f"{coordinate}_L"], places=2)
            self.assertAlmostEqual(right["values"][f"{coordinate}_L"], left["values"][coordinate], places=2)
        self.assertEqual([name for name, one in self.table["poses"].items() if not one["chosen"]], ["lowest_in_plane"])

    def test_the_film_goes_from_rest_and_back_without_a_jump(self) -> None:
        film = self.table["film"]
        stops = film["stops"]
        self.assertEqual(film["frames"], 1 + sum(round(stop["seconds"] * film["fps"]) for stop in stops))
        for stop in (stops[0], stops[-1]):
            self.assertEqual((stop["by"], stop["turn"], stop["fold"]), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0))
        self.assertLess(film["most_between_frames_deg"], 5.0)
        own = self.table["edges"]["from_own_height"]
        drop = self.table["own_height"]["drop_m"]
        far = {name: round(film["share_of_reach"] * one["reached"], 3) for name, one in own.items()}
        asked = {tuple(stop["by"]) for stop in stops} | {tuple(stop["turn"]) for stop in stops}
        for wanted in ((far["forward"], -drop, 0.0), (-far["back"], -drop, 0.0), (0.0, -drop, far["right"]), (0.0, -drop, -far["left"]), (-far["yaw_right"], 0.0, 0.0), (far["yaw_left"], 0.0, 0.0)):
            self.assertIn(wanted, asked)
        for name in ("forward", "back", "right", "left"):
            self.assertIn(tuple(self.table["poses"][name]["by"]), asked)
        seconds = sum(stop["seconds"] for stop in stops)
        self.assertIn(f"{seconds:.1f} seconds, {film['frames']} frames", self.page)

    def test_every_pose_was_read_back_and_played(self) -> None:
        reader, played, solver = self.table["reader"], self.played["played"], self.table["solver"]
        self.assertEqual(reader["poses"], len(self.table["poses"]) + self.table["film"]["frames"])
        self.assertLessEqual(max(reader["worst_pelvis_m"], reader["worst_planted_m"]), solver["held_m"])
        self.assertEqual(played["frames"], reader["poses"])
        self.assertEqual(played["film"], [1, self.table["film"]["frames"]])
        self.assertEqual(list(played["poses"]), list(self.table["poses"]))
        self.assertEqual(list(played["poses"].values()), list(range(self.table["film"]["frames"] + 1, played["frames"] + 1)))
        for measure in ("planted", "bone_matrix", "corner"):
            self.assertLess(played["worst_m"][measure], played["tolerance_m"])
        check = self.rig["check"]
        self.assertEqual((played["bones"], played["drivers"], played["meshes"], played["corners"]), (check["bones"], check["drivers"], check["meshes"], check["corners"]))
        self.assertEqual(played["constraints"], 0)
        self.assertEqual(played["keyed"], 7 + check["numbers"])

    def test_the_page_states_what_the_tables_hold(self) -> None:
        table, played = self.table, self.played["played"]
        for row in (*edge_rows(table), *rule_rows(table), *pose_rows(table), *side_rows(table), *check_rows(table, self.played)):
            self.assertIn(row, self.page)
        reach, own, edges = table["reach"], table["own_height"], table["edges"]
        title = self.page.splitlines()[0]
        self.assertTrue(title.startswith("# Bones V3 · "))
        self.assertIn(f"The hips can sink {metres(edges['down']['every']['reached'], 2)}", title)
        for said in (
            f"at {reach['held']['every']} of the {thousands(reach['cells'])} places of a grid",
            f"{reach['held']['in_plane']} of them with each leg in its own plane",
            f"through {played['frames']} frames",
            f"within {micrometres(played['worst_m']['planted'])} micrometres of where they are planted",
            f"SciPy {table['solver']['scipy']}",
            f"Blender {played['blender']}",
            f"{played['bones']} bones, {played['drivers']} drivers and {played['meshes']} bone meshes",
            f"{played['keyed']} numbers at every frame",
        ):
            self.assertIn(said, self.page)
        # The height the folding rule chooses is said in the result and again where the rules are set out.
        self.assertEqual(self.page.count(f"{metres(own['drop_m'])} below where the file rests them, {metres(own['hip_height_m'])} above the ground"), 2)

    def test_the_pictures_are_beside_the_page(self) -> None:
        for name in ("stand.webp", "reach.webp"):
            data = (REVIEW / name).read_bytes()
            self.assertEqual((data[:4], data[8:12]), (b"RIFF", b"WEBP"))
            self.assertIn(f"]({name})", self.page)
        self.assertIsNone(re.search(r"\]\((?!https?://|#|\.\./|stand\.|played\.|reach\.)[^)]*\)", self.page))

    def test_every_link_of_the_page_to_a_file_leads_to_one(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", self.page):
            if target.startswith("http"):
                continue
            with self.subTest(link=target):
                self.assertTrue((REVIEW / target).resolve().exists())
        self.assertEqual(sorted(path.name for path in REVIEW.iterdir()), ["README.md", "played.json", "reach.webp", "stand.json", "stand.webp"])

    def test_the_page_says_what_this_is_not_and_draws_no_plan(self) -> None:
        for said in (
            "Specialist review pending",
            "This is geometry and nothing more",
            "Nothing here weighs the animal",
            "It is this study's choice and not anatomy",
            "a blank is not a proof",
            "It is not a gait",
            "No pose in it was measured",
            "by Blender playing them. OpenSim was not run.",
            "Nothing was copied and OpenSim was not run",
            "It is not installed here and nothing was installed for this study, so no other program has yet produced these poses",
            "That paper was not read",
            "Nothing keeps a bone from passing through another or through the ground",
            "The adult's rig of 84 bones is untouched",
            "licence is not settled",
            "No specialist has reviewed this",
        ):
            with self.subTest(said=said):
                self.assertIn(said, self.page)
        self.assertNotRegex(self.page, r"(?im)^#+ .*next steps")

    def test_the_readme_the_roadmap_and_the_pages_before_point_here_with_the_same_figures(self) -> None:
        table, played = self.table, self.played["played"]
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
        credits = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
        for text in (readme, roadmap):
            self.assertIn("(docs/bones/v3/README.md)", text)
            self.assertIn(f"{table['reach']['held']['every']} places", text)
            self.assertIn(f"{metres(table['edges']['down']['every']['reached'], 2)}", text)
            self.assertIn(f"{played['frames']} frames", text)
            self.assertIn(f"{micrometres(played['worst_m']['planted'])} micrometres", text)
        self.assertIn("(docs/bones/v3/README.md)", credits)
        for recipe in ("bones-stand", "bones-stand-play", "bones-stand-check", "bones-stand-view"):
            self.assertIn(f"| `just {recipe}` |", readme)
        before = (ROOT / "docs" / "bones" / "v2" / "README.md").read_text(encoding="utf-8")
        self.assertIn("(../v3/README.md)", before)


if __name__ == "__main__":
    unittest.main()
