"""The saved tables of the leg walked with its weight over its feet, and every figure its page states.

Nothing is read from the archive here, and neither the solver nor Blender is
run: the archive is not in the repository. These tests read the two tables
saved beside the page and check that they hang together, that they stand on
the standing and balance studies before them, and that each row and each
figure on the page is what the tables hold.
"""

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs" / "bones" / "v5"
WEIGHED = ROOT / "docs" / "bones" / "v4" / "balance.json"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
RIGHT, LEFT = "ground", "ground2"
SIDES = {None: "none", RIGHT: "right", LEFT: "left"}
# What is done in the walk, in order, and the foot carried.
MOVES = (
    ("weight onto the right foot", None),
    ("left foot forward, half a step", LEFT),
    ("weight onto the left foot", None),
    ("right foot through, a whole step", RIGHT),
    ("weight onto the right foot", None),
    ("left foot through, a whole step", LEFT),
    ("weight onto the left foot", None),
    ("right foot up beside it, half a step", RIGHT),
    ("weight between the feet", None),
)
COORDINATES = ("hip_extension", "hip_abduction", "hip_rotation", "knee_angle", "knee_varus", "ankle_angle", "mtp_angle", "phalanx_angle", "toe_roll")
# How near where it is told the tool asks a written frame's weight to be, in metres.
ON = 1e-5


def degrees(value: float, places: int = 1) -> str:
    return f"{round(value, places) + 0.0:.{places}f}°".replace("-", "−")


def metres(length: float, places: int = 3) -> str:
    return f"{round(length, places) + 0.0:.{places}f} m".replace("-", "−")


def micrometres(length: float) -> str:
    return f"{1e6 * length:.2g}"


def hips_up(table: dict[str, Any], drop: float) -> float:
    """How high the hips are with the pelvis so far below where the file rests it."""
    return float(table["height"]["hip_height_m"] + table["height"]["drop_m"] - drop)


def shift_rows(table: dict[str, Any]) -> list[str]:
    shift = table["shift"]
    said = {"midway": "Midway between the feet", RIGHT: "On the line of the right foot", LEFT: "On the line of the left foot"}
    return [f"| {said[key]} | {metres(shift[key]['pelvis_right_m'])} | {metres(shift[key]['pelvis_forward_m'])} |" for key in ("midway", RIGHT, LEFT)]


def move_rows(table: dict[str, Any]) -> list[str]:
    return [
        f"| {move['says'][0].upper()}{move['says'][1:]} | {SIDES[move['lifts']]} | {move['frames']} | {metres(move['pelvis_forward_m'])} | {metres(move['pelvis_right_m'])} |"
        for move in table["walk"]["moves"]
    ]


def longest_rows(table: dict[str, Any]) -> list[str]:
    return [f"| {metres(hips_up(table, one['drop_m']))} up | {metres(one['drop_m'])} | {metres(one['step_m'], 2)} | {one['gave_out']} |" for one in table["longest"].values()]


def joint_rows(table: dict[str, Any]) -> list[str]:
    out = []
    for name in COORDINATES:
        right, left = table["joints"][name], table["joints"][f"{name}_L"]
        low, high = right["range"]
        out.append(
            f"| `{name}` | {degrees(low, 0)} to {degrees(high, 0)} | {degrees(right['used'][0])} to {degrees(right['used'][1])}"
            f" | {degrees(left['used'][0])} to {degrees(left['used'][1])} | {right['at_an_end']} and {left['at_an_end']} |"
        )
    return out


def check_rows(table: dict[str, Any], played: dict[str, Any]) -> list[str]:
    film, reader, worst = table["film"], table["reader"], played["played"]["worst_m"]
    return [
        (
            f"| The solver's poses, read from the ground under the right foot as the joint file is written | {reader['poses']}"
            f" | pelvis {micrometres(reader['worst_pelvis_m'])}, the other ground {micrometres(reader['worst_planted_m'])} |"
        ),
        f"| Where the weight falls, against where the frame tells it to fall | {film['frames']} | {micrometres(film['off_target_m'])} |",
        f"| With one foot down, the weight against that foot's line | {film['one_down']} | {micrometres(film['off_line_m'])} |",
        f"| The saved Blender file, opened again: the two ground bones against where each frame puts them | {played['played']['frames']} | {micrometres(worst['planted'])} |",
        f"| The same file: every corner of every bone mesh against the reader | {played['played']['frames']} | {micrometres(worst['corner'])} |",
    ]


class SavedStepTest(unittest.TestCase):
    table: dict[str, Any]
    played: dict[str, Any]
    weighed: dict[str, Any]
    stood: dict[str, Any]
    found: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((REVIEW / "step.json").read_text(encoding="utf-8"))
        cls.played = json.loads((REVIEW / "played.json").read_text(encoding="utf-8"))
        cls.weighed = json.loads(WEIGHED.read_text(encoding="utf-8"))
        cls.stood = json.loads(STOOD.read_text(encoding="utf-8"))
        cls.found = json.loads(FOUND.read_text(encoding="utf-8"))
        cls.page = (REVIEW / "README.md").read_text(encoding="utf-8")

    def test_the_tables_name_the_archive_the_first_study_read(self) -> None:
        leg = self.found["sources"]["leg"]
        for table in (self.table, self.played):
            self.assertEqual(table["version"], "bones-v5")
            self.assertEqual(table["source"]["sha256"], leg["sha256"])
            self.assertEqual(table["source"]["doi"], "10.6084/m9.figshare.4982492.v1")
        self.assertEqual(self.table["source"]["bytes"], leg["bytes"])
        self.assertEqual(self.table["source"]["licence"], {"datacite": "CC-BY-4.0", "figshare": "none stated", "readme": "none stated", "read_on": "2026-12-27"})
        self.assertIn(f"`{leg['sha256'][:8]}…{leg['sha256'][-8:]}`", self.page)
        self.assertIn(f"{leg['bytes']:,} bytes", self.page)

    def test_the_stance_the_solver_the_height_and_the_weight_are_the_studies_before(self) -> None:
        table, stood, weighed = self.table, self.stood, self.weighed
        self.assertEqual(table["stance"], stood["stance"])
        for key in ("scipy", "reach", "choose", "held_m"):
            self.assertEqual(table["solver"][key], stood["solver"][key])
        self.assertEqual((table["height"]["drop_m"], table["height"]["hip_height_m"]), (stood["own_height"]["drop_m"], stood["own_height"]["hip_height_m"]))
        self.assertEqual(table["weight"], {"total_kg": weighed["weight"]["total_kg"], "at_rest": weighed["at_rest"]["weight"]})
        for key in ("marks", "pes_m", "middle_m", "lines_z"):
            self.assertEqual(table["feet"][key], weighed["feet"][key])
        self.assertEqual(table["reader"]["read_from"], stood["reader"]["read_from"])
        # The middle of the part of a foot that is always down is as far from both of its ends.
        back, front = table["feet"]["pes_m"]
        self.assertAlmostEqual(table["feet"]["middle_m"], 0.5 * (back + front))

    def test_the_pelvis_goes_to_the_side_of_the_foot_it_stands_on(self) -> None:
        table, shift = self.table, self.table["shift"]
        across, rest = table["feet"]["lines_z"], table["weight"]["at_rest"]
        self.assertEqual(shift["drop_m"], table["height"]["drop_m"])
        for foot in (RIGHT, LEFT):
            self.assertAlmostEqual(shift["needs_m"][foot], across[foot] - rest[2], places=6)
        # At rest the weight falls to the left of both feet, as the balance study found.
        self.assertGreater(shift["needs_m"][LEFT], 0.0)
        self.assertAlmostEqual(shift["needs_m"][LEFT], -self.weighed["sideways"]["inside_m"], places=6)
        self.assertGreater(shift[RIGHT]["pelvis_right_m"], shift["midway"]["pelvis_right_m"])
        self.assertGreater(shift["midway"]["pelvis_right_m"], shift[LEFT]["pelvis_right_m"])
        self.assertGreater(shift[LEFT]["pelvis_right_m"], 0.0)
        # The pelvis goes farther than the weight does, and midway it is midway.
        apart = across[RIGHT] - across[LEFT]
        self.assertGreater(shift[RIGHT]["pelvis_right_m"] - shift[LEFT]["pelvis_right_m"], apart)
        self.assertAlmostEqual(shift["midway"]["pelvis_right_m"], 0.5 * (shift[RIGHT]["pelvis_right_m"] + shift[LEFT]["pelvis_right_m"]), places=3)
        # The standing study found the hips can go this far to a side with the feet held.
        self.assertLess(shift[RIGHT]["pelvis_right_m"], self.weighed["sideways"]["reach_right_m"])

    def test_the_longest_step_grows_as_the_hips_sink(self) -> None:
        table, longest = self.table, self.table["longest"]
        own = f"{table['height']['drop_m']:g}"
        self.assertEqual(len(longest), 4)
        self.assertIn(own, longest)
        drops = [one["drop_m"] for one in longest.values()]
        steps = [one["step_m"] for one in longest.values()]
        self.assertEqual([f"{drop:g}" for drop in drops], list(longest))
        self.assertEqual(drops, sorted(drops))
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(len(set(steps)), 4)
        for key, one in longest.items():
            with self.subTest(drop=key):
                self.assertFalse(one["stopped_by_the_search"])
                self.assertEqual((one["tried"], one["fine_m"]), (8, 0.01))
                self.assertEqual(one["gave_out"], "standing with the feet a step apart")
                self.assertEqual("dense" in one, key == own)
        self.assertEqual(longest[own]["dense"], {"tried": 24, "found": True})

    def test_the_walk_is_a_half_step_two_whole_steps_and_a_half_step(self) -> None:
        table, walk, film = self.table, self.table["walk"], self.table["film"]
        own = table["longest"][f"{table['height']['drop_m']:g}"]
        self.assertEqual(walk["of_m"], own["step_m"])
        self.assertEqual(walk["step_m"], round(walk["share"] * walk["of_m"], 2))
        self.assertAlmostEqual(walk["travelled_m"], 3 * walk["step_m"])
        moves, step = walk["moves"], walk["step_m"]
        self.assertEqual([(move["says"], move["lifts"]) for move in moves], list(MOVES))
        feet = {RIGHT: 0.0, LEFT: 0.0}
        over = {RIGHT: 0.5, LEFT: 0.5}
        for move in moves:
            with self.subTest(move=move["says"]):
                lifted = move["lifts"]
                for foot in (RIGHT, LEFT):
                    # Only the foot carried moves, forward by a whole number of steps, and the weight is never on it.
                    if foot == lifted:
                        self.assertIn(round((move["feet"][foot] - feet[foot]) / step, 6), (1.0, 2.0))
                        self.assertEqual((over[foot], move["over"][foot]), (0.0, 0.0))
                    else:
                        self.assertEqual(move["feet"][foot], feet[foot])
                self.assertAlmostEqual(sum(move["over"].values()), 1.0)
                if lifted is not None:
                    self.assertEqual(move["over"], over)
                feet, over = move["feet"], move["over"]
        self.assertEqual(feet, {RIGHT: walk["travelled_m"], LEFT: walk["travelled_m"]})
        self.assertEqual(over, {RIGHT: 0.5, LEFT: 0.5})
        # The frames: one standing, then the moves. The last frame of a carry has the foot down again.
        carried = [move["frames"] for move in moves if move["lifts"] is not None]
        self.assertEqual(film["frames"], 1 + sum(move["frames"] for move in moves))
        self.assertEqual(film["one_down"], sum(carried) - len(carried))
        self.assertEqual(film["both_down"], film["frames"] - film["one_down"])
        seconds = {"weight": 1.25, "half a step": 1.5, "a whole step": 2.0}
        for move in moves:
            took = seconds["weight"] if move["lifts"] is None else seconds[move["says"].split(", ")[1]]
            self.assertEqual(move["frames"], round(took * film["fps"]))

    def test_the_pelvis_goes_forward_while_both_feet_are_down_and_to_a_side_before_a_foot_is_lifted(self) -> None:
        walk, shift = self.table["walk"], self.table["shift"]
        moves = walk["moves"]
        self.assertAlmostEqual(sum(move["pelvis_forward_m"] for move in moves), walk["travelled_m"], places=3)
        self.assertAlmostEqual(sum(move["pelvis_right_m"] for move in moves), 0.0, places=3)
        for move in moves:
            with self.subTest(move=move["says"]):
                if move["lifts"] is not None:
                    # While a foot is carried the pelvis goes a little back and hardly to a side.
                    self.assertLess(move["pelvis_forward_m"], 0.0)
                    self.assertGreater(move["pelvis_forward_m"], -0.1)
                    self.assertLess(abs(move["pelvis_right_m"]), 1e-3)
                else:
                    self.assertGreater(move["pelvis_forward_m"], 0.0)
                    toward = move["over"][RIGHT] - move["over"][LEFT]
                    self.assertGreater(move["pelvis_right_m"] * (toward or 1.0), 0.0)
        # From over one foot to over the other the pelvis goes as far as it does with the feet side by side.
        across = shift[RIGHT]["pelvis_right_m"] - shift[LEFT]["pelvis_right_m"]
        for move in moves[2:7:2]:
            self.assertAlmostEqual(abs(move["pelvis_right_m"]), across, places=3)
            self.assertGreater(move["pelvis_forward_m"], walk["step_m"])

    def test_every_frame_keeps_its_weight_over_the_feet_that_are_down(self) -> None:
        table, film = self.table, self.table["film"]
        self.assertLess(film["off_target_m"], ON)
        self.assertLess(film["off_line_m"], ON)
        self.assertGreater(film["least_inside_m"], -ON)
        self.assertEqual(film["chosen"], film["frames"])
        self.assertEqual(film["least_inside_m"], min(move["least_inside_m"] for move in table["walk"]["moves"] if move["lifts"] is None))
        self.assertEqual(film["off_line_m"], max(-move["least_inside_m"] for move in table["walk"]["moves"] if move["lifts"] is not None))
        # On one foot the weight is at the middle of the part that is always down, as far from its ends as it can be.
        back, front = table["feet"]["pes_m"]
        self.assertAlmostEqual(film["least_along_m"], 0.5 * (front - back), places=4)
        # The pelvis stays between where it stands over each foot with the feet side by side.
        low, high = film["pelvis_right_m"]
        self.assertAlmostEqual(low, table["shift"][LEFT]["pelvis_right_m"], places=3)
        self.assertAlmostEqual(high, table["shift"][RIGHT]["pelvis_right_m"], places=3)
        self.assertLess(film["most_between_frames_deg"], 3.0)
        self.assertIn(film["coordinate"], table["joints"])

    def test_every_coordinate_keeps_inside_its_range_and_the_knees_bend_forward(self) -> None:
        joints, frames = self.table["joints"], self.table["film"]["frames"]
        self.assertEqual(sorted(joints), sorted([*COORDINATES, *(f"{name}_L" for name in COORDINATES)]))
        for name, one in joints.items():
            with self.subTest(coordinate=name):
                low, high = one["range"]
                self.assertGreaterEqual(one["used"][0], low)
                self.assertLessEqual(one["used"][1], high)
                self.assertLessEqual(one["used"][0], one["used"][1])
                self.assertLessEqual(one["at_an_end"], frames)
                if one["at_an_end"]:
                    self.assertTrue(one["used"][0] == low or one["used"][1] == high)
                # Both legs are given the same range.
                self.assertEqual(one["range"], joints[name.removesuffix("_L")]["range"])
        for knee in ("knee_angle", "knee_angle_L"):
            self.assertGreater(joints[knee]["used"][0], 0.0)
        # The right hip cannot swing in, so it stays where it rests and the knee takes the lean.
        self.assertEqual((joints["hip_abduction"]["used"], joints["hip_abduction"]["at_an_end"]), ([0.0, 0.0], frames))
        self.assertLess(joints["knee_varus"]["used"][1], 0.0)
        self.assertGreater(joints["hip_abduction_L"]["used"][0], 0.0)
        self.assertEqual((joints["knee_varus_L"]["used"], joints["knee_varus_L"]["at_an_end"]), ([0.0, 0.0], frames))

    def test_each_foot_is_down_but_while_it_is_carried(self) -> None:
        table, down = self.table, self.table["feet_down"]
        self.assertEqual(sorted(down), [RIGHT, LEFT])
        for foot in (RIGHT, LEFT):
            carried = [move["frames"] for move in table["walk"]["moves"] if move["lifts"] == foot]
            self.assertEqual(down[foot]["frames_down"], table["film"]["frames"] - sum(carried) + len(carried))
            self.assertLess(down[foot]["all_joints_down"], down[foot]["frames_down"])
            low, high = down[foot]["turns_deg"]
            self.assertLessEqual(low, high)
            self.assertLess(max(abs(low), abs(high)), 1.0)

    def test_every_pose_was_read_back_and_played(self) -> None:
        table, reader, played = self.table, self.table["reader"], self.played["played"]
        self.assertEqual(reader["poses"], table["film"]["frames"])
        self.assertLess(max(reader["worst_pelvis_m"], reader["worst_planted_m"]), table["solver"]["held_m"])
        self.assertEqual((played["frames"], played["film"], played["poses"]), (reader["poses"], [1, reader["poses"]], {}))
        self.assertLess(max(played["worst_m"].values()), played["tolerance_m"])
        self.assertEqual((played["bones"], played["drivers"], played["constraints"], played["meshes"], played["keyed"]), (13, 18, 0, 14, 25))
        # Every pose here says where its feet are, so the table explains that.
        self.assertIn("feet", self.played["about"])

    def test_the_page_states_what_the_tables_hold(self) -> None:
        table, played = self.table, self.played["played"]
        for row in (*shift_rows(table), *move_rows(table), *longest_rows(table), *joint_rows(table), *check_rows(table, self.played)):
            with self.subTest(row=row):
                self.assertIn(row, self.page)
        walk, film, shift, feet, height, joints, down = table["walk"], table["film"], table["shift"], table["feet"], table["height"], table["joints"], table["feet_down"]
        longest = list(table["longest"].values())
        apart = feet["lines_z"][RIGHT] - feet["lines_z"][LEFT]
        across = max(abs(move["pelvis_right_m"]) for move in walk["moves"])
        shifts = [move["pelvis_forward_m"] for move in walk["moves"][2:7:2]]
        carries = [-move["pelvis_forward_m"] for move in walk["moves"] if move["lifts"] is not None]
        knees = [joints[name]["used"] for name in ("knee_angle", "knee_angle_L")]
        seconds = f"{film['frames'] / film['fps']:.1f} seconds"
        title = self.page.splitlines()[0]
        self.assertTrue(title.startswith("# Bones V5 · "))
        for said in (
            f"walked {metres(walk['travelled_m'], 2)}",
            f"steps of {metres(walk['step_m'], 2)}",
            f"{metres(across, 2)} from side to side",
            f"from {metres(longest[0]['step_m'], 2)} to {metres(longest[-1]['step_m'], 2)}",
        ):
            self.assertIn(said, title)
        self.assertEqual({metres(forward, 2) for forward in shifts}, {metres(shifts[0], 2)})
        for said in (
            f"standing so again {metres(walk['travelled_m'], 2)} on",
            f"each step {metres(walk['step_m'], 2)}",
            f"with the hips {metres(height['hip_height_m'])} up",
            f"It is {film['frames']} poses, one for each frame of a film of {seconds}",
            f"In {film['both_down']} of them both feet are down",
            f"In the other {film['one_down']} one foot is in the air",
            f"within {micrometres(film['off_line_m'])} micrometres",
            f"The feet's lines are {metres(apart, 2)} apart",
            f"the pelvis is carried {metres(across)}",
            f"between {metres(film['pelvis_right_m'][0])} and {metres(film['pelvis_right_m'][1])} to the right of where it rests",
            f"the pelvis goes {metres(shifts[0], 2)} forward",
            f"by {metres(min(carries), 2)} to {metres(max(carries), 2)}",
            f"{metres(longest[0]['step_m'], 2)} with the hips {metres(hips_up(table, longest[0]['drop_m']))} up",
            f"{metres(longest[1]['step_m'], 2)} at the height of the walk",
            f"{metres(longest[2]['step_m'], 2)} at {metres(hips_up(table, longest[2]['drop_m']))}",
            f"{metres(longest[3]['step_m'], 2)} at {metres(hips_up(table, longest[3]['drop_m']))}",
            f"between {degrees(min(low for low, _ in knees))} and {degrees(max(high for _, high in knees))}",
            f"{metres(height['drop_m'])} below where the file rests it",
            f"{metres(-feet['middle_m'])} from either end of it",
            f"lifted {metres(height['clear_m'], 2)} at the middle of its swing",
            f"A shift of weight takes {walk['moves'][0]['frames']} frames, a half step {walk['moves'][1]['frames']} and a whole step {walk['moves'][3]['frames']}",
            f"{metres(shift['needs_m'][RIGHT])} to the left of the right foot's line",
            f"{metres(shift['needs_m'][LEFT])} to the left of the left foot's",
            f"{metres(across)} of pelvis to move the weight the {metres(apart, 2)}",
            f"with the {film['frames'] - 1} frames of the moves makes {film['frames']}",
            f"{longest[0]['tried']} of each move",
            f"halved down to {metres(longest[0]['fine_m'], 2)}",
            f"through {longest[1]['dense']['tried']} poses of each move",
            f"which is {100 * walk['share']:.0f}% of the longest at its height",
            f"through all {film['frames']} frames",
            f"in {down[RIGHT]['frames_down']} of the {film['frames']} frames",
            f"in {down[RIGHT]['all_joints_down']} of those for the right foot and {down[LEFT]['all_joints_down']} for the left",
            f"by up to {degrees(max(abs(turn) for foot in down.values() for turn in foot['turns_deg']), 2)}",
            f"by more than {degrees(film['most_between_frames_deg'])}",
            f"SciPy {table['solver']['scipy']}",
            f"Blender {played['blender']}",
            f"{played['bones']} bones, {played['drivers']} drivers, {played['meshes']} bone meshes",
            f"{played['keyed']} numbers keyed",
            f"through {played['frames']} frames both ground bones stay within {micrometres(played['worst_m']['planted'])} micrometres",
            f"In all {film['chosen']} the solver's choosing step ended",
            f"the walk is frames 1 to {played['film'][1]}",
        ):
            with self.subTest(said=said):
                self.assertIn(said, self.page)
        self.assertEqual(down[RIGHT]["frames_down"], down[LEFT]["frames_down"])

    def test_the_pictures_are_beside_the_page(self) -> None:
        for name in ("step.webp", "walk.webp"):
            data = (REVIEW / name).read_bytes()
            self.assertEqual((data[:4], data[8:12]), (b"RIFF", b"WEBP"))
            self.assertIn(f"]({name})", self.page)
        self.assertIsNone(re.search(r"\]\((?!https?://|#|\.\./|step\.|played\.|walk\.)[^)]*\)", self.page))

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target, anchor in re.findall(r"\]\(([^)#]*)(#[^)]*)?\)", self.page):
            if target.startswith("http"):
                continue
            with self.subTest(link=target + anchor):
                path = (REVIEW / target).resolve() if target else REVIEW / "README.md"
                self.assertTrue(path.exists())
                if anchor:
                    headings = re.findall(r"(?m)^#+ (.+)$", path.read_text(encoding="utf-8"))
                    self.assertIn(anchor[1:], [re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-") for heading in headings])
        self.assertEqual(sorted(path.name for path in REVIEW.iterdir()), ["README.md", "played.json", "step.json", "step.webp", "walk.webp"])

    def test_the_page_says_what_this_is_not_and_draws_no_plan(self) -> None:
        for said in (
            "Specialist review pending",
            "nothing here says the animal walked so",
            "Statics only",
            "that is what makes it a test of reach and weight and not a gait",
            "It is not how an animal walks",
            "The times are chosen for the film",
            "No pose was measured from an animal or a trackway",
            "Across the animal the file does not agree with itself",
            "is not a finding about the animal",
            "This study takes the file as it is given",
            "A foot is a line of joint centres",
            "That share is this study's choice",
            "no trackway was compared",
            "The longest step is a search's answer",
            "Nothing keeps a bone from passing through another",
            "no source was read for it",
            "OpenSim was not run",
            "Neither paper of the deposit was read",
            "Its licence was not looked up",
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
        walk, film, feet = table["walk"], table["film"], table["feet"]
        longest = list(table["longest"].values())
        across = max(abs(move["pelvis_right_m"]) for move in walk["moves"])
        for text in (readme, roadmap):
            self.assertIn("(docs/bones/v5/README.md)", text)
            self.assertIn(f"{metres(walk['travelled_m'], 2)} in {film['frames']} poses", text)
            self.assertIn(f"{metres(walk['step_m'], 2)}", text)
            self.assertIn(f"{metres(across, 2)}", text)
            self.assertIn(f"{metres(feet['lines_z'][RIGHT] - feet['lines_z'][LEFT], 2)} apart", text)
            self.assertIn(f"{metres(longest[0]['step_m'], 2)}", text)
            self.assertIn(f"{metres(longest[-1]['step_m'], 2)}", text)
            self.assertIn(f"within {micrometres(played['worst_m']['planted'])} micrometres of where each frame puts them through {played['frames']} frames", text)
        self.assertIn(f"three quarters of the {metres(walk['of_m'], 2)} longest", readme)
        self.assertEqual(walk["share"], 0.75)
        knees = [table["joints"][name]["used"] for name in ("knee_angle", "knee_angle_L")]
        for said in (
            f"{film['one_down']} of them on one foot with the weight on that foot's line within {micrometres(film['off_line_m'])} micrometres",
            ", ".join(metres(one["step_m"], 2) for one in longest[:2]) + f", {metres(longest[2]['step_m'], 2)} and {metres(longest[3]['step_m'], 2)}",
            ", ".join(metres(hips_up(table, one["drop_m"])) for one in longest[:2])
            + f", {metres(hips_up(table, longest[2]['drop_m']))} and {metres(hips_up(table, longest[3]['drop_m']))} up",
            f"{metres(walk['moves'][2]['pelvis_forward_m'], 2)} at each shift of weight",
            f"between {degrees(min(low for low, _ in knees))} and {degrees(max(high for _, high in knees))}",
        ):
            with self.subTest(said=said):
                self.assertIn(said, roadmap)
        self.assertIn("(docs/bones/v5/README.md)", credits)
        for recipe in ("bones-step", "bones-step-play", "bones-step-view"):
            self.assertIn(f"| `just {recipe}` |", readme)
        before = (ROOT / "docs" / "bones" / "v4" / "README.md").read_text(encoding="utf-8")
        # Once at the top, among the page's own links, and once where it says no foot is moved.
        self.assertIn("[Bones V5: this leg walked](../v5/README.md)", before.split("\n## ")[0])
        self.assertEqual(before.count("(../v5/README.md)"), 2)


if __name__ == "__main__":
    unittest.main()
