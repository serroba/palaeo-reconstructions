"""What the knees turned with the thighs held ask of each joint: the saved numbers.

The arithmetic is tested on made-up legs in `test_knee_turn_maths.py`.
These tests read the numbers saved beside the review page. They check
that those numbers agree with each other, with the chart drawn from
them, with what the twelfth and thirteenth refits saved of their own
turns and with what the first knee-turn study saved of the twelfth
refit's animal, and that the figures the page states are the saved
ones. They do not check that the animal is right.
"""

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = bool(importlib.util.find_spec("numpy"))
if HAVE:
    import knee_turn_chart as drawing
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "knee-turn-v2"
FIRST = REVIEWS / "knee-turn-v1"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
TURNED = ("03_Run", "04_Attack")
SIDES = ("L", "R")
SKINS = ("original", "shared", "third", "held")
ALIKE = {"flank_unturned": "shared", "held_unturned": "shared"}
# Each search's animal and the refit whose numbers describe its turns.
SEARCHED = {"third": "refit-v12", "held": "refit-v13"}
HELD = ("abduction_deg", "thigh_rotation_deg", "knee_hinge_off_deg", "ankle_hinge_off_deg")
KEPT = ("abduction_deg", "thigh_rotation_deg", "ankle_hinge_off_deg")
SHARED = ("ankle_off_its_axis_deg", "ankle_off_its_axis_at_least_deg", "knee_rotation_for_that_deg")
LEAN = "shank_to_line_deg"
# What the first study saved of a turn, which this one saves too.
FIRST_ASKED = (
    "turn_deg",
    "hip_rotation_deg",
    "abduction_added_deg",
    "hip_flexion_deg",
    "hip_twist_deg",
    "hip_swing_deg",
    "knee_deg",
    "ankle_rotation_deg",
    "ankle_abduction_deg",
    "ankle_flexion_deg",
    "ankle_twist_deg",
    "ankle_swing_deg",
    "knee_moved_m",
    "knee_moved_out_m",
)
ASKED = (*FIRST_ASKED, *SHARED, LEAN)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = read(REVIEW / "turn.json")
        cls.earlier = read(FIRST / "turn.json")

    def test_the_chart_draws_four_animals_and_the_first_three_keep_the_colours_the_first_study_gave_them(self):
        self.assertEqual([key for key, *_ in drawing.HELD["series"]], list(SKINS))
        theirs = {key: colour for key, _, _, colour in drawing.DRAWN["series"]}
        ours = {key: colour for key, _, _, colour in drawing.HELD["series"]}
        self.assertEqual({key: ours[key] for key in theirs}, theirs)
        self.assertEqual(ours["held"], drawing.FOURTH)
        self.assertEqual(len(set(ours.values())), 4)
        # Each line is named at its end, so no animal is told by colour alone.
        self.assertEqual(len({short for _, _, short, _ in drawing.HELD["series"]}), 4)

    def test_the_rows_are_the_first_studys(self):
        self.assertIs(drawing.HELD["rows"], drawing.DRAWN["rows"])
        self.assertEqual([what for what, *_ in drawing.HELD["rows"]], list(KEPT))

    def test_every_row_drawn_is_one_the_numbers_have_for_every_animal_drawn(self):
        shaped = drawing.shaped(self.told, drawing.HELD, drawing.HELD_FROM)
        for clip, many in CLIPS.items():
            self.assertEqual(shaped["by_frame"][clip]["frames"], self.told["by_frame"][clip]["frames"])
            for key in SKINS:
                for what in KEPT:
                    self.assertEqual(len(shaped["by_frame"][clip][key][what]), many, (clip, key, what))

    def test_what_is_drawn_is_the_right_legs_and_each_refits_rotation_is_drawn_from_the_most_inward_with_no_knee_turned(self):
        self.assertEqual(drawing.HELD_FROM, {"original": "original", "shared": "shared", "third": "shared", "held": "shared"})
        shaped = drawing.shaped(self.told, drawing.HELD, drawing.HELD_FROM)
        for key in SKINS:
            inward = min(value for clip in CLIPS for value in self.told["by_frame"][clip][drawing.HELD_FROM[key]]["thigh_rotation_deg"]["R"])
            self.assertLess(inward, 0.0)
            for clip in CLIPS:
                saved = self.told["by_frame"][clip][key]
                self.assertEqual(shaped["by_frame"][clip][key]["abduction_deg"], saved["abduction_deg"]["R"])
                self.assertEqual(shaped["by_frame"][clip][key]["ankle_hinge_off_deg"], saved["ankle_hinge_off_deg"]["R"])
                self.assertEqual(shaped["by_frame"][clip][key]["thigh_rotation_deg"], [value - inward for value in saved["thigh_rotation_deg"]["R"]])
        self.assertGreaterEqual(min(value for clip in CLIPS for key in SKINS for what in KEPT for value in shaped["by_frame"][clip][key][what]), 0.0)

    def test_a_number_below_the_floor_is_refused(self):
        told = json.loads(json.dumps(self.told))
        told["by_frame"]["01_Idle"]["held"]["abduction_deg"]["R"][0] = -1.0
        with self.assertRaises(ValueError):
            drawing.shaped(told, drawing.HELD, drawing.HELD_FROM)

    def test_the_saved_chart_is_what_the_saved_numbers_draw(self):
        self.assertEqual((REVIEW / "turn.svg").read_text(encoding="utf-8"), chart.figure(drawing.shaped(self.told, drawing.HELD, drawing.HELD_FROM), **drawing.HELD))

    def test_the_first_studys_figure_is_drawn_as_it_was(self):
        self.assertEqual(drawing.shaped(self.earlier), drawing.shaped(self.earlier, drawing.DRAWN, drawing.FROM))
        self.assertEqual((FIRST / "turn.svg").read_text(encoding="utf-8"), chart.figure(drawing.shaped(self.earlier), **drawing.DRAWN))


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = read(REVIEW / "turn.json")
        cls.earlier = read(FIRST / "turn.json")
        cls.refits = {key: read(REVIEWS / version / "refit.json") for key, version in SEARCHED.items()}

    def turn(self, key, clip, side="R"):
        return self.told["turns"][key]["clips"][clip][side]

    def series(self, key, clip, what, side="R"):
        return self.told["by_frame"][clip][key][what][side]

    def test_the_frames_are_the_ones_the_refits_counted(self):
        self.assertEqual(self.told["frames"], CLIPS)
        self.assertEqual(self.told["frames_in_all"], 389)
        for clip, many in CLIPS.items():
            self.assertEqual(len(self.told["by_frame"][clip]["frames"]), many)
            for refit in self.refits.values():
                self.assertEqual(refit["by_frame"][clip]["frames"], self.told["by_frame"][clip]["frames"])
        self.assertEqual(self.told["study"], "adult-knees-held.blend")

    def test_four_skins_are_saved_and_the_other_two_are_said_to_stand_as_the_refit_with_no_knee_turned(self):
        self.assertEqual(tuple(self.told["skins"]), SKINS)
        self.assertEqual({key: one["stands_as"] for key, one in self.told["stand_as"].items()}, ALIKE)
        for clip in CLIPS:
            self.assertEqual(set(self.told["by_frame"][clip]), {"frames", *SKINS})

    def test_every_series_has_a_number_for_every_frame_and_each_side(self):
        for clip, many in CLIPS.items():
            for key in SKINS:
                saved = self.told["by_frame"][clip][key]
                self.assertEqual(set(saved), {*KEPT, *SHARED} if key in SEARCHED else set(KEPT), (clip, key))
                for what, sides in saved.items():
                    self.assertEqual(set(sides), set(SIDES))
                    for side in SIDES:
                        self.assertEqual(len(sides[side]), many, (clip, key, what, side))

    def test_each_spread_is_the_least_and_the_most_of_its_series(self):
        for key in SKINS:
            for clip in CLIPS:
                frames = self.told["by_frame"][clip]["frames"]
                for side in SIDES:
                    legs = self.told["skins"][key]["legs"][clip][side]
                    self.assertEqual(set(legs), set(HELD))
                    for what in KEPT:
                        values = self.series(key, clip, what, side)
                        spread = legs[what]
                        self.assertEqual((spread["least"], spread["most"]), (min(values), max(values)))
                        self.assertEqual(values[frames.index(spread["at_most"])], spread["most"])
                        # Each is saved to five figures, so the difference of two is good to the last of them.
                        self.assertAlmostEqual(spread["spread"], spread["most"] - spread["least"], delta=2e-3)

    def test_the_twelfth_refits_animal_the_artists_and_the_unturned_measure_as_the_first_study_saved_them(self):
        for key in ("original", "shared", "third"):
            self.assertEqual(self.told["skins"][key]["legs"], self.earlier["skins"][key]["legs"], key)
            for clip in CLIPS:
                for what in KEPT:
                    self.assertEqual(self.told["by_frame"][clip][key][what], self.earlier["by_frame"][clip][key][what], (clip, key, what))
        for clip, sides in self.earlier["turns"]["third"]["clips"].items():
            for side, theirs in sides.items():
                mine = self.turn("third", clip, side)
                for what, value in theirs.items():
                    if isinstance(value, dict):
                        self.assertEqual({name: mine[what][name] for name in FIRST_ASKED}, value, (clip, side, what))
                    else:
                        self.assertEqual(mine[what], value, (clip, side, what))
        self.assertEqual(self.told["metres_for_one_file_unit"], self.earlier["metres_for_one_file_unit"])

    def test_only_the_run_and_the_attack_are_turned_and_only_the_right_knee(self):
        for key, refit in SEARCHED.items():
            self.assertEqual({clip: list(sides) for clip, sides in self.told["turns"][key]["clips"].items()}, {clip: ["R"] for clip in TURNED})
            self.assertEqual(self.told["turns"][key]["beside"], "shared")
            self.assertEqual(self.told["turns"][key]["refit"], refit)

    def test_an_animal_with_a_knee_turned_stands_as_the_one_with_none_wherever_no_knee_is_turned(self):
        for key in SEARCHED:
            for clip in CLIPS:
                for side in SIDES:
                    built = self.series(key, clip, "ankle_off_its_axis_deg", side)
                    for what in KEPT:
                        mine, theirs = self.series(key, clip, what, side), self.series("shared", clip, what, side)
                        for at, value in enumerate(built):
                            if value == 0.0:
                                self.assertAlmostEqual(mine[at], theirs[at], places=3, msg=(key, clip, side, what, at))
                    if clip not in TURNED or side == "L":
                        self.assertEqual(set(built), {0.0}, (key, clip, side))

    def test_every_turn_is_the_one_its_refit_describes(self):
        for key, refit in self.refits.items():
            for clip in TURNED:
                theirs, mine = refit["turned"][clip]["sides"]["R"], self.turn(key, clip)
                self.assertEqual(theirs["frames_turned"], mine["frames_turned"])
                self.assertAlmostEqual(theirs["given_deg"]["most"], mine["most"]["turn_deg"], places=2)
                self.assertAlmostEqual(theirs["knee_moved_m"]["most"], mine["most"]["knee_moved_m"], places=3)
                self.assertEqual(sum(value > 0 for value in self.series(key, clip, "ankle_off_its_axis_deg")), mine["frames_turned"])

    def test_every_number_asked_of_a_turn_is_saved(self):
        for key in SEARCHED:
            for clip in TURNED:
                mine = self.turn(key, clip)
                self.assertEqual(tuple(mine["most"]), ASKED)
                self.assertEqual(tuple(mine["at_the_largest_turn"]), ASKED)
                self.assertEqual(tuple(mine["where_the_ankle_is_farthest_off_its_axis"]), ("turn_deg", *SHARED, LEAN))
                self.assertEqual(tuple(mine["mean_where_turned"]), (*SHARED, LEAN))
                self.assertEqual(mine["at_the_largest_turn"]["turn_deg"], mine["most"]["turn_deg"])
                for what in ASKED:
                    self.assertLessEqual(mine["at_the_largest_turn"][what], mine["most"][what] + 1e-9, (key, clip, what))

    def test_the_knee_is_asked_for_nothing_by_the_search(self):
        for key in SEARCHED:
            for clip in TURNED:
                self.assertLess(self.turn(key, clip)["most"]["knee_deg"], 1e-4)

    def test_what_is_told_of_sharing_is_what_the_frames_have(self):
        for key in SEARCHED:
            for clip in TURNED:
                mine, frames = self.turn(key, clip), self.told["by_frame"][clip]["frames"]
                turned = [at for at, value in enumerate(self.series(key, clip, "ankle_off_its_axis_deg")) if value > 0]
                for what in SHARED:
                    values = self.series(key, clip, what)
                    self.assertEqual(mine["most"][what], max(values))
                    self.assertAlmostEqual(mine["mean_where_turned"][what], sum(values[at] for at in turned) / len(turned), places=3)
                    self.assertEqual(mine["where_the_ankle_is_farthest_off_its_axis"][what], values[frames.index(mine["frame_where_the_ankle_is_farthest_off_its_axis"])])
                    self.assertEqual(mine["at_the_largest_turn"][what], values[frames.index(mine["frame_of_the_largest_turn"])])
                self.assertEqual(mine["where_the_ankle_is_farthest_off_its_axis"]["ankle_off_its_axis_deg"], mine["most"]["ankle_off_its_axis_deg"])
                least = self.series(key, clip, "ankle_off_its_axis_at_least_deg")
                self.assertEqual(mine["frames_the_ankle_is_left_off_its_axis_by_more_than"], {f"{over}_deg": sum(least[at] > over for at in turned) for over in (5, 10)})

    def test_a_knee_that_shares_a_turn_never_leaves_the_ankle_farther_off_and_is_always_asked_for_something(self):
        for key in SEARCHED:
            for clip in TURNED:
                built, least, spin = (self.series(key, clip, what) for what in SHARED)
                for at, value in enumerate(built):
                    if value == 0.0:
                        self.assertEqual((least[at], spin[at]), (0.0, 0.0))
                        continue
                    self.assertLessEqual(least[at], value)
                    self.assertGreater(least[at], 0.0)
                    self.assertGreater(spin[at], 0.0)
                self.assertLess(sum(least), 0.7 * sum(built))
                # The knee is never asked to rotate by more than the knee was turned.
                self.assertLess(self.turn(key, clip)["most"]["knee_rotation_for_that_deg"], self.turn(key, clip)["most"]["turn_deg"])

    def test_holding_the_thighs_asks_no_more_of_any_joint_in_any_frame(self):
        for clip in TURNED:
            for what in SHARED:
                freely, held = self.series("third", clip, what), self.series("held", clip, what)
                self.assertTrue(all(mine <= theirs + 1e-6 for mine, theirs in zip(held, freely, strict=True)), (clip, what))
            for what in ("hip_rotation_deg", "abduction_added_deg", "hip_flexion_deg", "ankle_rotation_deg", "ankle_abduction_deg", "ankle_flexion_deg", *SHARED):
                self.assertLessEqual(self.turn("held", clip)["most"][what], self.turn("third", clip)["most"][what] + 1e-6, (clip, what))

    def test_the_thighs_are_held_to_the_artists_reach_and_the_twelfth_refits_are_not(self):
        reach = self.told["thighs_held_to_deg"]
        self.assertEqual(reach, self.refits["held"]["settings"]["held_to_deg"])
        slack = self.refits["held"]["settings"]["hold_slack_deg"]
        every = {key: max(max(self.series(key, clip, "abduction_deg", side)) for clip in CLIPS for side in SIDES) for key in SKINS}
        self.assertEqual(self.told["farthest_a_thigh_stands_out_deg"], {"the_artists_animal": every["original"], "the_thirteenth_refits": every["held"]})
        self.assertAlmostEqual(every["original"], reach, places=3)
        self.assertLessEqual(every["held"], reach + slack + 1e-3)
        self.assertGreater(every["third"], reach + 10.0)
        for key in SEARCHED:
            for clip in TURNED:
                mine = self.turn(key, clip)
                self.assertEqual(mine["most_abduction_deg"], max(self.series(key, clip, "abduction_deg")))
                self.assertEqual(mine["most_abduction_deg_with_no_knee_turned"], max(self.series("shared", clip, "abduction_deg")))
                self.assertEqual(mine["most_abduction_deg_in_the_artists_animal"], max(self.series("original", clip, "abduction_deg")))

    def test_holding_the_thigh_takes_more_from_the_abduction_asked_than_from_the_rotation(self):
        run = {key: self.turn(key, "03_Run")["most"] for key in SEARCHED}
        fell = {what: 1 - run["held"][what] / run["third"][what] for what in ("abduction_added_deg", "hip_rotation_deg")}
        self.assertGreater(fell["abduction_added_deg"], 0.4)
        self.assertLess(fell["hip_rotation_deg"], 0.15)
        attack = {key: self.turn(key, "04_Attack")["most"] for key in SEARCHED}
        self.assertEqual(attack["held"]["hip_rotation_deg"], attack["third"]["hip_rotation_deg"])
        self.assertLess(attack["held"]["abduction_added_deg"], attack["third"]["abduction_added_deg"])
        for clip in TURNED:
            most = self.turn("held", clip)["most"]
            self.assertGreater(most["hip_rotation_deg"], most["abduction_added_deg"] + 5.0)

    def test_the_held_thigh_is_rotated_outward_farther_than_any_leg_with_no_knee_turned(self):
        unturned = max(self.told["skins"][key]["legs"][clip][side]["thigh_rotation_deg"]["most"] for key in ("original", "shared") for clip in CLIPS for side in SIDES)
        for clip in TURNED:
            mine, frames = self.turn("held", clip), self.told["by_frame"][clip]["frames"]
            values = self.series("held", clip, "thigh_rotation_deg")
            self.assertEqual(mine["thigh_rotated_outward_deg"], {"most": max(values), "at_most": frames[values.index(max(values))]})
            self.assertEqual(mine["thigh_rotated_outward_deg_with_no_knee_turned"]["most"], max(self.series("shared", clip, "thigh_rotation_deg")))
            self.assertEqual(mine["thigh_rotated_outward_deg_in_the_artists_animal"]["most"], max(self.series("original", clip, "thigh_rotation_deg")))
            self.assertGreater(mine["thigh_rotated_outward_deg"]["most"], unturned + 4.5)
            self.assertLess(mine["thigh_rotated_outward_deg"]["most"], self.turn("third", clip)["thigh_rotated_outward_deg"]["most"])

    def test_the_attacks_turns_are_larger_and_given_where_the_shank_leans_farther_from_the_line(self):
        for key in SEARCHED:
            run, attack = self.turn(key, "03_Run"), self.turn(key, "04_Attack")
            self.assertGreater(attack["mean_turn_deg_where_turned"], run["mean_turn_deg_where_turned"] + 5.0)
            self.assertGreater(attack["mean_where_turned"][LEAN], run["mean_where_turned"][LEAN] + 5.0)
            self.assertGreater(attack["mean_where_turned"]["ankle_off_its_axis_at_least_deg"], 2 * run["mean_where_turned"]["ankle_off_its_axis_at_least_deg"])
            self.assertGreater(attack["at_the_largest_turn"][LEAN], run["at_the_largest_turn"][LEAN])

    def test_the_checks_the_run_made_are_recorded(self):
        checks, settings = self.told["checks"], self.told["settings"]
        self.assertLess(checks["most_a_turn_differs_from_one_about_the_line_from_hip_to_ankle_deg"], settings["foretold_within_deg"])
        self.assertLess(checks["most_the_least_differs_from_the_lean_of_the_axis_deg"], settings["the_least_is_the_lean_within_deg"])
        self.assertLess(checks["most_the_least_differs_from_what_the_turn_alone_foretells_deg"], settings["the_least_is_the_lean_within_deg"])
        for said in (
            "every_turn_is_the_one_its_refit_describes",
            "every_turn_turns_the_thighs_front_out_and_the_foots_in",
            "the_knees_share_turns_the_shanks_front_inward_in_every_frame",
            "the_knees_share_is_never_more_than_the_turn",
            "the_twelfth_refits_animal_measures_as_the_first_study_saved_it",
        ):
            self.assertIs(checks[said], True)
        self.assertEqual(self.told["version"], "knee-turn-v2")
        self.assertEqual(set(self.told["about"]), {"abduction_deg", "thigh_rotation_deg", "hinge_off_deg", "asked", "shared", "by_frame"})


@unittest.skipUnless(HAVE, NEEDS)
class StatedTest(unittest.TestCase):
    """Each figure the review page states, as the page rounds it."""

    @classmethod
    def setUpClass(cls):
        cls.told = read(REVIEW / "turn.json")

    def most(self, key, clip):
        return self.told["turns"][key]["clips"][clip]["R"]

    def test_what_each_turn_asks(self):
        # Twelfth and thirteenth refit, run then attack: frames turned, largest turn, mean turn, and what the hip and the ankle are asked at most.
        stated = {
            ("third", "03_Run"): (26, 24.0, 12.4, 22.6, 15.4, 3.9, 14.6, 18.4, 13.3, 0.30),
            ("third", "04_Attack"): (56, 24.0, 18.1, 20.4, 15.1, 3.5, 22.6, 13.6, 10.9, 0.32),
            ("held", "03_Run"): (25, 20.0, 8.4, 19.4, 8.7, 1.4, 12.7, 15.9, 8.4, 0.18),
            ("held", "04_Attack"): (56, 24.0, 17.3, 20.4, 13.9, 3.2, 22.3, 12.3, 9.9, 0.30),
        }
        for (key, clip), (frames, turn, mean, rotation, abduction, flexion, ankle_rotation, ankle_abduction, ankle_flexion, out) in stated.items():
            mine, most = self.most(key, clip), self.most(key, clip)["most"]
            self.assertEqual(mine["frames_turned"], frames)
            self.assertAlmostEqual(most["turn_deg"], turn, places=1)
            self.assertAlmostEqual(mine["mean_turn_deg_where_turned"], mean, delta=0.05)
            for what, said in (
                ("hip_rotation_deg", rotation),
                ("abduction_added_deg", abduction),
                ("hip_flexion_deg", flexion),
                ("ankle_rotation_deg", ankle_rotation),
                ("ankle_abduction_deg", ankle_abduction),
                ("ankle_flexion_deg", ankle_flexion),
            ):
                self.assertAlmostEqual(most[what], said, delta=0.05, msg=(key, clip, what))
            self.assertAlmostEqual(most["knee_moved_out_m"], out, delta=0.005)

    def test_where_each_thigh_stands(self):
        # Farthest out sideways, and farthest rotated outward past rest: the animal's, with no knee turned, and the artist's.
        stated = {
            ("third", "03_Run"): (40.5, 25.6, 29.8, 12.4, 2.2, 2.4),
            ("third", "04_Attack"): (33.0, 20.2, 23.8, 11.4, -3.8, -2.8),
            ("held", "03_Run"): (29.8, 25.6, 29.8, 9.8, 2.2, 2.4),
            ("held", "04_Attack"): (29.4, 20.2, 23.8, 10.4, -3.8, -2.8),
        }
        for (key, clip), (out, out_unturned, out_artists, rotated, rotated_unturned, rotated_artists) in stated.items():
            mine = self.most(key, clip)
            for said, saved in (
                (out, mine["most_abduction_deg"]),
                (out_unturned, mine["most_abduction_deg_with_no_knee_turned"]),
                (out_artists, mine["most_abduction_deg_in_the_artists_animal"]),
                (rotated, mine["thigh_rotated_outward_deg"]["most"]),
                (rotated_unturned, mine["thigh_rotated_outward_deg_with_no_knee_turned"]["most"]),
                (rotated_artists, mine["thigh_rotated_outward_deg_in_the_artists_animal"]["most"]),
            ):
                self.assertAlmostEqual(saved, said, delta=0.05, msg=(key, clip))
        self.assertAlmostEqual(self.told["thighs_held_to_deg"], 29.8, delta=0.05)
        # The most a thigh is rotated outward past rest in any clip with no knee turned: the artist's animal, then the refit, left then right.
        for key, said in (("original", (5.0, 2.7)), ("shared", (4.7, 2.4))):
            legs = self.told["skins"][key]["legs"]
            for side, value in zip(SIDES, said, strict=True):
                self.assertAlmostEqual(max(legs[clip][side]["thigh_rotation_deg"]["most"] for clip in CLIPS), value, delta=0.05, msg=(key, side))

    def test_what_sharing_a_turn_with_the_knee_would_leave(self):
        # As built at most and on average, the least at most and on average, the knee's rotation at most and on average,
        # the frames left more than 5 and more than 10 degrees off, and the shank's lean at the largest turn and on average.
        stated = {
            ("third", "03_Run"): (22.4, 11.7, 12.3, 5.0, 22.0, 10.2, 9, 5, 37.3, 35.5),
            ("third", "04_Attack"): (23.1, 17.7, 15.7, 11.1, 19.3, 13.8, 50, 38, 40.9, 42.8),
            ("held", "03_Run"): (19.4, 8.0, 5.9, 2.9, 19.0, 7.2, 2, 0, 20.0, 35.5),
            ("held", "04_Attack"): (22.9, 16.9, 14.9, 10.7, 19.3, 13.1, 49, 37, 40.9, 42.8),
        }
        for (key, clip), (built, built_mean, least, least_mean, spin, spin_mean, over_5, over_10, lean, lean_mean) in stated.items():
            mine = self.most(key, clip)
            for said, saved in (
                (built, mine["most"]["ankle_off_its_axis_deg"]),
                (built_mean, mine["mean_where_turned"]["ankle_off_its_axis_deg"]),
                (least, mine["most"]["ankle_off_its_axis_at_least_deg"]),
                (least_mean, mine["mean_where_turned"]["ankle_off_its_axis_at_least_deg"]),
                (spin, mine["most"]["knee_rotation_for_that_deg"]),
                (spin_mean, mine["mean_where_turned"]["knee_rotation_for_that_deg"]),
                (lean, mine["at_the_largest_turn"][LEAN]),
                (lean_mean, mine["mean_where_turned"][LEAN]),
            ):
                self.assertAlmostEqual(saved, said, delta=0.05, msg=(key, clip, said))
            self.assertEqual(mine["frames_the_ankle_is_left_off_its_axis_by_more_than"], {"5_deg": over_5, "10_deg": over_10})

    def test_the_frame_where_each_ankle_is_farthest_off(self):
        # The frame, the turn there, as built, the least and the knee's rotation for it.
        stated = {
            ("third", "03_Run"): (13, 23.1, 22.4, 4.4, 22.0),
            ("third", "04_Attack"): (34, 23.4, 23.1, 15.7, 17.2),
            ("held", "03_Run"): (13, 20.0, 19.4, 3.9, 19.0),
            ("held", "04_Attack"): (70, 23.7, 22.9, 12.9, 19.0),
        }
        for (key, clip), (frame, turn, built, least, spin) in stated.items():
            mine = self.most(key, clip)
            self.assertEqual(mine["frame_where_the_ankle_is_farthest_off_its_axis"], frame)
            there = mine["where_the_ankle_is_farthest_off_its_axis"]
            for said, saved in ((turn, there["turn_deg"]), (built, there["ankle_off_its_axis_deg"]), (least, there["ankle_off_its_axis_at_least_deg"]), (spin, there["knee_rotation_for_that_deg"])):
                self.assertAlmostEqual(saved, said, delta=0.05, msg=(key, clip, said))

    def test_the_least_beside_a_flat_legs_at_the_thirteenth_refits_largest_turns(self):
        # The frame, the least there, and what a leg with its joints in one plane would have for the same turn and lean.
        stated = {"03_Run": (13, 3.9, 6.7), "04_Attack": (71, 12.5, 15.5)}
        for clip, (frame, least, flat) in stated.items():
            mine = self.most("held", clip)
            there = mine["at_the_largest_turn"]
            self.assertEqual(mine["frame_of_the_largest_turn"], frame)
            self.assertAlmostEqual(there["ankle_off_its_axis_at_least_deg"], least, delta=0.05)
            wanted = math.degrees(math.asin(math.sin(math.radians(there["turn_deg"])) * math.sin(math.radians(there[LEAN]))))
            self.assertAlmostEqual(wanted, flat, delta=0.05)
        self.assertEqual(self.most("third", "04_Attack")["frame_of_the_largest_turn"], 71)
        self.assertEqual(self.most("third", "04_Attack")["at_the_largest_turn"]["hip_rotation_deg"], self.most("held", "04_Attack")["most"]["hip_rotation_deg"])
        self.assertEqual(round(self.told["checks"]["most_the_least_differs_from_what_the_turn_alone_foretells_deg"], 4), 0.0002)

    def test_the_two_refits_differ_in_seventeen_frames_of_the_run_and_sixteen_of_the_attack(self):
        for clip, said in (("03_Run", 17), ("04_Attack", 16)):
            freely, held = (self.told["by_frame"][clip][key]["abduction_deg"]["R"] for key in ("third", "held"))
            self.assertEqual(sum(abs(mine - theirs) > 1e-3 for mine, theirs in zip(held, freely, strict=True)), said)
        for clip in ("01_Idle", "02_Walk"):
            for key in ("third", "held"):
                self.assertEqual(self.told["by_frame"][clip][key]["abduction_deg"], self.told["by_frame"][clip]["shared"]["abduction_deg"])
                self.assertEqual(self.told["by_frame"][clip][key]["thigh_rotation_deg"], self.told["by_frame"][clip]["shared"]["thigh_rotation_deg"])
                self.assertEqual(self.told["by_frame"][clip][key]["ankle_hinge_off_deg"], self.told["by_frame"][clip]["shared"]["ankle_hinge_off_deg"])
        for clip in CLIPS:
            for key in ("third", "held"):
                for what in KEPT:
                    self.assertEqual(self.told["by_frame"][clip][key][what]["L"], self.told["by_frame"][clip]["shared"][what]["L"])

    def test_how_much_of_what_the_ankle_is_asked_the_knee_could_take(self):
        # Summed over the turned frames, the share of the ankle's distance from its axis that the knee's rotation removes.
        stated = {("third", "03_Run"): 57, ("third", "04_Attack"): 37, ("held", "03_Run"): 63, ("held", "04_Attack"): 37}
        for (key, clip), said in stated.items():
            built, least = (self.told["by_frame"][clip][key][what]["R"] for what in ("ankle_off_its_axis_deg", "ankle_off_its_axis_at_least_deg"))
            self.assertEqual(round(100 * (1 - sum(least) / sum(built))), said, (key, clip))

    def test_the_ankles_hinge_line_strays_in_the_artists_own_animal(self):
        # How far the right ankle's hinge line lies from its mean place on the shank at most, in the run and in the attack.
        stated = {"original": (38.5, 20.7), "shared": (37.8, 21.2), "third": (49.5, 33.3), "held": (47.1, 30.9)}
        for key, said in stated.items():
            legs = self.told["skins"][key]["legs"]
            for clip, value in zip(TURNED, said, strict=True):
                self.assertAlmostEqual(legs[clip]["R"]["ankle_hinge_off_deg"]["most"], value, delta=0.051, msg=(key, clip))


if __name__ == "__main__":
    unittest.main()
