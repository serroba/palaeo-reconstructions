"""What each turned knee asks of the hip, the knee and the ankle: the saved numbers.

The arithmetic of the angles is tested on made-up legs in
`test_knee_turn_maths.py`. These tests read the numbers saved beside the
review page. They check that those numbers agree with each other, with
the chart drawn from them and with what the eighth, tenth and twelfth
refits saved of their own turns, not that the animal is right.
"""

import importlib.util
import json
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
    import knee_turn_maths as turning
    import refit_knees_flank_chart as twelfth
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "knee-turn-v1"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
SIDES = ("L", "R")
# The skins saved, and the four that stand exactly as one of them in every frame.
SKINS = ("original", "shared", "knees", "again", "third")
ALIKE = {"belly_unturned": "shared", "flank_unturned": "shared", "belly": "knees", "flank": "again"}
# Each search's animal, the refit whose numbers describe its turns, and the largest turn that refit's search could give.
SEARCHED = {"knees": "refit-v8", "again": "refit-v10", "third": "refit-v12"}
HELD = ("abduction_deg", "thigh_rotation_deg", "knee_hinge_off_deg", "ankle_hinge_off_deg")
KEPT = ("abduction_deg", "thigh_rotation_deg", "ankle_hinge_off_deg")
ASKED = (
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


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "turn.json").read_text(encoding="utf-8"))

    def test_the_chart_draws_the_artists_animal_one_with_no_knee_turned_and_the_twelfth_refits(self):
        self.assertEqual([key for key, *_ in drawing.DRAWN["series"]], ["original", "shared", "third"])
        theirs = {key: colour for key, _, _, colour in twelfth.IN_MOTION["series"]}
        ours = {key: colour for key, _, _, colour in drawing.DRAWN["series"]}
        self.assertEqual((ours["original"], ours["third"]), (theirs["original"], theirs["third"]))
        self.assertEqual(len(set(ours.values())), 3)

    def test_every_row_drawn_is_one_the_numbers_have_for_every_animal_drawn(self):
        rows = [what for what, *_ in drawing.DRAWN["rows"]]
        self.assertEqual(rows, list(KEPT))
        shaped = drawing.shaped(self.told)
        for clip, many in CLIPS.items():
            for key, *_ in drawing.DRAWN["series"]:
                for what in rows:
                    self.assertEqual(len(shaped["by_frame"][clip][key][what]), many, (clip, key, what))

    def test_what_is_drawn_is_the_right_legs_and_the_rotation_is_drawn_from_the_most_inward_with_no_knee_turned(self):
        self.assertEqual(drawing.SIDE, "R")
        self.assertEqual(drawing.FROM, {"original": "original", "shared": "shared", "third": "shared"})
        shaped = drawing.shaped(self.told)
        for key, *_ in drawing.DRAWN["series"]:
            inward = min(value for clip in CLIPS for value in self.told["by_frame"][clip][drawing.FROM[key]]["thigh_rotation_deg"]["R"])
            self.assertLess(inward, 0.0)
            for clip in CLIPS:
                saved = self.told["by_frame"][clip][key]
                self.assertEqual(shaped["by_frame"][clip][key]["abduction_deg"], saved["abduction_deg"]["R"])
                self.assertEqual(shaped["by_frame"][clip][key]["ankle_hinge_off_deg"], saved["ankle_hinge_off_deg"]["R"])
                self.assertEqual(shaped["by_frame"][clip][key]["thigh_rotation_deg"], [value - inward for value in saved["thigh_rotation_deg"]["R"]])
        # The animal with no knee turned touches the floor of its row, and nothing is drawn below it.
        self.assertEqual(min(value for clip in CLIPS for value in shaped["by_frame"][clip]["shared"]["thigh_rotation_deg"]), 0.0)
        self.assertGreaterEqual(min(value for clip in CLIPS for key, *_ in drawing.DRAWN["series"] for what in KEPT for value in shaped["by_frame"][clip][key][what]), 0.0)

    def test_a_number_below_the_floor_is_refused(self):
        told = json.loads(json.dumps(self.told))
        told["by_frame"]["01_Idle"]["original"]["abduction_deg"]["R"][0] = -1.0
        with self.assertRaises(ValueError):
            drawing.shaped(told)

    def test_the_saved_chart_is_what_the_saved_numbers_draw(self):
        self.assertEqual((REVIEW / "turn.svg").read_text(encoding="utf-8"), chart.figure(drawing.shaped(self.told), **drawing.DRAWN))


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "turn.json").read_text(encoding="utf-8"))
        cls.refits = {key: json.loads((REVIEWS / version / "refit.json").read_text(encoding="utf-8")) for key, version in SEARCHED.items()}

    def test_the_frames_are_the_ones_the_refits_counted(self):
        self.assertEqual(self.told["frames"], CLIPS)
        self.assertEqual(self.told["frames_in_all"], 389)
        for clip, many in CLIPS.items():
            self.assertEqual(len(self.told["by_frame"][clip]["frames"]), many)
            for numbers in self.refits.values():
                self.assertEqual(self.told["by_frame"][clip]["frames"], numbers["by_frame"][clip]["frames"])

    def test_five_skins_are_saved_and_the_other_four_are_said_to_stand_as_one_of_them(self):
        self.assertEqual(tuple(self.told["skins"]), SKINS)
        self.assertEqual({key: one["stands_as"] for key, one in self.told["stand_as"].items()}, ALIKE)
        for clip in CLIPS:
            self.assertEqual(sorted(self.told["by_frame"][clip]), sorted(("frames", *SKINS)))

    def test_every_series_has_a_number_for_every_frame_and_each_side(self):
        for clip, many in CLIPS.items():
            for key in SKINS:
                self.assertEqual(tuple(self.told["by_frame"][clip][key]), KEPT)
                for what in KEPT:
                    for side in SIDES:
                        self.assertEqual(len(self.told["by_frame"][clip][key][what][side]), many, (clip, key, what, side))

    def test_each_spread_is_the_least_and_the_most_of_its_series(self):
        for key in SKINS:
            for clip in CLIPS:
                frames = self.told["by_frame"][clip]["frames"]
                for side in SIDES:
                    legs = self.told["skins"][key]["legs"][clip][side]
                    self.assertEqual(tuple(legs), HELD)
                    for what in KEPT:
                        series = self.told["by_frame"][clip][key][what][side]
                        self.assertEqual((legs[what]["least"], legs[what]["most"]), (min(series), max(series)), (key, clip, side, what))
                        self.assertEqual(series[frames.index(legs[what]["at_most"])], legs[what]["most"])
                        self.assertEqual(series[frames.index(legs[what]["at_least"])], legs[what]["least"])
                    for what in HELD:
                        # Each of the three is saved to five figures, so the saved spread may differ from the difference of the saved ends in its fourth decimal.
                        self.assertAlmostEqual(legs[what]["spread"], legs[what]["most"] - legs[what]["least"], delta=2e-3)

    def test_an_animal_with_a_knee_turned_stands_as_the_one_with_none_wherever_no_knee_is_turned(self):
        for key in SEARCHED:
            turned = self.told["turns"][key]["clips"]
            for clip in CLIPS:
                for side in SIDES:
                    if side in turned.get(clip, {}):
                        continue
                    for what in KEPT:
                        self.assertEqual(self.told["by_frame"][clip][key][what][side], self.told["by_frame"][clip]["shared"][what][side], (key, clip, side, what))

    def test_only_the_run_and_the_attack_are_turned_and_the_left_knee_only_by_the_eighth_refit(self):
        sides = {key: {clip: sorted(one) for clip, one in self.told["turns"][key]["clips"].items()} for key in SEARCHED}
        self.assertEqual(sides["knees"], {"03_Run": ["L", "R"], "04_Attack": ["R"]})
        self.assertEqual(sides["again"], {"03_Run": ["R"], "04_Attack": ["R"]})
        self.assertEqual(sides["third"], {"03_Run": ["R"], "04_Attack": ["R"]})

    def test_every_turn_is_the_one_its_refit_describes(self):
        for key, version in SEARCHED.items():
            self.assertEqual(self.told["turns"][key]["refit"], version)
            described = self.refits[key]["turned"]
            for clip, sides in self.told["turns"][key]["clips"].items():
                self.assertEqual(sorted(sides), sorted(described[clip]["sides"]))
                for side, mine in sides.items():
                    theirs = described[clip]["sides"][side]
                    self.assertEqual(mine["frames_turned"], theirs["frames_turned"])
                    self.assertAlmostEqual(mine["most"]["turn_deg"], theirs["given_deg"]["most"], places=2)
                    self.assertAlmostEqual(mine["mean_turn_deg_where_turned"], theirs["mean_deg_where_turned"], delta=2e-3 * theirs["mean_deg_where_turned"])
                    self.assertAlmostEqual(mine["most"]["knee_moved_m"], theirs["knee_moved_m"]["most"], delta=2e-3 * theirs["knee_moved_m"]["most"])
            self.assertEqual(sorted(self.told["turns"][key]["clips"]), sorted(clip for clip, one in described.items() if one["sides"]))

    def test_the_knee_is_asked_for_nothing(self):
        for key in SEARCHED:
            for sides in self.told["turns"][key]["clips"].values():
                for mine in sides.values():
                    self.assertLess(mine["most"]["knee_deg"], self.told["settings"]["no_turn_under_deg"])

    def test_the_hip_is_asked_for_more_rotation_than_abduction_and_for_little_flexion(self):
        for key in SEARCHED:
            for sides in self.told["turns"][key]["clips"].values():
                for mine in sides.values():
                    for told in (mine["most"], mine["at_the_largest_turn"]):
                        self.assertGreater(told["hip_rotation_deg"], told["abduction_added_deg"])
                        self.assertGreater(told["abduction_added_deg"], 4.0)
                        self.assertLess(told["hip_flexion_deg"], 4.0)
                        self.assertLess(told["hip_rotation_deg"], told["turn_deg"])
                        # The second way of telling it: more twist than swing, and the swing is nearly all abduction.
                        self.assertGreater(told["hip_twist_deg"], told["hip_swing_deg"])
                        self.assertLess(told["abduction_added_deg"], told["hip_swing_deg"])
                        self.assertGreater(told["abduction_added_deg"], 0.95 * told["hip_swing_deg"])

    def test_the_two_ways_of_telling_a_rotation_agree(self):
        most = self.told["checks"]["most_the_two_ways_of_telling_a_rotation_differ_deg"]
        self.assertLess(most, 2.5)
        worst = 0.0
        for key in SEARCHED:
            for sides in self.told["turns"][key]["clips"].values():
                for mine in sides.values():
                    told = mine["at_the_largest_turn"]
                    worst = max(worst, abs(told["hip_rotation_deg"] - told["hip_twist_deg"]), abs(told["ankle_rotation_deg"] - told["ankle_twist_deg"]))
        self.assertLessEqual(worst, most + 2e-3)
        self.assertGreater(worst, 0.1)

    def test_a_turn_is_split_as_the_arithmetic_foretells(self):
        # A twist and a swing of one turn about one line: sin²(swing / 2) + sin²(turn / 2) cos²(between) = sin²(turn / 2), so the three bound one another.
        import math

        for key in SEARCHED:
            for sides in self.told["turns"][key]["clips"].values():
                for mine in sides.values():
                    told = mine["at_the_largest_turn"]
                    for twist, swing in ((told["hip_twist_deg"], told["hip_swing_deg"]), (told["ankle_twist_deg"], told["ankle_swing_deg"])):
                        between = math.degrees(math.asin(math.sin(math.radians(swing) / 2) / math.sin(math.radians(told["turn_deg"]) / 2)))
                        again_twist, again_swing = turning.foretold(told["turn_deg"], between)
                        self.assertAlmostEqual(again_swing, swing, places=3)
                        self.assertAlmostEqual(again_twist, twist, delta=0.01)
        self.assertLess(self.told["checks"]["most_a_turn_differs_from_one_about_the_line_from_hip_to_ankle_deg"], self.told["settings"]["foretold_within_deg"])

    def test_the_ankle_is_asked_to_rotate_and_to_leave_its_hinge(self):
        for key in SEARCHED:
            for sides in self.told["turns"][key]["clips"].values():
                for mine in sides.values():
                    self.assertGreater(mine["most"]["ankle_rotation_deg"], 9.0)
                    self.assertGreater(mine["most"]["ankle_abduction_deg"], 5.0)
                    self.assertLessEqual(mine["most"]["ankle_abduction_deg"], mine["most"]["ankle_swing_deg"])

    def test_each_search_asks_for_more_than_the_one_before(self):
        for clip in ("03_Run", "04_Attack"):
            most = [self.told["turns"][key]["clips"][clip]["R"]["most"] for key in SEARCHED]
            for what in ("turn_deg", "hip_rotation_deg", "hip_twist_deg", "abduction_added_deg", "ankle_rotation_deg", "ankle_twist_deg", "ankle_abduction_deg", "knee_moved_out_m"):
                self.assertEqual(sorted(one[what] for one in most), [one[what] for one in most], (clip, what))
        self.assertEqual([self.told["turns"][key]["clips"]["03_Run"]["R"]["most"]["turn_deg"] for key in SEARCHED], [16.0, 22.0, 24.0])

    def test_the_abduction_added_is_the_difference_of_the_two_animals(self):
        for key in SEARCHED:
            for clip, sides in self.told["turns"][key]["clips"].items():
                for side, mine in sides.items():
                    turned, before = (self.told["by_frame"][clip][who]["abduction_deg"][side] for who in (key, "shared"))
                    self.assertAlmostEqual(max(a - b for a, b in zip(turned, before, strict=True)), mine["most"]["abduction_added_deg"], delta=2e-3)
                    self.assertEqual(mine["most_abduction_deg"], max(turned))
                    self.assertEqual(mine["most_abduction_deg_with_no_knee_turned"], max(before))

    def test_the_rotation_asked_of_the_hip_is_the_difference_of_the_two_animals(self):
        for key in SEARCHED:
            for clip, sides in self.told["turns"][key]["clips"].items():
                frames = self.told["by_frame"][clip]["frames"]
                for side, mine in sides.items():
                    turned, before = (self.told["by_frame"][clip][who]["thigh_rotation_deg"][side] for who in (key, "shared"))
                    self.assertAlmostEqual(max(a - b for a, b in zip(turned, before, strict=True)), mine["most"]["hip_rotation_deg"], delta=2e-3)
                    self.assertGreaterEqual(min(a - b for a, b in zip(turned, before, strict=True)), 0.0)
                    at = frames.index(mine["frame_of_the_largest_turn"])
                    self.assertAlmostEqual(turned[at] - before[at], mine["at_the_largest_turn"]["hip_rotation_deg"], delta=2e-3)

    def test_the_artists_own_animal_holds_its_thighs_out_and_keys_its_knee_as_a_hinge_and_its_ankle_not(self):
        legs = self.told["skins"]["original"]["legs"]
        self.assertGreater(min(legs[clip][side]["abduction_deg"]["least"] for clip in CLIPS for side in SIDES), 0.0)
        self.assertGreater(max(legs[clip]["R"]["abduction_deg"]["most"] for clip in CLIPS), 25.0)
        self.assertLess(max(legs[clip][side]["knee_hinge_off_deg"]["most"] for clip in CLIPS for side in SIDES), 0.001)
        self.assertLess(max(legs[clip][side]["thigh_rotation_deg"]["spread"] for clip in CLIPS for side in SIDES), 15.0)
        self.assertGreater(legs["03_Run"]["R"]["ankle_hinge_off_deg"]["most"], 30.0)
        self.assertGreater(legs["03_Run"]["L"]["ankle_hinge_off_deg"]["most"], 20.0)
        self.assertLess(max(legs["01_Idle"][side]["ankle_hinge_off_deg"]["most"] for side in SIDES), 6.0)

    def test_a_refits_knee_is_nearly_a_hinge_and_a_turn_does_not_change_that(self):
        ours = self.told["skins"]["shared"]["legs"]
        most = max(ours[clip][side]["knee_hinge_off_deg"]["most"] for clip in CLIPS for side in SIDES)
        self.assertGreater(most, 2.0)
        self.assertLess(most, 5.0)
        for key in SEARCHED:
            for clip in CLIPS:
                for side in SIDES:
                    mine, theirs = (self.told["skins"][who]["legs"][clip][side]["knee_hinge_off_deg"] for who in (key, "shared"))
                    self.assertAlmostEqual(mine["most"], theirs["most"], delta=1e-3)

    def test_a_turn_takes_the_ankles_hinge_line_farther_from_its_mean_place_than_any_frame_with_no_knee_turned(self):
        before = max(self.told["skins"]["shared"]["legs"][clip][side]["ankle_hinge_off_deg"]["most"] for clip in CLIPS for side in SIDES)
        artists = max(self.told["skins"]["original"]["legs"][clip][side]["ankle_hinge_off_deg"]["most"] for clip in CLIPS for side in SIDES)
        after = self.told["skins"]["third"]["legs"]["03_Run"]["R"]["ankle_hinge_off_deg"]["most"]
        self.assertGreater(after, before + 10.0)
        self.assertGreater(after, artists + 10.0)

    def test_the_twelfth_refit_holds_its_right_thigh_farther_out_than_the_artists_animal_ever_does(self):
        artists = max(self.told["skins"]["original"]["legs"][clip][side]["abduction_deg"]["most"] for clip in CLIPS for side in SIDES)
        self.assertGreater(self.told["turns"]["third"]["clips"]["03_Run"]["R"]["most_abduction_deg"], artists + 10.0)
        self.assertGreater(self.told["turns"]["third"]["clips"]["04_Attack"]["R"]["most_abduction_deg"], artists)

    def test_the_rigs_at_rest(self):
        ours, theirs = self.told["at_rest"]["the_refits_rig"], self.told["at_rest"]["the_artists_rig"]
        self.assertLess(ours["hips_apart_m"], theirs["hips_apart_m"])
        self.assertEqual(ours["abduction_deg"], theirs["abduction_deg"])
        self.assertGreater(ours["feet_off_mirrored_deg"], 20.0)

    def test_the_checks_the_run_made_are_recorded(self):
        checks = self.told["checks"]
        self.assertTrue(checks["every_turn_is_the_one_its_refit_describes"])
        self.assertTrue(checks["every_turn_turns_the_thighs_front_out_and_the_foots_in"])
        self.assertLess(checks["most_a_bones_length_lies_off_the_line_between_its_joints_deg"], 0.01)

    def test_every_number_asked_of_a_turn_is_saved(self):
        for key in SEARCHED:
            for sides in self.told["turns"][key]["clips"].values():
                for mine in sides.values():
                    self.assertEqual(tuple(mine["most"]), ASKED)
                    self.assertEqual(tuple(mine["at_the_largest_turn"]), ASKED)


if __name__ == "__main__":
    unittest.main()
