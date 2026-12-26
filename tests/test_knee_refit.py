"""The refitted adult's knees turned out beside its body: the arithmetic and the saved numbers.

Every leg in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other, with the chart drawn from them, and with the seventh
refit's, not that the animal is right.
"""

import hashlib
import importlib.util
import itertools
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
    import numpy as np
    import refit_knee_chart as drawing
    import refit_knee_maths as knee
    import refit_motion_chart as chart
    import refit_weight_chart as before

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
# A made-up left leg: the hip above, the ankle below and behind, the knee ahead of the line between them.
HIP, KNEE, ANKLE = (0.4, 0.0, 2.0), (0.4, -0.5, 1.2), (0.4, 0.2, 0.5)
LEFT = (1.0, 0.0, 0.0)


def put(turn, point):
    """Where a 4 by 4 turn takes a point."""
    return (turn @ np.append(np.asarray(point, dtype=float), 1.0))[:3]


def standing(at, turn=None):
    """A bone that stands at a point, its axes turned from the rig's by a 3 by 3."""
    pose = np.eye(4)
    pose[:3, :3] = np.eye(3) if turn is None else turn
    pose[:3, 3] = at
    return pose


@unittest.skipUnless(HAVE, NEEDS)
class AboutTest(unittest.TestCase):
    def test_a_turn_about_a_line_leaves_the_line_where_it_is(self):
        turn = knee.about(HIP, ANKLE, math.radians(25))
        for share in (0.0, 0.3, 1.0, 1.7):
            point = np.array(HIP) + share * (np.array(ANKLE) - np.array(HIP))
            np.testing.assert_allclose(put(turn, point), point, atol=1e-12)

    def test_it_is_a_turn_and_nothing_else(self):
        turn = knee.about(HIP, ANKLE, math.radians(25))[:3, :3]
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(turn)), 1.0, places=12)

    def test_a_quarter_turn_about_the_upright_takes_east_to_north(self):
        turn = knee.about((0, 0, 0), (0, 0, 1), math.pi / 2)
        np.testing.assert_allclose(put(turn, (1, 0, 0)), (0, 1, 0), atol=1e-12)
        # About a line through another point, the point itself stays.
        turn = knee.about((2, 0, 0), (2, 0, 5), math.pi / 2)
        np.testing.assert_allclose(put(turn, (3, 0, 0)), (2, 1, 0), atol=1e-12)

    def test_a_turn_and_the_turn_back_undo_each_other(self):
        there, back = knee.about(HIP, ANKLE, 0.4), knee.about(HIP, ANKLE, -0.4)
        np.testing.assert_allclose(there @ back, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(np.linalg.inv(there), back, atol=1e-12)

    def test_no_angle_is_no_turn(self):
        np.testing.assert_allclose(knee.about(HIP, ANKLE, 0.0), np.eye(4), atol=1e-15)

    def test_a_line_needs_two_points(self):
        with self.assertRaises(ValueError):
            knee.about(HIP, HIP, 0.3)


@unittest.skipUnless(HAVE, NEEDS)
class KneeTest(unittest.TestCase):
    def test_the_knee_keeps_its_distance_from_the_hip_and_from_the_ankle(self):
        for degrees in (-30, 5, 18, 40):
            there = put(knee.about(HIP, ANKLE, math.radians(degrees)), KNEE)
            for joint in (HIP, ANKLE):
                self.assertAlmostEqual(float(np.linalg.norm(there - joint)), float(np.linalg.norm(np.subtract(KNEE, joint))), places=12)

    def test_the_knee_keeps_its_bend(self):
        def bend(at):
            a, b = np.subtract(HIP, at), np.subtract(ANKLE, at)
            return math.acos(float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)))

        there = put(knee.about(HIP, ANKLE, math.radians(22)), KNEE)
        self.assertAlmostEqual(bend(there), bend(KNEE), places=12)

    def test_the_bow_is_square_to_the_line_and_ends_at_the_knee(self):
        out = knee.bow(HIP, ANKLE, KNEE)
        self.assertAlmostEqual(float(np.dot(out, np.subtract(ANKLE, HIP))), 0.0, places=12)
        along = np.subtract(KNEE, HIP) - out
        np.testing.assert_allclose(np.cross(along, np.subtract(ANKLE, HIP)), 0.0, atol=1e-12)

    def test_a_knee_on_the_line_has_no_bow(self):
        middle = (np.array(HIP) + np.array(ANKLE)) / 2
        np.testing.assert_allclose(knee.bow(HIP, ANKLE, middle), 0.0, atol=1e-12)

    def test_the_knee_moves_by_the_chord_of_its_circle(self):
        for degrees in (3, 18, 90, 180):
            angle = math.radians(degrees)
            there = put(knee.about(HIP, ANKLE, angle), KNEE)
            self.assertAlmostEqual(float(np.linalg.norm(there - KNEE)), knee.moved(HIP, ANKLE, KNEE, angle), places=12)
        self.assertAlmostEqual(knee.moved(HIP, ANKLE, KNEE, math.pi), 2 * float(np.linalg.norm(knee.bow(HIP, ANKLE, KNEE))), places=12)
        self.assertEqual(knee.moved(HIP, ANKLE, KNEE, 0.0), 0.0)

    def test_outward_is_the_way_that_takes_the_knee_to_the_side_named(self):
        way = knee.outward(HIP, ANKLE, KNEE, LEFT)
        self.assertIn(way, (1, -1))
        out = put(knee.about(HIP, ANKLE, way * math.radians(10)), KNEE)
        back = put(knee.about(HIP, ANKLE, -way * math.radians(10)), KNEE)
        self.assertGreater(out[0], KNEE[0])
        self.assertLess(back[0], KNEE[0])

    def test_the_other_side_is_the_other_way(self):
        self.assertEqual(knee.outward(HIP, ANKLE, KNEE, LEFT), -knee.outward(HIP, ANKLE, KNEE, (-1.0, 0.0, 0.0)))
        # A right leg is the left one seen in a mirror, and its way out is the other way round.
        mirrored = [(-x, y, z) for x, y, z in (HIP, ANKLE, KNEE)]
        self.assertEqual(knee.outward(*mirrored, (-1.0, 0.0, 0.0)), -knee.outward(HIP, ANKLE, KNEE, LEFT))

    def test_a_knee_that_bends_backwards_goes_out_the_other_way(self):
        behind = (0.4, 0.9, 1.3)
        self.assertEqual(knee.outward(HIP, ANKLE, behind, LEFT), -knee.outward(HIP, ANKLE, KNEE, LEFT))

    def test_a_knee_with_no_way_out_is_refused(self):
        middle = (np.array(HIP) + np.array(ANKLE)) / 2
        with self.assertRaises(ValueError):
            knee.outward(HIP, ANKLE, middle, LEFT)
        # A knee that already points straight to the side moves neither nearer it nor farther at first.
        with self.assertRaises(ValueError):
            knee.outward((0, 0, 2), (0, 0, 0), (1, 0, 1), LEFT)


@unittest.skipUnless(HAVE, NEEDS)
class HeldTest(unittest.TestCase):
    """A left leg whose hip is at x 0.4 and whose other hip is at x -0.4, so that out is towards +x."""

    OTHER = (-0.4, 0.0, 2.0)

    def out(self, angle, knee_at=KNEE):
        return knee.stands_out(HIP, ANKLE, knee_at, self.OTHER, math.radians(angle))

    def test_a_knee_straight_under_its_hip_stands_out_by_nothing(self):
        self.assertAlmostEqual(self.out(0.0), 0.0)

    def test_a_knee_out_to_the_side_stands_out_by_the_angle_it_makes(self):
        lean = math.tan(math.radians(12.0)) * math.hypot(0.5, 0.8)
        self.assertAlmostEqual(self.out(0.0, (0.4 + lean, -0.5, 1.2)), 12.0)
        self.assertAlmostEqual(self.out(0.0, (0.4 - lean, -0.5, 1.2)), -12.0)

    def test_it_is_how_far_the_knee_stands_out_once_it_is_turned(self):
        hip, ankle, joint, other = (np.array(point) for point in (HIP, ANKLE, KNEE, self.OTHER))
        side = (hip - other) / np.linalg.norm(hip - other)
        for angle in (0.0, 5.0, 17.0, 40.0, 90.0):
            turn = knee.about(hip, ankle, knee.outward(hip, ankle, joint, side) * math.radians(angle))
            reach = (turn @ np.append(joint, 1.0))[:3] - hip
            self.assertAlmostEqual(self.out(angle), math.degrees(math.asin(float(reach @ side) / np.linalg.norm(reach))), msg=angle)

    def test_a_knee_turned_outward_stands_farther_out(self):
        outs = [self.out(angle) for angle in range(0, 42, 2)]
        self.assertEqual(outs, sorted(outs))
        self.assertGreater(outs[-1], outs[0] + 10)

    def test_the_other_leg_stands_out_the_other_way_and_by_as_much(self):
        mirrored = [(-x, y, z) for x, y, z in (HIP, ANKLE, KNEE, self.OTHER)]
        for angle in (0.0, 9.0, 30.0):
            self.assertAlmostEqual(knee.stands_out(*mirrored, math.radians(angle)), self.out(angle))

    def test_it_does_not_change_when_the_whole_leg_is_carried_round(self):
        carried = knee.about((0.0, 0.0, 0.0), (0.3, -1.0, 0.4), 1.1)
        points = [(carried @ np.append(point, 1.0))[:3] for point in (HIP, ANKLE, KNEE, self.OTHER)]
        for angle in (0.0, 21.0):
            self.assertAlmostEqual(knee.stands_out(*points, math.radians(angle)), self.out(angle))

    def test_a_knee_with_no_way_out_is_refused_once_it_is_turned(self):
        on_the_line = tuple(0.5 * (a + b) for a, b in zip(HIP, ANKLE, strict=True))
        self.assertAlmostEqual(knee.stands_out(HIP, ANKLE, on_the_line, self.OTHER), 0.0)
        with self.assertRaises(ValueError):
            knee.stands_out(HIP, ANKLE, on_the_line, self.OTHER, 0.1)

    def test_two_hips_in_one_place_are_refused(self):
        with self.assertRaises(ValueError):
            knee.stands_out(HIP, ANKLE, KNEE, HIP)

    def test_the_farthest_turn_brings_the_thigh_to_its_limit(self):
        for limit in (3.0, 10.0, 15.5):
            angle = knee.farthest(HIP, ANKLE, KNEE, self.OTHER, limit, 40.0)
            self.assertGreater(angle, 0.0)
            self.assertLess(angle, 40.0)
            self.assertAlmostEqual(self.out(angle), limit, places=6)

    def test_a_limit_the_whole_turn_stays_within_gives_the_whole_turn(self):
        self.assertEqual(knee.farthest(HIP, ANKLE, KNEE, self.OTHER, self.out(40.0) + 1.0, 40.0), 40.0)
        self.assertEqual(knee.farthest(HIP, ANKLE, KNEE, self.OTHER, 89.0, 24.0), 24.0)

    def test_a_thigh_past_its_limit_before_it_is_turned_gets_nothing(self):
        lean = math.tan(math.radians(12.0)) * math.hypot(0.5, 0.8)
        self.assertEqual(knee.farthest(HIP, ANKLE, (0.4 + lean, -0.5, 1.2), self.OTHER, 11.0, 40.0), 0.0)

    def test_a_thigh_on_its_limit_may_not_be_turned_and_one_just_within_it_may_a_little(self):
        lean = math.tan(math.radians(12.0)) * math.hypot(0.5, 0.8)
        self.assertLess(knee.farthest(HIP, ANKLE, (0.4 + lean, -0.5, 1.2), self.OTHER, 12.0, 40.0), 1e-6)
        self.assertGreater(knee.farthest(HIP, ANKLE, (0.4 + lean, -0.5, 1.2), self.OTHER, 12.5, 40.0), 0.1)

    def test_a_larger_limit_never_gives_a_smaller_turn(self):
        turns = [knee.farthest(HIP, ANKLE, KNEE, self.OTHER, float(limit), 40.0) for limit in range(-5, 40)]
        self.assertEqual(turns, sorted(turns))
        self.assertEqual(turns[0], 0.0)
        self.assertEqual(turns[-1], 40.0)

    def test_no_turn_is_farther_than_the_most(self):
        self.assertEqual(knee.farthest(HIP, ANKLE, KNEE, self.OTHER, 30.0, 0.0), 0.0)
        with self.assertRaises(ValueError):
            knee.farthest(HIP, ANKLE, KNEE, self.OTHER, 30.0, -1.0)


@unittest.skipUnless(HAVE, NEEDS)
class OwnTest(unittest.TestCase):
    def test_a_bone_with_the_rigs_axes_sees_the_turn_as_it_is(self):
        turn = knee.about((0, 0, 0), (0, 0, 1), 0.3)
        np.testing.assert_allclose(knee.own(np.eye(4), turn), turn, atol=1e-15)

    def test_a_bone_turned_as_the_turn_says_stands_where_the_turn_puts_it(self):
        # The thigh hangs from a pelvis that does not move, so its new place is its keyed turn followed by the turn it sees.
        tilt = knee.about((0, 0, 0), (1, 0, 0), 0.7)[:3, :3]
        pose = standing(HIP, tilt)
        turn = knee.about(HIP, ANKLE, 0.35)
        np.testing.assert_allclose(pose @ knee.own(pose, turn), turn @ pose, atol=1e-12)

    def test_a_turn_about_a_line_through_the_bones_head_moves_no_head(self):
        tilt = knee.about((0, 0, 0), (0, 1, 0), -0.4)[:3, :3]
        pose = standing(HIP, tilt)
        seen = knee.own(pose, knee.about(HIP, ANKLE, 0.35))
        np.testing.assert_allclose(seen[:3, 3], 0.0, atol=1e-12)

    def test_a_foot_turned_back_by_as_much_stays_where_it_was(self):
        # The foot hangs from the shank, which the turn carries. Its own turn is followed by the turn undone, as it sees it.
        foot = standing(ANKLE, knee.about((0, 0, 0), (1, 0, 0), 1.1)[:3, :3])
        turn = knee.about(HIP, ANKLE, 0.35)
        carried = turn @ foot
        np.testing.assert_allclose(carried @ knee.own(foot, np.linalg.inv(turn)), foot, atol=1e-12)
        # It needs no move of its own for that: its head is on the line.
        np.testing.assert_allclose(knee.own(foot, np.linalg.inv(turn))[:3, 3], 0.0, atol=1e-12)


@unittest.skipUnless(HAVE, NEEDS)
class LeastTest(unittest.TestCase):
    def test_the_first_count_within_what_is_allowed(self):
        self.assertEqual(knee.least([9, 7, 4, 4, 2], 4), 2)
        self.assertEqual(knee.least([9, 7, 4, 4, 2], 9), 0)
        self.assertEqual(knee.least([9, 7, 4, 4, 2], 100), 0)

    def test_counts_that_rise_again_do_not_hide_an_earlier_one(self):
        self.assertEqual(knee.least([9, 3, 8, 2], 3), 1)

    def test_where_none_is_allowed_the_first_of_the_fewest(self):
        self.assertEqual(knee.least([9, 7, 5, 6, 5], 1), 2)
        self.assertEqual(knee.least([3, 3, 3], 0), 0)

    def test_nothing_to_choose_from_is_refused(self):
        with self.assertRaises(ValueError):
            knee.least([], 0)


@unittest.skipUnless(HAVE, NEEDS)
class EasedTest(unittest.TestCase):
    NEEDED = (0, 0, 0, 0, 12, 0, 0, 6, 0, 0, 0, 0)

    def test_no_frame_gets_less_than_it_needs(self):
        for around in (False, True):
            for reach in (0, 1, 2, 5):
                given = knee.eased(self.NEEDED, reach, around)
                self.assertTrue((given >= np.array(self.NEEDED) - 1e-12).all(), (reach, around))

    def test_no_frame_gets_more_than_the_most_any_needs(self):
        for around in (False, True):
            self.assertLessEqual(float(knee.eased(self.NEEDED, 3, around).max()), 12.0 + 1e-12)

    def test_it_rises_and_falls_by_steps_no_larger_than_the_most_over_the_frames_it_spreads_across(self):
        reach = 2
        given = knee.eased(self.NEEDED, reach, False)
        steps = np.abs(np.diff(given))
        self.assertLessEqual(float(steps.max()), 12.0 / (2 * reach + 1) + 1e-12)
        # Unspread, the same need is one jump of all of it.
        self.assertEqual(float(np.abs(np.diff(np.array(self.NEEDED, dtype=float))).max()), 12.0)

    def test_a_reach_of_none_changes_nothing(self):
        np.testing.assert_array_equal(knee.eased(self.NEEDED, 0, False), np.array(self.NEEDED, dtype=float))

    def test_a_clip_that_needs_nothing_gets_nothing(self):
        np.testing.assert_array_equal(knee.eased([0, 0, 0, 0], 2, True), np.zeros(4))

    def test_far_from_any_need_a_frame_gets_nothing(self):
        given = knee.eased(self.NEEDED, 1, False)
        self.assertEqual(float(given[0]), 0.0)
        self.assertEqual(float(given[1]), 0.0)
        self.assertGreater(float(given[2]), 0.0)

    def test_a_clip_that_comes_round_carries_a_need_at_its_end_into_its_start(self):
        needed = (0, 0, 0, 0, 0, 9)
        self.assertGreater(float(knee.eased(needed, 1, True)[0]), 0.0)
        self.assertEqual(float(knee.eased(needed, 1, False)[0]), 0.0)
        # Round a loop it makes no difference where the loop is cut.
        turned = knee.eased(np.roll(needed, 2), 1, True)
        np.testing.assert_allclose(np.roll(knee.eased(needed, 1, True), 2), turned, atol=1e-12)

    def test_what_cannot_be_is_refused(self):
        with self.assertRaises(ValueError):
            knee.eased([1, 2], -1, False)
        with self.assertRaises(ValueError):
            knee.eased([1, -2], 1, False)


@unittest.skipUnless(HAVE, NEEDS)
class BetweenTest(unittest.TestCase):
    def test_a_whole_frame_reads_as_itself(self):
        np.testing.assert_allclose(knee.between([0, 4, 8, 2], [0, 1, 2, 3]), [0, 4, 8, 2])

    def test_between_two_frames_a_straight_line(self):
        np.testing.assert_allclose(knee.between([0, 4, 8, 2], [0.5, 1.8, 2.25]), [2.0, 7.2, 6.5])

    def test_past_the_last_frame_of_a_clip_that_ends_the_last_frames(self):
        np.testing.assert_allclose(knee.between([0, 4, 8, 2], [3.6, 9.0]), [2.0, 2.0])

    def test_a_clip_that_comes_round_eases_back_to_its_first_frame(self):
        # Four frames and a clip 3.8 frames long: from frame 3 it has 0.8 of a frame to come round to frame 0.
        given = knee.between([0, 4, 8, 2], [3.4, 3.8, 4.8], length=3.8)
        np.testing.assert_allclose(given, [1.0, 0.0, 4.0])

    def test_a_clip_cannot_come_round_before_its_last_frame(self):
        with self.assertRaises(ValueError):
            knee.between([0, 4, 8, 2], [1.0], length=3.0)
        with self.assertRaises(ValueError):
            knee.between([], [1.0])


@unittest.skipUnless(HAVE, NEEDS)
class SameSideTest(unittest.TestCase):
    def test_a_key_on_the_far_side_is_brought_to_the_near_one(self):
        turns = np.array([[1.0, 0.0, 0.0, 0.0], [-0.99, -0.1, 0.0, 0.0], [0.98, 0.2, 0.0, 0.0], [-0.97, -0.24, 0.0, 0.0]])
        kept = knee.same_side(turns)
        for one, other in itertools.pairwise(kept):
            self.assertGreater(float(np.dot(one, other)), 0.0)
        # Each is still the turn it was: itself or its negative.
        for was, now in zip(turns, kept, strict=True):
            self.assertTrue(np.allclose(was, now) or np.allclose(was, -now))

    def test_keys_already_on_one_side_are_left(self):
        turns = np.array([[1.0, 0.0, 0.0, 0.0], [0.99, 0.1, 0.0, 0.0]])
        np.testing.assert_array_equal(knee.same_side(turns), turns)

    def test_the_keys_given_are_not_written_over(self):
        turns = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
        knee.same_side(turns)
        np.testing.assert_array_equal(turns[1], [-1.0, 0.0, 0.0, 0.0])


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    def test_the_motion_chart_is_told_three_animals_each_with_a_colour_of_its_own(self):
        series = drawing.IN_MOTION["series"]
        self.assertEqual([key for key, *_ in series], ["original", "shared", "knees"])
        self.assertEqual(len({colour for *_, colour in series}), 3)
        # An animal keeps the colour it has in the seventh refit's chart.
        earlier = {key: colour for key, _, _, colour in before.IN_MOTION["series"]}
        for key, _, _, colour in series[:2]:
            self.assertEqual(colour, earlier[key], key)
        self.assertEqual(series[2][3], earlier["folds"])

    def test_every_row_drawn_is_one_the_numbers_have(self):
        self.assertEqual([what for what, *_ in drawing.IN_MOTION["rows"]], ["apart_at_rest", "side_by_side", "pairs"])


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v8" / "refit.json").read_text(encoding="utf-8"))
        cls.seventh = json.loads((REVIEWS / "refit-v7" / "refit.json").read_text(encoding="utf-8"))
        cls.moving, cls.frames, cls.settings = cls.told["in_motion"], cls.told["by_frame"], cls.told["settings"]
        cls.sweep, cls.turned, cls.trials = cls.told["sweep"], cls.told["turned"], cls.told["trials"]

    def planned(self, name, side):
        """What each frame of a clip needs and is given for one knee, worked out again from the saved sweep."""
        angles, cap = self.sweep["angles_deg"], self.settings["cap_deg"]
        needed = [0.0] * CLIPS[name]
        one = self.sweep["clips"][name].get(side)
        if one:
            for frame, allowed, left in zip(one["frames"], one["allowed"], one["left"], strict=True):
                needed[frame] = float(angles[knee.least(left[: cap // self.settings["step_deg"] + 1], allowed)])
        return needed, knee.eased(needed, self.settings["ease_frames"], self.turned[name]["comes_round"])

    def test_they_are_built_on_the_seventh_refit_as_it_stands(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v8")
        self.assertEqual(source["built_on"], "refit-v7")
        self.assertEqual(hashlib.sha256((ROOT / source["numbers_of_that"]).read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(source["model_sha256"], self.seventh["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.seventh["metres_for_one_file_unit"])
        self.assertEqual(self.told["skin"]["triangles"], 29356)

    def test_the_settings_are_the_ones_the_page_gives(self):
        settings = self.settings
        self.assertEqual((settings["step_deg"], settings["farthest_tried_deg"]), (2, 40))
        self.assertEqual(settings["caps_tried_deg"], [8, 16, 24, 32, 40])
        self.assertEqual((settings["gain"], settings["ease_frames"], settings["near_m"]), (0.1, 3, 0.15))
        self.assertEqual((settings["allowed"], settings["one_frame_in"]), ("artist", 1))
        self.assertEqual(settings["near_m"], self.seventh["settings"]["near_m"])
        self.assertEqual(self.sweep["angles_deg"], list(range(0, 42, 2)))

    def test_the_artists_animal_and_the_seventh_refits_measure_as_the_seventh_refit_saved_them(self):
        for name in CLIPS:
            for key in ("original", "shared"):
                for what in ("pairs", "side_by_side", "apart_at_rest", "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.seventh["by_frame"][name][key][what], (name, key, what))

    def test_at_rest_the_skin_is_the_seventh_refits_point_for_point(self):
        self.assertLess(self.told["at_rest"]["moved_m"], 1e-9)

    def test_every_frame_of_every_clip_was_measured(self):
        for name, count in CLIPS.items():
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            for key in ("original", "shared", "knees"):
                for what in ("pairs", "twice_m3", "side_by_side", "apart_at_rest"):
                    self.assertEqual(len(self.frames[name][key][what]), count, (name, key, what))
                for side in "LR":
                    self.assertEqual(len(self.frames[name][key]["leg_apart_at_rest"][side]), count)
            for side in "LR":
                for what in ("turned_deg", "knee_moved_m", "bones_room_m"):
                    self.assertEqual(len(self.frames[name]["knees"][what][side]), count, (name, what, side))
                self.assertEqual(len(self.frames[name]["shared"]["bones_room_m"][side]), count)

    def test_what_is_said_of_a_clip_is_what_its_frames_say(self):
        for name in CLIPS:
            for key in ("original", "shared", "knees"):
                for what in ("pairs", "side_by_side", "apart_at_rest"):
                    series, said = self.frames[name][key][what], self.moving[name][key]["crossing"][what]
                    self.assertEqual((said["least"], said["most"]), (min(series), max(series)), (name, key, what))
                    self.assertAlmostEqual(said["mean"], sum(series) / len(series), delta=1e-3 * max(said["mean"], 1))
                    self.assertEqual(said["at_most"], series.index(max(series)))
                self.assertEqual(self.moving[name][key]["twice_m3"]["most"], max(self.frames[name][key]["twice_m3"]))
                legs = self.frames[name][key]["leg_apart_at_rest"]
                for every, near, far, left, right in zip(*(self.frames[name][key][what] for what in ("pairs", "side_by_side", "apart_at_rest")), legs["L"], legs["R"], strict=True):
                    # A pair of a limb through the body is one of all the pairs, and a leg's meetings are among the meetings.
                    self.assertLessEqual(near + far, every)
                    self.assertLessEqual(left + right, far)
            for key in ("shared", "knees"):
                for side in "LR":
                    series, said = self.frames[name][key]["bones_room_m"][side], self.moving[name][key]["bones_room_m"][side]
                    self.assertEqual((said["least"], said["at_least"]), (min(series), series.index(min(series))))

    def test_the_totals_are_the_frames_added_up(self):
        for key, found in self.told["totals"].items():
            for what, total in found.items():
                self.assertEqual(total, sum(sum(self.frames[name][key][what]) for name in CLIPS), (key, what))

    def test_a_knee_is_tried_in_every_frame_its_leg_meets_the_body_and_in_no_other(self):
        for name in CLIPS:
            for side in "LR":
                mine, theirs = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("shared", "original"))
                one = self.sweep["clips"][name].get(side, {"frames": [], "allowed": [], "left": []})
                self.assertEqual(one["frames"], [frame for frame, count in enumerate(mine) if count], (name, side))
                self.assertEqual(one["allowed"], [theirs[frame] for frame in one["frames"]])
                for frame, left in zip(one["frames"], one["left"], strict=True):
                    self.assertEqual(len(left), len(self.sweep["angles_deg"]))
                    # With its knee not turned the copy's leg is the seventh refit's.
                    self.assertEqual(left[0], mine[frame], (name, side, frame))

    def test_each_frame_is_given_what_the_sweep_and_the_easing_say(self):
        for name in CLIPS:
            for side in "LR":
                needed, given = self.planned(name, side)
                saved = self.frames[name]["knees"]["turned_deg"][side]
                for frame, (mine, theirs, least) in enumerate(zip(saved, given, needed, strict=True)):
                    self.assertAlmostEqual(mine, theirs, delta=1e-3, msg=(name, side, frame))
                    self.assertGreaterEqual(mine, least - 1e-3)
                    self.assertLessEqual(mine, self.settings["cap_deg"] + 1e-9)

    def test_a_knee_goes_out_just_where_it_is_turned(self):
        for name in CLIPS:
            for side in "LR":
                for angle, went in zip(*(self.frames[name]["knees"][what][side] for what in ("turned_deg", "knee_moved_m")), strict=True):
                    self.assertEqual(angle > 0, went > 1e-6, (name, side))
                    # A chord is no longer than its arc: no knee here is a metre from the line between its hip and its ankle.
                    self.assertLess(went, math.radians(angle) + 1e-9)

    def test_a_clip_no_knee_is_turned_in_is_played_and_measured_as_it_was(self):
        for name in CLIPS:
            sides = self.turned[name]["sides"]
            self.assertEqual(self.turned[name]["plays"], f"{name} · knees" if sides else f"{name} · body")
            self.assertEqual(sorted(sides), sorted(side for side in "LR" if any(self.frames[name]["knees"]["turned_deg"][side])))
            if not sides:
                for what in ("pairs", "side_by_side", "apart_at_rest", "twice_m3"):
                    self.assertEqual(self.frames[name]["knees"][what], self.frames[name]["shared"][what], (name, what))
                self.assertLess(self.moving[name]["knees"]["from_the_seventh_m"]["most"], 1e-9)

    def test_what_is_said_of_a_turned_knee_is_what_its_frames_say(self):
        for name in CLIPS:
            for side, said in self.turned[name]["sides"].items():
                theirs, before_, after = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("original", "shared", "knees"))
                given = self.frames[name]["knees"]["turned_deg"][side]
                self.assertEqual(said["pairs"], {"artists": sum(theirs), "seventh": sum(before_), "after": sum(after)})
                self.assertEqual(said["frames_over_the_artists"], sum(a > b for a, b in zip(before_, theirs, strict=True)))
                self.assertEqual(said["frames_still_over_the_artists"], sum(a > b for a, b in zip(after, theirs, strict=True)))
                self.assertEqual(said["frames_turned"], sum(angle > 0 for angle in given))
                self.assertAlmostEqual(said["given_deg"]["most"], max(given), delta=1e-4)
                self.assertLessEqual(said["keyed_anew"], said["keys"])

    def test_the_cap_is_the_smallest_from_which_the_next_leaves_less_than_a_tenth_fewer(self):
        caps, tried = self.told["caps"], self.settings["caps_tried_deg"]
        left = [caps[str(cap)]["apart_at_rest"] for cap in tried]
        chosen = tried[-1]
        for cap, here, larger in zip(tried, left, left[1:], strict=False):
            if here - larger < self.settings["gain"] * here:
                chosen = cap
                break
        self.assertEqual(self.settings["cap_deg"], chosen)

    def test_the_trial_at_the_cap_is_what_was_built(self):
        trial = self.trials[f"no knee turned more than {self.settings['cap_deg']}°"]
        built = self.told["totals"]["knees"]
        # The trial stands the knees and the built clip plays them from its keys: the same poses but for rounding.
        for what in ("pairs", "side_by_side", "apart_at_rest"):
            self.assertLessEqual(abs(trial[what] - built[what]), 5 * len(CLIPS), what)
        self.assertAlmostEqual(trial["most_given_deg"], max(max(self.frames[name]["knees"]["turned_deg"][side]) for name in CLIPS for side in "LR"), delta=1e-4)

    def test_nothing_but_the_turned_legs_moved(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 1e-3)
        self.assertLess(checks["bend_apart_deg"], 1e-3)
        self.assertLess(checks["foot_skin_apart_m"], 1e-4)
        for name in CLIPS:
            self.assertLess(max(checks["ground"][name].values()), 1e-3, name)

    def test_the_chart_is_drawn_from_these_numbers(self):
        drawn = (REVIEWS / "refit-v8" / "knees.svg").read_text(encoding="utf-8")
        self.assertEqual(chart.figure(self.told, **drawing.IN_MOTION), drawn)


@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v8" / "refit.json").read_text(encoding="utf-8"))
        cls.seventh = json.loads((REVIEWS / "refit-v7" / "refit.json").read_text(encoding="utf-8"))
        cls.moving, cls.frames, cls.trials, cls.turned = cls.told["in_motion"], cls.told["by_frame"], cls.told["trials"], cls.told["turned"]
        cls.totals = cls.told["totals"]

    def test_the_bones_of_the_right_leg_all_but_touch_the_trunks_in_the_attack(self):
        room = self.frames["04_Attack"]["shared"]["bones_room_m"]["R"]
        self.assertLess(min(room), 0.025)
        self.assertEqual(room.index(min(room)), 55)
        self.assertEqual(sum(value < 0.08 for value in room), 20)
        tightest = self.told["tightest"]
        self.assertEqual((tightest["clip"], tightest["side"], tightest["bones_room_m"]), ("04_Attack", "R", min(room)))
        # Standing idle the same leg's bones are a hand's length from the trunk's.
        self.assertGreater(min(self.frames["01_Idle"]["shared"]["bones_room_m"]["R"]), 0.2)

    def test_turned_out_the_right_legs_bones_have_room(self):
        self.assertGreater(min(self.frames["04_Attack"]["knees"]["bones_room_m"]["R"]), 0.15)
        self.assertGreater(min(self.frames["03_Run"]["knees"]["bones_room_m"]["R"]), min(self.frames["03_Run"]["shared"]["bones_room_m"]["R"]))

    def test_no_leg_meets_the_body_standing_idle_or_walking(self):
        for name in ("01_Idle", "02_Walk"):
            for key in ("original", "shared", "knees"):
                self.assertEqual(sum(self.frames[name][key]["apart_at_rest"]), 0, (name, key))

    def test_the_artists_own_right_knee_is_in_its_flank_in_the_attack(self):
        legs = self.frames["04_Attack"]["original"]["leg_apart_at_rest"]
        self.assertEqual(sum(legs["L"]), 0)
        self.assertGreater(sum(legs["R"]), 2000)
        self.assertEqual(sum(count > 0 for count in legs["R"]), 43)
        # In every frame where a leg of the seventh refit's meets the body it has more pairs than the artist's.
        for name in CLIPS:
            for one in self.told["sweep"]["clips"][name].values():
                for allowed, left in zip(one["allowed"], one["left"], strict=True):
                    self.assertGreater(left[0], allowed)

    def test_the_legs_meet_the_body_less_than_the_artists_in_the_attack_and_a_little_more_in_the_run(self):
        apart = {key: found["apart_at_rest"] for key, found in self.totals.items()}
        self.assertLess(apart["knees"], apart["original"])
        self.assertLess(apart["original"], apart["shared"])
        self.assertLess(apart["knees"], 0.4 * apart["shared"])
        attack, run = ({key: sum(self.frames[name][key]["apart_at_rest"]) for key in self.totals} for name in ("04_Attack", "03_Run"))
        self.assertLess(attack["knees"], attack["original"])
        self.assertLess(run["original"], run["knees"])
        self.assertLess(run["knees"], 0.15 * run["shared"])

    def test_no_knee_is_turned_more_than_sixteen_degrees_and_only_in_the_run_and_the_attack(self):
        self.assertEqual(self.told["settings"]["cap_deg"], 16)
        self.assertEqual({name: sorted(found["sides"]) for name, found in self.turned.items()}, {"01_Idle": [], "02_Walk": [], "03_Run": ["L", "R"], "04_Attack": ["R"]})
        self.assertAlmostEqual(max(max(self.frames[name]["knees"]["turned_deg"][side]) for name in CLIPS for side in "LR"), 16.0)
        # A knee stands up to a quarter of a metre from where it was.
        went = max(max(self.frames[name]["knees"]["knee_moved_m"][side]) for name in CLIPS for side in "LR")
        self.assertTrue(0.2 < went < 0.25, went)

    def test_no_angle_changes_by_much_from_one_frame_to_the_next(self):
        for name, found in self.turned.items():
            for side in found["sides"]:
                given = self.frames[name]["knees"]["turned_deg"][side]
                after = given[1:] + (given[:1] if found["comes_round"] else given[-1:])
                self.assertLess(max(abs(b - a) for a, b in zip(given, after, strict=True)), 2.5, (name, side))

    def test_it_crosses_itself_less_than_the_seventh_refit_far_more_often_than_more(self):
        pairs = [(a, b) for name in ("03_Run", "04_Attack") for a, b in zip(self.frames[name]["knees"]["pairs"], self.frames[name]["shared"]["pairs"], strict=True)]
        self.assertEqual((sum(a < b for a, b in pairs), sum(a > b for a, b in pairs)), (59, 12))
        self.assertLess(self.totals["knees"]["pairs"], self.totals["shared"]["pairs"])

    def test_in_the_attack_the_skin_holds_a_tenth_as_much_twice(self):
        most = {key: max(self.frames["04_Attack"][key]["twice_m3"]) for key in self.totals}
        self.assertLess(most["knees"], 0.1 * most["shared"])
        self.assertLess(most["knees"], most["original"])

    def test_one_frame_meets_the_body_where_it_did_not(self):
        worse = [(name, frame) for name in CLIPS for frame, (a, b) in enumerate(zip(self.frames[name]["knees"]["apart_at_rest"], self.frames[name]["shared"]["apart_at_rest"], strict=True)) if a > b]
        self.assertEqual(worse, [("04_Attack", 30)])

    def test_held_to_none_at_all_the_attack_is_still_not_clear(self):
        farthest = self.trials["to none at all, no more than 40°"]
        self.assertGreater(farthest["apart_at_rest"], 400)
        self.assertGreater(farthest["knee_moved_m"], 0.5)
        self.assertGreater(self.trials["to none at all, no more than 24°"]["apart_at_rest"], farthest["apart_at_rest"])

    def test_a_larger_cap_than_the_one_taken_changes_little(self):
        left = [self.told["caps"][str(cap)]["apart_at_rest"] for cap in (8, 16, 24, 32, 40)]
        self.assertGreater(left[0] - left[1], 0.4 * left[0])
        self.assertLess(left[1] - left[4], 0.1 * left[1])

    def test_easing_leaves_no_more_meetings_than_giving_each_frame_its_own_angle(self):
        own, built = self.trials["each frame its own angle"], self.trials["no knee turned more than 16°"]
        self.assertGreaterEqual(own["apart_at_rest"], built["apart_at_rest"])
        self.assertGreater(own["most_change_a_frame_deg"], 10)
        self.assertLess(built["most_change_a_frame_deg"], 2.5)

    def test_a_thigh_is_covered_and_a_shank_stands_a_little_farther_out(self):
        for name in CLIPS:
            mine = self.moving[name]["knees"]["bones_farthest_surely_outside_m"]
            theirs = self.seventh["in_motion"][name]["shared"]["bones_farthest_surely_outside_m"]
            for region, far in theirs.items():
                if region == "Thigh":
                    self.assertEqual(mine[region], 0.0, name)
                elif region == "Shank":
                    self.assertLess(mine[region] - far, 0.007, name)
                    self.assertGreaterEqual(mine[region], far - 1e-6, name)
                else:
                    self.assertAlmostEqual(mine[region], far, delta=1e-3, msg=(name, region))
        self.assertGreater(self.seventh["in_motion"]["04_Attack"]["shared"]["bones_farthest_surely_outside_m"]["Thigh"], 0.04)


if __name__ == "__main__":
    unittest.main()
