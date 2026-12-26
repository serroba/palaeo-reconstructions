"""What a turned knee asks of a leg's joints: the arithmetic of `tools/knee_turn_maths.py`.

Every leg in these tests is made up here, so that each angle can be
worked out by hand or found a second way: a turn is built from a twist
and a swing that are known, and the two are asked for back. Whether a
rig in Blender gives the same angles is `just knee-turn-check`, which
needs Blender.
"""

import importlib.util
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
    import knee_turn_maths as turning
    import numpy as np
    import refit_knee_maths as knee

NEEDS = "needs NumPy"
# A right leg under a pelvis whose hips are 0.6 m apart. The animal faces -y, and its right is -x.
HIP, OTHER = (-0.3, 0.0, 2.0), (0.3, 0.0, 2.0)
KNEE, ANKLE, TOE = (-0.3, -0.5, 1.2), (-0.3, 0.1, 0.4), (-0.3, -0.2, 0.05)
FRONT, RIGHT, DOWN = (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)


def about(axis, degrees):
    """A turn by an angle about a line through the middle of everything, as a 3 by 3."""
    return knee.about(np.zeros(3), np.asarray(axis, dtype=float), math.radians(degrees))[:3, :3]


@unittest.skipUnless(HAVE, NEEDS)
class DirectionTest(unittest.TestCase):
    def test_a_direction_has_a_length_of_one(self):
        np.testing.assert_allclose(turning.unit([0.0, 3.0, 4.0]), [0.0, 0.6, 0.8])

    def test_a_line_of_no_length_points_nowhere(self):
        with self.assertRaises(ValueError):
            turning.unit([0.0, 0.0, 0.0])

    def test_outward_is_away_from_the_other_hip(self):
        np.testing.assert_allclose(turning.outward(HIP, OTHER), RIGHT)
        np.testing.assert_allclose(turning.outward(OTHER, HIP), [1.0, 0.0, 0.0])


@unittest.skipUnless(HAVE, NEEDS)
class AbductionTest(unittest.TestCase):
    def test_a_thigh_that_swings_fore_and_aft_is_not_abducted(self):
        self.assertAlmostEqual(turning.abduction(HIP, KNEE, OTHER), 0.0)
        self.assertAlmostEqual(turning.abduction(HIP, (-0.3, 0.7, 1.9), OTHER), 0.0)

    def test_a_knee_held_out_is_abducted_by_the_angle_it_is_held_out_by(self):
        for degrees in (5.0, 30.0, 60.0):
            out = np.asarray(HIP) + math.sin(math.radians(degrees)) * np.asarray(RIGHT) + math.cos(math.radians(degrees)) * np.asarray(DOWN)
            self.assertAlmostEqual(turning.abduction(HIP, out, OTHER), degrees)

    def test_a_knee_under_the_body_is_abducted_by_less_than_nothing(self):
        self.assertAlmostEqual(turning.abduction(HIP, (0.0, 0.0, 1.7), OTHER), -45.0)

    def test_both_legs_are_measured_alike(self):
        mirrored = [(-x, y, z) for x, y, z in ((-0.5, -0.2, 1.3), HIP, OTHER)]
        self.assertAlmostEqual(turning.abduction(HIP, (-0.5, -0.2, 1.3), OTHER), turning.abduction(mirrored[1], mirrored[0], mirrored[2]))

    def test_a_pelvis_that_rolls_takes_the_measure_with_it(self):
        roll = about(FRONT, 20.0)
        rolled = [roll @ np.asarray(point) for point in (HIP, (-0.5, -0.2, 1.3), OTHER)]
        self.assertAlmostEqual(turning.abduction(*rolled), turning.abduction(HIP, (-0.5, -0.2, 1.3), OTHER))

    def test_how_far_out_a_point_lies_is_along_the_line_through_the_hips(self):
        self.assertAlmostEqual(turning.out_by(HIP, (-0.55, -3.0, 0.2), OTHER), 0.25)
        self.assertAlmostEqual(turning.out_by(HIP, (0.1, 0.0, 1.0), OTHER), -0.4)


@unittest.skipUnless(HAVE, NEEDS)
class HingeTest(unittest.TestCase):
    def test_a_hinge_lies_across_both_its_bones(self):
        axis = turning.hinge(np.asarray(KNEE) - ANKLE, np.asarray(TOE) - ANKLE)
        self.assertAlmostEqual(float(np.linalg.norm(axis)), 1.0)
        self.assertAlmostEqual(float(np.dot(axis, np.asarray(KNEE) - ANKLE)), 0.0)
        self.assertAlmostEqual(float(np.dot(axis, np.asarray(TOE) - ANKLE)), 0.0)

    def test_two_bones_in_one_line_have_no_hinge(self):
        with self.assertRaises(ValueError):
            turning.hinge([0.0, 0.0, 1.0], [0.0, 0.0, -2.0])

    def test_a_bone_that_bends_about_its_hinge_stays_on_it(self):
        axis = turning.hinge(np.asarray(KNEE) - ANKLE, np.asarray(TOE) - ANKLE)
        for degrees in (-40.0, 15.0, 70.0):
            self.assertAlmostEqual(turning.off_the_hinge(axis, about(axis, degrees) @ (np.asarray(TOE) - ANKLE)), 0.0)

    def test_a_bone_that_leans_off_its_hinge_is_off_by_the_angle_it_leans(self):
        self.assertAlmostEqual(turning.off_the_hinge([1.0, 0.0, 0.0], [math.sin(math.radians(12.0)), 0.0, -math.cos(math.radians(12.0))]), 12.0)
        self.assertAlmostEqual(turning.off_the_hinge([1.0, 0.0, 0.0], [-1.0, 0.0, -1.0]), -45.0)


@unittest.skipUnless(HAVE, NEEDS)
class JointAnglesTest(unittest.TestCase):
    """A joint whose bone above carries a first axis along x and a reference along -z, and whose bone below hangs down along -z with y across it."""

    FIRST, REFERENCE, LONG, ACROSS = (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)

    def stance(self, flexed, abducted, rotated):
        """The bone below flexed about the first axis, then abducted about the floating axis, then rotated about its own length."""
        first = np.asarray(self.FIRST)
        flex = about(first, flexed)
        floating = flex @ turning.unit(np.cross(self.LONG, first))
        # Abduction leans the bone towards the way the first axis points: by the right hand about the floating axis.
        lean = about(floating, abducted)
        long = lean @ flex @ np.asarray(self.LONG)
        spin = about(long, rotated)
        return long, spin @ lean @ flex @ np.asarray(self.ACROSS)

    def test_a_joint_as_it_was_set_has_no_abduction(self):
        long, across = self.stance(0.0, 0.0, 0.0)
        self.assertAlmostEqual(turning.joint_angles(self.FIRST, long, across, self.REFERENCE)[1], 0.0)

    def test_the_three_angles_a_stance_was_made_with_are_given_back(self):
        zero = turning.joint_angles(self.FIRST, *self.stance(0.0, 0.0, 0.0), self.REFERENCE)
        for flexed, abducted, rotated in ((30.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, 25.0), (40.0, 15.0, -22.0), (-65.0, -8.0, 50.0), (80.0, 40.0, 10.0)):
            flexion, abduction, rotation = turning.joint_angles(self.FIRST, *self.stance(flexed, abducted, rotated), self.REFERENCE)
            self.assertAlmostEqual(turning.wrapped(flexion - zero[0]), flexed, msg=(flexed, abducted, rotated))
            self.assertAlmostEqual(abduction, abducted)
            self.assertAlmostEqual(turning.wrapped(rotation - zero[2]), rotated)

    def test_another_choice_of_reference_shifts_flexion_and_rotation_by_a_fixed_amount(self):
        shifts = set()
        for flexed, abducted, rotated in ((40.0, 15.0, -22.0), (-65.0, -8.0, 50.0), (10.0, 30.0, 5.0)):
            long, across = self.stance(flexed, abducted, rotated)
            ours = turning.joint_angles(self.FIRST, long, across, self.REFERENCE)
            theirs = turning.joint_angles(self.FIRST, long, about(long, 33.0) @ across, about(self.FIRST, 12.0) @ np.asarray(self.REFERENCE))
            self.assertAlmostEqual(ours[1], theirs[1])
            shifts.add((round(turning.wrapped(theirs[0] - ours[0]), 6), round(turning.wrapped(theirs[2] - ours[2]), 6)))
        self.assertEqual(len(shifts), 1)

    def test_the_angles_do_not_change_when_the_whole_joint_is_carried_round(self):
        carried = about((0.3, -1.0, 0.4), 70.0)
        long, across = self.stance(40.0, 15.0, -22.0)
        ours = turning.joint_angles(self.FIRST, long, across, self.REFERENCE)
        theirs = turning.joint_angles(carried @ np.asarray(self.FIRST), carried @ long, carried @ across, carried @ np.asarray(self.REFERENCE))
        np.testing.assert_allclose(ours, theirs, atol=1e-9)

    def test_a_bone_along_the_first_axis_is_refused(self):
        with self.assertRaises(ValueError):
            turning.joint_angles(self.FIRST, self.FIRST, self.ACROSS, self.REFERENCE)

    def test_a_bone_set_from_three_angles_has_those_angles(self):
        for first, reference in ((self.FIRST, self.REFERENCE), ((-0.2, 0.9, 0.3), (0.5, 0.1, -1.0))):
            for angles in ((0.0, 0.0, 0.0), (40.0, 15.0, -22.0), (-65.0, -8.0, 50.0), (170.0, 60.0, -175.0)):
                long, across = turning.bone_at(first, reference, *angles)
                self.assertAlmostEqual(float(np.linalg.norm(long)), 1.0)
                self.assertAlmostEqual(float(np.dot(long, across)), 0.0)
                np.testing.assert_allclose(turning.joint_angles(first, long, across, reference), angles, atol=1e-9)

    def test_a_stance_read_as_three_angles_and_set_again_is_the_stance_it_was(self):
        for flexed, abducted, rotated in ((30.0, 0.0, 0.0), (40.0, 15.0, -22.0), (-65.0, -8.0, 50.0)):
            long, across = self.stance(flexed, abducted, rotated)
            again = turning.bone_at(self.FIRST, self.REFERENCE, *turning.joint_angles(self.FIRST, long, across, self.REFERENCE))
            np.testing.assert_allclose(again[0], long, atol=1e-12)
            np.testing.assert_allclose(again[1], across, atol=1e-12)

    def test_a_thighs_abduction_is_its_joints(self):
        joint = np.asarray(HIP) + (-0.35, -0.2, -0.7)
        thigh = joint - np.asarray(HIP)
        self.assertAlmostEqual(turning.joint_angles(turning.outward(HIP, OTHER), thigh, FRONT, DOWN)[1], turning.abduction(HIP, joint, OTHER))

    def test_an_angle_about_an_axis_is_signed_by_the_right_hand_and_ignores_what_lies_along_it(self):
        self.assertAlmostEqual(turning.about_an_axis((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), 90.0)
        self.assertAlmostEqual(turning.about_an_axis((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)), -90.0)
        self.assertAlmostEqual(turning.about_an_axis((1.0, 0.0, 5.0), (1.0, 1.0, -3.0), (0.0, 0.0, 1.0)), 45.0)

    def test_an_angle_is_told_the_shorter_way_round(self):
        self.assertAlmostEqual(turning.wrapped(190.0), -170.0)
        self.assertAlmostEqual(turning.wrapped(-190.0), 170.0)
        self.assertAlmostEqual(turning.wrapped(24.0), 24.0)

    def test_the_angle_between_two_directions(self):
        self.assertAlmostEqual(turning.between((1.0, 0.0, 0.0), (0.0, 2.0, 0.0)), 90.0)
        self.assertAlmostEqual(turning.between((1.0, 0.0, 0.0), (-3.0, 0.0, 0.0)), 180.0)
        self.assertAlmostEqual(turning.between((1.0, 1.0, 0.0), (1.0, 0.0, 0.0)), 45.0)

    def test_a_knee_turned_out_is_abducted_and_rotated_outward_at_the_hip(self):
        hip, ankle, joint, other = (np.asarray(point, dtype=float) for point in (HIP, ANKLE, KNEE, OTHER))
        whole = knee.about(hip, ankle, knee.outward(hip, ankle, joint, hip - other) * math.radians(24.0))[:3, :3]
        first = turning.outward(HIP, OTHER)
        before = turning.joint_angles(first, joint - hip, FRONT, DOWN)
        after = turning.joint_angles(first, whole @ (joint - hip), whole @ np.asarray(FRONT), DOWN)
        self.assertGreater(after[1] - before[1], 5.0)
        # By the right hand about a right thigh that points down, a rotation of more than nothing turns its front outward.
        self.assertGreater(turning.wrapped(after[2] - before[2]), 10.0)
        twist, _ = turning.swing_twist(whole, joint - hip)
        self.assertAlmostEqual(turning.wrapped(after[2] - before[2]), twist, delta=2.0)


@unittest.skipUnless(HAVE, NEEDS)
class TurnTest(unittest.TestCase):
    def test_a_turn_is_its_own_nearest_turn(self):
        turn = about((1.0, 2.0, -0.5), 37.0)
        np.testing.assert_allclose(turning.turn_of(turn), turn, atol=1e-12)

    def test_a_turn_held_to_single_precision_is_read_as_the_turn(self):
        turn = about((1.0, 2.0, -0.5), 37.0)
        np.testing.assert_allclose(turning.turn_of(turn.astype(np.float32)), turn, atol=1e-6)

    def test_a_bone_stretched_by_a_hair_is_still_read(self):
        turn = about((0.0, 1.0, 1.0), 80.0)
        np.testing.assert_allclose(turning.turn_of(1.0001 * turn), turn, atol=1e-12)

    def test_a_bone_stretched_by_more_is_refused(self):
        with self.assertRaises(ValueError):
            turning.turn_of(1.01 * about((0.0, 1.0, 1.0), 80.0))
        with self.assertRaises(ValueError):
            turning.turn_of(np.diag([1.0, 1.0, 1.02]))

    def test_a_mirrored_bone_is_refused(self):
        with self.assertRaises(ValueError):
            turning.turn_of(np.diag([1.0, 1.0, -1.0]))

    def test_the_turn_between_two_stances_takes_the_first_to_the_second(self):
        before, turn = about((0.3, -1.0, 0.2), 50.0), about((1.0, 0.0, 2.0), 23.0)
        np.testing.assert_allclose(turning.turn_between(before, turn @ before), turn, atol=1e-12)

    def test_no_turn_lies_between_a_stance_and_itself(self):
        stance = about((0.3, -1.0, 0.2), 50.0)
        np.testing.assert_allclose(turning.turn_between(stance, stance), np.eye(3), atol=1e-12)


@unittest.skipUnless(HAVE, NEEDS)
class AngleTest(unittest.TestCase):
    def test_a_turn_turns_by_the_angle_it_was_made_with(self):
        for degrees in (0.0, 1e-3, 24.0, 90.0, 179.0, 180.0):
            self.assertAlmostEqual(turning.angle_of(about((1.0, -2.0, 0.5), degrees)), degrees, places=6)

    def test_a_turn_the_other_way_turns_by_as_much(self):
        self.assertAlmostEqual(turning.angle_of(about((1.0, -2.0, 0.5), -40.0)), 40.0)

    def test_a_turn_as_four_numbers_has_a_length_of_one_and_a_real_part_of_no_less_than_nothing(self):
        for axis, degrees in (((1.0, 0.0, 0.0), 30.0), ((0.0, 1.0, 0.0), 170.0), ((0.0, 0.0, 1.0), 200.0), ((1.0, 1.0, 1.0), 180.0), ((1.0, -2.0, 3.0), 359.0)):
            real, rest = turning.as_four(about(axis, degrees))
            self.assertGreaterEqual(real, 0.0)
            self.assertAlmostEqual(real * real + float(np.dot(rest, rest)), 1.0)

    def test_a_turn_as_four_numbers_is_the_half_angle_about_its_line(self):
        real, rest = turning.as_four(about((0.0, 0.0, 2.0), 60.0))
        self.assertAlmostEqual(real, math.cos(math.radians(30.0)))
        np.testing.assert_allclose(rest, [0.0, 0.0, math.sin(math.radians(30.0))], atol=1e-12)

    def test_the_four_numbers_give_the_turn_back(self):
        for axis, degrees in (((1.0, 0.0, 0.0), 30.0), ((0.0, 1.0, 0.0), 170.0), ((0.0, 0.0, 1.0), 181.0), ((1.0, 1.0, 1.0), 180.0), ((1.0, -2.0, 3.0), 300.0)):
            turn = about(axis, degrees)
            real, (x, y, z) = turning.as_four(turn)
            back = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * real), 2 * (x * z + y * real)],
                    [2 * (x * y + z * real), 1 - 2 * (x * x + z * z), 2 * (y * z - x * real)],
                    [2 * (x * z - y * real), 2 * (y * z + x * real), 1 - 2 * (x * x + y * y)],
                ]
            )
            np.testing.assert_allclose(back, turn, atol=1e-12)


@unittest.skipUnless(HAVE, NEEDS)
class SwingTwistTest(unittest.TestCase):
    def test_a_turn_about_a_bones_own_length_is_all_twist(self):
        for degrees in (-170.0, -24.0, 0.0, 7.5, 90.0, 179.0):
            twist, swing = turning.swing_twist(about(DOWN, degrees), DOWN)
            self.assertAlmostEqual(twist, degrees)
            self.assertAlmostEqual(swing, 0.0, places=5)

    def test_a_turn_about_a_line_across_a_bone_is_all_swing(self):
        for degrees in (3.0, 24.0, 90.0, 150.0):
            twist, swing = turning.swing_twist(about(RIGHT, degrees), DOWN)
            self.assertAlmostEqual(twist, 0.0)
            self.assertAlmostEqual(swing, degrees)

    def test_a_twist_and_then_a_swing_are_both_given_back(self):
        along = turning.unit(np.asarray(KNEE) - HIP)
        across = turning.unit(np.cross(along, RIGHT))
        for twisted, swung in ((22.0, 15.0), (-35.0, 60.0), (120.0, 5.0), (-3.0, 110.0)):
            twist, swing = turning.swing_twist(about(across, swung) @ about(along, twisted), along)
            self.assertAlmostEqual(twist, twisted)
            self.assertAlmostEqual(swing, swung)

    def test_a_twist_of_more_than_half_a_turn_is_told_as_the_shorter_way_round(self):
        self.assertAlmostEqual(turning.swing_twist(about(DOWN, 200.0), DOWN)[0], -160.0)

    def test_the_twist_is_the_same_whichever_space_the_turn_is_seen_in(self):
        along, turn, seen = turning.unit((0.2, -0.4, -1.0)), about((1.0, 0.5, -0.3), 31.0), about((0.0, 1.0, 1.0), 70.0)
        ours = turning.swing_twist(turn, along)
        theirs = turning.swing_twist(seen @ turn @ seen.T, seen @ along)
        np.testing.assert_allclose(ours, theirs, atol=1e-9)

    def test_a_turn_about_any_line_is_split_as_foretold(self):
        along = turning.unit(np.asarray(KNEE) - HIP)
        for given in (2.0, 12.0, 24.0, 40.0, 110.0):
            for between in (0.0, 10.0, 25.6, 60.0, 90.0):
                line = about(np.cross(along, RIGHT), between) @ along
                twist, swing = turning.swing_twist(about(line, given), along)
                told_twist, told_swing = turning.foretold(given, between)
                self.assertAlmostEqual(twist, told_twist, places=6)
                self.assertAlmostEqual(swing, told_swing, places=6)

    def test_a_turn_about_the_bone_is_foretold_as_all_twist_and_one_across_it_as_all_swing(self):
        np.testing.assert_allclose(turning.foretold(24.0, 0.0), (24.0, 0.0), atol=1e-9)
        np.testing.assert_allclose(turning.foretold(24.0, 90.0), (0.0, 24.0), atol=1e-9)

    def test_a_twist_by_the_right_hand_turns_a_right_thighs_front_out_and_a_left_thighs_in(self):
        self.assertEqual(turning.turns_front_out(DOWN, FRONT, RIGHT), 1)
        self.assertEqual(turning.turns_front_out(DOWN, FRONT, [1.0, 0.0, 0.0]), -1)
        # The front of a thigh turned by a small twist does move that way.
        moved = about(DOWN, 5.0) @ np.asarray(FRONT)
        self.assertGreater(float(np.dot(moved, RIGHT)), 0.0)

    def test_a_bone_that_points_straight_forward_has_no_front_to_turn(self):
        with self.assertRaises(ValueError):
            turning.turns_front_out(FRONT, FRONT, RIGHT)


@unittest.skipUnless(HAVE, NEEDS)
class LegTest(unittest.TestCase):
    """A made-up leg whose knee is turned out as the knee searches turn one: about the line from hip to ankle, the foot left where it was."""

    def turned(self, degrees):
        hip, ankle, joint, other = (np.asarray(point, dtype=float) for point in (HIP, ANKLE, KNEE, OTHER))
        way = knee.outward(hip, ankle, joint, hip - other)
        whole = knee.about(hip, ankle, way * math.radians(degrees))
        return whole[:3, :3], whole[:3, :3] @ joint + whole[:3, 3]

    def test_a_turn_out_abducts_the_thigh_and_carries_the_knee_out(self):
        last = 0.0
        for degrees in (8.0, 16.0, 24.0):
            _, joint = self.turned(degrees)
            now = turning.abduction(HIP, joint, OTHER)
            self.assertGreater(now, last)
            self.assertGreater(turning.out_by(HIP, joint, OTHER), 0.0)
            last = now

    def test_the_hip_is_asked_for_the_twist_and_the_swing_the_angle_between_thigh_and_line_foretells(self):
        thigh, line = np.asarray(KNEE, dtype=float) - HIP, np.asarray(ANKLE, dtype=float) - HIP
        between = math.degrees(math.acos(float(np.dot(turning.unit(thigh), turning.unit(line)))))
        for degrees in (8.0, 24.0, 40.0):
            turn, _ = self.turned(degrees)
            twist, swing = turning.swing_twist(turn, thigh)
            np.testing.assert_allclose((abs(twist), swing), turning.foretold(degrees, between), atol=1e-9)
            # The front of the thigh goes the way the knee goes: out.
            self.assertEqual(turning.turns_front_out(thigh, FRONT, RIGHT) * (1 if twist > 0 else -1), 1)

    def test_the_ankle_is_asked_to_twist_and_to_leave_its_hinge(self):
        shank, foot = np.asarray(KNEE, dtype=float) - ANKLE, np.asarray(TOE, dtype=float) - ANKLE
        axis = turning.hinge(shank, foot)
        self.assertAlmostEqual(turning.off_the_hinge(axis, foot), 0.0)
        turn, _ = self.turned(24.0)
        # The foot stays, and the shank carries the hinge round with it.
        self.assertGreater(abs(turning.off_the_hinge(turn @ axis, foot)), 5.0)
        twist, swing = turning.swing_twist(turn.T, foot)
        self.assertGreater(abs(twist), 5.0)
        self.assertGreater(swing, 5.0)
        self.assertAlmostEqual(turning.angle_of(turn), 24.0)

    def test_the_hip_and_the_ankle_stay_where_they_were(self):
        hip, ankle, joint = (np.asarray(point, dtype=float) for point in (HIP, ANKLE, KNEE))
        whole = knee.about(hip, ankle, math.radians(24.0))
        np.testing.assert_allclose(whole[:3, :3] @ hip + whole[:3, 3], hip, atol=1e-12)
        np.testing.assert_allclose(whole[:3, :3] @ ankle + whole[:3, 3], ankle, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(whole[:3, :3] @ joint + whole[:3, 3] - hip)), float(np.linalg.norm(joint - hip)))


def standing(length, across):
    """A bone's stance: its three axes as columns, with its length second and its first axis as near `across` as lies square to the length."""
    second = turning.unit(length)
    first = turning.unit(np.asarray(across, dtype=float) - float(np.dot(across, second)) * second)
    return np.column_stack([first, second, np.cross(first, second)])


@unittest.skipUnless(HAVE, NEEDS)
class HingeAxisTest(unittest.TestCase):
    """How far a joint is from having turned as a hinge: a made-up shank and foot, and the ankle between them."""

    def setUp(self):
        self.shank = standing(np.asarray(ANKLE, dtype=float) - KNEE, RIGHT)
        self.foot = standing(np.asarray(TOE, dtype=float) - ANKLE, RIGHT)
        self.axis = turning.hinge(np.asarray(KNEE, dtype=float) - ANKLE, np.asarray(TOE, dtype=float) - ANKLE)
        self.length = self.shank[:, 1]

    def turned(self, degrees):
        """The shank once the knee is turned out about the line from hip to ankle, as the searches turn one. The foot stays."""
        hip, ankle, joint, other = (np.asarray(point, dtype=float) for point in (HIP, ANKLE, KNEE, OTHER))
        way = knee.outward(hip, ankle, joint, hip - other)
        return knee.about(hip, ankle, way * math.radians(degrees))[:3, :3] @ self.shank

    def test_a_bone_carries_a_line_as_it_turns(self):
        turn = about((0.3, -0.5, 0.8), 37.0)
        np.testing.assert_allclose(turning.carried(self.shank, turn @ self.shank, self.axis), turn @ self.axis, atol=1e-12)
        np.testing.assert_allclose(turning.carried(self.shank, self.shank, (0.0, 0.0, 5.0)), (0.0, 0.0, 1.0), atol=1e-12)

    def test_a_spin_turns_the_line_about_the_bones_own_length_by_the_right_hand(self):
        for spin in (-40.0, 10.0, 75.0):
            np.testing.assert_allclose(turning.carried(self.shank, self.shank, self.axis, spin), about(self.length, spin) @ self.axis, atol=1e-12)
        turn = about((0.3, -0.5, 0.8), 37.0)
        np.testing.assert_allclose(turning.carried(self.shank, turn @ self.shank, self.axis, 25.0), about(turn @ self.length, 25.0) @ turn @ self.axis, atol=1e-12)

    def test_a_joint_that_only_flexes_is_on_its_axis(self):
        for flexed in (-50.0, 12.0, 35.0):
            self.assertAlmostEqual(turning.off_its_axis((self.shank, self.shank), (self.foot, about(self.axis, flexed) @ self.foot), self.axis), 0.0, places=5)
        # Whichever bone does the flexing, and wherever the two have been carried together.
        both = about((0.2, 0.9, -0.4), 63.0)
        self.assertAlmostEqual(turning.off_its_axis((self.shank, both @ about(self.axis, -20.0) @ self.shank), (self.foot, both @ self.foot), self.axis), 0.0, places=5)

    def test_a_foot_turned_about_the_shank_is_off_by_the_turn(self):
        for degrees in (5.0, 20.0, 60.0):
            self.assertAlmostEqual(turning.off_its_axis((self.shank, self.shank), (self.foot, about(self.length, degrees) @ self.foot), self.axis), degrees)

    def test_a_foot_leaned_sideways_is_off_by_the_lean(self):
        across = np.cross(self.axis, self.length)
        for degrees in (5.0, 20.0, 60.0):
            self.assertAlmostEqual(turning.off_its_axis((self.shank, self.shank), (self.foot, about(across, degrees) @ self.foot), self.axis), degrees)

    def test_how_far_off_is_the_swing_of_the_joints_turn_about_its_axis(self):
        # The joint's turn as the shank sees it, split about the hinge: the twist is flexion and the swing is the rest.
        after = self.turned(24.0)
        seen = (after.T @ self.foot) @ (self.shank.T @ self.foot).T
        _, swing = turning.swing_twist(seen, self.shank.T @ self.axis)
        self.assertAlmostEqual(turning.off_its_axis((self.shank, after), (self.foot, self.foot), self.axis), swing)

    def test_a_turned_knee_takes_the_ankle_off_its_axis_and_no_turn_does_not(self):
        self.assertAlmostEqual(turning.off_its_axis((self.shank, self.turned(0.0)), (self.foot, self.foot), self.axis), 0.0, places=5)
        last = 0.0
        for degrees in (8.0, 16.0, 24.0, 40.0):
            now = turning.off_its_axis((self.shank, self.turned(degrees)), (self.foot, self.foot), self.axis)
            self.assertGreater(now, last + 1.0)
            last = now

    def test_a_foot_turned_about_the_shank_is_put_back_by_spinning_the_shank_as_far(self):
        for degrees in (-30.0, 8.0, 45.0):
            spin, least = turning.least_off_its_axis((self.shank, self.shank), (self.foot, about(self.length, degrees) @ self.foot), self.axis)
            self.assertAlmostEqual(spin, degrees)
            self.assertAlmostEqual(least, 0.0, places=5)

    def test_no_spin_undoes_a_lean(self):
        across = np.cross(self.axis, self.length)
        for degrees in (5.0, 20.0):
            spin, least = turning.least_off_its_axis((self.shank, self.shank), (self.foot, about(across, degrees) @ self.foot), self.axis)
            self.assertAlmostEqual(spin, 0.0, places=5)
            self.assertAlmostEqual(least, degrees)

    def test_the_spin_found_reaches_the_least_and_no_other_spin_does_better(self):
        for degrees in (8.0, 24.0, 40.0):
            bones = ((self.shank, self.turned(degrees)), (self.foot, self.foot))
            spin, least = turning.least_off_its_axis(*bones, self.axis)
            self.assertAlmostEqual(turning.off_its_axis(*bones, self.axis, spin), least)
            self.assertLess(least, turning.off_its_axis(*bones, self.axis) - 1.0)
            tried = [turning.off_its_axis(*bones, self.axis, other) for other in np.linspace(-90.0, 90.0, 3601)]
            self.assertGreaterEqual(min(tried), least - 1e-9)
            self.assertAlmostEqual(min(tried), least, places=4)

    def test_the_least_is_how_far_the_axis_leans_out_of_the_plane_across_the_turned_shank(self):
        for degrees in (8.0, 24.0, 40.0):
            after = self.turned(degrees)
            _, least = turning.least_off_its_axis((self.shank, after), (self.foot, self.foot), self.axis)
            self.assertAlmostEqual(least, abs(turning.off_the_hinge(after[:, 1], self.axis)))

    def test_the_spin_turns_a_right_shanks_front_inward(self):
        for degrees in (8.0, 24.0, 40.0):
            spin, _ = turning.least_off_its_axis((self.shank, self.turned(degrees)), (self.foot, self.foot), self.axis)
            self.assertLess(turning.turns_front_out(self.length, FRONT, RIGHT) * spin, -1.0)

    def test_the_answer_is_the_same_whichever_space_the_leg_is_seen_in(self):
        after = self.turned(24.0)
        here = turning.least_off_its_axis((self.shank, after), (self.foot, self.foot), self.axis)
        seen = about((0.6, 0.1, -0.7), 111.0)
        there = turning.least_off_its_axis((seen @ self.shank, seen @ after), (seen @ self.foot, seen @ self.foot), seen @ self.axis)
        np.testing.assert_allclose(there, here, atol=1e-9)
        self.assertAlmostEqual(
            turning.off_its_axis((seen @ self.shank, seen @ after), (seen @ self.foot, seen @ self.foot), seen @ self.axis),
            turning.off_its_axis((self.shank, after), (self.foot, self.foot), self.axis),
        )

    def test_the_turn_alone_foretells_the_least(self):
        hip, ankle, joint, other = (np.asarray(point, dtype=float) for point in (HIP, ANKLE, KNEE, OTHER))
        way = knee.outward(hip, ankle, joint, hip - other)
        for degrees in (8.0, 24.0, 40.0):
            _, least = turning.least_off_its_axis((self.shank, self.turned(degrees)), (self.foot, self.foot), self.axis)
            self.assertAlmostEqual(turning.least_foretold(way * degrees, ankle - hip, ankle - joint, self.axis), least)
        self.assertAlmostEqual(turning.least_foretold(0.0, ankle - hip, ankle - joint, self.axis), 0.0)

    def test_in_a_flat_leg_the_sine_of_the_least_is_the_turns_sine_times_the_sine_of_the_shanks_lean(self):
        # Hip, knee, ankle and toe in one plane, so the line from hip to ankle lies in the plane square to the ankle's axis.
        hip, joint, ankle, toe = (np.array(point) for point in ((0.0, 0.0, 2.0), (0.0, -0.5, 1.2), (0.0, 0.2, 0.5), (0.0, -0.2, 0.1)))
        axis = turning.hinge(joint - ankle, toe - ankle)
        lean = turning.between(ankle - joint, ankle - hip)
        self.assertGreater(lean, 10.0)
        for degrees in (-30.0, 8.0, 24.0):
            wanted = math.degrees(math.asin(abs(math.sin(math.radians(degrees))) * math.sin(math.radians(lean))))
            self.assertAlmostEqual(turning.least_foretold(degrees, ankle - hip, ankle - joint, axis), wanted)

    def test_the_turn_alone_foretells_the_least_of_a_leg_that_is_not_flat_and_which_way_it_is_turned_matters(self):
        # A toe out to the side, so the line from hip to ankle lies out of the plane square to the ankle's axis.
        hip, joint, ankle, toe = (np.array(point) for point in ((0.0, 0.0, 2.0), (0.1, -0.5, 1.2), (0.0, 0.2, 0.5), (0.3, -0.2, 0.1)))
        axis = turning.hinge(joint - ankle, toe - ankle)
        self.assertGreater(abs(float(np.dot(turning.unit(ankle - hip), axis))), 0.05)
        shank, foot = standing(ankle - joint, RIGHT), standing(toe - ankle, RIGHT)
        for degrees in (-24.0, 24.0):
            after = knee.about(hip, ankle, math.radians(degrees))[:3, :3] @ shank
            _, least = turning.least_off_its_axis((shank, after), (foot, foot), axis)
            self.assertAlmostEqual(turning.least_foretold(degrees, ankle - hip, ankle - joint, axis), least)
        self.assertGreater(abs(turning.least_foretold(24.0, ankle - hip, ankle - joint, axis) - turning.least_foretold(-24.0, ankle - hip, ankle - joint, axis)), 0.5)

    def test_a_shank_along_the_line_it_is_turned_about_asks_nothing_of_the_ankle(self):
        for degrees in (8.0, 24.0, 90.0):
            self.assertAlmostEqual(turning.least_foretold(degrees, self.length, self.length, self.axis), 0.0)

    def test_an_axis_along_the_bone_above_is_refused(self):
        with self.assertRaises(ValueError):
            turning.least_off_its_axis((self.shank, self.shank), (self.foot, self.foot), self.length)

    def test_a_stretched_bone_is_refused(self):
        with self.assertRaises(ValueError):
            turning.off_its_axis((self.shank, 1.01 * self.shank), (self.foot, self.foot), self.axis)


if __name__ == "__main__":
    unittest.main()
