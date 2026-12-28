"""Setting a jointed model's hips a chosen distance apart, on a made-up pair of legs.

The pair hangs two legs from one segment, 0.2 m apart, as the published
leg does. No deposit is read.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import balance, fit, hips, simm
from bones.made_up import HEAVY, PAIR

MODEL = simm.read_joints(HEAVY)
RIGHT, LEFT = "hip", "hip_L"
POSES = (
    {"hip_extension": 20.0, "hip_abduction": 12.0, "hip_rotation": -9.0, "knee_angle": 40.0},
    {"hip_extension_L": -30.0, "hip_abduction_L": 7.0, "hip_rotation_L": 25.0, "knee_varus_L": -11.0, "roll": 14.0},
)


def with_move(model: simm.Model, name: str, move: str, to: simm.Move) -> simm.Model:
    """The model with one move of one joint replaced."""
    return replace(model, joints=tuple(replace(one, moves={**one.moves, move: to}) if one.name == name else one for one in model.joints))


def across(model: simm.Model) -> tuple[float, float]:
    one, two = hips.places(model, RIGHT, LEFT)
    return float(one[2]), float(two[2])


class ReadTest(unittest.TestCase):
    def test_the_legs_hang_from_one_segment_at_two_places_across(self) -> None:
        self.assertEqual(hips.hang(MODEL, RIGHT, LEFT), ("hips", "thigh", "thigh_L"))
        self.assertEqual(hips.hang(MODEL, LEFT, RIGHT), ("hips", "thigh_L", "thigh"))
        one, two = hips.places(MODEL, RIGHT, LEFT)
        np.testing.assert_allclose(one, (0.0, 0.0, 0.05), atol=1e-15)
        np.testing.assert_allclose(two, (0.0, 0.0, -0.15), atol=1e-15)
        self.assertAlmostEqual(hips.apart(MODEL, RIGHT, LEFT), 0.2, places=15)
        self.assertAlmostEqual(hips.apart(MODEL, LEFT, RIGHT), 0.2, places=15)
        self.assertAlmostEqual(hips.middle(MODEL, RIGHT, LEFT), -0.05, places=15)
        # Along the animal and up it the two are at one place.
        np.testing.assert_allclose((hips.apart(MODEL, RIGHT, LEFT, "tx"), hips.apart(MODEL, RIGHT, LEFT, "ty")), (0.0, 0.0), atol=1e-15)

    def test_what_is_not_two_joints_of_one_segment_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no joint of this model"):
            hips.places(MODEL, RIGHT, "hip_M")
        with self.assertRaisesRegex(ValueError, "do not hang two segments from one third"):
            hips.places(MODEL, "knee", "knee_L")
        with self.assertRaisesRegex(ValueError, "do not hang two segments from one third"):
            hips.places(MODEL, RIGHT, RIGHT)
        with self.assertRaisesRegex(ValueError, "not a move that shifts a joint"):
            hips.apart(MODEL, RIGHT, LEFT, "r1")
        with self.assertRaisesRegex(ValueError, "not a move that shifts a joint"):
            hips.middle(MODEL, RIGHT, LEFT, "across")


class SpreadTest(unittest.TestCase):
    def test_each_hip_goes_out_by_the_same_amount_and_nothing_else_changes(self) -> None:
        wide = hips.spread(MODEL, 0.5, RIGHT, LEFT)
        np.testing.assert_allclose(across(wide), (0.2, -0.3), atol=1e-15)
        self.assertAlmostEqual(hips.apart(wide, RIGHT, LEFT), 0.5, places=15)
        self.assertAlmostEqual(hips.middle(wide, RIGHT, LEFT), hips.middle(MODEL, RIGHT, LEFT), places=15)
        # The model handed in is left as it was.
        np.testing.assert_allclose(across(MODEL), (0.05, -0.15), atol=1e-15)
        self.assertEqual((wide.segments, wide.coordinates, wide.functions, wide.name), (MODEL.segments, MODEL.coordinates, MODEL.functions, MODEL.name))
        for was, now in zip(MODEL.joints, wide.joints, strict=True):
            if was.name in (RIGHT, LEFT):
                self.assertEqual({key: item for key, item in now.moves.items() if key != "tz"}, {key: item for key, item in was.moves.items() if key != "tz"})
                self.assertEqual((now.parent, now.child, now.order, now.axes), (was.parent, was.child, was.order, was.axes))
            else:
                self.assertEqual(now, was)

    def test_hips_can_be_brought_together_and_left_where_they_are(self) -> None:
        np.testing.assert_allclose(across(hips.spread(MODEL, 0.06, RIGHT, LEFT)), (-0.02, -0.08), atol=1e-15)
        np.testing.assert_allclose(across(hips.spread(MODEL, 0.2, RIGHT, LEFT)), (0.05, -0.15), atol=1e-15)
        # Named the other way round, each still goes out on its own side.
        np.testing.assert_allclose(across(hips.spread(MODEL, 0.5, LEFT, RIGHT)), (0.2, -0.3), atol=1e-15)

    def test_the_hips_stay_that_far_apart_in_every_pose(self) -> None:
        wide = hips.spread(MODEL, 0.5, RIGHT, LEFT)
        for pose in POSES:
            world = simm.placed(wide, pose, "floor")
            thighs = np.linalg.inv(world["hips"]) @ np.array([world["thigh"][:, 3], world["thigh_L"][:, 3]]).T
            np.testing.assert_allclose(thighs[:3].T, [(0.0, 0.0, 0.2), (0.0, 0.0, -0.3)], atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(world["thigh"][:3, 3] - world["thigh_L"][:3, 3])), 0.5, places=12)

    def test_a_file_written_with_the_other_sign_is_spread_the_same(self) -> None:
        # The left hip to the right of the right one: each still goes out from the middle on the side it is on.
        swapped = with_move(with_move(MODEL, RIGHT, "tz", simm.Move(0.15)), LEFT, "tz", simm.Move(-0.05))
        np.testing.assert_allclose(across(swapped), (-0.15, 0.05), atol=1e-15)
        np.testing.assert_allclose(across(hips.spread(swapped, 0.5, RIGHT, LEFT)), (-0.3, 0.2), atol=1e-15)

    def test_what_cannot_be_spread_is_refused(self) -> None:
        for none in (0.0, -0.2, float("nan")):
            with self.assertRaisesRegex(ValueError, "more than nought"):
                hips.spread(MODEL, none, RIGHT, LEFT)
        together = with_move(MODEL, LEFT, "tz", simm.Move(-0.05))
        with self.assertRaisesRegex(ValueError, "at one place along tz"):
            hips.spread(together, 0.5, RIGHT, LEFT)
        with self.assertRaisesRegex(ValueError, "at one place along tx"):
            hips.spread(MODEL, 0.5, RIGHT, LEFT, "tx")
        follows = with_move(MODEL, RIGHT, "tz", simm.Move(-0.05, "same", "hip_rotation"))
        with self.assertRaisesRegex(ValueError, "follows a coordinate"):
            hips.spread(follows, 0.5, RIGHT, LEFT)
        with self.assertRaisesRegex(ValueError, "not a move that shifts a joint"):
            hips.shifted(MODEL, RIGHT, "r3", 1.0)

    def test_a_move_that_does_not_go_straight_across_is_refused(self) -> None:
        rest = hips.places(MODEL, RIGHT, LEFT)
        for moved in ((0.0, 0.0, 0.8), (0.0, 0.3, 1.0), (0.2, 0.0, -1.0)):
            skewed = (rest[0] + np.array(moved), rest[1])
            # The first asking is for the model at rest, the second for the right hip moved by a metre.
            with mock.patch.object(hips, "places", side_effect=[rest, skewed]), self.assertRaisesRegex(ValueError, "hip's tz does not move its segment straight"):
                hips.spread(MODEL, 0.5, RIGHT, LEFT)


class CentredTest(unittest.TestCase):
    def test_the_mass_centre_is_put_midway_between_the_hips_across(self) -> None:
        self.assertEqual(MODEL.segments["hips"].centre, (0.3, -0.1, 0.0))
        centred = hips.centred(MODEL, RIGHT, LEFT)
        np.testing.assert_allclose(centred.segments["hips"].centre, (0.3, -0.1, -0.05), atol=1e-15)
        self.assertEqual(centred.segments["hips"].mass, 60.0)
        self.assertEqual({name: one for name, one in centred.segments.items() if name != "hips"}, {name: one for name, one in MODEL.segments.items() if name != "hips"})
        self.assertEqual((centred.joints, centred.coordinates), (MODEL.joints, MODEL.coordinates))
        # Spread first, the place midway is where it was, and so is the centre put there.
        np.testing.assert_allclose(hips.centred(hips.spread(MODEL, 0.5, RIGHT, LEFT), RIGHT, LEFT).segments["hips"].centre, (0.3, -0.1, -0.05), atol=1e-15)
        # The whole model's mass centre moves across by the hips' share of the mass, and no other way.
        was = balance.weighed(MODEL, simm.placed(MODEL, None, "floor"))
        now = balance.weighed(centred, simm.placed(centred, None, "floor"))
        self.assertEqual(now[0], was[0])
        np.testing.assert_allclose(now[1] - was[1], (0.0, 0.0, -0.05 * 60.0 / was[0]), atol=1e-15)

    def test_a_segment_with_no_mass_has_no_centre_to_put(self) -> None:
        with self.assertRaisesRegex(ValueError, "hips is given no mass"):
            hips.centred(simm.read_joints(PAIR), RIGHT, LEFT)


class TurnTest(unittest.TestCase):
    def test_three_angles_stand_for_one_turn(self) -> None:
        np.testing.assert_array_equal(hips.turning(np.zeros(3)), np.eye(3))
        quarter = hips.turning(np.array([0.0, 0.0, 90.0]))
        np.testing.assert_allclose(quarter @ [1.0, 0.0, 0.0], (0.0, 1.0, 0.0), atol=1e-15)
        np.testing.assert_allclose(quarter @ [0.0, 0.0, 1.0], (0.0, 0.0, 1.0), atol=1e-15)
        for about in ((1.366, 0.5581, 0.05377), (-40.0, 25.0, 110.0), (0.0, -3.0, 0.0)):
            turn = hips.turning(np.array(about))
            np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-14)
            self.assertAlmostEqual(float(np.linalg.det(turn)), 1.0, places=14)
            # The same three angles the fit's own reading of a turn gives back.
            np.testing.assert_allclose(fit.about(turn), about, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "three angles"):
            hips.turning(np.array([1.0, 2.0]))

    def test_another_frame_is_brought_into_ours_by_a_turn_and_one_point(self) -> None:
        turn = hips.turning(np.array([10.0, -35.0, 20.0]))
        theirs, ours = np.array([0.7, 0.1, -0.02]), np.array([-0.774, 3.225, -0.08])
        ride = hips.riding(turn, theirs, ours)
        np.testing.assert_allclose(ride @ [*theirs, 1.0], [*ours, 1.0], atol=1e-14)
        # A step along one of our directions is, in their frame, that step turned.
        for step in np.eye(3):
            np.testing.assert_allclose((ride @ [*(theirs + turn @ step), 1.0])[:3], ours + step, atol=1e-14)
        np.testing.assert_array_equal(ride[3], (0.0, 0.0, 0.0, 1.0))
        np.testing.assert_allclose(hips.riding(np.eye(3), theirs, ours)[:3, 3], ours - theirs, atol=1e-15)
        for bad in (2.0 * np.eye(3), np.diag([1.0, 1.0, -1.0]), np.eye(4), np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])):
            with self.assertRaisesRegex(ValueError, "neither stretched nor mirrored"):
                hips.riding(bad, theirs, ours)


if __name__ == "__main__":
    unittest.main()
