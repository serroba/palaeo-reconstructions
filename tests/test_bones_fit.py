"""Laying one bone on another.

Everything here is tried on made-up shapes. A lump with no two sides
alike stands for the bone that is laid on, a patch of its own surface
for the bone that is laid, and the patch is put out by a known turn and
shift that the fit must take back. No scan is read.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import bend, fit

AXIS = np.array([0.3, -0.5, 0.8])
TURN = bend.about(AXIS, 37.0)
SHIFT = np.array([-1.2, 0.4, 0.25])
# What the patch is put out by before it is laid: a few degrees and a few centimetres, as a start near the answer is.
OUT = fit.Placing(bend.about(np.array([0.2, 1.0, -0.4]), 4.0), np.array([0.03, -0.02, 0.02]))
# A point fixed to the patch and off its surface, as a joint's centre is fixed to a bone.
PROBE = np.array([0.1, -0.3, 0.45])
# How near the probe must come back, in the lump's units: the lump is 1.6 long.
NEAR = 0.003


def lump(rows: int = 24, around: int = 48, even: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A closed surface that faces outwards, with bumps that make no two sides of it alike.

    With `even` its two sides across, +z and -z, are each the other
    mirrored, corner for corner, as the two sides of a hip are meant to
    be. Front and back, and top and bottom, still differ.
    """
    first, second, third = (0.0, np.pi / 2, np.pi / 2) if even else (0.4, 1.1, 0.0)
    corners = [np.array([0.0, 0.4, 0.0])]
    for row in range(1, rows):
        polar = np.pi * row / rows
        for step in range(around):
            angle = 2 * np.pi * step / around
            far = 1 + np.sin(polar) * (0.22 * np.cos(3 * angle + first) + 0.18 * np.sin(angle + second) * np.cos(polar) + 0.1 * np.sin(2 * angle + third) * np.sin(3 * polar))
            corners.append(far * np.array([0.8 * np.sin(polar) * np.cos(angle), 0.4 * np.cos(polar), 0.3 * np.sin(polar) * np.sin(angle)]))
    corners.append(np.array([0.0, -0.4, 0.0]))
    last = len(corners) - 1
    faces = []
    for step in range(around):
        after = (step + 1) % around
        faces.append([0, 1 + after, 1 + step])
        faces.append([last, last - around + step, last - around + after])
        for row in range(rows - 2):
            a, b = 1 + row * around + step, 1 + row * around + after
            faces.append([a, b, b + around])
            faces.append([a, b + around, a + around])
    return np.array(corners), np.array(faces, dtype=np.int64)


def patch(corners: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The faces of one side of the lump: a sheet with an edge, as an ilium is one side of a hip."""
    middles = corners[faces].mean(axis=1)
    return faces[(middles[:, 2] > 0.05) & (middles[:, 0] > -0.5)]


def onto(corners: np.ndarray, faces: np.ndarray, count: int = 240_000) -> fit.Onto:
    return fit.Onto(np.vstack([corners, fit.spread(corners, faces, count, 1)]))


class PlacingTest(unittest.TestCase):
    def test_a_bone_is_sized_then_turned_then_shifted(self) -> None:
        point = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(fit.Placing(TURN, SHIFT, 2.0).put(point), 2.0 * point @ TURN.T + SHIFT)

    def test_two_placings_made_one_after_the_other_are_one(self) -> None:
        first, after = fit.Placing(TURN, SHIFT, 1.5), fit.Placing(bend.about(np.array([1.0, 0.0, 0.2]), -50.0), np.array([0.3, 0.1, -2.0]), 0.7)
        points = np.random.default_rng(0).normal(size=(20, 3))
        np.testing.assert_allclose(first.then(after).put(points), after.put(first.put(points)), atol=1e-12)

    def test_a_placing_is_undone(self) -> None:
        placing = fit.Placing(TURN, SHIFT, 1.3)
        points = np.random.default_rng(1).normal(size=(20, 3))
        np.testing.assert_allclose(placing.back().put(placing.put(points)), points, atol=1e-12)
        np.testing.assert_allclose(fit.LEFT_ALONE.put(points), points)

    def test_a_turn_is_told_as_its_axis_as_long_as_its_angle(self) -> None:
        np.testing.assert_allclose(fit.about(TURN), 37.0 * AXIS / np.linalg.norm(AXIS), atol=1e-9)
        np.testing.assert_allclose(fit.about(bend.about(np.array([0.0, 0.0, 1.0]), -5.0)), [0.0, 0.0, -5.0], atol=1e-9)
        np.testing.assert_array_equal(fit.about(np.eye(3)), np.zeros(3))

    def test_the_turn_midway_is_half_of_the_way_from_one_to_the_other(self) -> None:
        np.testing.assert_allclose(fit.halfway(np.eye(3), bend.about(AXIS, 20.0)), bend.about(AXIS, 10.0), atol=1e-12)
        other = bend.about(np.array([1.0, 0.2, 0.0]), -12.0)
        np.testing.assert_allclose(fit.halfway(TURN, other), fit.halfway(other, TURN), atol=1e-12)
        np.testing.assert_allclose(fit.halfway(TURN, TURN), TURN, atol=1e-12)


class SpreadTest(unittest.TestCase):
    SQUARE = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0], [5.0, 0.0, 1.0], [5.0, 2.0, 1.0], [5.0, 0.0, 7.0]])

    def test_points_lie_on_the_surface_and_are_the_same_for_one_seed(self) -> None:
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        points = fit.spread(self.SQUARE, faces, 500, 4)
        self.assertEqual(points.shape, (500, 3))
        np.testing.assert_array_equal(points[:, 2], 0.0)
        self.assertTrue(((points[:, :2] >= 0.0) & (points[:, :2] <= 2.0)).all())
        np.testing.assert_array_equal(points, fit.spread(self.SQUARE, faces, 500, 4))
        self.assertFalse(np.array_equal(points, fit.spread(self.SQUARE, faces, 500, 5)))

    def test_each_part_has_as_many_points_as_its_area_asks_for(self) -> None:
        # The square's half has an area of 2 and the upright triangle of 6.
        points = fit.spread(self.SQUARE, np.array([[0, 1, 2], [4, 5, 6]]), 20_000)
        self.assertAlmostEqual(float((points[:, 0] > 4.0).mean()), 0.75, delta=0.02)

    def test_a_surface_with_no_area_or_no_points_asked_for_is_refused(self) -> None:
        # Left to itself the drawing fails on a share that is no number, which says nothing of the surface.
        with self.assertRaisesRegex(ValueError, "some area"):
            fit.spread(self.SQUARE, np.array([[0, 0, 1]]), 10)
        with self.assertRaisesRegex(ValueError, "at least one"):
            fit.spread(self.SQUARE, np.array([[0, 1, 2]]), 0)


class LaidTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mine = np.random.default_rng(2).normal(size=(40, 3))

    def test_a_known_turn_and_shift_are_found_from_matched_points(self) -> None:
        found = fit.laid(self.mine, self.mine @ TURN.T + SHIFT)
        np.testing.assert_allclose(found.turn, TURN, atol=1e-12)
        np.testing.assert_allclose(found.shift, SHIFT, atol=1e-12)
        self.assertEqual(found.size, 1.0)

    def test_a_size_is_found_only_when_asked_for(self) -> None:
        theirs = 1.25 * self.mine @ TURN.T + SHIFT
        found = fit.laid(self.mine, theirs, sized=True)
        self.assertAlmostEqual(found.size, 1.25, places=12)
        np.testing.assert_allclose(found.put(self.mine), theirs, atol=1e-12)
        kept = fit.laid(self.mine, theirs)
        self.assertEqual(kept.size, 1.0)
        np.testing.assert_allclose(kept.turn, TURN, atol=1e-12)

    def test_a_bone_is_never_turned_inside_out(self) -> None:
        found = fit.laid(self.mine, self.mine * np.array([1.0, 1.0, -1.0]))
        self.assertAlmostEqual(float(np.linalg.det(found.turn)), 1.0, places=12)
        np.testing.assert_allclose(found.turn @ found.turn.T, np.eye(3), atol=1e-12)

    def test_no_other_placing_leaves_less_between_matched_points(self) -> None:
        theirs = self.mine @ TURN.T + SHIFT + np.random.default_rng(3).normal(scale=0.05, size=self.mine.shape)
        found = fit.laid(self.mine, theirs)

        def left(placing: fit.Placing) -> float:
            return float(((placing.put(self.mine) - theirs) ** 2).sum())

        self.assertLess(left(found), left(fit.Placing(TURN, SHIFT)))
        for axis in np.eye(3):
            self.assertLess(left(found), left(fit.Placing(bend.about(axis, 0.5) @ found.turn, found.shift)))
            self.assertLess(left(found), left(fit.Placing(found.turn, found.shift + 0.01 * axis)))

    def test_points_that_leave_the_placing_open_are_refused(self) -> None:
        line = np.outer(np.arange(5.0), [1.0, 2.0, 3.0])
        # Each is refused for its own reason: two points are too few before they are points on one line.
        for mine, theirs, why in (
            (line, line, "on one line"),
            (self.mine, self.mine[:-1], "each matched with one other"),
            (self.mine[:2], self.mine[:2], "three or more points"),
        ):
            with self.assertRaisesRegex(ValueError, why):
                fit.laid(mine, theirs)


class SettleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corners, cls.faces = lump()
        cls.onto = onto(cls.corners, cls.faces)
        cls.points = fit.spread(cls.corners, patch(cls.corners, cls.faces), 3000)
        # The patch as a bone in a frame of its own, and the point fixed to it.
        cls.mine, cls.probe = OUT.back().put(cls.points), OUT.back().put(PROBE[None])[0]

    def off(self, found: fit.Fit) -> float:
        return float(np.linalg.norm(found.placing.put(self.probe[None])[0] - PROBE))

    def test_the_lump_is_closed_and_a_patch_of_it_is_a_sheet(self) -> None:
        self.assertEqual(fit.closed(self.faces), 0)
        self.assertGreater(fit.closed(patch(self.corners, self.faces)), 0)
        self.assertEqual(fit.closed(self.faces[1:]), 3)

    def test_a_patch_put_out_is_laid_back_where_it_came_from(self) -> None:
        found = fit.settle(self.mine, self.onto, steps=3000)
        self.assertTrue(found.settled)
        self.assertLess(found.steps, 3000)
        self.assertGreater(float(np.linalg.norm(self.probe - PROBE)), 10 * NEAR)
        self.assertLess(self.off(found), NEAR)
        self.assertEqual(found.apart.shape, (3000,))
        self.assertAlmostEqual(found.near, float(np.sqrt((np.sort(found.apart)[:2400] ** 2).mean())), places=12)

    def test_a_fit_stopped_early_says_that_it_has_not_settled(self) -> None:
        found = fit.settle(self.mine, self.onto, steps=1)
        self.assertEqual((found.steps, found.settled), (1, False))

    def test_a_part_the_other_bone_lacks_does_not_pull_the_fit_when_it_is_not_counted(self) -> None:
        # A tenth of the patch's points are lifted well off the surface, as a part of one bone that the other has not.
        lifted = self.points.copy()
        lifted[:300] += np.array([0.0, 0.0, 0.25])
        mine = OUT.back().put(lifted)
        trimmed, whole = fit.settle(mine, self.onto, keep=0.8, steps=3000), fit.settle(mine, self.onto, keep=1.0, steps=3000)
        self.assertLess(self.off(trimmed), NEAR)
        self.assertGreater(self.off(whole), 5 * self.off(trimmed))

    def test_a_bone_let_change_size_is_made_the_size_that_lies_closest(self) -> None:
        larger = fit.Placing(np.eye(3), np.zeros(3), 1.05).then(OUT.back()).put(self.points)
        found = fit.settle(larger, self.onto, keep=1.0, sized=True, steps=3000)
        self.assertAlmostEqual(found.placing.size * 1.05, 1.0, delta=0.02)
        self.assertEqual(fit.settle(larger, self.onto, keep=1.0, steps=3000).placing.size, 1.0)

    def test_startings_are_each_turn_about_the_middle_and_then_each_shift(self) -> None:
        middle = self.mine.mean(axis=0)
        shifts, turns = [np.zeros(3), np.array([0.05, 0.0, -0.02])], [np.eye(3), bend.about(np.array([1.0, 0.0, 0.0]), 15.0), TURN]
        made = fit.starts(OUT.put(middle[None])[0], shifts, turns, OUT)
        self.assertEqual(len(made), 6)
        for k, start in enumerate(made):
            np.testing.assert_allclose(start.put(middle[None])[0], OUT.put(middle[None])[0] + shifts[k % 2], atol=1e-12)
            np.testing.assert_allclose(start.turn, turns[k // 2] @ OUT.turn, atol=1e-12)

    def test_of_many_startings_the_closest_ending_is_first_and_is_where_the_patch_came_from(self) -> None:
        shifts, turns = [np.zeros(3), np.array([0.04, 0.02, 0.0])], [np.eye(3), bend.about(np.array([1.0, 0.0, 0.0]), 6.0)]
        fits = fit.many(self.mine, self.onto, fit.starts(self.mine.mean(axis=0), shifts, turns), steps=3000)
        self.assertEqual(len(fits), 4)
        ends = fit.endings(fits, self.probe)
        self.assertEqual(sum(end.count for end in ends), sum(1 for one in fits if one.settled))
        self.assertEqual(ends[0].fit.near, min(one.near for one in fits if one.settled))
        self.assertLess(self.off(ends[0].fit), NEAR)
        with self.assertRaisesRegex(ValueError, "at least one placing"):
            fit.many(self.mine, self.onto, [])

    def test_a_share_of_the_points_is_at_least_three_and_at_most_all(self) -> None:
        self.assertEqual([fit.kept(10, 0.8), fit.kept(10, 1.0), fit.kept(10, 0.05)], [8, 10, 3])
        for share in (0.0, -0.5, 1.01):
            with self.assertRaisesRegex(ValueError, "over nought and at most one"):
                fit.kept(10, share)
        with self.assertRaisesRegex(ValueError, "three or more points"):
            fit.Onto(np.zeros((2, 3)))

    def test_the_nearest_point_is_found_with_how_far_it_is(self) -> None:
        far, which = fit.Onto(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]])).nearest(np.array([[0.9, 0.0, 0.0], [0.0, 4.0, 3.0]]))
        np.testing.assert_allclose(far, [0.1, np.sqrt(10.0)])
        np.testing.assert_array_equal(which, [1, 2])


class EndingsTest(unittest.TestCase):
    @staticmethod
    def ended(at: float, near: float, settled: bool = True) -> fit.Fit:
        return fit.Fit(fit.Placing(np.eye(3), np.array([at, 0.0, 0.0])), near, np.zeros(3), 10, settled)

    def test_startings_that_end_together_are_counted_together_and_one_that_did_not_settle_is_left_out(self) -> None:
        fits = [self.ended(0.500, 1.2), self.ended(0.0, 1.1), self.ended(0.504, 1.0), self.ended(0.9, 0.1, settled=False), self.ended(0.009, 1.3), self.ended(0.495, 1.4)]
        ends = fit.endings(fits, np.zeros(3), same=0.01)
        self.assertEqual([(end.fit.near, end.count) for end in ends], [(1.0, 3), (1.1, 2)])
        self.assertEqual([(end.fit.near, end.count) for end in fit.endings(fits, np.zeros(3), same=0.002)], [(1.0, 1), (1.1, 1), (1.2, 1), (1.3, 1), (1.4, 1)])

    def test_of_two_as_close_the_one_started_first_comes_first_and_none_settled_gives_none(self) -> None:
        ends = fit.endings([self.ended(0.3, 1.0), self.ended(0.0, 1.0)], np.zeros(3))
        self.assertEqual([float(end.fit.placing.shift[0]) for end in ends], [0.3, 0.0])
        self.assertEqual(fit.endings([self.ended(0.0, 1.0, settled=False)], np.zeros(3)), [])


class InsideTest(unittest.TestCase):
    def test_a_closed_surface_winds_once_about_a_point_inside_it_and_not_at_all_about_one_outside(self) -> None:
        corners, faces = lump()
        within, without = np.array([[0.0, 0.0, 0.0], [0.3, 0.1, 0.05]]), np.array([[0.0, 0.0, 0.6], [3.0, 1.0, 0.0]])
        np.testing.assert_allclose(fit.winding(within, corners, faces), 1.0, atol=1e-9)
        np.testing.assert_allclose(fit.winding(without, corners, faces), 0.0, atol=1e-9)
        np.testing.assert_array_equal(fit.inside(np.vstack([within, without]), corners, faces), [True, True, False, False])
        np.testing.assert_allclose(fit.winding(within, corners, faces[:, ::-1]), -1.0, atol=1e-9)
        # Taken a few at a time or all at once, the same.
        np.testing.assert_allclose(fit.winding(np.vstack([within, without]), corners, faces, at_once=1), [1.0, 1.0, 0.0, 0.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
