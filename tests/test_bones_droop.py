"""A row of weighted lengths let down to the ground and trailed along, by hand and by what is known of beams."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import droop
from bones.droop import Row
from bones.simm import Array
from bones.wave import Wave


def even(many: int, long: float, high: float, hard: float = 1.0, weight: float = 1.0) -> Row:
    """A straight even row whose underside is its own line, as a beam would be cut into lengths: a joint's spring gives over half of each length beside it."""
    each = long / many
    joints = np.column_stack([-each * np.arange(many + 1), np.full(many + 1, high)])
    along = np.arange(many)
    under = np.vstack([np.column_stack([joints[:-1, 0] - part * each, np.full(many, high)]) for part in (0.0, 0.5, 1.0)])
    return Row(joints, np.full(many, weight / many), 0.5 * (joints[1:] + joints[:-1]), under, np.tile(along, 3), hard / np.r_[0.5 * each, np.full(many - 1, each)])


def rough() -> Row:
    """An uneven row of four."""
    joints = np.array([[-10.0, 60.0], [-40.0, 58.0], [-75.0, 61.0], [-100.0, 60.0], [-130.0, 62.0]])
    under = np.array([[-15.0, 40.0], [-38.0, 42.0], [-50.0, 45.0], [-74.0, 48.0], [-80.0, 50.0], [-99.0, 53.0], [-110.0, 55.0], [-130.0, 60.0]])
    return Row(joints, np.array([0.1, 0.07, 0.04, 0.02]), np.array([[-24.0, 59.0], [-55.0, 60.0], [-87.0, 60.0], [-112.0, 61.0]]), under, np.repeat(np.arange(4), 2), np.array([2.0, 1.0, 0.7, 0.3]))


class Posed(unittest.TestCase):
    def test_a_row_left_straight_stays(self) -> None:
        row = rough()
        at = droop.posed(row, np.zeros(4))
        for got, want in ((at.joints, row.joints), (at.middle, row.middle), (at.under, row.under)):
            np.testing.assert_allclose(got, want, atol=1e-12)

    def test_what_points_back_is_turned_down(self) -> None:
        np.testing.assert_allclose(droop.tipped(np.array([[-2.0, 0.0], [-2.0, 1.0]]), np.full(2, 0.5 * np.pi)), [[0.0, -2.0], [-1.0, -2.0]], atol=1e-12)

    def test_each_length_turns_about_where_the_one_ahead_ends(self) -> None:
        at = droop.posed(rough(), np.array([0.5 * np.pi, 0.0, 0.0, 0.0]))
        # The first length is 30 back and 2 down; turned a quarter, that is 2 ahead and 30 down.
        np.testing.assert_allclose(at.joints[1], [-8.0, 30.0], atol=1e-12)
        np.testing.assert_allclose(at.joints[2], [-43.0, 33.0], atol=1e-12)
        np.testing.assert_allclose(at.under[2], [-18.0, 17.0], atol=1e-12)
        np.testing.assert_allclose(at.middle[0], [-9.0, 46.0], atol=1e-12)

    def test_how_fast_places_go(self) -> None:
        row, turns, small = rough(), np.array([0.3, -0.2, 0.5, 0.1]), 1e-6
        at = droop.posed(row, turns)
        for way, along in ((0, 1), (1, 0)):
            got = droop.rising(at.joints, at.under, row.whose, along)
            for n in range(4):
                more = turns + small * (np.arange(4) == n)
                np.testing.assert_allclose(got[:, n], (droop.posed(row, more).under[:, way] - at.under[:, way]) / small, atol=1e-3)

    def test_higher(self) -> None:
        row = rough().higher(7.0)
        for got, was in ((row.joints, rough().joints), (row.middle, rough().middle), (row.under, rough().under)):
            np.testing.assert_allclose(got - was, np.tile([0.0, 7.0], (len(was), 1)), atol=1e-12)
        self.assertEqual(list(rough().joints[0]), [-10.0, 60.0])


class LetDown(unittest.TestCase):
    def test_a_beam_sags_as_beams_do(self) -> None:
        """An even beam held at one end droops at its tip by its weight times its length cubed over eight times its stiffness."""
        rest = droop.let_down(even(40, 100.0, 50.0), 1e6)
        self.assertAlmostEqual(50.0 - rest.at.joints[-1, 1], 100.0**3 / 8e6, delta=1e-3)
        self.assertEqual(rest.load, 0.0)
        self.assertTrue(np.isnan(rest.centre))
        self.assertTrue((np.diff(rest.turns) > 0.0).all())

    def test_a_propped_beam_bears_three_eighths(self) -> None:
        """A beam whose tip just rests where a straight one's would puts three eighths of its weight there."""
        row = even(40, 100.0, 0.0)
        # Only its far end can touch.
        row = Row(row.joints, row.weight, row.middle, row.joints[-1:], np.array([39]), row.stiff)
        rest = droop.let_down(row, 1e6)
        self.assertAlmostEqual(rest.load, 0.375, delta=1e-3)
        self.assertAlmostEqual(rest.centre, 100.0, delta=0.1)
        np.testing.assert_allclose(rest.at.under[0, 1], 0.0, atol=1e-6)

    def test_a_length_that_nothing_holds_rests_as_a_ladder(self) -> None:
        row = Row(np.array([[0.0, 30.0], [-50.0, 30.0]]), np.array([0.2]), np.array([[-20.0, 30.0]]), np.array([[-50.0, 30.0]]), np.array([0]), np.array([1.0]))
        rest = droop.let_down(row, 1e-6)
        # Thirty down and forty back; the weight acts two fifths of the way.
        np.testing.assert_allclose(rest.at.joints[1], [-40.0, 0.0], atol=1e-4)
        self.assertAlmostEqual(rest.load, 0.2 * 0.4, places=5)
        self.assertAlmostEqual(rest.centre, 40.0, places=3)

    def test_what_is_not_on_the_ground_hangs_from_the_hips(self) -> None:
        """Lifting what the row hangs from by a little costs what hangs from it, and the ground has the rest."""

        def cost(high: float) -> float:
            row = rough().higher(high)
            rest = droop.let_down(row, 3.0)
            return float(0.5 * (3.0 * row.stiff) @ rest.bends**2 + row.weight @ rest.at.middle[:, 1])

        rest = droop.let_down(rough(), 3.0)
        self.assertGreater(rest.load, 0.02)
        self.assertAlmostEqual(rest.load, rough().weight.sum() - (cost(0.01) - cost(-0.01)) / 0.02, places=5)

    def test_it_balances_about_the_first_joint(self) -> None:
        row = rough()
        rest = droop.let_down(row, 3.0, 0.4)
        about = row.weight @ (row.joints[0, 0] - rest.at.middle[:, 0])
        self.assertAlmostEqual(float(about), float(3.0 * row.stiff[0] * rest.bends[0] + rest.load * rest.centre + rest.drag * 60.0), places=4)
        touching = row.joints[0, 0] - rest.at.under[rest.at.under[:, 1] < 1e-3, 0]
        self.assertTrue(touching.min() - 1e-3 <= rest.centre <= touching.max() + 1e-3)

    def test_nothing_is_under_the_ground(self) -> None:
        for stiff in (2.0, 3.0, 5.0, 80.0):
            self.assertGreater(droop.let_down(rough(), stiff).at.under[:, 1].min(), -1e-4)

    def test_a_stiffer_one_touches_later_and_bears_less(self) -> None:
        soft, hard = (droop.let_down(even(12, 500.0, 80.0, weight=0.25), stiff) for stiff in (2000.0, 5000.0))
        self.assertLess(droop.touches(soft.at, 5.0), droop.touches(hard.at, 5.0))
        self.assertGreater(soft.load, hard.load)
        self.assertGreater(soft.bends.max(), hard.bends.max())

    def test_the_ground_pulls_back(self) -> None:
        free, rubbed = (droop.let_down(rough(), 3.0, by) for by in (0.0, 0.8))
        self.assertEqual(free.drag, 0.0)
        self.assertAlmostEqual(rubbed.drag, 0.8 * rubbed.load, places=6)
        self.assertGreater(rubbed.drag, 0.0)
        # A row that is pulled back is pulled straighter, so more of it hangs from the hips.
        self.assertLess(rubbed.load, free.load)

    def test_a_row_whose_first_length_is_on_the_ground_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "the first length"):
            droop.let_down(rough().higher(-39.0), 0.01)

    def test_one_that_is_given_no_time_to_rest_is_refused(self) -> None:
        with patch.object(droop, "ROUNDS", 1), self.assertRaisesRegex(ValueError, "does not come to rest"):
            droop.let_down(rough(), 3.0)

    def test_a_row_in_the_ground_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "already"):
            droop.let_down(rough().higher(-41.0), 20.0)

    def test_bends(self) -> None:
        rest = droop.Rest(np.array([0.1, 0.3, 0.2]), droop.posed(even(3, 30.0, 9.0), np.zeros(3)), 0.0, 0.0, 0.0)
        np.testing.assert_allclose(rest.bends, [0.1, 0.2, -0.1])


class Asked(unittest.TestCase):
    AT = droop.Posed(np.array([[-10.0, 60.0], [-110.0, 0.0]]), np.zeros((1, 2)), np.array([[-10.0, 50.0], [-50.0, 30.0], [-90.0, 10.0], [-100.0, 0.0]]))

    def test_where_it_first_comes_near(self) -> None:
        self.assertAlmostEqual(droop.touches(self.AT, 20.0), 60.0)
        self.assertAlmostEqual(droop.touches(self.AT, 0.0), 90.0)
        self.assertAlmostEqual(droop.touches(self.AT, 55.0), 0.0)
        self.assertTrue(np.isnan(droop.touches(droop.Posed(self.AT.joints, self.AT.middle, self.AT.under[:2]), 1.0)))

    def test_how_high_the_underside_is(self) -> None:
        np.testing.assert_allclose(droop.outline(self.AT, np.array([0.0, 20.0, 60.0, 85.0])), [50.0, 40.0, 20.0, 5.0])
        mixed = droop.Posed(self.AT.joints, self.AT.middle, self.AT.under[[2, 0, 3, 1]])
        np.testing.assert_allclose(droop.outline(mixed, np.array([20.0, 85.0])), [40.0, 5.0])


STRIDE, HIPS, LONG = 200.0, Wave(8.0, 0.5), [40.0, 30.0, 50.0, 30.0, 20.0]


def root(share: Array) -> Array:
    return np.column_stack([STRIDE * np.asarray(share), np.zeros(len(share))])


class Trailed(unittest.TestCase):
    def test_the_part_held_up_bends_evenly(self) -> None:
        got = droop.eased(np.array([8.0, -4.0]), np.array([0.0, 4.0]), 3)
        np.testing.assert_allclose(got, [[6.0, 4.0, 2.0], [-2.0, 0.0, 2.0]])

    def test_back_along(self) -> None:
        got = droop.back_along(np.array([5.0, 1.0]), np.array([0.0, 90.0]), [3.0, 2.0])
        np.testing.assert_allclose(got, [[5.0, 1.0], [2.0, 1.0], [2.0, -1.0]], atol=1e-12)
        many = droop.back_along(np.zeros((4, 2)), np.zeros((4, 2)), [3.0, 2.0])
        self.assertEqual(many.shape, (4, 3, 2))

    def test_a_row_led_straight_lies_straight(self) -> None:
        np.testing.assert_allclose(droop.trailed(root, lambda share: 0.0 * np.asarray(share), LONG, 2, STRIDE, 8), 0.0, atol=1e-9)

    def test_what_trails_does_not_slip(self) -> None:
        many, held = 960, 2
        headings = droop.trailed(root, HIPS.at, LONG, held, STRIDE, many)
        ends = droop.back_along(root(np.arange(many) / many), headings, LONG)
        gone = np.roll(ends, -1, axis=0) - ends + np.where(np.arange(many)[:, None, None] == many - 1, [STRIDE, 0.0], 0.0)
        for n in range(held, len(LONG)):
            by = np.radians(headings[:, n])
            aside = gone[:, n + 1, 1] * np.cos(by) - gone[:, n + 1, 0] * np.sin(by)
            ahead = gone[:, n + 1, 0] * np.cos(by) + gone[:, n + 1, 1] * np.sin(by)
            self.assertLess(np.abs(aside).max(), 1e-3 * ahead.min())
        # What is held up does go aside.
        self.assertGreater(0.5 * np.ptp(ends[:, held, 1]), 1.0)

    def test_the_part_held_up_ends_where_the_trail_begins(self) -> None:
        headings = droop.trailed(root, HIPS.at, LONG, 2, STRIDE, 12)
        hips = HIPS.at(np.arange(12) / 12)
        turns = np.diff(np.column_stack([hips, headings[:, :3]]), axis=1)
        np.testing.assert_allclose(turns, np.tile(turns[:, :1], (1, 3)), atol=1e-9)

    def test_half_a_stride_later_it_is_in_a_mirror(self) -> None:
        headings = droop.trailed(root, HIPS.at, LONG, 3, STRIDE, 16)
        np.testing.assert_allclose(headings[8:], -headings[:8], atol=1e-3)
        self.assertGreater(np.abs(headings).max(), 1.0)

    def test_the_sway_dies_out_along_the_trail(self) -> None:
        headings = droop.trailed(root, HIPS.at, LONG, 2, STRIDE, 48)
        sway = np.ptp(droop.back_along(root(np.arange(48) / 48), headings, LONG)[:, :, 1], axis=0)
        self.assertTrue((np.diff(sway[2:]) < 0.0).all())

    def test_what_cannot_be_trailed(self) -> None:
        for held in (0, 5):
            with self.assertRaisesRegex(ValueError, "some on the ground"):
                droop.trailed(root, HIPS.at, LONG, held, STRIDE, 8)
        with self.assertRaisesRegex(ValueError, "a stride ahead"):
            droop.trailed(root, HIPS.at, LONG, 2, STRIDE + 1.0, 8)


class Placed(unittest.TestCase):
    JOINTS = np.array([[0.0, 50.0, 0.0], [-30.0, 52.0, 1.0], [-60.0, 50.0, 0.0], [-80.0, 50.0, 0.0]])

    def test_each_goes_where_the_one_ahead_ends(self) -> None:
        turns, headings, start = np.array([0.1, 0.4, 0.2]), np.array([10.0, -20.0, 5.0]), np.array([3.0, 50.0, 2.0])
        got = droop.placed(self.JOINTS, turns, headings, start)
        ends = [(by[:3, :3] @ self.JOINTS[n + end] + by[:3, 3]) for n, by in enumerate(got) for end in (0, 1)]
        np.testing.assert_allclose(ends[0], start, atol=1e-12)
        for behind, ahead in ((2, 1), (4, 3)):
            np.testing.assert_allclose(ends[behind], ends[ahead], atol=1e-12)
        for by in got:
            np.testing.assert_allclose(by[:3, :3] @ by[:3, :3].T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(by[:3, :3])), 1.0)

    def test_turned_down_it_is_as_from_the_side(self) -> None:
        flat, turns = self.JOINTS * [1.0, 1.0, 0.0], np.array([0.1, 0.4, 0.2])
        row = Row(flat[:, :2], np.ones(3), flat[:3, :2], flat[1:, :2], np.arange(3), np.ones(3))
        got = droop.placed(flat, turns, np.array([0.0, 0.0, 0.0]), flat[0])
        np.testing.assert_allclose([(by @ [*flat[n + 1], 1.0])[:2] for n, by in enumerate(got)], droop.posed(row, turns).under, atol=1e-12)
        aside = droop.placed(flat, turns, np.array([25.0, 10.0, -40.0]), flat[0])
        # Turning a length aside changes no height.
        np.testing.assert_allclose(aside[:, 1, 3] + (aside[:, 1, :3] * flat[1:]).sum(axis=1), droop.posed(row, turns).under[:, 1], atol=1e-12)

    def test_a_turn_aside_is_to_the_right_of_what_points_ahead(self) -> None:
        by = droop.placed(self.JOINTS[:2], np.zeros(1), np.array([90.0]), np.zeros(3))[0]
        np.testing.assert_allclose(by[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
