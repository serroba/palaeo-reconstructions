"""A foot's way through the air, and the search for how far out it has to go, on paths and answers written out by hand."""

from __future__ import annotations

import sys
import unittest
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import swing

HIP = 2.0


def walked(rows: Sequence[tuple[float, float, float, bool]]) -> tuple[np.ndarray, np.ndarray]:
    """A foot's places ahead, up and to the right, and when it is down."""
    return np.array([row[:3] for row in rows]), np.array([row[3] for row in rows])


# Down for three moments a little unlike, then up over four, landing 2 m ahead and 0.4 m farther right, and down again.
WAY = [(0.0, 0.1, 0.5, True), (0.0, 0.3, 0.5, True), (0.0, 0.1, 0.5, True), (0.5, 0.3, 0.8, False), (1.0, 0.7, 0.9, False), (1.5, 0.5, 0.7, False), (2.0, 0.1, 0.9, True), (2.0, 0.1, 0.9, True)]


class Swings(unittest.TestCase):
    def test_one_swing_is_told_from_its_straight_way_and_from_the_ground(self) -> None:
        (one,) = swing.swings(*walked(WAY), HIP, 1.0)
        self.assertEqual((one.first, one.last, one.whole), (2, 6, True))
        np.testing.assert_allclose(one.ahead, [0.0, 0.25, 0.5, 0.75, 1.0])
        # The straight way is at 0.5, 0.6, 0.7, 0.8 and 0.9 to the right.
        np.testing.assert_allclose(one.out, np.array([0.0, 0.2, 0.2, -0.1, 0.0]) / HIP, atol=1e-12)
        np.testing.assert_allclose(one.up, np.array([0.0, 0.2, 0.6, 0.4, 0.0]) / HIP, atol=1e-12)
        self.assertAlmostEqual(one.aside, 0.1)
        self.assertAlmostEqual(one.lift, 0.3)

    def test_a_left_foots_out_is_the_other_way(self) -> None:
        foot, down = walked(WAY)
        (one,), (other,) = swing.swings(foot, down, HIP, 1.0), swing.swings(foot * [1.0, 1.0, -1.0], down, HIP, -1.0)
        np.testing.assert_allclose(other.out, one.out, atol=1e-12)
        np.testing.assert_allclose(other.up, one.up)

    def test_the_farthest_may_be_inward(self) -> None:
        foot, down = walked(WAY)
        foot[5, 2] = 0.2
        self.assertAlmostEqual(swing.swings(foot, down, HIP, 1.0)[0].aside, -0.3)

    def test_the_ground_is_the_middle_of_where_the_foot_is_down(self) -> None:
        foot, down = walked(WAY)
        # One moment down is far too high, and another too low: neither moves the ground.
        foot[1, 1], foot[7, 1] = 5.0, -5.0
        self.assertAlmostEqual(swing.swings(foot, down, HIP, 1.0)[0].lift, 0.3)

    def test_a_foot_that_is_already_rising_when_it_leaves_is_still_told_from_the_ground(self) -> None:
        foot, down = walked(WAY)
        plain = swing.swings(foot, down, HIP, 1.0)[0]
        foot[plain.first, 1] += 0.1
        np.testing.assert_allclose(swing.swings(foot, down, HIP, 1.0)[0].up[1:], plain.up[1:], atol=1e-12)

    def test_a_swing_cut_short_is_told_as_such_at_either_end(self) -> None:
        foot, down = walked(WAY)
        begun = swing.swings(foot[3:], down[3:], HIP, 1.0)
        self.assertEqual([(one.first, one.last, one.whole) for one in begun], [(0, 3, False)])
        np.testing.assert_allclose(begun[0].out[[0, -1]], 0.0, atol=1e-12)
        ended = swing.swings(foot[:6], down[:6], HIP, 1.0)
        self.assertEqual([(one.first, one.last, one.whole) for one in ended], [(2, 5, False)])
        both = swing.swings(np.vstack([foot[3:], foot[1:6] + [2.0, 0.0, 0.0]]), np.concatenate([down[3:], down[1:6]]), HIP, 1.0)
        self.assertEqual([(one.first, one.last, one.whole) for one in both], [(0, 3, False), (6, 9, False)])

    def test_a_foot_always_down_never_swings_and_one_never_down_is_refused(self) -> None:
        foot, down = walked(WAY)
        self.assertEqual(swing.swings(foot, np.ones_like(down), HIP, 1.0), [])
        with self.assertRaisesRegex(ValueError, "never down"):
            swing.swings(foot, np.zeros_like(down), HIP, 1.0)


class Searched(unittest.TestCase):
    def test_a_distance_is_clear_only_if_all_beyond_it_are(self) -> None:
        self.assertEqual(swing.clear_from({0.0: 5, 0.1: 2, 0.2: 0, 0.3: 0}), 0.2)
        self.assertEqual(swing.clear_from({0.3: 0, 0.0: 5, 0.2: 1, 0.1: 0}), 0.3)
        self.assertEqual(swing.clear_from({0.0: 0, 0.1: 0}), 0.0)
        self.assertIsNone(swing.clear_from({0.0: 0, 0.1: 1}))
        self.assertIsNone(swing.clear_from({0.0: 0, 0.1: None}))
        self.assertIsNone(swing.clear_from({}))

    def test_what_is_still_to_be_asked(self) -> None:
        self.assertEqual(swing.between({0.0: 5, 0.1: 2, 0.2: 0, 0.3: 0}, 0.025), [0.125, 0.15, 0.175])
        self.assertEqual(swing.between({0.0: 5, 0.4: 0}, 0.1), [0.1, 0.2, 0.3])
        self.assertEqual(swing.between({0.0: 0, 0.1: 0}, 0.02), [])
        self.assertEqual(swing.between({0.0: 0, 0.1: 1}, 0.02), [])

    def test_the_least_is_found_for_each_lift_in_two_rounds(self) -> None:
        # The feet clear from 0.33 out at the low lift and from 0.08 at the high, and never at the third, whose leg does not reach past 0.2.
        needs, rounds = {0.1: 0.33, 0.2: 0.08, 0.3: 9.0}, []

        def ask(ways: Sequence[tuple[float, float]]) -> list[int | None]:
            rounds.append(list(ways))
            return [None if lift == 0.3 and far > 0.2 else max(0, round(100 * (needs[lift] - far))) for lift, far in ways]

        met, least = swing.least_out(ask, (0.1, 0.2, 0.3), (0.0, 0.2, 0.4), 0.05)
        self.assertEqual(least, {0.1: 0.35, 0.2: 0.1, 0.3: None})
        self.assertEqual(rounds, [[(lift, far) for lift in (0.1, 0.2, 0.3) for far in (0.0, 0.2, 0.4)], [(0.1, 0.25), (0.1, 0.3), (0.1, 0.35), (0.2, 0.05), (0.2, 0.1), (0.2, 0.15)]])
        self.assertEqual(met[0.1], {0.0: 33, 0.2: 13, 0.4: 0, 0.25: 8, 0.3: 3, 0.35: 0})
        self.assertEqual(met[0.3], {0.0: 900, 0.2: 880, 0.4: None})


if __name__ == "__main__":
    unittest.main()
