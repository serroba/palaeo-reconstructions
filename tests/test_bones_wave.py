"""One even wave to the stride, a row of joints bent by it, and a row of trailers, by hand and by what is known of them."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import wave
from bones.wave import Wave

SHARE = np.linspace(0.0, 0.8, 33)


class Waves(unittest.TestCase):
    def test_at(self) -> None:
        one = Wave(8.0, 0.25)
        np.testing.assert_allclose(one.at(np.array([0.25, 0.5, 0.75, 1.0, 1.25])), [8.0, 0.0, -8.0, 0.0, 8.0], atol=1e-12)
        self.assertAlmostEqual(float(one.at(0.25 + 1.0 / 6.0)), 4.0)

    def test_later(self) -> None:
        one = Wave(8.0, 0.7)
        self.assertEqual(one.later(0.5), Wave(8.0, (0.7 + 0.5) % 1.0))
        self.assertEqual(one.later(0.5, 3.0).size, 3.0)
        self.assertAlmostEqual(one.later(0.2).peak, 0.9)
        self.assertAlmostEqual(one.later(0.4).peak, 0.1)
        np.testing.assert_allclose(one.later(0.5).at(SHARE), -one.at(SHARE), atol=1e-12)

    def test_the_parts_add_up_to_it(self) -> None:
        for one in (Wave(8.0, 0.1), Wave(3.0, 0.6), Wave(2.0, 0.99)):
            back = wave.wave(one.parts)
            self.assertAlmostEqual(back.size, one.size)
            self.assertAlmostEqual(back.peak, one.peak)
            turn = 2.0 * np.pi * SHARE
            np.testing.assert_allclose(one.parts @ [np.cos(turn), np.sin(turn)], one.at(SHARE), atol=1e-12)

    def test_the_middle_one_is_taken_part_by_part(self) -> None:
        got = wave.middle([wave.wave(np.array(one)) for one in ([1.0, 9.0], [2.0, 4.0], [30.0, 5.0])])
        np.testing.assert_allclose(got.parts, [2.0, 5.0])

    def test_fitted(self) -> None:
        for one in (Wave(8.0, 0.53), Wave(12.0, 0.02)):
            got, about = wave.fitted(SHARE, one.at(SHARE) + 3.0)
            self.assertAlmostEqual(got.size, one.size)
            self.assertAlmostEqual(got.peak, one.peak)
            self.assertAlmostEqual(about, 3.0)

    def test_too_little_of_a_stride_is_refused(self) -> None:
        wave.fitted(np.linspace(0.1, 0.61, 9), np.arange(9.0))
        with self.assertRaisesRegex(ValueError, "less than half a stride"):
            wave.fitted(np.linspace(0.1, 0.59, 9), np.arange(9.0))

    def test_missed(self) -> None:
        one = Wave(8.0, 0.5)
        self.assertAlmostEqual(wave.missed(SHARE, one.at(SHARE) - 4.0, one), 0.0)
        whole = np.arange(40) / 40
        self.assertAlmostEqual(wave.missed(whole, one.at(whole) + 9.0, None), 8.0 / math.sqrt(2.0))

    def test_opposite(self) -> None:
        turn, whole = 2.0 * np.pi, np.linspace(0.0, 1.0, 81)
        apart, off = wave.opposite(whole, 6.0 * np.cos(turn * whole) + 5.0)
        self.assertAlmostEqual(apart, math.sqrt(np.mean((6.0 * np.cos(turn * whole[:41])) ** 2)))
        self.assertAlmostEqual(off, 0.0)
        # Two swings to the stride are the same half a stride later.
        apart, off = wave.opposite(whole, 6.0 * np.cos(2.0 * turn * whole))
        self.assertAlmostEqual(apart, 0.0)
        self.assertAlmostEqual(off, float(np.std(6.0 * np.cos(2.0 * turn * whole[:41]))))
        with self.assertRaisesRegex(ValueError, "seen twice"):
            wave.opposite(np.linspace(0.0, 0.5, 9), np.zeros(9))


class Rows(unittest.TestCase):
    def test_a_turn_is_to_the_right_and_keeps_its_place(self) -> None:
        at = np.array([2.0, 5.0, 1.0])
        got = wave.about(at, 90.0)
        np.testing.assert_allclose(got[:3, :3] @ at + got[:3, 3], at, atol=1e-12)
        # What was ahead of the place is to the right of it, and what was to its right is behind.
        np.testing.assert_allclose(got @ [5.0, 7.0, 1.0, 1.0], [2.0, 7.0, 4.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(got @ [2.0, 5.0, 2.0, 1.0], [1.0, 5.0, 1.0, 1.0], atol=1e-12)

    def test_bent_by_hand(self) -> None:
        joints = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        first, second, third = wave.bent(joints, [90.0, 0.0, -90.0])
        np.testing.assert_allclose(first @ [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(second, first)
        # The third is turned back, so it goes on ahead from the end of the second.
        np.testing.assert_allclose(third @ [3.0, 0.0, 0.0, 1.0], [1.0, 0.0, 2.0, 1.0], atol=1e-12)

    def test_every_piece_meets_the_next(self) -> None:
        joints = np.column_stack([np.arange(5.0) * 3.0, np.arange(5.0), np.array([0.0, 1.0, 0.5, 0.0, 2.0])])
        moved = wave.bent(joints, [20.0, -7.0, 3.0, 11.0, -40.0])
        for n in range(1, 5):
            at = np.r_[joints[n], 1.0]
            np.testing.assert_allclose(moved[n] @ at, moved[n - 1] @ at, atol=1e-12)
            self.assertAlmostEqual(moved[n][1, 3], 0.0)
        heading = np.degrees(np.arctan2(moved[:, 2, 0], moved[:, 0, 0]))
        np.testing.assert_allclose(heading, np.cumsum([20.0, -7.0, 3.0, 11.0, -40.0]))

    def test_spread(self) -> None:
        np.testing.assert_allclose(wave.spread(8.0, -7.0, 5), [-3.0] * 5)

    def test_reached_is_where_the_bent_row_ends(self) -> None:
        steps = np.array([[2.0, 0.5], [3.0, 0.0], [1.0, -0.5], [4.0, 0.2]])
        ends = np.cumsum(steps, axis=0)
        joints = np.array([[0.0, 0.0, 0.0], *([one[0], 0.0, one[1]] for one in ends[:-1])])
        last = wave.bent(joints, [10.0, 4.0, 4.0, 4.0])[-1] @ [ends[-1][0], 0.0, ends[-1][1], 1.0]
        np.testing.assert_allclose(wave.reached(steps, 10.0, 4.0), last[[0, 2]], atol=1e-12)

    def test_back_to_line(self) -> None:
        for way in (1.0, -1.0):
            steps = np.array([[way * 2.0, 0.3], *([way * 3.0, 0.0] for _ in range(8)), [way * 1.0, 0.1]])
            for first in (9.0, -9.0, 25.0):
                each = wave.back_to_line(steps, first)
                self.assertAlmostEqual(wave.reached(steps, first, each)[1], 0.4, places=8)
                self.assertLess(each * first, 0.0)
        self.assertEqual(wave.back_to_line(steps, 0.0), 0.0)

    def test_back_to_line_by_hand(self) -> None:
        # Of two pieces as long, the second must point as far the other way.
        self.assertAlmostEqual(wave.back_to_line(np.array([[-2.0, 0.0], [-2.0, 0.0]]), 8.0), -16.0)


class Tows(unittest.TestCase):
    STRIDE = 10.0

    def lead(self, size: float, back: float = 0.0) -> Any:
        return lambda share: np.column_stack([self.STRIDE * share - back, size * np.sin(2.0 * np.pi * share)])

    def test_a_straight_tow_stays_straight(self) -> None:
        got = wave.towed(self.lead(0.0, 1.0), self.STRIDE, [2.0, 3.0], 8)
        self.assertEqual(got.shape, (8, 3, 2))
        np.testing.assert_allclose(got[:, :, 1], 0.0, atol=1e-12)
        np.testing.assert_allclose(got[:, :, 0], self.STRIDE * np.arange(8)[:, None] / 8 - [1.0, 3.0, 6.0], atol=1e-9)

    def test_a_little_swing_dies_down_as_it_is_known_to(self) -> None:
        # Of a small wave a trailer keeps one part in the root of one and the square of its length in strides' turns, and is so much later.
        long, size = [2.0, 1.0, 3.0], 1e-3
        got = wave.towed(self.lead(size), self.STRIDE, long, 48)[:, :, 1] / size
        share = np.arange(48) / 48
        keep, late = 1.0, 0.0
        for n, reach in enumerate(long, 1):
            by = 2.0 * np.pi * reach / self.STRIDE
            keep, late = keep / math.hypot(1.0, by), late + math.atan(by)
            # A trailer's place is its front end's a while before, by its own length along the way.
            np.testing.assert_allclose(got[:, n], keep * np.sin(2.0 * np.pi * share - late), atol=4e-3)

    def test_the_lengths_are_kept_and_one_stride_is_like_the_next(self) -> None:
        long = [2.0, 1.0, 3.0]
        got = wave.towed(self.lead(2.0), self.STRIDE, long, 24)
        np.testing.assert_allclose(np.linalg.norm(np.diff(got, axis=1), axis=2), np.tile(long, (24, 1)), atol=1e-9)
        # A left step is a right one in a mirror.
        np.testing.assert_allclose(got[12:, :, 1], -got[:12, :, 1], atol=1e-4)
        np.testing.assert_allclose(got[12:, :, 0] - got[:12, :, 0], 0.5 * self.STRIDE, atol=1e-4)

    def test_what_is_led_must_go_a_stride_ahead(self) -> None:
        with self.assertRaisesRegex(ValueError, "a stride ahead"):
            wave.towed(self.lead(1.0), 1.01 * self.STRIDE, [1.0], 8)

    def test_a_tail_that_never_settles_is_refused(self) -> None:
        with patch.object(wave, "MOST", 2), self.assertRaisesRegex(ValueError, "does not settle"):
            wave.towed(self.lead(1.0), self.STRIDE, [9.0, 9.0], 8)

    def test_headings(self) -> None:
        ends = np.array([[[0.0, 0.0], [-1.0, -1.0], [-2.0, -1.0], [-2.0, 0.0]]])
        np.testing.assert_allclose(wave.headings(ends), [[45.0, 0.0, -90.0]])


if __name__ == "__main__":
    unittest.main()
