"""Skin carried from one hull to another, on made-up boxes and pipes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import coat, outlined


def box(low: Any, high: Any) -> Any:
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def pipe(long: float, wide: float, high: float, middle: tuple[float, float] = (0.0, 0.0), axis: int = 0) -> Any:
    """A pipe along an axis, as wide and as high as is asked, from nought on."""
    turn = 2.0 * np.pi * np.arange(144) / 144
    rows = [np.column_stack([np.full(144, x), middle[0] + wide * np.cos(turn), middle[1] + high * np.sin(turn)]) for x in (0.0, long)]
    return np.roll(np.concatenate(rows), axis, axis=1)


class Rooms(unittest.TestCase):
    def test_a_pipe(self) -> None:
        room = outlined.roomed(pipe(100.0, 10.0, 20.0, (3.0, -4.0)), 0, (1, 2))
        self.assertAlmostEqual(room.low, 0.0)
        self.assertAlmostEqual(room.long, 100.0)
        np.testing.assert_allclose(room.middle, np.tile([3.0, -4.0], (outlined.ALONG, 1)), atol=1e-6)
        middle, reach = room.read(np.array([0.5, 0.5, -3.0, 9.0]), np.array([0.0, np.pi / 2, np.pi, -np.pi / 2]))
        np.testing.assert_allclose(reach, [10.0, 20.0, 10.0, 20.0], rtol=2e-3)
        np.testing.assert_allclose(middle[3], [3.0, -4.0], atol=1e-6)
        # The mean square of how far an ellipse is from its middle, each way round alike, is the product of its half axes.
        self.assertAlmostEqual(room.wide, np.sqrt(200.0), delta=0.05)

    def test_the_middle_is_the_slices_own_and_not_its_corners(self) -> None:
        # A wedge, whose slice is a triangle with the middle a third of the way up.
        wedge = np.array([[x, y, z] for x in (0.0, 50.0) for y, z in ((0.0, 0.0), (12.0, 0.0), (0.0, 9.0), (0.0, 4.0), (0.0, 2.0))])
        room = outlined.roomed(wedge, 0, (1, 2))
        np.testing.assert_allclose(room.middle[20], [4.0, 3.0], atol=0.02)

    def test_between_slices_and_between_ways(self) -> None:
        # A wedge that is three times as large at its far end, so that it grows evenly along and is not alike all round.
        face = np.array([[0.0, 0.0], [12.0, 0.0], [0.0, 9.0]])
        wedge = np.concatenate([np.column_stack([np.full(3, x), size * face]) for x, size in ((0.0, 1.0), (50.0, 3.0))])
        room = outlined.roomed(wedge, 0, (1, 2))
        step = 2.0 * np.pi / outlined.ROUND
        for at in (0.5, 0.5 + 0.3 * (1.0 - 2.0 * outlined.END) / (outlined.ALONG - 1)):
            middle, reach = room.read(np.full(2, at), np.array([0.0, -0.5 * step]))
            np.testing.assert_allclose(middle[0], (1.0 + 2.0 * at) * np.array([4.0, 3.0]), rtol=2e-3)
            # Straight on it is a third of the way from the foot of the slope: where the long side is at the middle's height.
            self.assertAlmostEqual(reach[0], 4.0 * (1.0 + 2.0 * at), delta=0.03)
            own, _ = room.read(np.full(1, at), np.array([0.0]))
            sides = [room.read(np.full(1, at), np.array([way]))[1][0] for way in (-step, 0.0)]
            self.assertAlmostEqual(reach[1], 0.5 * (sides[0] + sides[1]), places=9)
            self.assertGreater(abs(sides[0] - sides[1]), 0.1)
            self.assertEqual(own.shape, (1, 2))

    def test_which_way_it_runs(self) -> None:
        points = pipe(100.0, 10.0, 10.0, axis=1)
        room = outlined.roomed(points, 1, (0, 2), -1.0)
        np.testing.assert_allclose(room.along(np.array([[0.0, 100.0, 0.0], [0.0, 75.0, 0.0], [0.0, 0.0, 0.0]])), [0.0, 0.25, 1.0])
        np.testing.assert_allclose(room.placed(np.array([0.25]), np.array([[1.0, 2.0]])), [[1.0, 75.0, 2.0]])

    def test_a_ring(self) -> None:
        ring = outlined.roomed(pipe(100.0, 10.0, 20.0), 0, (1, 2)).ring(0.5, 4)
        np.testing.assert_allclose(ring, [[50.0, 10.0, 0.0], [50.0, 0.0, 20.0], [50.0, -10.0, 0.0], [50.0, 0.0, -20.0]], atol=0.05)


class Carried(unittest.TestCase):
    one: Any
    other: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.one = outlined.roomed(pipe(100.0, 10.0, 10.0), 0, (1, 2))
        cls.other = outlined.roomed(pipe(300.0, 20.0, 40.0, (5.0, 6.0), 1), 1, (2, 0), -1.0)

    def test_to_itself(self) -> None:
        some = np.random.default_rng(1).uniform([-10.0, -15.0, -15.0], [110.0, 15.0, 15.0], (200, 3))
        np.testing.assert_allclose(outlined.carried(some, self.one, self.one), some, atol=1e-9)

    def test_to_another(self) -> None:
        # On the hull, halfway in, and 2 mm outside it, a quarter of the way along. The other runs down its axis, and is four times as thick by its room: twice by four.
        some = np.array([[25.0, 10.0, 0.0], [25.0, 0.0, 10.0], [25.0, 5.0, 0.0], [25.0, 12.0, 0.0], [25.0, 0.0, -12.0]])
        thick = np.sqrt(800.0) / 10.0
        there = outlined.carried(some, self.one, self.other)
        # The pipe was rolled so that its first across is the third axis and its second the first.
        np.testing.assert_allclose(there, [[6.0, 225.0, 25.0], [46.0, 225.0, 5.0], [6.0, 225.0, 15.0], [6.0, 225.0, 25.0 + 2.0 * thick], [-34.0 - 2.0 * thick, 225.0, 5.0]], atol=0.12)

    def test_how_thick_can_be_told(self) -> None:
        there = outlined.carried(np.array([[50.0, 13.0, 0.0]]), self.one, self.other, 1.0)
        np.testing.assert_allclose(there, [[6.0, 150.0, 28.0]], atol=0.06)

    def test_past_the_end_it_goes_on(self) -> None:
        there = outlined.carried(np.array([[-10.0, 10.0, 0.0], [110.0, 0.0, 0.0]]), self.one, self.other)
        np.testing.assert_allclose(there, [[6.0, 330.0, 25.0], [6.0, -30.0, 5.0]], atol=0.06)


class Made(unittest.TestCase):
    def test_widened(self) -> None:
        points = box((0.0, -4.0, 1.0), (50.0, 4.0, 7.0))
        wide = outlined.widened(points, outlined.roomed(points, 0, (1, 2)), 2.25)
        np.testing.assert_allclose([wide.min(axis=0), wide.max(axis=0)], [[0.0, -6.0, -0.5], [50.0, 6.0, 8.5]], atol=1e-6)

    def test_grown(self) -> None:
        points = np.concatenate([box((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)), [[5.0, 5.0, 5.0]]])
        corner, faces = outlined.grown(points, 0.0)
        self.assertEqual(len(corner), 8)
        self.assertAlmostEqual(coat.volume(corner, faces), 6000.0)
        corner, faces = outlined.grown(points, 2.0)
        # A box, a slab on each side, a quarter of a rod along each edge, and a ball at its corners. The ball is made of flat faces and holds a little less.
        whole = 6000.0 + 2.0 * 2200.0 + np.pi * 4.0 * 60.0 + 4.0 / 3.0 * np.pi * 8.0
        self.assertLess(coat.volume(corner, faces), whole)
        self.assertGreater(coat.volume(corner, faces), 0.985 * whole)


if __name__ == "__main__":
    unittest.main()
