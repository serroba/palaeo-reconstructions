"""A body's sides drawn in where a limb passes, on squares and boxes whose answers can be written out by hand. No file is read."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import hollow

NONE = -np.inf
# Eleven squares ahead by six up, a tenth of a metre each, the first one's middle a metre behind and half a metre under.
GRID = hollow.Grid(-1.0, -0.5, 0.1, (11, 6))


def sheet(ahead: tuple[float, float], up: tuple[float, float], out: float, slope: float = 0.0) -> np.ndarray:
    """Two triangles that make an upright sheet beside the body, so far out where it is lowest and farther by the slope above that."""
    corners = np.array([[x, y, out + slope * (y - up[0])] for x, y in ((ahead[0], up[0]), (ahead[1], up[0]), (ahead[1], up[1]), (ahead[0], up[1]))])
    return corners[np.array([[0, 1, 2], [0, 2, 3]])]


class Seen(unittest.TestCase):
    def test_a_point_is_counted_in_squares_from_the_middle_of_the_first(self) -> None:
        row, column = GRID.places(np.array([[-1.0, -0.5, 9.0], [-0.75, 0.0, 9.0]]))
        np.testing.assert_allclose(row, [0.0, 2.5])
        np.testing.assert_allclose(column, [0.0, 5.0])

    def test_a_sheet_is_told_in_every_square_it_covers_and_in_no_other(self) -> None:
        found = hollow.over(GRID, sheet((-0.84, -0.16), (-0.34, 0.04), 0.3))
        there = np.zeros(GRID.shape, dtype=bool)
        there[2:9, 2:6] = True
        np.testing.assert_array_equal(np.isfinite(found), there)
        np.testing.assert_allclose(found[there], 0.3)

    def test_the_farthest_out_counts_whichever_comes_first(self) -> None:
        near, far = sheet((-1.0, 0.0), (-0.5, 0.0), 0.2), sheet((-0.6, -0.4), (-0.3, -0.1), 0.5)
        for both in (np.vstack([near, far]), np.vstack([far, near])):
            found = hollow.over(GRID, both)
            self.assertAlmostEqual(found[5, 3], 0.5)
            self.assertAlmostEqual(found[1, 3], 0.2)
        # Of a sheet that leans out, the most each square has of it: no less than at its middle, and no more than at its upper side.
        found = hollow.over(GRID, sheet((-1.0, 0.0), (-0.5, 0.0), 0.2, slope=1.0))[5]
        middle = 0.2 + np.arange(6) * 0.1
        self.assertTrue((found >= middle - 0.07).all() and (found <= middle + 0.05 + 1e-9).all())

    def test_a_triangle_is_told_out_to_its_corners_and_along_its_longest_side(self) -> None:
        # One triangle, its upper corner the farthest out: that corner's own square has it, and so have all along the side to it.
        found = hollow.over(GRID, np.array([[[-1.0, -0.5, 0.1], [0.0, -0.5, 0.2], [0.0, 0.0, 0.5]]]))
        self.assertAlmostEqual(found[10, 5], 0.5)
        self.assertAlmostEqual(found[0, 0], 0.1, delta=0.05)
        self.assertTrue(np.isfinite(found[10]).all())
        # A strip a metre long and two centimetres high is in every square along it.
        found = hollow.over(GRID, sheet((-1.0, 0.0), (-0.21, -0.19), 0.3))
        np.testing.assert_allclose(found[:, 3], 0.3)
        self.assertEqual(np.isfinite(found).sum(), 11)

    def test_what_is_off_the_grid_is_left_out(self) -> None:
        self.assertTrue((hollow.over(GRID, sheet((0.2, 0.9), (-0.5, 0.0), 0.3)) == NONE).all())
        self.assertTrue((hollow.over(GRID, sheet((-1.0, 0.0), (-1.4, -0.7), 0.3)) == NONE).all())
        self.assertTrue((hollow.over(GRID, np.empty((0, 3, 3))) == NONE).all())

    def test_how_far_a_point_is_past_a_limbs_inner_side(self) -> None:
        # A limb from 0.3 to 0.6 m out, beside the hind half of the body. Its inner side counts.
        limb = np.vstack([sheet((-1.0, -0.5), (-0.5, 0.0), 0.3), sheet((-1.0, -0.5), (-0.5, 0.0), 0.6)])
        points = np.array([[-0.8, -0.2, 0.45], [-0.8, -0.2, 0.1], [-0.1, -0.2, 0.45], [-3.0, -0.2, 0.45], [0.4, -0.2, 0.45], [-0.8, 0.4, 0.45], [-0.8, -0.9, 0.45]])
        np.testing.assert_allclose(hollow.past(GRID, points, limb), [0.15, -0.2, *[NONE] * 5])


class Given(unittest.TestCase):
    def test_the_highest_of_the_points_in_a_square(self) -> None:
        points = np.array([[-0.5, 0.0, 0.0], [-0.52, 0.03, 0.0], [-0.9, -0.3, 0.0], [0.7, 0.0, 0.0], [-0.5, 0.9, 0.0], [-1.4, 0.0, 0.0], [-0.5, -0.8, 0.0]])
        for first, second in ((0.1, 0.3), (0.3, 0.1)):
            found = hollow.highest(GRID, points, np.array([first, second, -0.2, 5.0, 5.0, 5.0, 5.0]))
            self.assertAlmostEqual(found[5, 5], 0.3)
            self.assertAlmostEqual(found.sum(), 0.3)
            self.assertEqual(found[1, 2], 0.0)

    def test_a_hollow_is_what_is_needed_where_it_is_and_runs_out_as_a_round_top(self) -> None:
        need = np.zeros(GRID.shape)
        need[5, 2] = 0.08
        found = hollow.spread(GRID, need, 0.35)
        self.assertAlmostEqual(found[5, 2], 0.08)
        for row, column in ((6, 2), (5, 0), (3, 1), (8, 2)):
            away = math.hypot(row - 5, column - 2) * 0.1
            self.assertAlmostEqual(found[row, column], 0.08 * math.cos(math.pi / 2 * away / 0.35) ** 2)
            self.assertAlmostEqual(found[row, column], found[10 - row, column])
        self.assertEqual((found[9, 2], found[1, 2], found[0, 5]), (0.0, 0.0, 0.0))

    def test_of_two_places_the_one_that_needs_more_counts_and_they_are_not_added_up(self) -> None:
        need = np.zeros(GRID.shape)
        need[4, 2], need[6, 2] = 0.08, 0.02
        one = np.zeros(GRID.shape)
        one[4, 2] = 0.08
        found = hollow.spread(GRID, need, 0.45)
        np.testing.assert_allclose(found[:5], hollow.spread(GRID, one, 0.45)[:5])
        self.assertTrue((found >= need).all())
        self.assertAlmostEqual(found.max(), 0.08)

    def test_a_place_at_the_very_edge_is_given_what_it_needs(self) -> None:
        for row, column in ((0, 0), (10, 5), (0, 5), (10, 0)):
            need = np.zeros(GRID.shape)
            need[row, column] = 0.05
            found = hollow.spread(GRID, need, 0.25)
            self.assertAlmostEqual(found[row, column], 0.05)
            self.assertAlmostEqual(found[abs(row - 1), column], 0.05 * math.cos(math.pi / 2 * 0.4) ** 2)
        self.assertEqual(hollow.spread(GRID, np.zeros(GRID.shape), 0.25).max(), 0.0)

    def test_a_field_is_read_between_the_middles_of_the_squares(self) -> None:
        field = np.arange(11)[:, None] * 0.1 + np.arange(6)[None, :] * 0.01
        points = np.array([[-1.0, -0.5, 0.0], [-0.75, -0.25, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 0.0], [-5.0, -0.36, 0.0]])
        np.testing.assert_allclose(hollow.at(GRID, field, points), [0.0, 0.275, 1.05, 1.05, 0.014], atol=1e-12)

    def test_the_widest_near_a_square(self) -> None:
        half = np.full(GRID.shape, NONE)
        half[5, 2], half[6, 3] = 0.4, 0.7
        found = hollow.widest(half, 1)
        self.assertEqual((found[5, 2], found[4, 1], found[4, 4], found[7, 4], found[9, 5]), (0.7, 0.4, 0.0, 0.7, 0.0))
        self.assertEqual(hollow.widest(half)[3, 1], 0.4)

    def test_a_point_gives_by_how_far_out_it_is_and_never_past_the_middle(self) -> None:
        half, deep = np.full(GRID.shape, 0.5), np.full(GRID.shape, 0.2)
        points = np.array([[-0.5, 0.0, out] for out in (0.5, 0.25, 0.0, -0.3, 0.6, 0.5, 0.5)])
        held = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0])
        np.testing.assert_allclose(hollow.drawn_in(GRID, points, half, deep, held), [0.2, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0], atol=1e-12)
        # A hollow deeper than the body is wide takes a point to the middle plane and no farther.
        np.testing.assert_allclose(hollow.drawn_in(GRID, points[:3], half, 5 * deep, held[:3]), [0.5, 0.25, 0.0], atol=1e-12)
        # Where the body is thinner than two centimetres it is taken to be two thick, so that a millimetre is not all the way out.
        np.testing.assert_allclose(hollow.drawn_in(GRID, np.array([[-0.5, 0.0, 0.01]]), half * 0.0, deep * 0.05, np.ones(1)), [0.005], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
