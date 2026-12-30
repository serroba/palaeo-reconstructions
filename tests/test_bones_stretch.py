"""How far a skin is pulled and squeezed, on triangles whose answers can be written out by hand."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import stretch

# A right-angled triangle with sides of 2 and 1 in the floor, and one of 3 and 4 standing on it.
POINTS = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0], [0.0, 4.0, 0.0]])
FACES = np.array([[0, 1, 2], [0, 3, 4]])
TURN = np.array([[0.0, -1.0, 0.0], [0.6, 0.0, -0.8], [0.8, 0.0, 0.6]])


class Pulled(unittest.TestCase):
    def test_a_skin_that_only_moves_and_turns_is_not_pulled(self) -> None:
        least, most, size = stretch.pulled(POINTS, POINTS @ TURN.T + [3.0, -1.0, 2.0], FACES)
        np.testing.assert_allclose((least, most), 1.0, atol=1e-7)
        np.testing.assert_allclose(size, [1.0, 6.0], atol=1e-12)

    def test_each_triangle_tells_its_own_most_and_least(self) -> None:
        # Three times as long ahead, half as wide, as high as it was.
        least, most, size = stretch.pulled(POINTS, (POINTS * [3.0, 0.5, 1.0]) @ TURN.T, FACES)
        np.testing.assert_allclose(least, [0.5, 0.5], atol=1e-12)
        np.testing.assert_allclose(most, [3.0, 1.0], atol=1e-12)
        # The size told is the one it had.
        np.testing.assert_allclose(size, [1.0, 6.0], atol=1e-12)

    def test_a_skin_pushed_askew_is_pulled_along_the_slant(self) -> None:
        # Pushed sideways by as much as it is wide: the amounts are the golden ratio and one over it.
        askew = POINTS + np.outer(POINTS[:, 1], [1.0, 0.0, 0.0])
        least, most, _ = stretch.pulled(POINTS, askew, FACES[:1])
        golden = (1 + math.sqrt(5)) / 2
        np.testing.assert_allclose((least[0], most[0]), (1 / golden, golden), atol=1e-12)

    def test_the_order_of_a_triangles_corners_does_not_matter(self) -> None:
        now = POINTS * [1.7, 0.6, 1.2] + np.outer(POINTS[:, 1], [0.4, 0.0, 0.3])
        wanted = stretch.pulled(POINTS, now, FACES)
        for order in ([1, 2, 0], [2, 0, 1], [0, 2, 1]):
            np.testing.assert_allclose(stretch.pulled(POINTS, now, FACES[:, order]), wanted, atol=1e-12)

    def test_a_triangle_that_had_no_size_is_told_as_unchanged(self) -> None:
        least, most, size = stretch.pulled(POINTS, POINTS * 5.0, np.array([[0, 1, 1], [0, 1, 2]]))
        np.testing.assert_allclose(least, [1.0, 5.0], atol=1e-12)
        np.testing.assert_allclose(most, [1.0, 5.0], atol=1e-12)
        np.testing.assert_allclose(size, [0.0, 1.0], atol=1e-12)

    def test_a_triangle_folded_flat_is_squeezed_to_nothing(self) -> None:
        least, most, _ = stretch.pulled(POINTS, POINTS * [1.0, 0.0, 1.0], FACES[:1])
        np.testing.assert_allclose((least[0], most[0]), (0.0, 1.0), atol=1e-7)


class Shares(unittest.TestCase):
    def test_a_share_is_by_the_size_the_skin_had(self) -> None:
        # The floor's triangle has 1 of the 7 square metres and is alone in being pulled; both are squeezed.
        now = POINTS * [3.0, 0.5, 1.0]
        np.testing.assert_allclose(stretch.shares(POINTS, now, FACES, 1.5), (1 / 7, 1.0), atol=1e-12)
        np.testing.assert_allclose(stretch.shares(POINTS, now, FACES, 2.5), (1 / 7, 0.0), atol=1e-12)
        np.testing.assert_allclose(stretch.shares(POINTS, now, FACES, 3.5), (0.0, 0.0), atol=1e-12)
        # Standing up alone, the other has 6 of them.
        np.testing.assert_allclose(stretch.shares(POINTS, POINTS * [1.0, 1.0, 2.0], FACES, 1.5), (6 / 7, 0.0), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
