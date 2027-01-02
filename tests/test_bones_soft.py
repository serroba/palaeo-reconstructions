"""Taking the edges off a joined skin, on a made-up cube."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import soft


def cube(many: int, side: float) -> tuple[Any, Any]:
    """A cube's surface in squares, its corners shared and its faces outwards."""
    place: dict[tuple[int, int, int], int] = {}
    faces = []
    for axis in range(3):
        for end in (0, many):
            for a in range(many):
                for b in range(many):
                    square = []
                    for u, v in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)):
                        at = [0, 0, 0]
                        at[axis], at[(axis + 1) % 3], at[(axis + 2) % 3] = end, u, v
                        square.append(place.setdefault((at[0], at[1], at[2]), len(place)))
                    faces.append(square if end else square[::-1])
    return np.array(list(place), dtype=float) * side / many, np.array(faces)


class Soft(unittest.TestCase):
    points: Any
    faces: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.points, cls.faces = cube(8, 40.0)

    def test_what_it_holds(self) -> None:
        room, middle = soft.held(self.points + [5.0, 6.0, 7.0], self.faces)
        self.assertAlmostEqual(room, 64000.0, places=6)
        np.testing.assert_allclose(middle, [25.0, 26.0, 27.0])
        room, middle = soft.held(self.points * [2.0, 1.0, 1.0], np.concatenate([self.faces[:, [0, 1, 2]], self.faces[:, [0, 2, 3]]]))
        self.assertAlmostEqual(room, 128000.0, places=6)
        np.testing.assert_allclose(middle, [40.0, 20.0, 20.0])

    def test_neighbours(self) -> None:
        sides = soft.edges(np.array([[0, 1, 2, 3]]))
        self.assertEqual(sides.tolist(), [[0, 1], [1, 2], [2, 3], [3, 0]])
        np.testing.assert_allclose(soft.around(np.array([0.0, 4.0, 0.0, 8.0]), sides), [6.0, 0.0, 6.0, 0.0])
        np.testing.assert_allclose(soft.around(np.array([[0.0, 1.0], [4.0, 1.0], [0.0, 1.0], [8.0, 1.0]]), sides), [[6.0, 1.0], [0.0, 1.0], [6.0, 1.0], [0.0, 1.0]])
        # One that has no neighbour is not divided by nought.
        np.testing.assert_allclose(soft.around(np.array([1.0, 2.0, 3.0]), np.array([[0, 1]])), [2.0, 1.0, 0.0])
        np.testing.assert_allclose(soft.spread(np.array([0.0, 4.0, 0.0, 8.0]), sides, 2), [0.0, 6.0, 0.0, 6.0])

    def test_edges_go_and_flat_stays(self) -> None:
        out = soft.smoothed(self.points, self.faces, np.ones(len(self.points)), 3)
        corner = np.flatnonzero((self.points == 0.0).all(axis=1))[0]
        self.assertGreater(out[corner].min(), 1.5)
        middle = np.flatnonzero((self.points == [0.0, 20.0, 20.0]).all(axis=1))[0]
        np.testing.assert_allclose(out[middle], self.points[middle], atol=1e-9)
        self.assertLess(soft.held(out, self.faces)[0], 64000.0)

    def test_how_far_it_goes_at_once(self) -> None:
        sides = soft.edges(self.faces)
        out = soft.smoothed(self.points, self.faces, np.ones(len(self.points)), 1)
        np.testing.assert_allclose(out, 0.5 * (self.points + soft.around(self.points, sides)), atol=1e-12)

    def test_what_gives_nothing_stays(self) -> None:
        gives = np.where(self.points[:, 0] > 19.0, 0.0, 1.0)
        out = soft.smoothed(self.points, self.faces, gives, 5)
        np.testing.assert_array_equal(out[gives == 0.0], self.points[gives == 0.0])
        self.assertGreater(np.linalg.norm(out - self.points, axis=1).max(), 2.0)
        half = soft.smoothed(self.points, self.faces, 0.5 * gives, 1) - self.points
        np.testing.assert_allclose(2.0 * half, soft.smoothed(self.points, self.faces, gives, 1) - self.points, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
