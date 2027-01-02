"""The setting for how full a bird's breast is, on a made-up trunk whose flesh is as thick all round."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import breast, coat

ROUND, LONG, BONE, SKIN, HIGH = 48, 31, 6.0, 10.0, 50.0


def pipe(wide: float, closed: bool) -> tuple[Any, Any]:
    """A pipe along the third axis about a line 50 mm up, and the triangles of its skin with both ends shut."""
    turn = 2.0 * np.pi * np.arange(ROUND) / ROUND
    along = np.linspace(-30.0, 30.0, LONG)
    points = np.array([[wide * np.cos(one), HIGH + wide * np.sin(one), z] for z in along for one in turn])
    faces = []
    for ring in range(LONG - 1):
        for n in range(ROUND):
            a, b = ROUND * ring + n, ROUND * ring + (n + 1) % ROUND
            faces += [(a, b, b + ROUND), (a, b + ROUND, a + ROUND)]
    if closed:
        points = np.concatenate([points, [[0.0, HIGH, -30.0], [0.0, HIGH, 30.0]]])
        last = ROUND * (LONG - 1)
        faces += [(ROUND * LONG, (n + 1) % ROUND, n) for n in range(ROUND)] + [(ROUND * LONG + 1, last + n, last + (n + 1) % ROUND) for n in range(ROUND)]
    return points, np.array(faces)


class Where(unittest.TestCase):
    def test_how_steep_the_way_is(self) -> None:
        bones = np.array([[2.0, 40.0, 0.0], [6.0, 60.0, 9.0], [5.0, 41.0, 3.0]])
        places = np.array([[4.0, 99.0, 5.0], [4.0, 0.0, -5.0], [9.0, 50.0, 0.0], [-9.0, 50.0, 0.0], [14.0, 60.0, 0.0], [-6.0, 40.0, 0.0]])
        # About the middle of the bones, and not of most of their corners.
        np.testing.assert_allclose(breast.steep(places, bones), [90.0, -90.0, 0.0, 0.0, 45.0, -45.0], atol=1e-9)
        np.testing.assert_allclose(breast.steep(places, bones, -1.0), [-90.0, 90.0, 0.0, 0.0, -45.0, 45.0], atol=1e-9)

    def test_how_much_a_place_gets(self) -> None:
        np.testing.assert_allclose(breast.below(np.array([90.0, 45.0, 22.5, 0.0, -22.5, -45.0, -90.0])), [0.0, 0.0, 0.15625, 0.5, 0.84375, 1.0, 1.0])
        np.testing.assert_allclose(breast.below(np.array([10.0, 0.0, -10.0, -20.0]), 0.0, -20.0), [0.0, 0.0, 0.5, 1.0])


class Filled(unittest.TestCase):
    points: Any
    faces: Any
    bones: Any
    shares: Any
    room: float

    @classmethod
    def setUpClass(cls) -> None:
        cls.points, cls.faces = pipe(SKIN, True)
        cls.bones = pipe(BONE, False)[0]
        cls.shares = breast.below(breast.steep(cls.points, cls.bones))
        cls.room = coat.volume(cls.points, cls.faces)

    def reach(self, points: Any) -> Any:
        """How far the skin is from the middle line, half way along."""
        middle = points[ROUND * (LONG // 2) : ROUND * (LONG // 2 + 1)]
        return np.hypot(middle[:, 0], middle[:, 1] - HIGH)

    def test_it_takes_the_room_asked_for(self) -> None:
        self.assertGreater(self.room, 0.0)
        for more in (0.3, 0.05, -0.1):
            found, thick = breast.filled(self.points, self.faces, self.bones, self.shares, more * self.room)
            self.assertAlmostEqual(coat.volume(found, self.faces), (1.0 + more) * self.room, delta=1.5)
            self.assertEqual(thick > 1.0, more > 0.0)

    def test_it_goes_below_and_not_on_the_back(self) -> None:
        found, thick = breast.filled(self.points, self.faces, self.bones, self.shares, 0.3 * self.room)
        reach = self.reach(found)
        # The back is the quarter of the way round, and the underside three quarters.
        np.testing.assert_allclose(reach[ROUND // 8 : 3 * ROUND // 8 + 1], SKIN, atol=1e-9)
        self.assertTrue((np.diff(reach[ROUND // 4 : 5 * ROUND // 8 + 1]) > -1e-6).all())
        # Flesh that was 4 mm thick is so many times as thick at the bottom. The way from the bone is evened out over the places near by, which shortens it a little.
        self.assertAlmostEqual((reach[3 * ROUND // 4] - BONE) / (SKIN - BONE), thick, delta=0.15 * thick)
        # As much on one side as on the other, but for where the places fall that the way is told at.
        self.assertAlmostEqual(reach[0], reach[ROUND // 2], delta=0.3)

    def test_skin_that_lies_on_bone_stays(self) -> None:
        bones = self.points[:-2]
        with self.assertRaisesRegex(ValueError, "so far"):
            breast.filled(self.points, self.faces, bones, self.shares, 0.1 * self.room)

    def test_it_can_go_only_so_far(self) -> None:
        for more in (60.0, -0.9):
            with self.assertRaisesRegex(ValueError, "cannot be filled or drawn in so far"):
                breast.filled(self.points, self.faces, self.bones, self.shares, more * self.room)


if __name__ == "__main__":
    unittest.main()
