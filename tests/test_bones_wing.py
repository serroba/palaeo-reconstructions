"""The sums that close a limb on its own hinges, show it in a picture and tell how it lies on a body."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import wing


def row(first: float, second: float, aside: float) -> Any:
    """Four places with bones 60, 50 and 40 long, whose hinges are so far open, and the last turned so far out of the plane of the others. The middle bone lies along the first way."""
    a, b, c = np.radians([first, second, aside])
    return np.array([[60.0 * np.cos(a), 60.0 * np.sin(a), 0.0], [0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [50.0 - 40.0 * np.cos(b), -40.0 * np.sin(b) * np.cos(c), 40.0 * np.sin(b) * np.sin(c)]])


def about(way: Any, degrees: float) -> Any:
    return Rotation.from_rotvec(np.radians(degrees) * np.asarray(way, dtype=float)).as_matrix()


class Ways(unittest.TestCase):
    def test_a_way_one_long(self) -> None:
        np.testing.assert_allclose(wing.unit(np.array([3.0, 0.0, 4.0])), [0.6, 0.0, 0.8])
        with self.assertRaisesRegex(ValueError, "no way"):
            wing.unit(np.zeros(3))

    def test_between_two_ways(self) -> None:
        self.assertAlmostEqual(wing.angle(np.array([2.0, 0.0, 0.0]), np.array([5.0, 5.0, 0.0])), 45.0)
        self.assertAlmostEqual(wing.angle(np.array([2.0, 0.0, 0.0]), np.array([-7.0, 0.0, 0.0])), 180.0)

    def test_a_turn_about_a_point(self) -> None:
        matrix = wing.about(np.array([1.0, 2.0, 3.0]), about([0.0, 0.0, 1.0], 90.0))
        np.testing.assert_allclose(wing.carried(np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 5.0]]), matrix), [[1.0, 2.0, 3.0], [1.0, 3.0, 5.0]], atol=1e-12)


class Limb(unittest.TestCase):
    def test_how_far_its_hinges_are_open(self) -> None:
        np.testing.assert_allclose(wing.bends(row(70.0, 110.0, 0.0)), (70.0, 110.0))
        np.testing.assert_allclose(wing.bends(row(70.0, 110.0, 35.0)), (70.0, 110.0))

    def test_how_far_the_last_bone_is_out_of_the_plane(self) -> None:
        for aside in (0.0, 35.0, -50.0, 120.0):
            self.assertAlmostEqual(wing.out_of_plane(row(70.0, 110.0, aside)), -aside)
        # It is no matter how the whole of it is turned.
        turn = Rotation.random(random_state=4).as_matrix()
        self.assertAlmostEqual(wing.out_of_plane(row(70.0, 110.0, 35.0) @ turn.T + [5.0, 6.0, 7.0]), -35.0)

    def test_closing_it(self) -> None:
        for joints in (row(89.0, 126.0, 52.0), row(89.0, 126.0, -52.0) @ Rotation.random(random_state=2).as_matrix().T + [10.0, -4.0, 2.0]):
            matrices = wing.closed(joints, (38.0, 57.0))
            there = wing.placed(joints, matrices)
            np.testing.assert_allclose(wing.bends(there), (38.0, 57.0), atol=1e-9)
            np.testing.assert_allclose(there[:2], joints[:2], atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(np.diff(there, axis=0), axis=1), (60.0, 50.0, 40.0))
            # What is not closed stays: the last bone is as far out of the plane as it was.
            self.assertAlmostEqual(wing.out_of_plane(there), wing.out_of_plane(joints))
            # Every bone stays in both its joints.
            for n in (1, 2):
                np.testing.assert_allclose(wing.carried(joints[n : n + 1], matrices[n - 1]), wing.carried(joints[n : n + 1], matrices[n]), atol=1e-9)
            for matrix in matrices:
                np.testing.assert_allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(float(np.linalg.det(matrix[:3, :3])), 1.0)

    def test_laying_it(self) -> None:
        joints = row(89.0, 126.0, 52.0) + [1.0, 2.0, 3.0]
        turn = np.radians(40.0) * np.array([0.6, 0.0, 0.8])
        there = wing.placed(joints, wing.posed(joints, turn, (38.0, 57.0)))
        np.testing.assert_allclose(there[0], joints[0], atol=1e-12)
        np.testing.assert_allclose(wing.bends(there), (38.0, 57.0), atol=1e-9)
        np.testing.assert_allclose(there[1] - there[0], about([0.6, 0.0, 0.8], 40.0) @ (joints[1] - joints[0]), atol=1e-9)

    def test_part_of_the_way(self) -> None:
        joints, turn = row(90.0, 126.0, 52.0), np.radians(40.0) * np.array([0.6, 0.0, 0.8])
        np.testing.assert_allclose(wing.between(joints, turn, (38.0, 56.0), 0.0), np.tile(np.eye(4), (3, 1, 1)), atol=1e-12)
        np.testing.assert_allclose(wing.between(joints, turn, (38.0, 56.0), 1.0), wing.posed(joints, turn, (38.0, 56.0)), atol=1e-12)
        half = wing.between(joints, turn, (38.0, 56.0), 0.5)
        np.testing.assert_allclose(wing.bends(wing.placed(joints, half)), (64.0, 91.0), atol=1e-9)
        np.testing.assert_allclose(half[0][:3, :3], about([0.6, 0.0, 0.8], 20.0), atol=1e-9)


class Picture(unittest.TestCase):
    def test_what_is_seen_from_the_side(self) -> None:
        np.testing.assert_allclose(wing.shown(np.array([[3.0, 4.0, 5.0], [1.0, 0.0, 0.0]]), 0.0), [[3.0, 4.0], [1.0, 0.0]])

    def test_an_animal_turned_towards_the_camera(self) -> None:
        # What is to its right is then seen nearer to its tail, and what is ahead is foreshortened.
        np.testing.assert_allclose(wing.shown(np.array([[0.0, 0.0, 10.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]), 30.0), [[-5.0, 0.0], [10.0 * np.cos(np.radians(30.0)), 0.0], [0.0, 10.0]], atol=1e-12)

    def test_how_steep_a_way_is(self) -> None:
        self.assertAlmostEqual(wing.slope(np.array([-5.0, 5.0, 90.0])), 45.0)
        self.assertAlmostEqual(wing.slope(np.array([5.0, -5.0, 90.0])), -45.0)


class Body(unittest.TestCase):
    def box(self, cell: float = 1.0) -> Any:
        full = np.zeros((40, 40, 40), dtype=bool)
        full[12:22, 10:30, 10:30] = True
        return wing.Field.of(full, np.array([100.0, 0.0, 0.0]), cell, 6)

    def test_how_far_a_place_is_from_it(self) -> None:
        # Its skin is half a cube beyond the middles of its outermost cubes: from 111.5 to 121.5.
        field = self.box()
        np.testing.assert_allclose(field.at(np.array([[109.0, 20.0, 20.0], [111.0, 20.0, 20.0], [112.0, 20.0, 20.0], [115.0, 20.0, 20.0], [124.0, 20.0, 20.0]])), [2.5, 0.5, -0.5, -3.5, 2.5])
        # Between the cubes' middles it is between what they have.
        np.testing.assert_allclose(field.at(np.array([[111.5, 20.0, 20.0], [109.75, 20.0, 20.0]])), [0.0, 1.75])

    def test_cubes_of_another_size(self) -> None:
        field = self.box(2.0)
        np.testing.assert_allclose(field.at(np.array([[120.0, 40.0, 40.0], [123.0, 40.0, 40.0], [126.0, 40.0, 40.0]])), [3.0, 0.0, -3.0])

    def test_only_what_is_round_it_is_kept(self) -> None:
        field = self.box()
        self.assertEqual(field.far.shape, (22, 32, 32))
        np.testing.assert_allclose(field.low, [106.0, 4.0, 4.0])
        # Out of them a place has the nearest one's.
        np.testing.assert_allclose(field.at(np.array([[50.0, 20.0, 20.0]])), [5.5])

    def test_no_body_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no body"):
            wing.Field.of(np.zeros((4, 4, 4), dtype=bool), np.zeros(3), 1.0, 2)

    def test_how_a_thing_rests_on_it(self) -> None:
        # A hundred and one places from 2 in to 8 out.
        places = np.stack([np.linspace(123.5, 113.5, 101), np.full(101, 20.0), np.full(101, 20.0)], axis=1)
        self.assertAlmostEqual(self.box().rests(places, 50.0), float(np.median(self.box().at(places))))
        flat = np.stack([np.linspace(121.5, 125.5, 101), np.full(101, 20.0), np.full(101, 20.0)], axis=1)
        self.assertAlmostEqual(self.box().rests(flat, 0.0), 0.0)
        self.assertAlmostEqual(self.box().rests(flat, 25.0), 1.0)


if __name__ == "__main__":
    unittest.main()
