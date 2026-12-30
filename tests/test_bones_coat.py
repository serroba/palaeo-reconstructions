"""Shares that spread through a body, a skin carried in three ways, a bent tail laid straight, and what each is measured by, on made-up shapes."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_coat as tool
import bones_fore as arms
from bones import coat, skin
from bones.simm import Mesh
from bones_coat import Bone, Hung

SIDES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def box(low: Any, high: Any) -> tuple[Any, Any]:
    """A closed box whose twelve triangles face outwards."""
    corners = np.array(list(itertools.product(*zip(low, high, strict=True))), dtype=float)
    return corners, SIDES


def tube(middles: Any, wide: Any, tall: Any, leans: Any, z: Any, around: int = 72) -> tuple[Any, Any]:
    """A closed tube with an ellipse at each height, leaning over by so many degrees."""
    t = 2.0 * np.pi * np.arange(around) / around
    rings = []
    for (x, y), a, b, lean, at in zip(middles, wide, tall, np.radians(leans), z, strict=True):
        across, up = a * np.cos(t), b * np.sin(t)
        rings.append(np.stack([x + across * np.cos(lean) + up * np.sin(lean), y - across * np.sin(lean) + up * np.cos(lean), np.full(around, at)], axis=1))
    points = np.concatenate([*rings, [[*middles[0], z[0]]], [[*middles[-1], z[-1]]]])
    faces, n = [], len(z)
    for k, m in itertools.product(range(n - 1), range(around)):
        a, b = k * around + m, k * around + (m + 1) % around
        faces += [(a, b, b + around), (a, b + around, a + around)]
    faces += [(n * around, (m + 1) % around, m) for m in range(around)]
    faces += [(n * around + 1, (n - 1) * around + m, (n - 1) * around + (m + 1) % around) for m in range(around)]
    out = np.array(faces)
    return points, out if coat.volume(points, out) > 0 else out[:, ::-1]


def turned(axis: Any, angle: float, move: Any = (0.0, 0.0, 0.0)) -> Any:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = coat.about(np.array(axis, dtype=float), angle), move
    return out


def stops(case: unittest.TestCase, said: str) -> Any:
    return case.assertRaisesRegex(SystemExit, said)


class Shares(unittest.TestCase):
    def bar(self, joined: Any, part: Any = (0, 0, 0, 0, 1, 1, 1)) -> coat.Flesh:
        """Seven cubes in a row, with a bone in the first and another in the last."""
        holder = np.full((7, 1, 1), -1)
        holder[0], holder[6] = 0, 1
        return coat.spread(np.zeros(3), 2.0, np.array(part).reshape(7, 1, 1), np.array(joined, dtype=bool), holder, 2)

    def test_shares_run_evenly_between_two_bones(self) -> None:
        flesh = self.bar([[1, 1], [1, 1]])
        np.testing.assert_allclose(flesh.shares[:, 1], np.arange(7) / 6.0, atol=1e-5)
        np.testing.assert_allclose(flesh.shares.sum(axis=1), 1.0, atol=1e-12)

    def test_nothing_passes_between_parts_that_are_not_joined(self) -> None:
        flesh = self.bar([[1, 0], [0, 1]])
        np.testing.assert_allclose(flesh.shares[:, 0], [1, 1, 1, 1, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(flesh.shares[:, 1], [0, 0, 0, 0, 1, 1, 1], atol=1e-6)

    def test_a_cube_that_no_bone_reaches_gets_none(self) -> None:
        flesh = self.bar([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (0, 0, 2, 2, -1, 1, 1))
        np.testing.assert_allclose(flesh.shares, [[1, 0], [1, 0], [0, 0], [0, 0], [0, 1], [0, 1]], atol=1e-6)
        self.assertEqual(flesh.row[:, 0, 0].tolist(), [0, 1, 2, 3, -1, 4, 5])

    def test_shares_spread_the_three_ways(self) -> None:
        for way in range(3):
            shape, first, last = [1, 1, 1], [0, 0, 0], [0, 0, 0]
            shape[way], last[way] = 5, 4
            holder = np.full(shape, -1)
            holder[tuple(first)], holder[tuple(last)] = 0, 1
            flesh = coat.spread(np.zeros(3), 1.0, np.zeros(shape, dtype=np.int64), np.ones((1, 1), dtype=bool), holder, 2)
            np.testing.assert_allclose(flesh.shares[:, 1], [0, 0.25, 0.5, 0.75, 1], atol=1e-5)

    def test_shares_that_do_not_settle_are_refused(self) -> None:
        with mock.patch.object(coat, "cg", lambda *_, **__: (np.zeros(5), 3)), self.assertRaisesRegex(ValueError, "bone 0 did not settle"):
            self.bar([[1, 1], [1, 1]])

    def test_shares_add_up_to_one_however_well_they_settled(self) -> None:
        holder = np.full((9, 9, 1), -1)
        holder[0, 0], holder[8, 3], holder[2, 8] = 0, 1, 2
        with mock.patch.object(coat, "SETTLED", 0.02):
            flesh = coat.spread(np.zeros(3), 1.0, np.zeros((9, 9, 1), dtype=np.int64), np.ones((1, 1), dtype=bool), holder, 3)
        np.testing.assert_allclose(flesh.shares.sum(axis=1), 1.0, atol=1e-12)

    def test_taken_between_cubes(self) -> None:
        flesh = self.bar([[1, 1], [1, 1]])
        # The cubes are two apart, so 5.0 is halfway from the third to the fourth.
        np.testing.assert_allclose(coat.taken(flesh, np.array([[5.0, 0, 0], [4.0, 0, 0], [12.9, 0.3, -0.4]]), np.array([0, 0, 1]))[:, 1], [2.5 / 6, 2.0 / 6, 1.0], atol=1e-5)

    def test_taken_only_from_a_joined_part(self) -> None:
        flesh = self.bar([[1, 0], [0, 1]])
        # Between the last cube of one part and the first of the other each takes its own.
        np.testing.assert_allclose(coat.taken(flesh, np.array([[7.0, 0, 0]] * 2), np.array([0, 1])), [[1, 0], [0, 1]], atol=1e-6)
        # A place of the second part that lies among the first's cubes goes to the nearest of its own.
        np.testing.assert_allclose(coat.taken(flesh, np.array([[1.0, 0, 0]]), np.array([1])), [[0, 1]], atol=1e-6)

    def test_taken_outside_the_grid(self) -> None:
        flesh = self.bar([[1, 1], [1, 1]])
        np.testing.assert_allclose(coat.taken(flesh, np.array([[-5.0, 9.0, 0]]), np.array([0])), [[1, 0]], atol=1e-6)

    def test_fewest(self) -> None:
        np.testing.assert_allclose(coat.fewest(np.array([[0.5, 0.1, 0.3, 0.1], [0.25, 0.25, 0.25, 0.25]]), 2), [[0.625, 0, 0.375, 0], [0.5, 0.5, 0, 0]])

    def test_strung_by_hand(self) -> None:
        shares = np.array([[0.2, 0.8], [0.2, 0.8], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
        out = coat.strung(shares, 1, np.array([0.0, 0.375, 1.0, 0.5, -3.0]), 4)
        np.testing.assert_allclose(out, [[0.2, 0.8, 0, 0, 0, 0], [0.2, 0, 0.4, 0.4, 0, 0], [0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0]], atol=1e-12)


class Carried(unittest.TestCase):
    def test_a_turn_as_four_numbers(self) -> None:
        # Small turns and near half turns about each axis take each of the four ways it is worked out.
        for axis, angle in itertools.product(np.eye(3), (10.0, 175.0, -175.0)):
            found = coat.quaternion(coat.about(axis, angle))
            wanted = np.r_[math.cos(math.radians(angle / 2)), math.sin(math.radians(angle / 2)) * axis]
            np.testing.assert_allclose(found * np.sign(found @ wanted), wanted, atol=1e-12)
        axis = np.array([2.0, -1.0, 2.0]) / 3.0
        np.testing.assert_allclose(np.abs(coat.quaternion(coat.about(axis, 170.0))), np.abs(np.r_[math.cos(math.radians(85)), math.sin(math.radians(85)) * axis]), atol=1e-12)

    def test_a_half_turn_told_exactly(self) -> None:
        # Its first number is nought and so are all the differences the plain way divides.
        for axis in np.eye(3):
            np.testing.assert_allclose(np.abs(coat.quaternion(np.diag(2.0 * axis - 1.0))), np.r_[0.0, axis], atol=1e-12)

    def test_about_is_right_handed(self) -> None:
        np.testing.assert_allclose(coat.about(np.array([0.0, 0.0, 1.0]), 90.0) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(coat.about(np.array([1.0, 0.0, 0.0]), 30.0) @ [0, 1, 0], [0, math.sqrt(0.75), 0.5], atol=1e-12)

    def test_times_makes_one_turn_of_two(self) -> None:
        one, two = coat.about(np.array([0.0, 0.0, 1.0]), 40.0), coat.about(np.array([1.0, 0.0, 0.0]), 70.0)
        found, wanted = coat.times(coat.quaternion(one), coat.quaternion(two)), coat.quaternion(one @ two)
        np.testing.assert_allclose(found * np.sign(found @ wanted), wanted, atol=1e-12)

    def test_one_bone_carries_as_its_matrix_does(self) -> None:
        points = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 9.0]])
        for angle in (20.0, 200.0):
            matrix = turned((2 / 3, -1 / 3, 2 / 3), angle, (5.0, -7.0, 11.0))
            np.testing.assert_allclose(coat.dual(points, np.ones((2, 1)), matrix[None]), points @ matrix[:3, :3].T + matrix[:3, 3], atol=1e-12)

    def test_halfway_between_two_turns_nothing_is_thinned(self) -> None:
        matrices = np.array([np.eye(4), turned((0, 0, 1), 120.0)])
        there = coat.dual(np.array([[1.0, 0, 0]]), np.array([[0.5, 0.5]]), matrices)
        np.testing.assert_allclose(there, [[0.5, math.sqrt(0.75), 0]], atol=1e-12)
        # The plain way brings the same place halfway to the middle.
        self.assertAlmostEqual(float(np.linalg.norm(skin.skinned(np.array([[1.0, 0, 0]]), np.array([[0.5, 0.5]]), matrices))), 0.5)

    def test_the_nearer_way_round_is_taken(self) -> None:
        # The second is told as minus itself, 340 degrees about the third axis. Halfway from 0 is 10 degrees back.
        matrices = np.array([np.eye(4), turned((0, 0, 1), 200.0), turned((0, 0, 1), 220.0)])
        there = coat.dual(np.array([[1.0, 0, 0]]), np.array([[0.0, 0.5, 0.5]]), matrices)
        np.testing.assert_allclose(there, [[math.cos(math.radians(210)), math.sin(math.radians(210)), 0]], atol=1e-12)

    def test_the_bone_with_the_most_hold_says_which_way_round(self) -> None:
        # 80 and 100 degrees back are told as numbers of unlike signs, and the first bone is as near to the one as to the other.
        matrices = np.array([turned((0, 0, 1), 90.0), turned((0, 0, 1), -80.0), turned((0, 0, 1), -100.0)])
        there = coat.dual(np.array([[1.0, 0, 0]]), np.array([[0.0, 0.5, 0.5]]), matrices)
        np.testing.assert_allclose(there, [[0, -1, 0]], atol=1e-12)

    def test_slides_are_mixed_too(self) -> None:
        matrices = np.array([turned((0, 0, 1), 0.0, (0, 0, 2.0)), turned((0, 0, 1), 90.0, (0, 0, 6.0))])
        there = coat.dual(np.array([[2.0, 0, 1.0]]), np.array([[0.5, 0.5]]), matrices)
        np.testing.assert_allclose(there, [[math.sqrt(2), math.sqrt(2), 5.0]], atol=1e-12)

    def test_twist_leaves_out_what_tips_the_axis(self) -> None:
        axis = np.array([0.0, 1.0, 0.0])
        turns = np.array([coat.about(np.array([1.0, 0.0, 0.0]), 50.0) @ coat.about(axis, angle) for angle in (100.0, 150.0, 190.0, 230.0)])
        np.testing.assert_allclose(coat.twist(turns, axis), [100, 150, 190, 230], atol=1e-9)
        # Past three quarters of a round the four numbers change their signs. The twist goes on.
        np.testing.assert_allclose(np.diff(coat.twist(np.array([coat.about(axis, angle) for angle in (200.0, 240.0, 260.0, 280.0, 300.0)]), axis)), [40, 20, 20, 20], atol=1e-9)

    def test_twist_is_told_near_nothing(self) -> None:
        axis = np.array([0.0, 1.0, 0.0])
        for told in ((-170.0, -190.0, -200.0), (170.0, 200.0, 240.0), (-10.0, 5.0, 20.0)):
            np.testing.assert_allclose(np.mod(coat.twist(np.array([coat.about(axis, one) for one in told]), axis) - told + 180.0, 360.0), 180.0, atol=1e-9)
            self.assertLessEqual(abs(float(np.median(coat.twist(np.array([coat.about(axis, one) for one in told]), axis)))), 200.0)


class Measured(unittest.TestCase):
    def test_halves_and_room(self) -> None:
        self.assertEqual(coat.halved(np.array([[0, 1, 2, 3], [4, 5, 6, 7]])).tolist(), [[0, 1, 2], [4, 5, 6], [0, 2, 3], [4, 6, 7]])
        points, faces = box((1, 2, 3), (3, 5, 8))
        self.assertAlmostEqual(coat.volume(points, faces), 30.0)
        self.assertAlmostEqual(coat.volume(points, faces[:, ::-1]), -30.0)

    def test_room_once_and_twice(self) -> None:
        one, two = box((0, 0, 0), (4, 5, 3)), box((2, 1, 0), (6, 6, 3))
        points, faces = tool.together([one, two])
        stood = coat.lines(points, faces, 0.02)
        self.assertAlmostEqual(stood.room(1), 60 + 60 - 24, delta=1.0)
        self.assertAlmostEqual(stood.room(2), 24, delta=0.5)
        self.assertEqual(stood.room(3), 0.0)
        found = stood.within(np.array([[1.0, 1, 1], [3.0, 2, 1], [5.0, 5.5, 1], [5.0, 0.5, 1], [3.0, 7, 1], [9.0, 2, 1], [3.0, 5.5, 2.9]]))
        self.assertEqual(found.tolist(), [1, 2, 1, 0, 0, 0, 1])

    def test_a_slanted_side(self) -> None:
        # A wedge: half of a box of two by two by two.
        points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 0, 2], [0, 2, 2]], dtype=float)
        faces = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 4]])
        self.assertAlmostEqual(coat.volume(points, faces), 4.0)
        stood = coat.lines(points, faces, 0.05)
        self.assertAlmostEqual(stood.room(1), 4.0, delta=0.1)
        self.assertEqual(stood.within(np.array([[1.5, 0.3, 1.0], [1.5, 0.7, 1.0], [0.25, 1.6, 1.0], [0.25, 1.9, 1.0], [1.75, 0.4, 1.0], [1.75, 0.1, 1.0]])).tolist(), [1, 0, 1, 0, 0, 1])

    def test_girth(self) -> None:
        self.assertAlmostEqual(coat.girth(np.array([[3.0, 1, 0], [7, 1, 0], [5, 5, 0], [5, -3, 0]])), 3.0)

    def test_a_line_that_never_comes_out_tells_nothing_of_the_next(self) -> None:
        stood = coat.Lines(np.zeros(2), 1.0, np.array([1, 1, 1, 2]), np.array([0.0, 2.0, 3.0, 50.0]), np.array([1, 0, 1, 1]))
        self.assertEqual(stood.room(1), 2.0)
        self.assertEqual(stood.within(np.array([[0.0, 20.0, 2.0], [0.0, 60.0, 2.0], [0.0, 1.0, 1.0], [0.0, 2.5, 1.0]])).tolist(), [0, 1, 1, 0])

    def test_stretch_by_hand(self) -> None:
        points = np.array([[0.0, 0, 0], [2, 0, 0], [0.5, 1, 0]])
        faces = np.array([[0, 1, 2]])
        size, most, least = coat.stretch(points, points * [3.0, 0.5, 1.0] @ coat.about(np.array([0.6, 0.0, 0.8]), 77.0).T + 4.0, faces)
        self.assertAlmostEqual(size[0], 1.0)
        self.assertAlmostEqual(most[0], 3.0)
        self.assertAlmostEqual(least[0], 0.5)
        # Slid sideways by its own height, a square is longer one way by the golden ratio and shorter the other.
        moved = points.copy()
        moved[:, 0] += points[:, 1]
        _, most, least = coat.stretch(points, moved, faces)
        self.assertAlmostEqual(most[0], (1 + math.sqrt(5)) / 2)
        self.assertAlmostEqual(least[0], (math.sqrt(5) - 1) / 2)

    def test_a_triangle_with_no_room_counts_for_nothing(self) -> None:
        points = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0]])
        size, most, _ = coat.stretch(points, points, np.array([[0, 1, 2], [0, 3, 1]]))
        self.assertEqual(size.tolist(), [0.0, 0.0])
        self.assertTrue(np.isfinite(most).all())

    def test_share_over(self) -> None:
        self.assertAlmostEqual(coat.share_over(np.array([1.0, 1.6, 1.5, 9.0]), np.array([1.0, 2.0, 3.0, 4.0]), 1.5), 0.6)


class Cut(unittest.TestCase):
    def leaning(self, angle: float) -> tuple[Any, Any]:
        """A box two wide, six high and long, leaning over to the first axis, with its foot's corner at one and four."""
        points, faces = box((0, 0, -5), (2, 6, 5))
        return points @ coat.about(np.array([0.0, 0.0, 1.0]), -angle).T + [1, 4, 0], faces

    def test_outline_runs_one_way_round(self) -> None:
        edges = coat.outline(*self.leaning(0.0), 1.0)
        self.assertEqual(edges.shape, (8, 2, 2))
        self.assertEqual(sorted(map(tuple, edges[:, 0].round(9).tolist())), sorted(map(tuple, edges[:, 1].round(9).tolist())))
        self.assertAlmostEqual(abs(float((edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]).sum())) / 2.0, 12.0)
        self.assertAlmostEqual(float(edges[:, :, 1].max()), 10.0)
        with self.assertRaisesRegex(ValueError, "nothing is cut at 7"):
            coat.outline(*self.leaning(0.0), 7.0)

    def test_outline_goes_where_the_plane_does(self) -> None:
        points, faces = tube([(0, 0), (10, 0)], [2, 2], [2, 2], [0, 0], [0.0, 10.0])
        self.assertAlmostEqual(float(coat.outline(points, faces, 2.5)[:, :, 0].mean()), 2.5, places=6)

    def test_lean(self) -> None:
        for angle in (-30.0, 0.0, 20.0):
            lean, ratio = coat.lean(coat.outline(*self.leaning(angle), 1.0))
            self.assertAlmostEqual(lean, angle)
            self.assertAlmostEqual(ratio, 3.0)
        # Past half a right angle its longest way is found only when it is asked for.
        lean, ratio = coat.lean(coat.outline(*self.leaning(60.0), 1.0))
        self.assertAlmostEqual(lean, -30.0)
        self.assertAlmostEqual(ratio, 1 / 3)
        lean, ratio = coat.lean(coat.outline(*self.leaning(60.0), 1.0), 50.0)
        self.assertAlmostEqual(lean, 60.0)
        self.assertAlmostEqual(ratio, 3.0)

    def test_midway(self) -> None:
        for angle in (0.0, 25.0):
            wanted = coat.about(np.array([0.0, 0.0, 1.0]), -angle) @ [1.0, 1.5, 0.0] + [1, 4, 0]
            np.testing.assert_allclose(coat.midway(coat.outline(*self.leaning(angle), 1.0), angle, 0.25), wanted[:2], atol=1e-9)


class Tail(unittest.TestCase):
    """A tail bent to its left, lifted and leaning, made by a rule, and its bones told straight."""

    HIGH = 0.3
    points: Any
    faces: Any
    hide: tuple[Any, Any]
    fore: Any
    out: dict[str, Bone]
    told: dict[str, Any]
    trunk: Any

    @staticmethod
    def line(z: Any) -> Any:
        """Where the bones lie in the bent tail."""
        back = np.maximum(-370.0 - np.asarray(z, dtype=float), 0.0) / 100.0
        return np.stack([-2.0 * back**2, -60.0 + 1.0 * back**2], axis=-1)

    @staticmethod
    def leans(z: Any) -> Any:
        return 12.0 * np.maximum(-370.0 - np.asarray(z, dtype=float), 0.0) / 100.0

    @classmethod
    def setUpClass(cls) -> None:
        z = np.linspace(-300.0, -780.0, 97)
        tall = np.linspace(28.0, 8.0, 97)
        lean = np.radians(cls.leans(z))
        # The middle of each ellipse is a fifth of its height over the bones.
        middles = cls.line(z) + (1.0 - 2.0 * cls.HIGH) * tall[:, None] * np.stack([np.sin(lean), np.cos(lean)], axis=1)
        cls.hide = tube(middles, 0.45 * tall, tall, cls.leans(z), z)
        # Bones as beads ten long, straight, whose own height leans as the tail does.
        along = np.linalg.norm(np.diff(np.c_[cls.line(np.linspace(-370, -780, 4101)), np.linspace(-370, -780, 4101)], axis=0), axis=1).sum()
        beads = []
        for n, at in enumerate(np.arange(-305.0, -370.0 - along + 5.0, -10.0)):
            points, faces = box((-0.8, -2.5, -4.5), (0.8, 2.5, 4.5))
            beads.append((points @ coat.about(np.array([0.0, 0.0, 1.0]), -float(cls.leans(at)) - 1e-3 * n).T + [0.0, -60.0, at], faces))
        cls.points, cls.faces = tool.together(beads)
        cls.trunk = turned((0, 1, 0), 90.0, (1.0, 2.0, 3.0))
        cls.fore, cls.out, cls.told = tool.laid_in(cls.points, cls.faces, cls.hide, cls.trunk)

    def test_what_is_found_of_the_tail(self) -> None:
        # The straight bones are up to a millimetre and a half under the bent line where the height is taken.
        self.assertAlmostEqual(self.told["high"], self.HIGH, delta=0.02)
        self.assertAlmostEqual(self.told["bones"], self.told["skin"], delta=3.0)
        self.assertAlmostEqual(self.told["lean"]["skin"][1], float(self.leans(-775.0)), delta=1.5)
        self.assertAlmostEqual(self.told["lean"]["bones"][1], float(self.leans(-775.0)), delta=2.5)
        self.assertLess(self.told["lean"]["apart"], 3.0)
        for one, two in zip(self.told["lean"]["skin"], self.told["lean"]["bones"], strict=True):
            self.assertLessEqual(abs(one - two), self.told["lean"]["apart"])
        self.assertGreater(self.told["bends"], 0.5)
        self.assertLess(self.told["bends"], 6.0)

    def test_every_bead_is_in_the_skin_where_it_was_out(self) -> None:
        stood = coat.lines(*self.hide, 0.3)
        behind = self.points[self.points[:, 2] < -500.0]
        self.assertLess(float((stood.within(behind) > 0).mean()), 0.5)
        laid = np.concatenate([one.points for one in self.out.values()])
        self.assertGreater(float((stood.within(laid) > 0).mean()), 0.97)

    def test_the_joints_lie_on_the_line_of_the_bones(self) -> None:
        for one in self.out.values():
            assert one.ends is not None
            np.testing.assert_allclose(one.ends[:, :2], self.line(one.ends[:, 2]), atol=1.2)
        for one, two in itertools.pairwise(self.out.values()):
            assert one.ends is not None
            assert two.ends is not None
            np.testing.assert_allclose(one.ends[1], two.ends[0])

    def test_no_bead_is_cut_and_none_is_lost(self) -> None:
        self.assertEqual(list(self.out), [f"tail.{n}" for n in range(1, tool.LENGTHS + 1)])
        self.assertEqual(len(self.fore[0]) + sum(len(one.points) for one in self.out.values()), len(self.points))
        self.assertEqual(len(self.fore[1]) + sum(len(one.faces) for one in self.out.values()), len(self.faces))
        for points, faces in (self.fore, *((one.points, one.faces) for one in self.out.values())):
            self.assertAlmostEqual(coat.volume(points, faces), len(points) / 8 * 1.6 * 5 * 9, places=6)
        self.assertGreater(self.fore[0][:, 2].min(), -376.0)

    def test_the_walk_has_the_tail_straight_and_upright(self) -> None:
        # In the walk each bead is where it was told, behind the trunk, but turned upright.
        told = np.concatenate([one.points @ one.rest[:3, :3].T + one.rest[:3, 3] for one in self.out.values()])
        back = (told - self.trunk[:3, 3]) @ self.trunk[:3, :3]
        for n in range(0, len(back), 8):
            bead = back[n : n + 8]
            np.testing.assert_allclose(bead.mean(axis=0)[:2], [0.0, -60.0], atol=0.05)
            top = bead[np.argsort(-bead[:, 1])[:4]]
            self.assertLess(abs(math.degrees(math.atan2(top[:, 0].mean(), top[:, 1].mean() + 60.0))), 4.0)
        np.testing.assert_allclose(np.sort(back[:, 2]), np.sort(self.points[self.points[:, 2] < self.fore[0][:, 2].min() - 0.5][:, 2]), atol=1e-6)

    def test_bones_longer_than_their_skin_are_refused(self) -> None:
        longer = self.points.copy()
        longer[:, 2] = np.where(longer[:, 2] < -370.0, -370.0 + 1.1 * (longer[:, 2] + 370.0), longer[:, 2])
        with stops(self, "longer than its skin"):
            tool.laid_in(longer, self.faces, self.hide, self.trunk)

    def test_leaned(self) -> None:
        points = np.array([[math.sin(math.radians(35)) * n, math.cos(math.radians(35)) * n] for n in (-2.0, -1, 0, 1, 2)])
        self.assertAlmostEqual(tool.leaned(points), 35.0)
        self.assertAlmostEqual(tool.leaned(points * [-1, 1]), -35.0)

    def test_smooth(self) -> None:
        at = np.linspace(-9.0, 4.0, 20)
        np.testing.assert_allclose(tool.smooth(at, at**3 - 2.0, 3)(np.array([0.0, 2.0])), [-2.0, 6.0], atol=1e-9)


def made_bones() -> dict[str, Bone]:
    """A trunk, a length of tail and one arm with a hand of one finger. The walk tells a limb bone from its near end, with its length ahead."""
    arm = tool.matrix(coat.about(np.array([0.0, 0.0, 1.0]), 180.0), np.zeros(3))
    return {
        "trunk": Bone(*box((-5, -5, -20), (5, 5, 20)), turned((0, 1, 0), 90.0), "trunk"),
        "tail.1": Bone(*box((-2, -2, -40), (2, 2, -20)), turned((0, 1, 0), 90.0), "trunk", np.array([[0.0, 0, -20], [0, 0, -40]])),
        "blade": Bone(*box((-9, 3, -2), (-7, 6, 2)), tool.matrix(np.eye(3), np.array([8.0, 0, 0])), "blade"),
        "RHumerus": Bone(*box((-30, -2, -2), (-10, 2, 2)), arm @ tool.matrix(np.eye(3), np.array([10.0, 0, 0])), "RHumerus"),
        "RForearm": Bone(*box((-50, -2, -2), (-30, 2, 2)), arm @ tool.matrix(np.eye(3), np.array([30.0, 0, 0])), "RForearm"),
        "hand.palm": Bone(*box((-55, -2, -3), (-50, 2, 3)), arm @ tool.matrix(np.eye(3), np.array([50.0, 0, 0])), "hand"),
        "hand.III": Bone(*box((-65, -1, 1), (-55, 1, 3)), arm @ tool.matrix(np.eye(3), np.array([50.0, 0, 0])), "hand"),
    }


class Bones(unittest.TestCase):
    def test_what_they_are_called(self) -> None:
        names = tool.sided(made_bones())
        self.assertEqual(names[:4], ["trunk", "tail.1", "right.blade", "right.RHumerus"])
        self.assertEqual(names[7:], ["left.blade", "left.RHumerus", "left.RForearm", "left.hand.palm", "left.hand.III"])
        self.assertEqual([tool.split(one) for one in ("trunk", "tail.3", "left.hand.palm", "right.RFemur.twist.2")], [("", "trunk"), ("", "tail.3"), ("left", "hand.palm"), ("right", "RFemur.twist.2")])

    def test_a_left_bone_is_the_right_one_in_a_mirror(self) -> None:
        bones = made_bones()
        right, left = tool.corners(bones, "right.RHumerus"), tool.corners(bones, "left.RHumerus")
        np.testing.assert_allclose(left, right * [-1, 1, 1])
        np.testing.assert_allclose(tool.corners(bones, "tail.1"), bones["tail.1"].points)

    def test_the_skeleton_faces_outwards_on_both_sides(self) -> None:
        bones = made_bones()
        points, faces, whose = tool.skeleton(bones)
        names = tool.sided(bones)
        self.assertEqual(len(whose), len(points))
        for n, name in enumerate(names):
            self.assertGreater(coat.volume(points, faces[whose[faces[:, 0]] == n]), 10.0, name)

    def test_together_and_cut(self) -> None:
        points, faces = tool.together([box((0, 0, 0), (1, 1, 1)), box((2, 0, 0), (4, 1, 1))])
        self.assertAlmostEqual(coat.volume(points, faces), 3.0)
        part = tool.cut(points, faces, points[:, 0] > 1.5)
        self.assertEqual(len(part[0]), 8)
        self.assertAlmostEqual(coat.volume(*part), 2.0)
        # Of a box cut through, only the side whose corners are all within is left.
        points, faces = tool.cut(*box((0, 0, 0), (1, 1, 1)), box((0, 0, 0), (1, 1, 1))[0][:, 0] > 0.5)
        self.assertEqual((len(points), len(faces), sorted(np.unique(faces).tolist())), (4, 2, [0, 1, 2, 3]))

    def test_where_a_rig_s_bones_begin_and_end(self) -> None:
        bones = made_bones()
        names = [*tool.sided(bones), "right.RForearm.twist.1", "left.RForearm.twist.1"]
        heads, tails, parents = tool.jointed(bones, names)
        at = {name: (heads[n].round(6).tolist(), tails[n].round(6).tolist(), names[parents[n]] if parents[n] >= 0 else None) for n, name in enumerate(names)}
        self.assertEqual(at["trunk"][2], None)
        self.assertEqual(at["tail.1"], ([0, 0, -20], [0, 0, -40], "trunk"))
        self.assertEqual(at["right.RHumerus"], ([-10, 0, 0], [-30, 0, 0], "right.blade"))
        self.assertEqual(at["left.RForearm"], ([30, 0, 0], [50, 0, 0], "left.RHumerus"))
        self.assertEqual(at["right.RForearm.twist.1"], ([-30, 0, 0], [-50, 0, 0], "right.RForearm"))
        self.assertEqual(at["left.RForearm.twist.1"][2], "left.RForearm")
        self.assertEqual(at["right.hand.palm"], ([-50, 0, 0], [-55, 0, 0], "right.RForearm"))
        # A finger begins where it leaves the palm, as far to the side as it lies there.
        self.assertEqual(at["left.hand.III"], ([55, 0, 2], [65, 0, 2], "left.hand.palm"))
        self.assertEqual(at["right.blade"][2], "trunk")

    def test_a_slanted_finger_begins_where_it_leaves_the_palm(self) -> None:
        one = Bone(np.array([[4.0, 0, 1], [6, 0, 2], [14, 0, 30]]), SIDES, np.eye(4), "hand")
        self.assertAlmostEqual(tool.aside(one, one.points[:, 0], 4.0), 1.5)

    def test_two_lengths_of_tail_hang_one_on_the_other(self) -> None:
        bones = made_bones()
        two = {"trunk": bones["trunk"], "tail.1": bones["tail.1"], "tail.2": Bone(bones["tail.1"].points, bones["tail.1"].faces, np.eye(4), "trunk", np.array([[0.0, 0, -40], [0, 0, -60]]))}
        self.assertEqual(tool.jointed(two, list(two))[2].tolist(), [-1, 0, 1])

    def test_moves(self) -> None:
        bones = made_bones()
        held = {f"{tool.walk.SLIDING}.trunk": np.array([turned((0, 0, 1), 0.0, (7.0, 1, 0))])}
        for side, across in (("right", 1.0), ("left", -1.0)):
            for by in ("blade", "RHumerus", "RForearm", "hand"):
                held[f"{tool.walk.SLIDING}.{side}.{by}"] = np.array([turned((1, 0, 0), 0.0, (0.0, 0, 20.0 * across))])
        moved = tool.moves(bones, held)
        names = tool.sided(bones)
        self.assertEqual(moved.shape, (len(names), 1, 4, 4))
        there = {name: tool.corners(bones, name) @ moved[n, 0, :3, :3].T + moved[n, 0, :3, 3] for n, name in enumerate(names)}
        # Along the scan goes ahead in the walk.
        np.testing.assert_allclose([there["trunk"][:, 0].min(), there["trunk"][:, 0].max()], [-13, 27], atol=1e-9)
        np.testing.assert_allclose([there["tail.1"][:, 0].min(), there["tail.1"][:, 0].max()], [-33, -13], atol=1e-9)
        # The two arms are each other in a mirror across the walk's third axis.
        for name in ("RHumerus", "hand.III", "blade"):
            np.testing.assert_allclose(there[f"left.{name}"], there[f"right.{name}"] * [1, 1, -1], atol=1e-9)
        for one in moved[:, 0]:
            self.assertAlmostEqual(float(np.linalg.det(one[:3, :3])), 1.0)

    def test_the_walk_s_bones_must_be_the_same(self) -> None:
        bones = made_bones()

        def told(one: Bone) -> Any:
            return one.points @ one.rest[:3, :3].T + one.rest[:3, 3]

        held = {f"shape.{by}.points": np.concatenate([told(one) for one in bones.values() if one.by == by]) for by in ("trunk", "blade", "RHumerus", "RForearm", "hand")}
        tool.as_walked(bones, held)
        # Drawn by fewer corners its box is compared.
        ends = held["shape.RHumerus.points"]
        tool.as_walked(bones, held | {"shape.RHumerus.points": np.array([ends.min(axis=0), ends.max(axis=0)])})
        for wrong in (held["shape.RHumerus.points"] + [0.01, 0, 0], np.array([ends.min(axis=0), ends.max(axis=0) + 9.0])):
            with stops(self, "the walk's RHumerus is another bone"):
                tool.as_walked(bones, held | {"shape.RHumerus.points": wrong})

    def test_flesh_and_shares(self) -> None:
        # Bones with a corner to every cube they fill.
        trunk, arm = (np.stack(np.meshgrid(*(np.arange(a, b + 0.1, 2.0) for a, b in one), indexing="ij"), axis=-1).reshape(-1, 3) for one in (((-4, 4), (-4, 4), (-20, 20)), ((-36, -12), (-4, 4), (-4, 4))))
        bones = {"trunk": Bone(trunk, SIDES, np.eye(4), "trunk"), "RHumerus": Bone(arm, SIDES, np.eye(4), "RHumerus")}
        # A body on a grid of two: the trunk's part, a right arm's and a left arm's, with the outermost cubes a little out of the skin.
        shape = (41, 7, 25)
        low = np.array([-40.0, -6.0, -24.0])
        x = low[0] + 2.0 * np.arange(41)
        part = np.zeros(shape, dtype=np.int64)
        part[x < -7], part[x > 7] = 1, 2
        field = np.full(shape, -1.0)
        field[:, :, 0] = 5.0
        made = {"cell": np.array(2.0), "low": low, "field": field, "part": part, "joined": np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1]], dtype=bool), "points": np.array([[-38.0, 0, 0], [0, 0, 0], [38, 0, 0], [-8, 0, 0]])}
        flesh = tool.fleshed(bones, made)
        self.assertEqual(flesh.shares.shape[1], 3)
        self.assertEqual(int((flesh.row[:, :, 0] >= 0).sum()), 0)
        found = tool.shared(flesh, made)
        np.testing.assert_allclose(found[:3], [[0, 1, 0], [1, 0, 0], [0, 0, 1]], atol=0.02)
        self.assertGreater(min(found[3, 0], found[3, 1]), 0.1)
        self.assertLess(found[3, 2], 0.05)
        with stops(self, "1 corners of the skin belong to no part"):
            tool.shared(flesh, made | {"part": np.where(np.arange(41)[:, None, None] == 1, -1, part)})


def limb() -> Hung:
    """An arm along the scan's first axis as a tube, held by a trunk, a bone and a hand, at three moments: at rest, the hand wrung, and all moved along."""
    z = np.linspace(0.0, 90.0, 31)
    points, faces = tube(np.zeros((31, 2)), np.full(31, 8.0), np.full(31, 8.0), np.zeros(31), z)
    points = points[:, [2, 1, 0]] * [-1, 1, 1]
    if coat.volume(points, faces) < 0:
        faces = faces[:, ::-1]
    x = -points[:, 0]
    names = ["trunk", "right.blade", "right.RHumerus", "right.RForearm", "right.hand.palm"]
    shares = np.zeros((len(x), 5))
    for n, (one, two) in enumerate(((0.0, 30.0), (30.0, 60.0), (60.0, 90.0))):
        shares[:, n + 2] = np.clip(np.minimum((x - one) / 6.0, (two - x) / 6.0) + 0.5, 0.0, 1.0)
    shares /= shares.sum(axis=1, keepdims=True)
    wrung = turned((1, 0, 0), 120.0)
    along = turned((1, 0, 0), 0.0, (50.0, 3.0, 0.0))
    moves = np.array([[np.eye(4), wrung if name == "right.hand.palm" else np.eye(4), along] for name in names])
    marks = np.array([[-15.0, 0, 0], [-15.0, 20, 0], [-45, 0, 0], [-75, 0, 0]])
    return Hung(points, faces, shares, marks, np.array([2, 2, 3, 4]), names, moves)


class Walked(unittest.TestCase):
    def test_marks_and_what_is_outside(self) -> None:
        hung = limb()
        np.testing.assert_allclose(tool.marked(hung, hung.moves[:, 2]), hung.marks + [50, 3, 0])
        np.testing.assert_allclose(tool.outside(hung, np.array([1, 0, 1, 0])), [0, 0, 0.5, 0, 1.0])

    def test_helpers_let_the_twist_in(self) -> None:
        hung = limb()
        both = replace_names(hung)
        ends = {"RHumerus": (np.zeros(3), np.array([-30.0, 0, 0])), "RForearm": (np.array([-30.0, 0, 0]), np.array([-60.0, 0, 0])), "RFemur": (np.zeros(3), np.array([-30.0, 0, 0]))}
        out, told = tool.helped(both, ends)
        self.assertEqual(sorted(told), ["RFemur", "RForearm", "RHumerus"])
        # A turn about the first axis is a turn the other way about a forearm that runs back along it.
        np.testing.assert_allclose(told["RForearm"], [0, -120, 0], atol=1e-9)
        np.testing.assert_allclose(told["RHumerus"], 0.0, atol=1e-9)
        for n in range(1, 5):
            helper = out.moves[out.names.index(f"right.RForearm.twist.{n}"), 1]
            np.testing.assert_allclose(helper, turned((1, 0, 0), 30.0 * n), atol=1e-9)
        np.testing.assert_allclose(out.shares.sum(axis=1), 1.0)
        # At its near end the forearm holds its skin itself, and at its far end the last helper does.
        x = -hung.points[:, 0]
        own, last = out.names.index("right.RForearm"), out.names.index("right.RForearm.twist.4")
        self.assertGreater(float(out.shares[np.abs(x - 36.0) < 1.6, own].min()), 0.1)
        self.assertGreater(float(out.shares[np.abs(x - 60.0) < 0.1, last].min()), 0.4)
        self.assertEqual(float(out.shares[np.abs(x - 60.0) < 0.1, own].max()), 0.0)
        # So the wrist keeps nearly all of its girth, where it was half gone.
        ring = np.abs(x - 60.0) < 0.1
        plain, strung = (coat.girth(skin.skinned(one.points, one.shares, one.moves[:, 1])[ring]) for one in (both, out))
        self.assertAlmostEqual(plain, 4.0, delta=0.05)
        self.assertAlmostEqual(strung, 8.0, delta=0.05)

    def test_a_helper_turns_about_its_own_bone_s_line(self) -> None:
        near, far = np.array([0.0, 5.0, 2.0]), np.array([-30.0, 5.0, 2.0])
        out, _ = tool.helped(replace_names(limb()), {bone: (near, far) for bone in ("RHumerus", "RForearm", "RFemur")})
        for n in range(1, 5):
            helper = out.moves[out.names.index(f"right.RForearm.twist.{n}"), 1]
            for place in (near, far):
                np.testing.assert_allclose(helper[:3, :3] @ place + helper[:3, 3], place, atol=1e-9)

    def test_the_trunk_s_twist_comes_in_at_the_near_end(self) -> None:
        hung = replace_names(limb())
        turn = turned((1, 0, 0), 80.0)
        moves = np.array([[np.eye(4), np.eye(4) if name == "trunk" else turn, np.eye(4)] for name in hung.names])
        hung = Hung(hung.points, hung.faces, hung.shares, hung.marks, hung.whose, hung.names, moves)
        ends = {bone: (np.zeros(3), np.array([-30.0, 0, 0])) for bone in ("RHumerus", "RForearm", "RFemur")}
        out, told = tool.helped(hung, ends)
        # Seen from the bone, the trunk is turned back.
        np.testing.assert_allclose(np.abs(told["RHumerus"]), [0, 80, 0], atol=1e-9)
        np.testing.assert_allclose(out.moves[out.names.index("right.RHumerus.twist.4"), 1], np.eye(4), atol=1e-9)
        np.testing.assert_allclose(out.moves[out.names.index("right.RHumerus.twist.1"), 1], turned((1, 0, 0), 60.0), atol=1e-9)
        x = -hung.points[:, 0]
        self.assertGreater(float(out.shares[np.abs(x) < 0.1, out.names.index("right.RHumerus.twist.4")].min()), 0.4)
        self.assertGreater(float(out.shares[np.abs(x - 24.0) < 0.1, out.names.index("right.RHumerus")].min()), 0.1)

    def test_rings(self) -> None:
        hung = limb()
        joints = {"elbow": (("right.RHumerus",), "right.RForearm"), "wrist": (("right.RForearm",), "right.hand.palm")}
        with mock.patch.object(tool, "JOINTS", joints):
            found = tool.rings(hung)
        for joint, at in (("elbow", 30.0), ("wrist", 60.0)):
            self.assertGreaterEqual(len(found[joint]), 20)
            np.testing.assert_allclose(-hung.points[found[joint], 0], at, atol=1.3)
        with mock.patch.object(tool, "JOINTS", {"hip": (("trunk",), "right.RHumerus")}), stops(self, "only 0 corners of the skin are round the hip"):
            tool.rings(hung)

    def test_what_a_walk_does_to_a_skin(self) -> None:
        hung = limb()
        ring = np.flatnonzero(np.abs(hung.points[:, 0] + 60.0) < 0.1)
        room = coat.volume(hung.points, hung.faces)
        still = tool.measured(hung, skin.skinned, [0, 2], room, {"wrist": ring})
        for name in ("room", "girth"):
            np.testing.assert_allclose(still[name]["wrist"] if name == "girth" else still[name], [1, 1], atol=0.01)
        self.assertEqual((still["long"], still["short"], still["twice"]), ([0, 0], [0, 0], [0, 0]))
        for by, long, short in ((2.0, 1, 0), (0.5, 0, 1)):
            found = tool.measured(hung, lambda points, _, __, by=by: points * by, [0], room, {"wrist": ring})
            np.testing.assert_allclose([found["long"], found["short"]], [[long] * 2, [short] * 2], atol=1e-9)
            np.testing.assert_allclose(found["hundredth"], by)
            np.testing.assert_allclose(found["room"], by**3, rtol=0.02)
        np.testing.assert_allclose(still["hundredth"], [1, 1], atol=1e-9)
        np.testing.assert_allclose(still["out"], [0.25, 0.25])
        self.assertEqual(next(iter(still["worst"])), "right.RHumerus")
        self.assertAlmostEqual(still["worst"]["right.RHumerus"], 0.5)
        self.assertEqual(len(still["worst"]), 4)
        # Wrung by 120 degrees and carried the plain way, the wrist loses half its girth. The other way it loses none.
        plain, dual = (tool.measured(hung, way, [0, 1], room, {"wrist": ring}) for way in (skin.skinned, coat.dual))
        np.testing.assert_allclose(plain["girth"]["wrist"], [0.5, 1.0], atol=1e-3)
        np.testing.assert_allclose(dual["girth"]["wrist"], [1.0, 1.0], atol=1e-3)
        self.assertLess(plain["room"][0], 0.99)
        self.assertGreater(plain["long"][1], 0.0)
        self.assertGreater(plain["short"][1], 0.0)
        self.assertGreater(plain["hundredth"][1], 1.5)

    def test_turns(self) -> None:
        names = ["trunk", *(f"right.{one}" for one in ("RHumerus", "RForearm", "hand.palm", "RFemur", "RTibFib", "foot.palm"))]
        moves = np.array([[turned((0, 1, 0), (10.0 + k) * n) for k in range(3)] for n in range(len(names))])
        hung = limb()
        found = tool.turns(Hung(hung.points, hung.faces, hung.shares, hung.marks, hung.whose, names, moves))
        np.testing.assert_allclose(found["RForearm"], [10, 12], atol=1e-6)
        np.testing.assert_allclose(found["RFemur"], [40, 48], atol=1e-6)
        np.testing.assert_allclose(found["foot.palm"], [10, 12], atol=1e-6)

    def test_ground(self) -> None:
        points = np.array([[0.0, -3, 10], [0, -9, -40], [5, -20, 0], [0, -4, 10]])
        shares = np.array([[1.0, 0], [1, 0], [0, 1], [0.5, 0.5]])
        marks = np.array([[0.0, -1, 10], [0, -8, -40], [5, -18, 0]])
        moves = np.array([[turned((1, 0, 0), 0.0, (0, 30.0, 0)), turned((1, 0, 0), 0.0, (0, 31.0, 0))], [turned((1, 0, 0), 0.0, (0, 17.0, 0)), turned((1, 0, 0), 0.0, (0, 18.5, 0))]])
        found = tool.ground(Hung(points, np.zeros((0, 3), dtype=np.int64), shares, marks, np.array([0, 0, 1]), ["trunk", "foot"], moves), {}, [0, 1], -5.0)
        # The belly is told by what the trunk alone holds ahead of the tail.
        np.testing.assert_allclose(found["sole"], [1.5, 3.0])
        np.testing.assert_allclose(found["belly"], [29.5, 30.0])
        np.testing.assert_allclose(found["chest"], [29.0, 30.0])

    def test_fitted_leaves_out_what_is_on_a_cut(self) -> None:
        points, faces = box((0, 0, 0), (10, 10, 10))
        # Two corners in one place are on a cut, and one deep in the body is of a cut's lid.
        given = np.array([[3.0, 3, 3], [3, 3, 3], [5, 5, 5], [0, 0, 0.5], [10, 10, 10.2]])
        field = np.zeros((14, 14, 14))
        field[5, 5, 5] = -4.0
        made = {"corners": given, "low": np.zeros(3), "cell": np.array(1.0), "points": points, "faces": faces, "field": field}
        with mock.patch.object(tool, "cKDTree", side_effect=tool.cKDTree) as tree:
            found = tool.fitted(made)
        self.assertEqual(tree.call_count, 1)
        # Of the two that are left the seventh-part draw takes the first.
        self.assertAlmostEqual(found["middle"], 0.5)
        self.assertAlmostEqual(found["most"], 0.5)


def replace_names(hung: Hung) -> Hung:
    """The made-up arm with a thigh, and a left side, that hold nothing."""
    more = ["right.RFemur", "left.RHumerus", "left.RForearm", "left.hand.palm", "left.RFemur"]
    still = np.tile(np.eye(4), (len(more), hung.moves.shape[1], 1, 1))
    return Hung(hung.points, hung.faces, np.c_[hung.shares, np.zeros((len(hung.points), len(more)))], hung.marks, hung.whose, [*hung.names, *more], np.concatenate([hung.moves, still]))


class Asked(unittest.TestCase):
    def test_the_scan_is_asked_for(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit):
            tool.arguments([])
        self.assertIn("--scan", said.getvalue())
        args = tool.arguments(["--scan", "a.zip"])
        self.assertEqual((args.out.name, args.verify, args.joined.name, args.walk.parent.name), ("coat.json", False, "joined.npz", "v37"))

    def test_a_skin_of_another_scan_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder)
            np.savez(place / "joined.npz", sha256=np.array("another"))
            np.savez(place / "walk.npz", stride=np.array(1.0))
            with mock.patch.object(tool.walk, "opened", return_value={"RHumerus": Mesh(np.zeros((1, 3)), ())}), stops(self, "the skin was made of another scan"):
                tool.main(["--scan", "a.zip", "--joined", str(place / "joined.npz"), "--walk", str(place / "walk.npz")])
        self.assertNotEqual(arms.SCAN["sha256"], "another")

    def test_the_joints_are_of_bones_there_are(self) -> None:
        self.assertEqual(sorted(tool.JOINTS), ["ankle", "elbow", "hip", "knee", "shoulder", "wrist"])
        self.assertEqual(json.loads(json.dumps(tool.WRUNG)), {"RForearm": "hand.palm", "RHumerus": "trunk", "RFemur": "trunk"})
        self.assertLessEqual(tool.KEEP, 4)


if __name__ == "__main__":
    unittest.main()
