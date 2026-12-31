"""Bones laid on another animal's, a backbone told by its counted vertebrae, and flesh carried by both, on made-up shapes and made-up animals."""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import sys
import tempfile
import unittest
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_coat as coated
import bones_tailor as tool
from bones import coat, osim, tailor
from bones.simm import Mesh
from bones.tailor import DOWN, SIDE, UP

SIDES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
OVER = np.diag([-1.0, -1.0, 1.0])


def box(low: Any, high: Any) -> tuple[Any, Any]:
    """A closed box whose twelve triangles face outwards."""
    return np.array(list(itertools.product(*zip(low, high, strict=True))), dtype=float), SIDES


def tube(z: Any, wide: Any, up: Any, down: Any, middle: Any = (0.0, 0.0), around: int = 16) -> tuple[Any, Any]:
    """A closed tube in four-sided faces, each ring as wide as told and as far up and down from its middle."""
    t = 2.0 * np.pi * (np.arange(around) + 0.5) / around
    rings = []
    for at, a, b, c in zip(z, *np.broadcast_arrays(wide, up, down, z)[:3], strict=True):
        high = np.sin(t)
        rings.append(np.stack([middle[0] + a * np.cos(t), middle[1] + np.where(high > 0, b, c) * high, np.full(around, at)], axis=1))
    faces = [(k * around + m, k * around + (m + 1) % around, (k + 1) * around + (m + 1) % around, (k + 1) * around + m) for k in range(len(z) - 1) for m in range(around)]
    end = (len(z) - 1) * around
    for m in range(around // 2 - 1):
        cap = (m, m + 1, around - 2 - m, around - 1 - m)
        faces += [cap[::-1], tuple(end + one for one in cap)]
    out = np.array(faces)
    points = np.concatenate(rings)
    return points, out if coat.volume(points, coat.halved(out)) > 0 else out[:, ::-1]


def femur(seed: int = 3) -> Any:
    """A bone with a head to one side at one end, a flat end at the other, and rough all over."""
    rng = np.random.default_rng(seed)
    t, a = rng.uniform(0.0, 80.0, 1500), rng.uniform(0.0, 2.0 * np.pi, 1500)
    thick = 4.0 + 3.0 * np.exp(-(((t - 80.0) / 9.0) ** 2))
    shaft = np.column_stack([t, 1.6 * thick * np.cos(a), thick * np.sin(a)])
    b = rng.normal(size=(400, 3))
    head = np.array([2.0, 13.0, 3.0]) + 6.0 * b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.concatenate([shaft, head])


# A made-up backbone, straight and head first along the third axis.
APART, MANY = 14.0, 60


def row(count: int = MANY) -> Any:
    """Its vertebrae: how far along each one's spine is, how high, and how far the bones reach down and to the side."""
    number = np.arange(1.0, count + 1.0)
    body = (number > 9) & (number < 28)
    z = 300.0 - APART * number
    return number, z, 20.0 - 0.2 * number, np.where(body, 40.0, 16.0), np.where(body, 45.0, 15.0) - 0.1 * number


def spined(count: int = MANY) -> Any:
    """The corners of its bones: a rod, and at each vertebra a spine, a bar down and a bar to each side."""
    _, z, up, down, side = row(count)
    ring = np.array([[2.5, 0.0], [0.0, 2.5], [-2.5, 0.0], [0.0, -2.5], [1.8, 1.8], [-1.8, 1.8], [1.8, -1.8], [-1.8, -1.8]])
    # No corner of the rod lies half way between two vertebrae, where a cut goes: which side it fell on would hang on the last digit.
    rod = np.array([[x, y, at] for at in np.arange(z[-1] - 5.23, z[0] + 8.0, 0.5) for x, y in ring])
    out = [rod]
    for at, a, b, c in zip(z, up, down, side, strict=True):
        for off in np.arange(-4.0, 4.01, 0.5):
            slope = 1.0 - abs(off) / 6.0
            out.append(np.array([[0.0, a * slope, at + off], [0.0, -b * slope, at + off], [c * slope, 0.0, at + off], [-c * slope, 0.0, at + off]]))
    return np.concatenate(out)


def flattened(points: Any, deep: float) -> Any:
    """The same with all that is below the middle as many times as deep."""
    return np.where((np.arange(3) == 1) & (points[:, 1:2] < 0), points * deep, points)


class Bones(unittest.TestCase):
    def test_maps(self) -> None:
        by = tailor.matrix(np.diag([2.0, 3.0, 4.0]), np.array([1.0, 0.0, -1.0]))
        np.testing.assert_allclose(tailor.moved(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]), by), [[3.0, 3.0, 3.0], [1.0, 0.0, -1.0]])
        np.testing.assert_allclose(by[3], [0.0, 0.0, 0.0, 1.0])

    def test_apart_is_told_both_ways(self) -> None:
        one, two = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 3.0]])
        self.assertAlmostEqual(tailor.apart(one, two)[0], np.sqrt(10.0))
        self.assertAlmostEqual(tailor.apart(one, two)[1], 3.0)

    def test_even_keeps_one_corner_for_a_cube(self) -> None:
        points = np.array([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.15, 0.3, 0.2], [5.1, 0.1, 0.1]])
        self.assertEqual(len(tailor.even(points, 1.0)), 2)
        self.assertEqual(len(tailor.even(np.array([[0.1, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.9, 0.1]]), 1.0)), 1)

    def test_the_pairs_farthest_apart_are_left_out(self) -> None:
        here = np.array([[float(n), 0.0, 0.0] for n in range(9)] + [[4.0, 50.0, 0.0]])
        onto = np.array([[float(n), 0.1, 0.0] for n in range(9)])
        mine, theirs = tailor.paired(here, onto, tailor.cKDTree(onto), 0.9)
        self.assertNotIn(9, mine)
        self.assertEqual(sorted(zip(mine.tolist(), theirs.tolist(), strict=True)), sorted([(n, n) for n in range(9)] * 2))
        # And the other way about.
        mine, theirs = tailor.paired(onto, here, tailor.cKDTree(here), 0.9)
        self.assertEqual(sorted(zip(mine.tolist(), theirs.tolist(), strict=True)), sorted([(n, n) for n in range(9)] * 2))

    def test_sixteen_first_guesses(self) -> None:
        points = femur()
        turn = coat.about(np.array([1.0, 2.0, 2.0]) / 3.0, 70.0)
        guesses = tailor.ways(points, 2.0 * points @ turn.T + 5.0)
        self.assertEqual(len(guesses), 16)
        for one in guesses:
            self.assertAlmostEqual(one.size, 2.0, places=6)
            self.assertAlmostEqual(float(np.linalg.det(one.turn)), 1.0)
            np.testing.assert_allclose(one.at(points).mean(axis=0), (2.0 * points @ turn.T + 5.0).mean(axis=0), atol=1e-6)
        self.assertLess(min(np.linalg.norm(one.turn - turn) for one in guesses), 1e-6)
        ends = [float((one.turn @ np.linalg.eigh(np.cov(points.T))[1][:, -1]) @ (guesses[0].turn @ np.linalg.eigh(np.cov(points.T))[1][:, -1])) for one in guesses]
        self.assertEqual([round(one) for one in ends], [1] * 8 + [-1] * 8)
        # The eight rolls go all the way round, an eighth at a time.
        for some in (guesses[:8], guesses[8:]):
            for one, two in zip(some, [*some[1:], some[0]], strict=True):
                self.assertAlmostEqual(float(np.degrees(np.arccos(0.5 * (np.trace(two.turn @ one.turn.T) - 1.0)))), 45.0, places=5)

    def test_a_bone_is_laid_on_and_stretched(self) -> None:
        points = femur()
        for angle in (20.0, 160.0):
            turn = coat.about(np.array([2.0, 1.0, 2.0]) / 3.0, angle)
            by = tailor.matrix(turn @ np.diag([0.8, 0.9, 0.7]), np.array([30.0, -10.0, 5.0]))
            first, found = tailor.bone(points, tailor.moved(points, by))
            np.testing.assert_allclose(tailor.moved(points, found), tailor.moved(points, by), atol=0.02)
            self.assertGreater(first.size, 0.7)
            self.assertLess(first.size, 0.9)
            (_, again), (_, other) = tailor.together([(points, tailor.moved(points, by)), (points, points)])
            np.testing.assert_allclose(again, found, atol=1e-9)
            np.testing.assert_allclose(other, np.eye(4), atol=1e-3)

    def test_a_bone_that_does_not_settle_is_refused(self) -> None:
        points = femur()
        with mock.patch.object(tailor, "ROUNDS", 1), self.assertRaisesRegex(ValueError, "still being stretched after 1 rounds"):
            tailor.stretched(points, points @ np.diag([1.0, 1.2, 0.8]), np.eye(4))

    def test_how_a_map_stretches(self) -> None:
        turn = coat.about(np.array([0.0, 1.0, 0.0]), 33.0)
        along, across = tailor.stretches(tailor.matrix(turn @ np.diag([0.5, 0.8, 2.0]), np.ones(3)), np.array([0.0, 0.0, 7.0]))
        self.assertAlmostEqual(along, 2.0)
        self.assertAlmostEqual(across, np.sqrt(0.4))

    def test_another_stretch_leaves_a_bone_in_its_place(self) -> None:
        by = tailor.matrix(coat.about(np.array([1.0, 0.0, 0.0]), 50.0) @ np.array([[0.9, 0.0, 0.1], [0.0, 0.7, 0.2], [0.0, 0.0, 1.1]]), np.array([3.0, 4.0, 5.0]))
        middle, axis = np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 2.0])
        new = tailor.restretched(by, middle, axis, 0.6, 1.3)
        np.testing.assert_allclose(tailor.moved(middle[None], new), tailor.moved(middle[None], by))
        before, after = by[:3, :3] @ axis, new[:3, :3] @ axis
        np.testing.assert_allclose(after / np.linalg.norm(after), before / np.linalg.norm(before), atol=1e-12)
        self.assertAlmostEqual(tailor.stretches(new, axis)[0], 0.6)
        self.assertAlmostEqual(tailor.stretches(new, axis)[1], 1.3)
        np.testing.assert_allclose(np.linalg.svd(new[:3, :3])[1], [1.3, 1.3, 0.6])
        plain = tailor.matrix(np.diag([0.7, 0.7, 0.9]), np.zeros(3))
        np.testing.assert_allclose(tailor.restretched(plain, middle, axis, 0.9, 0.7), plain, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "mirror"):
            tailor.restretched(np.diag([-1.0, 1.0, 1.0, 1.0]), middle, axis, 1.0, 1.0)


class Backbones(unittest.TestCase):
    def test_the_middle_of_a_backbone(self) -> None:
        at = np.arange(200.0, 0.0, -1.0)
        ring = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]])
        points = np.array([[x + 0.1 * z, y - 3.0, z] for z in np.arange(0.3, 200.0, 1.0) for x, y in ring if not 90.0 < z < 112.0])
        line = tailor.middles(points, at)
        inside = (at > 40.0) & (at < 160.0)
        np.testing.assert_allclose(line[inside, 0], 0.1 * at[inside], atol=0.3)
        np.testing.assert_allclose(line[:, 1], -3.0, atol=1e-9)
        np.testing.assert_allclose(line[:, 2], at)
        with self.assertRaisesRegex(ValueError, "no backbone"):
            tailor.middles(points, np.arange(900.0, 800.0, -1.0))

    def test_the_spines_are_found_and_counted(self) -> None:
        points = spined()
        _, z, up, _, _ = row()
        for way, cloud in ((1.0, points), (-1.0, points @ OVER)):
            tips = tailor.spines(cloud, tailor.middles(cloud, np.arange(cloud[:, 2].max(), cloud[:, 2].min(), -1.0)), way)
            self.assertEqual(len(tips), MANY)
            np.testing.assert_allclose(tips[:, 2], z, atol=0.6)
            np.testing.assert_allclose(way * tips[:, 1], up, atol=2.0)

    def test_what_is_read_of_a_backbone(self) -> None:
        points = spined()
        _, z, up, down, side = row()
        told = tailor.backbone(points, 1.0, 1)
        self.assertEqual(len(told), MANY)
        np.testing.assert_array_equal(told.number[2:], np.arange(3.0, MANY + 1.0))
        self.assertEqual(told.number[0], 1.0)
        self.assertEqual(told.line[0, 2], points[:, 2].max())
        self.assertAlmostEqual(told.line[1, 2], 0.5 * (points[:, 2].max() + 0.5 * (z[1] + z[2])), delta=0.6)
        self.assertAlmostEqual(told.number[1], 1.0 + 2.0 * (told.line[0, 2] - told.line[1, 2]) / (told.line[0, 2] - told.line[2, 2]))
        np.testing.assert_allclose(told.line[2:, 2], z[2:], atol=0.6)
        np.testing.assert_allclose(told.line[:, :2], 0.0, atol=0.2)
        np.testing.assert_allclose(told.reach[2:, UP], up[2:], atol=0.2)
        np.testing.assert_allclose(told.reach[2:, DOWN], down[2:], atol=0.2)
        np.testing.assert_allclose(told.reach[2:, SIDE], side[2:], atol=0.2)
        np.testing.assert_array_equal(told.reach[0], told.reach[1])
        self.assertAlmostEqual(float(told.reach[1, UP]), float(up[0]), delta=0.2)
        np.testing.assert_allclose(told.ways, np.tile(np.eye(3), (MANY, 1, 1)), atol=0.02)
        late = tailor.backbone(points, 1.0, 2)
        self.assertEqual(len(late), MANY + 1)
        np.testing.assert_allclose(late.line[2, 2], z[1], atol=0.6)
        # The other way up, its own three ways are turned with it.
        np.testing.assert_allclose(tailor.backbone(points @ OVER, -1.0, 1).ways, np.tile(OVER, (MANY, 1, 1)), atol=0.02)

    def test_counting_along_a_backbone(self) -> None:
        told = tailor.backbone(spined(), 1.0, 1)
        self.assertAlmostEqual(told.place(9.5), 300.0 - APART * 9.5, delta=0.6)
        np.testing.assert_allclose(told.count(np.array([told.place(9.5), told.place(30.25)])), [9.5, 30.25])
        short = told.first(20)
        self.assertEqual((len(short), len(short.line), len(short.ways), len(short.reach)), (20, 20, 20, 20))

    def test_a_backbone_laid_on_itself_moves_nothing(self) -> None:
        points = spined()
        told = tailor.backbone(points, 1.0, 1)
        same = tailor.along(told, told)
        np.testing.assert_allclose(same.scale, 1.0)
        np.testing.assert_allclose(same.lengths, 1.0)
        far = np.array([[10.0, -7.0, 400.0], [3.0, 8.0, -700.0]])
        np.testing.assert_allclose(same.at(points), points, atol=1e-9)
        np.testing.assert_allclose(same.at(far), far, atol=1.5)

    def test_a_backbone_laid_on_a_smaller_one_turned_over(self) -> None:
        points = spined()

        def by(cloud: Any) -> Any:
            return flattened(cloud, 0.5) @ (0.8 * OVER) + [4.0, 9.0, -500.0]

        own, other = tailor.backbone(points, 1.0, 1), tailor.backbone(by(points), -1.0, 1)
        laid = tailor.along(own, other)
        np.testing.assert_allclose(laid.scale[:, UP], 0.8, atol=0.02)
        np.testing.assert_allclose(laid.scale[:, DOWN], 0.4, atol=0.02)
        np.testing.assert_allclose(laid.scale[:, SIDE], 0.8, atol=0.02)
        np.testing.assert_allclose(laid.lengths, 0.8, atol=0.05)
        rng = np.random.default_rng(1)
        some = rng.uniform([-60.0, -60.0, -500.0], [60.0, 60.0, 280.0], (400, 3))
        self.assertLess(np.abs(laid.at(some) - by(some)).max(), 2.5)
        self.assertLess(np.median(np.abs(laid.at(some) - by(some))), 0.5)
        even = laid.scaled(0.5, 0.25, 2.0)
        np.testing.assert_allclose(even.scale, np.tile([0.5, 0.25, 2.0], (len(own), 1)))
        middle = laid.at(np.array([[0.0, 0.0, 0.0]]))[0]
        for off, wanted in (([0.0, 10.0, 0.0], [0.0, -5.0, 0.0]), ([0.0, -10.0, 0.0], [0.0, 2.5, 0.0]), ([10.0, 0.0, 0.0], [-20.0, 0.0, 0.0])):
            np.testing.assert_allclose(even.at(np.array([off]))[0] - middle, wanted, atol=0.3)
        at, way = laid.frame(0.0)
        np.testing.assert_allclose(at, by(np.zeros((1, 3)))[0], atol=0.6)
        np.testing.assert_allclose(way, [-1.0, 0.0, 0.0], atol=0.02)

    def test_past_its_ends_a_backbone_runs_on_straight(self) -> None:
        points = spined()
        own, other = tailor.backbone(points, 1.0, 1), tailor.backbone(points * [1.0, 1.0, 0.5], 1.0, 1)
        laid = tailor.along(own, other)
        for beyond in ([0.0, 0.0, own.line[-1, 2] - 100.0], [0.0, 0.0, own.line[0, 2] + 100.0]):
            np.testing.assert_allclose(laid.at(np.array([beyond]))[0], np.array(beyond) * [1.0, 1.0, 0.5], atol=6.0)

    def test_a_backbone_that_bends_turns_what_is_round_it(self) -> None:
        number = np.arange(1.0, 21.0)
        reach = np.ones((20, 3))
        straight = tailor.Backbone(number, np.column_stack([0.0 * number, 0.0 * number, -10.0 * number]), np.tile(np.eye(3), (20, 1, 1)), reach)
        turn = coat.about(np.array([0.0, 1.0, 0.0]), 40.0)
        bent = tailor.Backbone(number, straight.line @ turn.T, np.tile(turn, (20, 1, 1)), reach)
        some = np.random.default_rng(2).uniform([-9.0, -9.0, -190.0], [9.0, 9.0, -20.0], (50, 3))
        np.testing.assert_allclose(tailor.along(straight, bent).at(some), some @ turn.T, atol=1e-9)
        np.testing.assert_allclose(tailor.along(straight, bent).frame(-55.0)[1], turn[:, 0], atol=1e-9)

    def test_one_odd_vertebra_does_not_count(self) -> None:
        number = np.arange(1.0, 31.0)
        line, turns = np.column_stack([0.0 * number, 0.0 * number, -10.0 * number]), np.tile(np.eye(3), (30, 1, 1))
        reach = np.full((30, 3), 20.0)
        odd = reach.copy()
        odd[12] = 90.0
        one, two = tailor.Backbone(number, line, turns, reach), tailor.Backbone(number[:25], line[:25], turns[:25], odd[:25])
        laid = tailor.along(one, two)
        self.assertEqual((len(laid.own), len(laid.other), len(laid.scale)), (25, 25, 25))
        np.testing.assert_allclose(laid.scale, 1.0)
        self.assertGreater(tailor.along(one, two, 1).scale[12, 0], 4.0)
        step = reach.copy()
        step[15:] = 40.0
        slope = tailor.along(one, tailor.Backbone(number, line, turns, step)).scale[:, 0]
        self.assertTrue((np.diff(slope) > -1e-12).all())
        self.assertAlmostEqual(float(slope[14] * slope[15]), 2.0)
        self.assertGreater(slope[14], 1.1)

    def test_a_mirror(self) -> None:
        by = tailor.mirror(np.array([2.0, 5.0, 1.0]), np.array([0.6, 0.8, 0.0]))
        np.testing.assert_allclose(tailor.moved(np.array([[2.0, 5.0, 1.0], [2.6, 5.8, 1.0], [2.8, 4.4, 9.0]]), by), [[2.0, 5.0, 1.0], [1.4, 4.2, 1.0], [2.8, 4.4, 9.0]], atol=1e-12)

    def test_room_ahead_of_a_cut(self) -> None:
        points, faces = box((0.0, 0.0, 0.0), (2.0, 3.0, 10.0))
        for at, wanted in ((-5.0, 60.0), (4.0, 36.0), (12.0, 0.0), (0.0, 60.0)):
            self.assertAlmostEqual(tailor.beyond(points, faces, at), wanted)
        # A body that leans, against the same cut told by many thin slices.
        lean = coat.about(np.array([0.6, 0.8, 0.0]), 35.0)
        tilted = points @ lean.T
        whole = coat.volume(tilted, faces)
        grid = np.stack(np.meshgrid(*[np.linspace(0.0, one, 81)[:-1] + one / 160.0 for one in (2.0, 3.0, 10.0)], indexing="ij"), axis=-1).reshape(-1, 3) @ lean.T
        for at in (1.0, 3.0, 5.0, 7.0):
            self.assertAlmostEqual(tailor.beyond(tilted, faces, at) / whole, float((grid[:, 2] > at).mean()), delta=0.004)
        self.assertAlmostEqual(tailor.beyond(tilted, faces, -99.0), whole)

    def test_an_outline(self) -> None:
        points, faces = box((0.0, 0.0, 0.0), (2.0, 3.0, 10.0))
        ends = tailor.outline(points, faces, 4.0)
        self.assertAlmostEqual(float(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).sum()), 10.0)
        np.testing.assert_allclose([ends.reshape(-1, 2).min(axis=0), ends.reshape(-1, 2).max(axis=0)], [[0.0, 0.0], [2.0, 3.0]])
        self.assertEqual(len(tailor.outline(points, faces, 11.0)), 0)
        self.assertGreater(len(tailor.outline(points, faces, 9.5)), 0)
        cone = np.array([[0.0, 0.0, 10.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertEqual(sorted(np.round(tailor.outline(cone, np.array([[0, 1, 2]]), 5.0)[0], 9).tolist()), [[0.0, 2.0], [2.0, 0.0]])
        self.assertEqual(sorted(np.round(tailor.outline(cone * [1.0, 1.0, -1.0], np.array([[1, 2, 0]]), -2.5)[0], 9).tolist()), [[0.0, 3.0], [3.0, 0.0]])


class Meshes(unittest.TestCase):
    def test_corners_counted_from_the_end(self) -> None:
        mesh = osim.read_mesh("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 0 0 1\nf 1 2 -1\nf -1//4 2 3\n")
        self.assertEqual([tuple(one) for one in mesh.faces], [(0, 1, 2), (0, 1, 3), (3, 1, 2)])
        for bad in ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -4 1 2\n", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n"):
            with self.assertRaises(ValueError):
                osim.read_mesh(bad)


# A made-up animal, whole: a backbone in a skin of three pieces, and on the right side a limb of five bones in a skin of five.
LIMB = {part: (own, theirs, np.array([-30.0 - 6.0 * n, -15.0, 150.0 - 90.0 * n])) for n, (part, (own, theirs)) in enumerate(tool.LIMBS.items())}
CUTS = {"Neck": (292.0, 170.0), "Torso": (170.0, -75.0), "Tail": (-75.0, -560.0)}


def limb_bones(n: int) -> Any:
    return femur(n + 1)[:, [1, 2, 0]] * 0.5


def base_skins() -> dict[str, tuple[Any, Any]]:
    out = {}
    for name, (high, low) in CUTS.items():
        z = np.linspace(high, low, 25)
        body = name == "Torso"
        out[name] = tube(z, 55.0 if body else 22.0, 28.0, 50.0 if body else 24.0)
    for n, (part, (_, _, at)) in enumerate(LIMB.items()):
        out[tool.SKINS[part][0]] = tube(np.linspace(-6.0, 45.0, 9) + at[2], 11.0 + n, 9.0, 9.0, (at[0] - 40.0, at[1]))
    return out


def base_bones() -> dict[str, Any]:
    out = {}
    for n, (own, _, at) in enumerate(LIMB.values()):
        cloud = limb_bones(n) + at + [-40.0, 0.0, 0.0]
        for k, name in enumerate(own):
            out[name] = cloud[k :: len(own)]
    return out


def carried(points: Any, back: bool, deep: float) -> Any:
    """How the other made-up animal is told from the base's left side."""
    return (flattened(points, deep) if back else points) @ (0.8 * OVER) + [3.0, 6.0, -500.0]


# The other's hind limb hangs one vertebra farther back than the base's.
BEHIND = np.array([0.0, 0.0, -0.8 * APART])
HIND = ("thigh", "shank", "foot")
HIND_SKINS = tuple(tool.SKINS[part][0] for part in HIND)


def obj(points: Any, faces: Any) -> str:
    return "".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in points) + "".join("f " + " ".join(str(one + 1) for one in face) + "\n" for face in faces)


class Tool(unittest.TestCase):
    folder: tempfile.TemporaryDirectory[str]
    listed: str
    alongs: mock.MagicMock
    backbones: mock.MagicMock
    at: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.at = Path(cls.folder.name)
        skins, bones = base_skins(), base_bones()
        cls.meshes = {name: Mesh(points, []) for name, points in bones.items()}
        # The base has two vertebrae more at the end of its tail.
        cls.back = spined(MANY + 2)
        cls.skull = np.random.default_rng(5).uniform([-15.0, -10.0, 285.0], [15.0, 12.0, 420.0], (900, 3)) * [1.0, 1.0, 1.0]
        cls.meshes |= {"Skull-left": Mesh(cls.skull[::2], []), "Skull-right": Mesh(cls.skull[1::2], [])}
        cls.listed = "TreeNames," + ",".join(f"{one}_{kind}" for one in ("Neck", "Torso", "Humeral", "Forearm", "Thigh", "Shank", "MT") for kind in ("SkinVol", "CVHVol")) + "\n"
        for name, full in (("Alligator_mississippiensis", 4.0), ("Caiman_crocodilus", 2.0), ("Osteolaemus_tetraspis", 3.0), ("Varanus_varius", 99.0)):
            cls.listed += ",".join([name, *(f"{(full + n) * (n + 1)},{n + 1}" for n in range(7))]) + "\n"
        with zipfile.ZipFile(cls.at / "base.zip", "w") as archive:
            for name, (points, faces) in skins.items():
                archive.writestr(f"Alligator/BodyVolumes/{name}_Skin_C.obj", obj(points, coat.halved(faces)))
        cls.whole = cls.gather({name: one for name, one in skins.items()} | {f"left.{name}": (points * [-1.0, 1.0, 1.0], faces[:, ::-1]) for name, (points, faces) in skins.items() if name not in tool.BODY})

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    @staticmethod
    def gather(pieces: dict[str, tuple[Any, Any]]) -> dict[str, Any]:
        points, faces, whose, count = [], [], [], 0
        for name, (corners, sides) in pieces.items():
            points.append(corners)
            faces.append(sides + count)
            whose += [name] * len(corners)
            count += len(corners)
        return {"points": np.concatenate(points), "faces": np.concatenate(faces), "whose": np.array(whose)}

    def other(self, deep: float) -> Path:
        """Write the scan of an animal that is the base turned over, four fifths the size and as many times as deep below the backbone, and its one skin."""
        path = self.at / f"other-{deep}.zip"
        # Written once, as a file written again has another time in it and so another sum.
        if path.is_file():
            return path
        skins, bones = {}, {}
        for name, (points, faces) in base_skins().items():
            left = name not in tool.BODY
            skins[name if not left else "L" + name[1:]] = carried(points * [-1.0, 1.0, 1.0] if left else points, not left, deep) + (BEHIND if name in HIND_SKINS else 0.0), faces[:, ::-1] if left else faces
        own = base_bones()
        for part, (mine, theirs, _) in LIMB.items():
            for name, there in zip(mine, theirs, strict=True):
                bones[there] = carried(own[name] * [-1.0, 1.0, 1.0], False, deep) + (BEHIND if part in HIND else 0.0)
        back = carried(spined(), True, deep)
        # The first vertebra's spine does not stand out in it, as in the caiman.
        z = back[:, 2]
        first = row()[1][0] * 0.8 - 500.0
        back = back[~((np.abs(z - first) < 5.0) & (back[:, 1] < 6.0 - 3.0))]
        z = back[:, 2]
        ends = np.linspace(-560.0, z.min() - 1.0, 10)
        bones |= {"Neck": back[z >= -364.0], "Torso": back[(z < -364.0) & (z >= -560.0)]} | {f"Tail{n + 1}": back[(z < ends[n]) & (z >= ends[n + 1])] for n in range(9)}
        skull = carried(self.skull, False, deep)
        bones |= {"LSkull": skull[::2], "RSkull": skull[1::2], "LHDIa": bones["LMT1"][:9] + 1.0}
        with zipfile.ZipFile(path, "w") as archive:
            for name, points in bones.items():
                archive.writestr(f"Caiman/Bones/{name}.obj", obj(points, np.arange(len(points) // 3 * 3).reshape(-1, 3)))
            for name, (points, faces) in skins.items():
                archive.writestr(f"Caiman/BodyVolumes/{name}_Skin_C.obj", obj(points, coat.halved(faces)))
        made = self.gather({name if name in tool.BODY else f"left.{name[1:]}": one for name, one in skins.items()})
        names = sorted(set(made["whose"].tolist()))
        low, cell = made["points"].min(axis=0) - 2.0, 1.5
        part = np.full(np.ceil((made["points"].max(axis=0) - low) / cell).astype(int) + 2, -1)
        part[tuple(np.rint((made["points"] - low) / cell).astype(int).T)] = [names.index(one) for one in made["whose"]]
        np.savez(path.with_suffix(".npz"), points=made["points"], faces=made["faces"], names=np.array(names), part=part, low=low, cell=cell)
        return path

    @contextlib.contextmanager
    def staged(self, deep: float, tables: dict[str, str] | None = None) -> Iterator[tuple[list[str], io.StringIO]]:
        """Both animals where a tool looks for them: what it must be told, and what it says."""
        other = self.other(deep)
        np.savez(self.at / "coat.npz", sha256=np.array(tool.arms.SCAN["sha256"]), points=self.whole["points"], faces=self.whole["faces"], names=np.array(sorted(set(self.whole["whose"].tolist()))))
        names = ["trunk", *(f"{side}.{name}" for side in ("right", "left") for name in ("RHumerus", "RForearm.twist.1", "hand.palm", "RFemur", "RTibFib", "foot.palm"))]
        order = {"RHumerus": 1, "RForearm": 2, "RFemur": 4, "RTibFib": 5, "RSole": 6}

        def shares(whose: Any) -> Any:
            out = np.zeros((len(whose), len(names)))
            for n, one in enumerate(whose):
                side, _, own = one.rpartition(".")
                out[n, 0 if one in tool.BODY else order[own] + (6 if side == "left" else 0)] = 1.0
            return out

        parts = sorted(set(self.whole["whose"].tolist()))

        def taken(flesh: str, points: Any, of: Any) -> Any:
            """The shares of the base's own pieces, whose limbs must have been put on its left side by now."""
            limb = np.array([parts[n] not in tool.BODY for n in of])
            self.assertTrue(flesh == "flesh" and (points[limb, 0] > 0).all())
            return shares([parts[n] for n in of])

        joints = {"front": np.array([0.0, 0.0, 165.0]), "back": np.array([0.0, 0.0, -70.0])}
        source = json.loads(json.dumps(tool.SOURCES))
        source["other"]["sha256"] = hashlib.sha256(other.read_bytes()).hexdigest()
        bones = {"trunk": mock.Mock(points=np.concatenate([self.back[self.back[:, 2] > -100.0], self.skull])), "tail.1": mock.Mock(points=self.back[self.back[:, 2] <= -100.0])}
        said = io.StringIO()
        with (
            mock.patch.object(tool, "SOURCES", source), mock.patch.object(tool.source, "members", return_value=tables or {tool.source.OTHERS: self.listed}), mock.patch.object(tool.walk, "opened", return_value=self.meshes), mock.patch.object(tool.arms, "fitted", return_value=(mock.Mock(shoulder=joints["front"]), None)),
            mock.patch.object(tool.walk, "hind_leg", return_value=mock.Mock(shoulder=joints["back"])), mock.patch.object(coated, "bones_of", return_value=(bones, None)), mock.patch.object(coated, "sided", return_value=names),
            mock.patch.object(coated, "fleshed", return_value="flesh"), mock.patch.object(coated, "shared", return_value=shares(self.whole["whose"])), mock.patch.object(coat, "taken", side_effect=taken), mock.patch.object(tool.tailor, "along", wraps=tailor.along) as self.alongs, mock.patch.object(tool.tailor, "backbone", wraps=tailor.backbone) as self.backbones,
            contextlib.redirect_stdout(said),
        ):  # fmt: skip
            yield ["--base", str(self.at / "base.zip"), "--other", str(other), "--coat", str(self.at / "coat.npz"), "--joined", str(other.with_suffix(".npz"))], said

    def run_it(self, deep: float, *more: str, listed: bool = True) -> tuple[str, Path]:
        out = self.at / ("untouched.json" if "--fit" in more else "table.json")
        with self.staged(deep) as (common, said):
            tool.main([*common, *(["--volumes", str(self.at / "volumes.zip")] if listed else []), "--fitted", str(self.at / "fit.npz"), "--out", str(out), "--film", str(self.at / "film.npz"), *more])
        return said.getvalue(), out

    def test_an_animal_cut_to_a_smaller_flatter_self_gets_its_own_skin(self) -> None:
        said, path = self.run_it(0.5)
        table = json.loads(path.read_text())
        self.assertEqual(table["count"]["both"], MANY)
        self.assertEqual(table["count"]["more"], 2)
        for name, more in (("shoulder", 0.0), ("hip", 1.0)):
            one, two = table["count"]["joints"][name]
            self.assertAlmostEqual(two - one, more, delta=0.2)
        for part, one in table["fit"].items():
            self.assertLess(max(one["off"]), 0.6, part)
        self.assertAlmostEqual(table["size"], 0.8, delta=0.005)
        for part, one in table["ways"]["own"].items():
            self.assertAlmostEqual(one["room"], 1.0, delta=0.05, msg=part)
            self.assertLess(one["off"][0], 0.8, part)
            self.assertLessEqual(one["off"][0], one["off"][1])
        for part in ("neck", "trunk", "tail"):
            deep = {"trunk": 50.0, "neck": 24.0, "tail": 24.0}[part]
            self.assertAlmostEqual(table["ways"]["size"][part]["room"], (28.0 + deep) / (28.0 + 0.5 * deep), delta=0.06)
            self.assertGreater(table["ways"]["size"][part]["side"], -0.01)
            low, high = table["fit"][part]["down"]
            self.assertAlmostEqual(low, 0.4, delta=0.03)
            self.assertAlmostEqual(high, 0.4, delta=0.03)
        for part in tool.LIMBS:
            self.assertAlmostEqual(table["fit"][part]["long"], 0.8, delta=0.01)
            self.assertAlmostEqual(table["fit"][part]["wide"], 0.8, delta=0.01)
            self.assertAlmostEqual(table["fit"][part]["holds"], 1.0, delta=0.01)
        rooms = table["rooms"]
        for part, (mine, theirs, guess) in rooms.items():
            if part in tool.LIMBS:
                self.assertAlmostEqual(theirs / mine, 0.512, delta=0.002)
                self.assertAlmostEqual(guess / theirs, 1.0, delta=0.01)
                self.assertAlmostEqual(*table["over"][part], delta=0.01)
            elif part != "all":
                self.assertAlmostEqual(guess / mine * table["over"][part][0] / table["over"][part][1], theirs / mine, delta=0.1)
            self.assertAlmostEqual(table["thinner"].get(part, 1.0), table["ways"]["own"][part]["room"] ** -0.5, delta=1e-3)
        for column in range(3):
            self.assertAlmostEqual(rooms["all"][column], sum(one[column] for part, one in rooms.items() if part != "all"), delta=0.3)
        sizes = table["ways"]["size"]
        self.assertAlmostEqual(sizes["all"]["room"], sum(sizes[part]["room"] * one[1] for part, one in rooms.items() if part != "all") / rooms["all"][1], delta=2e-3)
        self.assertGreater(sizes["all"]["room"], 1.1)
        self.assertAlmostEqual(table["tip"]["room"], 1.0, delta=0.06)
        self.assertLess(table["tip"]["reach"][1], 9.0)
        self.assertGreater(table["tip"]["reach"][1], 8.0)
        self.assertGreater(table["tip"]["reach"][0], 5.0)
        self.assertEqual(table["kin"]["neck"], {"two": [4.0, 2.0], "all": [2.0, 3.0, 4.0], "places": [3, 1], "of": 3})
        self.assertEqual([one["two"][1] for one in table["kin"].values()], [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        self.assertEqual(list(table["kin"]), ["neck", "trunk", "upper arm", "forearm", "thigh", "shank", "foot"])
        self.assertEqual(sorted(one.args[2] for one in self.alongs.call_args_list if len(one.args) > 2), [3, 5, 5, 9])
        self.assertEqual(sorted(one.args[1:] for one in self.backbones.call_args_list), [(-1.0, 1), (-1.0, 2), (1.0, 0), (1.0, 1)])
        self.assertEqual(sorted(table["tried"]), ["alligator counted one ahead", "caiman counted one ahead", "evened over 3", "evened over 9"])
        # The other's skin with the limbs, which are not cut, and the body's as far as it is weighed.
        self.assertGreater(table["asked"], 500)
        self.assertLess(table["asked"], len(tool.skin.thinned(np.load(self.at / "other-0.5.npz")["points"], tool.ASKED)))
        self.assertEqual(table["drawn"], {"alligator": len(self.whole["points"]), "caiman": len(np.load(self.at / "other-0.5.npz")["points"])})
        self.assertIn("the alligator's skin on the caiman's bones has 100% of the caiman's own room", said)
        film = np.load(self.at / "film.npz")
        wanted = carried(self.whole["points"], True, 0.5)
        body = np.isin(self.whole["whose"], tool.BODY)
        self.assertLess(np.quantile(np.abs(film["own"][body] - wanted[body]), 0.95), 1.0)
        left = np.char.startswith(self.whole["whose"], "left.")
        plain = carried(self.whole["points"], False, 0.5)
        plain[np.isin(np.char.rpartition(self.whole["whose"], ".")[:, 2], HIND_SKINS)] += BEHIND
        self.assertLess(np.abs(film["own"][left] - plain[left]).max(), 0.6)
        # The right limbs are the left ones in the other's own mirror, which runs through its bent-over middle.
        right = ~body & ~left
        self.assertLess(np.abs(film["own"][right] - plain[right]).max(), 1.5)
        for number in tool.SLICES:
            ends = film[f"slice.{number}.other"].reshape(-1, 2)
            self.assertAlmostEqual(float(np.ptp(film[f"slice.{number}.own"].reshape(-1, 2)[:, 1])), float(np.ptp(ends[:, 1])), delta=1.0)
        self.assertGreater(len(film["bones.points"]), 1000)
        self.assertEqual(film["bones.faces"].max(), len(film["bones.points"]) - 1)

    def test_each_way_of_telling_how_thick(self) -> None:
        _, path = self.run_it(0.5)
        ways = json.loads(path.read_text())["ways"]
        self.assertEqual(list(ways), ["size", "long", "girth", "own"])
        for part in tool.LIMBS:
            for way in ways:
                self.assertAlmostEqual(ways[way][part]["room"], 1.0, delta=0.05, msg=f"{way} {part}")
        # By its length alone a flattened body is as much too deep as by one size. By its girth it has the right room in the wrong shape.
        self.assertAlmostEqual(ways["long"]["trunk"]["room"], ways["size"]["trunk"]["room"], delta=0.05)
        self.assertLess(abs(ways["girth"]["trunk"]["room"] - 1.0), 0.15)
        self.assertGreater(ways["girth"]["trunk"]["off"][0], 3.0 * ways["own"]["trunk"]["off"][0])

    def test_the_first_step_writes_the_mirrors_and_stops(self) -> None:
        said, path = self.run_it(1.0, "--fit")
        self.assertIn("lie on the caiman's", said)
        self.assertFalse(path.is_file())
        told = np.load(self.at / "fit.npz")
        self.assertEqual(sorted(told.files), ["fore", "hind"])
        for name in told.files:
            np.testing.assert_allclose(told[name][:3, :3], np.diag([-1.0, 1.0, 1.0]), atol=0.02)
            self.assertAlmostEqual(float(told[name][0, 3]), 6.0, delta=0.3)

    def test_it_is_held_to_the_saved_table(self) -> None:
        _, path = self.run_it(0.5)
        self.assertIn("agrees with", self.run_it(0.5, "--verify")[0])
        path.write_text(path.read_text().replace('"version": "bones-v40"', '"version": "bones-v0"'))
        with self.assertRaisesRegex(SystemExit, "not what was found"):
            self.run_it(0.5, "--verify")

    def test_what_is_refused(self) -> None:
        self.other(1.0)
        with self.assertRaisesRegex(SystemExit, "is not the scan this study read"):
            tool.other_of(self.at / "other-1.0.zip")
        made = self.at / "wrong.npz"
        np.savez(made, sha256=np.array("another"))
        with mock.patch.object(tool.walk, "opened", return_value={}), self.assertRaisesRegex(SystemExit, "made of another scan"):
            tool.main(["--base", "x", "--other", "y", "--coat", str(made)])
        with self.assertRaisesRegex(SystemExit, "--volumes is needed"):
            self.run_it(1.0, listed=False)
        with self.assertRaisesRegex(SystemExit, "--animal caiman"):
            self.run_it(1.0, "--joined", str(self.at / "nowhere.npz"))

    def test_places_past_the_last_vertebra_are_of_no_part(self) -> None:
        told = tailor.backbone(spined(), 1.0, 1)
        z = np.array([told.place(4.0), told.place(9.4), told.place(9.6), told.place(27.4), told.place(27.6), told.place(49.0), told.place(51.0)])
        self.assertEqual(tool.parted(np.column_stack([0.0 * z, 0.0 * z, z]), told, 50.0).tolist(), [0, 0, 1, 1, 2, 2, -1])

    def test_shares_are_told_by_part(self) -> None:
        told = tailor.backbone(spined(), 1.0, 1)
        names = ["trunk", "tail.3", "right.blade", "left.RHumerus.twist.2", "right.hand.palm", "left.foot.I", "right.RFemur"]
        front, behind = told.line[0, 2], told.line[1, 2]
        out = tool.gathered(np.tile(np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]), (4, 1)), names, np.array([-100.0, behind, 0.5 * (front + behind), front + 5.0]), told)
        many = len(tool.PARTS)
        np.testing.assert_allclose(out[:, 0], [7.0, 7.0, 3.5, 0.0])
        np.testing.assert_allclose(out[:, 1], [0.0, 0.0, 3.5, 7.0])
        for part, side, wanted in (("upper arm", 0, 8.0), (tool.HAND, many, 16.0), ("foot", 0, 32.0), ("thigh", many, 64.0)):
            np.testing.assert_allclose(out[:, 2 + side + tool.PARTS.index(part)], wanted)
        np.testing.assert_allclose(out.sum(axis=1), 127.0)

    def test_the_body_is_weighed_between_the_cuts(self) -> None:
        told = tailor.backbone(spined(), 1.0, 1)
        points, faces = box((-10.0, -10.0, -900.0), (10.0, 10.0, 600.0))
        neck, trunk, tail = tool.lengthwise([(points, faces), (points, faces)], told, 50.0)
        self.assertAlmostEqual(neck, 800.0 * (told.place(3.0) - told.place(9.5)))
        self.assertAlmostEqual(trunk, 800.0 * (told.place(9.5) - told.place(27.5)))
        self.assertAlmostEqual(tail, 800.0 * (told.place(27.5) - told.place(50.0)))
        self.assertAlmostEqual(tool.tipped([(points, faces)], told, 50.0), 400.0 * (told.place(46.0) - told.place(50.0)))

    def test_hulls_and_skin_vertebra_by_vertebra(self) -> None:
        points = spined()
        told = tailor.backbone(points, 1.0, 1)
        body = box((-60.0, -50.0, -900.0), (60.0, 30.0, 600.0))
        hull, full, whose = tool.slabbed(tool.Animal(points, told, points, {}, {}), [body], 50.0)
        self.assertEqual((len(hull), len(full)), (48, 48))
        self.assertEqual([int((whose == n).sum()) for n in range(3)], [7, 18, 23])
        self.assertAlmostEqual(full.sum(), 9600.0 * (told.place(3.0) - told.place(50.0)))
        self.assertAlmostEqual(full[10], 9600.0 * APART, delta=700.0)
        # Its spine and bars thin out evenly to a third of their length 4 mm off, so their own hull is the diamond round them times 2 * 6/3 * (1 - 1/27) mm. The rod's ends add a little, and it stays below the 8 mm of bars that do not thin out.
        _, _, up, down, side = row()
        for n in (10, 30):
            diamond = side[n + 2] * (up[n + 2] + down[n + 2])
            self.assertGreater(hull[n] / diamond, 4.0 * (1.0 - 1.0 / 27.0) - 0.02)
            self.assertLess(hull[n] / diamond, 6.5)

    def test_how_full_every_crocodilian_is(self) -> None:
        def one(name: str, *ratios: float) -> Any:
            hull = {region: 2.0 for region in tool.LISTED.values()}
            return tool.Listed(name, "crocodilian", hull, {region: 2.0 * ratio for region, ratio in zip(hull, ratios, strict=False)})

        found = tool.fullness([one("Alligator_mississippiensis", *[5.0] * 7), one("Caiman_crocodilus", *[1.0] * 7), one("A", 2.0, 0.5, 9.0), one("B", 8.0, 0.75, 4.0)])
        self.assertEqual(found["neck"], {"two": [5.0, 1.0], "all": [1.0, 3.5, 8.0], "places": [3, 1], "of": 4})
        self.assertEqual(found["trunk"], {"two": [5.0, 1.0], "all": [0.5, 0.875, 5.0], "places": [4, 3], "of": 4})
        self.assertEqual(found["foot"], {"two": [5.0, 1.0], "all": [1.0, 3.0, 5.0], "places": [2, 1], "of": 2})

    def test_each_bone_of_a_limb_has_its_own_hull(self) -> None:
        bones = {name: box((40.0 * n, 0.0, 0.0), (40.0 * n + 2.0, 3.0, 4.0))[0] for n, name in enumerate(name for own, _ in tool.LIMBS.values() for name in own)}
        limbs, hulls = tool.limbs_of(bones, 0)
        self.assertEqual({part: round(one, 6) for part, one in hulls.items()}, {part: 24.0 * len(own) for part, (own, _) in tool.LIMBS.items()})
        self.assertEqual([len(one) for one in limbs.values()], [8, 8, 8, 8, 40])

    def test_how_far_a_skin_is_and_on_which_side(self) -> None:
        z = np.linspace(-50.0, 50.0, 41)
        points, faces = tube(z, 20.0, 20.0, 20.0, around=96)
        some = np.array([[0.0, 17.0, 0.0], [0.0, -17.0, 3.0], [23.0, 0.0, 0.0], [-25.0, 0.0, 5.0]])
        asked = {"in": np.array([True, True, False, False]), "out": np.array([False, False, True, True])}
        got = tool.held(some, (points, coat.halved(faces)), asked, np.ones(4, bool))
        self.assertAlmostEqual(got["in"]["off"][0], 3.0, delta=0.1)
        self.assertAlmostEqual(got["in"]["side"], 3.0, delta=0.1)
        self.assertAlmostEqual(got["out"]["off"][0], 4.0, delta=0.1)
        self.assertAlmostEqual(got["out"]["off"][1], 4.8, delta=0.1)
        self.assertAlmostEqual(got["out"]["side"], -4.0, delta=0.1)
        self.assertAlmostEqual(got["all"]["side"], 0.0, delta=0.1)

    def test_the_room_in_a_hull_and_how_it_lies(self) -> None:
        # A box of 2 by 4 by 6 about (1, 2, 3), with corners inside it that are no corners of its hull.
        points = np.array([[x, y, z] for x in (0.0, 2.0) for y in (0.0, 4.0) for z in (0.0, 6.0)] + [[0.5, 0.5, 0.5], [0.6, 0.7, 0.5]])
        room, middle, spread = tailor.solid(points)
        self.assertAlmostEqual(room, 48.0)
        np.testing.assert_allclose(middle, [1.0, 2.0, 3.0], atol=1e-9)
        np.testing.assert_allclose(spread, np.diag([4.0, 16.0, 36.0]) / 12.0, atol=1e-9)
        # A pyramid's room is not about the middle of its corners: it lies a quarter of the way up.
        room, middle, spread = tailor.solid(np.array([[x, y, 5.0] for x in (-3.0, 3.0) for y in (-3.0, 3.0)] + [[0.0, 0.0, 13.0]]))
        self.assertAlmostEqual(room, 96.0)
        np.testing.assert_allclose(middle, [0.0, 0.0, 7.0], atol=1e-9)
        np.testing.assert_allclose(spread, np.diag([9.0 / 5.0, 9.0 / 5.0, 3.0 * 64.0 / 80.0]), atol=1e-9)

    def test_a_stretch_by_nearest_points_is_too_small_and_is_sized_again(self) -> None:
        points = np.random.default_rng(7).normal(size=(400, 3)) * [2.0, 3.0, 12.0]
        by = tailor.matrix(coat.about(np.array([0.0, 0.6, 0.8]), 25.0) @ np.diag([0.6, 0.8, 0.9]), np.array([4.0, 5.0, 6.0]))
        # The same bone of another kind has no corner at the same place, which is what makes it shrink.
        onto = tailor.moved(np.random.default_rng(8).normal(size=(400, 3)) * [2.0, 3.0, 12.0], by)
        found = tailor.stretched(points, onto, by)
        self.assertLess(np.linalg.det(found[:3, :3]), 0.93 * np.linalg.det(by[:3, :3]))
        again = tailor.sized(points, onto, found)
        self.assertAlmostEqual(tailor.solid(tailor.moved(points, again))[0] / tailor.solid(onto)[0], 1.0, delta=0.06)
        # Told by its own corners it is put back as it was, whatever size it was given, with the same turn.
        np.testing.assert_allclose(tailor.sized(points, tailor.moved(points, by), by @ np.diag([0.7, 0.7, 0.7, 1.0])), by, atol=1e-9)

    def test_far_from_any_corner_the_middle_of_a_face_counts(self) -> None:
        points = np.array([[-30.0, 0.0, -30.0], [30.0, 0.0, -30.0], [0.0, 0.0, 60.0]])
        got = tool.held(np.array([[0.0, 2.0, 0.0]]), (points, np.array([[0, 1, 2]])), {"on": np.array([True])}, np.ones(1, bool))
        self.assertAlmostEqual(got["on"]["off"][0], 2.0)

    @staticmethod
    def pair() -> tuple[Any, Any, Any]:
        """Two animals told by hand, the second's backbone bent to one side, its bones reaching farther with every vertebra, and a fit whose maps all differ."""
        number = np.arange(1.0, 41.0)
        line = np.column_stack([0.0 * number, 0.0 * number, -10.0 * number])
        turns = np.array([coat.about(np.array([0.0, 1.0, 0.0]), float(one)) for one in number])
        bent = np.cumsum(-10.0 * turns[:, :, 2], axis=0)
        one = tailor.Backbone(number, line, np.tile(np.eye(3), (40, 1, 1)), np.full((40, 3), 10.0))
        two = tailor.Backbone(number, bent, turns, 10.0 * np.column_stack([1.0 + 0.01 * number, 1.2 + 0.01 * number, 1.5 + 0.01 * number]))
        ball = np.random.default_rng(4).normal(size=(60, 3)) * [1.0, 2.0, 5.0]
        limbs = {part: ball * (1.0 + 0.1 * n) + [40.0, 0.0, -50.0 - 40.0 * n] for n, part in enumerate(tool.LIMBS)}
        first, second = (tool.Animal(told.line, told, told.line, limbs, {}) for told in (one, two))
        maps = {part: tailor.matrix(np.array([[0.9, 0.2, 0.0], [0.0, 0.7, 0.0], [0.1, 0.0, 1.1 + 0.05 * n]]), np.array([5.0 * n, 0.0, 1.0])) for n, part in enumerate(tool.LIMBS)}
        fit = tool.Fit(tailor.matrix(np.diag([0.7, 0.8, 0.9]), np.array([1.0, 2.0, 3.0])), tailor.along(one, two), maps, {"fore": tailor.mirror(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])), "hind": tailor.mirror(np.array([9.0, 0.0, 0.0]), np.array([0.8, 0.0, 0.6]))})
        return first, second, fit

    def test_the_first_guess_at_the_skull_and_the_mirrors_follow_a_bent_backbone(self) -> None:
        first, second, _ = self.pair()
        starts = []
        with mock.patch.object(tailor, "stretched", side_effect=lambda points, onto, start: starts.append(start) or start), mock.patch.object(tailor, "together", return_value=[(None, np.eye(4))] * len(tool.LIMBS)):
            fit = tool.fitted(first, second, -90.0, -300.0)
        head = np.array([[0.0, 0.0, 10.0], [4.0, 0.0, 6.0], [0.0, 5.0, 2.0]])
        np.testing.assert_allclose(tailor.moved(head, starts[0]), fit.back.at(head), atol=0.4)
        for name, at in (("fore", -90.0), ("hind", -300.0)):
            here, across = fit.back.frame(at)
            np.testing.assert_allclose(tailor.moved(np.array([here, here + across]), fit.mirrors[name]), [here, here - across], atol=1e-9)

    def test_how_bones_were_stretched_is_told_part_by_part(self) -> None:
        first, second, fit = self.pair()
        told = tool.lies(first, second, fit)
        for part, (least, most) in {"neck": (1, 9), "trunk": (10, 27), "tail": (28, 40)}.items():
            for way, base in (("up", 1.0), ("down", 1.2), ("side", 1.5)):
                self.assertAlmostEqual(told[part][way][0], base + 0.01 * least, delta=0.02)
                self.assertAlmostEqual(told[part][way][1], base + 0.01 * most, delta=0.02)
                self.assertLess(told[part][way][0], told[part][way][1])
        self.assertAlmostEqual(told["skull"]["long"], 0.9)
        self.assertAlmostEqual(told["skull"]["wide"], np.sqrt(0.56))

    def test_each_map_of_the_flesh(self) -> None:
        first, _, fit = self.pair()
        many = len(tool.PARTS)
        self.assertEqual(tool.PARTS, ("upper arm", "forearm", "thigh", "shank", "foot", "hand"))
        own = tool.cut(first, fit, "own", 0.5)
        self.assertEqual(len(own.maps), 1 + 2 * many)
        np.testing.assert_array_equal(own.maps[0], fit.skull)
        for n, part in enumerate(tool.PARTS):
            by = fit.limbs["forearm" if part == "hand" else part]
            np.testing.assert_array_equal(own.maps[1 + n], by)
            mirror = fit.mirrors["fore" if part in ("upper arm", "forearm", "hand") else "hind"]
            some = np.array([[-40.0, 3.0, -50.0], [-35.0, 1.0, -90.0]])
            np.testing.assert_allclose(tailor.moved(some, own.maps[1 + many + n]), tailor.moved(tailor.moved(some * [-1.0, 1.0, 1.0], by), mirror))
        by, bone = fit.limbs["thigh"], first.limbs["thigh"]
        axis = tool.axis_of(bone)
        along, across = tailor.stretches(by, axis)
        self.assertGreater(along - across, 0.2)
        for way, wanted in {"size": (0.5, 0.5), "long": (along, along), "girth": (along, across)}.items():
            np.testing.assert_allclose(tailor.stretches(tool.cut(first, fit, way, 0.5).maps[3], axis), wanted, err_msg=way)
            np.testing.assert_allclose(tailor.moved(bone.mean(axis=0)[None], tool.cut(first, fit, way, 0.5).maps[3]), tailor.moved(bone.mean(axis=0)[None], by), err_msg=way)

    def test_a_place_of_the_skin_is_mixed_by_its_shares(self) -> None:
        first, _, fit = self.pair()
        flesh = tool.cut(first, fit, "own", 0.5)
        some = np.array([[20.0, 4.0, -120.0], [30.0, 0.0, -130.0], [25.0, -6.0, -140.0]])
        shares = np.zeros((3, 1 + len(flesh.maps)))
        shares[0, 0] = 1.0
        shares[1, [0, 3, 4]] = 0.2, 0.5, 0.3
        shares[2, [2, 9]] = 0.6, 0.4
        got, spine = flesh.at(some, shares), fit.back.at(some)
        np.testing.assert_allclose(got[0], spine[0])
        np.testing.assert_allclose(got[1], 0.2 * spine[1] + 0.5 * tailor.moved(some[1:2], flesh.maps[2])[0] + 0.3 * tailor.moved(some[1:2], flesh.maps[3])[0])
        np.testing.assert_allclose(got[2], 0.6 * tailor.moved(some[2:], flesh.maps[1])[0] + 0.4 * tailor.moved(some[2:], flesh.maps[8])[0])

    def test_the_skeleton_for_the_pictures_has_both_sides(self) -> None:
        _, _, fit = self.pair()
        path = self.at / "bones.zip"
        shapes = {name: box((40.0 * n, 0.0, 0.0), (40.0 * n + 2.0, 3.0, 4.0)) for n, name in enumerate(("LFemur", "LForearm", "LSkull", "Neck"))}
        with zipfile.ZipFile(path, "w") as archive:
            for name, one in shapes.items():
                archive.writestr(f"Caiman/Bones/{name}.obj", obj(*one))
        points, faces = tool.skeleton(path, fit)
        self.assertEqual((len(points), len(faces)), (48, 72))
        self.assertAlmostEqual(coat.volume(points, faces), 6 * 24.0)
        self.assertEqual(sorted(faces.reshape(6, -1).min(axis=1).tolist()), [0, 8, 16, 24, 32, 40])
        for name, mirror in (("LFemur", "hind"), ("LForearm", "fore")):
            wanted = tailor.moved(shapes[name][0], fit.mirrors[mirror]).mean(axis=0)
            self.assertLess(min(np.linalg.norm(one.mean(axis=0) - wanted) for one in points.reshape(6, 8, 3)), 1e-6)

    def test_flesh_that_takes_four_times_the_room_is_twice_too_wide(self) -> None:
        self.assertAlmostEqual(tool.thinner(4.0), 0.5)

    def test_corners_told_twice_are_made_one(self) -> None:
        path = self.at / "twice.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("a/one.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\nf 4 5 6\n")
        with zipfile.ZipFile(path) as archive:
            points, faces = tool.surfaces(archive, "a/{}.obj", ["one"])["one"]
        self.assertEqual((len(points), len(faces)), (4, 2))
        self.assertEqual(sorted(map(sorted, points[faces][:, :, 0].tolist())), [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])

    def test_the_way_a_bone_is_longest(self) -> None:
        turn: Callable[[Any], Any] = lambda one: one @ coat.about(np.array([0.0, 0.0, 1.0]), 30.0).T
        way = tool.axis_of(turn(np.random.default_rng(1).normal(size=(500, 3)) * [9.0, 1.0, 2.0]))
        self.assertGreater(abs(float(way @ turn(np.array([1.0, 0.0, 0.0])))), 0.99)


if __name__ == "__main__":
    unittest.main()
