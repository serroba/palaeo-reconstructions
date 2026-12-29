"""Where a socket puts a joint, on made-up sockets whose centres are known beforehand.

A made-up socket is part of a sphere with a little roughness on it, so
the sphere that fits it, how much of all directions it fills and what
shifting the part does are all known. No deposit is read.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_socket as tool
from bones import fit, socket

# How rough a made-up surface is, as a share of its radius: enough that no two points lie equally far from a sphere.
ROUGH = 0.001
RADIUS = 0.15
LOOKING = cKDTree(socket.directions())


def patch(
    centre: Any,
    radius: float = RADIUS,
    polar: tuple[float, float] = (3.0, 75.0),
    round_: tuple[float, float] = (0.0, 360.0),
    rows: int = 24,
    around: int = 48,
    squash: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough: float = ROUGH,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Part of a sphere, or of a squashed one, about the upward axis: its corners and its triangles."""
    down = np.radians(np.linspace(polar[0], polar[1], rows + 1))[:, None]
    about = np.radians(np.linspace(round_[0], round_[1], around + 1))[None, :]
    out = np.stack([np.sin(down) * np.cos(about), np.cos(down) * np.ones_like(about), np.sin(down) * np.sin(about)], axis=2).reshape(-1, 3)
    far = radius * (1.0 + rough * np.random.default_rng(seed).uniform(-1.0, 1.0, len(out)))
    points = np.asarray(centre, dtype=np.float64) + far[:, None] * out * np.asarray(squash)
    faces = []
    for row in range(rows):
        for step in range(around):
            a, b = row * (around + 1) + step, (row + 1) * (around + 1) + step
            faces += [(a, a + 1, b), (a + 1, b + 1, b)]
    return points, np.array(faces, dtype=np.int64)


def plate(low: tuple[float, float, float], high: tuple[float, float, float], each: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """A flat plate standing across the body, between two corners that share one place along it."""
    up, across = np.meshgrid(np.linspace(low[1], high[1], each + 1), np.linspace(low[2], high[2], each + 1), indexing="ij")
    points = np.stack([np.full(up.size, low[0]), up.ravel(), across.ravel()], axis=1)
    faces = []
    for row in range(each):
        for step in range(each):
            a, b = row * (each + 1) + step, (row + 1) * (each + 1) + step
            faces += [(a, a + 1, b), (a + 1, b + 1, b)]
    return points, np.array(faces, dtype=np.int64)


def dense(points: np.ndarray, faces: np.ndarray, count: int = 6000) -> np.ndarray:
    return np.vstack([points, fit.spread(points, faces, count)])


def turn_about(axis: tuple[float, float, float], degrees: float) -> np.ndarray:
    line = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    skew = np.array([[0.0, -line[2], line[1]], [line[2], 0.0, -line[0]], [-line[1], line[0], 0.0]])
    out: np.ndarray = np.eye(3) + np.sin(np.radians(degrees)) * skew + (1 - np.cos(np.radians(degrees))) * (skew @ skew)
    return out


class Directions(unittest.TestCase):
    def test_they_are_one_long_and_spread_evenly(self) -> None:
        looks = socket.directions(2000)
        self.assertEqual(looks.shape, (2000, 3))
        np.testing.assert_allclose(np.linalg.norm(looks, axis=1), 1.0, atol=1e-12)
        # Evenly spread directions have their middle at nought and as many in any half as in the other.
        self.assertLess(float(np.linalg.norm(looks.mean(axis=0))), 1e-3)
        for axis in range(3):
            self.assertAlmostEqual(float((looks[:, axis] > 0).mean()), 0.5, delta=0.01)
        # No two are close together: the nearest other is never much nearer than an even spread puts it.
        near, _ = cKDTree(looks).query(looks, k=2)
        even = np.sqrt(4 * np.pi / 2000)
        self.assertGreater(float(near[:, 1].min()), 0.5 * even)
        self.assertLess(float(near[:, 1].max()), 1.5 * even)

    def test_there_is_at_least_one(self) -> None:
        self.assertEqual(socket.directions(1).shape, (1, 3))
        with self.assertRaises(ValueError):
            socket.directions(0)

    def test_the_ones_used_are_as_many_as_the_module_says(self) -> None:
        self.assertEqual(len(socket.directions()), socket.DIRECTIONS)


class Seen(unittest.TestCase):
    def test_a_place_sees_the_nearer_of_two_shells_and_not_the_one_behind_it(self) -> None:
        place = np.array([0.3, -0.2, 0.1])
        inner = place + 0.1 * socket.directions(9000)
        outer = place + 0.2 * socket.directions(9000)
        first = socket.seen(np.vstack([outer, inner]), place, LOOKING)
        self.assertTrue(bool((first >= len(outer)).all()))
        # One point at most for each direction, and nearly every direction holds one.
        self.assertEqual(len(first), len(np.unique(first)))
        self.assertLessEqual(len(first), socket.DIRECTIONS)
        self.assertGreater(len(first), 0.7 * socket.DIRECTIONS)

    def test_each_direction_keeps_its_nearest_point(self) -> None:
        looking = cKDTree(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]))
        points = np.array([[3.0, 0.1, 0.0], [2.0, -0.1, 0.0], [0.0, 5.0, 0.2], [-4.0, 0.0, 0.3], [-1.5, 0.2, 0.0], [0.1, 0.0, -7.0]])
        self.assertEqual(sorted(socket.seen(points, np.zeros(3), looking).tolist()), [1, 2, 4, 5])
        cell, far = socket.cells(points, np.zeros(3), looking)
        self.assertEqual(cell.tolist(), [0, 0, 2, 1, 1, 5])
        np.testing.assert_allclose(far, np.linalg.norm(points, axis=1))
        # From another place the same points lie in other directions.
        self.assertEqual(sorted(socket.seen(points, np.array([2.5, 0.0, 0.0]), looking).tolist()), [0, 1, 2, 5])

    def test_a_point_at_the_place_lies_in_no_direction(self) -> None:
        with self.assertRaises(ValueError) as refused:
            socket.seen(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), np.zeros(3), LOOKING)
        self.assertIn("lies in no direction", str(refused.exception))

    def test_how_much_of_all_directions_a_part_fills(self) -> None:
        whole = socket.directions(60000)
        self.assertGreater(socket.covered(whole, np.zeros(3), LOOKING), 0.99)
        self.assertAlmostEqual(socket.covered(whole[whole[:, 1] > 0], np.zeros(3), LOOKING), 0.5, delta=0.02)
        # A cap that reaches 60 degrees from its middle fills a quarter of all directions.
        self.assertAlmostEqual(socket.covered(whole[whole[:, 1] > 0.5], np.zeros(3), LOOKING), 0.25, delta=0.02)
        # Seen from elsewhere the same points fill less.
        self.assertLess(socket.covered(whole[whole[:, 1] > 0], np.array([0.0, -3.0, 0.0]), LOOKING), 0.1)


class Spheres(unittest.TestCase):
    def test_points_on_a_sphere_give_it_back(self) -> None:
        centre = np.array([0.4, -1.2, 0.7])
        points = centre + 0.31 * socket.directions(500)
        for found in (socket.squares(points), socket.nearest(points), socket.nearest(points, centre + 0.05)):
            np.testing.assert_allclose(found[0], centre, atol=1e-9)
            self.assertAlmostEqual(found[1], 0.31, places=9)

    def test_a_small_part_of_a_rough_sphere_is_fitted_by_distances_and_not_by_their_squares(self) -> None:
        centre = np.array([0.1, 0.2, 0.3])
        points, _ = patch(centre, polar=(3.0, 35.0), rough=0.01, seed=3)

        def left(found: tuple[np.ndarray, float]) -> float:
            return float(((np.linalg.norm(points - found[0], axis=1) - found[1]) ** 2).sum())

        by_squares, by_distance = socket.squares(points), socket.nearest(points)
        self.assertLess(left(by_distance), left(by_squares))
        # The two are not the same sphere, and neither is far from the one the points were made on.
        self.assertGreater(float(np.linalg.norm(by_squares[0] - by_distance[0])), 1e-6)
        for found in (by_squares, by_distance):
            self.assertLess(float(np.linalg.norm(found[0] - centre)), 0.02)
        # No sphere nearby leaves less than the one found by distances.
        for step in np.vstack([np.eye(3), -np.eye(3)]) * 1e-4:
            far = np.linalg.norm(points - (by_distance[0] + step), axis=1)
            self.assertGreater(float(((far - far.mean()) ** 2).sum()), left(by_distance))

    def test_a_sphere_wants_four_points(self) -> None:
        with self.assertRaises(ValueError):
            socket.nearest(np.eye(3))
        with self.assertRaises(ValueError):
            socket.sphere(np.eye(3))
        self.assertEqual(socket.FEWEST, 4)

    def test_points_that_are_no_part_of_the_sphere_are_left_out(self) -> None:
        centre = np.array([0.0, 1.0, 0.0])
        wall, _ = patch(centre, seed=1)
        strut, _ = plate((0.05, 0.9, -0.05), (0.05, 1.1, 0.05), each=10)
        points = np.vstack([wall, strut])
        found = socket.sphere(points, keep=0.8)
        self.assertTrue(found.settled)
        self.assertLess(float(np.linalg.norm(found.centre - centre)), 3e-4)
        self.assertAlmostEqual(found.radius, RADIUS, delta=3e-4)
        self.assertFalse(bool(found.kept[len(wall) :].any()))
        self.assertEqual(int(found.kept.sum()), fit.kept(len(points), 0.8))
        # What is told of each point is how far it lies from the sphere found, counted or not.
        np.testing.assert_allclose(found.off, np.abs(np.linalg.norm(points - found.centre, axis=1) - found.radius), atol=1e-12)
        self.assertLess(float(found.off[found.kept].max()), float(found.off[~found.kept].min()) + 1e-12)
        # With every point counted the strut pulls the sphere off.
        every = socket.sphere(points, keep=1.0)
        self.assertTrue(every.settled)
        self.assertEqual(every.rounds, 1)
        self.assertTrue(bool(every.kept.all()))
        self.assertGreater(float(np.linalg.norm(every.centre - centre)), 5e-3)

    def test_a_sphere_fitted_once_only_has_not_settled(self) -> None:
        wall, _ = patch(np.zeros(3), seed=1)
        strut, _ = plate((0.05, -0.1, -0.05), (0.05, 0.1, 0.05), each=10)
        points = np.vstack([wall, strut])
        once = socket.sphere(points, keep=0.8, rounds=1)
        self.assertFalse(once.settled)
        self.assertEqual(once.rounds, 1)
        self.assertTrue(bool(once.kept.all()))
        more = socket.sphere(points, keep=0.8, rounds=2)
        self.assertEqual(more.rounds, 2)
        self.assertEqual(int(more.kept.sum()), fit.kept(len(points), 0.8))
        with self.assertRaises(ValueError):
            socket.sphere(points, rounds=0)
        with self.assertRaises(ValueError):
            socket.sphere(points, keep=0.0)

    def test_at_least_four_points_are_counted_however_small_the_share(self) -> None:
        points = 0.2 * socket.directions(6) * (1.0 + 0.01 * np.arange(6))[:, None]
        self.assertEqual(int(socket.sphere(points, keep=0.1).kept.sum()), 4)


class Walls(unittest.TestCase):
    def setUp(self) -> None:
        self.centre = np.array([-0.77, 3.22, 0.02])
        front, faces = patch(self.centre, round_=(0.0, 180.0), around=24, seed=1)
        back, back_faces = patch(self.centre, round_=(180.0, 360.0), around=24, seed=2)
        far, far_faces = plate((self.centre[0] + 0.6, 3.0, -0.2), (self.centre[0] + 0.6, 3.4, 0.2))
        self.surfaces = [dense(front, faces), dense(back, back_faces), dense(far, far_faces, 500)]

    def test_a_place_inside_a_socket_is_moved_to_its_centre(self) -> None:
        found = socket.wall(self.surfaces, self.centre + np.array([0.012, -0.015, 0.008]), looking=LOOKING)
        self.assertTrue(found.settled)
        self.assertTrue(found.sphere.settled)
        self.assertLessEqual(found.turns, 3)
        # Of each direction's points the nearest is seen, so a rough wall is seen a little nearer than it was made.
        self.assertLess(float(np.linalg.norm(found.sphere.centre - self.centre)), 6e-4)
        self.assertAlmostEqual(found.sphere.radius, RADIUS, delta=6e-4)
        self.assertLess(found.strays, 3e-4)
        # The wall reaches 75 degrees from its middle: that share of all directions, less the fifth of the points left out.
        cap = (1 - np.cos(np.radians(75.0))) / 2
        self.assertAlmostEqual(found.covered, 0.8 * cap, delta=0.03)
        self.assertEqual(len(found.points), len(found.owner))
        self.assertEqual(len(found.points), len(found.sphere.kept))
        # Both halves of the wall are seen, about alike, and the plate beyond reach is not.
        seen = np.bincount(found.owner, minlength=3)
        self.assertEqual(int(seen[2]), 0)
        self.assertAlmostEqual(seen[0] / seen[:2].sum(), 0.5, delta=0.05)

    def test_what_stands_inside_the_socket_and_is_no_wall_does_not_pull_the_sphere(self) -> None:
        strut, faces = plate((self.centre[0] + 0.07, 3.26, -0.02), (self.centre[0] + 0.07, 3.32, 0.06))
        found = socket.wall([*self.surfaces, dense(strut, faces, 2000)], self.centre + 0.01, looking=LOOKING)
        self.assertTrue(found.settled)
        self.assertLess(float(np.linalg.norm(found.sphere.centre - self.centre)), 8e-4)
        counted = np.bincount(found.owner[found.sphere.kept], minlength=4)
        self.assertGreater(int(np.bincount(found.owner, minlength=4)[3]), 20)
        self.assertEqual(int(counted[3]), 0)

    def test_a_wall_beyond_reach_is_no_wall(self) -> None:
        with self.assertRaises(socket.NoWall):
            socket.wall(self.surfaces, self.centre, reach=0.1, looking=LOOKING)
        self.assertTrue(issubclass(socket.NoWall, ValueError))
        # A plate that stands just beyond reach changes nothing.
        near, nearer = socket.wall(self.surfaces, self.centre, reach=0.5, looking=LOOKING), socket.wall(self.surfaces, self.centre, looking=LOOKING)
        np.testing.assert_allclose(near.sphere.centre, nearer.sphere.centre, atol=1e-12)
        self.assertEqual(int(np.bincount(near.owner, minlength=3)[2]), 0)

    def test_a_reach_that_takes_in_what_stands_beyond_the_socket_lets_it_pull_the_place_away(self) -> None:
        # The reach is a choice that matters: the rule cannot tell a wall from another thing that fills a tenth of all directions.
        found = socket.wall(self.surfaces, self.centre, reach=0.8, looking=LOOKING)
        self.assertGreater(int(np.bincount(found.owner, minlength=3)[2]), 0)
        self.assertGreater(float(np.linalg.norm(found.sphere.centre - self.centre)), 0.05)

    def test_a_place_moved_once_only_has_not_settled(self) -> None:
        off = self.centre + np.array([0.02, 0.0, 0.0])
        once = socket.wall(self.surfaces, off, looking=LOOKING, turns=1)
        self.assertFalse(once.settled)
        self.assertEqual(once.turns, 1)
        self.assertEqual(once.strays, 0.0)
        twice = socket.wall(self.surfaces, off, looking=LOOKING, turns=2, after=0)
        self.assertTrue(twice.settled)
        self.assertEqual(twice.turns, 2)
        self.assertEqual(twice.strays, 0.0)
        # A place that starts at the centre has settled at once.
        there = socket.wall(self.surfaces, once.sphere.centre, looking=LOOKING)
        self.assertTrue(there.settled)
        self.assertEqual(there.turns, 1)

    def test_how_far_a_settled_place_strays_is_told(self) -> None:
        # A wall rough enough that what is seen changes with the place: the centre still moves a little once it has settled.
        rough, faces = patch(self.centre, rough=0.03, seed=5)
        found = socket.wall([dense(rough, faces, 20000)], self.centre + 0.01, looking=LOOKING, still=5e-3, after=6)
        self.assertTrue(found.settled)
        self.assertGreater(found.strays, 0.0)
        self.assertLess(found.strays, 0.02)

    def test_what_is_asked_of_a_wall_has_to_make_sense(self) -> None:
        for how in ({"reach": 0.0}, {"turns": 0}, {"after": -1}):
            with self.assertRaises(ValueError):
                socket.wall(self.surfaces, self.centre, looking=LOOKING, **how)

    def test_the_directions_are_made_when_none_are_handed_over(self) -> None:
        mine = socket.wall(self.surfaces, self.centre + 0.01)
        theirs = socket.wall(self.surfaces, self.centre + 0.01, looking=LOOKING)
        np.testing.assert_allclose(mine.sphere.centre, theirs.sphere.centre, atol=1e-12)


class Parts(unittest.TestCase):
    def test_the_points_under_a_carried_part_are_those_within_a_short_way_of_it(self) -> None:
        each = np.linspace(0.0, 0.1, 11)
        surface = np.array([[x, y, 0.0] for x in each for y in each])
        carried = np.array([[0.031, 0.052, 0.004], [0.083, 0.011, -0.003]])
        for near in (0.006, 0.0125, 0.021):
            far = np.linalg.norm(surface[:, None, :] - carried[None, :, :], axis=2).min(axis=1)
            got = socket.under(surface, carried, near)
            self.assertEqual(got.tolist(), np.flatnonzero(far < near).tolist())
            self.assertGreater(len(got), 0)
        self.assertEqual(len(socket.under(surface, carried + [0.0, 0.0, 1.0], 0.02)), 0)
        with self.assertRaises(ValueError):
            socket.under(surface, carried, 0.0)
        self.assertEqual(socket.NEAR, 0.02)

    @staticmethod
    def rings(centre: np.ndarray) -> np.ndarray:
        """Five rings of 96 points about the upward axis, none of them on an eighth of the way round."""
        about = np.radians(1.0 + 3.75 * np.arange(96))
        return np.vstack([centre + RADIUS * np.stack([np.sin(down) * np.cos(about), np.full(96, np.cos(down)), np.sin(down) * np.sin(about)], axis=1) for down in np.radians([30.0, 40.0, 50.0, 60.0, 70.0])])

    def test_a_part_is_cut_into_equal_wedges_round_the_line_through_its_middle(self) -> None:
        centre = np.array([1.0, 2.0, 3.0])
        points = self.rings(centre)
        which = socket.wedges(points, centre, 8)
        self.assertEqual(np.bincount(which, minlength=8).tolist(), [60] * 8)
        # A wedge is one stretch of the way round: its points lie within an eighth of a turn of each other.
        round_ = np.degrees(np.arctan2(points[:, 2] - centre[2], points[:, 0] - centre[0]))
        for k in range(8):
            mine = np.sort(round_[which == k])
            gaps = np.diff(np.concatenate([mine, [mine[0] + 360.0]]))
            self.assertGreater(float(gaps.max()), 360.0 - 45.0)
        self.assertEqual(np.bincount(socket.wedges(points, centre, 4), minlength=4).tolist(), [120] * 4)
        self.assertEqual(int(socket.wedges(points, centre, 2).max()), 1)

    def test_the_wedges_follow_the_part_and_not_the_frame(self) -> None:
        points = self.rings(np.zeros(3))
        turn = turn_about((1.0, 0.3, -0.2), 70.0)
        for count in (4, 8):
            which = socket.wedges(points @ turn.T, np.zeros(3), count)
            sizes = np.bincount(which, minlength=count)
            # However the part is turned, each wedge holds its share of every ring, give or take a point at each edge.
            self.assertLessEqual(int(np.abs(sizes - len(points) // count).max()), 10)
            # And two points of one wedge lie within that share of a turn about the part's own line.
            line = turn @ [0.0, 1.0, 0.0]
            for k in range(count):
                mine = points[which == k] @ turn.T
                flat = mine - np.outer(mine @ line, line)
                flat /= np.linalg.norm(flat, axis=1)[:, None]
                self.assertGreater(float((flat @ flat.T).min()), np.cos(np.radians(360.0 / count)) - 1e-9)

    def test_wedges_want_a_line_to_lie_round(self) -> None:
        ring = socket.directions(40)
        with self.assertRaises(ValueError):
            socket.wedges(np.vstack([ring, -ring]), np.zeros(3))
        with self.assertRaises(ValueError):
            socket.wedges(np.zeros((5, 3)), np.zeros(3))
        with self.assertRaises(ValueError):
            socket.wedges(ring + [0.0, 2.0, 0.0], np.zeros(3), 1)
        # A middle a little off the centre is enough of a line.
        self.assertEqual(len(socket.wedges(np.vstack([ring, -ring]) + [0.0, 1e-6, 0.0], np.zeros(3))), 80)
        self.assertEqual(socket.WEDGES, 8)

    def test_a_mirror_image_is_as_far_behind_the_plane_as_the_point_is_before_it(self) -> None:
        points = np.array([[1.0, 2.0, 0.5], [-3.0, 0.0, -0.25]])
        got = socket.mirrored(points, 0.1)
        np.testing.assert_allclose(got, [[1.0, 2.0, -0.3], [-3.0, 0.0, 0.45]])
        np.testing.assert_allclose(socket.mirrored(got, 0.1), points)
        np.testing.assert_allclose(points, [[1.0, 2.0, 0.5], [-3.0, 0.0, -0.25]])
        np.testing.assert_allclose(socket.mirrored(points[0], 0.0, across=0), [-1.0, 2.0, 0.5])


# A made-up model and a made-up scanned hip, for the tool.

MODEL_CENTRE = {"right": np.array([-0.77, 3.22, 0.02]), "left": np.array([-0.77, 3.22, -0.18])}
FILE_OFF = {"right": np.array([0.012, 0.004, -0.003]), "left": np.array([0.015, 0.009, 0.008])}
SCAN_RIGHT = np.array([0.66, 0.12, 0.17])
# The made-up scan's left side is its right side's mirror image, moved this far forward and up.
MOVED = np.array([0.03, 0.01, 0.0])
SCAN_CENTRE = {"right": SCAN_RIGHT, "left": SCAN_RIGHT * [1.0, 1.0, -1.0] + MOVED}
SMALL = {"SPREAD": 5000, "HIP_SPREAD": 30000, "MIRROR_SPREAD": 20000, "MIRRORED": 1500, "STARTS_ALONG": (-0.04, 0.0, 0.04), "STARTS_UP": (0.0,), "OUTSIDE": (0.05,), "MIRROR_KEEPS": (0.8,), "MAIN_ROW": 0}


def small() -> Any:
    """The tool's sizes made small enough for a made-up hip."""
    stack = contextlib.ExitStack()
    for name, value in SMALL.items():
        stack.enter_context(mock.patch.object(tool, name, value))
    return stack


def made() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Bones as the inventory writes them, each ilium as the hip join study laid it, and that study's table."""
    shapes: dict[str, Any] = {}
    joined: dict[str, Any] = {}
    join: dict[str, Any] = {}
    pubis, pubis_faces = plate((-0.17, 2.9, -0.3), (-0.17, 3.2, 0.14))
    shapes[f"{tool.PUBIS}.points"], shapes[f"{tool.PUBIS}.faces"] = pubis, pubis_faces
    hip, hip_faces, start = [], [], 0

    def add(points: np.ndarray, faces: np.ndarray) -> None:
        nonlocal start
        hip.append(points)
        hip_faces.append(faces + start)
        start += len(points)

    for name, side in tool.SIDES.items():
        centre = MODEL_CENTRE[name]
        ilium, faces = patch(centre, seed=10 + side.sign)
        ischium, ischium_faces = patch(centre, polar=(105.0, 140.0), round_=(150.0, 210.0), rows=8, around=12, seed=20 + side.sign)
        shapes[f"{side.ilium}.points"], shapes[f"{side.ilium}.faces"] = ilium, faces
        shapes[f"{side.ischium}.points"], shapes[f"{side.ischium}.faces"] = ischium, ischium_faces
        shapes[side.centre] = centre + FILE_OFF[name]
        shift = SCAN_CENTRE[name] - centre
        joined[side.laid] = ilium + shift
        join[name] = {"centre": {"carried": (centre + FILE_OFF[name] + shift).tolist()}}
    # The scan's right side: a roof that is the model's ilium again, finer, and a lump above it that is like itself no way round.
    roof, roof_faces = patch(SCAN_CENTRE["right"], rows=40, around=80, seed=30)
    lump, lump_faces = patch(SCAN_CENTRE["right"] + [0.1, 0.5, 0.02], radius=0.3, polar=(40.0, 120.0), round_=(20.0, 160.0), rows=30, around=60, squash=(1.0, 0.55, 0.4), seed=31)
    for points, faces in ((roof, roof_faces), (lump, lump_faces)):
        add(points, faces)
    for points, faces in ((roof, roof_faces), (lump, lump_faces)):
        add(points * [1.0, 1.0, -1.0] + MOVED, faces[:, ::-1])
    # Vertebrae: a bar along the body on the midline.
    bar = np.array([[x, y, z] for x in np.linspace(-0.05, 1.45, 76) for y in (0.5, 0.56) for z in (-0.02, 0.02)])
    bar_faces = np.array([[4 * k + a, 4 * k + b, 4 * k + c] for k in range(75) for a, b, c in ((0, 4, 1), (1, 4, 5), (2, 3, 6), (3, 7, 6))])
    add(bar, bar_faces)
    shapes[f"{tool.HIP}.points"], shapes[f"{tool.HIP}.faces"] = np.vstack(hip), np.vstack(hip_faces)
    return shapes, joined, join


class Told(unittest.TestCase):
    def test_lengths_are_told_in_centimetres(self) -> None:
        self.assertAlmostEqual(tool.cm(0.0123), 1.23)
        row = tool.cm(np.array([0.01, -0.5]))
        self.assertIsInstance(row, list)
        np.testing.assert_allclose(row, [1.0, -50.0], rtol=1e-12)
        self.assertIsInstance(tool.cm(np.float64(0.2)), float)

    def test_from_one_place_to_another_is_told_axis_by_axis(self) -> None:
        got = tool.between(np.array([1.0, 2.0, 3.0]), np.array([1.03, 1.96, 3.12]))
        self.assertEqual(list(got), ["along", "up", "across", "length"])
        for key, wanted in zip(got, (3.0, -4.0, 12.0, 13.0), strict=True):
            self.assertAlmostEqual(got[key], wanted, places=9)

    def test_the_farthest_of_some_centres(self) -> None:
        self.assertAlmostEqual(tool.farthest(np.zeros(3), [np.array([0.01, 0.0, 0.0]), np.array([0.0, -0.03, 0.04]), np.zeros(3)]), 5.0)
        self.assertAlmostEqual(tool.apart([0.0, 0.0, 0.1], np.array([0.0, 0.0, -0.2])), 0.3)

    def test_a_surface_as_points_is_its_corners_and_points_spread_over_it(self) -> None:
        points, faces = plate((0.2, 0.0, 0.0), (0.2, 1.0, 2.0), each=3)
        got = tool.cloud({"one.points": points, "one.faces": faces.astype(np.int32)}, "one", 400)
        self.assertEqual(len(got), len(points) + 400)
        np.testing.assert_allclose(got[: len(points)], points)
        np.testing.assert_allclose(got[:, 0], 0.2, atol=1e-12)
        self.assertTrue(bool(((got[:, 1] >= 0) & (got[:, 1] <= 1) & (got[:, 2] >= 0) & (got[:, 2] <= 2)).all()))
        # As many on each part as its area asks for.
        self.assertAlmostEqual(float((got[len(points) :, 2] < 1.0).mean()), 0.5, delta=0.08)

    def test_a_sphere_is_told_with_how_it_was_found(self) -> None:
        points, _ = patch(np.zeros(3), seed=1)
        found = socket.sphere(points, 0.8)
        got = tool.told(found)
        self.assertEqual(list(got), ["centre", "radius_m", "points", "counted", "off_cm", "fitted", "settled"])
        self.assertEqual((got["points"], got["counted"], got["fitted"], got["settled"]), (len(points), int(found.kept.sum()), found.rounds, True))
        self.assertAlmostEqual(got["off_cm"]["median"], 100 * float(np.median(found.off[found.kept])), places=12)
        self.assertAlmostEqual(got["off_cm"]["most"], 100 * float(found.off[found.kept].max()), places=12)
        self.assertLess(got["off_cm"]["most"], 100 * float(found.off[~found.kept].min()) + 1e-9)

    def test_a_part_is_shifted_six_ways(self) -> None:
        part = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        got = tool.shifts(part, 0.25)
        self.assertEqual([name for name, _ in got], ["-along", "+along", "-up", "+up", "-across", "+across"])
        for (_, moved), step in zip(got, ([-0.25, 0, 0], [0.25, 0, 0], [0, -0.25, 0], [0, 0.25, 0], [0, 0, -0.25], [0, 0, 0.25]), strict=True):
            np.testing.assert_allclose(moved - part, np.tile(step, (2, 1)))
        self.assertEqual(tool.SHIFT, 0.03)


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shapes, cls.joined, cls.join = made()
        cls.found = {name: tool.modelled(cls.shapes, side, LOOKING, 5000) for name, side in tool.SIDES.items()}

    def test_the_sphere_fitted_to_a_models_wall_is_the_one_it_was_made_on(self) -> None:
        for name in tool.SIDES:
            got, kept = self.found[name]
            with self.subTest(side=name):
                self.assertLess(float(np.linalg.norm(np.asarray(got["centre"]) - MODEL_CENTRE[name])), 4e-4)
                self.assertAlmostEqual(got["radius_m"], RADIUS, delta=4e-4)
                np.testing.assert_allclose(got["file_centre"], MODEL_CENTRE[name] + FILE_OFF[name])
                # From the file's centre to the sphere's is the way back to where the socket was made.
                for k, axis in enumerate(tool.AXES):
                    self.assertAlmostEqual(got["from_file_cm"][axis], -100 * FILE_OFF[name][k], delta=0.05)
                self.assertAlmostEqual(got["from_file_cm"]["length"], 100 * float(np.linalg.norm(FILE_OFF[name])), delta=0.05)
                self.assertTrue(got["settled"])
                self.assertLess(got["strays_cm"], 0.05)
                self.assertLess(got["squares_cm"], 0.05)
                np.testing.assert_allclose(kept["centre"], got["centre"])
                self.assertAlmostEqual(float(kept["radius"]), got["radius_m"])

    def test_which_bone_each_counted_point_is_of_is_told(self) -> None:
        for name in tool.SIDES:
            got, kept = self.found[name]
            with self.subTest(side=name):
                counts = got["counted_of"]
                self.assertEqual(list(counts), list(tool.PARTS))
                self.assertEqual(sum(counts.values()), got["counted"])
                self.assertEqual((counts["pubis"], got["seen_of"]["pubis"], got["nearest_cm_of"]["pubis"]), (0, 0, None))
                self.assertGreater(counts["ilium"], 5 * counts["ischium"])
                self.assertGreater(counts["ischium"], 10)
                self.assertEqual(got["seen_within_reach"], got["points"])
                # Every point seen is of one of the three bones, and what was left out of each lies further from the sphere than what was counted.
                self.assertEqual(sum(got["seen_of"].values()), got["points"])
                self.assertEqual(list(got["seen_of"]), list(tool.PARTS))
                for k, part in enumerate(tool.PARTS):
                    self.assertEqual(got["seen_of"][part], int((kept["owner"] == k).sum()))
                    self.assertGreaterEqual(got["seen_of"][part], counts[part])
                off = np.abs(np.linalg.norm(kept["wall"] - kept["centre"], axis=1) - float(kept["radius"]))
                for k, part in enumerate(tool.PARTS):
                    if got["seen_of"][part]:
                        self.assertAlmostEqual(got["nearest_cm_of"][part], 100 * float(off[kept["owner"] == k].min()), places=9)
                    else:
                        self.assertIsNone(got["nearest_cm_of"][part])
                self.assertLess(got["nearest_cm_of"]["ilium"], got["off_cm"]["median"])
                self.assertEqual(len(kept["wall"]), got["points"])
                self.assertEqual(int(kept["counted"].sum()), got["counted"])
                self.assertEqual(len(kept["part"]), counts["ilium"])
                for k, part in enumerate(tool.PARTS):
                    self.assertEqual(int((kept["counted"] & (kept["owner"] == k)).sum()), counts[part])
                # The share of directions filled is the counted points' share of the directions looked in.
                self.assertAlmostEqual(got["covered"], got["counted"] / socket.DIRECTIONS, delta=0.002)

    def test_a_whole_sphere_gives_one_centre_however_it_is_asked(self) -> None:
        for name in tool.SIDES:
            got, _ = self.found[name]
            with self.subTest(side=name):
                self.assertLess(got["ilium_alone"]["from_whole_cm"]["length"], 0.05)
                self.assertLess(got["as_the_scan_is_asked"]["from_whole_cm"]["length"], 0.05)
                self.assertEqual(list(got["as_the_scan_is_asked"]["shifted_cm"]), ["-along", "+along", "-up", "+up", "-across", "+across"])
                for way, moved in got["as_the_scan_is_asked"]["shifted_cm"].items():
                    self.assertLess(moved, 0.05)
                    self.assertAlmostEqual(got["as_the_scan_is_asked"]["follows"][way], moved / 3.0, places=12)
                self.assertEqual(got["settled_of_tried"], [len(tool.WALL_KEEPS) + len(tool.REACHES), len(tool.WALL_KEEPS) + len(tool.REACHES)])
                self.assertLess(got["farthest_cm"], 0.05)
                self.assertEqual([(row["share"], row["reach_m"]) for row in got["tried"]], [(keep, socket.REACH) for keep in tool.WALL_KEEPS] + [(socket.KEEP, reach) for reach in tool.REACHES])
                self.assertEqual(got["every_point_counted"]["share"], 1.0)

    def test_a_bone_that_is_seen_and_lies_off_the_sphere_is_told_as_seen_and_not_counted(self) -> None:
        shapes = dict(self.shapes)
        side = tool.SIDES["right"]
        # A small plate inside the socket, a little under its centre.
        shapes[f"{tool.PUBIS}.points"], shapes[f"{tool.PUBIS}.faces"] = plate((MODEL_CENTRE["right"][0] + 0.02, 3.13, 0.0), (MODEL_CENTRE["right"][0] + 0.02, 3.16, 0.04), each=6)
        got, _ = tool.modelled(shapes, side, LOOKING, 5000)
        self.assertGreater(got["seen_of"]["pubis"], 20)
        self.assertEqual(got["counted_of"]["pubis"], 0)
        self.assertGreater(got["nearest_cm_of"]["pubis"], 4.0)
        self.assertLess(float(np.linalg.norm(np.asarray(got["centre"]) - MODEL_CENTRE["right"])), 1e-3)

    def test_the_models_ilium_is_asked_only_under_its_counted_part(self) -> None:
        shapes = dict(self.shapes)
        side = tool.SIDES["left"]
        ilium, faces = shapes[f"{side.ilium}.points"], shapes[f"{side.ilium}.faces"]
        # A blade as large as the socket's wall, half a metre above it: part of the ilium and no part of the socket.
        blade, blade_faces = plate((MODEL_CENTRE["left"][0], 3.7, -0.5), (MODEL_CENTRE["left"][0], 4.1, 0.1), each=20)
        shapes[f"{side.ilium}.points"], shapes[f"{side.ilium}.faces"] = np.vstack([ilium, blade]), np.vstack([faces, blade_faces + len(ilium)])
        got, _ = tool.modelled(shapes, side, LOOKING, 5000)
        asked, plain = got["as_the_scan_is_asked"], self.found["left"][0]["as_the_scan_is_asked"]
        self.assertLess(asked["from_whole_cm"]["length"], 0.05)
        self.assertAlmostEqual(asked["radius_m"], RADIUS, delta=4e-4)
        # Only the wall is asked: its corners, and the share of the points spread over the ilium that fell on it and not on the blade.
        self.assertLess(asked["points"], 0.5 * (len(ilium) + len(blade) + 5000))
        self.assertAlmostEqual(asked["points"] / plain["points"], 0.42, delta=0.12)
        for moved in asked["shifted_cm"].values():
            self.assertLess(moved, 0.05)

    def test_one_other_way_of_asking_is_told_with_whether_it_settled(self) -> None:
        side = tool.SIDES["right"]
        surfaces = [tool.cloud(self.shapes, name, 5000) for name in side.bones()]
        file = np.asarray(self.shapes[side.centre])
        got = tool.attempt(surfaces, file, LOOKING, keep=0.7)
        self.assertEqual(list(got), ["share", "reach_m", "settled", "lost", "centre", "radius_m", "strays_cm"])
        self.assertEqual((got["share"], got["reach_m"], got["settled"], got["lost"]), (0.7, socket.REACH, True, False))
        self.assertLess(float(np.linalg.norm(np.asarray(got["centre"]) - MODEL_CENTRE["right"])), 5e-4)
        lost = tool.attempt(surfaces, file, LOOKING, reach=0.05)
        self.assertEqual((lost["settled"], lost["lost"], lost["centre"], lost["radius_m"], lost["strays_cm"]), (False, True, None, None, None))
        with mock.patch.object(socket, "wall", return_value=socket.Wall(socket.sphere(surfaces[0]), surfaces[0], np.zeros(len(surfaces[0]), dtype=np.int64), 0.2, 40, False, 0.0)):
            self.assertEqual((tool.attempt(surfaces, file, LOOKING)["settled"], tool.attempt(surfaces, file, LOOKING)["lost"]), (False, False))

    def test_a_wall_that_does_not_settle_stops_the_study(self) -> None:
        side = tool.SIDES["right"]
        whole = socket.sphere(tool.cloud(self.shapes, side.ilium, 500))
        with mock.patch.object(socket, "wall", return_value=socket.Wall(whole, np.zeros((len(whole.kept), 3)), np.zeros(len(whole.kept), dtype=np.int64), 0.2, 40, False, 0.0)), self.assertRaises(SystemExit) as stopped:
            tool.modelled(self.shapes, side, LOOKING, 500)
        self.assertIn("did not settle", str(stopped.exception))

    def test_the_sides_name_their_own_bones(self) -> None:
        self.assertEqual(list(tool.SIDES), ["right", "left"])
        self.assertEqual(tool.SIDES["right"].bones(), ("leg.ilium_R3.asc", "leg.pubis3.asc", "leg.ischium_R3.asc"))
        self.assertEqual(tool.SIDES["left"].bones(), ("leg.ilium_L3.asc", "leg.pubis3.asc", "leg.ischium_L3.asc"))
        self.assertEqual((tool.SIDES["right"].sign, tool.SIDES["left"].sign), (1, -1))
        self.assertEqual((tool.SIDES["right"].centre, tool.SIDES["left"].centre), ("centre.hip", "centre.hip_L"))
        self.assertEqual((tool.SIDES["right"].laid, tool.SIDES["left"].laid), ("laid.right.points", "laid.left.points"))


class Placed(unittest.TestCase):
    def test_a_placing_is_read_back_from_where_an_ilium_was_laid(self) -> None:
        shapes, _, _ = made()
        side = tool.SIDES["left"]
        mine = shapes[f"{side.ilium}.points"]
        asked = fit.Placing(turn_about((0.3, 1.0, -0.2), 7.0), np.array([1.4, -3.1, -0.2]))
        got = tool.placed(shapes, {side.laid: asked.put(mine)}, side)
        np.testing.assert_allclose(got.turn, asked.turn, atol=1e-9)
        np.testing.assert_allclose(got.shift, asked.shift, atol=1e-9)
        self.assertAlmostEqual(got.size, 1.0)

    def test_what_is_not_the_ilium_turned_and_shifted_is_refused(self) -> None:
        shapes, _, _ = made()
        side = tool.SIDES["right"]
        mine = shapes[f"{side.ilium}.points"]
        for laid, said in ((mine[:-1], "corner for corner"), (1.01 * mine, "turned and shifted"), (mine + np.where(np.arange(len(mine))[:, None] == 7, 1e-6, 0.0), "turned and shifted")):
            with self.subTest(said=said), self.assertRaises(SystemExit) as stopped:
                tool.placed(shapes, {side.laid: laid}, side)
            self.assertIn(said, str(stopped.exception))


class Scan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.centre = np.array([0.66, 0.12, 0.17])
        roof, faces = patch(cls.centre, rows=40, around=80, seed=30)
        cls.corners = len(roof)
        cls.hip = dense(roof, faces, 20000)
        # The part carried on to it: the middle of the roof, a millimetre off the surface.
        part, _ = patch(cls.centre, radius=RADIUS + 0.001, polar=(20.0, 60.0), rows=10, around=40, rough=0.0)
        cls.part = part
        cls.file = cls.centre + [-0.015, 0.004, 0.009]
        cls.own = cls.centre + [0.002, -0.001, 0.003]
        cls.got, cls.kept = tool.scanned(cls.hip, cls.corners, cls.part, cls.file, cls.own, LOOKING)

    def test_the_points_under_a_part_and_the_sphere_fitted_to_them(self) -> None:
        index, ball = tool.roofed(self.hip, self.part)
        self.assertEqual(index.tolist(), socket.under(self.hip, self.part).tolist())
        self.assertEqual(len(ball.kept), len(index))
        self.assertLess(float(np.linalg.norm(ball.centre - self.centre)), 3e-4)
        fewer, tight = tool.roofed(self.hip, self.part, near=0.005, keep=1.0)
        self.assertLess(len(fewer), len(index))
        self.assertTrue(bool(tight.kept.all()))
        with self.assertRaises(SystemExit) as stopped:
            tool.roofed(self.hip, self.part + [0.0, 1.0, 0.0])
        self.assertIn("no point of the bone lies under", str(stopped.exception))

    def test_a_roof_that_is_part_of_a_sphere_gives_its_centre(self) -> None:
        got = self.got
        self.assertLess(float(np.linalg.norm(np.asarray(got["roof"]["centre"]) - self.centre)), 3e-4)
        self.assertAlmostEqual(got["roof"]["radius_m"], RADIUS, delta=3e-4)
        self.assertEqual(got["roof"]["carried_part_points"], len(self.part))
        self.assertEqual(got["carried"], {"file_centre": self.file.tolist(), "socket_centre": self.own.tolist()})
        for key, start in (("from_carried_file_cm", self.file), ("from_carried_socket_cm", self.own)):
            for k, axis in enumerate(tool.AXES):
                self.assertAlmostEqual(got[key][axis], 100 * (self.centre - start)[k], delta=0.03)
            self.assertAlmostEqual(got[key]["length"], 100 * float(np.linalg.norm(self.centre - start)), delta=0.03)
        # The roof under a part that reaches from 20 to 60 degrees, and the short way further at each edge: from 12.4 to 67.6 degrees.
        self.assertAlmostEqual(got["roof"]["covered"], (np.cos(np.radians(12.4)) - np.cos(np.radians(67.6))) / 2, delta=0.02)
        self.assertLess(got["squares_cm"], 0.03)

    def test_everything_tried_is_listed_and_on_a_sphere_none_of_it_moves_the_centre(self) -> None:
        tried = self.got["tried"]
        kinds = [(row["kind"], row["what"]) for row in tried]
        self.assertEqual(
            kinds,
            [("share", keep) for keep in tool.KEEPS]
            + [("near", near) for near in tool.NEARS]
            + [("shifted", way) for way in ("-along", "+along", "-up", "+up", "-across", "+across")]
            + [("without", k) for k in range(socket.WEDGES)],
        )
        self.assertEqual(list(self.got["farthest_cm"]), ["share", "near", "shifted", "without"])
        for kind, most in self.got["farthest_cm"].items():
            self.assertLess(most, 0.05)
            self.assertAlmostEqual(most, max(row["from_used_cm"] for row in tried if row["kind"] == kind))
        centre = np.asarray(self.got["roof"]["centre"])
        for row in tried:
            self.assertAlmostEqual(row["from_used_cm"], 100 * float(np.linalg.norm(np.asarray(row["centre"]) - centre)), places=9)
            self.assertTrue(row["settled"])
        # The share and the short way used are among those tried, and give the centre used.
        for kind, what in (("share", socket.KEEP), ("near", socket.NEAR)):
            self.assertEqual(next(row["from_used_cm"] for row in tried if (row["kind"], row["what"]) == (kind, what)), 0.0)
        for k, axis in enumerate(tool.AXES):
            low, high = self.got["reach_cm"][axis]
            self.assertAlmostEqual(low, 100 * min(row["centre"][k] - centre[k] for row in tried))
            self.assertAlmostEqual(high, 100 * max(row["centre"][k] - centre[k] for row in tried))
            self.assertLessEqual(low, 0.0)
            self.assertGreaterEqual(high, 0.0)
        for way, share in self.got["follows"].items():
            self.assertAlmostEqual(share, next(row["from_used_cm"] for row in tried if row["what"] == way) / 3.0)
            self.assertLess(share, 0.02)

    def test_a_roof_that_is_no_part_of_a_sphere_gives_a_centre_that_follows_the_part(self) -> None:
        squashed, faces = patch(self.centre, rows=40, around=80, squash=(1.0, 0.85, 1.2), seed=30)
        hip = dense(squashed, faces, 20000)
        part = (self.part - self.centre) * [1.0, 0.85, 1.2] + self.centre
        got, _ = tool.scanned(hip, len(squashed), part, self.file, self.own, LOOKING)
        self.assertGreater(got["farthest_cm"]["shifted"], 1.0)
        self.assertGreater(max(got["follows"].values()), 0.3)
        self.assertGreater(got["farthest_cm"]["shifted"], 20 * self.got["farthest_cm"]["shifted"])
        # Each row is the sphere its name says: another share of the same points, the points within another distance, the roof with one wedge left out.
        index, ball = tool.roofed(hip, part)
        under = hip[index]
        wedge = socket.wedges(under, ball.centre)
        wanted = {("share", keep): socket.sphere(under, keep) for keep in tool.KEEPS}
        wanted.update({("near", near): tool.roofed(hip, part, near)[1] for near in tool.NEARS})
        wanted.update({("shifted", name): tool.roofed(hip, moved)[1] for name, moved in tool.shifts(part)})
        wanted.update({("without", k): socket.sphere(under[wedge != k]) for k in range(socket.WEDGES)})
        self.assertEqual([(row["kind"], row["what"]) for row in got["tried"]], list(wanted))
        for row in got["tried"]:
            found = wanted[(row["kind"], row["what"])]
            np.testing.assert_allclose(row["centre"], found.centre, atol=1e-9)
            self.assertAlmostEqual(row["radius_m"], found.radius, places=9)
        # And on a roof that is no sphere they are different spheres.
        for kind, least in (("share", 0.05), ("near", 0.05), ("without", 0.05), ("shifted", 1.0)):
            self.assertGreater(got["farthest_cm"][kind], least, kind)
        moved = [row["from_used_cm"] for row in got["tried"] if (row["kind"], row["what"]) not in (("share", socket.KEEP), ("near", socket.NEAR))]
        self.assertGreater(min(moved), 1e-4)
        self.assertGreater(got["squares_cm"], 0.01)
        # The sphere fitted by squares is fitted to the points counted, and to all of the points it would be another.
        self.assertAlmostEqual(got["squares_cm"], 100 * float(np.linalg.norm(socket.squares(under[ball.kept])[0] - ball.centre)), places=9)
        self.assertGreater(abs(got["squares_cm"] - 100 * float(np.linalg.norm(socket.squares(under)[0] - ball.centre))), 0.01)

    def test_a_roof_fills_only_the_directions_its_counted_points_lie_in(self) -> None:
        # A roof with a sixth of the way round missing, and in that sixth a ledge that stands 1.5 cm off the sphere: under the part, and left out of the fit.
        roof, faces = patch(self.centre, rows=40, around=80, round_=(0.0, 300.0), seed=30)
        ledge, ledge_faces = patch(self.centre, radius=RADIUS + 0.015, polar=(20.0, 60.0), round_=(304.0, 356.0), rows=20, around=14, seed=32)
        hip = np.vstack([dense(roof, faces, 20000), dense(ledge, ledge_faces, 2200)])
        got, kept = tool.scanned(hip, len(roof), self.part, self.file, self.own, LOOKING)
        band = (np.cos(np.radians(12.4)) - np.cos(np.radians(67.6))) / 2
        self.assertLess(float(np.linalg.norm(np.asarray(got["roof"]["centre"]) - self.centre)), 5e-4)
        self.assertAlmostEqual(got["roof"]["covered"], band * 300.0 / 360.0, delta=0.02)
        self.assertAlmostEqual(socket.covered(kept["roof"], np.asarray(got["roof"]["centre"]), LOOKING), band * 352.0 / 360.0, delta=0.02)

    def test_what_the_pictures_need_is_handed_over(self) -> None:
        kept = self.kept
        self.assertEqual(sorted(kept), ["centre", "corners", "counted", "file", "own", "part", "radius", "roof", "tried"])
        index, ball = tool.roofed(self.hip, self.part)
        counted = index[ball.kept]
        self.assertEqual(kept["corners"].tolist(), counted[counted < self.corners].tolist())
        self.assertGreater(len(kept["corners"]), 100)
        self.assertLess(int(kept["corners"].max()), self.corners)
        self.assertEqual(kept["tried"].shape, (len(self.got["tried"]), 3))
        np.testing.assert_allclose(kept["tried"], [row["centre"] for row in self.got["tried"]])
        np.testing.assert_allclose(kept["roof"], self.hip[index])
        self.assertEqual(int(kept["counted"].sum()), self.got["roof"]["counted"])
        self.assertEqual(len(kept["roof"]), self.got["roof"]["points"])


class Sides(unittest.TestCase):
    def test_the_long_axis_of_the_vertebrae_points_forward(self) -> None:
        turn = turn_about((0.0, 1.0, 0.0), -6.0)
        bar = np.array([[x, y, z] for x in np.linspace(0.0, 1.5, 61) for y in (0.5, 0.55) for z in (-0.02, 0.0, 0.02)]) @ turn.T
        wings = np.array([[0.7, 0.5, -0.4], [0.7, 0.5, 0.4]])
        line, at, middle = tool.long_axis(np.vstack([bar, wings]), half=0.3)
        self.assertAlmostEqual(middle, 0.0, places=9)
        np.testing.assert_allclose(line, turn @ [1.0, 0.0, 0.0], atol=1e-6)
        self.assertGreater(line[0], 0.0)
        np.testing.assert_allclose(at, bar.mean(axis=0), atol=1e-9)
        # Only what lies near the middle is counted, and the middle is midway between the two outermost corners.
        lop = np.vstack([bar, wings, [[0.7, 0.5, 1.0]]])
        self.assertAlmostEqual(tool.long_axis(lop, half=0.5)[2], 0.3, places=9)
        with self.assertRaises(SystemExit):
            tool.long_axis(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), half=0.1)
        self.assertEqual(tool.MIDLINE, 0.06)

    def test_how_far_a_line_is_from_square_to_an_axis(self) -> None:
        axis = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(tool.off_square(np.array([0.0, 0.0, 0.2]), np.array([0.0, 0.1, -0.2]), axis), 0.0)
        for degrees in (5.0, 11.6, 40.0):
            step = np.array([np.sin(np.radians(degrees)), 0.0, np.cos(np.radians(degrees))])
            self.assertAlmostEqual(tool.off_square(0.3 * step, np.zeros(3), axis), degrees, places=9)
            self.assertAlmostEqual(tool.off_square(np.zeros(3), 0.3 * step, axis), degrees, places=9)

    def test_two_sides_are_put_together_only_where_one_thing_was_tried_on_both(self) -> None:
        def row(kind: str, what: Any, across: float) -> dict[str, Any]:
            return {"kind": kind, "what": what, "centre": [0.0, 0.0, across]}

        scan = {
            "right": {"roof": {"centre": [0.0, 0.0, 0.17]}, "tried": [row("share", 0.6, 0.18), row("without", 0, 0.30)]},
            "left": {"roof": {"centre": [0.0, 0.0, -0.17]}, "tried": [row("share", 0.6, -0.16), row("without", 0, -0.40)]},
        }
        # The right side's two with the left as used, the left side's two with the right as used, and the two shares together.
        # The two wedges left out together would be 0.70 m.
        np.testing.assert_allclose(tool.widths_tried(scan), [0.35, 0.47, 0.33, 0.57, 0.34])

    def test_a_side_is_what_lies_further_out_than_so_far(self) -> None:
        points = np.array([[0.0, 0.0, z] for z in (-0.3, -0.1, 0.0, 0.05, 0.2, 0.4)])
        self.assertEqual(tool.side_of(points, 0.05, 1, 0.1)[:, 2].tolist(), [0.2, 0.4])
        self.assertEqual(tool.side_of(points, 0.05, -1, 0.1)[:, 2].tolist(), [-0.3, -0.1])
        self.assertEqual(tool.side_of(points, 0.05, -1, -0.03)[:, 2].tolist(), [-0.3, -0.1, 0.0, 0.05])


class Mirrored(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shapes, _, _ = made()
        cls.corners = np.asarray(cls.shapes[f"{tool.HIP}.points"])
        faces = np.asarray(cls.shapes[f"{tool.HIP}.faces"])
        cls.wide = np.vstack([cls.corners, fit.spread(cls.corners, faces, 20000)])
        cls.pairs = {"made": (SCAN_CENTRE["right"], SCAN_CENTRE["left"]), "off": (SCAN_CENTRE["right"] + [0.01, 0.0, 0.0], SCAN_CENTRE["left"] + [0.05, -0.02, 0.01])}
        with small():
            cls.row = tool.mirror_laid(cls.corners, cls.wide, 0.0, cls.pairs, 0.05, 0.8)

    def test_a_side_mirrored_and_laid_on_the_other_finds_how_the_other_was_moved(self) -> None:
        row = self.row
        self.assertEqual((row["outside_m"], row["share"], row["points"], row["startings"]), (0.05, 0.8, 1500, 3))
        self.assertEqual(row["settled"], 3)
        self.assertEqual(sum(count for count, _ in row["endings"]), 3)
        # The made-up side can be turned a little where it lies and lie as close: the turn is found to a couple of degrees, the centre's image to millimetres.
        self.assertLess(float(np.linalg.norm(row["turn_deg"])), 2.0)
        self.assertLess(row["apart_cm"]["median"], 0.5)
        made_ = row["made"]
        # The left side was made as the right side's mirror image moved 3 cm forward and 1 cm up.
        for axis, wanted in zip(tool.AXES, 100 * MOVED, strict=True):
            self.assertAlmostEqual(made_["image_ahead_cm"][axis], wanted, delta=0.25)
        np.testing.assert_allclose(made_["image"], SCAN_CENTRE["left"], atol=2.5e-3)
        self.assertLess(made_["left_from_image_cm"]["length"], 0.25)
        both = float(np.linalg.norm(SCAN_CENTRE["right"] - SCAN_CENTRE["left"]))
        for width in made_["apart_by_image_m"].values():
            self.assertAlmostEqual(width, both, delta=3e-3)
        self.assertEqual(list(made_["apart_by_image_m"]), ["right_and_its_image", "left_and_its_image"])

    def test_a_left_centre_that_is_not_the_rights_image_is_told_as_far_from_it(self) -> None:
        off = self.row["off"]
        # The right centre was put 1 cm forward and the left 5 cm forward, 2 cm down and 1 cm in: what is left is the difference.
        for axis, wanted in zip(tool.AXES, (4.0, -2.0, 1.0), strict=True):
            self.assertAlmostEqual(off["left_from_image_cm"][axis], wanted, delta=0.25)
        self.assertAlmostEqual(off["image_ahead_cm"]["along"], 3.0, delta=0.25)
        right, left = self.pairs["off"]
        self.assertAlmostEqual(off["apart_by_image_m"]["right_and_its_image"], float(np.linalg.norm(right - np.asarray(off["image"]))), places=12)
        self.assertNotAlmostEqual(off["apart_by_image_m"]["right_and_its_image"], off["apart_by_image_m"]["left_and_its_image"], places=3)
        # The left centre's image on the right side is the left centre taken back and mirrored.
        back = left - MOVED
        self.assertAlmostEqual(off["apart_by_image_m"]["left_and_its_image"], float(np.linalg.norm(left - back * [1.0, 1.0, -1.0])), delta=3e-3)

    def test_the_closest_ending_is_the_one_taken_and_every_starting_is_told(self) -> None:
        turn = turn_about((0.2, 1.0, 0.1), 3.0)
        first = fit.Fit(fit.Placing(turn, np.array([0.03, 0.01, -0.02])), 0.004, np.array([0.001, 0.002, 0.003, 0.004, 0.010]), 40, True)
        second = fit.Fit(fit.Placing(np.eye(3), np.array([0.08, 0.0, 0.0])), 0.006, np.array([0.02, 0.03]), 50, True)
        never = fit.Fit(fit.Placing(np.eye(3), np.array([0.5, 0.0, 0.0])), 0.001, np.array([0.0005]), 3000, False)
        right, left = self.pairs["off"]
        with small(), mock.patch.object(fit, "many", return_value=[second, never, first, first]):
            row = tool.mirror_laid(self.corners, self.wide, 0.0, self.pairs, 0.05, 0.8)
        self.assertEqual((row["startings"], row["settled"]), (4, 3))
        self.assertEqual([count for count, _ in row["endings"]], [2, 1])
        np.testing.assert_allclose([left_over for _, left_over in row["endings"]], [0.4, 0.6])
        np.testing.assert_allclose(row["turn_deg"], fit.about(turn), atol=1e-12)
        self.assertAlmostEqual(row["apart_cm"]["median"], 0.3)
        self.assertAlmostEqual(row["apart_cm"]["nine_in_ten"], 100 * float(np.quantile(first.apart, 0.9)))
        plain = right * [1.0, 1.0, -1.0]
        image = turn @ plain + first.placing.shift
        back = (turn.T @ (left - first.placing.shift)) * [1.0, 1.0, -1.0]
        told = row["off"]
        np.testing.assert_allclose(told["image"], image, atol=1e-12)
        for k, axis in enumerate(tool.AXES):
            self.assertAlmostEqual(told["image_ahead_cm"][axis], 100 * (image - plain)[k], places=9)
            self.assertAlmostEqual(told["left_from_image_cm"][axis], 100 * (left - image)[k], places=9)
        self.assertAlmostEqual(told["apart_by_image_m"]["right_and_its_image"], float(np.linalg.norm(right - image)), places=12)
        self.assertAlmostEqual(told["apart_by_image_m"]["left_and_its_image"], float(np.linalg.norm(left - back)), places=12)
        # The other ending would have put the image 8 cm forward of the plain one.
        self.assertGreater(abs(told["image_ahead_cm"]["along"] - 8.0), 1.0)

    def test_a_side_with_too_few_corners_is_refused(self) -> None:
        with small(), mock.patch.object(tool, "MIRRORED", 10**6), self.assertRaises(SystemExit) as stopped:
            tool.mirror_laid(self.corners, self.wide, 0.0, self.pairs, 0.05, 0.8)
        self.assertIn("too few corners", str(stopped.exception))

    def test_a_fit_that_never_settles_is_refused(self) -> None:
        with small(), mock.patch.object(tool, "STEPS", 1), self.assertRaises(SystemExit) as stopped:
            tool.mirror_laid(self.corners, self.wide, 0.0, self.pairs, 0.05, 0.8)
        self.assertIn("no fit of the mirrored side settled", str(stopped.exception))

    def test_the_least_and_the_most_over_the_rows(self) -> None:
        def row(ahead: float, left: float, far: float, widths: tuple[float, float]) -> dict[str, Any]:
            return {"one": {"image_ahead_cm": {"along": ahead}, "left_from_image_cm": {"along": left, "length": far}, "apart_by_image_m": {"right_and_its_image": widths[0], "left_and_its_image": widths[1]}}}

        got = tool.reach_of([row(1.2, 5.9, 6.3, (0.35, 0.39)), row(3.6, 3.4, 5.8, (0.33, 0.42)), row(2.5, 4.5, 6.4, (0.34, 0.40))], "one")
        self.assertEqual(got, {"image_ahead_cm": [1.2, 3.6], "left_ahead_of_image_cm": [3.4, 5.9], "left_from_image_cm": [5.8, 6.4], "apart_by_image_m": [0.33, 0.42]})


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shapes, cls.joined, cls.join = made()
        with small():
            cls.found, cls.kept = tool.study(cls.shapes, cls.joined, cls.join, 5000, 30000, 20000)

    def test_it_holds_a_plan_a_model_a_scan_and_both(self) -> None:
        self.assertEqual(list(self.found), ["plan", "model", "scan", "both"])
        for part in ("model", "scan"):
            self.assertEqual(list(self.found[part]), ["right", "left"])
        plan = self.found["plan"]
        self.assertEqual((plan["directions"], plan["reach_m"], plan["share"], plan["near_m"], plan["still_m"], plan["wedges"]), (6000, 0.3, 0.8, 0.02, 0.001, 8))
        self.assertEqual(plan["spread"], {"each_model_bone": 5000, "scanned_hip": 30000})
        self.assertEqual(plan["tried"], {"shares": [0.6, 0.7, 0.8, 0.9, 1.0], "nears_m": [0.01, 0.02, 0.03], "reaches_m": [0.25, 0.3, 0.35], "shift_m": 0.03})
        self.assertEqual(plan["mirrored"]["onto_spread"], 20000)
        self.assertEqual((plan["mirrored"]["margin_m"], plan["mirrored"]["steps"], plan["mirrored"]["same_m"], plan["mirrored"]["drawn_row"]), (0.03, 3000, 0.01, 0))

    def test_each_roof_gives_the_centre_its_side_was_made_on(self) -> None:
        for name in tool.SIDES:
            scan = self.found["scan"][name]
            with self.subTest(side=name):
                self.assertLess(float(np.linalg.norm(np.asarray(scan["roof"]["centre"]) - SCAN_CENTRE[name])), 5e-4)
                np.testing.assert_allclose(scan["carried"]["file_centre"], self.join[name]["centre"]["carried"], atol=1e-9)
                np.testing.assert_allclose(scan["carried"]["socket_centre"], np.asarray(self.found["model"][name]["centre"]) + SCAN_CENTRE[name] - MODEL_CENTRE[name], atol=1e-9)
                # The model's socket was carried to where the scan's roof was made: the two centres are one.
                self.assertLess(scan["from_carried_socket_cm"]["length"], 0.08)
                self.assertAlmostEqual(scan["from_carried_file_cm"]["length"], 100 * float(np.linalg.norm(FILE_OFF[name])), delta=0.08)

    def test_what_the_two_sides_say_together(self) -> None:
        both = self.found["both"]
        made_apart = float(np.linalg.norm(SCAN_CENTRE["right"] - SCAN_CENTRE["left"]))
        apart = both["apart_m"]
        self.assertAlmostEqual(apart["model_file"], float(np.linalg.norm(MODEL_CENTRE["right"] + FILE_OFF["right"] - MODEL_CENTRE["left"] - FILE_OFF["left"])), places=9)
        self.assertAlmostEqual(apart["model_sockets"], 0.2, delta=1e-3)
        self.assertAlmostEqual(apart["scan_roofs"], made_apart, delta=1e-3)
        self.assertAlmostEqual(apart["carried_sockets"], made_apart, delta=1e-3)
        self.assertAlmostEqual(apart["carried_file"], float(np.linalg.norm(np.asarray(self.join["right"]["centre"]["carried"]) - self.join["left"]["centre"]["carried"])), places=9)
        low, high = apart["scan_roofs_tried"]
        self.assertLessEqual(low, apart["scan_roofs"])
        self.assertGreaterEqual(high, apart["scan_roofs"])
        self.assertLess(high - low, 2e-3)
        self.assertAlmostEqual(both["left_ahead_cm"], 3.0, delta=0.08)
        self.assertAlmostEqual(both["left_higher_cm"], 1.0, delta=0.08)
        self.assertAlmostEqual(both["across_m"], 0.34, delta=1e-3)
        self.assertAlmostEqual(both["midway_from_middle_cm"], 0.0, delta=0.08)
        # The line between two centres 3 cm apart along the body and 34 cm across it, with the vertebrae straight along the body.
        self.assertAlmostEqual(both["off_square_deg"]["scan_roofs"], float(np.degrees(np.arcsin(0.03 / made_apart))), delta=0.6)
        self.assertEqual(list(both["off_square_deg"]), ["scan_roofs", "carried_file", "carried_sockets"])
        # Each pair of centres is set against the vertebrae by itself: the file's centres were made a little further out of step than the roofs'.
        line = np.asarray(both["long_axis"]["direction"])
        for key, name in (("carried_file", "file_centre"), ("carried_sockets", "socket_centre")):
            right, left = (np.asarray(self.found["scan"][side]["carried"][name]) for side in tool.SIDES)
            self.assertAlmostEqual(both["off_square_deg"][key], tool.off_square(right, left, line), places=9)
        self.assertGreater(both["off_square_deg"]["carried_file"], both["off_square_deg"]["scan_roofs"] + 0.3)
        self.assertAlmostEqual(both["off_square_deg"]["carried_sockets"], both["off_square_deg"]["scan_roofs"], delta=0.6)
        self.assertEqual(both["long_axis"]["half_width_m"], 0.06)
        self.assertGreater(both["long_axis"]["direction"][0], 0.99)

    def test_the_widest_and_the_narrowest_of_what_was_tried_are_found_from_every_row(self) -> None:
        scan = self.found["scan"]
        right, left = (np.asarray(scan[name]["roof"]["centre"]) for name in tool.SIDES)
        widths = [float(np.linalg.norm(np.asarray(row["centre"]) - left)) for row in scan["right"]["tried"]]
        widths += [float(np.linalg.norm(right - np.asarray(row["centre"]))) for row in scan["left"]["tried"]]
        widths += [float(np.linalg.norm(np.asarray(mine["centre"]) - yours["centre"])) for mine, yours in zip(scan["right"]["tried"], scan["left"]["tried"], strict=True) if mine["kind"] != "without"]
        self.assertAlmostEqual(self.found["both"]["apart_m"]["scan_roofs_tried"][0], min(widths), places=12)
        self.assertAlmostEqual(self.found["both"]["apart_m"]["scan_roofs_tried"][1], max(widths), places=12)

    def test_the_mirror_test_is_made_for_the_carried_centres_and_for_the_roofs(self) -> None:
        both = self.found["both"]
        self.assertEqual(len(both["mirrored"]), 1)
        row = both["mirrored"][0]
        self.assertEqual(list(both["mirrored_reach"]), ["carried_file", "scan_roofs"])
        for name in both["mirrored_reach"]:
            self.assertEqual(both["mirrored_reach"][name], tool.reach_of(both["mirrored"], name))
        self.assertAlmostEqual(row["scan_roofs"]["image_ahead_cm"]["along"], 3.0, delta=0.25)
        self.assertLess(row["scan_roofs"]["left_from_image_cm"]["length"], 0.3)
        # The file's two centres sit differently in their sockets, so the left one is not the right one's image.
        wanted = 100 * (FILE_OFF["left"] - FILE_OFF["right"] * [1.0, 1.0, -1.0])
        for axis, far in zip(tool.AXES, wanted, strict=True):
            self.assertAlmostEqual(row["carried_file"]["left_from_image_cm"][axis], far, delta=0.25)

    def test_what_the_pictures_need_is_kept(self) -> None:
        kept = self.kept
        for name in tool.SIDES:
            for key in ("wall", "counted", "owner", "centre", "radius", "file", "part"):
                self.assertIn(f"model.{name}.{key}", kept)
            for key in ("roof", "counted", "centre", "radius", "file", "own", "part", "corners", "tried"):
                self.assertIn(f"scan.{name}.{key}", kept)
            np.testing.assert_allclose(kept[f"scan.{name}.centre"], self.found["scan"][name]["roof"]["centre"])
            np.testing.assert_allclose(kept[f"scan.{name}.file"], self.found["scan"][name]["carried"]["file_centre"])
        np.testing.assert_allclose(kept["scan.image"], self.found["both"]["mirrored"][0]["carried_file"]["image"])
        np.testing.assert_allclose(kept["scan.roof_image"], self.found["both"]["mirrored"][0]["scan_roofs"]["image"])
        np.testing.assert_allclose(kept["scan.axis"], self.found["both"]["long_axis"]["direction"])
        self.assertEqual(kept["sides"].tolist(), ["right", "left"])

    def test_a_centre_that_is_not_the_hip_join_studys_stops_the_study(self) -> None:
        other = json.loads(json.dumps(self.join))
        other["left"]["centre"]["carried"][1] += 0.002
        with small(), self.assertRaises(SystemExit) as stopped:
            tool.study(self.shapes, self.joined, other, 5000, 30000, 20000)
        self.assertIn("the left centre as carried here is not the one", str(stopped.exception))
        self.assertEqual(tool.SAME, 5e-4)


SOURCE = {"what": "made up", "doi": "none", "paper": "none", "file": "made.zip", "bytes": 1, "licence": {"datacite": "none"}}


class Main(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        root = Path(cls.folder.name)
        shapes, joined, join = made()
        np.savez(root / "bones.npz", **shapes)
        np.savez(root / "joined.npz", **joined)
        found = {"version": "bones-v1", "sources": {"leg": {**SOURCE, "sha256": "aa"}, "tail": {**SOURCE, "sha256": "bb"}}}
        (root / "bones.json").write_text(json.dumps(found), encoding="utf-8")
        (root / "join.json").write_text(json.dumps({"version": "bones-v10", "source": {"leg": {"sha256": "aa"}, "tail": {"sha256": "bb"}}, **join}), encoding="utf-8")
        cls.root = root
        cls.asked = ["--shapes", str(root / "bones.npz"), "--joined", str(root / "joined.npz"), "--found", str(root / "bones.json"), "--join", str(root / "join.json")]
        cls.out, cls.kept = root / "out" / "socket.json", root / "kept" / "socket.npz"
        cls.said = cls.run_it(["--out", str(cls.out), "--kept", str(cls.kept)])

    @classmethod
    def run_it(cls, more: list[str]) -> str:
        heard = io.StringIO()
        with small(), contextlib.redirect_stdout(heard):
            tool.main([*cls.asked, *more])
        return heard.getvalue()

    def test_the_table_is_written_with_where_it_came_from(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(list(table), ["about", "version", "source", "plan", "model", "scan", "both"])
        self.assertEqual(table["version"], "bones-v13")
        self.assertEqual(table["about"], tool.ABOUT)
        self.assertEqual(list(table["source"]), ["leg", "tail", "tables", "laid"])
        self.assertEqual(table["source"]["leg"], {**SOURCE, "sha256": "aa"})
        self.assertEqual(table["source"]["tail"]["sha256"], "bb")
        self.assertEqual(table["source"]["tables"], {"found": "bones-v1", "join": "bones-v10"})
        self.assertEqual(table["source"]["laid"], "joined.npz")
        self.assertTrue(self.out.read_text(encoding="utf-8").endswith("}\n"))
        # Every number is written to six figures.
        self.assertEqual(table["both"]["apart_m"]["scan_roofs"], float(f"{table['both']['apart_m']['scan_roofs']:.6g}"))

    def test_what_it_says_is_what_the_table_holds(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        both, reach = table["both"], table["both"]["mirrored_reach"]["carried_file"]
        for wanted in (
            f"put the hip joints {both['apart_m']['scan_roofs']:.3f} m apart ({both['apart_m']['scan_roofs_tried'][0]:.3f} to {both['apart_m']['scan_roofs_tried'][1]:.3f} m over what was tried)",
            f"the carried centres are {both['apart_m']['carried_file']:.3f} m apart",
            f"the right roof's centre lies {table['scan']['right']['from_carried_file_cm']['length']:.1f} cm from the centre carried there and the left's {table['scan']['left']['from_carried_file_cm']['length']:.1f} cm",
            f"the left roof's centre is {both['left_ahead_cm']:.1f} cm ahead of the right's",
            f"{both['off_square_deg']['scan_roofs']:.1f}° from square",
            f"image {reach['image_ahead_cm'][0]:.1f} to {reach['image_ahead_cm'][1]:.1f} cm ahead of its plain mirror image",
            f"the left carried centre is {reach['left_ahead_of_image_cm'][0]:.1f} to {reach['left_ahead_of_image_cm'][1]:.1f} cm ahead of that image",
        ):
            self.assertIn(wanted, self.said)
        self.assertTrue(self.said.startswith("bones socket: "))
        self.assertNotIn("agrees with", self.said)

    def test_the_points_counted_are_written_for_the_pictures(self) -> None:
        with np.load(self.kept, allow_pickle=False) as kept:
            names = set(kept.files)
            self.assertIn("scan.right.corners", names)
            self.assertIn("model.left.wall", names)
            self.assertEqual(kept["sides"].tolist(), ["right", "left"])
            table = json.loads(self.out.read_text(encoding="utf-8"))
            np.testing.assert_allclose(kept["scan.left.centre"], table["scan"]["left"]["roof"]["centre"], rtol=1e-5)

    def test_a_saved_table_is_verified_and_a_changed_one_is_not(self) -> None:
        before = self.out.read_bytes()
        study, found = tool.study, []

        def once(*given: Any) -> Any:
            """The study run the first time it is asked for, from the files, and what that run found each time after."""
            if not found:
                found.append(study(*given))
            return found[0]

        # The saved table is held against the study run again. The two changed tables after it are held against what that same run found.
        with mock.patch.object(tool, "study", once):
            said = self.run_it(["--out", str(self.out), "--kept", str(self.root / "none.npz"), "--verify"])
            self.assertIn("agrees with socket.json", said)
            self.assertEqual(self.out.read_bytes(), before)
            self.assertFalse((self.root / "none.npz").exists())
            table = json.loads(before)
            table["scan"]["left"]["roof"]["radius_m"] *= 1.001
            other = self.root / "other.json"
            other.write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaises(SystemExit) as stopped:
                self.run_it(["--out", str(other), "--verify"])
            self.assertIn("the saved table is not what was found: scan.left.roof.radius_m", str(stopped.exception))
            # A figure that differs by less than a part in a hundred thousand is the same figure.
            table = json.loads(before)
            table["scan"]["left"]["roof"]["radius_m"] *= 1.000001
            other.write_text(json.dumps(table), encoding="utf-8")
            self.assertIn("agrees with other.json", self.run_it(["--out", str(other), "--verify"]))
        self.assertEqual(len(found), 1)
        self.assertEqual(tool.AGREES, 1e-5)

    def test_tables_of_other_archives_are_refused(self) -> None:
        for which in ("leg", "tail"):
            join = json.loads((self.root / "join.json").read_text(encoding="utf-8"))
            join["source"][which]["sha256"] = "zz"
            other = self.root / f"join-{which}.json"
            other.write_text(json.dumps(join), encoding="utf-8")
            asked = [str(other) if one == str(self.root / "join.json") else one for one in self.asked]
            with small(), self.assertRaises(SystemExit) as stopped:
                tool.main([*asked, "--out", str(self.root / "never.json"), "--verify"])
            self.assertIn("was not written from the archives the inventory read", str(stopped.exception))

    def test_the_tool_reads_and_writes_where_the_study_keeps_its_files(self) -> None:
        args = tool.arguments([])
        root = Path(tool.__file__).resolve().parents[1]
        self.assertEqual(args.shapes, root / "build" / "bones" / "v1" / "bones.npz")
        self.assertEqual(args.joined, root / "build" / "bones" / "v10" / "joined.npz")
        self.assertEqual(args.found, root / "docs" / "bones" / "v1" / "bones.json")
        self.assertEqual(args.join, root / "docs" / "bones" / "v10" / "join.json")
        self.assertEqual(args.out, root / "docs" / "bones" / "v13" / "socket.json")
        self.assertEqual(args.kept, root / "build" / "bones" / "v13" / "socket.npz")
        self.assertFalse(args.verify)
        self.assertTrue(tool.arguments(["--verify"]).verify)


if __name__ == "__main__":
    unittest.main()
