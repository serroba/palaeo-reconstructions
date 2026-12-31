"""A scan that was cut up and set straight, put back as it lay, on made-up solids whose corners lie on a made-up grid."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation
from trimesh.remesh import subdivide

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_mend as tool
from bones import mend

VOXEL = tool.VOXEL
STILL = np.eye(3)


def turned(*degrees: float) -> Any:
    return Rotation.from_euler("xyz", degrees, degrees=True).as_matrix()


def solid(planes: Any, inner: Any, fine: int = 4) -> tuple[Any, Any]:
    """The solid on the inside of some planes, (a way out, how far out), with each of its triangles cut into four so many times. Two solids that share a face share the corners along its edge."""
    planes = np.array([[*np.array(way) / np.linalg.norm(way), -far / np.linalg.norm(way)] for way, far in planes], dtype=float)
    corners = HalfspaceIntersection(planes, np.array(inner, dtype=float)).intersections
    corners = corners[np.unique(np.round(corners, 6), axis=0, return_index=True)[1]]
    hull = ConvexHull(corners)
    faces = hull.simplices.astype(np.int64)
    a, b, c = (corners[faces[:, n]] for n in range(3))
    inwards = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inwards] = faces[inwards][:, ::-1]
    for _ in range(fine):
        corners, faces = subdivide(corners, faces)
    return np.asarray(corners, dtype=float), np.asarray(faces, dtype=np.int64)


def dealt(low: Any, high: Any, count: int, seed: int) -> Any:
    """Corners of a scan's voxels, dealt at random between two places."""
    some = np.random.default_rng(seed)
    return np.column_stack([some.integers(np.ceil(low[n] / VOXEL[n]), np.floor(high[n] / VOXEL[n]) + 1, count) for n in range(3)]) * VOXEL


def published(points: Any, faces: Any, some: Any, turn: Any, move: Any) -> tool.Piece:
    """A piece as it lay, with some corners of the scan's voxels in it, turned and moved as its authors would have."""
    return tool.Piece(np.concatenate([points, some]) @ turn.T + move, faces)


def back(turn: Any, move: Any) -> tuple[Any, Any]:
    """What takes a piece back that was turned and moved so."""
    return turn.T, -turn.T @ np.array(move)


def blob() -> Any:
    """The corners of the voxels on the outside of an uneven ball."""
    n = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in (13, 13, 40)], indexing="ij"), axis=-1).reshape(-1, 3)
    at = n * VOXEL
    far = np.linalg.norm(at / [9.0, 7.0, 8.0], axis=1) + 0.05 * np.sin(at[:, 0]) * np.cos(0.7 * at[:, 2])
    return at[np.abs(far - 1.0) < 0.03]


class Grid(unittest.TestCase):
    def test_a_turned_grid_is_read(self) -> None:
        turn, points = turned(20.0, -35.0, 50.0), blob()
        grid = mend.read_grid(points @ turn.T + [3.0, 4.0, 5.0], VOXEL)
        self.assertGreater(grid.beats.min(), 0.99)
        self.assertLess(min(mend.angle(one @ turn.T) for one in (grid.turn @ way for way in mend.alike())), 0.01)

    def test_corners_that_lie_on_no_grid_are_refused(self) -> None:
        points = np.random.default_rng(1).uniform(-8.0, 8.0, (4000, 3))
        with patch.object(mend, "TRIES", 1), patch.object(mend, "WAYS", 2000), self.assertRaises(ValueError):
            mend.read_grid(points, VOXEL)

    def test_the_reading_with_the_strongest_weakest_wave_is_kept(self) -> None:
        beats = iter([[0.9, 0.05], [0.4, 0.15], [0.5, 0.1]])
        with patch.object(mend, "TRIES", 3), patch.object(mend, "looked_for", side_effect=lambda *_: mend.Grid(STILL, np.array(next(beats)))), self.assertRaises(StopIteration):
            # None of the three is strong enough, so all are asked and the best is not returned as if it were read.
            for _ in range(2):
                with contextlib.suppress(ValueError):
                    mend.read_grid(np.zeros((1, 3)), VOXEL)
        good = iter([[0.9, 0.05], [0.4, 0.3], [0.9, 0.9]])
        with patch.object(mend, "looked_for", side_effect=lambda *_: mend.Grid(STILL, np.array(next(good)))):
            self.assertEqual(mend.read_grid(np.zeros((1, 3)), VOXEL).beats.tolist(), [0.4, 0.3])

    def test_the_strongest_ways_that_are_apart_are_kept(self) -> None:
        asked = np.array([[1.0, 0.0, 0.0], [-0.999, 0.0447, 0.0], [0.0, 1.0, 0.0], [0.05, 0.99875, 0.0], [0.0, 0.0, 1.0]])
        kept = mend.picked(asked, np.array([5.0, 4.0, 1.0, 3.0, 2.0]))
        np.testing.assert_allclose(kept, asked[[0, 3, 4]])
        with patch.object(mend, "KEPT", 2):
            self.assertEqual(len(mend.picked(asked, np.arange(5.0))), 2)

    def test_the_eight_turns_lay_a_grid_on_itself(self) -> None:
        every = mend.alike()
        self.assertEqual(len({tuple(np.round(one, 6).ravel()) for one in every}), 8)
        waves = {tuple(one) for one in mend.WAVES} | {tuple(-one) for one in mend.WAVES}
        for one in every:
            self.assertAlmostEqual(float(np.linalg.det(one)), 1.0)
            self.assertEqual({tuple(np.round(wave @ one)) for wave in waves}, waves)

    def test_a_piece_is_turned_onto_anothers_grid(self) -> None:
        one, other = mend.Grid(turned(10.0, 20.0, 30.0), np.ones(7)), mend.Grid(turned(-40.0, 5.0, 12.0), np.ones(7))
        for turn, way in zip(mend.laid(one, other), mend.alike(), strict=True):
            np.testing.assert_allclose(turn @ one.turn, other.turn @ way, atol=1e-12)

    def test_the_least_move_that_falls_in_step(self) -> None:
        turn, points = turned(15.0, 25.0, -10.0), blob()
        grid, off = mend.Grid(turn, np.ones(7)), np.array([0.2, -0.15, 0.07])
        first, second = points[points[:, 0] < 0.0] @ turn.T, points[points[:, 0] > 0.0] @ turn.T
        step, agree = mend.in_step(first + turn @ off, second, grid, VOXEL, 0.8)
        np.testing.assert_allclose(step, -turn @ off, atol=1e-6)
        self.assertGreater(agree, 0.999)
        self.assertGreater(mend.keeps_step(first, second, grid, VOXEL), 0.999)
        self.assertLess(mend.keeps_step(first + turn @ off, second, grid, VOXEL), 0.7)

    def test_the_moves_that_keep_step(self) -> None:
        moves = mend.steps(VOXEL, 1.3)
        self.assertEqual(moves[0].tolist(), [0.0, 0.0, 0.0])
        size = np.linalg.norm(moves, axis=1)
        self.assertGreater(np.diff(size).min(), -1e-9)
        self.assertLess(size.max(), 1.3 + 1e-9)
        have = {tuple(np.round(one, 3)) for one in moves}
        self.assertTrue({(0.904, 0.0, 0.0), (0.0, -0.904, 0.3), (0.0, 0.0, 1.2), (0.452, 0.452, 0.0)} <= have)
        self.assertFalse({(0.452, 0.0, 0.0), (0.0, 0.0, 0.15)} & have)

    def test_corners_that_fall_on_each_other_are_counted(self) -> None:
        other = dealt((-5, -5, -5), (5, 5, 5), 300, 2)
        other = np.unique(other, axis=0)
        one = np.concatenate([other[:40] - [0.904, 0.0, 0.3], [[50.0, 0.0, 0.0]]])
        moves = np.array([[0.0, 0.0, 0.0], [0.904, 0.0, 0.3], [0.1, 0.1, 0.1]])
        count = mend.matched(one, other, moves)
        self.assertEqual(int(count[1]), 40)
        self.assertLess(int(count[0]), 40)
        self.assertEqual(int(count[2]), 0)
        for some in ((np.zeros((0, 3)), other), (one, np.zeros((0, 3)))):
            self.assertEqual(mend.matched(*some, moves).tolist(), [0, 0, 0])


# Two pieces of one uneven body, cut by one oblique face.
SIDES = [((1.0, 0.1, 0.05), 9.0), ((-1.0, 0.0, 0.2), 8.0), ((0.1, 0.0, 1.0), 6.0), ((0.0, 0.15, -1.0), 7.0), ((0.7, 0.0, 0.7), 6.0)]
SLANT = np.array([0.3, 1.0, 0.25])
UPPER = [*SIDES, ((0.1, 1.0, 0.0), 14.0), (-SLANT, 0.5)]
LOWER = [*SIDES, ((0.0, -1.0, 0.1), 22.0), (SLANT, -0.5)]


class Cuts(unittest.TestCase):
    def test_the_face_of_a_cut_and_its_edge(self) -> None:
        points, faces = solid(UPPER, (0.0, 6.0, 0.0))
        found = mend.cut_faces(points, faces, 1.0, 12)
        self.assertEqual(len(found), 7)
        way = -SLANT / np.linalg.norm(SLANT)
        cut = max(found, key=lambda one: float(one.way @ way))
        np.testing.assert_allclose(cut.way, way, atol=1e-9)
        on = mend.corners(points, faces, cut)
        np.testing.assert_allclose(on @ SLANT, -0.5, atol=1e-6)
        self.assertEqual(len(mend.cut_faces(points, faces, 1.0, 3)), 3)
        self.assertEqual(len(mend.cut_faces(points, faces, cut.area + 1e-6, 12)), sum(one.area > cut.area + 1e-6 for one in found))
        edge = mend.rim(points, faces, cut)
        np.testing.assert_allclose(edge @ SLANT, -0.5, atol=1e-6)
        self.assertLess(np.linalg.norm(np.diff(edge, axis=0), axis=1).max(), 0.151)
        # The edge goes once round the face: what is inside it, by the triangles from its middle, is the face.
        spokes = edge - edge.mean(axis=0)
        self.assertAlmostEqual(float(np.linalg.norm(np.cross(spokes, np.roll(spokes, -1, axis=0)), axis=1).sum()) / 2.0, cut.area, delta=0.01 * cut.area)
        with self.assertRaises(ValueError):
            mend.rim(points, faces, mend.Face(np.ones(len(faces), dtype=bool), 1.0, way, way))

    def test_the_longer_edge_of_a_face_with_a_hole(self) -> None:
        round_ = np.array([[-1.0, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]])
        points = np.concatenate([round_, 5.0 * round_])
        faces = np.array([one for n in range(4) for one in ((n, 4 + n, 4 + (n + 1) % 4), (n, 4 + (n + 1) % 4, (n + 1) % 4))])
        edge = mend.rim(points, faces, mend.Face(np.ones(8, dtype=bool), 96.0, np.array([0.0, 1.0, 0.0]), np.zeros(3)))
        np.testing.assert_allclose(np.abs(edge).max(axis=1), 5.0)
        self.assertEqual(len(edge), int(np.ceil(40.0 / 0.15)))

    def test_the_band_beside_a_cut(self) -> None:
        points, faces = solid(UPPER, (0.0, 6.0, 0.0))
        cut = max(mend.cut_faces(points, faces, 1.0, 12), key=lambda one: float(one.way @ -SLANT))
        on = mend.corners(points, faces, cut)
        near, far = on[0] + [0.0, 0.4, 0.0], on[0] + [0.0, 5.0, 0.0]
        band = mend.beside(np.concatenate([points, [near, far]]), faces, [cut])
        self.assertTrue((np.abs(band - near).max(axis=1) < 1e-12).any())
        self.assertFalse((np.abs(band - far).max(axis=1) < 1e-12).any())
        self.assertGreaterEqual(len(band), len(on) + 1)

    def test_a_face_is_moved_onto_another(self) -> None:
        points, faces = solid(UPPER, (0.0, 6.0, 0.0))
        cut = max(mend.cut_faces(points, faces, 1.0, 12), key=lambda one: float(one.way @ -SLANT))
        there, turn = mend.corners(points, faces, cut), turned(0.0, 40.0, 0.0)
        here = (there - [1.0, 2.0, 3.0]) @ turn
        # From nearer than the places are apart. From further off it may stop short, and the grid and the corners take it from there.
        move, far = mend.moved_on(here, there, turn, np.array([0.9, 2.1, 3.15]))
        np.testing.assert_allclose(move, [1.0, 2.0, 3.0], atol=1e-3)
        self.assertLess(far.max(), 1e-3)
        # Half of a face lies on the whole of it, and not the other way round.
        some = there[there[:, 0] < 0.0]
        self.assertLess(mend.moved_on(some, there, STILL, np.array([0.05, 0.0, 0.0]), both=False)[1].max(), 0.1)
        self.assertGreater(mend.moved_on(some, there, STILL, np.array([0.05, 0.0, 0.0]))[1].max(), 1.0)

    def test_a_place_is_held_to_one_that_faces_it(self) -> None:
        one = mend.Dots(np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        other = mend.Dots(np.array([[0.1, 0.0, 0.0], [2.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
        far, which = mend.nearest_facing(one, other)
        self.assertEqual(which.tolist(), [1])
        self.assertAlmostEqual(float(far[0]), 2.0)

    def test_places_are_as_thick_everywhere_on_a_face(self) -> None:
        points = np.array([[0.0, 0, 0], [9, 0, 0], [9, 0, 9], [0, 0, 9], [9.0, 0, 9], [9.0, 0, 10.0], [8.0, 0.0, 10.0]])
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
        dots = mend.dotted(points, faces, [mend.Face(np.ones(3, dtype=bool), 1.0, np.zeros(3), np.zeros(3))], 2000)
        self.assertEqual(len(dots.at), 2000)
        self.assertLess(float((dots.at[:, 2] > 9.0).mean()), 0.03)
        # These triangles go round so that they face down.
        np.testing.assert_allclose(dots.way, np.tile([0.0, -1.0, 0.0], (2000, 1)))
        over = dots.moved(turned(180.0, 0.0, 0.0), np.array([0.0, 3.0, 0.0]))
        np.testing.assert_allclose(over.way[:, 1], 1.0)
        np.testing.assert_allclose(over.at[:, 1], 3.0, atol=1e-9)

    def test_a_piece_covers_the_face_it_was_cut_from(self) -> None:
        def flat(up: float, seed: int) -> mend.Dots:
            some = np.random.default_rng(seed).uniform([0.0, 0.0, 0.0], [10.0, 0.0, 6.0], (700, 3))
            return mend.Dots(some, np.tile([0.0, up, 0.0], (700, 1)))

        found = mend.together(flat(-1.0, 0), {"one": flat(1.0, 1)}, {"one": np.array([2.0, 0.3, 0.2])}, ["one"])
        # Each of its places lies on the face from further off too, and only the face's own places draw it on.
        self.assertLess(np.linalg.norm(found.moves["one"]), 0.4)
        self.assertLess(found.off, 0.25)
        still = mend.together(flat(-1.0, 0), {"one": flat(1.0, 1)}, {"one": np.array([2.0, 0.3, 0.2])}, [])
        self.assertEqual(still.moves["one"].tolist(), [2.0, 0.3, 0.2])

    def test_the_turn_and_move_between_two_sets_of_places(self) -> None:
        points, turn = np.random.default_rng(3).normal(size=(30, 3)), turned(100.0, 20.0, -70.0)
        found, move = mend.rigid(points, points @ turn.T + [4.0, 5.0, 6.0])
        np.testing.assert_allclose(found, turn, atol=1e-12)
        np.testing.assert_allclose(move, [4.0, 5.0, 6.0], atol=1e-12)
        self.assertAlmostEqual(mend.angle(turned(0.0, 0.0, 33.0)), 33.0)

    def test_the_edge_alone_tells_the_turn(self) -> None:
        points, faces = solid(UPPER, (0.0, 6.0, 0.0))
        cut = max(mend.cut_faces(points, faces, 1.0, 12), key=lambda one: float(one.way @ -SLANT))
        edge, turn = mend.rim(points, faces, cut), turned(30.0, 80.0, -20.0)
        found, off, other = mend.by_rim((edge - 1.0) @ turn, -cut.way @ turn, edge, cut.way, rolls=24)
        # The places along an edge are apart, and the edge slides a little along itself.
        self.assertLess(mend.angle(found @ turn.T), 1.5)
        self.assertLess(off, 0.15)
        self.assertGreater(other, 0.5)

    def test_a_leaning_body_is_seen_in_its_own_mirror(self) -> None:
        half = np.random.default_rng(4).uniform([0.0, -20.0, -10.0], [12.0, 20.0, 10.0], (900, 3))
        whole = np.concatenate([half, half * [-1.0, 1.0, 1.0]]) + [0.0, 40.0, 0.0]
        lean = turned(0.0, 4.0, 6.0)
        points = whole @ lean.T + [60.0, 0.0, 0.0]
        turn, move, off = mend.mirrored(points, float(points[:, 0].min() + points[:, 0].max()) / 2.0)
        self.assertLess(off, 1e-6)
        self.assertAlmostEqual(float(np.linalg.det(turn)), -1.0)
        np.testing.assert_allclose(half[:50] * [-1.0, 1.0, 1.0] @ lean.T + (lean @ [0.0, 40.0, 0.0]) + [60.0, 0.0, 0.0], (whole[:50] @ lean.T + [60.0, 0.0, 0.0]) @ turn.T + move, atol=1e-5)


class LaidBack(unittest.TestCase):
    def test_a_piece_goes_back_on_the_one_it_was_cut_from(self) -> None:
        upper = published(*solid(UPPER, (0.0, 6.0, 0.0)), dealt((-6, 5, -5), (6, 12, 5), 3000, 5), STILL, np.zeros(3))
        turn, move = turned(35.0, -50.0, 80.0), np.array([30.0, -10.0, 5.0])
        lower = published(*solid(LOWER, (0.0, -10.0, 0.0)), dealt((-6, -20, -5), (6, -6, 5), 3000, 6), turn, move)
        grids = [mend.Grid(one, np.ones(7)) for one in (turn, STILL)]
        cut = tool.at_cut(lower, grids[0], upper, grids[1])
        wanted, shift = back(turn, move)
        np.testing.assert_allclose(cut.turn, wanted, atol=1e-6)
        # The corners along the edges are on no grid, and pull the step a few thousandths of a millimetre off.
        np.testing.assert_allclose(cut.move, shift, atol=0.01)
        said = cut.said
        self.assertGreater(said["matched"][0], 2 * said["matched"][1])
        self.assertLess(said["off"][0], 0.5)
        self.assertLess(said["alone"], 1.0)
        self.assertGreater(said["next"], said["off"][1])
        self.assertAlmostEqual(said["turned"], mend.angle(turn))
        self.assertAlmostEqual(said["faces"][0], said["faces"][1], places=6)
        # The middle of the cut's face, as published, is on the lower piece and goes to the face of the other.
        self.assertAlmostEqual(float((cut.turn @ cut.pivot + cut.move) @ SLANT), -0.5, places=2)
        with self.assertRaises(ValueError):
            tool.at_cut(lower, grids[0], tool.Piece(0.5 * upper.points, upper.faces), grids[1])

    def test_corners_along_the_cut_choose_the_step(self) -> None:
        """A piece that is a whole step off is in step too, and only the corners tell."""
        upper = published(*solid(UPPER, (0.0, 6.0, 0.0)), dealt((-6, 5, -5), (6, 12, 5), 3000, 5), STILL, np.zeros(3))
        lower = published(*solid(LOWER, (0.0, -10.0, 0.0)), dealt((-6, -20, -5), (6, -6, 5), 3000, 6), STILL, np.zeros(3))
        some, there = (max(mend.cut_faces(one.points, one.faces, 1.0, 12), key=lambda face, way=way: float(face.way @ way)) for one, way in ((lower, SLANT), (upper, -SLANT)))
        move, said = tool.struck(lower, [some], STILL, np.array([0.95, 0.02, 0.88]), upper, [there], mend.Grid(STILL, np.ones(7)))
        np.testing.assert_allclose(move, 0.0, atol=0.01)
        self.assertGreater(said["agree"], 0.9)
        self.assertAlmostEqual(said["moved"], float(np.linalg.norm([0.95, 0.02, 0.88])), places=2)

    def test_four_toes_go_back_on_the_foot_together(self) -> None:
        # The foot ends in two slanting faces, and each has two toes, which are cut from each other too.
        one, two = np.array([-0.45, 1.0, -0.15]), np.array([0.6, 1.0, 0.2])
        between, first, second = one - two, np.array([-0.3, -0.12, 1.0]), np.array([0.25, -0.15, 1.0])
        box = [((1.0, 0.0, 0.0), 9.0), ((-1.0, 0.0, 0.0), 9.0), ((0.0, 0.0, 1.0), 7.0), ((0.0, 0.0, -1.0), 6.0)]
        tip = np.array([0.35, 1.0, -0.3])
        pieces: dict[str, Any] = {
            "Foot": ([*box, ((0.0, 1.0, 0.0), 30.0), (-one, 0.0), (-two, 0.0)], (0.0, 15.0, 0.0)),
            "A": ([*box, ((0.0, -1.0, 0.0), 24.0), (one, 0.0), (between, 0.0), (first, 0.0)], (5.0, -8.0, -4.0)),
            "B": ([*box, (-tip, 16.0), (one, 0.0), (between, 0.0), (-first, 0.0)], (5.0, -8.0, 4.0)),
            "C": ([*box, ((0.0, -1.0, 0.0), 13.0), (two, 0.0), (-between, 0.0), (second, 0.5)], (-6.0, -5.0, -4.0)),
            "D": ([*box, ((0.0, -1.0, 0.0), 19.0), (two, 0.0), (-between, 0.0), (-second, -0.5)], (-6.0, -5.0, 4.0)),
            "BNext": ([*box, ((0.0, -1.0, 0.0), 30.0), (tip, -16.0), (between, 0.0), (-first, 0.0)], (5.0, -24.0, 5.0)),
        }  # fmt: skip
        lay = {"Foot": (turned(5.0, 3.0, -4.0), np.array([1.0, 2.0, 3.0])), "A": (turned(20.0, 15.0, -10.0), np.array([20.0, 0.0, 0.0])), "B": (turned(-25.0, 5.0, 10.0), np.array([0.0, -30.0, 5.0])),
               "C": (turned(10.0, -20.0, 15.0), np.array([-10.0, 4.0, 9.0])), "D": (turned(-15.0, -10.0, -20.0), np.array([3.0, 3.0, 30.0])), "BNext": (turned(40.0, 0.0, 0.0), np.array([0.0, 50.0, 0.0]))}  # fmt: skip
        skins, grids = {}, {}
        for n, (name, (planes, inner)) in enumerate(pieces.items()):
            points, faces = solid(planes, inner, 4)
            # The corners of the voxels are kept from the faces, so that only the edges they share can match.
            some = np.array(inner) + dealt((-2, -2, -1.5), (2, 2, 1.5), 9000, 10 + n)
            some = np.rint(some / VOXEL) * VOXEL
            skins[name], grids[name] = published(points, faces, some, *lay[name]), mend.Grid(lay[name][0], np.ones(7))
        foot_turn, foot_move = lay["Foot"]

        def onto(name: str, base: str) -> tool.Cut:
            """How a piece goes onto another as both were published."""
            turn, move = back(*lay[name])
            there_turn, there_move = lay[base]
            return tool.Cut(there_turn @ turn, there_turn @ move + there_move, np.zeros(3), {})

        scan = tool.Scan(skins, {}, {}, {})
        cuts = {"Foot": tool.Cut(foot_turn.T, -foot_turn.T @ foot_move, np.zeros(3), {}), "BNext": onto("BNext", "B")}
        with patch.multiple(tool, TOES={"A": None, "B": "BNext", "C": None, "D": None}, FOOT="Foot", STARTS=12, AGAIN=1):
            laid, said = tool.at_foot(scan, grids, cuts)
        self.assertEqual(set(laid), {"A", "B", "C", "D"})
        for name, cut in laid.items():
            wanted = onto(name, "Foot")
            np.testing.assert_allclose(cut.turn, wanted.turn, atol=1e-6, err_msg=name)
            np.testing.assert_allclose(cut.move, wanted.move, atol=0.01, err_msg=name)
            self.assertGreater(said[name]["matched"][0], said[name]["matched"][1])
        self.assertGreater(min(said["all"][name] for name in laid), said["all"]["off"])
        self.assertGreaterEqual(said["all"]["found"], 1)
        self.assertGreater(said["all"]["next"], said["all"]["off"])
        # The face that the second toe's next piece was cut by is on neither the foot nor another toe, and was not asked.
        self.assertLess(said["B"]["off"][1], 1.0)


def box(low: Any, high: Any, fine: int = 2) -> tuple[Any, Any]:
    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    planes = [(way, far) for n in range(3) for way, far in ((np.eye(3)[n], high[n]), (-np.eye(3)[n], -low[n]))]
    return solid(planes, (low + high) / 2.0, fine)


NAMES = {"TRUNK": "Trunk", "FOOT": "Leg", "CUTS": (("Leg", "Trunk"), ("Toe", "Leg")), "TOES": {}, "PIECES": ("Trunk", "Leg", "Toe"), "BONES": {"Body": ("Trunk",), "Limb": ("Leg", "Toe"), "Spur": ("Toe",)}, "FORE": (), "MIDDLE": ("Trunk",)}


def made() -> tuple[tool.Scan, dict[str, Any]]:
    """A trunk with a leg and a toe, each with a bone in it, and the toe with a second one from another file. The leg was turned about its top, and the toe with it."""
    skins = {name: tool.Piece(*box(low, high)) for name, low, high in (("Trunk", (-10, 0, -10), (10, 20, 10)), ("Leg", (2, -20, -3), (8, 0, 3)), ("Toe", (2, -26, -3), (8, -20, 3)))}
    bones = {name: tool.Piece(*box(low, high)) for name, low, high in (("Trunk", (-3, 1, -3), (7, 15, 3)), ("Leg", (4, -19, -1), (6, 0.4, 1)), ("Toe", (4, -25, -1), (6, -19, 1)), ("Spur", (7, -25, -1), (7.5, -24, 1)))}
    joined = tool.Piece(np.concatenate([bones["Leg"].points, bones["Toe"].points]), np.concatenate([bones["Leg"].faces, bones["Toe"].faces + len(bones["Leg"].points)]))
    with patch.multiple(tool, **NAMES):
        scan = tool.sorted_out(skins, {"Body": bones["Trunk"], "Limb": joined, "Spur": bones["Spur"]})
    return scan, bones


class Whole(unittest.TestCase):
    scan: tool.Scan
    bones: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.scan, cls.bones = made()

    def setUp(self) -> None:
        names = patch.multiple(tool, **NAMES)
        names.start()
        self.addCleanup(names.stop)

    def test_each_lump_of_bone_is_told_its_skin(self) -> None:
        self.assertEqual(self.scan.inside, {"Body": ["Trunk"], "Limb": ["Leg", "Toe"], "Spur": ["Toe"]})
        np.testing.assert_allclose(tool.bones_of(self.scan, "Leg"), self.bones["Leg"].points)
        np.testing.assert_array_equal(tool.faces_of(self.scan, "Leg"), self.bones["Leg"].faces)
        # The toe's come from two files, and the second's faces go on from the first's corners.
        toe, spur = self.bones["Toe"], self.bones["Spur"]
        np.testing.assert_allclose(tool.bones_of(self.scan, "Toe"), np.concatenate([toe.points, spur.points]))
        np.testing.assert_array_equal(tool.faces_of(self.scan, "Toe"), np.concatenate([toe.faces, spur.faces + len(toe.points)]))

    def test_a_piece_goes_with_the_one_it_was_cut_from(self) -> None:
        swing, bend = turned(30.0, 0.0, 0.0), turned(0.0, 0.0, 20.0)
        cuts = {"Leg": tool.Cut(swing, np.array([1.0, 0.0, 0.0]), np.zeros(3), {}), "Toe": tool.Cut(bend, np.array([0.0, 2.0, 0.0]), np.zeros(3), {})}
        at = tool.chained(cuts)
        np.testing.assert_allclose(at["Trunk"], np.eye(4))
        np.testing.assert_allclose(at["Toe"], tool.matrix(swing, np.array([1.0, 0.0, 0.0])) @ tool.matrix(bend, np.array([0.0, 2.0, 0.0])))
        place = np.array([[3.0, -22.0, 1.0]])
        np.testing.assert_allclose(tool.moved(place, at["Toe"]), (place @ bend.T + [0.0, 2.0, 0.0]) @ swing.T + [1.0, 0.0, 0.0])
        limb = tool.put(self.scan, "Limb", at)
        np.testing.assert_allclose(limb[: len(self.bones["Leg"].points)], tool.moved(self.bones["Leg"].points, at["Leg"]))
        np.testing.assert_allclose(tool.bones_of(self.scan, "Toe", at), tool.moved(np.concatenate([self.bones["Toe"].points, self.bones["Spur"].points]), at["Toe"]))

    def test_bones_that_are_pushed_into_each_other_are_counted(self) -> None:
        leg, toe = self.bones["Leg"], self.bones["Toe"]
        self.assertEqual(tool.sunk(toe, np.zeros(3), leg), 0)
        self.assertGreater(tool.sunk(toe, np.array([0.3, 5.0, 0.3]), tool.Piece(1.5 * leg.points - [2.5, 0.0, 0.0], leg.faces)), 0)
        self.assertEqual(tool.sunk(toe, np.array([0.0, -100.0, 0.0]), leg), 0)
        # A small box is pushed up into the under side of a large one: a tenth of a millimetre does not count, and a millimetre does. Down is out.
        large, small = tool.Piece(*box((-5, 0, -5), (5, 10, 5), 4)), tool.Piece(*box((-1.1, -4, -1.3), (1.2, 0, 1.4), 1))
        self.assertEqual(tool.sunk(small, np.array([0.0, 0.1, 0.0]), large), 0)
        self.assertGreater(tool.sunk(small, np.array([0.0, 1.0, 0.0]), large), 4)
        self.assertEqual(tool.sunk(small, np.array([0.0, -1.0, 0.0]), large), 0)

    def test_the_bones_are_asked_where_they_would_have_a_piece(self) -> None:
        still = {name: np.eye(4) for name in ("Trunk", "Leg", "Toe")}
        found = tool.by_bones(self.scan, still, mend.Grid(STILL, np.ones(7)))
        self.assertEqual(set(found), {"Leg on Trunk", "Toe on Leg"})
        toe = found["Toe on Leg"]
        # The two bones share the four corners and the edges between them.
        self.assertGreater(toe["matched"][0], toe["matched"][1])
        self.assertAlmostEqual(toe["gap"][1], 0.0)
        off = still | {"Toe": tool.matrix(STILL, np.array([0.0, -3.0, 0.0]))}
        apart = tool.by_bones(self.scan, off, mend.Grid(STILL, np.ones(7)))["Toe on Leg"]
        self.assertEqual(apart["matched"][0], 0)
        self.assertAlmostEqual(apart["gap"][1], 3.0)
        self.assertAlmostEqual(apart["gap"][0], 0.0)

    def test_pieces_that_share_no_cut_and_enter_each_other_are_told(self) -> None:
        still = {name: np.eye(4) for name in ("Trunk", "Leg", "Toe")}
        self.assertEqual(tool.entering(self.scan, still), {})
        found = tool.entering(self.scan, still | {"Toe": tool.matrix(STILL, np.array([0.1, 30.0, 0.1]))})
        self.assertEqual(set(found), {"Trunk and Toe"})
        self.assertEqual(found["Trunk and Toe"][0], 0)
        self.assertGreater(found["Trunk and Toe"][1], 10)
        # Two pieces that share a cut are not asked, even where one is in the other.
        self.assertEqual(tool.entering(self.scan, still | {"Toe": tool.matrix(STILL, np.array([0.1, 3.0, 0.1]))}), {})

    def test_bones_outside_the_skin_are_a_share(self) -> None:
        still, trunk = {name: np.eye(4) for name in ("Trunk", "Leg", "Toe")}, self.scan.skins["Trunk"]
        out = tool.held(self.scan, still, {"hind": np.diag([-1.0, 1.0, 1.0, 1.0])}, (trunk.points, trunk.faces))
        self.assertEqual(out["Body"], 0.0)
        self.assertGreater(out["Limb"], 0.8)
        self.assertTrue(0.0 < out["all"] < out["Limb"])
        # With the right leg in the skin as well, its bones are in it and those of the left are not.
        skins, faces, count = [], [], 0
        for piece in self.scan.skins.values():
            skins.append(piece.points)
            faces.append(piece.faces + count)
            count += len(piece.points)
        half = tool.held(self.scan, still, {"hind": np.diag([-1.0, 1.0, 1.0, 1.0])}, (np.concatenate(skins), np.concatenate(faces)))
        self.assertTrue(0.3 < half["Limb"] < 0.5)

    def test_bones_that_were_moved_by_themselves_are_told(self) -> None:
        turn = {"Trunk": STILL, "Leg": turned(20.0, 0.0, 0.0), "Toe": turned(0.0, 0.0, 30.0)}
        grids = {name: mend.Grid(one, np.ones(7)) for name, one in turn.items()}
        some = {name: dealt((-6, -6, -6), (6, 6, 6), 900, 30 + n) @ one.T for n, (name, one) in enumerate(turn.items())}
        other = turned(5.0, 40.0, 10.0)
        toe = dealt((-6, -6, -6), (6, 6, 6), 700, 40) @ other.T
        points = np.concatenate([dealt((-6, -6, -6), (6, 6, 6), 800, 41) @ turn["Leg"].T, toe, np.zeros((100, 3))])
        lumps = np.repeat([0, 1, 2], [800, 700, 100])
        none = np.zeros((0, 3), dtype=np.int64)
        spur = tool.Piece(np.zeros((50, 3)), none)
        scan = tool.Scan(
            {name: tool.Piece(one, none) for name, one in some.items()}, {"Body": tool.Piece(some["Trunk"], none), "Limb": tool.Piece(points, none), "Spur": spur},
            {"Body": np.zeros(900, dtype=np.int64), "Limb": lumps, "Spur": np.zeros(50, dtype=np.int64)}, {"Body": ["Trunk"], "Limb": ["Leg", "Toe", "Toe"], "Spur": ["Toe"]},
        )  # fmt: skip
        read = {900: mend.Grid(STILL, np.ones(7)), 800: mend.Grid(turn["Leg"], np.ones(7)), 700: mend.Grid(other, np.ones(7))}
        with patch.object(mend, "read_grid", side_effect=lambda points, _: read[len(points)]):
            told = tool.carried(scan, grids)
        self.assertEqual(told["read"], 3)
        self.assertAlmostEqual(told["small"], 150 / 2550)
        self.assertLess(told["turned"], 1e-3)
        self.assertGreater(told["agree"], 0.99)
        self.assertEqual([one[:3] for one in told["alone"]], [["Limb", "Toe", 700]])
        self.assertAlmostEqual(told["alone"][0][3], min(mend.angle(one) for one in mend.laid(read[700], grids["Toe"])))

    def test_a_limb_in_the_mirror_is_held_to_the_cut_on_the_other_side(self) -> None:
        leg = self.scan.skins["Leg"]
        cut = tool.Cut(STILL, np.zeros(3), np.array([5.0, 0.0, 0.0]), {})
        trunk = self.scan.skins["Trunk"]
        left = tool.Piece(*box((-8, 0, -3), (-2, 5, 3)))
        scan = tool.Scan({"Trunk": tool.Piece(np.concatenate([trunk.points, left.points]), np.concatenate([trunk.faces, left.faces + len(trunk.points)])), "Leg": leg}, {}, {}, {})
        middle, most = tool.on_the_left(scan, cut, "Leg", np.diag([-1.0, 1.0, 1.0, 1.0]))
        self.assertLess(most, 1e-9)
        lower = tool.on_the_left(scan, cut, "Leg", tool.matrix(np.diag([-1.0, 1.0, 1.0]), np.array([0.0, -0.5, 0.0])))
        self.assertAlmostEqual(lower[0], 0.5)
        self.assertLessEqual(middle, most)

    def test_the_mirror_is_read_beside_the_joint(self) -> None:
        some = np.random.default_rng(8)
        half = some.uniform([0.0, 0.0, -20.0], [9.0, 20.0, 20.0], (500, 3))
        # Far from the joint the body is not alike on both sides.
        points = np.concatenate([half, half * [-1.0, 1.0, 1.0], some.uniform([0.0, 0.0, 60.0], [40.0, 20.0, 90.0], (500, 3))])
        scan = tool.Scan({}, {"TorsoTail": tool.Piece(points, np.zeros((0, 3), dtype=np.int64))}, {}, {})
        mirror, off = tool.beside(scan, tool.Cut(STILL, np.zeros(3), np.zeros(3), {}))
        self.assertLess(off, 1e-6)
        np.testing.assert_allclose(mirror, np.diag([-1.0, 1.0, 1.0, 1.0]), atol=1e-5)


class Tool(unittest.TestCase):
    """The tool as it is run, on the made-up animal."""

    def run_on(self, folder: Path, *more: str, at: Any = None, wrong: float = 0.0) -> str:
        scan, _ = made()
        still = np.zeros(3)
        said = {"off": [0.1 + wrong, 0.2], "matched": [9, 2]}
        cuts = {name: tool.Cut(STILL, still, still, said) for name in ("Leg", "Toe")} if at is None else at
        names = {**NAMES, "FORE": ("Leg",)}
        fakes = {
            "opened": lambda _: scan, "read_grids": lambda _: {name: mend.Grid(STILL, np.full(7, 0.5)) for name in names["PIECES"]}, "fitted": lambda *_: (cuts, {}), "beside": lambda *_: (np.diag([-1.0, 1.0, 1.0, 1.0]), 0.25),
            "carried": lambda *_: {"read": 3}, "on_the_left": lambda *_: [0.5, 1.0],
        }  # fmt: skip
        out = io.StringIO()
        # The hip and the tail go by their own names, and lie clear of the rest: of two solids in one place no corner is surely in or out.
        aside = {name: tool.Piece(scan.skins[of].points + [far, 0.0, 0.0], scan.skins[of].faces) for name, of, far in (("RFemur", "Leg", 40.0), ("Tail", "Toe", 60.0))}
        skins = {**scan.skins, **aside}
        scan = tool.Scan(skins, scan.bones, scan.lumps, scan.inside)
        cuts = {**cuts, "RFemur": cuts["Leg"], "Tail": cuts["Toe"]}
        names["CUTS"] = (*NAMES["CUTS"], ("RFemur", "Trunk"), ("Tail", "Trunk"))
        names["PIECES"] = (*NAMES["PIECES"], "Tail", "RFemur")
        with patch.multiple(tool, **names, **fakes), contextlib.redirect_stdout(out):
            tool.main(["--scan", "made.zip", "--fitted", str(folder / "fit.npz"), "--joined", str(folder / "joined.npz"), "--out", str(folder / "mend.json"), "--film", str(folder / "film.npz"), *more])
        return out.getvalue()

    def test_a_table_is_written_and_held_to(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.assertIn("wrote", self.run_on(folder, "--fit"))
            with np.load(folder / "fit.npz") as told:
                self.assertEqual(sorted(told.files), ["at.Leg", "at.RFemur", "at.Tail", "at.Toe", "at.Trunk", "fore", "hind"])
            with self.assertRaises(SystemExit):
                self.run_on(folder)
            points = np.array(list(itertools.product((-10.0, 10.0), (-26.0, 20.0), (-10.0, 10.0))))
            quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
            np.savez(folder / "joined.npz", points=points, faces=quads, sizes=np.array([8000.0, 720.0]), names=np.array(["a", "b"]), parted=np.array(["a b"]), specks=2, how=np.array([0.6, 1.5]), cell=1.0)
            self.assertIn("5 pieces lie as they did", self.run_on(folder))
            table = json.loads((folder / "mend.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(table["skin"]["whole"], 20 * 46 * 20 / 1000.0)
            self.assertEqual(table["skin"]["how"], [1.0, 0.6, 1.5])
            self.assertLess(table["blind"], 1e-9)
            self.assertEqual(table["mirror"]["hips"], {"off": 0.25, "cut": [0.5, 1.0]})
            with np.load(folder / "film.npz") as told:
                self.assertEqual(told["onto"].tolist(), ["", "Trunk", "Leg", "Trunk", "Trunk"])
                self.assertEqual(told["bone.Limb.piece"].max(), 2)
            self.assertIn("agrees with", self.run_on(folder, "--verify"))
            with self.assertRaisesRegex(SystemExit, "is not what was found"):
                self.run_on(folder, "--verify", wrong=0.2)
            # A skin that was made from other places is refused.
            still = np.zeros(3)
            moved = {"Leg": tool.Cut(STILL, np.array([0.0, 0.5, 0.0]), still, {"off": [0.1, 0.2]}), "Toe": tool.Cut(STILL, still, still, {"off": [0.1, 0.2]})}
            with self.assertRaisesRegex(SystemExit, "join the skin again"):
                self.run_on(folder, at=moved)

    def test_another_scan_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "Chicken.zip"
            path.write_bytes(b"not it")
            with self.assertRaisesRegex(SystemExit, "is not the scan"):
                tool.opened(path)

    def test_every_piece_has_one_that_it_was_cut_from(self) -> None:
        onto = dict(tool.CUTS) | dict.fromkeys(tool.TOES, tool.FOOT)
        self.assertEqual(set(onto) | {tool.TRUNK}, set(tool.PIECES))
        self.assertEqual(len(tool.PIECES), 21)
        self.assertTrue({name for inside in tool.BONES.values() for name in inside} <= set(tool.PIECES))
        for name in tool.PIECES:
            for _ in tool.PIECES:
                name = onto.get(name, name)
            self.assertEqual(name, tool.TRUNK)


if __name__ == "__main__":
    unittest.main()
