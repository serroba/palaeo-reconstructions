"""Pieces of a traced scan laid back on its voxels, on made-up corners that were put on the edges of made-up voxels."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import lattice, mend
from bones.lattice import Lattice, Places, Put

VOXEL = np.array([0.6, 0.6, 0.5])
ON = Lattice(np.array([0.13, 0.2, 0.05]), VOXEL)


def turned(*degrees: float) -> Any:
    return Rotation.from_euler("xyz", degrees, degrees=True).as_matrix()


def traced(low: Any, high: Any, count: int, seed: int, middles: float = 0.4, on: Lattice = ON, near: tuple[float, float] = (0.08, 0.4)) -> Any:
    """Corners a surface might have had: each on an edge of a voxel, so many of them in its middle and the others so near an end of it, in edges."""
    some = np.random.default_rng(seed)
    low, high = (np.array(one, dtype=float) - on.start for one in (low, high))
    at = np.column_stack([some.integers(np.ceil(low[n] / on.voxel[n]), np.floor(high[n] / on.voxel[n]), count) for n in range(3)]).astype(float)
    along = np.where(some.random(count) < 0.5, some.uniform(*near, count), 1.0 - some.uniform(*near, count))
    along[some.random(count) < middles] = 0.5
    at[np.arange(count), some.integers(0, 3, count)] += along
    out: Any = np.unique(at, axis=0) * on.voxel + on.start
    return out


def whole(apart: Any, voxel: Any = VOXEL) -> float:
    """How far a move is from one by whole voxels."""
    return float(np.abs(apart / voxel - np.rint(apart / voxel)).max())


class Voxels(unittest.TestCase):
    def test_the_nearest_middle(self) -> None:
        asked = np.array([[3.5, 2.0, 7.0], [3.0, 2.5, 7.0], [3.0, 2.0, 7.5]]) * VOXEL + ON.start
        found, far = ON.nearest(asked + [0.001, -0.002, 0.002])
        np.testing.assert_allclose(found, asked, atol=1e-12)
        np.testing.assert_allclose(far, 0.003, atol=1e-12)

    def test_the_share_in_a_middle(self) -> None:
        asked = np.array([[3.5, 2.0, 7.0], [3.0, 2.5, 7.0], [3.0, 2.0, 7.3], [3.5, 2.5, 7.0], [1.0, 1.0, 1.0]]) * VOXEL + ON.start
        self.assertEqual(ON.share(asked), 0.4)
        self.assertEqual(ON.share(asked + [0.0, 0.0, 0.0028]), 0.4)
        self.assertEqual(ON.share(asked + [0.0, 0.0, 0.0032]), 0.0)

    def test_the_corners_that_tell(self) -> None:
        asked = np.array([[3.5, 2.0, 7.0], [3.0, 2.3, 7.0], [3.0, 2.3, 7.0], [3.0, 2.0, 7.2]]) * VOXEL + ON.start
        found = ON.told(np.concatenate([asked, asked[:1] + [0.01, 0.0, 0.0]]))
        # Neither the middle nor what is only just beside one, and what is there twice is told once.
        np.testing.assert_allclose(found, asked[[3, 1]], atol=1e-5)

    def test_half_steps(self) -> None:
        some = traced((-9, -9, -9), (9, 9, 9), 300, 1, 1.0)
        # Every one is a number of half voxels from where they start, by whichever edge it is on.
        np.testing.assert_allclose(lattice.halfway(some, VOXEL) * VOXEL, (ON.start / VOXEL + 0.25) % 0.5 * VOXEL - 0.25 * VOXEL, atol=1e-9)

    def test_where_the_voxels_begin(self) -> None:
        for start in ([0.13, 0.2, 0.05], [0.4, 0.55, 0.3], [0.31, 0.02, 0.49]):
            real = Lattice(np.array(start), VOXEL)
            some = np.round(traced((-20, -20, -30), (20, 20, 30), 900, 2, on=real), 3)
            found = lattice.begun(some, VOXEL.tolist())
            self.assertLess(whole(found.start - real.start), 5e-4)
            self.assertGreater(found.share(some), 0.35)


class Laid(unittest.TestCase):
    def test_a_piece_goes_back_to_the_last_figure(self) -> None:
        lay = traced((-15, -10, -40), (15, 12, 10), 1200, 3)
        turn, move = turned(6.0, -4.0, 9.0), np.array([3.0, -7.0, 11.0])
        given = np.round((lay - move) @ turn, 3)
        # Even when the first guess is a little out.
        put = lattice.laid(given, ON, turn @ turned(0.03, -0.02, 0.03))
        self.assertLess(mend.angle(put.turn @ turn.T), 0.002)
        apart = put.of(given) - lay
        self.assertLess(np.abs(apart - apart.mean(axis=0)).max(), 0.0015)
        self.assertLess(whole(apart.mean(axis=0)), 5e-4)
        self.assertAlmostEqual(put.share, ON.share(lay), delta=0.02)
        # It is not moved further than need be.
        self.assertLess(np.abs(put.of(given.mean(axis=0)[None])[0] - given.mean(axis=0)).max(), 1.01 * VOXEL.max())
        np.testing.assert_allclose(put.back(put.of(given)), given, atol=1e-9)

    def test_corners_that_are_in_no_middle_say_nothing(self) -> None:
        some = np.random.default_rng(4).uniform(-10, 10, (40, 3))
        self.assertLess(lattice.laid(some, ON, np.eye(3)).share, 0.2)

    def test_a_grid_read_from_corners_on_edges(self) -> None:
        lay = traced((-15, -10, -40), (15, 12, 10), 2000, 5)
        turn = turned(-7.0, 3.0, 5.0)
        grid = mend.read_grid(np.round((lay - 4.0) @ turn, 3), VOXEL.tolist(), waves=lattice.HALVES)
        back = min((grid.turn @ one for one in mend.alike()), key=mend.angle).T
        self.assertLess(mend.angle(back @ turn.T), 0.05)

    def test_a_scan_with_as_many_corners_near_the_ends_as_in_the_middles(self) -> None:
        # As the caiman's bones have, whose slices are three times as far apart as its voxels are wide.
        tall = Lattice(ON.start, np.array([0.43, 0.43, 1.25]))
        lay = traced((-15, -10, -40), (15, 12, 10), 2500, 11, 0.45, tall, (0.05, 0.15))
        turn = turned(3.0, 6.0, -4.0)
        given = np.round((lay - 4.0) @ turn, 3)
        grid = mend.read_grid(given, tall.voxel.tolist(), waves=lattice.HALVES)
        self.assertLess(mend.angle(min((grid.turn @ one for one in mend.alike()), key=mend.angle).T @ turn.T), 0.05)
        with self.assertRaisesRegex(ValueError, "no such grid"):
            mend.read_grid(given, tall.voxel.tolist())


class Shared(unittest.TestCase):
    def test_the_place_two_pieces_share(self) -> None:
        some = np.random.default_rng(6)
        both, mine, theirs = traced((-9, -9, -2), (9, 9, 2), 40, 7, 0.0), traced((-9, -9, 0), (9, 9, 20), 200, 8), traced((-9, -9, -20), (9, 9, 0), 200, 9)
        step = np.array([2, -1, 3])
        near = both[:3] + [0.0, 0.0, 0.5]
        side, off = both[3:8] + [0.6, 0.6, 0.0], both[8:16] + [0.6, 0.6, 0.5]
        # Written to a thousandth, so that a corner on the side of a voxel falls now in one and now in the next.
        one = np.concatenate([both, mine]) - step * VOXEL + some.uniform(-5e-4, 5e-4, (len(both) + len(mine), 3))
        found = lattice.shared(one, np.concatenate([both, theirs, near, side, off]), ON)
        first = found.best()[0]
        self.assertEqual(found.moves[first].tolist(), step.tolist())
        self.assertEqual(found.count[first], len(both))

        def at(*moved: int) -> int:
            return int(found.count[np.flatnonzero((found.moves == step + moved).all(axis=1))[0]])

        # Places along one or two ways are next to it, and one along all three is not.
        self.assertGreaterEqual(at(0, 0, 1), 3)
        self.assertGreater(at(1, 1, 0), at(0, 0, 1))
        self.assertEqual(found.beside[first], at(1, 1, 0))
        self.assertLess(found.beside[first], at(1, 1, 1))
        self.assertGreater(found.stands[first], 3.0 * found.stands[found.best()[1]])

    def test_corners_in_a_middle_are_not_asked(self) -> None:
        middles = traced((-9, -9, -2), (9, 9, 2), 60, 10, 1.0)
        found = lattice.shared(middles, middles, ON)
        self.assertEqual([len(one) for one in (found.moves, found.count, found.beside, found.best())], [0, 0, 0, 0])

    def test_nothing_in_common(self) -> None:
        one, other = (np.array([[3.0, 2.0, 7.0 + along]]) * VOXEL + ON.start for along in (0.2, 0.3))
        found = lattice.shared(one, other, ON)
        self.assertEqual((found.moves.shape, len(found.count)), ((0, 3), 0))

    def test_what_stands_out(self) -> None:
        places = Places(np.zeros((5, 3), dtype=np.int64), np.array([9, 5, 0, 30, 6]), np.array([4, 0, 1, 25, 1]))
        np.testing.assert_allclose(places.stands, [2.5, 5.0, -1.0, 1.0, 5.0])
        # Of two that stand out as much, the one with more corners.
        self.assertEqual(places.best().tolist(), [4, 1, 0, 3, 2])


class Hinges(unittest.TestCase):
    def test_the_line_a_piece_went_round(self) -> None:
        way = np.array([2.0, -1.0, 2.0]) / 3.0
        beside = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
        joint = np.array([4.0, -3.0, 20.0])
        for angle in (1.5, 20.0):
            turn = Rotation.from_rotvec(angle * way, degrees=True).as_matrix()
            moves = np.array([joint - turn @ joint + slid * way for slid in (0.0, 0.7, -0.2)])
            found = lattice.hinges(turn, moves, joint + 3.0 * way + 2.0 * beside)
            sign = np.sign(found.way @ way)
            np.testing.assert_allclose(sign * found.way, way, atol=1e-9)
            np.testing.assert_allclose(sign * found.slid, [0.0, 0.7, -0.2], atol=1e-9)
            np.testing.assert_allclose(found.at, np.tile(joint + 3.0 * way, (3, 1)), atol=1e-6)
            np.testing.assert_allclose(found.off, 2.0, atol=1e-6)

    def test_a_put_and_its_way_back(self) -> None:
        put = Put(turned(10.0, 20.0, 30.0), np.array([1.0, 2.0, 3.0]), 0.0)
        np.testing.assert_allclose(put.of(np.array([[0.0, 0.0, 0.0]])), [[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(put.of(np.array([[1.0, 0.0, 0.0]])) - put.move, [put.turn[:, 0]])
        np.testing.assert_allclose(put.back(np.array([[1.0, 2.0, 3.0]])), [[0.0, 0.0, 0.0]], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
