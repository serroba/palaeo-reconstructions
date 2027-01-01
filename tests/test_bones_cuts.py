"""Cut pieces put back by their hulls and their cuts, and a neck laid along another, on made-up shapes whose places are known."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import cuts, lattice, mend, tailor
from bones.cuts import Line
from test_bones_lattice import ON, VOXEL, traced, turned, whole


def lump(seed: int = 0, count: int = 1500) -> Any:
    """A cloud that is long, and thicker at one end and to one side, so that it is like none of its mirrors."""
    some = np.random.default_rng(seed)
    t = some.random(count)
    at = some.normal(size=(count, 3))
    at /= np.linalg.norm(at, axis=1, keepdims=True)
    wide = (3.0 + 5.0 * t**2)[:, None] * [1.0, 0.6, 0.3]
    out: Any = np.column_stack([np.zeros(count), np.zeros(count), 40.0 * t]) + at * wide + np.outer(t**2, [0.0, 6.0, 0.0]) + np.outer(t * (1.0 - t), [7.0, 0.0, 0.0])
    return out


def moved_by(turn: Any, move: Any) -> Any:
    return tailor.matrix(np.asarray(turn), np.asarray(move, dtype=float))


MIRROR = np.diag([-1.0, 1.0, 1.0])


class Hulls(unittest.TestCase):
    def test_a_bone_goes_back_into_its_hull(self) -> None:
        bone = lump()
        for flip in (np.eye(3), MIRROR):
            for seed, degrees in enumerate(((10.0, -20.0, 30.0), (170.0, 5.0, -80.0), (-95.0, 60.0, 140.0))):
                there = moved_by(turned(*degrees) @ flip, (30.0, -900.0, 12.0 * seed))
                lay = tailor.moved(bone, there)
                found, off = cuts.on_hull(bone, lay[ConvexHull(lay).vertices])
                np.testing.assert_allclose(found, there, atol=1e-7)
                self.assertLess(off, 1e-8)

    def test_a_hull_with_some_corners_of_something_else(self) -> None:
        bone = lump(1)
        there = moved_by(turned(20.0, 40.0, -10.0), (5.0, 6.0, 7.0))
        hull = tailor.moved(bone[ConvexHull(bone).vertices], there)
        hull[:: len(hull) // 6] += [0.0, 0.0, 1.5]
        found, off = cuts.on_hull(bone, hull)
        np.testing.assert_allclose(found[:3, :3], there[:3, :3], atol=1e-3)
        self.assertLess(off, 0.02)

    def test_another_bones_hull_is_told_by_what_is_left_over(self) -> None:
        other = lump(2) * [1.0, 1.0, 1.3]
        self.assertGreater(cuts.on_hull(lump(1), other[ConvexHull(other).vertices])[1], 0.2)


class Ways(unittest.TestCase):
    def test_few(self) -> None:
        self.assertEqual(len(cuts.few(np.zeros((cuts.ENOUGH - 1, 3)))), cuts.ENOUGH - 1)
        self.assertEqual(len(cuts.few(np.zeros((3 * cuts.ENOUGH, 3)))), cuts.ENOUGH)

    def test_a_map_that_is_a_little_out_is_brought_onto_the_voxels(self) -> None:
        lay = traced((-15, -10, -40), (15, 12, 10), 1500, 3)
        there = moved_by(turned(25.0, -14.0, 70.0), (3.0, -7.0, 11.0))
        given = np.round(tailor.moved(lay, np.linalg.inv(there)), 4)
        found = cuts.settled(given, moved_by(turned(0.02, 0.03, -0.02), (0.1, -0.05, 0.07)) @ there, ON)
        apart = tailor.moved(given, found) - lay
        self.assertLess(np.ptp(apart, axis=0).max(), 0.003)
        self.assertLess(whole(apart.mean(axis=0)), 1e-3)

    def test_one_of_the_eight_ways_is_how_it_lay(self) -> None:
        lay = traced((-15, -10, -40), (15, 12, 10), 2000, 5)
        for degrees in ((-7.0, 3.0, 5.0), (40.0, 100.0, -160.0)):
            turn = turned(*degrees)
            given = np.round((lay - 4.0) @ turn, 4)
            ways = cuts.ways(given, ON)
            self.assertEqual(len(ways), 8)
            off = sorted(mend.angle(by[:3, :3] @ turn.T) for by in ways)
            self.assertLess(off[0], 0.01)
            self.assertGreater(off[1], 89.0)
            # Each leaves the piece's middle where it was, to within a voxel.
            for by in ways:
                middle = given.mean(axis=0)
                self.assertLess(np.abs(tailor.moved(middle[None], by)[0] - middle).max(), 1.01 * VOXEL.max())


def halves(seed: int = 7, shared: int = 60) -> tuple[Any, Any]:
    """Two pieces that were one, each with the corners along the cut between them."""
    both = traced((-9, -9, -2), (9, 9, 2), shared, seed, 0.0)
    return np.concatenate([both, traced((-9, -9, 2), (9, 9, 30), 900, seed + 1)]), np.concatenate([both, traced((-9, -9, -30), (9, 9, -2), 900, seed + 2)])


class Met(unittest.TestCase):
    def test_the_move_that_closes_the_cut(self) -> None:
        one, other = halves()
        step = np.array([3, -2, 5])
        by = moved_by(np.eye(3), -step * VOXEL)
        found = cuts.met(one, by, other, ON)
        np.testing.assert_allclose(found.by, np.eye(4), atol=1e-9)
        self.assertGreaterEqual(found.shared, 55)
        self.assertLess(found.beside, 12)
        self.assertAlmostEqual(found.stands, (found.shared - found.beside) / np.sqrt(max(found.beside, 1)))

    def test_it_counts_as_the_older_way_does(self) -> None:
        # Small pieces, so that every place is among the likeliest. The older way lets corners be a little further apart, and a few more then meet by chance.
        one, other = halves(20)
        by = moved_by(np.eye(3), -np.array([1, 2, -1]) * VOXEL)
        found, before = cuts.met(one, by, other, ON), lattice.shared(tailor.moved(one, by), other, ON)
        first = before.best()[0]
        self.assertEqual(before.moves[first].tolist(), [1, 2, -1])
        self.assertLessEqual(abs(int(before.count[first]) - found.shared), 2)
        self.assertLessEqual(abs(int(before.beside[first]) - found.beside), 3)

    def test_places_next_to_it_are_held_against_it(self) -> None:
        one, other = halves(30)
        # Half as many corners again fall on the other piece's one voxel further on, and as many again at a place that is further off.
        near, far = other[:30] + VOXEL * [0, 0, 1], other[30:60] + VOXEL * [0, 0, 7]
        self.assertGreaterEqual(cuts.met(one, np.eye(4), np.concatenate([other, near]), ON).beside, 29)
        self.assertLess(cuts.met(one, np.eye(4), np.concatenate([other, far]), ON).beside, 15)

    def test_corners_that_are_nearly_the_same_are_not(self) -> None:
        one, other = halves(80)
        self.assertGreaterEqual(cuts.met(one, np.eye(4), other + [0.5 * cuts.SAME, 0.0, 0.0], ON).shared, 55)
        self.assertLess(cuts.met(one, np.eye(4), other + [4.0 * cuts.SAME, 0.0, 0.0], ON).shared, 10)

    def test_the_place_that_stands_out_and_not_the_one_that_shares_most(self) -> None:
        one, other = halves(90)
        # These 90 corners fall on others twenty voxels further on, and as many do at the voxel after that.
        more = traced((-9, -9, 32), (9, 9, 40), 90, 91, 0.0)
        found = cuts.met(np.concatenate([one, more]), np.eye(4), np.concatenate([other, more + VOXEL * [0, 0, 20], more + VOXEL * [0, 0, 21]]), ON)
        np.testing.assert_allclose(found.by, np.eye(4), atol=1e-9)
        self.assertLess(found.shared, 75)

    def test_nothing_in_common(self) -> None:
        one, other = (np.array([[3.0, 2.0, 7.0 + along]]) * VOXEL + ON.start for along in (0.2, 0.3))
        found = cuts.met(one, np.eye(4), other, ON)
        self.assertEqual((found.shared, found.beside, found.stands), (0, 0, 0.0))

    def test_a_piece_turned_who_knows_how(self) -> None:
        one, other = halves(40, 90)
        there = moved_by(turned(100.0, -35.0, 60.0), (12.0, 5.0, -3.0))
        given = np.round(tailor.moved(one, np.linalg.inv(there)), 5)
        found, next_ = cuts.by_cut(given, cuts.ways(given, ON), other, ON)
        self.assertLess(np.abs(tailor.moved(given, found.by) - one).max(), 0.002)
        self.assertGreater(found.stands, cuts.SURE)
        self.assertGreater(found.stands, cuts.CLEAR * next_)

    def test_a_piece_that_was_not_cut_from_it(self) -> None:
        one, _ = halves(50)
        _, other = halves(60)
        with self.assertRaisesRegex(ValueError, "no place of the piece stands out"):
            cuts.by_cut(one, cuts.ways(one, ON), other, ON)

    def test_the_best_must_be_clear_of_the_next(self) -> None:
        one, other = halves(70)
        # The same piece asked twice is as good in both.
        with self.assertRaisesRegex(ValueError, "stands out"):
            cuts.by_cut(one, [np.eye(4), np.eye(4)], other, ON)
        cuts.by_cut(one, [np.eye(4), moved_by(mend.alike()[1], (0.0, 0.0, 0.0))], other, ON)


def twice() -> Any:
    """A line that bends a quarter round from the third axis to the first, and another from there to the second."""
    t = np.linspace(0.0, 0.5 * np.pi, 200)[:, None]
    first = 80.0 * ((1.0 - np.cos(t)) * [1.0, 0.0, 0.0] + np.sin(t) * [0.0, 0.0, 1.0])
    return np.concatenate([first, first[-1] + 80.0 * (np.sin(t[1:]) * [1.0, 0.0, 0.0] + (1.0 - np.cos(t[1:])) * [0.0, 1.0, 0.0])])


class Necks(unittest.TestCase):
    def test_the_middle_of_a_cut(self) -> None:
        some = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [9.0, 9.0, 9.0]])
        np.testing.assert_allclose(cuts.common(some, some[:2] + 0.3 * cuts.SAME), [1.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "share no corner"):
            cuts.common(some, some + 1.0)

    def test_the_middles_of_a_piece_of_neck(self) -> None:
        some = np.random.default_rng(1)
        z, t = some.uniform(0.0, 20.0, 20_000), some.uniform(0.0, 2.0 * np.pi, 20_000)
        tube = np.column_stack([3.0 * np.cos(t) + 0.2 * z, 3.0 * np.sin(t) - 0.1 * z, z])
        found = cuts.slices(tube)
        self.assertTrue((np.diff(found[:, 2]) < 0.0).all())
        self.assertLess(found[-1, 2], 1.6)
        self.assertGreater(found[0, 2], 18.4)
        np.testing.assert_allclose(found[:, 0], 0.2 * found[:, 2], atol=0.35)
        np.testing.assert_allclose(found[:, 1], -0.1 * found[:, 2], atol=0.35)

    def test_the_least_turn(self) -> None:
        one, other = np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.0, 0.8])
        turn = cuts.brought(one, other)
        np.testing.assert_allclose(turn @ one, other, atol=1e-12)
        np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(mend.angle(turn), np.degrees(np.arccos(0.8)))
        np.testing.assert_allclose(turn @ [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)

    def test_a_straight_line(self) -> None:
        found = cuts.line([[0.0, 0.0, 0.0], [0.0, 0.0, 30.0], [0.0, 0.0, 120.0]], np.array([0.0, 1.0, 0.5]))
        self.assertEqual(len(found.at), cuts.PLACES)
        self.assertAlmostEqual(found.long, 120.0)
        # Its places are as far from each other, and smoothing leaves its ends where they were.
        np.testing.assert_allclose(found.at[:, 2], 2.0 * np.arange(cuts.PLACES), atol=1e-9)
        np.testing.assert_allclose(found.ways, np.tile(np.eye(3), (cuts.PLACES, 1, 1)), atol=1e-12)

    def test_a_line_that_jumps_from_side_to_side_is_no_longer(self) -> None:
        some = np.random.default_rng(8)
        z = np.arange(0.0, 90.1, 0.75)
        rough = np.column_stack([some.normal(0.0, 0.5, len(z)), some.normal(0.0, 0.5, len(z)), z])
        rough[[0, -1], :2] = 0.0
        self.assertGreater(np.linalg.norm(np.diff(rough, axis=0), axis=1).sum(), 115.0)
        found = cuts.line(rough, np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(found.long, 90.0, delta=1.0)
        np.testing.assert_allclose(found.at[[0, -1]], rough[[0, -1]], atol=1e-9)
        # All its places are as far from the next.
        apart = np.linalg.norm(np.diff(found.at, axis=0), axis=1)
        self.assertLess(np.ptp(apart), 0.02)

    def test_a_bent_line_does_not_roll(self) -> None:
        t = np.linspace(0.0, 0.5 * np.pi, 200)
        bent = 80.0 * np.column_stack([np.zeros(200), 1.0 - np.cos(t), np.sin(t)])
        found = cuts.line(bent, np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(found.long, 40.0 * np.pi, delta=0.3)
        np.testing.assert_allclose(np.einsum("nji,njk->nik", found.ways, found.ways), np.tile(np.eye(3), (cuts.PLACES, 1, 1)), atol=1e-9)
        # It bends in one plane, so the way across it stays as it was, and the way ahead follows the bend.
        np.testing.assert_allclose(found.ways[:, :, 0], np.tile([1.0, 0.0, 0.0], (cuts.PLACES, 1)), atol=1e-9)
        np.testing.assert_allclose(found.ways[30, :, 2], [0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=0.01)
        np.testing.assert_allclose(found.ways[30, :, 1], [0.0, np.sqrt(0.5), -np.sqrt(0.5)], atol=0.01)

    def test_a_line_that_bends_twice(self) -> None:
        found = cuts.line(twice(), np.array([0.0, 1.0, 0.0]))
        # From the third axis to the first, and from there to the second. Brought there straight, the way across would have stayed the first axis.
        np.testing.assert_allclose(found.ways[0], np.eye(3), atol=0.12)
        np.testing.assert_allclose(found.ways[-1], [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], atol=0.12)

    def test_rolled(self) -> None:
        flat = cuts.line([[0.0, 0.0, 0.0], [0.0, 0.0, 60.0]], np.array([0.0, 1.0, 0.0]))
        found = flat.rolled(np.linspace(0.0, 0.5 * np.pi, cuts.PLACES))
        np.testing.assert_allclose(found.ways[0], np.eye(3), atol=1e-12)
        # A quarter turn about the way ahead takes the first way to the second.
        np.testing.assert_allclose(found.ways[-1][:, 0], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(found.ways[-1][:, 2], [0.0, 0.0, 1.0], atol=1e-12)
        self.assertEqual(found.long, flat.long)

    def test_how_far_bones_reach(self) -> None:
        straight = cuts.line([[0.0, 0.0, 0.0], [0.0, 0.0, 600.0]], np.array([0.0, 1.0, 0.0]))
        t = np.linspace(0.0, 2.0 * np.pi, 50)
        at = np.repeat(straight.at[10:-10], 50, axis=0)
        ring = at + np.tile(np.column_stack([np.cos(t), np.sin(t), 0.0 * t]), (len(at) // 50, 1)) * np.tile([3.0, 5.0], len(at) // 2)[:, None]
        self.assertAlmostEqual(cuts.spread(ring, straight), np.sqrt((9.0 + 25.0) / 2.0), places=6)

    def test_the_roll_of_the_skull(self) -> None:
        up = np.array([0.0, 1.0, 0.0])
        own = cuts.line([[0.0, 0.0, 0.0], [0.0, 0.0, 60.0]], up)
        other = cuts.line([[5.0, 0.0, 0.0], [65.0, 0.0, 0.0]], up)
        # What takes the one line to the other, and then a roll about the other.
        straight = other.ways[-1] @ own.ways[-1].T
        for degrees in (0.0, 35.0, -120.0):
            head = Rotation.from_rotvec([degrees, 0.0, 0.0], degrees=True).as_matrix() @ straight
            self.assertAlmostEqual(np.degrees(cuts.roll(own, other, head)), degrees)
            # Let in all along, it takes the line's last ways to the skull's.
            last = other.rolled(np.linspace(0.0, cuts.roll(own, other, head), cuts.PLACES)).ways[-1]
            np.testing.assert_allclose(last @ own.ways[-1].T, head, atol=1e-9)
        # It is the far end of a neck that bends twice that counts: its ways there are a quarter turn from those at the trunk.
        bent = cuts.line(twice(), up)
        self.assertAlmostEqual(np.degrees(cuts.roll(own, bent, bent.ways[-1] @ own.ways[-1].T)), 0.0)
        self.assertAlmostEqual(np.degrees(cuts.roll(own, bent, bent.ways[0] @ own.ways[0].T)), -90.0, delta=12.0)
        # A nod of the skull is no roll.
        self.assertAlmostEqual(cuts.roll(own, other, Rotation.from_rotvec([0.0, 0.0, 40.0], degrees=True).as_matrix() @ straight), 0.0)

    def test_bones_go_along_the_other_neck(self) -> None:
        up = np.array([0.0, 1.0, 0.0])
        own = cuts.line([[0.0, 0.0, 0.0], [0.0, 0.0, 60.0]], up)
        other = cuts.line([[5.0, 0.0, 100.0], [95.0, 0.0, 100.0]], up)
        middle = np.array([[0.0, 0.0, 30.0]])
        (found,) = cuts.along(own, other, middle, 0.5, 1.5)
        np.testing.assert_allclose(tailor.moved(middle, found), [[50.0, 0.0, 100.0]], atol=1e-6)
        # A place 2 mm above the line and 4 mm further on goes half as far above the other, and half as far again along it.
        np.testing.assert_allclose(tailor.moved(middle + [0.0, 2.0, 4.0], found), [[56.0, 1.0, 100.0]], atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(found[:3, :3]), 0.5 * 0.5 * 1.5)
        self.assertIsInstance(own, Line)


if __name__ == "__main__":
    unittest.main()
