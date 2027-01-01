"""A head held still at the end of a row of joints, by hand and beside a solver that was written for anything."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import steady
from bones.simm import Array
from bones.steady import Neck


def turkey_like(many: int = 11) -> Neck:
    """A row that bends up near the body and down near the head."""
    return Neck(np.full(many, 14.0), np.linspace(25.0, -19.0, many), np.linspace(36.0, 32.0, many))


class Course(unittest.TestCase):
    def test_a_thrust_goes_from_rest_to_rest(self) -> None:
        np.testing.assert_allclose(steady.thrust(np.array([-1.0, 0.0, 0.5, 1.0, 2.0])), [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-15)
        # 10/64 - 15/256 + 6/1024, by hand.
        self.assertAlmostEqual(float(steady.thrust(np.array(0.25))), 0.103515625, places=12)
        near = steady.thrust(np.array([0.0, 1e-3, 1.0 - 1e-3, 1.0]))
        self.assertLess(near[1], 1e-7)
        self.assertLess(1.0 - near[2], 1e-7)

    def test_the_head_is_still_for_its_share_and_gets_on_by_a_step(self) -> None:
        along, still = steady.held(200, 2, 50.0, 0.4, 0.0)
        # Thrusts from 0 to 60 and from 100 to 160, and still between.
        np.testing.assert_array_equal(np.flatnonzero(still), np.r_[60:100, 160:200])
        np.testing.assert_allclose(along[still], np.repeat([50.0, 100.0], 40), atol=1e-12)
        self.assertAlmostEqual(along[0], 0.0, places=12)
        self.assertAlmostEqual(along[30], 25.0, places=12)
        self.assertGreaterEqual(float(np.diff(along).min()), 0.0)

    def test_a_thrust_begins_when_it_is_told_to(self) -> None:
        plain, _ = steady.held(200, 2, 50.0, 0.4, 0.0)
        for begins, moments in ((0.2, 20), (-0.25, -25)):
            later, still = steady.held(200, 2, 50.0, 0.4, begins)
            np.testing.assert_allclose(later, np.interp(np.arange(200) - moments, np.arange(-200, 400), np.concatenate([plain - 100.0, plain, plain + 100.0])), atol=1e-9)
            self.assertEqual(int(still.sum()), 80)

    def test_a_head_that_never_moves_is_refused(self) -> None:
        for share in (1.0, 1.2, -0.1):
            with self.assertRaises(ValueError):
                steady.held(10, 2, 1.0, share, 0.0)


class Bends(unittest.TestCase):
    def test_the_row_is_laid_by_its_bends(self) -> None:
        neck = Neck(np.array([10.0, 5.0]), np.zeros(2), np.full(2, 100.0))
        places = steady.along(neck, np.array([0.0, 90.0]), np.array([[90.0, -90.0], [0.0, 90.0]]))
        np.testing.assert_allclose(places[0], [[0.0, 0.0], [0.0, 10.0], [5.0, 10.0]], atol=1e-12)
        np.testing.assert_allclose(places[1], [[0.0, 0.0], [0.0, 10.0], [-5.0, 10.0]], atol=1e-12)

    def test_a_joint_uses_its_reach_from_its_middle(self) -> None:
        neck = Neck(np.ones(3), np.array([10.0, 0.0, -20.0]), np.array([30.0, 10.0, 40.0]))
        np.testing.assert_allclose(steady.used(neck, np.array([[40.0, 0.0, -40.0]])), [[1.0, 0.0, -0.5]])

    def test_a_head_where_the_middles_put_it_bends_nothing(self) -> None:
        neck, base = turkey_like(), np.array([12.0])
        there = steady.along(neck, base, neck.middle[None])[:, -1]
        bends, reached = steady.bent(neck, base, there)
        np.testing.assert_allclose(bends[0], neck.middle, atol=1e-9)
        self.assertTrue(reached.all())
        self.assertAlmostEqual(steady.effort(neck, bends), 0.0, places=9)

    def test_how_hard_a_row_is_bent(self) -> None:
        neck = Neck(np.ones(2), np.array([10.0, 0.0]), np.array([20.0, 10.0]))
        # A half, nothing, nothing and a whole: the root of a quarter and one over four.
        self.assertAlmostEqual(steady.effort(neck, np.array([[20.0, 0.0], [10.0, -10.0]])), (1.25 / 4.0) ** 0.5)

    def test_it_is_the_same_wherever_it_begins(self) -> None:
        neck, base = turkey_like(), np.array([5.0, 5.0, 5.0])
        goal = np.array([[70.0, 80.0], [40.0, 95.0], [95.0, 60.0]])
        plain, _ = steady.bent(neck, base, goal)
        other, reached = steady.bent(neck, base, goal, steady.bent(neck, base, goal + [6.0, -8.0])[0])
        self.assertTrue(reached.all())
        np.testing.assert_allclose(other, plain, atol=1e-3)

    def test_no_row_lies_easier(self) -> None:
        """A solver for anything, begun at the answer and at the middles, finds nothing better, also where joints are at their end."""
        neck = turkey_like()
        rng = np.random.default_rng(3)
        base = rng.uniform(-5.0, 25.0, 16)
        goal = np.column_stack([rng.uniform(0.0, 110.0, 16), rng.uniform(45.0, 110.0, 16)])
        bends, reached = steady.bent(neck, base, goal)
        self.assertGreaterEqual(int(reached.sum()), 12)
        self.assertTrue((np.abs(steady.used(neck, bends[reached])) > 1.0 - 1e-9).any())
        for k in np.flatnonzero(reached):

            def off(asked: Array, k: int = int(k)) -> Array:
                out: Array = steady.along(neck, base[k : k + 1], asked[None])[0, -1] - goal[k]
                return out

            np.testing.assert_allclose(off(bends[k]), 0.0, atol=2e-4)
            mine = float((steady.used(neck, bends[k]) ** 2).sum())
            for start in (bends[k], neck.middle):
                other = minimize(
                    lambda asked: float((steady.used(neck, asked) ** 2).sum()), start, method="SLSQP", constraints=[{"type": "eq", "fun": off}],
                    bounds=list(zip(neck.middle - neck.reach, neck.middle + neck.reach, strict=True)), options={"maxiter": 400, "ftol": 1e-12},
                )  # fmt: skip
                if other.success and np.abs(off(other.x)).max() < 1e-6:
                    self.assertLess(mine, float(other.fun) + 1e-4)

    def test_no_joint_goes_beyond_its_reach(self) -> None:
        neck = turkey_like()
        bends, _ = steady.bent(neck, np.zeros(4), np.array([[90.0, 30.0], [-60.0, 20.0], [400.0, 0.0], [0.0, 0.0]]))
        self.assertLessEqual(float(np.abs(steady.used(neck, bends)).max()), 1.0 + 1e-9)

    def test_a_place_out_of_reach_is_said_to_be(self) -> None:
        neck = turkey_like()
        bends, reached = steady.bent(neck, np.zeros(2), np.array([[200.0, 0.0], [80.0, 70.0]]))
        self.assertEqual(reached.tolist(), [False, True])
        self.assertEqual(bends.shape, (2, 11))

    def test_the_moments_do_not_touch_each_other(self) -> None:
        neck, base, goal = turkey_like(), np.array([0.0, 10.0, 20.0]), np.array([[90.0, 70.0], [30.0, 90.0], [60.0, 60.0]])
        together, _ = steady.bent(neck, base, goal)
        for k in range(3):
            alone, _ = steady.bent(neck, base[k : k + 1], goal[k : k + 1])
            np.testing.assert_allclose(alone[0], together[k], atol=1e-4)

    def test_a_row_that_cannot_be_is_refused(self) -> None:
        for long, middle, reach in (([1.0], [0.0, 0.0], [1.0]), ([1.0], [0.0], [0.0]), ([0.0], [0.0], [1.0])):
            with self.assertRaises(ValueError):
                Neck(np.array(long), np.array(middle), np.array(reach))


class Bones(unittest.TestCase):
    def test_waves_are_found_again(self) -> None:
        at = np.arange(0.0, 60.0, 0.5)
        far, strong = steady.repeat(3.0 + 0.02 * at + np.cos(2.0 * np.pi * at / 13.5), 0.5, 9.0, 19.0)
        self.assertAlmostEqual(far, 13.5, delta=0.51)
        self.assertGreater(strong, 0.6)
        with self.assertRaises(ValueError):
            steady.repeat(np.full(50, 2.0), 1.0, 9.0, 19.0)

    def test_a_line_is_told_again_in_even_lengths(self) -> None:
        corner = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
        np.testing.assert_allclose(steady.evenly(corner, 4), [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0]], atol=1e-12)


class Frames(unittest.TestCase):
    def test_the_least_turn_brings_one_way_to_the_other(self) -> None:
        one, other = np.array([1.0, 0.0, 0.0]), np.array([0.6, 0.0, 0.8])
        turn = steady.turned(one, other)
        np.testing.assert_allclose(turn @ one, other, atol=1e-12)
        np.testing.assert_allclose(turn @ [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
        with self.assertRaises(ValueError):
            steady.turned(one, -one)

    def test_a_straight_line_is_wrung_where_its_joints_let_it(self) -> None:
        line = np.column_stack([np.arange(4.0), np.zeros(4), np.zeros(4)])
        c, s = np.cos(np.radians(40.0)), np.sin(np.radians(40.0))
        head = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        got, wrung = steady.frames(line, np.eye(3), head, np.array([1.0, 0.0, 2.0, 1.0]))
        self.assertAlmostEqual(wrung, 40.0, places=9)
        for frame, angle in zip(got, (10.0, 10.0, 30.0), strict=True):
            np.testing.assert_allclose(frame[:, 0], [1.0, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(frame[:, 1], [0.0, np.cos(np.radians(angle)), np.sin(np.radians(angle))], atol=1e-12)

    def test_a_line_bent_in_one_plane_is_not_wrung(self) -> None:
        line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.7, 0.7, 0.0], [1.7, 1.7, 0.0]])
        head = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        got, wrung = steady.frames(line, np.eye(3), head, np.ones(4))
        self.assertAlmostEqual(wrung, 0.0, places=9)
        for frame, way in zip(got, np.diff(line, axis=0), strict=True):
            np.testing.assert_allclose(frame[:, 0], way / np.linalg.norm(way), atol=1e-12)
            np.testing.assert_allclose(frame[:, 2], [0.0, 0.0, 1.0], atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(frame)), 1.0, places=12)

    def test_every_joint_must_say_how_far_it_is_wrung(self) -> None:
        with self.assertRaises(ValueError):
            steady.frames(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.eye(3), np.eye(3), np.ones(1))


if __name__ == "__main__":
    unittest.main()
