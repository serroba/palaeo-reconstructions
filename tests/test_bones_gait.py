"""A filmed stride closed, brought to published angles and kept on its feet, on made-up strides whose answers are known."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones import gait
from bones.gait import AHEAD, RIGHT, UP

# The bones of a made-up leg as it hangs, and the share of the stride its foot is down.
LONG, DOWN = (66.0, 109.0, 76.0), 0.55


def about(axis: Any, degrees: float) -> Any:
    return Rotation.from_rotvec(np.radians(degrees) * np.asarray(axis)).as_matrix()


def leg(*below: float) -> list[Any]:
    """Three bones from the hip down, each so far below level: the first and the last point ahead of it, the middle one back."""
    return [long * np.array([way * np.cos(np.radians(one)), -np.sin(np.radians(one)), 0.0]) for long, way, one in zip(LONG, (1.0, -1.0, 1.0), below, strict=True)]


def reached(ways: Any, turns: Any) -> Any:
    """Where a row of bones ends once each is turned about the way to the right, and all of them about the way ahead."""
    return about(AHEAD, turns[-1]) @ sum(about(RIGHT, turn) @ way for turn, way in zip(turns, ways, strict=False))


class Closed(unittest.TestCase):
    def test_what_is_left_over_is_spread_and_fast_waves_are_dropped(self) -> None:
        at = np.linspace(0.0, 1.0, 61)
        wave = 3.0 * np.cos(2 * np.pi * at) + np.sin(2 * np.pi * 6 * at)
        rows = np.stack([5.0 + wave + 4.0 * at + 0.7 * np.cos(2 * np.pi * 7 * at), np.full(61, -2.0)], axis=1)
        there = np.arange(20) / 20
        wanted = 5.0 + 2.0 + 3.0 * np.cos(2 * np.pi * there) + np.sin(2 * np.pi * 6 * there)
        np.testing.assert_allclose(gait.even(rows, 20, 6), np.stack([wanted, np.full(20, -2.0)], axis=1), atol=1e-9)

    def test_one_row_of_numbers(self) -> None:
        at = np.linspace(0.0, 1.0, 31)
        np.testing.assert_allclose(gait.even(np.sin(2 * np.pi * at), 8, 2), np.sin(2 * np.pi * np.arange(8) / 8), atol=1e-9)

    def test_turns_go_round(self) -> None:
        at, base = np.linspace(0.0, 1.0, 81), about([0.6, 0.0, 0.8], 130.0)
        rows = np.array([about(UP, 20.0 * np.sin(2 * np.pi * one)) @ base for one in at])
        out = gait.even_turns(rows, 16, 4)
        np.testing.assert_allclose(out, [about(UP, 20.0 * np.sin(2 * np.pi * k / 16)) @ base for k in range(16)], atol=1e-6)

    def test_a_body_does_the_same_on_both_sides(self) -> None:
        at = np.arange(24) / 24
        # It yaws one way more than the other, and leans to the right all along.
        rows = np.array([about(UP, 6.0 * np.cos(2 * np.pi * one) + 2.0) @ about(AHEAD, 3.0) for one in at])
        out = gait.both_sides(rows)
        np.testing.assert_allclose(gait.MIRROR @ np.roll(out, 12, axis=0) @ gait.MIRROR, out, atol=1e-6)
        np.testing.assert_allclose(out[0], about(UP, 6.0), atol=2e-3)
        # What is the same on both sides already is left as it was.
        np.testing.assert_allclose(gait.both_sides(out), out, atol=1e-6)

    def test_a_body_s_path_is_the_same_on_both_sides(self) -> None:
        at = np.arange(24) / 24
        up, right = 9.0 + 3.0 * np.cos(4 * np.pi * at) + np.cos(2 * np.pi * at), 7.0 + 5.0 * np.sin(2 * np.pi * at) + np.sin(4 * np.pi * at)
        np.testing.assert_allclose(gait.swayed(np.stack([up, right], axis=1)), np.stack([3.0 * np.cos(4 * np.pi * at), 5.0 * np.sin(2 * np.pi * at)], axis=1), atol=1e-9)


class Angles(unittest.TestCase):
    def test_below_level(self) -> None:
        np.testing.assert_allclose(gait.below(np.array([[1.0, -1.0, 9.0], [0.0, -1.0, 0.0], [-1.0, -np.sqrt(3.0), 0.0], [1.0, 1.0, 0.0]]), 1.0), [45.0, 90.0, 120.0, -45.0])
        np.testing.assert_allclose(gait.below(np.array([[-1.0, -1.0, 9.0], [1.0, -np.sqrt(3.0), 0.0]]), -1.0), [45.0, 120.0])

    def test_in_a_joint(self) -> None:
        self.assertAlmostEqual(float(gait.between(np.array([0.0, -3.0, 0.0]), np.array([0.0, -1.0, 0.0]))), 180.0)
        self.assertAlmostEqual(float(gait.between(np.array([0.0, -3.0, 0.0]), np.array([2.0, 0.0, 0.0]))), 90.0)
        self.assertAlmostEqual(float(gait.between(np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.1]))), 5.7106, 3)

    def test_when_the_foot_is_down(self) -> None:
        self.assertEqual(gait.standing(10, 0.5).tolist(), [True] * 6 + [False] * 4)
        self.assertEqual(int(gait.standing(96, 0.5226).sum()), 51)

    def test_gently(self) -> None:
        share = gait.gently(100, DOWN)
        self.assertEqual((share[0], share[55]), (0.0, 1.0))
        self.assertTrue((np.diff(share[:56]) > 0).all() and (np.diff(share[55:]) < 0).all())
        # Halfway there it is half done, and it starts and stops slowly.
        self.assertAlmostEqual(float(gait.gently(101, 0.5)[25]), 0.5)
        self.assertLess(max(share[1], 1.0 - share[54], share[99], 1.0 - share[56]), 0.002)

    def test_a_bone_is_brought_to_what_was_asked(self) -> None:
        at = np.arange(40) / 40
        for ahead in (1.0, -1.0):
            with self.subTest(ahead=ahead):
                told = 60.0 + 25.0 * np.cos(2 * np.pi * at)
                ways = np.stack([ahead * np.cos(np.radians(told)), -np.sin(np.radians(told)), np.full(40, 0.3)], axis=1)
                turns = gait.brought(ways, ahead, 70.0, 30.0, DOWN)
                there = np.einsum("kij,kj->ki", gait.turned(turns, RIGHT), ways)
                found = gait.below(there, ahead)
                last = int(gait.standing(40, DOWN).sum()) - 1
                np.testing.assert_allclose([found[0], found[last]], [70.0, 30.0], atol=1e-9)
                # In between it goes as it did, and what is added goes evenly from the one to the other.
                np.testing.assert_allclose(found - told, -15.0 + (30.0 - told[last] + 15.0) * gait.gently(40, DOWN), atol=1e-9)
                np.testing.assert_allclose(there[:, 2], 0.3)

    def test_turned_is_right_handed(self) -> None:
        np.testing.assert_allclose(gait.turned(np.array([90.0, -90.0]), RIGHT) @ AHEAD, [UP, -UP], atol=1e-12)
        self.assertEqual(gait.turned(np.array(5.0), UP).shape, (1, 3, 3))


class Planted(unittest.TestCase):
    def test_a_course_is_read_from_a_foot_that_stands(self) -> None:
        stands = gait.standing(50, DOWN)
        along = np.arange(50) / 50
        fore, rise = np.where(along > 0.4, 30.0 * (along - 0.4), 0.0), np.where(along > 0.4, 50.0 * (along - 0.4), 0.0)
        seen = np.stack([80.0 - 300.0 * along + fore, rise - 210.0, np.full(50, 12.0)], axis=1)
        wild = seen.copy()
        # What the foot does in the air has no say.
        wild[~stands] += 99.0
        one = gait.course(wild, fore, rise, stands)
        np.testing.assert_allclose([one.stride, one.high, one.ahead, one.out], [300.0, 210.0, 80.0, 12.0], atol=1e-9)
        np.testing.assert_allclose(one.place(fore, rise), seen, atol=1e-9)

    def test_the_least_turns_that_reach(self) -> None:
        ways = leg(37.0, 88.0, 42.0)
        wanted = sum(ways) + np.array([6.0, -4.0, 5.0])
        turns = gait.least(ways, wanted)
        np.testing.assert_allclose(reached(ways, turns), wanted, atol=1e-5)
        best = minimize(lambda each: float(each @ each), np.zeros(4), constraints={"type": "eq", "fun": lambda each: reached(ways, each) - wanted}, options={"ftol": 1e-12, "maxiter": 500})
        np.testing.assert_allclose(turns, best.x, atol=2e-3)

    def test_nothing_is_turned_that_need_not_be(self) -> None:
        ways = leg(37.0, 88.0, 42.0)
        np.testing.assert_allclose(gait.least(ways, sum(ways)), 0.0, atol=1e-9)

    def test_a_place_out_of_reach_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not reach"):
            gait.least(leg(37.0, 88.0, 42.0), np.array([0.0, -300.0, 0.0]))

    def test_the_turns_go_back_through_the_air(self) -> None:
        rows = np.zeros((40, 2))
        last = int(gait.standing(40, DOWN).sum()) - 1
        rows[: last + 1, 0], rows[: last + 1, 1] = np.linspace(2.0, -6.0, last + 1), 1.0
        out = gait.through(rows, DOWN)
        np.testing.assert_allclose(out[: last + 1], rows[: last + 1])
        np.testing.assert_allclose(out[:, 1], 1.0)
        np.testing.assert_allclose(out[last + 1 :, 0], 2.0 - 8.0 * gait.gently(40, DOWN)[last + 1 :])
        self.assertTrue((np.diff(out[last:, 0]) > 0).all())
        self.assertEqual(rows[-1, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
