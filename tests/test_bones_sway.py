"""Tests for how an animal carries its weight over its feet: on walks whose every number is known, and on the made-up bird of the tests for `bones_bird`."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_step
import bones_sway as study
import test_bones_bird as made
from bones import clear, osim, sway, walks
from bones.simm import Array

SOLE = np.array([[-0.2, -0.05], [0.3, -0.05], [0.3, 0.05], [-0.2, 0.05]])


def walked(**changed: Any) -> sway.Walked:
    """Two steps in ten moments: the weight goes ahead a tenth of a metre each and from over the right foot to over the left and back, the right foot down in the first six and the left in the last six."""
    ahead = np.arange(10) * 0.1
    aside = np.array([0.1, 0.06, 0.02, -0.02, -0.06, -0.1, -0.06, -0.02, 0.02, 0.06])
    down = np.array([[k < 6, k >= 4] for k in range(10)])
    under = tuple(np.array([SOLE + [0.2 + 0.4 * n, line]] * 10) for n, line in enumerate((0.1, -0.1)))
    one = sway.Walked(np.arange(10) * 0.5, np.stack([ahead, np.full(10, 2.0), aside], axis=1), down, (0.1, -0.1), (under[0], under[1]), (2.0, 2.5))
    return replace(one, **changed)


class Pendulum(unittest.TestCase):
    def fallen(self, height: float, step: float) -> float:
        """The share by going through the fall in small steps: from midway toward a foot one unit off to the right, with the speed that brings the weight back midway when the step is over."""
        push, count = 9.81 / height, 20000
        dt = step / count

        def go(speed: float) -> tuple[float, float]:
            # How far from the foot, less than nought on its left, and the nearest it came.
            x, v, near = -1.0, speed, 1.0
            for _ in range(count):
                v += push * x * dt / 2
                x += v * dt
                v += push * x * dt / 2
                near = min(near, -x)
            return x, near

        low, high = 0.0, math.sqrt(push)
        for _ in range(40):
            speed = (low + high) / 2
            # Too fast, and the weight goes farther toward the foot and comes back late.
            low, high = (low, speed) if go(speed)[0] > -1.0 else (speed, high)
        return 1.0 - go((low + high) / 2)[1]

    def test_the_share_is_what_falling_in_small_steps_gives(self) -> None:
        for height, step in ((0.134, 0.26), (2.5, 1.5)):
            with self.subTest(height=height):
                self.assertAlmostEqual(sway.pendulum(height, step), self.fallen(height, step), places=4)

    def test_a_slow_step_goes_all_the_way_and_a_quick_one_nowhere(self) -> None:
        self.assertGreater(sway.pendulum(1.0, 20.0), 0.9999)
        self.assertLess(sway.pendulum(1.0, 0.01), 0.001)
        self.assertAlmostEqual(sway.beat(9.81, 3.0), 3.0)
        self.assertAlmostEqual(sway.beat(4 * 9.81, 3.0), 1.5)
        self.assertAlmostEqual(sway.pendulum(2.0, 1.0, 5.0), 1.0 - 1.0 / math.cosh(math.sqrt(2.5) / 2.0))

    def test_no_height_and_no_time_are_refused(self) -> None:
        for height, step in ((0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)):
            with self.subTest(height=height, step=step), self.assertRaisesRegex(ValueError, "takes a height"):
                sway.beat(height, step)


class Sums(unittest.TestCase):
    def test_the_way_ahead_comes_first_and_the_right_last(self) -> None:
        # Ahead is along z here, so the animal's right is along minus x. What the way does upward is not heeded.
        np.testing.assert_allclose(sway.turned(np.array([[1.0, 2.0, 3.0]]), (0.0, 5.0, 2.0)), [[3.0, 2.0, -1.0]], atol=1e-12)
        np.testing.assert_allclose(sway.turned(np.eye(3), (1.0, 0.0, 0.0)), np.eye(3), atol=1e-12)

    def test_the_feet_change_when_the_other_carries_more(self) -> None:
        self.assertEqual(sway.changes(np.array([3, 2, 1, 1, 2, 5]), np.array([0, 1, 1, 4, 3, 1])), [2, 5])
        self.assertEqual(sway.changes(np.ones(4), np.zeros(4)), [])

    def test_the_weight_is_inside_the_outline_of_the_feet_that_are_down(self) -> None:
        far = sway.inside(walked())
        # Over the right foot's line, 0.2 behind its middle, which is where its outline ends.
        self.assertAlmostEqual(far[0], 0.0)
        self.assertAlmostEqual(far[1], 0.01)
        self.assertAlmostEqual(far[3], -0.07)
        # Both feet are down, and what lies between them counts.
        self.assertGreater(far[4], 0.05)
        air = walked()
        air.down[7] = False
        self.assertTrue(math.isnan(sway.inside(air)[7]))
        self.assertEqual(int(np.isnan(sway.inside(air)).sum()), 1)
        # And a foot is where it is at that moment.
        slid = walked()
        slid.under[0][3] -= [0.0, 0.12]
        self.assertAlmostEqual(sway.inside(slid)[3], 0.05)

    def test_hofs_margin_is_to_the_foot_from_where_the_weight_is_going(self) -> None:
        one = walked()
        found, pace = sway.margins(one), math.sqrt(9.81 / 2.0)
        self.assertEqual([int(k) for k in np.flatnonzero(np.isnan(found))], [4, 5])
        # Going left at 0.08 a second, away from the right foot; and going right, away from the left.
        self.assertAlmostEqual(found[2], 0.1 - (0.02 - 0.08 / pace))
        self.assertAlmostEqual(found[7], (-0.02 + 0.08 / pace) + 0.1)
        # The pendulum is as high as the weight is above the ground, and not above nought.
        self.assertAlmostEqual(sway.margins(replace(one, floor=1.0))[2], 0.1 - (0.02 - 0.08 / math.sqrt(9.81)))

    def test_what_is_done_on_one_foot(self) -> None:
        # One foot alone at eight of ten moments, and half of what lies on either side of the two others.
        time, gone = sway.on_one_foot(walked())
        self.assertAlmostEqual(time, 7 / 9)
        self.assertAlmostEqual(gone, 7 / 9)
        still = walked()
        still.weight[:, 0] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        self.assertAlmostEqual(sway.on_one_foot(still)[1], 0.0)
        # A leap from a moment on both feet to one on one foot goes half to each.
        still.weight[:, 0] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        self.assertAlmostEqual(sway.on_one_foot(still)[1], 0.5)
        uneven = walked(times=np.array([0.0, 1, 2, 3, 4, 14, 15, 16, 17, 18]))
        self.assertAlmostEqual(sway.on_one_foot(uneven)[0], 7 / 18)

    def test_every_footfall_is_told_with_its_outline_halfway(self) -> None:
        one = walked()
        one.under[1][7] += [0.0, 0.5]
        one.down[0, 1] = True
        falls = sway.footfalls(one)
        self.assertEqual([fall[:3] for fall in falls], [(1, 0, 0), (0, 0, 5), (1, 4, 9)])
        np.testing.assert_allclose(falls[1][3].mean(axis=0), [0.25, 0.1])
        # The left foot's second time runs from the fourth moment to the ninth, and halfway is the sixth.
        np.testing.assert_allclose(falls[2][3].mean(axis=0), [0.65, -0.1])
        one.under[1][6] += [0.0, 0.5]
        np.testing.assert_allclose(sway.footfalls(one)[2][3].mean(axis=0), [0.65, 0.4])

    def test_what_is_told_of_a_walk(self) -> None:
        told: Any = sway.summed(walked(floor=0.5))
        for name, value in {"speed_m_s": 0.2, "step_s": 2.25, "height_m": 1.5, "between_m": 0.2, "sway_m": 0.2, "sway_heights": 0.2 / 1.5, "share": 1.0, "beat": 2.25 * math.sqrt(9.81 / 1.5)}.items():
            self.assertAlmostEqual(told[name], value, msg=name)
        self.assertEqual(told["steps_s"], [2.0, 2.5])
        self.assertEqual(told["pendulum_of_each"], [sway.pendulum(1.5, 2.0), sway.pendulum(1.5, 2.5)])
        self.assertAlmostEqual(told["pendulum"], sway.pendulum(1.5, 2.25))
        far = sway.inside(walked())[[0, 1, 2, 3, 6, 7, 8, 9]]
        self.assertAlmostEqual(told["inside"]["one_foot"], float(np.mean(far >= 0.0)))
        np.testing.assert_allclose(told["inside"]["in_m"], [far.min(), np.median(far), far.max()], atol=1e-12)
        self.assertAlmostEqual(told["least_margin_m"], float(np.nanmin(sway.margins(walked(floor=0.5)))))

    def test_feet_on_one_line_have_nothing_between_them(self) -> None:
        # A twentieth of a height of two metres is a tenth.
        self.assertIsNone(sway.summed(walked(lines=(0.04, -0.05)))["share"])
        self.assertIsNone(sway.summed(walked(lines=(-0.04, 0.05)))["share"])
        self.assertAlmostEqual(float(sway.summed(walked(lines=(0.06, -0.05)))["share"]), 0.2 / 0.11)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "to the right of the left's"):
            sway.summed(walked(lines=(-0.1, 0.1)))

    def test_nought_is_told_as_nought(self) -> None:
        one = walked()
        one.weight[:, 0] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1 - 1e-9]
        told: Any = sway.summed(one)
        self.assertEqual(math.copysign(1.0, told["one_foot"]["way"]), 1.0)
        self.assertEqual(told["one_foot"]["way"], 0.0)


# The made-up bird's walk, told at forty moments. Its weight is ten times the least a foot carries here when both share it.
COUNT = 40
ROWS = made.stepped(COUNT, 0.0, 0.3)
NAMES = tuple(f"{own}_ground_force_{kind}{axis}" for own in "LR" for kind in "vp" for axis in "xyz")
MASS = made.MASS["Body"] + 2 * sum(made.MASS[name] for name in ("thigh", "crus", "pes", "digits"))
# The right foot carries more up to the fifth moment, then the left up to the nineteenth, then the right again up to the thirty-first.
TURNS = (5, 19, 31)


def pressing(rows: Array, times: Array | None = None) -> tuple[osim.Motion, osim.Motion]:
    """The motion and its forces: each foot pressed at a place of its own, harder the later it is."""
    told = np.zeros((len(rows), len(NAMES)))
    clock = 0.02 * np.arange(len(rows)) if times is None else times
    for k in range(len(rows)):
        right = k < TURNS[0] or TURNS[1] <= k < TURNS[2]
        for own, heavy in (("R", right), ("L", not right)):
            # It walks along minus x, so its right is along minus z.
            where = -0.05 if own == "R" else 0.0
            told[k, NAMES.index(f"{own}_ground_force_vy")] = (3.0 + 0.05 * k) if heavy else 0.7 if k % 14 == 5 else 0.11 if k % 3 == 0 else 0.04
            told[k, NAMES.index(f"{own}_ground_force_vz")] = 0.2 if heavy else 0.0
            told[k, NAMES.index(f"{own}_ground_force_pz")] = where + 0.0005 * k
    return osim.Motion(made.COLUMNS, clock, rows), osim.Motion(NAMES, clock, told)


def deposit(**changed: Any) -> bird.Deposit:
    shapes = {}
    for file in ("Pelvis", "Head_neck", "Trunk_wings", *(f"{own}_{file.removesuffix('.obj')}" for own in "LR" for files in made.FILES.values() for file in files)):
        shapes[f"{file}.obj"] = osim.read_mesh(made.LEFT if file.startswith("L_") else made.SQUARE, (made.LONG, 1.0, 1.0))
    pair = changed.get("pair", pressing(ROWS))
    return bird.Deposit(osim.read(made.written()), {"walk": pair, "run": changed.get("run", pair)}, shapes)


def weighed(k: int) -> Array:
    """Where the made-up bird's weight is, by SciPy's turns: every part's is at its own body's place."""
    world = made.by_hand(dict(zip(made.COLUMNS, ROWS[k], strict=True)))
    parts = [("Body", "Body"), *((f"{word}_{name}", name) for word in ("Left", "Right") for name in ("thigh", "crus", "pes", "digits"))]
    return np.asarray(sum(made.MASS[name] * world[body][:3, 3] for body, name in parts) / MASS)


class Bird(unittest.TestCase):
    def test_one_stride_is_from_the_first_change_of_feet_to_the_third(self) -> None:
        self.assertEqual(study.whole([5, 19, 31]), slice(5, 32))
        for changes in ([5, 19], [5, 19, 31, 40]):
            with self.subTest(changes=changes), self.assertRaisesRegex(SystemExit, f"change {len(changes)} times"):
                study.whole(changes)

    def test_the_weight_the_feet_and_the_steps(self) -> None:
        one, extra = study.from_bird(deposit(), "walk")
        self.assertEqual(len(one.times), TURNS[2] - TURNS[0] + 1)
        self.assertAlmostEqual(one.times[0], 0.1)
        np.testing.assert_allclose(one.steps_s, (0.28, 0.24))
        way = weighed(TURNS[2]) - weighed(TURNS[0])
        np.testing.assert_allclose(extra["way"], way, atol=1e-12)
        ahead = np.array([way[0], 0.0, way[2]]) / math.hypot(way[0], way[2])
        right = np.array([-ahead[2], 0.0, ahead[0]])
        for k in (0, 11, 26):
            hand = weighed(TURNS[0] + k)
            np.testing.assert_allclose(one.weight[k], [hand @ ahead, hand[1], hand @ right], atol=1e-12)
        # A stride's weight ends as far to the side as it began: that is what its way ahead is.
        self.assertAlmostEqual(one.weight[0, 2], one.weight[-1, 2])
        # Down while it carries more than a twentieth of the bird: 0.25 newtons, which the odd light touch is and the brush is not.
        light = [k for k in range(TURNS[0], TURNS[2] + 1) if k % 14 == 5]
        for k in range(len(one.times)):
            at = k + TURNS[0]
            heavy = TURNS[1] <= at < TURNS[2]
            self.assertEqual(list(one.down[k]), [heavy or at in light, not heavy or at in light], at)
        # Each foot's line is where it pressed, by how hard it did, and only while it was down.
        for n, own in enumerate("RL"):
            told = pressing(ROWS)[1]
            rows = [k for k in range(TURNS[0], TURNS[2] + 1) if one.down[k - TURNS[0], n]]
            force, place = (np.array([told.column(f"{own}_ground_force_{name}")[k] for k in rows]) for name in ("vy", "pz"))
            self.assertAlmostEqual(one.lines[n], float((force * place).sum() / force.sum()) * right[2])

    def test_the_toes_are_where_the_foot_is(self) -> None:
        one, extra = study.from_bird(deposit(), "walk")
        for k in (0, 20):
            world = made.by_hand(dict(zip(made.COLUMNS, ROWS[k + TURNS[0]], strict=True)))
            for n, (word, start) in enumerate((("Right", 0.0), ("Left", 0.003 * made.LONG))):
                self.assertEqual(one.under[n].shape, (len(one.times), 12, 2))
                corner = world[f"{word}_digits"] @ [start, 0.0, 0.0, 1.0]
                np.testing.assert_allclose(one.under[n][k][0], sway.turned(corner[None, :3], extra["way"])[0][[0, 2]], atol=1e-12)

    def test_what_the_answer_is_said_to_hang_on(self) -> None:
        plain, _ = study.from_bird(deposit(), "walk")
        bases, _ = study.from_bird(deposit(), "walk", joints=True)
        world = [made.by_hand(dict(zip(made.COLUMNS, row, strict=True))) for row in ROWS[TURNS[0] : TURNS[2] + 1]]
        way = weighed(TURNS[2]) - weighed(TURNS[0])
        force = pressing(ROWS)[1].column("R_ground_force_vy")[TURNS[0] : TURNS[2] + 1]
        aside = sway.turned(np.array([one["Right_digits"][:3, 3] for one in world]), way)[:, 2]
        self.assertAlmostEqual(bases.lines[0], float(np.average(aside[plain.down[:, 0]], weights=force[plain.down[:, 0]])))
        np.testing.assert_allclose(bases.weight, plain.weight)
        _, extra = study.from_bird(deposit(), "walk", by_feet=True)
        gone = [world[-1][f"{word}_digits"][:3, 3] - world[0][f"{word}_digits"][:3, 3] for word in ("Right", "Left")]
        np.testing.assert_allclose(extra["way"], gone[0] + gone[1], atol=1e-12)
        # With more asked of a foot than a light touch is, there are fewer moments with both down.
        both = [int(study.from_bird(deposit(), "walk", carries=share)[0].down.all(axis=1).sum()) for share in (0.01, 0.05, 0.3)]
        self.assertEqual(both, [11, 2, 0])

    def test_forces_told_at_other_moments_are_refused(self) -> None:
        motion, told = pressing(ROWS)
        with self.assertRaisesRegex(SystemExit, "the walk's motion and its forces"):
            study.from_bird(deposit(pair=(motion, replace(told, times=told.times + 1e-3))), "walk")

    def test_the_sway_is_found_again_from_the_sideways_force_alone(self) -> None:
        times = np.linspace(0.0, 1.0, 2001)
        aside = 0.02 * np.sin(2 * math.pi * times) + 0.3 * times
        one = replace(walked(), times=times, weight=np.stack([times, np.ones(2001), aside], axis=1))
        push = np.zeros((2001, 3))
        push[:, 2] = -0.5 * 0.02 * (2 * math.pi) ** 2 * np.sin(2 * math.pi * times)
        push[:, 0] = 7.0
        told = study.pushed(one, push, 0.5)
        self.assertAlmostEqual(told["from_forces_m"], told["from_bones_m"], places=4)
        self.assertGreater(told["alike"], 0.9999)
        half = study.pushed(one, push / 2, 0.5)
        self.assertAlmostEqual(half["from_forces_m"], told["from_forces_m"] / 2, places=6)
        self.assertAlmostEqual(half["from_bones_m"], told["from_bones_m"])


ORDER = ("pelvis", "femur", "pes", "pes_L", "ground", "ground2")


def filed(folder: Path, spoil: bool = False) -> walks.Walk:
    """A made-up Tyrannosaurus's walk as Bones V21 writes one: twelve frames, its right foot lifted in the last six."""
    world = np.tile(np.eye(4), (12, len(ORDER), 1, 1))
    world[:, 0, :3, 3] = [[0.1 * k, 3.0, 0.02 * k] for k in range(12)]
    world[:, 2, :3, 3], world[:, 3, :3, 3] = [0.5, 0.0, 0.2], [0.4, 0.0, -0.3]
    world[:, 4, :3, 3], world[:, 5, :3, 3] = [0.0, 0.0, 0.21], [0.0, 0.0, -0.31]
    # The ground under a foot that swivels slides a little, for a while.
    world[8:, 4, 2, 3] += 0.05
    square = np.array([[x, y, z] for x in (-0.3, 0.3) for y in (0.0, 0.1) for z in (-0.1, 0.1)])
    held: dict[str, Any] = {"segments": np.array(ORDER), "walks": np.array(["made"]), "made.world": world, "parts": np.array(["femur", "pes", "pes_L"]), "hips": np.array(["pubis"])}
    held["made.weight"] = np.stack([0.1 * np.arange(12), np.full(12, 2.4), np.linspace(0.2, -0.3, 12)], axis=1)
    held["made.down"] = np.array([[k < 6, True] for k in range(12)])
    for n, part in enumerate(("femur", "pes", "pes_L", "pubis")):
        held[f"shape.{part}.corners"], held[f"shape.{part}.faces"] = square * (n + 1), np.array([[0, 1, 2], [1, 2, 3]]) + n
    path = folder / "poses.npz"
    np.savez(path, **held)
    mark = clear.marked(walks.held(path), ["made"])
    np.savez(path, **held, marked=np.array("other" if spoil else mark))
    return walks.Walk("made", "made-up", "made", path, path, path)


class Rex(unittest.TestCase):
    def test_the_walk_is_read_as_the_birds_is(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            one = study.from_rex(filed(Path(folder)))
        self.assertAlmostEqual(one.times[1], 1 / 24)
        np.testing.assert_allclose(one.lines, (0.21, -0.31))
        np.testing.assert_allclose(one.weight[3], [0.3, 2.4, 0.2 - 0.5 * 3 / 11])
        self.assertEqual(one.down.sum(axis=0).tolist(), [6, 12])
        self.assertEqual(one.steps_s, (bones_step.WHOLE + bones_step.SHIFT,))
        np.testing.assert_allclose(one.under[0][5].min(axis=0), [0.5 - 0.6, 0.2 - 0.2])
        np.testing.assert_allclose(one.under[1][5].max(axis=0), [0.4 + 0.9, -0.3 + 0.3], atol=1e-12)

    def test_shapes_of_another_walk_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "not the ones the bones' shapes were handed over with"):
            study.from_rex(filed(Path(folder), spoil=True))

    def test_what_a_pendulum_does_at_each_pace(self) -> None:
        told = study.paced({"step_s": 4.0, "height_m": 2.0, "between_m": 0.5})
        self.assertEqual({name: one["steps_a_second"] for name, one in told.items()}, {"filmed": 0.25, "slowest": 0.41, "likeliest": 0.66, "quickest": 0.84})
        for one in told.values():
            share = 1.0 - 1.0 / math.cosh(math.sqrt(9.81 / 2.0) / one["steps_a_second"] / 2.0)
            self.assertAlmostEqual(one["share"], share)
            self.assertAlmostEqual(one["sway_m"], share / 2.0)
            self.assertAlmostEqual(one["beat"], math.sqrt(9.81 / 2.0) / one["steps_a_second"])


class Study(unittest.TestCase):
    def test_the_parts_are_handed_over_where_they_are(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            walk = filed(Path(folder))
            # The run is another motion, and only its numbers are told.
            found, shown = study.study(deposit(run=pressing(made.stepped(COUNT, 6.0, 0.2))), walk)
            rex = study.from_rex(walk)
        one, extra = study.from_bird(deposit(), "walk")
        self.assertEqual(list(shown["bird.parts"]), ["Pelvis", "Head_neck", "Trunk_wings", *(f"{own}_{part}" for own in "RL" for part in ("thigh", "crus", "pes", "digits"))])
        self.assertEqual(list(shown["rex.parts"]), ["femur", "pes", "pes_L", "pubis"])
        k = 9
        world = made.by_hand(dict(zip(made.COLUMNS, ROWS[k + TURNS[0]], strict=True)))
        for part, body, corner in (("L_digits", "Left_digits", (0.01 * made.LONG, 0.0, 0.0)), ("R_crus", "Right_crus", (0.01 * made.LONG, 0.0, 0.0)), ("Pelvis", "Body", (0.01 * made.LONG, 0.0, 0.0))):
            b = list(shown["bird.parts"]).index(part)
            points = shown[f"bird.shape.{part}.points"]
            np.testing.assert_allclose(points[1], corner, atol=1e-12)
            there = shown["bird.world"][k, b] @ [*points[1], 1.0]
            np.testing.assert_allclose(there[:3], sway.turned((world[body] @ [*corner, 1.0])[None, :3], extra["way"])[0], atol=1e-12)
        # Three toes of four corners and two triangles each, the later ones counted on from the earlier.
        faces = shown["bird.shape.R_digits.faces"]
        self.assertEqual(faces.tolist(), [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [8, 9, 10], [8, 10, 11]])
        self.assertEqual(len(shown["bird.shape.R_digits.points"]), 12)
        np.testing.assert_allclose(shown["rex.world"][4, 3][:3, 3], [0.4, 3.0, 0.08])
        self.assertEqual(shown["rex.shape.pubis.faces"].tolist(), [[3, 4, 5], [4, 5, 6]])
        for who, walk_of in (("bird", one), ("rex", rex)):
            falls = sway.footfalls(walk_of)
            self.assertEqual(shown[f"{who}.falls"].tolist(), [list(fall[:3]) for fall in falls])
            for n, fall in enumerate(falls):
                np.testing.assert_allclose(shown[f"{who}.print.{n}"], fall[3])
            np.testing.assert_allclose(shown[f"{who}.weight"], walk_of.weight)
            np.testing.assert_allclose(shown[f"{who}.lines"], walk_of.lines)
            np.testing.assert_allclose(shown[f"{who}.times"], walk_of.times)
            np.testing.assert_array_equal(shown[f"{who}.down"], walk_of.down)
        self.assertEqual(found["walks"]["walk"], sway.summed(one))
        self.assertEqual(found["walks"]["rex"], sway.summed(rex))
        self.assertNotEqual(found["walks"]["run"], found["walks"]["walk"])
        self.assertNotEqual(found["hangs_on"]["down_from_0.02"], found["walks"]["walk"]["share"])
        self.assertNotEqual(found["hangs_on"]["down_from_0.15"], found["walks"]["walk"]["share"])
        hangs = {name: study.from_bird(deposit(), "walk", **how)[0] for name, how in (("lines_at_the_joint", {"joints": True}), ("ahead_by_the_feet", {"by_feet": True}), ("down_from_0.02", {"carries": 0.02}), ("down_from_0.15", {"carries": 0.15}))}
        self.assertEqual(found["hangs_on"], {name: sway.summed(walk_of)["share"] for name, walk_of in hangs.items()})
        self.assertEqual(found["paces"], study.paced(found["walks"]["rex"]))
        both = pressing(ROWS)[1]
        push = sway.turned(np.stack([both.column(f"L_ground_force_v{axis}") + both.column(f"R_ground_force_v{axis}") for axis in "xyz"], axis=1)[TURNS[0] : TURNS[2] + 1], extra["way"])
        for name, value in study.pushed(one, push, MASS).items():
            self.assertAlmostEqual(found["agree"][name], value, places=9)

    def test_the_study_is_written_and_found_again(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            walk, archive = filed(folder), folder / "bird.zip"
            made.archived(archive)
            data = archive.read_bytes()
            source = {**bird.SOURCE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            out, shown = folder / "sway.json", folder / "sway.npz"
            asked = ["--bird", str(archive), "--out", str(out), "--shown", str(shown)]
            # The archive is opened and held to its mark by the bird's own tool. Its two short records hold no stride, so the longer one stands in.
            held = bird.opened

            def opened(path: Path) -> bird.Deposit:
                self.assertEqual(len(held(path).motions), 2)
                return deposit()

            with mock.patch.object(bird, "SOURCE", source), mock.patch.object(study, "REX", walk), mock.patch.object(bird, "opened", opened):
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    study.main(asked)
                table = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual((table["version"], table["source"]["bird"]["sha256"], table["source"]["rex"]["name"]), ("bones-v23", source["sha256"], "made"))
                self.assertEqual(table["source"]["rex"]["sha256_of_matrices"], str(walks.held(walk.shapes)["marked"]))
                self.assertIn("the Tyrannosaurus", said.getvalue())
                with np.load(shown, allow_pickle=False) as kept:
                    self.assertIn("rex.world", kept.files)
                before = out.read_bytes()
                shown.unlink()
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    study.main([*asked, "--verify"])
                self.assertIn("agrees with", said.getvalue())
                self.assertEqual(out.read_bytes(), before)
                self.assertFalse(shown.exists())
                table["walks"]["rex"]["sway_m"] += 0.01
                out.write_text(json.dumps(table), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "not what was found"):
                    study.main([*asked, "--verify"])


if __name__ == "__main__":
    unittest.main()
