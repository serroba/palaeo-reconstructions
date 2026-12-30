"""Tests for a walk that falls from foot to foot: its sums on paths whose answer is known another way, its rule on the made-up bird, and the study on a made-up pair of legs. No deposit is read."""

from __future__ import annotations

import contextlib
import copy
import functools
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

import bones_clear
import bones_fall as study
import bones_let_out
import bones_step
import bones_sway
import test_bones_let_out as pair
import test_bones_sway as made
from bones import fall, simm, sway, walks
from bones.simm import Array

G = 9.81


def dense(pressed: Array, step_s: float, height: float) -> Array:
    """The same rows of sums written out whole and solved as any others are."""
    count, pull = len(pressed), height / G / step_s**2
    sums = np.zeros((count, count))
    for k in range(count):
        for beside in (k - 1, k + 1):
            sums[k, k] += pull
            sums[k, min(max(beside, 0), count - 1)] -= pull
        sums[k, k] += 1.0
    return np.asarray(np.linalg.solve(sums, pressed))


class Carried(unittest.TestCase):
    def setUp(self) -> None:
        self.pressed = np.stack([np.repeat([0.0, 0.5, 1.0, 1.5], 10), np.repeat([0.1, -0.1, 0.1, 0.0], 10)], axis=1)

    def test_a_weight_with_no_height_is_where_the_feet_press(self) -> None:
        np.testing.assert_allclose(fall.carried(self.pressed, 0.1, 0.0), self.pressed, atol=1e-12)
        np.testing.assert_allclose(fall.round_and_round(self.pressed, 0.1, 0.0, (2.0, 0.0)), self.pressed, atol=1e-12)

    def test_each_moment_asks_for_the_press_it_was_given_and_the_ends_are_still(self) -> None:
        for step_s, height in ((0.1, 2.5), (0.02, 0.13)):
            with self.subTest(height=height):
                there = fall.carried(self.pressed, step_s, height)
                longer = np.vstack([there[:1], there, there[-1:]])
                gain = (longer[2:] - 2 * longer[1:-1] + longer[:-2]) / step_s**2
                np.testing.assert_allclose(there - height / G * gain, self.pressed, atol=1e-9)
                np.testing.assert_allclose(there, dense(self.pressed, step_s, height), atol=1e-9)

    def test_the_weight_moves_before_the_feet_do(self) -> None:
        there = fall.carried(self.pressed, 0.1, 2.5)
        self.assertGreater(there[8, 0], 0.05)
        self.assertGreater(self.pressed[35, 0] - there[35, 0], 0.01)

    def test_a_swing_from_side_to_side_is_the_one_known_from_its_own_sum(self) -> None:
        # c = A sin(wt) has c'' = -w^2 c, so its feet press at (1 + h w^2 / g) c.
        count, length, height = 800, 1.6, 2.0
        clock = np.arange(count) * length / count
        turn = 2 * math.pi / length
        there = np.stack([0.7 * clock, 0.04 * np.sin(turn * clock)], axis=1)
        pressed = there * [1.0, 1.0 + height / G * turn**2]
        np.testing.assert_allclose(fall.round_and_round(pressed, length / count, height, (0.7 * length, 0.0)), there, atol=2e-6)

    def test_a_press_that_jumps_from_line_to_line_sways_as_the_pendulum_does(self) -> None:
        for height, step in ((0.134, 0.26), (2.5, 1.5)):
            count = 2000
            pressed = np.stack([np.zeros(2 * count), np.repeat([0.5, -0.5], count)], axis=1)
            there = fall.round_and_round(pressed, step / count, height, (0.0, 0.0))
            self.assertAlmostEqual(float(np.ptp(there[:, 1])), sway.pendulum(height, step), places=4)

    def test_a_stride_that_goes_on_for_ever_is_the_middle_of_a_long_walk(self) -> None:
        stride = np.stack([np.repeat([0.0, 0.6], 12), np.repeat([0.1, -0.1], 12)], axis=1)
        on = np.array([1.2, 0.0])
        long = np.vstack([stride + k * on for k in range(9)])
        there = fall.carried(long, 0.08, 1.5)[4 * 24 : 5 * 24] - 4 * on
        np.testing.assert_allclose(fall.round_and_round(stride, 0.08, 1.5, on), there, atol=1e-6)

    def test_twice_the_pull_is_half_the_height(self) -> None:
        for one, two in (
            (fall.carried(self.pressed, 0.1, 2.0, 2 * G), fall.carried(self.pressed, 0.1, 1.0, G)),
            (fall.round_and_round(self.pressed, 0.1, 2.0, (2.0, 0.0), 2 * G), fall.round_and_round(self.pressed, 0.1, 1.0, (2.0, 0.0), G)),
        ):
            np.testing.assert_allclose(one, two, atol=1e-12)

    def test_no_time_no_pull_and_a_height_below_the_ground_are_refused(self) -> None:
        for how in ((0.0, 1.0, G), (0.1, -1.0, G), (0.1, 1.0, 0.0)):
            with self.subTest(how=how):
                with self.assertRaisesRegex(ValueError, "against gravity"):
                    fall.carried(self.pressed, how[0], how[1], how[2])
                with self.assertRaisesRegex(ValueError, "against gravity"):
                    fall.round_and_round(self.pressed, how[0], how[1], (1.0, 0.0), how[2])


class Felt(unittest.TestCase):
    def test_one_weight_carried_so_that_its_feet_press_somewhere_presses_there(self) -> None:
        pressed = np.stack([np.linspace(0.0, 2.0, 40), np.repeat([0.1, -0.1], 20)], axis=1)
        there = fall.carried(pressed, 0.05, 1.7)
        at = np.stack([there[:, 0], np.full(40, 1.7), there[:, 1]], axis=1)[:, None]
        np.testing.assert_allclose(fall.felt([3.0], at, 0.05), pressed[1:-1], atol=1e-9)

    def test_two_weights_by_hand(self) -> None:
        # A light one that is thrown up and ahead beside a heavy one that hangs still.
        at = np.zeros((3, 2, 3))
        at[:, 0] = [0.5, 1.0, -0.2]
        at[:, 1] = [[0.0, 2.0, 0.3], [0.1, 2.0, 0.3], [0.3, 2.1, 0.3]]
        gain_ahead, gain_up = 0.1 / 0.04, 0.1 / 0.04
        lift = 4.0 * G + 1.0 * (G + gain_up)
        ahead = (4.0 * G * 0.5 + 1.0 * (G + gain_up) * 0.1 - 1.0 * gain_ahead * 2.0) / lift
        aside = (4.0 * G * -0.2 + 1.0 * (G + gain_up) * 0.3) / lift
        np.testing.assert_allclose(fall.felt([4.0, 1.0], at, 0.2), [[ahead, aside]], atol=1e-12)

    def test_a_body_off_the_ground_presses_on_nothing(self) -> None:
        up = np.array([0.0, 1.0, 1.9])
        at = np.stack([np.zeros(3), up, np.zeros(3)], axis=1)[:, None]
        fall.felt([1.0], at, 0.2)
        with self.assertRaisesRegex(ValueError, "off the ground"):
            fall.felt([1.0], np.stack([np.zeros(3), [1.0, 2.0, 1.0], np.zeros(3)], axis=1)[:, None], 0.2)
        with self.assertRaisesRegex(ValueError, "some time apart"):
            fall.felt([1.0], at, 0.0)


def down(text: str) -> Any:
    return np.array([mark == "x" for mark in text])


class Passed(unittest.TestCase):
    def test_the_press_goes_over_while_two_feet_are_down(self) -> None:
        spots = [(down("xxxxx..."), (0.0, 0.1)), (down("..xxxxxx"), (1.0, -0.1))]
        even = fall.passed(spots, ease=False)
        np.testing.assert_allclose(even[:, 0], [0, 0, 0.25, 0.5, 0.75, 1, 1, 1])
        np.testing.assert_allclose(even[:, 1], [0.1, 0.1, 0.05, 0.0, -0.05, -0.1, -0.1, -0.1], atol=1e-12)
        eased = fall.passed(spots)
        np.testing.assert_allclose(eased[:, 0], [0, 0, 5 / 32, 0.5, 27 / 32, 1, 1, 1])

    def test_a_stride_that_begins_and_ends_with_two_down_holds_a_part_of_one_change_at_each_end(self) -> None:
        # One moment of the change is seen at the start and three at the end, so four in all and five steps between the spots.
        spots = [(down("x......."), (-1.0, 0.0)), (down("xxx....."), (0.0, 0.0)), (down("..xxxxxx"), (1.0, 0.0)), (down(".....xxx"), (2.0, 0.0))]
        there = fall.passed(spots, ease=False)[:, 0]
        np.testing.assert_allclose(there, [-1 + 0.8, 0.0, 0.5, 1.0, 1.0, 1.2, 1.4, 1.6])

    def test_two_down_at_one_end_only_is_a_change_of_its_own(self) -> None:
        there = fall.passed([(down("xx...."), (0.0, 0.0)), (down("xxxxxx"), (1.0, 0.0))], ease=False)[:, 0]
        np.testing.assert_allclose(there, [1 / 3, 2 / 3, 1, 1, 1, 1])
        there = fall.passed([(down("xxxxxx"), (0.0, 0.0)), (down("....xx"), (1.0, 0.0))], ease=False)[:, 0]
        np.testing.assert_allclose(there, [0, 0, 0, 0, 1 / 3, 2 / 3])

    def test_no_foot_down_and_three_are_refused(self) -> None:
        for spots in ([(down("xx.x"), (0.0, 0.0))], [(down("xxx"), (0.0, 0.0))] * 3):
            with self.assertRaisesRegex(ValueError, "one foot or two"):
                fall.passed(spots)


class Bird(unittest.TestCase):
    """The made-up bird of the balance study: right foot down at the first moment of its stride, the left through the fifteenth, then the right, with one moment of both in between."""

    told: dict[str, Any]
    paths: dict[str, Array]

    @classmethod
    def setUpClass(cls) -> None:
        cls.told, cls.paths = study.foretold(made.deposit())
        cls.stood, cls.extra = bones_sway.from_bird(made.deposit(), "walk")
        cls.on = np.array([cls.stood.weight[-1, 0] - cls.stood.weight[0, 0], 0.0])

    stood: sway.Walked
    extra: dict[str, Any]
    on: Array

    def spot(self, own: str, first: int, last: int) -> Array:
        """Where a foot pressed between two moments of the record on the average, by how hard it did."""
        forces = made.pressing(made.ROWS)[1]
        rows = np.arange(first, last + 1)
        hard, place = (forces.column(f"{own}_ground_force_{name}")[rows] for name in ("vy", "pz"))
        at = np.zeros((len(rows), 3))
        at[:, 2] = place
        there = sway.turned(at, self.extra["way"])
        return np.array([(hard * there[:, 0]).sum(), (hard * there[:, 2]).sum()]) / hard.sum()

    def test_the_feet_press_where_the_forces_say(self) -> None:
        start = made.TURNS[0]
        left, right = self.spot("L", start, made.TURNS[1]), self.spot("R", made.TURNS[1], made.TURNS[2] - 1)
        pressed = self.paths["bird.stands"]
        self.assertEqual(len(pressed), made.TURNS[2] - start + 1)
        np.testing.assert_allclose(pressed[1:14], np.tile(left, (13, 1)), atol=1e-9)
        np.testing.assert_allclose(pressed[15:26], np.tile(right, (11, 1)), atol=1e-9)
        # One moment of both feet, halfway from one to the other. The first is halfway from the right foot a stride before.
        np.testing.assert_allclose(pressed[14], (left + right) / 2, atol=1e-9)
        np.testing.assert_allclose(pressed[0], (right - self.on + left) / 2, atol=1e-9)
        np.testing.assert_allclose(pressed[26], pressed[0] + self.on, atol=1e-12)

    def test_the_new_rule_puts_the_weight_where_those_feet_ask_it_to_be(self) -> None:
        there, pressed = self.paths["bird.falls"], self.paths["bird.stands"]
        apart, height = float(np.diff(self.stood.times).mean()), float(self.stood.weight[:, 1].mean())
        round_ = np.vstack([there[-2] - self.on, there])
        gain = (round_[2:] - 2 * round_[1:-1] + round_[:-2]) / apart**2
        np.testing.assert_allclose(there[:-1] - height / G * gain, pressed[:-1], atol=1e-9)

    def test_each_rule_is_held_to_where_the_weight_was(self) -> None:
        was = self.stood.weight[:-1][:, [0, 2]]
        np.testing.assert_allclose(self.paths["bird.was"][:-1], was)
        even = self.paths["bird.straight"]
        np.testing.assert_allclose(np.diff(even, axis=0), np.tile(self.on / 26, (26, 1)), atol=1e-12)
        np.testing.assert_allclose(even[0], [was[0, 0], was[:, 1].mean()], atol=1e-12)
        for name in ("stands", "falls", "straight"):
            off = self.paths[f"bird.{name}"][:-1] - was
            for key, row in (("off_m", np.hypot(off[:, 0], off[:, 1])), ("off_ahead_m", np.abs(off[:, 0])), ("off_aside_m", np.abs(off[:, 1]))):
                np.testing.assert_allclose(self.told[name][key], [np.median(row), row.max()], atol=1e-12)
            aside = self.paths[f"bird.{name}"][:, 1]
            self.assertAlmostEqual(self.told[name]["share"], float(np.ptp(aside) / (self.stood.lines[0] - self.stood.lines[1])))
        self.assertAlmostEqual(self.told["straight"]["share"], 0.0)

    def test_the_bodys_own_motion_is_held_to_the_plates(self) -> None:
        # The parts of the made-up bird by the same hands that the balance study's test weighs it with.
        names = [("Body", "Body"), *((f"{word}_{name}", name) for word in ("Left", "Right") for name in ("thigh", "crus", "pes", "digits"))]
        worlds = [made.made.by_hand(dict(zip(made.made.COLUMNS, row, strict=True))) for row in made.ROWS[made.TURNS[0] : made.TURNS[2] + 1]]
        at = np.array([[sway.turned(world[body][None, :3, 3], self.extra["way"])[0] for body, _ in names] for world in worlds])
        found = fall.felt([made.made.MASS[name] for _, name in names], at, float(np.diff(self.stood.times).mean()))
        forces = made.pressing(made.ROWS)[1]
        rows = np.arange(made.TURNS[0], made.TURNS[2] + 1)
        hard = np.array([forces.column(f"{own}_ground_force_vy")[rows] for own in "RL"])
        place = np.zeros((2, len(rows), 3))
        place[:, :, 2] = [forces.column(f"{own}_ground_force_pz")[rows] for own in "RL"]
        plates = sum(hard[n][:, None] * sway.turned(place[n], self.extra["way"])[:, [0, 2]] for n in range(2)) / hard.sum(axis=0)[:, None]
        off = np.abs(found - plates[1:-1])
        for key, row in (("off_ahead_m", off[:, 0]), ("off_aside_m", off[:, 1])):
            np.testing.assert_allclose(self.told["felt"][key], [np.median(row), row.max()], rtol=1e-6)


class Footfalls(unittest.TestCase):
    def test_of_two_feet_down_at_first_the_one_that_lifts_first_landed_first(self) -> None:
        # Left lifts at the third moment and the right after the eighth. Each lands again before the stride is over.
        feet = np.array([[k < 8 or k >= 11, k < 2 or k >= 6] for k in range(13)])
        press = []
        for n, spot in enumerate((0.1, -0.1)):
            force, at = np.zeros((13, 3)), np.zeros((13, 3))
            force[:, 1], at[:, 0], at[:, 2] = 1.0, 0.5 + 0.2 * n, spot
            press.append((force, at))
        one = made.walked(times=np.arange(13.0), weight=np.zeros((13, 3)), down=feet, under=tuple(np.array([made.SOLE] * 13) for _ in range(2)))
        spots = study.footfalls(one, press, np.array([2.0, 0.0]))
        np.testing.assert_allclose([spot for _, spot in spots], [[-1.3, -0.1], [0.5, 0.1], [0.7, -0.1], [2.5, 0.1]], atol=1e-12)
        self.assertEqual([np.flatnonzero(when).tolist() for when, _ in spots], [[0, 1], list(range(8)), list(range(6, 12)), [11]])


# The study, on the pair of legs that the let-out study's tests walk.


FEET = (("foot", pair.RIGHT), ("foot_L", pair.LEFT))
ALONE = 0.8
RATES = {"slowest": 0.6, "likeliest": 0.8, "quickest": 1.2}
WALKS = {study.STANDS: study.Pace(False), study.FALLS: study.Pace(True), **{name: study.Pace(True, rate) for name, rate in RATES.items()}, study.STRIDES: study.Pace(True, 0.8, 0.4)}
# At three frames a second a shift takes four, a half step four and a whole step six.
FRAMES = (4, 4, 6)
STILL = 0.5


def small() -> Any:
    held = contextlib.ExitStack()
    for one in (
        pair.made_up(),
        pair.pared(),
        pair.named(),
        mock.patch.multiple(study, FRAMES=FRAMES, STEP=10, WALKS=WALKS, STILL=STILL, PIECE=8, TRIED=5),
        mock.patch.multiple(bones_let_out, SHIFTS=(0.0, -1.0)),
        mock.patch.object(bones_sway, "PACES", RATES),
    ):
        held.enter_context(one)
    return held


@functools.cache
def saved() -> dict[str, Any]:
    """The walk in use as the let-out study would have saved it."""
    order = sorted(pair.MODEL.segments)
    with small():
        w = bones_let_out.readied(pair.ready(pair.MODEL), bones_let_out.leaned(pair.MODEL, {}, pair.LEG)[bones_let_out.OWN])
        told, pose = bones_let_out.walked((w, 0.2, pair.STEP, None, order))
        assert told["gave_out"] is None
        film = {
            "segments": np.array(order),
            "rest": np.array([simm.placed(pair.FILED, None, pair.RIGHT)[name] for name in order]),
            "bones": np.array([bone for name in order for bone in pair.boned(pair.MODEL).segments[name].bones]),
            "bone_segment": np.array([name for name in order for _ in pair.boned(pair.MODEL).segments[name].bones]),
        }
        parts, hips, _ = bones_clear.shaped(pair.bones(), film, pair.PARTS, "hips")
        series = bones_clear.measured((parts, hips, order, pose["world"], bones_clear.pairs(pair.PARTS), bones_clear.hung(list(hips), pair.PARTS), "hips"))
    return {f"own.under.{key}": item for key, item in (pose | series).items()}


TABLES = {"stood": pair.STOOD, "walked": {"track": {"step_m": pair.STEP}}, "swayed": {"walks": {"walk": {"one_foot": {"time": ALONE}}}}}


SOLVED: dict[study.Pace, Any] = {}
REAL_WALKED = study.walked


def once(job: Any) -> Any:
    """A walk solved the first time it is asked for and handed out again after, for the study is asked for more than once."""
    if job[3] not in SOLVED:
        SOLVED[job[3]] = REAL_WALKED(job)
    return copy.deepcopy(SOLVED[job[3]])


def asked(held: dict[str, Any] | None = None, walked: Any = once) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    reach = mock.patch.object(study, "longest", side_effect=lambda job: {"step_m": 9.0 if job[2].falls else 8.0})
    with tempfile.TemporaryDirectory() as folder, small(), reach, mock.patch.object(study, "walked", side_effect=walked):
        path = Path(folder) / "poses.npz"
        np.savez(path, **(held or saved()))
        now = walks.Walk("made", "made-up", "own.under", path, path, path)
        return study.study(made.deposit(), pair.boned(pair.FILED), pair.boned(pair.MODEL), TABLES, pair.bones(), now, 1, pair.WHO, FEET)


@functools.cache
def studied() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return asked()


def stride(film: dict[str, Any], name: str) -> slice:
    return slice(*(int(k) for k in film[f"{name}.stride"]))


class Study(unittest.TestCase):
    def test_every_walk_finds_every_frame_and_the_control_is_the_walk_in_use(self) -> None:
        found, film, _ = studied()
        self.assertEqual(list(found["walks"]), ["stands", "falls", "slowest", "likeliest", "quickest", "strides"])
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                self.assertEqual((one["gave_out"], one["found"]), (None, one["asked"]))
                self.assertEqual(len(film[f"{name}.world"]), one["asked"])
                self.assertLess(one["off_target_m"], 1e-5)
                self.assertEqual(one["falls"], name != "stands")
                self.assertAlmostEqual(one["step_m"], 0.4 if name == "strides" else pair.STEP)
                self.assertAlmostEqual(one["steps_a_second"], {**RATES, "strides": 0.8}.get(name, 0.3))
                self.assertAlmostEqual(one["frame_s"], 1 / (10 * one["steps_a_second"]))
                np.testing.assert_allclose(np.diff(film[f"{name}.times"]), one["frame_s"])
        np.testing.assert_allclose(film["stands.world"], saved()["own.under.world"], atol=1e-9)
        self.assertEqual((found["control"]["walk"], found["control"]["crosses_as_counted"]), ("own.under", True))
        self.assertLess(found["control"]["off_m"], 1e-9)

    def test_the_weight_is_where_its_rule_has_it(self) -> None:
        found, film, _ = studied()
        self.assertAlmostEqual(found["height_m"], float(saved()["own.under.weight"][:, 1].mean()))
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                there, pressed = film[f"{name}.weight"][:, [0, 2]], film[f"{name}.pressed"]
                # Over a foot that swivels the weight goes with it by some millimetres. A weight that falls goes its own way whatever the foot does.
                np.testing.assert_allclose(there, dense(pressed, one["frame_s"], found["height_m"] if one["falls"] else 0.0), atol=2e-5 if one["falls"] else 0.01)
                # At one foot alone the press is told to be in one place, and while both are down it moves.
                feet = film[f"{name}.down"]
                self.assertTrue(feet.any(axis=1).all())
                alone = feet[:-1].sum(axis=1) + feet[1:].sum(axis=1) == 2
                self.assertLess(float(np.linalg.norm(np.diff(pressed, axis=0)[alone], axis=1).max()), 0.02)
        # The rule makes a difference, so the test above is of something.
        self.assertGreater(float(np.abs(film["likeliest.weight"][:, 0] - film["likeliest.pressed"][:, 0]).max()), 0.02)

    def test_a_walk_that_falls_stands_still_first_and_last_and_goes_in_step_with_the_others(self) -> None:
        found, film, _ = studied()
        order = [str(name) for name in film["segments"]]
        grounds = [order.index(pair.RIGHT), order.index(pair.LEFT)]
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                still = round(STILL / one["frame_s"]) if one["falls"] else 0
                self.assertEqual(int(film[f"{name}.still"]), still)
                feet = film[f"{name}.world"][:, grounds][:, :, [0, 1, 2], 3]
                # Five shifts of the weight, a half step first and last and two whole ones between. The moment before them all is one more.
                shift, half, whole = FRAMES if name in ("stands", "falls") else (2, 6, 8)
                self.assertEqual(len(feet), 2 * still + 1 + 5 * shift + 2 * half + 2 * whole)
                if still:
                    np.testing.assert_allclose(feet[:still], np.tile(feet[still], (still, 1, 1)), atol=1e-6)
                    np.testing.assert_allclose(feet[-still:], np.tile(feet[-still - 1], (still, 1, 1)), atol=1e-6)
                    self.assertTrue(film[f"{name}.down"][:still].all() and film[f"{name}.down"][-still:].all())
                kept = stride(film, name)
                self.assertEqual(kept.stop - kept.start, 21)
                # It begins and ends in the middle of a change of feet, a whole stride of two steps apart.
                for at in (kept.start, kept.start + 10, kept.stop - 1):
                    self.assertTrue(film[f"{name}.down"][at].all())
                    middle = np.sort(feet[at][:, 0]).mean()
                    self.assertAlmostEqual(float(film[f"{name}.pressed"][at, 0]) - middle, float(film[f"{name}.pressed"][kept.start, 0] - np.sort(feet[kept.start][:, 0]).mean()), places=3)
                self.assertAlmostEqual(float(np.diff(film[f"{name}.pressed"][[kept.start, kept.stop - 1], 0])[0]), 2 * one["step_m"], places=3)
                # The press is then halfway from where it was before the change to where it is after it, from the right foot to the left.
                rests = film[f"{name}.pressed"][[kept.start - shift // 2, kept.start, kept.start + shift // 2]]
                np.testing.assert_allclose(rests[1], (rests[0] + rests[2]) / 2, atol=1e-9)
                self.assertGreater(rests[0][1], rests[2][1] + 0.05)
        # Of ten frames a step, both feet are down at the first and the last of the shift's two and the one between.
        for name, share in (("stands", 0.5), ("likeliest", 0.7)):
            self.assertAlmostEqual(found["walks"][name]["stride"]["one_foot"]["time"], share, delta=0.051)

    def test_what_is_told_of_the_stride_is_read_from_the_poses(self) -> None:
        found, film, _ = studied()
        order = [str(name) for name in film["segments"]]
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                kept = stride(film, name)
                weight = film[f"{name}.weight"][kept]
                self.assertAlmostEqual(one["stride"]["sway_m"], float(np.ptp(weight[:, 2])))
                np.testing.assert_allclose(one["height_m"], [weight[:, 1].min(), weight[:, 1].max()])
                # Every part of the body as a point, by hand.
                world = film[f"{name}.world"]
                parts = [(part, segment) for part, segment in pair.MODEL.segments.items() if segment.mass]
                at = np.array([[(row[order.index(part)] @ [*segment.centre, 1.0])[:3] for part, segment in parts] for row in world])
                felt = fall.felt([segment.mass for _, segment in parts], at, one["frame_s"])
                np.testing.assert_allclose(film[f"{name}.felt"], felt, atol=1e-9)
                off = np.abs(felt[kept.start - 1 : kept.stop - 1] - film[f"{name}.pressed"][kept])
                np.testing.assert_allclose(one["felt"]["off_ahead_m"], [np.median(off[:, 0]), off[:, 0].max()])
                np.testing.assert_allclose(one["felt"]["off_aside_m"], [np.median(off[:, 1]), off[:, 1].max()])
                self.assertEqual(one["felt"]["of"], 21)
        slow, quick = (found["walks"][name]["stride"] for name in ("slowest", "quickest"))
        self.assertLess(quick["share"], slow["share"])
        self.assertLess(slow["share"], found["walks"]["stands"]["stride"]["share"])
        self.assertGreater(slow["one_foot"]["way"], found["walks"]["stands"]["stride"]["one_foot"]["way"] + 0.2)
        # The walk in use is over its feet whatever came before, but for their swivel.
        self.assertLess(found["walks"]["stands"]["from_ever_m"], 0.01)
        # With the start and the stop well away, the stride is the one that goes on for ever.
        self.assertLess(found["walks"]["quickest"]["from_ever_m"], 0.05)
        kept, one = stride(film, "quickest"), found["walks"]["quickest"]
        row = film["quickest.pressed"][kept]
        ever = fall.round_and_round(row[:-1], one["frame_s"], found["height_m"], row[-1] - row[0])
        self.assertAlmostEqual(one["from_ever_m"], float(np.linalg.norm(film["quickest.weight"][kept][:-1][:, [0, 2]] - ever, axis=1).max()))

    def test_the_walk_in_use_played_at_its_own_pace_asks_what_it_asks(self) -> None:
        found, film, _ = studied()
        with small():
            same = study.hurried(film, pair.MODEL, 0.3, FEET)
        for key in ("outside", "of"):
            self.assertEqual(same[key], found["walks"]["stands"]["felt"][key])
        np.testing.assert_allclose(same["inside_m"], found["walks"]["stands"]["felt"]["inside_m"], atol=1e-9)
        self.assertEqual(found["hurried"]["steps_a_second"], 0.8)
        self.assertGreaterEqual(found["hurried"]["outside"], same["outside"])
        self.assertLess(found["hurried"]["inside_m"][1], same["inside_m"][1])

    def test_bones_are_counted_through_each_other_in_the_stride_alone(self) -> None:
        found, film, _ = studied()
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                through = film[f"{name}.hips.crossing"] > 0
                self.assertEqual(len(through), 21)
                told = one["crossing"]
                self.assertEqual((told["pelvis"], told["of"]), (int(through.any(axis=1).sum()), 21))
                self.assertEqual(told["neither"], int((~through.any(axis=1) & ~(film[f"{name}.crossing"] > 0).any(axis=1)).sum()))
                here, away = told["pubis_moved"]
                self.assertEqual((here["through"], away["through"]), (told["pelvis"], 0))
        self.assertGreater(sum(one["crossing"]["pelvis"] for one in found["walks"].values()), 0)
        # Nothing told here hangs on which feet were down, but the counting is handed them, and has to be handed the stride's own.
        real, handed = bones_let_out.counted, []

        def noted(*how: Any) -> Any:
            handed.append(how[5])
            return real(*how)

        with small(), mock.patch.object(bones_let_out, "counted", side_effect=noted):
            study.crossings(film, pair.bones(), [str(name) for name in film["segments"]], 1, pair.WHO)
        for name, feet in zip(WALKS, handed, strict=True):
            np.testing.assert_array_equal(feet, film[f"{name}.down"][stride(film, name)])

    def test_the_picture_tool_is_handed_three_walks_and_the_bird(self) -> None:
        found, film, shown = studied()
        self.assertEqual({key.split(".")[0] for key in shown}, {"stands", "likeliest", "strides", "bird"})
        for name in study.SHOWS:
            np.testing.assert_allclose(shown[f"{name}.weight"], film[f"{name}.weight"])
            np.testing.assert_array_equal(shown[f"{name}.stride"], film[f"{name}.stride"])
            self.assertAlmostEqual(float(shown[f"{name}.times"][1]), found["walks"][name]["frame_s"])
            parts = [str(part) for part in shown[f"{name}.parts"]]
            order = [str(part) for part in film["segments"]]
            for part, segment in (("shin_L", "shin_L"), ("bar", "hips")):
                np.testing.assert_allclose(shown[f"{name}.world"][:, parts.index(part)], film[f"{name}.world"][:, order.index(segment)])

    def test_the_longest_steps_are_told_for_all_but_the_walk_with_longer_ones(self) -> None:
        self.assertEqual({name: one["step_m"] for name, one in studied()[0]["longest"].items()}, {"stands": 8.0, "falls": 9.0, "slowest": 9.0, "likeliest": 9.0, "quickest": 9.0})

    def test_a_walk_that_is_not_the_saved_one_is_refused(self) -> None:
        for key, by, said in (("world", 1e-4, "not walked as it was saved"), ("crossing", 1, "does not cross as it was saved"), ("hips.crossing", 1, "does not cross as it was saved")):
            wrong = copy.deepcopy(saved())
            at = (15, 2, 0, 3) if key == "world" else (15, 0)
            wrong[f"own.under.{key}"][at] += by
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, said):
                asked(wrong)

    def test_a_walk_that_loses_a_foot_is_refused(self) -> None:
        def losing(job: Any) -> Any:
            return ({"gave_out": "a step", "found": 3}, {}) if job[3].rate == 1.2 else once(job)

        with self.assertRaisesRegex(SystemExit, "does not reach: quickest: a step"):
            asked(walked=losing)

    def test_a_step_too_long_for_the_leg_is_told_and_not_posed(self) -> None:
        with small():
            told, pose = study.walked((pair.ready(pair.MODEL), 0.2, pair.STEP, study.Pace(True, 0.8, 9.0), ALONE, 1.2, sorted(pair.MODEL.segments)))
        self.assertIsNotNone(told["gave_out"])
        self.assertLess(told["found"], told["asked"])
        self.assertEqual(pose, {})


class Paces(unittest.TestCase):
    def test_a_step_is_as_many_frames_in_every_walk(self) -> None:
        self.assertEqual((study.FRAMES, study.STEP), ((30, 36, 48), 78))
        self.assertEqual(study.counted(study.Pace(True), 0.8), (30, 36, 48))
        self.assertEqual(study.counted(study.Pace(True, 0.66), 0.80791), (14, 52, 64))
        for alone in (0.5, 0.7, 0.9):
            shift, half, whole = study.counted(study.Pace(True, 0.66), alone)
            self.assertEqual((shift % 2, shift + whole, shift + half), (0, 78, 66))
            self.assertAlmostEqual(whole / 78, alone, delta=1.5 / 78)
        self.assertAlmostEqual(study.apart_s(study.Pace(True)), 1 / 24)
        self.assertAlmostEqual(study.apart_s(study.Pace(True, 0.5)) * 78, 2.0)

    def test_the_walks_that_are_made(self) -> None:
        self.assertEqual({name: (pace.falls, pace.rate, pace.step_m) for name, pace in study.WALKS.items()}, {"stands": (False, None, None), "falls": (True, None, None), "slowest": (True, 0.41, None), "likeliest": (True, 0.66, None), "quickest": (True, 0.84, None), "strides": (True, 0.66, 1.94)})

    def test_the_fastest_joint_is_the_one_that_turns_most_in_a_frame(self) -> None:
        frames = [{"values": {"knee": 0.0, "hip": 10.0}}, {"values": {"knee": 1.0, "hip": 7.0}}, {"values": {"knee": 3.0, "hip": 7.5}}]
        self.assertEqual(study.quickest(frames, 0.5), {"deg_a_second": 6.0, "joint": "hip"})

    def test_a_press_outside_the_feet_is_counted(self) -> None:
        one = made.walked()
        press = np.stack([np.full(10, 0.2), np.full(10, 0.1)], axis=1)
        told = study.outside(one, press)
        # Over the right foot while it is down, and 0.15 m past the left one's edge in the four moments that it is down alone.
        self.assertEqual((told["outside"], told["of"]), (4, 10))
        self.assertAlmostEqual(told["inside_m"][1], -math.hypot(0.15, 0.2), places=6)


class Longest(unittest.TestCase):
    def test_the_longest_step_is_found_and_one_a_little_longer_is_not(self) -> None:
        with small(), mock.patch.object(study, "FINE", 0.05):
            w = pair.ready(pair.MODEL)
            for pace in (study.Pace(False), study.Pace(True, 0.8)):
                tried: list[tuple[float, bool]] = []
                real = bones_step.stride

                def noted(scales: Any, length: float, tried: Any = tried, real: Any = real) -> Any:
                    tried.append((length, False))
                    return real(scales, length)

                walk = bones_step.walked

                def solved(*how: Any, tried: Any = tried, walk: Any = walk, **more: Any) -> Any:
                    frames, lost = walk(*how, **more)
                    tried[-1] = (tried[-1][0], lost is None)
                    return frames, lost

                with mock.patch.object(bones_step, "stride", side_effect=noted), mock.patch.object(bones_step, "walked", side_effect=solved):
                    told = study.longest((w, 0.2, pace, ALONE, 1.2))
                reached, missed = max(length for length, held in tried if held), min(length for length, held in tried if not held)
                with self.subTest(pace=pace):
                    self.assertFalse(told["stopped_by_the_search"])
                    self.assertAlmostEqual(told["step_m"], reached, places=4)
                    self.assertTrue(reached < missed <= reached + 0.051, (reached, missed))

    def test_the_poses_tried_are_one_stride_that_goes_on_for_ever_by_the_rule(self) -> None:
        handed: list[Any] = []

        def noted(w: Any, asked: Any, *_: Any) -> Any:
            handed.append(asked)
            return [{"pose": study.Held({}, 0.0, True, False, 0.0, ())}], None

        for pace, height in ((study.Pace(False), 0.0), (study.Pace(True, 0.8), 1.2)):
            handed.clear()
            with small(), mock.patch.multiple(study, FAR=0.25, TRIED=1000), mock.patch.object(bones_step, "walked", side_effect=noted):
                w = pair.ready(pair.MODEL)
                study.longest((w, 0.2, pace, ALONE, 1.2))
                asked_for = handed[-1]
                pressed, apart = np.array([bones_step.about(w, moment) for _, moment in asked_for]), study.apart_s(pace)
            with self.subTest(pace=pace):
                self.assertEqual(len(asked_for), 20)
                # As much of a step on one foot as the walks have, which is one foot lifted in all but the last of a whole step's frames.
                self.assertEqual(sum(len(moment.down) == 1 for _, moment in asked_for), 2 * ((8 if pace.falls else 6) - 1))
                self.assertEqual([moment.at is not None for _, moment in asked_for], [pace.falls] * 20)
                if pace.falls:
                    there = np.array([moment.at for _, moment in asked_for])
                    on = np.array([0.5, 0.0])
                    beyond = np.vstack([there[-1] - on, there, there[0] + on])
                    gain = (beyond[2:] - 2 * beyond[1:-1] + beyond[:-2]) / apart**2
                    np.testing.assert_allclose(there - height / G * gain, pressed, atol=1e-9)

    def test_a_search_that_ends_before_the_leg_does_says_so(self) -> None:
        with small(), mock.patch.object(study, "FAR", 0.25):
            told = study.longest((pair.ready(pair.MODEL), 0.2, study.Pace(True, 0.8), ALONE, 1.2))
        self.assertEqual(told, {"step_m": 0.25, "stopped_by_the_search": True})


class Written(unittest.TestCase):
    def test_the_study_is_written_and_found_again(self) -> None:
        stride_told = {"one_foot": {"way": 0.7}}
        found = {
            "bird": {name: {"off_m": [0.0024, 0.004]} for name in (study.STANDS, study.FALLS)},
            "control": {"walk": "own.under", "off_m": 1e-9, "crosses_as_counted": True},
            "walks": {study.LIKELIEST: {"stride": stride_told, "share": 0.1234567890}},
            "longest": {study.LIKELIEST: {"step_m": 2.1}, study.STANDS: {"step_m": 1.3}},
        }
        film, shown = {"marked": np.array("a mark"), "x": np.arange(3)}, {"y": np.arange(2)}
        seen: list[Any] = []

        def studies(*how: Any) -> Any:
            seen.append(how)
            return copy.deepcopy(found), film, shown

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "bones.npz", a=np.zeros(1))
            how = ["--leg", "leg.zip", "--bird", "bird.zip", "--shapes", str(folder / "bones.npz"), "--out", str(folder / "v" / "fall.json"), "--film", str(folder / "f" / "fall.npz"), "--shown", str(folder / "s" / "shown.npz"), "--jobs", "3"]
            with (
                mock.patch.object(study, "study", side_effect=studies),
                mock.patch.object(study, "joints", return_value=pair.FILED),
                mock.patch.object(bones_sway.bird, "opened", return_value="a bird"),
                mock.patch.object(study.bones_hip_walk, "shaped", return_value=pair.MODEL) as shaped,
            ):
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    study.main(how)
                table = json.loads((folder / "v" / "fall.json").read_text(encoding="utf-8"))
                self.assertEqual((table["version"], table["walks"][study.LIKELIEST]["share"], table["source"]["poses_sha256"]), ("bones-v24", 0.123457, "a mark"))
                self.assertEqual(table["source"]["paces"], bones_sway.PACED)
                self.assertEqual(table["about"], study.ABOUT)
                self.assertIn("2.4 mm from where it was", said.getvalue())
                self.assertEqual((seen[0][0], seen[0][1], seen[0][2], seen[0][6]), ("a bird", pair.FILED, pair.MODEL, 3))
                self.assertGreater(shaped.call_args.args[1], 0.3)
                self.assertEqual({name: one["version"] for name, one in seen[0][3].items()}, {"stood": "bones-v3", "walked": "bones-v11", "joined": "bones-v10", "let_out": "bones-v21", "swayed": "bones-v23"})
                self.assertEqual(table["source"]["tables"], {name: one["version"] for name, one in seen[0][3].items()})
                for path, key in ((folder / "f" / "fall.npz", "x"), (folder / "s" / "shown.npz", "y")):
                    with np.load(path, allow_pickle=False) as kept:
                        self.assertIn(key, kept.files)
                    path.unlink()
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    study.main([*how, "--verify"])
                self.assertIn("agrees with", said.getvalue())
                self.assertFalse((folder / "f" / "fall.npz").exists() or (folder / "s" / "shown.npz").exists())
                # A bone's last digit and the poses' mark differ from one machine to the next. What is told does not.
                found["control"]["off_m"], film["marked"] = 3e-3, np.array("another")
                with contextlib.redirect_stdout(io.StringIO()):
                    study.main([*how, "--verify"])
                found["control"]["walk"] = "another"
                with self.assertRaisesRegex(SystemExit, "not what was found.*walk"):
                    study.main([*how, "--verify"])
                found["control"]["walk"] = "own.under"
                stride_told["one_foot"]["way"] = 0.71
                with self.assertRaisesRegex(SystemExit, "not what was found.*way"):
                    study.main([*how, "--verify"])


class Aside(unittest.TestCase):
    """What the pose solver was given for this: a weight that is to fall somewhere else than over the feet."""

    def test_the_weight_falls_on_the_spot_it_is_told_to(self) -> None:
        with small():
            w = pair.ready(pair.MODEL)
            first, moves = bones_step.walk(w, pair.STEP)
            moment = bones_step.moments(first, moves, [2] * len(moves))[0]
            over = bones_step.about(w, moment[1])
            for at in (None, (over[0] + 0.04, over[1] - 0.03)):
                asked_for = replace(moment[1], at=at)
                one = bones_step.walked(w, [(moment[0], asked_for)], 0.2)[0][0]
                told = bones_step.frame(w, one, "standing")
                # With no spot told it is where the feet press in the pose itself, for a foot swivels a little.
                want = at or bones_step.told(w, bones_step.placed(w, one["pose"].values, asked_for.feet), asked_for.over)
                np.testing.assert_allclose([told["weight"][0], told["weight"][2]], want, atol=2e-5)
                np.testing.assert_allclose(told["over"], want, atol=1e-12)

    def test_the_first_pose_is_looked_for_with_the_pelvis_over_the_weight(self) -> None:
        # With the feet a metre apart the legs reach both from midway, and neither reaches the other with the pelvis over its foot.
        with small():
            w = pair.ready(pair.MODEL)
            first, _ = bones_step.stride(w, 1.0)
            over = bones_step.about(w, first)
            for at, held in ((None, False), ((over[0] + 0.5, 0.0), True)):
                self.assertEqual(bones_step.walked(w, [(0, replace(first, at=at))], 0.2)[1] is None, held)


if __name__ == "__main__":
    unittest.main()
