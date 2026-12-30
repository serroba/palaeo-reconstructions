"""An animal's walk as a handful of numbers, on made-up walks."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_few as tool
import bones_gator as gator
import test_bones_bird as made_bird
import test_bones_gator as made_gator
from bones import clear, few
from bones.few import Few, Moment
from bones.legs import ALLIGATOR

WALK = Few(hip=2.0, stride=3.0, down=0.6, aside=0.1, ahead=0.2, tilt=10.0, lift=0.3, out=-0.05)
# Thirty moments down and twenty in the air, and so on.
STRIDE = 50.0


def walked(walk: Few, count: int, outward: float = 1.0, begins: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A walk by its own numbers, as if it had been recorded: the hip, the foot and when it is down, over so many moments of a foot first put down `begins` moments before."""
    hips, feet, down = [], [], []
    for k in range(count):
        turn, at = divmod((k + begins) / STRIDE, 1.0)
        on = at < walk.down - 1e-9
        moment = Moment(on, at / walk.down if on else (at - walk.down) / (1.0 - walk.down))
        hip, foot = few.places(walk, moment, outward)
        stands = np.array([walk.stride * (turn + (0.0 if on else 1.0)), 0.5, -1.0])
        hips.append(hip + stands)
        feet.append(foot + stands)
        down.append(on)
    return np.array(hips), np.array(feet), np.array(down)


class Numbers(unittest.TestCase):
    def test_a_larger_animal_is_larger_in_its_lengths_and_in_nothing_else(self) -> None:
        self.assertEqual(WALK.times(2.0), Few(4.0, 6.0, 0.6, 0.2, 0.4, 10.0, 0.6, -0.1))
        shared = WALK.shared
        self.assertEqual((shared.hip, shared.stride, shared.down, shared.tilt), (1.0, 1.5, 0.6, 10.0))
        self.assertAlmostEqual(shared.lift, 0.15)


class Phases(unittest.TestCase):
    def test_a_time_seen_whole_goes_from_its_first_moment_to_the_next_times_first(self) -> None:
        down = np.array([True] * 2 + [False] * 4 + [True] * 5 + [False] * 1)
        got = few.phases(down, 9.0, 5 / 9)
        self.assertEqual([one.down for one in got], down.tolist())
        np.testing.assert_allclose([one.share for one in got[2:11]], [0.0, 0.25, 0.5, 0.75, 0.0, 0.2, 0.4, 0.6, 0.8])

    def test_a_time_cut_short_lasts_as_long_as_the_stride_says(self) -> None:
        down = np.array([True] * 2 + [False] * 4 + [True] * 3)
        got = few.phases(down, 10.0, 0.5)
        # Two moments of five were seen before the foot left, and three of five after it came down.
        np.testing.assert_allclose([one.share for one in got[:2]], [0.6, 0.8])
        np.testing.assert_allclose([one.share for one in got[6:]], [0.0, 0.2, 0.4])

    def test_a_record_of_one_time_down_is_the_whole_of_it(self) -> None:
        np.testing.assert_allclose([one.share for one in few.phases(np.ones(5, dtype=bool), 100.0, 0.2)], [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_no_share_is_less_than_none_or_more_than_all(self) -> None:
        got = few.phases(np.array([True] * 9 + [False] * 9), 10.0, 0.5)
        self.assertEqual((min(one.share for one in got), max(one.share for one in got)), (0.0, 1.0))


class Turned(unittest.TestCase):
    def test_a_raised_front_is_told_back_in_degrees(self) -> None:
        for tilt in (-30.0, 0.0, 12.5):
            self.assertAlmostEqual(few.tilted(few.level(tilt)), tilt)
        ahead = few.level(10.0)[:, 0]
        self.assertGreater(ahead[1], 0.0)
        self.assertEqual(ahead[2], 0.0)
        np.testing.assert_allclose(few.level(20.0) @ few.level(20.0).T, np.eye(3), atol=1e-12)


class Placed(unittest.TestCase):
    def test_the_foot_stands_still_and_the_hip_goes_over_it_at_an_even_pace(self) -> None:
        at = [few.places(WALK, Moment(True, share), 1.0) for share in (0.0, 0.5, 1.0)]
        for _, foot in at:
            np.testing.assert_array_equal(foot, np.zeros(3))
        # In its time down the body goes 0.6 of a stride of 3 m, and halfway the foot is 0.2 m ahead of the hip.
        np.testing.assert_allclose([hip for hip, _ in at], [[-1.1, 2.0, -0.1], [-0.2, 2.0, -0.1], [0.7, 2.0, -0.1]])

    def test_in_the_air_it_goes_a_whole_stride_up_and_out(self) -> None:
        begins, half, ends = (few.places(WALK, Moment(False, share), 1.0) for share in (0.0, 0.5, 1.0))
        np.testing.assert_allclose(begins[1], [-3.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(half[1], [-1.5, 0.3, -0.05])
        np.testing.assert_allclose(ends[1], [0.0, 0.0, 0.0], atol=1e-12)
        # It leaves the ground a quarter of the way in slower than halfway.
        self.assertAlmostEqual(few.places(WALK, Moment(False, 0.25), 1.0)[1][0], -3.0 * (1 - 0.15625))

    def test_a_left_foot_is_the_right_ones_likeness(self) -> None:
        for at in (Moment(True, 0.3), Moment(False, 0.3)):
            right, left = (few.places(WALK, at, way) for way in (1.0, -1.0))
            for one, other in zip(right, left, strict=True):
                np.testing.assert_allclose(other, one * [1.0, 1.0, -1.0])

    def test_the_body_never_jumps(self) -> None:
        hip, foot, down = walked(WALK, 160)
        np.testing.assert_allclose(np.diff(hip[:, 0]), 3.0 / STRIDE, atol=1e-9)
        self.assertLess(np.abs(np.diff(foot, axis=0)).max(), 0.25)
        np.testing.assert_allclose(np.ptp(foot[down & (np.arange(160) < 30)], axis=0), 0.0)


class Read(unittest.TestCase):
    def read(self, walk: Few, count: int, outward: float = 1.0, begins: int = 0) -> Few:
        hip, foot, down = walked(walk, count, outward, begins)
        return few.read(hip, foot, [few.level(walk.tilt)] * count, down, STRIDE, walk.down, outward)

    def test_a_walk_by_its_own_numbers_is_told_by_the_same(self) -> None:
        for outward in (1.0, -1.0):
            for begins in (0, 10, 35):
                got = self.read(WALK, 120, outward, begins)
                for name in Few.__dataclass_fields__:
                    self.assertAlmostEqual(getattr(got, name), getattr(WALK, name), places=6, msg=f"{name} of {outward} from {begins}")

    def test_the_whole_swing_is_read_and_not_a_piece_of_one(self) -> None:
        hip, foot, down = walked(WALK, 85, begins=45)
        # The record begins with the end of a swing, which is spoiled here, and has a whole one after it.
        foot[:5, 1] += 1.0
        self.assertAlmostEqual(few.read(hip, foot, [np.eye(3)], down, STRIDE, 0.6, 1.0).lift, 0.3, places=6)

    def test_a_body_that_hurries_and_lingers_goes_as_far_as_its_hip_does_in_a_stride(self) -> None:
        # It runs ahead and falls behind once in every stride of fifty moments.
        sway = 0.3 * np.sin(2.0 * np.pi * (np.arange(120) + 7) / STRIDE)
        ahead = 0.06 * np.arange(120) + sway
        self.assertAlmostEqual(few.paced(ahead, STRIDE), 0.06)
        self.assertAlmostEqual(few.paced(ahead[:51], STRIDE), 0.06)
        # A stride need not be a whole number of moments, and every stride that was seen counts alike.
        self.assertAlmostEqual(few.paced(ahead, STRIDE - 0.4), 0.06)
        slip = ahead.copy()
        slip[0] -= 0.7
        self.assertAlmostEqual(few.paced(slip, STRIDE), 0.06 + 0.7 / 70 / 50)
        # Seen for just less than one, there is only the straight line nearest to its way, which the sway bends.
        self.assertGreater(abs(few.paced(ahead[:50], STRIDE) - 0.06), 0.002)
        self.assertAlmostEqual(few.paced(ahead[:50] - sway[:50], STRIDE), 0.06)
        self.assertEqual(few.paced(ahead[:1], STRIDE), 0.0)
        # So a stride is read from the whole of it, whatever the body did within.
        hip, foot, down = walked(WALK, 90)
        hip[:, 0] += sway[:90]
        self.assertAlmostEqual(few.read(hip, foot, [np.eye(3)], down, STRIDE, 0.6, 1.0).stride, 3.0)

    def test_a_foot_never_seen_in_the_air_has_no_lift(self) -> None:
        got = self.read(WALK, 30)
        self.assertTrue(math.isnan(got.lift) and math.isnan(got.out))
        # A record of one time down begins and ends with it, so its last moment is the end.
        self.assertAlmostEqual(got.hip, 2.0)
        self.assertAlmostEqual(got.aside, 0.1)
        self.assertAlmostEqual(got.stride, 3.0)


# The made-up animal walks off to one side of the file's own axes.
WAY = np.array([[0.6, 0.0, -0.8], [0.0, 1.0, 0.0], [0.8, 0.0, 0.6]])
SOCKET = np.array([0.1, -0.2, 0.05])


def leg(hip: Any, foot: Any, down: Any, outward: float = 1.0, turns: Any = None, **more: Any) -> tool.Walk:
    """A recorded leg from where its hip and foot were along the ground's axes. Its knee is half a metre under its hip."""
    count = len(hip)
    turns = [few.level(WALK.tilt)] * count if turns is None else turns
    body, ground = np.tile(np.eye(4), (count, 1, 1)), np.tile(np.eye(4), (count, 1, 1))
    for k in range(count):
        body[k, :3, :3] = WAY @ turns[k] @ bird.BODY_AXES.T
        body[k, :3, 3] = WAY @ hip[k] - body[k, :3, :3] @ SOCKET
        ground[k, :3, :3], ground[k, :3, 3] = WAY, WAY @ foot[k]
    joints = np.stack([hip, hip - [0.0, 0.5, 0.0], hip - [0.0, 1.0, 0.0], foot], axis=1) @ WAY.T
    told: dict[str, Any] = {"kind": "made", "name": "made.one", "animal": "made", "leg": ALLIGATOR, "model": "no model", "angles": np.zeros((count, 9)), "stride": STRIDE, "share": WALK.down, "asked": (0, 1)}
    return tool.Walk(body=body, ground=ground, joints=joints, down=np.asarray(down), outward=outward, **{**told, **more})


def row(hip: Any, knee: Any, ankle: Any = (0.0, 0.0, 0.0)) -> np.ndarray:
    return np.concatenate([np.asarray(hip), np.asarray(knee), np.asarray(ankle), np.zeros(3 + 9)])


class Told(unittest.TestCase):
    def where(self, one: tool.Walk, way: str, numbers: Few = WALK) -> list[tuple[np.ndarray, np.ndarray]]:
        at, stands = few.phases(one.down, one.stride, one.share), tool.prints(one)
        return [tool.told(one, numbers, way, k, at[k], stands[k]) for k in range(len(at))]

    def test_a_walk_that_goes_by_its_numbers_is_told_where_it_was(self) -> None:
        for outward, begins in ((1.0, 0), (-1.0, 0), (1.0, 35)):
            one = leg(*walked(WALK, 120, outward, begins), outward)
            for name in Few.__dataclass_fields__:
                self.assertAlmostEqual(getattr(one.numbers, name), getattr(WALK, name), places=6)
            for way in set(tool.WAYS) - {tool.OURS, *tool.ALONE}:
                for k, (body, ground) in enumerate(self.where(one, way)):
                    np.testing.assert_allclose(body, one.body[k], atol=1e-9, err_msg=f"{way} {k}")
                    np.testing.assert_allclose(ground, one.ground[k], atol=1e-9, err_msg=f"{way} {k}")

    def test_only_what_is_put_back_is_as_it_was(self) -> None:
        hip, foot, down = walked(WALK, 100)
        strays, slips = np.array([0.03, 0.05, 0.07]), np.array([0.02, 0.01, 0.04])
        # The record is of an animal that swings, bounces and turns; the numbers are those of one that does not.
        turn = few.level(25.0) @ np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])
        one = leg(hip + strays, foot + slips, down, turns=[turn] * 100)
        level = WAY @ few.level(WALK.tilt) @ bird.BODY_AXES.T
        # The foot's print is where it stood, and all else is told from there.
        plain = {"hip": slips, "foot": slips, "turn": level}
        back: dict[str, dict[str, Any]] = {
            tool.FULL: {"hip": strays, "turn": WAY @ turn @ bird.BODY_AXES.T}, tool.TOLD: {}, tool.TURNED: {"turn": WAY @ turn @ bird.BODY_AXES.T}, tool.CARRIED: {"hip": strays},
            "ahead": {"hip": np.array([0.03, 0.01, 0.04])}, "up": {"hip": np.array([0.02, 0.05, 0.04])}, "side": {"hip": np.array([0.02, 0.01, 0.07])}, tool.STEPPED: {},
        }  # fmt: skip
        self.assertEqual(set(back), set(tool.WAYS) - {tool.OURS, *tool.ALONE})
        for way, was in back.items():
            wanted = {**plain, **was}
            for k, (body, ground) in enumerate(self.where(one, way)):
                np.testing.assert_allclose(body[:3, :3], wanted["turn"], atol=1e-9, err_msg=way)
                np.testing.assert_allclose(body[:3, :3] @ SOCKET + body[:3, 3], WAY @ (hip[k] + wanted["hip"]), atol=1e-9, err_msg=way)
                np.testing.assert_allclose(ground[:3, 3], WAY @ (foot[k] + wanted["foot"]), atol=1e-9, err_msg=way)
        # A foot that does not go by the numbers is told where it was only when it is put back.
        bent = foot + np.where(down, 0.0, 0.1)[:, None] * [0.0, 1.0, 0.0]
        one = leg(hip, bent, down)
        for way, high in ((tool.STEPPED, 0.1), (tool.FULL, 0.1), (tool.TOLD, 0.0), (tool.CARRIED, 0.0)):
            np.testing.assert_allclose([ground[1, 3] for _, ground in self.where(one, way)], foot[:, 1] + np.where(down, 0.0, high), atol=1e-9, err_msg=way)

    def test_a_print_is_where_the_foot_stood_or_stands_next(self) -> None:
        hip, foot, down = walked(WALK, 95)
        # It rolls a little while it stands, evenly about its middle.
        foot[:30, 0] += np.linspace(-0.01, 0.01, 30)
        got = tool.prints(leg(hip, foot, down))
        np.testing.assert_allclose(got[:30], np.tile([0.0, 0.5, -1.0], (30, 1)), atol=1e-9)
        np.testing.assert_allclose(got[30:80], np.tile([3.0, 0.5, -1.0], (50, 1)), atol=1e-9)
        # The last time in the air has no print after it, so it goes a stride on.
        np.testing.assert_allclose(got[80:], np.tile([6.0, 0.5, -1.0], (15, 1)), atol=1e-3)

    def test_a_stride_is_timed_by_what_was_seen_whole(self) -> None:
        def spells(*lengths: int, first: bool = True) -> np.ndarray:
            return np.concatenate([np.full(length, first == (n % 2 == 0)) for n, length in enumerate(lengths)])

        # Only the time in the air tells, and only where it was seen whole. The record may be longer than the stride.
        self.assertEqual(tool.timed(spells(93, 84, 24), 177.0), 1.0 - 84 / 177)
        self.assertEqual(tool.timed(spells(41, 71, 59, 30), 132.0), 1.0 - 71 / 132)
        self.assertEqual(tool.timed(spells(38, 71, 63, 29, first=False), 132.0), 1.0 - 63 / 132)
        self.assertEqual(tool.timed(spells(5, 10, 5, 20, 5), 40.0), 1.0 - 15 / 40)
        for down in (spells(5, 5), spells(5, 5, 5, first=False)):
            with self.assertRaisesRegex(SystemExit, "no time in the air"):
                tool.timed(down, 20.0)

    def test_a_birds_stride_lasts_until_its_weight_changes_feet_the_same_way_again(self) -> None:
        # The right foot presses harder, then the left from the fifth moment, the right from the ninth and the left again from the fourteenth.
        right = np.concatenate([np.full(5, 3.0), np.full(4, 1.0), np.full(5, 3.0), np.full(4, 1.0)])
        pushes = {"right": right, "left": 4.0 - right}
        held = mock.Mock(motions={"walk": (None, "forces")})
        with mock.patch.object(tool.bones_sway, "forces", lambda told, side: (np.column_stack([0.0 * right, pushes[side], 0.0 * right]), None)):
            self.assertEqual(tool.paces(held, "walk"), 9.0)

    def test_what_has_to_be_supposed_is_anothers_in_hip_heights(self) -> None:
        ours = Few(4.0, 9.0, 0.7, 0.8, -0.4, 3.0, 1.0, 0.2)
        self.assertEqual(tool.supposed(WALK, ours), Few(2.0, 3.0, 0.7, 0.1, -0.2, 10.0, 0.5, 0.1))


class Sums(unittest.TestCase):
    def pair(self) -> tool.Walk:
        hip = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0]])
        return leg(hip, np.zeros((3, 3)), [True, True, False], asked=(0, 1, 2))

    def test_how_far_off_a_pose_is(self) -> None:
        one = self.pair()
        hip, knee, ankle = one.joints[1, :3]
        got = tool.off(one, row(hip + [0.0, 0.0, 0.1], knee + [0.0, 0.0, 0.1], ankle + [0.3, 0.0, 0.0]), 1)
        # The thigh is half a metre long. The knee is only off as its hip is.
        np.testing.assert_allclose(got, [0.2, 0.6, 0.2, 0.0], atol=1e-9)
        got = tool.off(one, row(hip + [0.0, 0.0, 0.1], knee - [0.0, 0.0, 0.05], ankle), 1)
        np.testing.assert_allclose(got, [0.1, 0.0, 0.2, 0.3], atol=1e-9)
        self.assertEqual(tool.off(one, np.full(21, np.nan), 1), [math.inf] * 4)

    def test_of_many_poses_the_middle_one_is_told(self) -> None:
        one = self.pair()
        hip, knee, ankle = one.joints[1, :3]
        rows = np.array([row(hip, knee + [by, 0.0, 0.0], ankle) for by in (0.05, 0.1, 0.4)])
        np.testing.assert_allclose(tool.off(one, rows, 1), [0.2, 0.0, 0.0, 0.2], atol=1e-9)

    def test_every_way_is_asked_at_every_moment(self) -> None:
        one, two = leg(*walked(WALK, 120), asked=(3, 40)), leg(*walked(WALK, 120, -1.0), -1.0, asked=(60,))
        jobs, of = tool.asked([one, two], Few(4.0, 9.0, 0.7, 0.8, -0.4, 3.0, 1.0, 0.2))
        self.assertEqual(of, [(n, way, k) for n, moments in ((0, (3, 40)), (1, (60,))) for way in tool.WAYS for k in moments])
        for job, (n, way, k) in zip(jobs, of, strict=True):
            self.assertEqual((job.seed, job.leans, job.picks), (1000 * n + k, ("hips",), tool.PICKS if way == tool.TOLD else 0))
            if way != tool.OURS and way not in tool.ALONE:
                np.testing.assert_allclose(job.ground, (one, two)[n].ground[k], atol=1e-9)
        # By another's numbers the lifted foot goes twice as high.
        high = {way: job.ground[1, 3] for job, (n, way, k) in zip(jobs, of, strict=True) if (n, k) == (0, 40)}
        self.assertAlmostEqual(high[tool.TOLD], 0.5 + 0.3 * math.sin(math.pi / 2), places=6)
        self.assertAlmostEqual(high[tool.OURS], 0.5 + 0.5 * math.sin(math.pi / 2), places=6)
        # A tenth of its time down after it lands, a hip that has the foot 0.2 behind it halfway is that much farther on than one that has it 0.2 ahead. One whose foot is down for longer lands farther behind.
        ahead = {way: float((WAY.T @ (job.body[:3, :3] @ SOCKET + job.body[:3, 3]))[0]) for job, (n, way, k) in zip(jobs, of, strict=True) if (n, k) == (0, 3)}
        self.assertAlmostEqual(ahead["supposed_ahead"] - ahead[tool.TOLD], 0.4, places=6)
        self.assertAlmostEqual(ahead["supposed_down"] - ahead[tool.TOLD], -3.0 * 0.1 * 0.4, places=6)
        self.assertAlmostEqual(ahead[tool.OURS] - ahead[tool.TOLD], 0.4 - 3.0 * 0.1 * 0.4, places=6)

    def answers(self, walkers: Sequence[tool.Walk], of: Sequence[tuple[int, str, int]], knees: Mapping[tuple[int, str, int], float], none: Mapping[tuple[int, int], float]) -> list[dict[str, np.ndarray]]:
        """Poses whose knees are so many thighs off, a tenth where none is told, and by no rule."""
        out = []
        for n, way, k in of:
            hip, knee, ankle = walkers[n].joints[k, :3]
            by = knees.get((n, way, k), 0.1)
            rule = np.full(21, np.nan) if math.isinf(by) else row(hip, knee + [0.5 * by, 0.0, 0.0], ankle)
            drawn = [row(hip, knee + [0.5 * none[n, k], 0.0, 0.0], ankle)] if way == tool.TOLD and (n, k) in none else []
            out.append({"hips": rule, "none": np.array(drawn).reshape(-1, 21)})
        return out

    def test_each_leg_counts_once_by_its_middle_moment(self) -> None:
        walkers = [self.pair(), self.pair(), self.pair(), replace(self.pair(), kind="other.air", asked=(2,))]
        of = [(n, way, k) for n, one in enumerate(walkers) for way in tool.WAYS for k in one.asked]
        told = tool.TOLD
        knees = {(0, told, 0): 0.2, (0, told, 1): 0.4, (1, told, 0): 0.5, (1, told, 1): math.inf, (2, told, 0): 0.7, (2, told, 1): 0.7, (0, told, 2): 0.6, (1, told, 2): 0.8, (2, told, 2): 0.7, (3, told, 2): 0.9}
        none = {(0, 0): 0.25, (0, 1): 0.25, (1, 0): 0.6, (1, 1): 0.8, (2, 0): 0.9, (2, 1): 0.6, (0, 2): 0.7, (2, 2): 0.7, (3, 2): 1.0}
        got = tool.summed(walkers, of, self.answers(walkers, of, knees, none))
        self.assertEqual(set(got), {"made.down", "made.air", "other.air"})
        down = got["made.down"]
        self.assertEqual((down["legs"], down["moments"]), (3, 6))
        # Of the three legs' middles, 0.3, one past all measure and 0.7, the middle is 0.7.
        self.assertAlmostEqual(down[told]["knee"], 0.7)
        self.assertEqual((down[told]["not_found"], down[tool.FULL]["not_found"]), (1, 0))
        self.assertAlmostEqual(down[tool.FULL]["knee"], 0.1)
        # Nearer than no rule: one of the first leg's moments, one of the second's, one of the third's. No leg's middle is, but the third's.
        self.assertAlmostEqual(down["none"]["knee"], 0.7)
        self.assertEqual((down["none"]["nearer"], down["none"]["legs_nearer"]), (3, 1))
        # The second leg has no pose by no rule in the air, and a tie is not nearer.
        self.assertAlmostEqual(got["made.air"]["none"]["knee"], 0.7)
        self.assertEqual((got["made.air"]["none"]["nearer"], got["made.air"]["none"]["legs_nearer"]), (1, 1))
        self.assertAlmostEqual(got["made.air"][told]["knee"], 0.7)
        self.assertEqual((got["other.air"]["legs"], got["other.air"]["moments"]), (1, 1))

    def test_legs_that_mostly_do_not_reach_are_refused(self) -> None:
        walkers = [self.pair()]
        of = [(0, way, k) for way in tool.WAYS for k in (0, 1, 2)]
        with self.assertRaisesRegex(SystemExit, "made: told ahead, half the legs"):
            tool.summed(walkers, of, self.answers(walkers, of, {(0, "ahead", 0): math.inf, (0, "ahead", 1): math.inf}, {(0, 0): 1.0, (0, 1): 1.0, (0, 2): 1.0}))

    def test_a_kinds_numbers_are_its_middle_legs(self) -> None:
        def like(**more: float) -> tool.Walk:
            return leg(*walked(replace(WALK, **more), 120), kind="made")

        stands = leg(*walked(replace(WALK, aside=0.4), 30), kind="made.air")
        got = tool.numbered([like(lift=0.2), like(lift=0.4, stride=5.0), stands], replace(WALK, hip=1.0))
        self.assertEqual(list(got), ["made", "tyrannosaurus"])
        # The last was never seen in the air, so it says nothing of the lift: the middle is that of the other two, over a hip two metres high.
        self.assertAlmostEqual(got["made"]["lift"], 0.15, places=6)
        self.assertAlmostEqual(got["made"]["hip"], 2.0, places=6)
        self.assertAlmostEqual(got["made"]["stride"], 1.5, places=6)
        self.assertAlmostEqual(got["made"]["aside"], 0.05, places=6)
        self.assertEqual(got["tyrannosaurus"]["stride"], 3.0)
        np.testing.assert_allclose([got["made"]["between"][name] for name in ("lift", "stride", "aside")], [[0.1, 0.2], [1.5, 2.5], [0.05, 0.2]], atol=1e-6)


class Strays(unittest.TestCase):
    def test_a_walk_by_its_numbers_does_not_stray(self) -> None:
        got = tool.strays([leg(*walked(WALK, 50, -1.0), -1.0)])["made"]
        self.assertEqual(got["moments"], [5] * 10)
        for name, tenths in got.items():
            if name != "moments":
                # The record ends before the foot is down again, so its way through the air is read a little short.
                np.testing.assert_allclose(tenths, 0.0, atol=3e-3, err_msg=name)

    def test_a_sway_is_told_where_in_the_stride_it_is_and_out_from_the_body(self) -> None:
        for outward in (1.0, -1.0):
            hip, foot, down = walked(WALK, 200, outward, 10)
            # Four whole strides, so that what is added comes to nothing on the average and the numbers stay what they were.
            turn = 2.0 * np.pi * (np.arange(200) + 10) / STRIDE
            hip = hip + np.stack([0.0 * turn, 0.0 * turn, outward * 0.2 * np.sin(turn)], axis=1)
            foot = foot + np.where(down, 0.0, 0.1)[:, None] * [0.0, 1.0, 0.0]
            one = leg(hip, foot, down, outward)
            got = tool.strays([one, one])["made"]
            # Two strides' worth in each tenth, four times over. The foot is set less far out by as much as the hip's sway is while it is down.
            self.assertEqual(got["moments"], [40] * 10)
            swayed = np.array([0.1 * math.sin(2.0 * math.pi * (tenth + 0.4) / 10) for tenth in range(10)])
            while_down = 0.1 * float(np.mean(np.sin(turn[down])))
            np.testing.assert_allclose(got["hip_out"], swayed - while_down, atol=2e-3)
            np.testing.assert_allclose(got["hip_ahead"], 0.0, atol=2e-3)
            # The lift that is read has the tenth of a metre in it, and so has every moment in the air, so it is too high at the ends of the swing and right in its middle.
            self.assertEqual(got["foot_up"][:6], [0.0] * 6)
            self.assertAlmostEqual(got["foot_up"][8], 0.0, delta=3e-3)
            self.assertGreater(got["foot_up"][6], 0.02)

    def test_a_part_never_seen_is_told_as_that(self) -> None:
        got = tool.strays([leg(*walked(WALK, 30))])["made"]
        # A record of one time down goes from its first moment to its last.
        self.assertEqual((got["moments"], got["hip_ahead"][7:]), ([5, 5, 5, 5, 5, 4, 1, 0, 0, 0], [None] * 3))


class Played(unittest.TestCase):
    def played(self, reaches: Mapping[tuple[str, int], bool]) -> Any:
        one = leg(*walked(WALK, 60))
        asked: list[Any] = []

        def answers(do: Any, jobs: Any, at_once: int) -> list[dict[str, np.ndarray]]:
            asked.extend(jobs)
            half = len(jobs) // 2
            return [{"hips": np.full(21, float(n)) if reaches.get((tool.DRAWN[n // half], n % half), True) else np.full(21, np.nan)} for n in range(len(jobs))]

        with mock.patch.object(tool, "each", answers):
            return one, asked, *tool.played(one, range(0, 60, 10))

    def test_where_no_pose_reaches_the_nearest_that_did_is_drawn(self) -> None:
        one, asked, rows, bodies, lost = self.played({(tool.TOLD, 0): False, (tool.TOLD, 1): False, (tool.TOLD, 5): False})
        self.assertEqual([float(got[tool.FULL][0]) for got in rows], [0, 1, 2, 3, 4, 5])
        self.assertEqual([float(got[tool.TOLD][0]) for got in rows], [8, 8, 8, 9, 10, 10])
        self.assertEqual(lost.tolist(), [[False] * 6, [True, True, False, False, False, True]])
        np.testing.assert_array_equal(bodies[tool.FULL], one.body[::10])
        for n, k in enumerate((2, 2, 2, 3, 4, 4)):
            np.testing.assert_array_equal(bodies[tool.TOLD][n], asked[6 + k].body)

    def test_a_drawn_stride_is_told_by_the_moments_the_leg_reached(self) -> None:
        one = leg(*walked(WALK, 60))
        moments = range(0, 60, 10)
        # So many thighs off at each: down at 0, 10, 20 and 50, in the air at 30 and 40.
        by = {tool.FULL: (0.1, 0.2, 0.3, 0.4, 0.6, 0.9), tool.TOLD: (0.2, 0.3, 0.5, 0.7, 0.9, 0.7)}
        rows = [{way: row(one.joints[k, 0], one.joints[k, 1] + [0.0, 0.0, 0.5 * by[way][n]]) for way in tool.DRAWN} for n, k in enumerate(moments)]
        got = tool.strode(one, moments, rows, np.array([[False] * 6, [False, False, True, True, False, False]]))
        self.assertEqual((got["leg"], got["moments"]), ("made.one", 6))
        for way, down, air, lost in ((tool.FULL, 0.25, 0.5, 0), (tool.TOLD, 0.3, 0.9, 2)):
            self.assertAlmostEqual(got[way]["down"], down)
            self.assertAlmostEqual(got[way]["air"], air)
            self.assertEqual(got[way]["not_found"], lost)

    def test_a_leg_that_never_reaches_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "made.one: the leg told told reaches at no moment"):
            self.played({(tool.TOLD, k): False for k in range(6)})


GAIT = "stride_duration_s,duty_factor\n"


class Deposits(unittest.TestCase):
    """What is made of the two deposits, and the whole tool, on made-up ones."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.where = Path(folder.name)
        made_bird.archived(cls.where / "bird.zip")
        # The made-up alligators' table says nothing of strides, so it is written again.
        made_gator.deposit(cls.where / "first.zip")
        with zipfile.ZipFile(cls.where / "first.zip") as was, zipfile.ZipFile(cls.where / "steps.zip", "w") as now:
            for name in was.namelist():
                text = was.read(name)
                if name.endswith("stride_gait.csv"):
                    lines = text.decode("utf-8-sig").splitlines()
                    said = {gator.WHOLE: "0.5,0.6", "al05f07": "0.8,0.5", "al07f01": ",", "al10f04": "0.9,"}
                    text = ("\ufeff" + "\n".join([lines[0] + ",stride_duration_s,duty_factor", *(f"{line},{said.get(line.split(',')[1], '1,1')}" for line in lines[1:])])).encode()
                now.writestr(name, text)
        cls.sources = {}
        for tooled, file in ((bird, "bird.zip"), (gator, "steps.zip")):
            data = (cls.where / file).read_bytes()
            cls.sources[tooled] = {**tooled.SOURCE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    where: Any
    sources: Any

    def opened(self) -> Any:
        with mock.patch.object(bird, "SOURCE", self.sources[bird]), mock.patch.object(gator, "SOURCE", self.sources[gator]):
            return bird.opened(self.where / "bird.zip"), gator.opened(self.where / "steps.zip")

    def test_steps_with_no_stride_time_are_left_out(self) -> None:
        self.assertEqual(tool.gaited(self.where / "steps.zip"), {gator.WHOLE: (0.5, 0.6), "al05f07": (0.8, 0.5), "Deinosuchus_1": (1.0, 1.0)})

    def test_every_leg_is_told_as_it_was_recorded(self) -> None:
        deposit, (steps, whole, _) = self.opened()
        got = tool.alligators(steps, whole, tool.gaited(self.where / "steps.zip"))
        self.assertEqual([one.name for one in got], [f"alligator.{gator.WHOLE}", "alligator.al05f07", f"alligator.air.{gator.WHOLE}"])
        self.assertEqual([one.down.tolist() for one in got], [[True] * 6, [True] * 9, [False] * 3 + [True] * 6])
        # Half a second at twenty moments a second, and eight tenths.
        np.testing.assert_allclose([one.stride for one in got], [10.0, 16.0, 10.0])
        self.assertEqual([(one.share, one.outward) for one in got], [(0.6, 1.0), (0.5, 1.0), (0.6, 1.0)])
        self.assertEqual([one.asked for one in got], [(0, 1, 2, 3, 4, 5), tuple(gator.chosen(9, gator.MOMENTS)), (0, 1, 2)])
        # An animal is not told its own ranges.
        for one in got:
            low, high = gator.ranges(steps, "al05")["Knee_Flexion"]
            self.assertEqual((one.model.coordinates["Knee_Flexion"].low, one.model.coordinates["Knee_Flexion"].high), (low, high))
        # Nor is one told another's: each has the ranges of all the animals but itself.
        two = tool.alligators(steps, whole, {"al05f07": (0.8, 0.5), "al10f04": (0.8, 0.5)})
        wide = [gator.ranges(steps, one.animal)["Knee_Flexion"] for one in two]
        self.assertEqual([one.animal for one in two], ["al05", "al10"])
        self.assertNotEqual(*wide)
        self.assertEqual([(one.model.coordinates["Knee_Flexion"].low, one.model.coordinates["Knee_Flexion"].high) for one in two], wide)
        with mock.patch.multiple(tool, paces=lambda deposit, gait: {"walk": 20.0, "run": 24.0}[gait], timed=lambda down, stride: 10.0 / stride):
            birds = tool.birds(deposit)
            # Of a long record twelve moments are asked with the foot down and eight with it in the air.
            with mock.patch.object(bird, "moments", lambda one: {"ground": list(range(100, 140)), "air": list(range(200, 240))}):
                self.assertEqual([[sum(k < 200 for k in one.asked), sum(k >= 200 for k in one.asked)] for one in tool.birds(deposit)], [[12, 8]] * 4)
        self.assertEqual([one.name for one in birds], ["tinamou.walk.right", "tinamou.walk.left", "tinamou.run.right", "tinamou.run.left"])
        self.assertEqual([one.outward for one in birds], [1.0, -1.0, 1.0, -1.0])
        # Both legs of a bird go through a stride in the same time.
        self.assertEqual([(one.stride, one.share) for one in birds], [(20.0, 0.5)] * 2 + [(24.0, 10.0 / 24.0)] * 2)
        self.assertEqual({one.kind for one in birds}, {"tinamou.walk", "tinamou.run"})
        self.assertEqual(birds[1].asked, (*range(4, 12), *range(4), 12, 13))
        cases = [bird.case(deposit.read, *deposit.motions[gait], gait, side) for gait in bird.GAITS for side in bird.SIDES]
        for one, case in zip(birds, cases, strict=True):
            np.testing.assert_array_equal(one.joints, case.joints)
            wanted = bird.ranged(case, bird.filed(deposit.read, cases, case.gait))
            self.assertEqual({name: (at.low, at.high) for name, at in one.model.coordinates.items()}, {name: (at.low, at.high) for name, at in wanted.coordinates.items()})

    def test_the_tyrannosaurus_is_read_by_its_right_leg_over_one_stride(self) -> None:
        film = self.film()
        got = tool.tyrannosaurus(film)
        for name in Few.__dataclass_fields__:
            self.assertAlmostEqual(getattr(got, name), getattr(replace(WALK, tilt=0.0), name), places=6, msg=name)

    def film(self) -> dict[str, Any]:
        """A made-up walk of the Tyrannosaurus's right leg: its stride and the frame it begins again at, with frames before and after that are another walk's."""
        hip, foot, down = walked(WALK, 51, begins=10)
        # The ground the foot stands in begins at the tips of its toes, which is not where the living animals' feet are told.
        order = ["pelvis", "femur", "phalanx1", "ground"]
        world = np.tile(np.eye(4), (55, len(order), 1, 1))
        world[2:53, 1, :3, 3], world[2:53, 2, :3, 3], world[2:53, 3, :3, 3] = hip, foot, foot + np.array([0.6, 0.0, 0.0])
        name = tool.IN_USE.name
        return {"segments": np.array(order), f"{name}.world": world, f"{name}.stride": np.array([2, 53]), f"{name}.down": np.stack([np.concatenate([[False] * 2, down, [False] * 2]), np.ones(55, dtype=bool)], axis=1), "walks": np.array([name])}

    def test_the_whole_tool_and_its_verify(self) -> None:
        film, where = self.film(), self.where
        np.savez(where / "fall.npz", **film)
        mark = clear.marked(film, [tool.IN_USE.name])
        (where / "fall.json").write_text(json.dumps({"version": "bones-v24", "source": {"poses_sha256": mark}}))
        found = {"numbers": {"made": {"hip": 1.0}}, "legs": {part: {tool.TOLD: {"knee": 0.3}} for part in ("alligator.down", "tinamou.walk.down", "tinamou.run.down")}}
        asked: list[Any] = []

        def reaches(do: Any, jobs: Any, at_once: int) -> list[dict[str, np.ndarray]]:
            asked.append(len(jobs))
            return [{"hips": np.zeros(12 + len(job.leg.joints))} for job in jobs]

        studied: list[Any] = []

        def study(walkers: Any, ours: Few, jobs: int) -> Any:
            studied.append((len(walkers), round(ours.hip, 6)))
            return copy.deepcopy(found)

        args = ["--bird", str(where / "bird.zip"), "--steps", str(where / "steps.zip"), "--poses", str(where / "fall.npz"), "--out", str(where / "out" / "few.json"), "--film", str(where / "film"), "--jobs", "1"]
        said = io.StringIO()
        with (
            mock.patch.object(bird, "SOURCE", self.sources[bird]), mock.patch.object(gator, "SOURCE", self.sources[gator]), mock.patch.object(tool, "FELL", where / "fall.json"),
            mock.patch.multiple(tool, each=reaches, study=study, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5),
            contextlib.redirect_stdout(said),
        ):  # fmt: skip
            tool.main(args)
            tool.main([*args, "--verify"])
            self.assertIn("0.30 thighs off in alligators, 0.30 thighs off in a walking bird", said.getvalue())
            self.assertIn("agrees with", said.getvalue())
            # Four legs of birds and three of alligators.
            self.assertEqual(studied, [(7, 2.0)] * 2)
            self.assertEqual(asked, [2 * len(range(14)[bird.FILMED]), 2 * 9] * 2)
            table = json.loads((where / "out" / "few.json").read_text())
            self.assertEqual({animal: (one["leg"], one["moments"], one[tool.TOLD]["not_found"]) for animal, one in table["strides"].items()}, {"tinamou": ("tinamou.walk.right", 5, 0), "alligator": (f"alligator.air.{gator.WHOLE}", 9, 0)})
            self.assertEqual((table["version"], table["numbers"], table["source"]["tyrannosaurus"]["poses_sha256"]), ("bones-v29", found["numbers"], mark))
            table["legs"]["alligator.down"][tool.TOLD]["knee"] = 0.31
            (where / "out" / "few.json").write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found: .*alligator.down"):
                tool.main([*args, "--verify"])
            (where / "fall.json").write_text(json.dumps({"version": "bones-v24", "source": {"poses_sha256": "another"}}))
            with self.assertRaisesRegex(SystemExit, "poses are not the ones"):
                tool.main(args)
        for animal, moments in (("tinamou", 5), ("alligator", 9)):
            with np.load(where / "film" / f"{animal}.npz", allow_pickle=False) as drawn:
                self.assertEqual(len(drawn["times"]), moments)
                self.assertEqual((drawn["lost"].shape, len(drawn["down"])), ((2, moments), moments))
                for way in ("recorded", *tool.DRAWN):
                    self.assertEqual((len(drawn[f"{way}.world"]), drawn[f"{way}.joints"].shape), (moments, (moments, 4, 3)))
                # The body the rule was told is drawn where it was told, and that is not where it was.
                np.testing.assert_allclose(drawn[f"{tool.FULL}.world"][:, 0], drawn["recorded.world"][:, 0], atol=1e-9)
                self.assertGreater(float(np.abs(drawn[f"{tool.TOLD}.world"][:, 0] - drawn["recorded.world"][:, 0]).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
