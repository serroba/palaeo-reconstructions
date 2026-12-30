"""Feet set under the weight, on a made-up bird and a made-up pair of legs."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import types
import unittest
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_fall as fell
import bones_few as told
import bones_step
import bones_sway
import bones_under as tool
import test_bones_bird as made_bird
import test_bones_fall as made_walks
import test_bones_let_out as pair
import test_bones_sway as made_sway
from bones import balance, clear, fall, simm, under
from bones.few import Few
from bones.simm import Array

WALK = Few(hip=2.0, stride=3.0, down=0.6, aside=0.1, ahead=0.7, tilt=10.0, lift=0.3, out=-0.05)
OURS = Few(hip=4.0, stride=5.0, down=0.55, aside=0.0, ahead=-0.4, tilt=0.0, lift=0.2, out=0.0)
WAY = np.array([1.0, 0.0, 0.0])


class Feet(unittest.TestCase):
    def test_the_foot_is_set_where_the_weight_it_makes_asks_it_to_be(self) -> None:
        asked: list[float] = []

        def weight(walk: Few) -> float:
            asked.append(walk.ahead)
            return 0.5 + 0.1 * walk.ahead

        got = under.feet(WALK, weight, 0.2)
        # a = 0.5 + 0.1 a - 0.2.
        self.assertAlmostEqual(got.few.ahead, 1 / 3, places=4)
        self.assertAlmostEqual(got.weight, got.few.ahead + 0.2)
        # What the walk said of it is not listened to, and nothing else of it is changed.
        self.assertEqual(asked[0], 0.0)
        self.assertEqual(replace(got.few, ahead=0.7), WALK)
        self.assertEqual(got.rounds, len(asked))
        self.assertGreater(got.rounds, 3)

    def test_how_near_is_told_in_hip_heights(self) -> None:
        rounds = [under.feet(replace(WALK, hip=hip), lambda walk: 0.5 + 0.1 * walk.ahead, 0.2).rounds for hip in (0.002, 200.0)]
        self.assertEqual(rounds, [8, 3])

    def test_a_weight_that_runs_away_from_the_feet_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "do not settle in 5 rounds"):
            under.feet(WALK, lambda walk: 1.0 + 1.5 * walk.ahead, 0.2, rounds=5)


class Apart(unittest.TestCase):
    def test_a_harder_press_counts_for_more_and_a_foot_in_the_air_for_nothing(self) -> None:
        weight = np.array([[1.0], [2.0]])
        press = np.array([[1.5, np.nan], [2.1, 1.0]])
        force = np.array([[3.0, 0.0], [1.0, 1.0]])
        self.assertAlmostEqual(under.apart(weight, press, force), (3 * 0.5 + 0.1 - 1.0) / 5)

    def test_no_force_and_a_force_that_pulls_are_refused(self) -> None:
        for force in ([[0.0]], [[2.0], [-0.1]]):
            with self.subTest(force=force), self.assertRaisesRegex(ValueError, "presses down or not at all"):
                under.apart(np.zeros((len(force), 1)), np.zeros((len(force), 1)), np.array(force))


class Carried(unittest.TestCase):
    def test_the_whole_weight_goes_as_far_as_it_is_told_whichever_way_the_part_lies(self) -> None:
        world = simm.placed(pair.MODEL, None, pair.RIGHT)
        turn = np.eye(4)
        turn[:3, :3] = [[0.0, -1.0, 0.0], [0.6, 0.0, -0.8], [0.8, 0.0, 0.6]]
        world = {name: turn @ at for name, at in world.items()}
        by = np.array([0.3, -0.1, 0.05])
        got = under.carried(pair.MODEL, "hips", world["hips"][:3, :3], by)
        was, now = (balance.weighed(model, world)[1] for model in (pair.MODEL, got))
        np.testing.assert_allclose(now - was, by, atol=1e-12)
        self.assertEqual({name for name in got.segments if got.segments[name] != pair.MODEL.segments[name]}, {"hips"})
        self.assertEqual(got.segments["hips"].mass, pair.MODEL.segments["hips"].mass)
        for way in np.eye(3):
            self.assertAlmostEqual(under.ahead_of(got, world, "thigh", way) - under.ahead_of(pair.MODEL, world, "thigh", way), float(by @ way))
        np.testing.assert_allclose([under.ahead_of(got, world, "thigh", way) for way in np.eye(3)], now - world["thigh"][:3, 3], atol=1e-12)

    def test_a_part_that_weighs_nothing_moves_nothing(self) -> None:
        with self.assertRaisesRegex(ValueError, "floor weighs nothing"):
            under.carried(pair.MODEL, "floor", np.eye(3), np.ones(3))


def deposit() -> bird.Deposit:
    return made_sway.deposit()


def midway(one: Any) -> list[float]:
    """Each of a leg's joints halfway through what it is allowed."""
    ends = [one.model.coordinates[name] for name in one.leg.joints]
    return [(at.low + at.high) / 2 for at in ends]


def walkers(held: bird.Deposit) -> list[told.Walk]:
    with mock.patch.multiple(told, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5):
        return told.birds(held)


class Weighed(unittest.TestCase):
    """The made-up bird's weight."""

    def test_a_toe_is_as_long_as_its_farthest_corner_is_from_its_base(self) -> None:
        # A square a hundredth by two, three times as long as drawn: the left one's corners reach as far as the right one's.
        self.assertAlmostEqual(tool.toes(deposit()), math.hypot(0.03, 0.02))
        held = deposit()
        held.shapes["L_Digit_II.obj"] = replace(held.shapes["L_Digit_II.obj"], points=held.shapes["L_Digit_II.obj"].points * 3)
        self.assertAlmostEqual(tool.toes(held), 2 * math.hypot(0.03, 0.02))

    def test_a_stride_begins_as_the_foot_comes_down(self) -> None:
        got = [tool.at_phase(share, 0.6) for share in (0.0, 0.3, 0.54, 0.6, 0.9)]
        self.assertEqual([one.down for one in got], [True, True, True, False, False])
        np.testing.assert_allclose([one.share for one in got], [0.0, 0.5, 0.9, 0.0, 0.75], atol=1e-12)

    def test_the_bird_is_weighed_whole(self) -> None:
        held = deposit()
        two = [one for one in walkers(held) if one.kind == "tinamou.walk"]
        # One hip a little ahead of the other, and each part heaviest somewhere off its own beginning.
        two[1] = replace(two[1], joints=two[1].joints + [0.004, 0.0, 0.0])
        numbers = replace(two[0].numbers, tilt=17.0)
        centres = {name: (0.01, -0.02 - 0.001 * n, 0.003) for n, name in enumerate(sorted(held.read.model.segments)) if name.endswith(("thigh", "crus", "pes"))}
        jobs: list[Any] = []

        def each(do: Any, asked: Sequence[Any], at_once: int) -> list[dict[str, Array]]:
            """Every leg answered halfway through what its joints are allowed, and a little farther at each moment."""
            jobs.extend(asked)
            self.assertIs(do, tool.answered)
            out = []
            for n, one in enumerate(asked):
                values = [at + 0.01 * n for at in midway(one)]
                world = simm.placed(one.model, dict(zip(one.leg.joints, values, strict=True)), one.leg.body)
                joints = [(one.body @ world[name])[:3, 3] for name in one.leg.bones]
                foot = one.body @ world[one.leg.bones[-1]]
                out.append({told.LEAN: np.concatenate([*joints, (foot @ [-0.045, 0.0, 0.0, 1.0])[:3], values])})
            return out

        model = held.read.model
        model = replace(model, segments={name: replace(one, centre=centres.get(name, one.centre)) for name, one in model.segments.items()})
        moments: list[Any] = []
        real = tool.at_phase

        def phase(share: float, down: float) -> Any:
            moments.append((share, down))
            return real(share, down)

        # What the legs' joints are is measured from the thigh's, the shank's and the foot's own places, and the made-up ones begin a little off them.
        with mock.patch.multiple(tool, each=each, at_phase=phase):
            got = tool.ahead(tool.Weights(model, 0.0), two, numbers)
        # Each moment stands for as much of the stride as the next.
        np.testing.assert_allclose(moments, [((n + 0.5) / tool.PHASES, numbers.down) for n in range(tool.PHASES)] * 2)
        self.assertEqual(len(jobs), 2 * tool.PHASES)
        first = list(jobs)
        legs, hips, trunk = np.zeros(3), [], np.zeros(3)
        rows = each(tool.answered, first, 1)
        for n, walk in enumerate(two):
            side = "Right" if walk.outward > 0 else "Left"
            for job, row in list(zip(first, rows, strict=True))[n * tool.PHASES : (n + 1) * tool.PHASES]:
                answer = row[told.LEAN]
                world = simm.placed(walk.model, dict(zip(walk.leg.joints, answer[12:], strict=True)), walk.leg.body)
                for part in ("thigh", "crus", "pes"):
                    legs += made_bird.MASS[part] * ((job.body @ world[f"{side}_{part}"] @ [*centres[f"{side}_{part}"], 1.0])[:3] - answer[:3]) @ walk.axes / tool.PHASES
                legs += made_bird.MASS["digits"] * (answer[9:12] - answer[:3]) @ walk.axes / tool.PHASES
            hips.append((np.linalg.inv(walk.body[0]) @ [*walk.joints[0, 0], 1.0])[:3])
        # The body's own axes: backward, to a side and up, tipped up in front by the tilt. Its weight is at its own place, and the hips are off that.
        lean = math.radians(17.0)
        back, _, up = -np.mean(hips, axis=0)
        trunk[0] = -back * math.cos(lean) - up * math.sin(lean)
        self.assertAlmostEqual(got, float((legs[0] + made_bird.MASS["Body"] * trunk[0]) / made_sway.MASS), places=9)

    def test_a_leg_that_seldom_reaches_is_refused(self) -> None:
        held = deposit()
        two = [one for one in walkers(held) if one.kind == "tinamou.walk"]

        def each(do: Any, asked: Sequence[Any], at_once: int, lost: int = 6) -> list[dict[str, Array]]:
            return [{told.LEAN: np.array([*np.zeros(12), *midway(one)]) * (np.nan if n < lost else 1.0)} for n, one in enumerate(asked)]

        with mock.patch.object(tool, "each", each), self.assertRaisesRegex(SystemExit, f"{two[0].name}: the leg reaches at too few"):
            tool.ahead(tool.Weights(held.read.model, 0.0), two, two[0].numbers)
        with mock.patch.object(tool, "each", lambda *job: each(*job, lost=5)):
            self.assertTrue(math.isfinite(tool.ahead(tool.Weights(held.read.model, 0.0), two, two[0].numbers)))


class Filmed(unittest.TestCase):
    def test_the_weight_the_feet_and_the_press_are_where_they_were(self) -> None:
        got = tool.filmed(deposit(), "walk", 0.1, 0.03)
        first, last = made_sway.TURNS[0], made_sway.TURNS[2]
        world = [made_bird.by_hand(dict(zip(made_bird.COLUMNS, made_sway.ROWS[k], strict=True))) for k in range(first, last + 1)]
        there = np.array([made_sway.weighed(k) for k in range(first, last + 1)])
        way = there[-1] - there[0]
        ahead = np.array([way[0], 0.0, way[2]]) / math.hypot(way[0], way[2])
        weight = there @ ahead
        hips = np.array([[one[f"{word}_thigh"][:3, 3] @ ahead for word in ("Right", "Left")] for one in world])
        base = np.array([[one[f"{word}_digits"][:3, 3] @ ahead for word in ("Right", "Left")] for one in world])
        stood, _ = bones_sway.from_bird(deposit(), "walk")
        plates = made_sway.pressing(made_sway.ROWS)[1]
        columns = {(own, what): np.array(plates.column(f"{own}_ground_force_{what}"))[first : last + 1] for own in "RL" for what in ("vy", "px", "py", "pz")}
        force = np.where(stood.down, np.stack([columns[own, "vy"] for own in "RL"], axis=1), 0.0)
        press = np.stack([columns[own, "px"] * ahead[0] + columns[own, "pz"] * ahead[2] for own in "RL"], axis=1)
        middle = hips.mean(axis=1)
        self.assertAlmostEqual(got["weight"], float((weight - middle).mean()) / 0.1)
        self.assertAlmostEqual(got["feet"], float(np.average(base - middle[:, None], weights=force)) / 0.1)
        self.assertAlmostEqual(got["press"], float(np.average(press - base, weights=force)) / 0.1)
        self.assertAlmostEqual(got["press_of_toes"], got["press"] * 0.1 / 0.03)
        self.assertAlmostEqual(got["press_ahead_of_weight"], float(np.average(press - weight[:, None], weights=force)) / 0.1)


class Knees(unittest.TestCase):
    def test_each_way_sets_the_foot_and_each_leg_counts_once(self) -> None:
        def walk(name: str, kind: str, hip: float, down: Sequence[bool]) -> Any:
            return types.SimpleNamespace(name=name, kind=kind, down=np.array(down), stride=9.0, share=0.5, numbers=replace(WALK, hip=hip), asked=tuple(range(len(down))), leg="leg", model="model")

        legs = [walk("a", "slow", 2.0, [True, True, True, False]), walk("b", "slow", 1.0, [False, True, True, True]), walk("c", "fast", 1.0, [True, True, True, True])]
        sets = {"one": {"a": 0.1, "b": 0.2, "c": 0.3}, "two": {"a": 0.5, "b": 0.5, "c": 0.5}}
        with (
            mock.patch.object(tool.few, "phases", lambda down, stride, share: list(down)),
            mock.patch.object(told, "prints", lambda one: [None] * len(one.down)),
            mock.patch.object(told, "told", lambda one, numbers, way, k, at, stands: ((numbers.ahead, numbers.stride, way, at), k)),
            mock.patch.object(tool, "Asked", lambda leg, model, body, ground, leans: (body, ground, leans)),
            mock.patch.object(tool, "each", lambda do, asked, jobs: [{told.LEAN: one} for one in asked]),
            mock.patch.object(told, "off", lambda one, found, k: (found[0][0] + 0.01 * k * k, 9.0) if found == ((found[0][0], 3.0, told.TOLD, True), k, (told.LEAN,)) else (math.nan,)),
        ):
            got = tool.knees(legs, sets)
        self.assertEqual(list(got), ["slow", "fast"])
        # The first leg's hip is two high, and its middle moment of three is the second; the second leg's first moment is in the air.
        for kind, way, wanted in (("slow", "one", (0.2 + 0.01 + 0.2 + 0.04) / 2), ("slow", "two", (1.0 + 0.01 + 0.5 + 0.04) / 2), ("fast", "one", 0.3 + 0.025), ("fast", "two", 0.525)):
            self.assertAlmostEqual(got[kind][way], wanted, msg=f"{kind} {way}")


class Birds(unittest.TestCase):
    def test_a_foot_is_set_by_its_own_its_pairs_the_weights_and_anothers(self) -> None:
        held, asked, sets = deposit(), [], {}

        def ahead(weights: Any, two: Sequence[told.Walk], numbers: Few, jobs: int) -> float:
            asked.append((weights, [one.name for one in two], numbers, jobs))
            return 0.3 * numbers.hip + weights.press

        def knees(legs: Any, by: Mapping[str, Mapping[str, float]], jobs: int) -> Any:
            sets.update(copy.deepcopy(dict(by)))
            return {f"tinamou.{gait}": {way: 0.5 for way in by} for gait in bird.GAITS}

        filmed: list[Any] = []

        def seen(*job: Any) -> dict[str, float]:
            filmed.append(job[1:])
            return {"weight": 0.4}

        with mock.patch.multiple(told, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5), mock.patch.multiple(tool, ahead=ahead, knees=knees, filmed=seen):
            got = tool.birds(held, OURS, 3)
        legs = {one.name: one.numbers for one in walkers(held)}
        toe = math.hypot(0.03, 0.02)
        for gait in bird.GAITS:
            names = [f"tinamou.{gait}.{side}" for side in ("right", "left")]
            hip = float(np.mean([legs[name].hip for name in names]))
            own = [legs[name].ahead / legs[name].hip for name in names]
            first = next(one for one in asked if one[1] == names)
            # What is seen of the bird is the middle of its two legs, and what is not is the other animal's in hip heights.
            self.assertAlmostEqual(first[2].hip, hip)
            self.assertAlmostEqual(first[2].stride, float(np.mean([legs[name].stride for name in names])))
            self.assertAlmostEqual(first[2].down, OURS.down)
            self.assertAlmostEqual(first[2].lift, 0.05 * hip)
            self.assertEqual((first[2].ahead, first[3]), (0.0, 3))
            self.assertAlmostEqual(first[0].press, toe / 2)
            self.assertIs(first[0].model, held.read.model)
            row = got[gait]
            self.assertEqual((row["filmed"], row["knee"]), ({"weight": 0.4}, dict.fromkeys(tool.WAYS, 0.5)))
            self.assertAlmostEqual(row["set"]["weighed"], 0.3)
            self.assertAlmostEqual(row["set"]["press"], toe / 2 / hip)
            self.assertAlmostEqual(row["set"]["weight"], 0.3 + toe / 2 / hip)
            self.assertAlmostEqual(row["set"]["lent"], -0.1)
            self.assertAlmostEqual(row["set"]["recorded"], float(np.mean([legs[name].ahead for name in names])) / hip)
            np.testing.assert_allclose(row["set"]["legs"], own)
            for name, mine in zip(names, own, strict=True):
                np.testing.assert_allclose([sets[way][name] for way in tool.WAYS], [mine, np.mean(own), 0.3, -0.1], atol=1e-12)
            self.assertIn((gait, first[2].hip, tool.toes(held)), filmed)


ORDER = sorted(pair.MODEL.segments)
HEIGHT = 1.5
PACE = fell.Pace(True, 0.8, 0.3)


def rex(**changed: Any) -> tool.Rex:
    return replace(tool.Rex(pair.MODEL, pair.WHO, 0.2, made_walks.ALONE, HEIGHT, toes="floor", foot="foot"), **changed)


def small(**changed: Any) -> Any:
    held = contextlib.ExitStack()
    held.enter_context(made_walks.small())
    held.enter_context(mock.patch.multiple(tool, PACE=PACE, **changed))
    return held


class Rex(unittest.TestCase):
    """The walk in use with its weight moved, on the made-up pair of legs."""

    def test_the_weight_is_as_far_ahead_of_the_hip_as_it_is_told(self) -> None:
        one = rex()
        self.assertAlmostEqual(one.rests, float(balance.weighed(pair.MODEL, one.rest)[1][0] - one.rest["thigh"][0, 3]))
        with small():
            for at in (one.rests, 0.1):
                w = one.ready(at)
                self.assertAlmostEqual(under.ahead_of(w.st.model, one.rest, "thigh", WAY), at)
        # Only ahead: it is no higher and no farther to a side.
        np.testing.assert_allclose((balance.weighed(w.st.model, one.rest)[1] - balance.weighed(pair.MODEL, one.rest)[1])[1:], 0.0, atol=1e-12)

    def test_the_pelvis_is_turned_as_the_file_rests_it(self) -> None:
        one, asked = rex(), []
        world = dict(one.rest)
        world["hips"] = world["hips"].copy()
        world["hips"][:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

        def carried(*job: Any) -> Any:
            asked.append(job)
            raise LookupError

        with mock.patch.object(tool.Rex, "rest", world), mock.patch.object(under, "carried", carried), self.assertRaises(LookupError):
            one.ready(0.1)
        self.assertEqual(asked[0][:2], (pair.MODEL, "hips"))
        np.testing.assert_allclose(asked[0][2], world["hips"][:3, :3])

    def test_a_stride_that_goes_on_for_ever_has_its_weight_where_the_press_asks(self) -> None:
        one = rex()
        with small():
            lower, poses = tool.strode((one, one.rests, 0.0, ORDER))
            back, moved = tool.strode((one, one.rests, 0.02, ORDER))
            w = one.ready(one.rests)
            first, moves = bones_step.stride(w, 0.3)
            asked = bones_step.moments(first, moves, [2, 8, 2, 8], PACE.lift_m)
            pressed = fell.pressed_at(w, asked)
            wanted = fall.round_and_round(pressed[:-1], fell.apart_s(PACE), HEIGHT, pressed[-1] - pressed[0])
        self.assertEqual((lower, back), (0.0, 0.0))
        self.assertEqual(len(poses["world"]), 20)
        np.testing.assert_allclose(poses["weight"][:, [0, 2]], wanted, atol=1e-6)
        # Pressing farther back is the weight as much farther back, over the same feet.
        np.testing.assert_allclose(moved["weight"][:, [0, 2]] - poses["weight"][:, [0, 2]], [[-0.02, 0.0]] * 20, atol=1e-6)
        down = poses["down"][:, 0]
        floor = ORDER.index("floor")
        np.testing.assert_allclose(moved["world"][down][:, floor], poses["world"][down][:, floor], atol=1e-6)
        # The knee is bent as the joint is turned.
        self.assertEqual(len(poses["bend"]), 20)
        thigh, shin = (poses["world"][:, ORDER.index(name), :3, :3] for name in ("thigh", "shin"))
        turned = [math.degrees(math.acos(min(1.0, (np.trace(a.T @ b) - 1) / 2))) for a, b in zip(thigh, shin, strict=True)]
        rest = [abs(float(one)) for one in poses["bend"]]
        self.assertGreater(float(np.corrcoef(turned, rest)[0, 1]), 0.99)

    def test_the_hips_are_held_no_lower_than_the_leg_needs(self) -> None:
        real, asked = bones_step.walked, []

        def walked(w: Any, moments: Any, drop: float) -> Any:
            asked.append((round(drop, 3), moments[3][1].at[1]))
            frames, lost = real(w, moments, 0.2)
            return (frames, lost) if drop > 0.27 else (frames[:4], 2)

        one = rex()
        with small(LOWER=(0.0, 0.05, 0.1, 0.15)), mock.patch.object(bones_step, "walked", walked):
            lower, poses = tool.strode((one, one.rests, 0.0, ORDER))
            self.assertEqual((lower, len(poses["world"])), (0.1, 20))
            self.assertEqual([drop for drop, _ in asked], [0.2, 0.25, 0.3])
            # A weight held lower swings farther to follow the same feet.
            self.assertEqual(len({at for _, at in asked}), 3)
            with mock.patch.object(tool, "LOWER", (0.0, 0.05)):
                self.assertEqual(tool.strode((one, one.rests, 0.0, ORDER)), (None, {}))

    def test_a_pace_with_no_length_of_step_is_refused(self) -> None:
        with small(), mock.patch.object(tool, "PACE", fell.Pace(True, 0.8)), self.assertRaisesRegex(ValueError, "steps of some length"):
            tool.strode((rex(), 0.0, 0.0, ORDER))


def posed(knees: Sequence[float], hips: Sequence[float] = (0.0, 0.1, 0.2, 0.3)) -> dict[str, Array]:
    """Four frames of a made-up leg: its hip two up, its knee so far ahead of it and one below, its toes standing at a half, and its weight three tenths ahead of the hip."""
    order = ["thigh", "shin", "foot", "floor"]
    world = np.tile(np.eye(4), (4, len(order), 1, 1))
    for k, (hip, knee) in enumerate(zip(hips, knees, strict=True)):
        for n, at in enumerate(([hip, 2.0, 0.0], [hip + knee, 1.0, 0.0], [hip, 0.3, 0.0], [0.5, 0.0, 0.0])):
            world[k, n, :3, 3] = at
    weight = np.array([[hip + 0.3, 1.5, 0.0] for hip in hips])
    return {"world": world, "weight": weight, "down": np.array([[1, 0], [1, 1], [1, 0], [0, 1]]), "bend": np.array([30.0, 34.0, 32.0, 90.0])}


SMALL = ["thigh", "shin", "foot", "floor"]


class Stepped(unittest.TestCase):
    def test_what_a_stride_comes_to_is_told_while_the_foot_is_down(self) -> None:
        own, other = posed((0.0, 0.1, 0.2, 5.0)), posed((0.3, 0.2, 0.2, 9.0))
        got = tool.stepped(rex(), SMALL, own, None)
        self.assertEqual(set(got), {"weight", "set", "thigh_ahead_deg", "bent_deg"})
        np.testing.assert_allclose([got["weight"], got["set"], got["thigh_ahead_deg"], got["bent_deg"]], [0.3, 0.4, math.degrees(math.atan(0.1)), 32.0])
        two = tool.stepped(rex(), SMALL, other, own)
        np.testing.assert_allclose([two["knee_m"], two["knee_most_m"]], [0.1, 0.3], atol=1e-12)
        self.assertAlmostEqual(two["thigh_ahead_deg"], math.degrees(math.atan(0.2)))

    def test_joints_are_told_from_the_hip_in_every_frame(self) -> None:
        got = tool.joined(posed((0.0, 0.1, 0.2, 5.0))["world"], SMALL, rex())
        self.assertEqual(got.shape, (4, 2, 3))
        np.testing.assert_allclose(got[:, 0], [[0.0, -1.0, 0.0], [0.1, -1.0, 0.0], [0.2, -1.0, 0.0], [5.0, -1.0, 0.0]], atol=1e-12)
        np.testing.assert_allclose(got[:, 1], [[0.0, -1.7, 0.0]] * 4, atol=1e-12)

    def test_the_press_is_told_while_the_foot_stands_alone(self) -> None:
        one = posed((0.0, 0.1, 0.2, 5.0))

        def pad(row: Array) -> Array:
            return np.concatenate([row[:1] + 50, row, row[:1] + 50])

        film = {
            "segments": np.array(SMALL), "made.stride": np.array([1, 5]), "made.world": pad(one["world"]), "made.down": pad(one["down"]),
            "made.pressed": pad(np.array([[0.8, 0.0], [7.0, 0.0], [0.9, 0.0], [7.0, 0.0]])), "shape.foot.corners": np.array([[0.4, 0.0, 0.0], [1.2, 0.0, 0.0]]),
        }  # fmt: skip
        got = tool.presses(rex(), film, "made")
        # The foot's farthest corner is 1.2 ahead of its own place, at the hip: 0.7 and 0.9 past the base of the toes.
        np.testing.assert_allclose([got["press"], got["toes"], got["press_of_toes"]], [0.35, 0.8, 0.4375])


class Rexes(unittest.TestCase):
    def film(self) -> dict[str, Any]:
        """A saved walk whose stride is told to begin a frame after the one that goes on for ever does: half of two."""
        one = posed((0.0, 0.1, 0.2, 0.3))
        world = np.concatenate([one["world"][:1] + 3.0, one["world"], one["world"][:3]])
        world[2, 1, 1, 3] += 0.04
        name = tool.IN_USE.name
        return {"segments": np.array(SMALL), f"{name}.world": world, f"{name}.stride": np.array([2, 6])}

    def asked(self, answers: Any = None, film: Any = None) -> tuple[Any, Any, list[Any]]:
        jobs: list[Any] = []

        def each(do: Any, asked: Sequence[Any], at_once: int) -> list[Any]:
            self.assertIs(do, tool.strode)
            jobs.extend(asked)
            return [answers(n) if answers else ((0.0, posed((0.0, 0.1, 0.2, 0.3))) if n % 5 != 3 else (0.1, posed((0.1, 0.2, 0.4, 0.3))) if n != 8 else (None, {})) for n in range(len(asked))]

        presses = {"press": 0.5, "toes": 0.8, "press_of_toes": 0.625}
        with made_walks.small(), mock.patch.multiple(tool, each=each, PACE=PACE, presses=lambda *job: presses):
            return *tool.rexes(rex(), film or self.film(), 3), jobs

    def test_the_weight_is_put_at_every_place_the_others_give(self) -> None:
        got, kept, jobs = self.asked()
        one = rex()
        size = 0.881 / 28.8
        names = [tool.OWN, tool.BACK, *(f"{who} {which}" for who in tool.PUBLISHED["models"] for which in ("most ahead", "lightest", "heaviest", "most behind"))]
        self.assertEqual(list(got["walks"]), names)
        self.assertEqual(len(names), 18)
        self.assertAlmostEqual(got["leg_length"], 100 * size)
        # Its thigh bone is 1.28 m long, by the same animal's weight told in metres and in hundredths of that.
        np.testing.assert_allclose(got["likeliest"], [0.30 * 1.2805, 0.45 * 1.2805], atol=1e-4)
        self.assertEqual([job[3] for job in jobs], [SMALL] * 18)
        at = {name: job[1:3] for name, job in zip(names, jobs, strict=True)}
        np.testing.assert_allclose(at[tool.OWN], (one.rests, 0.0))
        # Pressing farther back: 0.41 of toes 0.8 long, and not 0.5.
        np.testing.assert_allclose(at[tool.BACK], (one.rests, 0.5 - 0.41 * 0.8))
        np.testing.assert_allclose(at["MOR 555 most ahead"], (0.881, 0.0))
        np.testing.assert_allclose(at["Carnegie most behind"], (-0.8 * size, 0.0))
        np.testing.assert_allclose(at["Sue lightest"], (26.6 * size, 0.0))
        for name, where in at.items():
            self.assertEqual((got["walks"][name]["at"], got["walks"][name]["back"]), where)
        self.assertAlmostEqual(got["thigh"], float(np.linalg.norm(one.rest["shin"][:3, 3] - one.rest["thigh"][:3, 3])))
        self.assertEqual((got["rests"], got["presses"]["toes"]), (one.rests, 0.8))
        # The walks are compared with the one in use, which is compared with nothing.
        self.assertNotIn("knee_m", got["walks"][tool.OWN])
        self.assertAlmostEqual(got["walks"]["MOR 555 lightest"]["knee_m"], 0.1)
        self.assertEqual([got["walks"][names[n]]["lower"] for n in (0, 3, 8)], [0.0, 0.1, None])
        self.assertEqual(set(got["walks"][names[8]]), {"at", "back", "lower"})
        self.assertEqual({name.rsplit(".", 1)[0] for name in kept if "." in name}, set(tool.SHOWN))
        # Ten frames to a step, and eight tenths of a step to a second.
        self.assertAlmostEqual(float(kept["step_s"]), 0.125)

    def test_the_stride_is_held_to_the_saved_walk_frame_for_frame(self) -> None:
        with mock.patch.object(fell, "counted", lambda pace, alone: (2, 0, 0)):
            got, _, _ = self.asked()
        # One of the four frames has its knee four hundredths high.
        np.testing.assert_allclose(got["off_saved_m"], [0.0, 0.04], atol=1e-12)

    def test_a_walk_in_use_that_the_leg_does_not_reach_through_is_refused(self) -> None:
        for lower in (0.05, None):
            with self.subTest(lower=lower), self.assertRaisesRegex(SystemExit, "does not reach through the walk in use"):
                self.asked(lambda n, lower=lower: (lower, posed((0.0, 0.1, 0.2, 0.3)) if lower else {}))


class Whole(unittest.TestCase):
    def test_the_saved_table_has_the_weights_the_study_gives(self) -> None:
        saved = json.loads(tool.OUT.read_text(encoding="utf-8"))
        self.assertEqual(saved["published"], json.loads(json.dumps(tool.PUBLISHED["models"])))
        self.assertEqual((saved["about"], saved["source"]["weights"]), (tool.ABOUT, tool.PUBLISHED["source"]))
        # The metres and the hundredths of a leg's length they give go together, but for Sue's.
        for who, rows in tool.PUBLISHED["models"].items():
            for metres, hundredths in rows.values() if who != "Sue" else ():
                self.assertLess(abs(metres - 3.05 * hundredths / 100), 0.01, who)

    def test_the_study_is_written_and_found_again(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        where = Path(folder.name)
        film = {"segments": np.array(SMALL), "walks": np.array([tool.IN_USE.name]), f"{tool.IN_USE.name}.world": np.tile(np.eye(4), (3, 4, 1, 1))}
        np.savez(where / "fall.npz", **film)
        mark = clear.marked(film, [tool.IN_USE.name])
        source = {key: f"its {key}" for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}
        tables = {
            "stood": {"own_height": {"drop_m": 0.2}}, "joined": {"both": {"hip_centres_apart": {"carried": 0.36}}}, "found": {"sources": {"leg": {**source, "more": 1}}},
            "fell": {"version": "bones-v24", "one_foot": 0.8, "height_m": 1.5, "source": {"poses_sha256": mark}},
        }  # fmt: skip
        for name, one in tables.items():
            (where / f"{name}.json").write_text(json.dumps(one))
        found = {"walk": {"set": {"weighed": 0.153, "recorded": 0.192}, "knee": {tool.WEIGHED: 0.304}}}
        asked: list[Any] = []

        def rexes(one: tool.Rex, film: Any, jobs: int) -> Any:
            asked.append((one.drop, one.alone, one.height, one.model, one.toes, jobs))
            return {"rests": 0.361234}, {"segments": film["segments"], "own.world": np.zeros(3)}

        args = ["--bird", "bird.zip", "--leg", "leg.zip", "--poses", str(where / "fall.npz"), "--out", str(where / "out" / "under.json"), "--film", str(where / "made" / "under.npz"), "--jobs", "2"]
        said = io.StringIO()
        with (
            mock.patch.multiple(tool.let_out, STOOD=where / "stood.json", JOINED=where / "joined.json", FOUND=where / "found.json"), mock.patch.object(told, "FELL", where / "fell.json"),
            mock.patch.object(tool, "joints", lambda path, told: (str(path), told["more"])), mock.patch.object(tool.bones_hip_walk, "shaped", lambda *job: job),
            mock.patch.object(told, "tyrannosaurus", lambda film: OURS), mock.patch.object(bird, "opened", str),
            mock.patch.multiple(tool, rexes=rexes, birds=lambda one, ours, jobs: copy.deepcopy(found) if (one, ours, jobs) == ("bird.zip", OURS, 2) else {}),
            contextlib.redirect_stdout(said),
        ):  # fmt: skip
            tool.main(args)
            table = json.loads((where / "out" / "under.json").read_text())
            tool.main([*args, "--verify"])
            self.assertIn("set 0.15 hip heights ahead of the hip, where it was 0.19, and its knee is 0.30 thighs off", said.getvalue())
            self.assertIn("agrees with", said.getvalue())
            self.assertEqual(asked, [(0.2, 0.8, 1.5, (("leg.zip", 1), 0.36, True), told.TOES, 2)] * 2)
            self.assertEqual((table["version"], table["tyrannosaurus"], table["bird"]), ("bones-v30", {"rests": 0.3612}, found))
            self.assertEqual(table["source"]["leg"], source)
            self.assertEqual(table["source"]["walk"], {"table": "bones-v24", "walk": tool.IN_USE.name, "poses_sha256": mark})
            self.assertEqual(table["published"]["Sue"]["lightest"], [0.801, 26.6])
            with np.load(where / "made" / "under.npz") as kept:
                self.assertEqual(set(kept.files), {"segments", "own.world"})
            table["bird"]["walk"]["set"]["weighed"] = 0.157
            (where / "out" / "under.json").write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found: .*weighed"):
                tool.main([*args, "--verify"])
            (where / "fell.json").write_text(json.dumps({**tables["fell"], "source": {"poses_sha256": "another"}}))
            with self.assertRaisesRegex(SystemExit, "poses are not the ones"):
                tool.main(args)


if __name__ == "__main__":
    unittest.main()
