"""Tests for walking a jointed model with its weight over the feet that are down, on a made-up pair of legs."""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_balance
import bones_stand
import bones_step
from bones import balance, simm, stand
from bones.made_up import HEAVY
from bones.stand import Held
from bones_step import Moment, Move

MODEL = simm.read_joints(HEAVY)
SIDEWAYS = ("roll", "knee_varus", "hip_abduction", "hip_rotation")
STANCE = bones_stand.stance(MODEL, moved="hips", planted=("floor", "floor_L"), stands_in="floor", fold=("hip_extension", "knee_angle", "ankle_angle"), sideways=SIDEWAYS)
SCALES = bones_balance.scales(MODEL, {"floor": ("sole", "ankle"), "floor_L": ("sole_L", "ankle_L")}, "ankle_angle", "floor", STANCE)
RIGHT, LEFT = "floor", "floor_L"
SIDE_BY_SIDE = {RIGHT: 0.0, LEFT: 0.0}
DROP = 0.2
STEP = 0.3


ON_RIGHT, ON_LEFT, BETWEEN = bones_step.on_foot(SCALES, RIGHT), bones_step.on_foot(SCALES, LEFT), bones_step.between(SCALES)


def stood(over: dict[str, float], feet: dict[str, float] = SIDE_BY_SIDE) -> Moment:
    return bones_step.standing(feet, over)


def falls(values: dict[str, float], feet: dict[str, tuple[float, float, float]]) -> np.ndarray:
    return balance.weighed(MODEL, bones_step.placed(SCALES, values, feet))[1]


class AskingTest(unittest.TestCase):
    """What a walk asks of each frame, with no solver."""

    def test_a_foot_is_a_line_and_the_weight_is_told_to_fall_on_its_middle(self) -> None:
        across = bones_step.lines(SCALES)
        self.assertEqual(across[RIGHT], 0.0)
        self.assertAlmostEqual(across[LEFT], -0.16)
        self.assertEqual((ON_RIGHT, ON_LEFT, BETWEEN), ({RIGHT: 1.0, LEFT: 0.0}, {RIGHT: 0.0, LEFT: 1.0}, {RIGHT: 0.5, LEFT: 0.5}))
        apart = Moment({RIGHT: (0.0, 0.0, 0.0), LEFT: (0.6, 0.0, 0.0)}, (RIGHT, LEFT), ON_LEFT)
        rest = bones_step.placed(SCALES, {}, apart.feet)
        np.testing.assert_allclose(bones_step.told(SCALES, rest, ON_RIGHT), (SCALES.middle, 0.0), atol=1e-12)
        np.testing.assert_allclose(bones_step.told(SCALES, rest, BETWEEN), (SCALES.middle, -0.08), atol=1e-12)
        # With no foot swivelled the guess that needs no pose is the place itself.
        np.testing.assert_allclose(bones_step.about(SCALES, apart), (0.6 + SCALES.middle, -0.16), atol=1e-12)
        np.testing.assert_allclose(bones_step.about(SCALES, Moment(apart.feet, apart.down, BETWEEN)), (0.3 + SCALES.middle, -0.08), atol=1e-12)

    def test_the_weight_is_told_to_fall_on_a_foot_where_that_foot_lies_in_the_pose(self) -> None:
        # Turned on the ground, the foot's line goes to a side and its middle with it.
        rolled = bones_step.placed(SCALES, {"roll": 30.0}, {RIGHT: (0.5, 0.0, 0.0), LEFT: (0.0, 0.0, 0.0)})
        forward, aside = bones_step.told(SCALES, rolled, ON_RIGHT)
        ends = balance.touching(MODEL, rolled, SCALES.rest, SCALES.toes[RIGHT])
        np.testing.assert_allclose((forward, aside), ends.mean(axis=0)[[0, 2]], atol=1e-12)
        self.assertGreater(abs(aside), 0.01)
        self.assertAlmostEqual(ends[0][0], 0.5)
        both = bones_step.told(SCALES, rolled, BETWEEN)
        left = bones_step.told(SCALES, rolled, ON_LEFT)
        np.testing.assert_allclose(both, 0.5 * (np.array([forward, aside]) + np.array(left)), atol=1e-12)

    def test_a_place_is_shifted_without_being_turned(self) -> None:
        at = STANCE.rest
        moved = bones_step.shifted(at, (0.5, 0.1, -0.2))
        np.testing.assert_array_equal(moved[:3, :3], at[:3, :3])
        np.testing.assert_allclose(moved[:3, 3] - at[:3, 3], [0.5, 0.1, -0.2], atol=1e-15)
        self.assertEqual(at[0, 3], STANCE.rest[0, 3])

    def test_the_model_is_read_from_the_foot_it_stands_in_wherever_that_foot_is(self) -> None:
        values = {"knee_angle": 20.0, "ankle_angle": -10.0}
        feet = {RIGHT: (0.4, 0.05, 0.0), LEFT: (9.0, 9.0, 9.0)}
        there, here = bones_step.placed(SCALES, values, feet), simm.placed(MODEL, values, RIGHT)
        for name, at in here.items():
            np.testing.assert_allclose(there[name][:3, 3] - at[:3, 3], [0.4, 0.05, 0.0], atol=1e-12)
            np.testing.assert_array_equal(there[name][:3, :3], at[:3, :3])

    def test_a_move_is_asked_frame_by_frame_and_eased_at_both_ends(self) -> None:
        first = stood(ON_RIGHT)
        moves = [Move("carry", 1.0, {RIGHT: 0.0, LEFT: 0.6}, ON_RIGHT, LEFT), Move("shift", 1.0, {RIGHT: 0.0, LEFT: 0.6}, ON_LEFT)]
        asked = bones_step.moments(first, moves, [4, 2], clear=0.1)
        self.assertEqual([which for which, _ in asked], [-1, 0, 0, 0, 0, 1, 1])
        self.assertIs(asked[0][1], first)
        carried = [moment for _, moment in asked[1:5]]
        # The carried foot is off the ground until the last frame of its move, when it is down where the move ends.
        self.assertEqual([moment.down for moment in carried], [(RIGHT,)] * 3 + [(RIGHT, LEFT)])
        shares = [bones_stand.eased(k / 4) for k in range(1, 5)]
        for moment, share in zip(carried, shares, strict=True):
            self.assertAlmostEqual(moment.feet[LEFT][0], 0.6 * share)
            self.assertEqual(moment.feet[RIGHT], (0.0, 0.0, 0.0))
            self.assertEqual(moment.over, ON_RIGHT)
        self.assertAlmostEqual(carried[1].feet[LEFT][1], 0.1)
        self.assertAlmostEqual(carried[0].feet[LEFT][1], 0.1 * math.sin(math.pi * shares[0]))
        self.assertEqual(carried[3].feet[LEFT], (0.6, 0.0, 0.0))
        # The shift moves the weight and no foot.
        half, whole = asked[5][1], asked[6][1]
        self.assertEqual((half.feet, half.down), ({RIGHT: (0.0, 0.0, 0.0), LEFT: (0.6, 0.0, 0.0)}, (RIGHT, LEFT)))
        self.assertEqual((half.over, whole.over), (BETWEEN, ON_LEFT))

    def test_a_move_for_each_count_or_none(self) -> None:
        with self.assertRaises(ValueError):
            bones_step.moments(stood(ON_RIGHT), [Move("shift", 1.0, SIDE_BY_SIDE, BETWEEN)], [2, 2])

    def test_a_foot_the_weight_is_on_cannot_be_lifted(self) -> None:
        for begun, ended in ((BETWEEN, ON_RIGHT), (ON_RIGHT, BETWEEN), (ON_LEFT, ON_LEFT)):
            with self.subTest(begun=begun, ended=ended), self.assertRaisesRegex(ValueError, "carry: a foot the weight is told to fall on cannot be lifted"):
                bones_step.moments(stood(begun), [Move("carry", 1.0, {RIGHT: 0.0, LEFT: 0.6}, ended, LEFT)], [2])

    def test_a_stride_brings_the_weight_over_a_foot_before_the_other_is_lifted(self) -> None:
        first, moves = bones_step.stride(SCALES, 0.5)
        self.assertEqual((first.feet, first.down), ({RIGHT: (0.0, 0.0, 0.0), LEFT: (0.5, 0.0, 0.0)}, (RIGHT, LEFT)))
        # It begins with the weight over the rear foot, and its first move takes it to the front one.
        self.assertEqual((first.over, moves[0].over), (ON_RIGHT, ON_LEFT))
        self.assertEqual([move.lifts for move in moves], [None, RIGHT, None, LEFT])
        feet, over = {foot: at[0] for foot, at in first.feet.items()}, first.over
        for move in moves:
            if move.lifts is None:
                # A shift moves no foot.
                self.assertEqual(move.feet, feet)
            else:
                other = LEFT if move.lifts == RIGHT else RIGHT
                # The weight is already on the other foot, stays there, and the lifted foot goes two steps to one step in front.
                self.assertEqual(over, bones_step.on_foot(SCALES, other))
                self.assertEqual(move.over, over)
                self.assertAlmostEqual(move.feet[move.lifts] - feet[move.lifts], 1.0)
                self.assertAlmostEqual(move.feet[move.lifts] - feet[other], 0.5)
                self.assertEqual(move.feet[other], feet[other])
            feet, over = dict(move.feet), move.over
        self.assertEqual(feet, {RIGHT: 1.0, LEFT: 1.5})

    def test_a_walk_starts_and_ends_standing_with_the_feet_side_by_side(self) -> None:
        first, moves = bones_step.walk(SCALES, 0.5)
        self.assertEqual(first.feet, {RIGHT: (0.0, 0.0, 0.0), LEFT: (0.0, 0.0, 0.0)})
        self.assertEqual(first.over, BETWEEN)
        self.assertEqual([move.lifts for move in moves], [None, LEFT, None, RIGHT, None, LEFT, None, RIGHT, None])
        self.assertEqual([move.seconds for move in moves if move.lifts], [bones_step.HALF, bones_step.WHOLE, bones_step.WHOLE, bones_step.HALF])
        self.assertEqual(moves[-1].feet, {RIGHT: 1.5, LEFT: 1.5})
        self.assertEqual(moves[-1].over, BETWEEN)
        # Where each foot is when each move ends: a half step, two whole steps and a half step.
        self.assertEqual([(move.feet[RIGHT], move.feet[LEFT]) for move in moves], [(0.0, 0.0), (0.0, 0.5), (0.0, 0.5), (1.0, 0.5), (1.0, 0.5), (1.0, 1.5), (1.0, 1.5), (1.5, 1.5), (1.5, 1.5)])
        self.assertEqual([move.over for move in moves if not move.lifts], [ON_RIGHT, ON_LEFT, ON_RIGHT, ON_LEFT, BETWEEN])
        # The stride in the middle of it is the stride the longest step is tried with.
        self.assertEqual(moves[2:6], bones_step.stride(SCALES, 0.5)[1])
        for move in moves:
            if move.lifts:
                self.assertEqual(move.over, bones_step.on_foot(SCALES, LEFT if move.lifts == RIGHT else RIGHT))


class SettledTest(unittest.TestCase):
    """The pelvis put where the weight then falls where it is told."""

    def test_the_weight_falls_where_it_is_told_with_the_pelvis_level_at_its_height(self) -> None:
        for over in (BETWEEN, ON_RIGHT, ON_LEFT):
            with self.subTest(over=over):
                found = bones_step.settled(SCALES, stood(over), DROP, (0.0, -DROP, 0.0), None)
                assert found is not None
                by, pose = found
                self.assertTrue(pose.held)
                self.assertEqual(by[1], -DROP)
                world = simm.placed(MODEL, pose.values, RIGHT)
                weight, want = balance.weighed(MODEL, world)[1], bones_step.told(SCALES, world, over)
                self.assertAlmostEqual(weight[0], want[0], delta=bones_step.TIGHT)
                self.assertAlmostEqual(weight[2], want[1], delta=bones_step.TIGHT)
                # The pelvis is where it was put and has not turned, and the other foot is where it is planted.
                self.assertLess(stand.apart(world["hips"], stand.moved(STANCE.rest, by, 0.0, 0.0, 0.0, STANCE.pivot)), 1e-6)
                self.assertLess(stand.apart(world[LEFT], STANCE.plants[LEFT]), 1e-6)

    def test_the_pelvis_goes_to_the_side_of_the_foot_the_weight_is_put_over(self) -> None:
        over_right = bones_step.settled(SCALES, stood(ON_RIGHT), DROP, (0.0, -DROP, 0.0), None)
        over_left = bones_step.settled(SCALES, stood(ON_LEFT), DROP, (0.0, -DROP, 0.0), None)
        between = bones_step.settled(SCALES, stood(BETWEEN), DROP, (0.0, -DROP, 0.0), None)
        assert over_right is not None and over_left is not None and between is not None
        # The feet's lines are 0.16 apart at rest, and the pelvis goes about as far from one to the other.
        self.assertGreater(over_right[0][2] - over_left[0][2], 0.1)
        self.assertLess(over_right[0][2] - over_left[0][2], 0.2)
        self.assertLess(over_left[0][2], between[0][2])
        self.assertLess(between[0][2], over_right[0][2])

    def test_a_guess_far_from_the_place_ends_at_the_same_place(self) -> None:
        moment = stood(ON_RIGHT)
        near = bones_step.settled(SCALES, moment, DROP, (0.0, -DROP, 0.0), None)
        far = bones_step.settled(SCALES, moment, DROP, (0.15, -DROP, -0.1), None)
        assert near is not None and far is not None
        np.testing.assert_allclose(near[0], far[0], atol=1e-5)

    def test_the_pelvis_is_moved_until_the_weight_is_right_forward_and_to_the_side(self) -> None:
        moment = stood(ON_RIGHT)
        near = bones_step.settled(SCALES, moment, DROP, (0.0, -DROP, 0.0), None)
        assert near is not None
        # Begun a tenth of a metre off one way only, the weight is at first as near as asked the other way and far off this one.
        # It is not left there: the pelvis is moved until both are as near as asked.
        near_enough = 5e-3
        for off in ((0.1, 0.0), (0.0, 0.1)):
            guess = (near[0][0] + off[0], -DROP, near[0][2] + off[1])
            found = bones_step.settled(SCALES, moment, DROP, guess, near[1].values, tight=near_enough)
            assert found is not None
            there = bones_step.judged(SCALES, found[1].values, moment)
            np.testing.assert_allclose([there["weight"][0], there["weight"][2]], there["over"], atol=near_enough)
            np.testing.assert_allclose(found[0], near[0], atol=2e-2)
            self.assertGreater(float(np.abs(np.subtract(found[0], guess)).max()), 0.05)

    def test_a_foot_out_of_reach_is_no_pose(self) -> None:
        self.assertIsNone(bones_step.settled(SCALES, stood(BETWEEN, {RIGHT: 0.0, LEFT: 4.0}), DROP, (2.0, -DROP, 0.0), None))

    def test_a_pelvis_moved_too_few_times_is_no_pose(self) -> None:
        moment = stood(ON_RIGHT)
        with mock.patch.object(bones_step, "TURNS", 1):
            self.assertIsNone(bones_step.settled(SCALES, moment, DROP, (0.0, -DROP, 0.0), None))
        # Asked for no more nearly than it already is, the first weighing is enough.
        with mock.patch.object(bones_step, "TURNS", 1):
            self.assertIsNotNone(bones_step.settled(SCALES, moment, DROP, (0.0, -DROP, 0.0), None, tight=10.0))

    def test_a_pose_is_judged_against_the_outline_of_the_feet_that_are_down(self) -> None:
        found = bones_step.settled(SCALES, stood(BETWEEN), DROP, (0.0, -DROP, 0.0), None)
        assert found is not None
        both = bones_step.judged(SCALES, found[1].values, stood(BETWEEN))
        self.assertEqual(len(both["outline"]), 4)
        np.testing.assert_allclose(both["over"], [both["weight"][0], both["weight"][2]], atol=1e-6)
        # Midway between two lines 0.16 apart, give or take what the feet have turned.
        self.assertGreater(both["inside_m"], 0.07)
        self.assertLess(both["inside_m"], 0.09)
        self.assertNotIn("along_m", both)
        # On one foot the outline is that foot's line, which has no inside.
        on_right = Moment({RIGHT: (0.0, 0.0, 0.0), LEFT: (0.0, 0.1, 0.0)}, (RIGHT,), ON_RIGHT)
        one = bones_step.judged(SCALES, found[1].values, on_right)
        self.assertEqual(len(one["outline"]), 2)
        self.assertAlmostEqual(float(np.linalg.norm(np.subtract(one["outline"][1], one["outline"][0]))), 0.4, places=3)
        self.assertLess(one["inside_m"], -0.07)
        self.assertAlmostEqual(one["along_m"], 0.2, delta=0.01)
        self.assertEqual(one["weight"], both["weight"])
        # Put on that foot, the weight is on its line and at its middle.
        alone = bones_step.settled(SCALES, on_right, DROP, (0.0, -DROP, 0.0), None)
        assert alone is not None
        there = bones_step.judged(SCALES, alone[1].values, on_right)
        self.assertAlmostEqual(there["inside_m"], 0.0, delta=1e-6)
        self.assertAlmostEqual(there["along_m"], 0.2, delta=1e-4)

    def test_a_pose_is_judged_against_where_its_weight_was_told_to_fall(self) -> None:
        # At rest the weight is not over the right foot, and the pose says where it was told to fall all the same.
        moment = stood(ON_RIGHT)
        rest = bones_step.judged(SCALES, {}, moment)
        np.testing.assert_allclose(rest["over"], bones_step.told(SCALES, bones_step.placed(SCALES, {}, moment.feet), ON_RIGHT), atol=1e-12)
        np.testing.assert_allclose(rest["over"], np.mean(rest["lines"][RIGHT][:2], axis=0), atol=1e-12)
        self.assertGreater(abs(rest["weight"][2] - rest["over"][1]), 0.03)

    def test_on_one_foot_the_weight_is_measured_from_the_nearer_end_of_its_line(self) -> None:
        # With the feet a step apart and the weight over one, it lies past the nearer end of the other's line: its front end, or its back end.
        apart = {RIGHT: 0.0, LEFT: STEP}
        for over, alone in ((ON_LEFT, RIGHT), (ON_RIGHT, LEFT)):
            moment = stood(over, apart)
            found = bones_step.settled(SCALES, moment, DROP, (0.0, -DROP, 0.0), None)
            assert found is not None
            one = bones_step.judged(SCALES, found[1].values, Moment(moment.feet, (alone,), over))
            line = np.array(one["lines"][alone])
            fore = float(np.array([one["weight"][0], one["weight"][2]]) @ (line[0] - line[-1])) / float(np.linalg.norm(line[0] - line[-1]))
            ends = sorted(float(point @ (line[0] - line[-1])) / float(np.linalg.norm(line[0] - line[-1])) for point in line)
            with self.subTest(alone=alone):
                self.assertAlmostEqual(one["along_m"], min(fore - ends[0], ends[-1] - fore), places=9)
                self.assertAlmostEqual(one["along_m"], 0.5 * 0.4 - STEP, delta=0.01)


class WalkedTest(unittest.TestCase):
    """Poses for a whole walk, each begun from the last."""

    frames: list[dict[str, object]]
    solved: list[dict[str, object]]
    moves: list[Move]
    counts: list[int]

    @classmethod
    def setUpClass(cls) -> None:
        first, cls.moves = bones_step.walk(SCALES, STEP)
        cls.counts = [3] * len(cls.moves)
        solved, lost = bones_step.walked(SCALES, bones_step.moments(first, cls.moves, cls.counts), DROP)
        assert lost is None
        cls.solved = solved
        cls.frames = [bones_step.frame(SCALES, one, cls.moves[one["move"]].says if one["move"] >= 0 else "standing") for one in solved]

    def test_every_frame_keeps_its_weight_over_the_feet_that_are_down(self) -> None:
        self.assertEqual(len(self.frames), 1 + sum(self.counts))
        seen = set()
        for one in self.frames:
            down = one["down"]
            assert isinstance(down, list)
            seen.add(len(down))
            weight, over = one["weight"], one["over"]
            assert isinstance(weight, list) and isinstance(over, list)
            self.assertAlmostEqual(weight[0], over[0], delta=1e-6)
            self.assertAlmostEqual(weight[2], over[1], delta=1e-6)
            inside = one["inside_m"]
            assert isinstance(inside, float)
            self.assertGreaterEqual(inside, -1e-6)
            if len(down) == 1:
                self.assertLessEqual(inside, 0.0)
                self.assertAlmostEqual(one["along_m"], 0.2, delta=1e-3)  # type: ignore[misc]
                self.assertEqual(one["shares"][down[0]], 1.0)  # type: ignore[index]
        self.assertEqual(seen, {1, 2})

    def test_every_frame_read_from_the_ground_has_its_pelvis_and_feet_where_asked(self) -> None:
        read = bones_step.read_back(SCALES, self.frames)
        self.assertEqual((read["read_from"], read["poses"]), (RIGHT, len(self.frames)))
        self.assertLess(read["worst_pelvis_m"], 1e-6)
        self.assertLess(read["worst_planted_m"], 1e-6)
        # A foot said elsewhere than it is does not pass.
        amiss = [{**one, "feet": {**one["feet"], LEFT: [one["feet"][LEFT][0] + 0.01, *one["feet"][LEFT][1:]]}} for one in self.frames]  # type: ignore[dict-item,index]
        self.assertAlmostEqual(bones_step.read_back(SCALES, amiss)["worst_planted_m"], 0.01, places=5)
        # Nor does a pelvis said elsewhere than it is.
        amiss = [{**one, "by": [one["by"][0], one["by"][1] + 0.01, one["by"][2]]} for one in self.frames]  # type: ignore[index]
        read = bones_step.read_back(SCALES, amiss)
        self.assertAlmostEqual(read["worst_pelvis_m"], 0.01, places=5)
        self.assertLess(read["worst_planted_m"], 1e-6)

    def test_a_written_frame_is_rounded_as_saved_and_says_what_it_is(self) -> None:
        last = self.frames[-1]
        self.assertEqual((last["says"], last["turn"], last["down"]), ("weight between the feet", [0.0, 0.0, 0.0], [RIGHT, LEFT]))
        for foot in (RIGHT, LEFT):
            np.testing.assert_allclose(last["feet"][foot], [3 * STEP, 0.0, 0.0], atol=1e-9)  # type: ignore[index]
        self.assertEqual(last["shares"], BETWEEN)
        self.assertEqual(self.frames[0]["says"], "standing")
        values = last["values"]
        assert isinstance(values, dict)
        self.assertEqual(set(values), set(MODEL.coordinates))
        self.assertTrue(all(value == round(value, 6) for value in values.values()))
        # Three steps on, the pair stands as it began: the same pose, three steps forward.
        first = self.frames[0]
        self.assertAlmostEqual(last["by"][0] - first["by"][0], 3 * STEP, places=5)  # type: ignore[index]
        self.assertAlmostEqual(last["by"][2], first["by"][2], places=5)  # type: ignore[index]
        for name, value in values.items():
            self.assertAlmostEqual(value, first["values"][name], delta=0.01)  # type: ignore[index]
        # A frame says whether the solver's choosing step ended at its pose.
        one = self.solved[3]
        for ended in (True, False):
            pose = dataclasses.replace(one["pose"], least=ended)  # type: ignore[type-var]
            self.assertIs(bones_step.frame(SCALES, {**one, "pose": pose}, "a move")["chosen"], ended)

    def test_the_moves_are_summed_from_their_frames(self) -> None:
        rows = bones_step.summed(self.frames, self.moves, self.counts)
        self.assertEqual([row["says"] for row in rows], [move.says for move in self.moves])
        self.assertEqual([row["frames"] for row in rows], self.counts)
        self.assertAlmostEqual(sum(row["pelvis_forward_m"] for row in rows), self.frames[-1]["by"][0] - self.frames[0]["by"][0])  # type: ignore[index]
        self.assertAlmostEqual(sum(row["pelvis_right_m"] for row in rows), 0.0, places=5)
        # With a leg carried forward and the weight kept still, the pelvis goes back.
        for row in rows:
            if row["lifts"]:
                self.assertLess(row["pelvis_forward_m"], 0.0)
            else:
                self.assertGreaterEqual(row["least_inside_m"], -1e-6)
        # The least a move's weight is inside is the least of its own frames: none of the frame before it, all of its own.
        at = 1
        for row, count in zip(rows, self.counts, strict=True):
            mine = [one["inside_m"] for one in self.frames[at : at + count]]
            self.assertEqual(row["least_inside_m"], min(mine))  # type: ignore[type-var]
            at += count
        self.assertTrue(any(row["least_inside_m"] < max(one["inside_m"] for one in self.frames[1:4]) for row in rows[:1]))  # type: ignore[type-var,operator]

    def test_what_each_coordinate_uses_is_counted_against_its_range(self) -> None:
        use = bones_step.used(MODEL, self.frames)
        self.assertEqual(set(use), set(MODEL.coordinates))
        for name, one in use.items():
            told = MODEL.coordinates[name]
            values = [frame["values"][name] for frame in self.frames]  # type: ignore[index]
            self.assertEqual(one["range"], [told.low, told.high])
            self.assertEqual(one["used"], [min(values), max(values)])
            self.assertGreaterEqual(one["used"][0], told.low)
            self.assertLessEqual(one["used"][1], told.high)
            self.assertEqual(one["at_an_end"], sum(value in (told.low, told.high) for value in values))
        # At an end of its range in two frames of three is counted as two.
        knee = MODEL.coordinates["knee_angle"]
        middle = 0.5 * (knee.low + knee.high)
        three = [{"values": {**dict.fromkeys(MODEL.coordinates, 0.0), "knee_angle": value}} for value in (knee.low, middle, knee.high)]
        self.assertEqual(bones_step.used(MODEL, three)["knee_angle"], {"range": [knee.low, knee.high], "used": [knee.low, knee.high], "at_an_end": 2})

    def test_how_far_a_foots_line_is_turned_is_measured_from_where_it_rests(self) -> None:
        rests = np.array([[0.0, 0.0], [-0.4, 0.0]])
        self.assertEqual(bones_step.turn(rests, rests), 0.0)
        # Its front to the right is its back end to the left.
        lies = np.array([[0.0, 0.0], [-0.4 * math.cos(math.radians(10.0)), -0.4 * math.sin(math.radians(10.0))]])
        self.assertAlmostEqual(bones_step.turn(rests, lies), 10.0)
        self.assertAlmostEqual(bones_step.turn(lies, rests), -10.0)
        # Moved without being turned, it is turned no more.
        self.assertAlmostEqual(bones_step.turn(rests, lies + np.array([3.0, -1.0])), 10.0)

    def test_each_foot_is_counted_while_it_is_down(self) -> None:
        trod = bones_step.trodden(SCALES, self.frames)
        self.assertEqual(set(trod), {RIGHT, LEFT})
        for foot in (RIGHT, LEFT):
            down = [one for one in self.frames if foot in one["down"]]  # type: ignore[operator]
            self.assertLess(len(down), len(self.frames))
            # The made-up feet are named by two joints, and those are always down.
            self.assertEqual((trod[foot]["frames_down"], trod[foot]["all_joints_down"]), (len(down), len(down)))
            self.assertLessEqual(trod[foot]["turns_deg"][0], trod[foot]["turns_deg"][1])
        # A foot whose third joint has risen is down and not all down, and a foot in the air is not counted.
        three = bones_balance.scales(MODEL, {RIGHT: ("sole", "ankle", "knee"), LEFT: ("sole_L", "ankle_L", "knee_L")}, "ankle_angle", "floor", STANCE)
        flat, lifted = [[0.0, 0.0], [-0.4, 0.0], [-0.5, 0.0]], [[0.0, 0.0], [-0.4, 0.0]]
        other = [[0.0, -0.16], [-0.4, -0.16]]
        made = [{"down": [RIGHT], "lines": {RIGHT: flat, LEFT: other}}, {"down": [RIGHT, LEFT], "lines": {RIGHT: lifted, LEFT: other}}]
        counted = bones_step.trodden(three, made)
        self.assertEqual((counted[RIGHT]["frames_down"], counted[RIGHT]["all_joints_down"]), (2, 1))
        self.assertEqual((counted[LEFT]["frames_down"], counted[LEFT]["all_joints_down"]), (1, 0))
        np.testing.assert_allclose(counted[RIGHT]["turns_deg"], [0.0, 0.0], atol=1e-9)
        # The least and the most a foot's line is turned while it is down.
        swung = [[0.0, 0.0], [-0.4 * math.cos(math.radians(10.0)), -0.4 * math.sin(math.radians(10.0))]]
        back = [[0.0, 0.0], [-0.4 * math.cos(math.radians(5.0)), 0.4 * math.sin(math.radians(5.0))]]
        turned = [{"down": [RIGHT, LEFT], "lines": {RIGHT: lines, LEFT: other}} for lines in (flat, swung, back)]
        np.testing.assert_allclose(bones_step.trodden(three, turned)[RIGHT]["turns_deg"], [-5.0, 10.0], atol=1e-9)

    def test_a_walk_too_long_for_the_legs_stops_at_the_move_that_loses_a_foot(self) -> None:
        first, moves = bones_step.walk(SCALES, 2.0)
        solved, lost = bones_step.walked(SCALES, bones_step.moments(first, moves, [3] * len(moves)), DROP, bones_step.LOOSE)
        self.assertEqual(lost, 1)
        self.assertEqual(moves[1].lifts, LEFT)
        self.assertGreaterEqual(len(solved), 4)
        # Asked to begin where it cannot stand, it is lost before any move.
        first, moves = bones_step.stride(SCALES, 2.0)
        self.assertEqual(bones_step.walked(SCALES, bones_step.moments(first, moves, [2] * len(moves)), DROP, bones_step.LOOSE), ([], -1))


class LongestTest(unittest.TestCase):
    def test_the_longest_step_is_one_that_is_found_and_a_longer_one_is_not(self) -> None:
        found = bones_step.longest(SCALES, DROP, samples=3, stride_m=0.3, fine=0.05, far=3.0)
        self.assertEqual((found["drop_m"], found["tried"], found["fine_m"], found["stopped_by_the_search"]), (DROP, 3, 0.05, False))
        self.assertGreater(found["step_m"], 0.3)
        self.assertLess(found["step_m"], 1.2)
        for length, taken in ((found["step_m"], True), (found["step_m"] + 0.05, False)):
            first, moves = bones_step.stride(SCALES, length)
            _, lost = bones_step.walked(SCALES, bones_step.moments(first, moves, [3] * len(moves)), DROP, bones_step.LOOSE)
            self.assertEqual(lost is None, taken)
        self.assertIn(found["gave_out"], ["standing with the feet a step apart", *(move.says for move in bones_step.stride(SCALES, 1.0)[1])])

    def test_what_gave_out_is_the_move_that_lost_a_foot_or_the_standing_before_any(self) -> None:
        pose = Held({}, 0.0, True, True, 0.0, ())
        for lost, says in ((-1, "standing with the feet a step apart"), (0, "weight onto the left foot"), (3, "left foot through, a whole step")):
            asked_for: list[int] = []

            def taken(w: object, asked: list[tuple[int, Moment]], drop: float, tight: float, lost: int = lost, asked_for: list[int] = asked_for) -> tuple[list[dict[str, object]], int | None]:
                asked_for.append(len(asked))
                self.assertEqual((drop, tight), (DROP, bones_step.LOOSE))
                # A stride is found up to a step of 0.4 and no longer.
                return ([{"pose": pose}], None) if asked[0][1].feet[LEFT][0] <= 0.4 else ([{"pose": pose}] * (lost + 1), lost)

            with self.subTest(lost=lost), mock.patch.object(bones_step, "walked", side_effect=taken):
                found = bones_step.longest(SCALES, DROP, samples=5, stride_m=0.25, fine=0.05, far=3.0)
                self.assertEqual((found["gave_out"], found["stopped_by_the_search"]), (says, False))
                self.assertAlmostEqual(found["step_m"], 0.4, delta=0.05)
                self.assertLessEqual(found["step_m"], 0.4)
                # Every length is tried through as many poses of each of the stride's four moves as asked, and the standing before them.
                self.assertEqual(set(asked_for), {1 + 5 * 4})

    def test_a_search_that_never_loses_a_foot_says_it_was_stopped(self) -> None:
        found = bones_step.longest(SCALES, DROP, samples=2, stride_m=0.2, fine=0.1, far=0.2)
        self.assertEqual((found["step_m"], found["stopped_by_the_search"], found["gave_out"]), (0.2, True, None))


SOURCE = {"what": "a made-up pair", "doi": "none", "paper": "none", "file": "none.zip", "bytes": 1, "sha256": "aa", "licence": "none"}
STOOD = {
    "source": {"sha256": "aa"},
    "stance": {"moved": "hips"},
    "solver": {"reach": "one way", "choose": "another"},
    "own_height": {"drop_m": DROP, "hip_height_m": 1.75},
}
WEIGHED = {"source": {"sha256": "aa"}, "at_rest": {"weight": [float(part) for part in balance.weighed(MODEL, SCALES.rest)[1]]}}
# A study small enough to run as a test: one more height, two frames a second and a coarse search for the longest step.
SMALL = {"DROPS": (0.3,), "FPS": 2, "SAMPLES": 2, "DENSE": 3, "STRIDE": 0.3, "FINE": 0.1, "FAR": 1.5}


def small(**more: object) -> mock._patch[object]:
    return mock.patch.multiple(bones_step, **{**SMALL, **more})


@functools.cache
def studied() -> tuple[dict[str, object], list[dict[str, object]]]:
    """The small study, made once."""
    with mock.patch.object(bones_balance, "scales", return_value=SCALES), small():
        return bones_step.study(MODEL, STOOD, WEIGHED)


class StudyTest(unittest.TestCase):
    """The whole study, on the made-up pair."""

    table: dict[str, object]
    frames: list[dict[str, object]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table, cls.frames = studied()

    def test_the_pelvis_goes_farther_to_the_side_of_the_foot_farther_from_the_weight(self) -> None:
        shift = self.table["shift"]
        assert isinstance(shift, dict)
        across = bones_step.lines(SCALES)
        self.assertEqual(shift["drop_m"], DROP)
        for foot in (RIGHT, LEFT):
            self.assertAlmostEqual(shift["needs_m"][foot], across[foot] - WEIGHED["at_rest"]["weight"][2])  # type: ignore[index]
        self.assertGreater(shift[RIGHT]["pelvis_right_m"], shift["midway"]["pelvis_right_m"] + 0.01)
        self.assertGreater(shift["midway"]["pelvis_right_m"], shift[LEFT]["pelvis_right_m"] + 0.01)
        # Each is the place a pose was found at, with the weight where it was told.
        for label, over in (("midway", BETWEEN), (RIGHT, ON_RIGHT), (LEFT, ON_LEFT)):
            found = bones_step.settled(SCALES, stood(over), DROP, (0.0, -DROP, 0.0), None)
            assert found is not None
            self.assertAlmostEqual(shift[label]["pelvis_right_m"], found[0][2], places=6)
            self.assertAlmostEqual(shift[label]["pelvis_forward_m"], found[0][0], places=6)

    def test_the_longest_step_is_found_at_each_height_and_again_through_more_poses_at_its_own(self) -> None:
        longest = self.table["longest"]
        assert isinstance(longest, dict)
        self.assertEqual(list(longest), ["0.2", "0.3"])
        for key, one in longest.items():
            self.assertEqual((one["drop_m"], one["tried"], one["fine_m"]), (float(key), 2, 0.1))
            self.assertGreater(one["step_m"], 0.0)
        self.assertEqual(longest["0.2"]["dense"], {"tried": 3, "found": True})
        self.assertNotIn("dense", longest["0.3"])

    def test_the_walk_takes_a_share_of_the_longest_step_and_ends_three_steps_on(self) -> None:
        walk, film, longest = self.table["walk"], self.table["film"], self.table["longest"]
        assert isinstance(walk, dict) and isinstance(film, dict) and isinstance(longest, dict)
        self.assertEqual((walk["share"], walk["of_m"]), (bones_step.SHARE, longest["0.2"]["step_m"]))
        self.assertEqual(walk["step_m"], round(bones_step.SHARE * walk["of_m"], 2))
        self.assertAlmostEqual(walk["travelled_m"], 3 * walk["step_m"])
        counts = [round(seconds * 2) for seconds in (bones_step.SHIFT, bones_step.HALF, bones_step.SHIFT, bones_step.WHOLE, bones_step.SHIFT, bones_step.WHOLE, bones_step.SHIFT, bones_step.HALF, bones_step.SHIFT)]
        self.assertEqual([move["frames"] for move in walk["moves"]], counts)
        self.assertEqual([move["lifts"] for move in walk["moves"]], [None, LEFT, None, RIGHT, None, LEFT, None, RIGHT, None])
        self.assertEqual((film["fps"], film["frames"], len(self.frames)), (2, 1 + sum(counts), 1 + sum(counts)))
        self.assertEqual(film["both_down"] + film["one_down"], film["frames"])
        self.assertEqual(film["one_down"], sum(len(one["down"]) == 1 for one in self.frames))  # type: ignore[arg-type]
        self.assertAlmostEqual(sum(move["pelvis_forward_m"] for move in walk["moves"]), walk["travelled_m"], places=5)
        self.assertAlmostEqual(self.frames[-1]["feet"][RIGHT][0], walk["travelled_m"])  # type: ignore[index]

    def test_every_frame_has_its_weight_where_it_is_told_and_over_what_is_down(self) -> None:
        film = self.table["film"]
        assert isinstance(film, dict)
        self.assertLess(film["off_target_m"], bones_step.ON)
        self.assertLess(film["off_line_m"], bones_step.ON)
        self.assertGreater(film["least_inside_m"], -bones_step.ON)
        self.assertGreater(film["least_along_m"], 0.1)
        self.assertEqual(film["chosen"], film["frames"])
        self.assertEqual(film["pelvis_right_m"], [min(one["by"][2] for one in self.frames), max(one["by"][2] for one in self.frames)])  # type: ignore[index]
        self.assertEqual(film["off_line_m"], max(-one["inside_m"] for one in self.frames if len(one["down"]) == 1))  # type: ignore[operator,arg-type]
        self.assertEqual(film["least_inside_m"], min(one["inside_m"] for one in self.frames if len(one["down"]) == 2))  # type: ignore[type-var,arg-type]
        alongs = [one["along_m"] for one in self.frames if len(one["down"]) == 1]  # type: ignore[arg-type]
        self.assertEqual(film["least_along_m"], min(alongs))  # type: ignore[type-var]
        self.assertLess(min(alongs), max(alongs))  # type: ignore[type-var]
        offs = [max(abs(one["weight"][0] - one["over"][0]), abs(one["weight"][2] - one["over"][1])) for one in self.frames]  # type: ignore[index]
        self.assertEqual(film["off_target_m"], max(offs))
        self.assertGreater(film["off_target_m"], 0.0)

    def test_the_table_says_what_the_joints_and_the_feet_do_and_that_every_pose_was_read_back(self) -> None:
        table = self.table
        self.assertEqual(table["joints"], bones_step.used(MODEL, self.frames))
        self.assertEqual(table["feet_down"], bones_step.trodden(SCALES, self.frames))
        reader = table["reader"]
        assert isinstance(reader, dict)
        self.assertEqual((reader["read_from"], reader["poses"]), (RIGHT, len(self.frames)))
        self.assertLess(max(reader["worst_pelvis_m"], reader["worst_planted_m"]), stand.HELD)
        self.assertEqual((table["stance"], table["height"]), (STOOD["stance"], {"drop_m": DROP, "hip_height_m": 1.75, "clear_m": bones_step.CLEAR}))
        self.assertEqual(table["weight"], {"total_kg": SCALES.total, "at_rest": WEIGHED["at_rest"]["weight"]})  # type: ignore[index]
        feet = table["feet"]
        assert isinstance(feet, dict)
        self.assertEqual((feet["pes_m"], feet["middle_m"], feet["lines_z"]), (list(SCALES.pes), SCALES.middle, bones_step.lines(SCALES)))

    def test_the_table_counts_what_was_not_found_and_what_was_not_chosen(self) -> None:
        real_walked, real_frame = bones_step.walked, bones_step.frame
        asked_for: list[int] = []

        def walked(w: bones_balance.Scales, asked: list[tuple[int, Moment]], drop: float, tight: float = bones_step.TIGHT) -> tuple[list[dict[str, object]], int | None]:
            asked_for.append(len(asked))
            # The longest step tried again through more poses of each move loses a foot.
            if len(asked) == 1 + 4 * SMALL["DENSE"]:  # type: ignore[operator]
                return [], 2
            return real_walked(w, asked, drop, tight)

        def frame(w: bones_balance.Scales, one: dict[str, object], says: str) -> dict[str, object]:
            # The choosing step did not end at the poses of one move.
            return {**real_frame(w, one, says), **({"chosen": False} if says == "weight onto the left foot" else {})}

        with (
            mock.patch.object(bones_balance, "scales", return_value=SCALES),
            small(DROPS=()),
            mock.patch.object(bones_step, "walked", side_effect=walked),
            mock.patch.object(bones_step, "frame", side_effect=frame),
        ):
            table, frames = bones_step.study(MODEL, STOOD, WEIGHED)
        self.assertEqual(table["longest"], {"0.2": {**self.table["longest"]["0.2"], "dense": {"tried": 3, "found": False}}})  # type: ignore[index]
        self.assertIn(1 + 4 * 3, asked_for)
        unchosen = sum(move["frames"] for move in table["walk"]["moves"] if move["says"] == "weight onto the left foot")
        self.assertEqual((unchosen, table["film"]["chosen"]), (4, len(frames) - 4))

    def test_a_walk_no_pose_is_found_for_stops_the_study(self) -> None:
        found = {"drop_m": DROP, "step_m": 0.4, "tried": 2, "fine_m": 0.1, "stopped_by_the_search": False, "gave_out": None}
        # The first walk asked for is the longest step again, and the second is the film's.
        for lost, says in ((1, "frame 3 of the walk, during: left foot forward, half a step"), (-1, "frame 3 of the walk, during: standing")):
            answers = [([], None), (list(self.frames[:2]), lost)]
            with (
                self.subTest(lost=lost),
                mock.patch.object(bones_balance, "scales", return_value=SCALES),
                small(DROPS=()),
                mock.patch.object(bones_step, "longest", return_value=dict(found)),
                mock.patch.object(bones_step, "walked", side_effect=answers),
                self.assertRaisesRegex(SystemExit, f"no pose was found for {says}"),
            ):
                bones_step.study(MODEL, STOOD, WEIGHED)

    def test_feet_that_cannot_be_stood_on_side_by_side_stop_the_study(self) -> None:
        with mock.patch.object(bones_balance, "scales", return_value=SCALES), small(), mock.patch.object(bones_step, "settled", return_value=None), self.assertRaisesRegex(SystemExit, "no pose stands with the weight over midway"):
            bones_step.study(MODEL, STOOD, WEIGHED)


class ToolTest(unittest.TestCase):
    # What the study is made to find, in place of the small one.
    made: tuple[dict[str, object], list[dict[str, object]]] | None = None

    def run_tool(self, folder: str, *flags: str) -> str:
        paths = {name: Path(folder) / f"{name}.json" for name in ("found", "stood", "weighed", "out", "film")}
        paths["found"].write_text(json.dumps({"sources": {"leg": SOURCE}}), encoding="utf-8")
        paths["stood"].write_text(json.dumps(STOOD), encoding="utf-8")
        paths["weighed"].write_text(json.dumps(WEIGHED), encoding="utf-8")
        asked = ["bones_step.py", "--leg", str(Path(folder) / "none.zip"), *(part for name, path in paths.items() for part in (f"--{name}", str(path))), *flags]
        with (
            mock.patch.object(sys, "argv", asked),
            mock.patch.object(bones_step, "joints", return_value=MODEL) as read,
            mock.patch.object(bones_step, "study", return_value=copy.deepcopy(self.made or studied())) as made,
            small(),
            mock.patch("builtins.print") as said,
        ):
            bones_step.main()
        # The archive is opened as the inventory names it, and the study is given what the two tables before it hold.
        self.assertEqual(read.call_args[0], (Path(folder) / "none.zip", SOURCE))
        self.assertEqual(made.call_args[0], (MODEL, STOOD, WEIGHED))
        return str(said.call_args[0][0])

    def test_the_tool_writes_a_table_and_the_walks_poses_and_verifies_them(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            said = self.run_tool(folder)
            self.assertRegex(said, r"^bones step: the longest step found at the walk's height is \d\.\d\d m · the walk takes steps of \d\.\d\d m · \d+ frames, \d+ on one foot")
            table = json.loads((Path(folder) / "out.json").read_text(encoding="utf-8"))
            film = json.loads((Path(folder) / "film.json").read_text(encoding="utf-8"))
            self.assertEqual(list(table)[:3], ["about", "version", "source"])
            self.assertEqual((table["version"], table["source"], film["version"], film["sha256"], film["fps"]), ("bones-v5", SOURCE, "bones-v5", "aa", 2))
            self.assertEqual(set(table) - {"about", "version", "source"}, set(bones_step.ABOUT) - {"units", "walking", "frames"} | {"stance", "solver", "weight", "height"})
            self.assertEqual(len(film["frames"]), table["film"]["frames"])
            self.assertEqual(set(film["frames"][0]), {"says", "by", "turn", "values", "feet", "down", "shares", "chosen", "weight", "over", "lines", "outline", "inside_m"})
            before = (Path(folder) / "out.json").read_bytes()
            self.assertTrue(self.run_tool(folder, "--verify").endswith(" · agrees with step.json"))
            self.assertEqual((Path(folder) / "out.json").read_bytes(), before)
            # A saved table that says something else is not agreed with.
            table["walk"]["step_m"] += 0.01
            (Path(folder) / "out.json").write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "the saved table is not what was found"):
                self.run_tool(folder, "--verify")

    def test_a_walk_that_does_not_keep_its_weight_over_its_feet_is_not_written(self) -> None:
        found, frames = studied()
        film, reader = found["film"], found["reader"]
        assert isinstance(film, dict) and isinstance(reader, dict)
        amiss = [({**found, "film": {**film, key: value}}, "does not keep the weight over the feet") for key, value in (("off_target_m", 1e-3), ("off_line_m", 1e-3), ("least_inside_m", -1e-3), ("least_along_m", -1e-3))]
        amiss += [({**found, "reader": {**reader, key: 1e-3}}, "is not where it was asked for") for key in ("worst_pelvis_m", "worst_planted_m")]
        for wrong, says in amiss:
            with self.subTest(says=says), tempfile.TemporaryDirectory() as folder:
                self.made = (wrong, frames)
                with self.assertRaisesRegex(SystemExit, says):
                    self.run_tool(folder)
                self.assertFalse((Path(folder) / "out.json").exists())
        self.made = None

    def test_a_table_from_another_archive_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            paths = {name: Path(folder) / f"{name}.json" for name in ("found", "stood", "weighed")}
            paths["found"].write_text(json.dumps({"sources": {"leg": {"sha256": "aa", "bytes": 1}}}), encoding="utf-8")
            for other, (stood_sha, weighed_sha) in enumerate((("bb", "aa"), ("aa", "bb"))):
                paths["stood"].write_text(json.dumps({"source": {"sha256": stood_sha}}), encoding="utf-8")
                paths["weighed"].write_text(json.dumps({"source": {"sha256": weighed_sha}}), encoding="utf-8")
                asked = ["bones_step.py", "--leg", str(Path(folder) / "none.zip"), *(part for name, path in paths.items() for part in (f"--{name}", str(path)))]
                with self.subTest(other=other), mock.patch.object(sys, "argv", asked), self.assertRaisesRegex(SystemExit, "was not written from the archive the inventory read"):
                    bones_step.main()


if __name__ == "__main__":
    unittest.main()
