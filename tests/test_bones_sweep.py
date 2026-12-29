"""Where a chain goes when all of its joints turn at once, on a made-up chain of bars.

The chain is a wide block and eight bars behind it, each a metre from joint
to joint, on axes that are the frame's own. Where its tip lies with every
joint turned is then a sum that can be written out, and with every joint
turned 45° the bars close an eight-sided ring and the last lies in the
block. No deposit is read.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_tail_sweep as tool
from bones import bend, chain, clear, simm, sweep
from bones.made_up import block

LONG = 1.0
COUNT = 8
WAY = {one.name: one for one in bend.WAYS}


def mesh(low: tuple[float, float, float], high: tuple[float, float, float], parts: int = 2) -> simm.Mesh:
    points, faces = block(low, high, parts)
    return simm.Mesh(points, tuple(tuple(int(corner) for corner in face) for face in faces))


def made(count: int = COUNT, allow: float = 45.0) -> tuple[simm.Model, dict[str, simm.Mesh]]:
    """A root with a wide block in front of the first joint, and bars behind it that each reach from just behind their joint to just before the next."""
    bones = [f"bone_{k + 1}" for k in range(count)]
    centres = np.array([[-LONG * k, 0.0, 0.0] for k in range(count)])
    holds = [["root"], *[[bone] for bone in bones]]
    model = chain.model("a made-up chain", "root", bones, centres, np.stack([np.eye(3)] * count), holds, allow)
    meshes = {"root": mesh((0.05, -0.3, -0.8), (0.6, 0.3, 0.8))}
    for bone in bones[:-1]:
        meshes[bone] = mesh((-0.95, -0.05, -0.05), (-0.05, 0.05, 0.05))
    # The last bar is not alike on its sides, so that one of its corners alone lies farthest from its joint.
    meshes[bones[-1]] = mesh((-0.95, -0.05, -0.05), (-0.05, 0.06, 0.07))
    return model, meshes


TIP = np.array([-0.95, 0.06, 0.07])


def about_up(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def about_across(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def written_out(angles: Any, about: Any, point: np.ndarray = TIP) -> np.ndarray:
    """Where a point of the last bar lies with each joint turned by its angle, summed joint by joint."""
    at, turn = np.zeros(3), np.eye(3)
    for k, angle in enumerate(angles):
        if k:
            at = at + turn @ np.array([-LONG, 0.0, 0.0])
        turn = turn @ about(float(angle))
    out: np.ndarray = at + turn @ point
    return out


class Angles(unittest.TestCase):
    def test_a_share_of_each_joints_own_limit(self) -> None:
        np.testing.assert_allclose(sweep.shared(np.array([10.0, 0.0, 30.0]), 0.25), [2.5, 0.0, 7.5])
        np.testing.assert_allclose(sweep.shared(np.array([10.0, 30.0]), 0.0), [0.0, 0.0])
        np.testing.assert_allclose(sweep.shared(np.array([10.0, 30.0]), 1.0), [10.0, 30.0])

    def test_a_share_outside_nothing_to_one_is_refused(self) -> None:
        for share in (-0.01, 1.01):
            with self.subTest(share=share), self.assertRaisesRegex(ValueError, "between nothing and one"):
                sweep.shared(np.array([10.0]), share)

    def test_limits_that_are_no_row_of_angles_are_refused(self) -> None:
        for limits in (np.array([10.0, -0.1]), np.array([]), np.array([[1.0, 2.0]])):
            with self.subTest(limits=limits.tolist()), self.assertRaisesRegex(ValueError, "a limit for every joint"):
                sweep.shared(limits, 0.5)

    def test_one_turn_spread_over_the_joints_alike(self) -> None:
        got = sweep.equal(90.0, 4)
        np.testing.assert_allclose(got, [22.5] * 4)
        self.assertEqual(len(sweep.equal(0.0, 1)), 1)
        for total, joints in ((-1.0, 4), (90.0, 0)):
            with self.subTest(total=total, joints=joints), self.assertRaisesRegex(ValueError, "spread over one joint or more"):
                sweep.equal(total, joints)

    def test_each_way_names_its_joints_turn_and_its_side(self) -> None:
        angles = np.array([1.0, 2.0])
        self.assertEqual(sweep.values(angles, WAY["right"]), {"joint_1_side": 1.0, "joint_2_side": 2.0})
        self.assertEqual(sweep.values(angles, WAY["left"]), {"joint_1_side": -1.0, "joint_2_side": -2.0})
        self.assertEqual(sweep.values(angles, WAY["down"]), {"joint_1_down": 1.0, "joint_2_down": 2.0})
        self.assertEqual(sweep.values(angles, WAY["up"]), {"joint_1_down": -1.0, "joint_2_down": -2.0})


class Chains(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.meshes = made()
        cls.tail = sweep.chained(cls.model, cls.meshes)

    def test_the_parts_are_the_root_and_then_each_bone_in_order(self) -> None:
        self.assertEqual(self.tail.parts, ("root", *[f"bone_{k + 1}" for k in range(COUNT)]))
        self.assertEqual(len(self.tail.shapes), COUNT + 1)
        for part, shape in zip(self.tail.parts, self.tail.shapes, strict=True):
            np.testing.assert_array_equal(shape.corners, self.meshes[part].points)
            np.testing.assert_array_equal(shape.faces, np.array(self.meshes[part].faces))
            self.assertEqual(shape.fine.shape, (0, 3))

    def test_the_tip_is_the_last_bones_corner_farthest_from_its_joint(self) -> None:
        np.testing.assert_allclose(self.tail.tip, TIP)

    def test_a_part_of_several_bones_is_one_surface(self) -> None:
        one, other = block((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1), block((2.0, 0.0, 0.0), (3.0, 1.0, 1.0), 2)
        got = sweep.whole([one, other])
        self.assertEqual(len(got.corners), len(one[0]) + len(other[0]))
        self.assertEqual(len(got.faces), len(one[1]) + len(other[1]))
        np.testing.assert_array_equal(got.corners[got.faces[len(one[1]) :]], other[0][other[1]])
        np.testing.assert_array_equal(got.corners[got.faces[: len(one[1])]], one[0][one[1]])
        with self.assertRaisesRegex(ValueError, "one bone or more"):
            sweep.whole([])

    def test_bones_held_by_one_segment_move_as_one_part(self) -> None:
        model, meshes = made(2)
        both = {**model.segments, "bone_2": simm.Segment("bone_2", ("bone_2", "under"), 0.0)}
        meshes["under"] = mesh((-0.6, -0.3, -0.02), (-0.4, -0.1, 0.02))
        tail = sweep.chained(simm.Model(model.name, both, model.joints, model.coordinates, model.functions), meshes)
        self.assertEqual(len(tail.shapes[-1].corners), len(meshes["bone_2"].points) + len(meshes["under"].points))
        self.assertEqual(float(tail.shapes[-1].corners[:, 1].min()), -0.3)

    def test_a_model_that_is_no_chain_is_refused(self) -> None:
        model, meshes = made(3)
        first, second, third = model.joints
        forked = simm.Joint(third.name, first.child, third.child, third.order, third.axes, third.moves)
        with self.assertRaisesRegex(ValueError, "joint_3 does not hang from the bone before it"):
            sweep.chained(simm.Model(model.name, model.segments, (first, second, forked), model.coordinates, model.functions), meshes)
        with self.assertRaisesRegex(ValueError, "one joint or more"):
            sweep.chained(simm.Model(model.name, model.segments, (), model.coordinates, model.functions), meshes)

    def test_at_rest_every_part_is_where_it_was_handed_over(self) -> None:
        posed = self.tail.posed({})
        for k, (part, shape) in enumerate(zip(self.tail.parts, posed, strict=True)):
            start = np.array([-LONG * max(0, k - 1), 0.0, 0.0])
            np.testing.assert_allclose(shape.corners, np.asarray(self.meshes[part].points) + start, atol=1e-12)
        np.testing.assert_allclose(self.tail.tip_at({}), TIP + [-LONG * (COUNT - 1), 0.0, 0.0], atol=1e-12)

    def test_a_swing_puts_the_tip_where_the_turns_written_out_put_it(self) -> None:
        angles = np.array([3.0, 5.0, 8.0, 0.0, 13.0, 2.0, 21.0, 1.0])
        for name, about, sign in (("right", about_up, 1), ("left", about_up, -1), ("down", about_across, 1), ("up", about_across, -1)):
            with self.subTest(way=name):
                got = self.tail.tip_at(sweep.values(angles, WAY[name]))
                np.testing.assert_allclose(got, written_out(sign * angles, about), atol=1e-12)

    def test_right_is_to_the_side_the_scan_calls_right_and_down_is_down(self) -> None:
        angles = sweep.equal(40.0, COUNT)
        rest = self.tail.tip_at({})
        self.assertGreater(float(self.tail.tip_at(sweep.values(angles, WAY["right"]))[2] - rest[2]), 1.0)
        self.assertLess(float(self.tail.tip_at(sweep.values(angles, WAY["left"]))[2] - rest[2]), -1.0)
        self.assertLess(float(self.tail.tip_at(sweep.values(angles, WAY["down"]))[1] - rest[1]), -1.0)
        self.assertGreater(float(self.tail.tip_at(sweep.values(angles, WAY["up"]))[1] - rest[1]), 1.0)

    def test_every_corner_of_a_posed_part_goes_with_its_part(self) -> None:
        angles = np.array([3.0, 5.0, 8.0, 0.0, 13.0, 2.0, 21.0, 1.0])
        posed = self.tail.posed(sweep.values(angles, WAY["right"]))
        np.testing.assert_allclose(posed[0].corners, self.meshes["root"].points, atol=1e-12)
        for k in (1, 4, COUNT):
            corners = np.asarray(self.meshes[f"bone_{k}"].points)
            wanted = np.array([written_out(angles[:k], about_up, corner) for corner in corners])
            np.testing.assert_allclose(posed[k].corners, wanted, atol=1e-12)
            np.testing.assert_array_equal(posed[k].faces, np.array(self.meshes[f"bone_{k}"].faces))

    def test_an_angle_past_what_the_model_allows_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside the range"):
            self.tail.tip_at(sweep.values(np.full(COUNT, 45.5), WAY["right"]))


class Meeting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tail = sweep.chained(*made())

    def posed(self, each: float, way: str = "right") -> list[clear.Shape]:
        return self.tail.posed(sweep.values(np.full(COUNT, each), WAY[way]))

    def test_at_rest_nothing_meets(self) -> None:
        self.assertEqual(sweep.meeting(self.posed(0.0)), [])
        self.assertEqual(sweep.meeting(self.posed(0.0), apart=1), [])

    def test_a_ring_of_bars_closes_into_the_block(self) -> None:
        # Eight bars turned 45° each close a ring, and the last lies along the first joint's forward side, where the block is.
        got = sweep.meeting(self.posed(45.0))
        self.assertEqual([(one.first, one.second) for one in got], [(0, COUNT)])
        crossing, cut = clear.crossed(self.posed(45.0)[0], self.posed(45.0)[COUNT])
        self.assertEqual((got[0].crossing, got[0].cut), (crossing, cut))
        self.assertGreater(got[0].crossing, 0)
        self.assertGreater(got[0].cut, 0.1)
        # To the left it is the same ring on the other side.
        self.assertEqual([(one.first, one.second) for one in sweep.meeting(self.posed(45.0, "left"))], [(0, COUNT)])
        # Turned half as far the bars are half of a ring, and nothing meets.
        self.assertEqual(sweep.meeting(self.posed(22.5)), [])

    def test_neighbours_are_left_out_unless_asked_for(self) -> None:
        shapes = [sweep.whole([block((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))]), sweep.whole([block((0.5, 0.2, 0.2), (1.5, 0.7, 0.7))]), sweep.whole([block((0.8, 0.3, 0.3), (2.0, 0.6, 0.6))])]
        self.assertEqual([(one.first, one.second) for one in sweep.meeting(shapes, apart=1)], [(0, 1), (0, 2), (1, 2)])
        self.assertEqual([(one.first, one.second) for one in sweep.meeting(shapes)], [(0, 2)])
        self.assertEqual(sweep.meeting(shapes, apart=3), [])
        self.assertEqual(sweep.APART, 2)
        with self.assertRaisesRegex(ValueError, "one place apart or more"):
            sweep.meeting(shapes, apart=0)

    def test_parts_whose_boxes_stand_clear_are_not_asked(self) -> None:
        shapes = [sweep.whole([block((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))]), sweep.whole([block((5.0, 0.0, 0.0), (6.0, 1.0, 1.0))]), sweep.whole([block((0.5, 0.2, 0.2), (1.5, 0.7, 0.7))])]
        with mock.patch.object(clear, "crossed", wraps=clear.crossed) as asked:
            got = sweep.meeting(shapes, apart=1)
        self.assertEqual([(one.first, one.second) for one in got], [(0, 2)])
        self.assertEqual(asked.call_count, 1)

    def test_a_graze_below_the_floor_is_no_meeting(self) -> None:
        shapes = self.posed(45.0)
        longest = float(clear.cuts(shapes[0], shapes[COUNT], 0.0)[0].max())
        self.assertEqual(sweep.meeting(shapes, floor=2.0 * longest), [])
        self.assertEqual(len(sweep.meeting(shapes, floor=0.5 * longest)), 1)


class First(unittest.TestCase):
    def test_the_first_share_is_found_between_two_shares_no_farther_apart_than_asked(self) -> None:
        for at in (0.3337, 0.0004, 0.9999, 0.5):
            with self.subTest(at=at):
                low, high = sweep.first(lambda share, at=at: share >= at) or (-1.0, -1.0)
                self.assertLess(low, at)
                self.assertGreaterEqual(high, at)
                self.assertLessEqual(high - low, sweep.WITHIN)

    def test_it_is_found_as_closely_as_asked_and_no_closer(self) -> None:
        low, high = sweep.first(lambda share: share >= 0.3337, step=0.1, within=0.05) or (-1.0, -1.0)
        self.assertAlmostEqual(low, 0.3)
        self.assertAlmostEqual(high, 0.35)
        low, high = sweep.first(lambda share: share >= 0.3337, step=0.1, within=0.1) or (-1.0, -1.0)
        self.assertAlmostEqual(low, 0.3)
        self.assertAlmostEqual(high, 0.4)
        self.assertEqual((sweep.STEP, sweep.WITHIN), (0.01, 0.001))

    def test_what_is_found_at_no_share_gives_nothing(self) -> None:
        asked: list[float] = []

        def never(share: float) -> bool:
            asked.append(share)
            return False

        self.assertIsNone(sweep.first(never, step=0.25, within=0.05))
        np.testing.assert_allclose(asked, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_what_is_found_with_no_share_at_all_is_found_at_nothing(self) -> None:
        self.assertEqual(sweep.first(lambda share: True), (0.0, 0.0))

    def test_of_two_stretches_the_first_is_told(self) -> None:
        low, high = sweep.first(lambda share: 0.315 <= share <= 0.4 or share >= 0.7) or (-1.0, -1.0)
        self.assertLess(low, 0.315)
        self.assertGreaterEqual(high, 0.315)
        self.assertLess(high, 0.32)

    def test_it_is_looked_for_only_between_the_share_at_which_it_is_found_and_the_one_before(self) -> None:
        # Halving the whole way from nothing would land in the earlier stretch, which no share of the grid is in.
        low, high = sweep.first(lambda share: 0.3 <= share <= 0.4 or share >= 0.6, step=0.25, within=0.01) or (-1.0, -1.0)
        self.assertLess(low, 0.6)
        self.assertGreaterEqual(high, 0.6)
        self.assertLessEqual(high - low, 0.01)

    def test_what_comes_and_goes_between_two_shares_tried_is_not_seen(self) -> None:
        self.assertIsNone(sweep.first(lambda share: 0.203 < share < 0.207))

    def test_the_last_share_tried_is_the_whole(self) -> None:
        self.assertEqual(sweep.first(lambda share: share >= 1.0, step=0.25, within=0.25), (0.75, 1.0))

    def test_a_step_or_a_closeness_that_is_none_is_refused(self) -> None:
        for step, within in ((0.0, 0.0), (0.1, 0.2), (1.5, 0.1), (0.1, 0.0)):
            with self.subTest(step=step, within=within), self.assertRaisesRegex(ValueError, "a step between nothing and one"):
                sweep.first(lambda share: True, step=step, within=within)


class Measures(unittest.TestCase):
    def test_the_lowest_corner_of_some_surfaces(self) -> None:
        shapes = [sweep.whole([block((0.0, -0.4, 0.0), (1.0, 1.0, 1.0))]), sweep.whole([block((5.0, 0.2, -3.0), (6.0, 1.0, 1.0))])]
        self.assertEqual(sweep.lowest(shapes), -0.4)
        self.assertEqual(sweep.lowest(shapes[1:]), 0.2)
        self.assertEqual(sweep.lowest(shapes, up=2), -3.0)
        with self.assertRaisesRegex(ValueError, "one surface or more"):
            sweep.lowest([])

    def test_the_place_on_a_path_farthest_along_an_axis_from_its_start(self) -> None:
        path = np.array([[1.0, 0.0, 0.0], [1.5, -2.0, 0.1], [0.0, -5.0, 0.3], [4.0, -1.0, 0.2]])
        self.assertEqual(sweep.farthest(path, 0), 3)
        self.assertEqual(sweep.farthest(path, 1), 2)
        self.assertEqual(sweep.farthest(path, 2), 2)
        # It is how far from the start that counts, and not how far from nothing.
        self.assertEqual(sweep.farthest(np.array([[5.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.5, 0.0, 0.0]]), 0), 1)
        for other in (np.empty((0, 3)), np.array([1.0, 2.0, 3.0])):
            with self.subTest(shape=other.shape), self.assertRaisesRegex(ValueError, "one place or more"):
                sweep.farthest(other, 0)


# What the tool is handed: each joint's least, mean and greatest limit each way, and where the ground is.
# To the sides the bars close on the block by the mean and the greatest limits, which sum to 344° and more, and not by the least.
# Down, most of the turn is in the last joints. Up, every joint has the same.
DOWN = np.array([2.0, 2.0, 2.0, 2.0, 10.0, 20.0, 30.0, 40.0])
OWN = {
    "right": {"least": np.full(COUNT, 38.0), "mean": np.full(COUNT, 43.0), "most": np.full(COUNT, 45.0)},
    "left": {"least": np.full(COUNT, 37.0), "mean": np.full(COUNT, 43.5), "most": np.full(COUNT, 45.0)},
    "down": {"least": DOWN - 2.0, "mean": DOWN, "most": np.minimum(45.0, DOWN + 4.0)},
    "up": {"least": np.full(COUNT, 28.0), "mean": np.full(COUNT, 30.0), "most": np.full(COUNT, 34.0)},
}
# Ten degrees at every joint, for what is asked of one swing.
TENS = np.full(COUNT, 10.0)
UNDER = {"walked": -1.88, "at_rest": -3.38}
SOURCE = {"what": "made up", "doi": "none", "paper": "none", "file": "made.zip", "bytes": 1, "licence": {"datacite": "none"}}


class Reading(unittest.TestCase):
    def tables(self) -> dict[str, Any]:
        rows = {way: [[float(own["least"][k]), float(own["mean"][k]), float(own["most"][k]), 8, 0, 0, 0] for k in range(COUNT)] for way, own in OWN.items()}
        return {"sides": {"with_chevrons": {way: rows[way] for way in ("right", "left")}}, "ups": {"with_chevrons": {way: rows[way] for way in ("down", "up")}}}

    def test_each_way_reads_its_own_table(self) -> None:
        got = tool.limits(self.tables(), COUNT)
        self.assertEqual(list(got), ["right", "left", "down", "up"])
        for way, own in OWN.items():
            self.assertEqual(list(got[way]), ["least", "mean", "most"])
            for row in tool.ROWS:
                np.testing.assert_allclose(got[way][row], own[row])
        self.assertEqual(tool.LIMITS, "with_chevrons")
        self.assertEqual({way: table for way, (table, _) in tool.WAYS.items()}, {"right": "sides", "left": "sides", "down": "ups", "up": "ups"})

    def test_a_table_without_a_limit_for_each_joint_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "the sides table has no limit right for each of the 9 joints"):
            tool.limits(self.tables(), COUNT + 1)
        short = self.tables()
        short["ups"]["with_chevrons"]["up"] = [row[:2] for row in short["ups"]["with_chevrons"]["up"]]
        with self.assertRaisesRegex(SystemExit, "the ups table has no limit up"):
            tool.limits(short, COUNT)

    def test_limits_that_are_not_least_mean_and_greatest_are_refused(self) -> None:
        for change in ([30.0, 20.0, 40.0], [10.0, 20.0, 15.0], [-1.0, 20.0, 40.0]):
            other = self.tables()
            other["ups"]["with_chevrons"]["down"][3][:3] = change
            with self.subTest(row=change), self.assertRaisesRegex(SystemExit, "a joint's limits down are not its least"):
                tool.limits(other, COUNT)

    def test_the_ground_lies_the_hips_height_under_the_middle_of_the_carried_centres(self) -> None:
        join = {"right": {"centre": {"carried": [0.6, 0.10, 0.2]}}, "left": {"centre": {"carried": [0.7, 0.14, -0.2]}}}
        stood = {"own_height": {"hip_height_m": 2.0, "rest_hip_height_m": 3.5, "drop_m": 9.0}}
        got = tool.ground(join, stood)
        self.assertEqual(list(got), ["walked", "at_rest"])
        self.assertAlmostEqual(got["walked"], 0.12 - 2.0)
        self.assertAlmostEqual(got["at_rest"], 0.12 - 3.5)

    def test_the_joint_by_which_half_of_a_turn_is_made(self) -> None:
        self.assertEqual(tool.half(np.array([1.0, 1.0, 1.0, 1.0])), 2)
        self.assertEqual(tool.half(np.array([0.0, 0.0, 10.0])), 3)
        self.assertEqual(tool.half(np.array([5.0, 1.0, 1.0])), 1)
        self.assertEqual(tool.half(np.array([1.0, 1.0, 1.0, 1.0, 5.0])), 5)
        self.assertEqual(tool.half(DOWN), 7)


class Swung(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tail = sweep.chained(*made())
        cls.rest = cls.tail.tip_at({})

    def test_a_path_goes_from_rest_to_the_whole_turn_in_equal_steps(self) -> None:
        got = tool.path(self.tail, WAY["down"], DOWN, self.rest, 20)
        self.assertEqual(got.shape, (21, 3))
        np.testing.assert_allclose(got[0], 0.0, atol=1e-12)
        for step in (1, 7, 20):
            np.testing.assert_allclose(got[step] + self.rest, written_out(DOWN * step / 20, about_across), atol=1e-12)

    def test_the_reach_is_the_place_farthest_along_the_ways_axis(self) -> None:
        path = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 1.0], [1.5, 0.1, 3.0], [3.0, 0.0, 2.0], [4.0, 0.0, -1.0]])
        got = tool.reach(path, tool.RIGHT, 200.0)
        self.assertEqual(got, {"share": 0.5, "turned_deg": 100.0, "tip_moved_m": [1.5, 0.1, 3.0], "reach_m": 3.0})
        self.assertEqual(tool.reach(-path, tool.RIGHT, 200.0)["reach_m"], 3.0)
        self.assertEqual(tool.reach(path, tool.FORWARD, 200.0)["share"], 1.0)
        self.assertEqual((tool.FORWARD, tool.UP, tool.RIGHT), (0, 1, 2))
        self.assertEqual(tool.AXES, ("forward", "up", "right"))

    def test_the_first_crossing_is_between_a_share_with_none_and_a_share_with_one(self) -> None:
        own = np.full(COUNT, 45.0)
        got = tool.crossing(self.tail, WAY["right"], own, self.rest, 0.05, 0.005) or {}
        self.assertEqual(list(got), ["clear_to_share", "share", "turned_deg", "tip_moved_m", "parts"])
        np.testing.assert_allclose(np.asarray(got["tip_moved_m"]) + self.rest, written_out(own * got["share"], about_up), atol=1e-12)
        self.assertLessEqual(got["share"] - got["clear_to_share"], 0.005 + 1e-12)
        self.assertGreater(got["share"], got["clear_to_share"])
        self.assertAlmostEqual(got["turned_deg"], 360.0 * got["share"])
        for share, crossing in ((got["clear_to_share"], False), (got["share"], True)):
            met = sweep.meeting(self.tail.posed(sweep.values(sweep.shared(own, share), WAY["right"])))
            self.assertEqual(bool(met), crossing)
        met = sweep.meeting(self.tail.posed(sweep.values(sweep.shared(own, got["share"]), WAY["right"])))
        self.assertEqual(got["parts"], [[one.first, one.second, one.crossing, one.cut] for one in met])
        self.assertEqual(got["parts"][0][:2], [0, COUNT])
        # The ring is closed at the whole of 45° a joint, and the last bar reaches the block some way before.
        self.assertGreater(got["share"], 0.7)
        self.assertLess(got["share"], 0.95)

    def test_neighbours_that_cross_are_counted_apart_from_the_first_crossing(self) -> None:
        # Bars wide from side to side stand a tenth of a metre apart at rest, and a joint turned to the side swings one's near corner into the bar before it.
        model, meshes = made(4)
        for bone in ("bone_1", "bone_2", "bone_3", "bone_4"):
            meshes[bone] = mesh((-0.95, -0.05, -0.3), (-0.05, 0.05, 0.3))
        long = sweep.chained(model, meshes)
        self.assertEqual(tool.beside(long, {}), 0)
        turns = sweep.values(np.array([0.0, 40.0, 0.0, 40.0]), WAY["right"])
        self.assertEqual(tool.beside(long, turns), 2)
        self.assertEqual([(one.first, one.second) for one in sweep.meeting(long.posed(turns), 1)], [(1, 2), (3, 4)])
        self.assertEqual(sweep.meeting(long.posed(turns)), [])
        # The ring's last bar in the block is no neighbour of it.
        self.assertEqual(tool.beside(self.tail, sweep.values(np.full(COUNT, 45.0), WAY["right"])), 0)

    def test_a_swing_in_which_nothing_crosses_has_no_first_crossing(self) -> None:
        self.assertIsNone(tool.crossing(self.tail, WAY["right"], np.full(COUNT, 20.0), self.rest, 0.05, 0.005))

    def test_the_ground_is_met_between_a_share_above_it_and_a_share_below(self) -> None:
        own = TENS
        got = tool.grounded(self.tail, WAY["down"], own, UNDER, self.rest, 0.05, 0.005)
        self.assertEqual(list(got), ["walked", "at_rest"])
        for name, level in UNDER.items():
            found = got[name]
            self.assertEqual(list(found), ["clear_to_share", "share", "turned_deg", "tip_moved_m"])
            np.testing.assert_allclose(np.asarray(found["tip_moved_m"]) + self.rest, written_out(own * found["share"], about_across), atol=1e-12)
            self.assertLessEqual(found["share"] - found["clear_to_share"], 0.005 + 1e-12)
            self.assertAlmostEqual(found["turned_deg"], 80.0 * found["share"])
            for share, below in ((found["clear_to_share"], False), (found["share"], True)):
                low = sweep.lowest(self.tail.posed(sweep.values(sweep.shared(own, share), WAY["down"]))[1:])
                self.assertEqual(low < level, below)
        self.assertLess(got["walked"]["share"], got["at_rest"]["share"])

    def test_the_hip_is_no_part_of_the_tail_that_meets_the_ground(self) -> None:
        # The block reaches 0.3 m below the joints. Ground just under the bars and above the block's underside is met by no bar at rest.
        got = tool.grounded(self.tail, WAY["down"], TENS, {"high": -0.2}, self.rest, 0.05, 0.005)
        self.assertGreater(got["high"]["share"], 0.0)
        self.assertEqual(tool.grounded(self.tail, WAY["up"], TENS, {"high": -0.2}, self.rest, 0.05, 0.005), {"high": None})

    def test_one_angle_at_every_joint_is_held_against_the_joints_own_limits(self) -> None:
        # Limits that grow along the chain, by which the tip is farthest out to the side before the joints have turned all the way.
        mean = np.array([10.0, 20.0, 30.0, 40.0, 45.0, 45.0, 45.0, 45.0])
        own = {"least": mean - 5.0, "mean": mean, "most": np.minimum(45.0, mean + 3.0)}
        path = tool.path(self.tail, WAY["right"], own["mean"], self.rest, 20)
        by_limits = tool.reach(path, tool.RIGHT, float(own["mean"].sum()))
        self.assertLess(by_limits["share"], 0.9)
        got = tool.alike(self.tail, WAY["right"], own, tool.RIGHT, self.rest, by_limits, 20)
        self.assertEqual(list(got), ["farthest", "joints_with_less", "same_turn"])
        total = float(own["mean"].sum())
        alike = tool.reach(tool.path(self.tail, WAY["right"], np.full(COUNT, total / COUNT), self.rest, 20), tool.RIGHT, total)
        self.assertEqual(got["farthest"], {"turned_deg": alike["turned_deg"], "each_joint_deg": alike["turned_deg"] / COUNT, "tip_moved_m": alike["tip_moved_m"], "reach_m": alike["reach_m"]})
        each = got["farthest"]["each_joint_deg"]
        self.assertEqual(got["joints_with_less"], {row: int((own[row] < each).sum()) for row in tool.ROWS})
        self.assertGreater(got["joints_with_less"]["least"], 0)
        same = got["same_turn"]
        self.assertEqual(same["turned_deg"], by_limits["turned_deg"])
        self.assertAlmostEqual(same["each_joint_deg"], by_limits["turned_deg"] / COUNT)
        np.testing.assert_allclose(np.asarray(same["tip_moved_m"]) + self.rest, written_out(np.full(COUNT, by_limits["turned_deg"] / COUNT), about_up), atol=1e-12)
        self.assertAlmostEqual(same["from_the_tip_by_limits_m"], float(np.linalg.norm(np.asarray(same["tip_moved_m"]) - np.asarray(by_limits["tip_moved_m"]))))
        self.assertGreater(same["from_the_tip_by_limits_m"], 0.5)

    def test_joints_with_one_limit_swing_as_one_angle_does(self) -> None:
        own = {row: np.full(COUNT, 10.0) for row in tool.ROWS}
        path = tool.path(self.tail, WAY["up"], own["mean"], self.rest, 20)
        by_limits = tool.reach(path, tool.UP, 80.0)
        got = tool.alike(self.tail, WAY["up"], own, tool.UP, self.rest, by_limits, 20)
        self.assertAlmostEqual(got["same_turn"]["from_the_tip_by_limits_m"], 0.0, places=12)
        self.assertEqual(got["joints_with_less"], {"least": 0, "mean": 0, "most": 0})
        self.assertAlmostEqual(got["farthest"]["reach_m"], by_limits["reach_m"])


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tail = sweep.chained(*made())
        cls.found = tool.study(cls.tail, OWN, UNDER, 0.05, 0.005)

    def test_it_holds_a_plan_the_tail_at_rest_and_each_way(self) -> None:
        self.assertEqual(list(self.found), ["plan", "tail", "ways"])
        self.assertEqual(list(self.found["ways"]), ["right", "left", "down", "up"])
        self.assertEqual(
            self.found["plan"],
            {"shares_tried": 21, "step": 0.05, "found_within": 0.005, "parts_apart": 2, "graze_floor_m": clear.FLOOR, "limits": "with_chevrons", "rows": ["least", "mean", "most"], "main_row": "mean", "ground_m": UNDER},
        )

    def test_the_tail_at_rest_is_told(self) -> None:
        tail = self.found["tail"]
        self.assertEqual(list(tail), ["joints", "parts", "tip_m", "tip_from_last_joint_m", "lowest_m", "neighbours_crossing", "rest_above_ground_m"])
        # No bar reaches its neighbour, at rest or turned.
        self.assertEqual(tail["neighbours_crossing"], 0)
        self.assertEqual((tail["joints"], tail["parts"]), (COUNT, COUNT + 1))
        np.testing.assert_allclose(tail["tip_m"], TIP + [-LONG * (COUNT - 1), 0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(tail["tip_from_last_joint_m"], float(np.linalg.norm(TIP)))
        # The bars' undersides, and not the block's, which reaches lower.
        self.assertAlmostEqual(tail["lowest_m"], -0.05)
        self.assertAlmostEqual(tail["rest_above_ground_m"]["walked"], 1.83)
        self.assertAlmostEqual(tail["rest_above_ground_m"]["at_rest"], 3.33)

    def test_each_way_tells_what_it_does_and_each_row_of_limits(self) -> None:
        for name, told in self.found["ways"].items():
            with self.subTest(way=name):
                self.assertEqual(list(told), ["does", "reach_along", "least", "mean", "path_m", "most", "equal"])
                self.assertEqual(told["does"], WAY[name].says)
                self.assertEqual(told["reach_along"], "right" if name in ("right", "left") else "up")
                for row in tool.ROWS:
                    one = told[row]
                    self.assertEqual(list(one), ["turned_deg", "half_by_joint", "farthest", "whole", "meets", "ground"])
                    angles = OWN[name][row]
                    self.assertAlmostEqual(one["turned_deg"], float(angles.sum()))
                    self.assertEqual(one["half_by_joint"], tool.half(angles))
                    about, sign = (about_up, 1 if name == "right" else -1) if name in ("right", "left") else (about_across, 1 if name == "down" else -1)
                    np.testing.assert_allclose(np.asarray(one["whole"]["tip_moved_m"]) + self.tail.tip_at({}), written_out(sign * angles, about), atol=1e-12)
                    self.assertEqual(list(one["whole"]), ["tip_moved_m", "neighbours_crossing"])
                    self.assertEqual(one["whole"]["neighbours_crossing"], 0)
                    far = one["farthest"]
                    self.assertAlmostEqual(far["turned_deg"], far["share"] * one["turned_deg"])
                    np.testing.assert_allclose(np.asarray(far["tip_moved_m"]) + self.tail.tip_at({}), written_out(sign * angles * far["share"], about), atol=1e-12)
                    axis = tool.RIGHT if name in ("right", "left") else tool.UP
                    self.assertAlmostEqual(far["reach_m"], abs(far["tip_moved_m"][axis]))

    def test_the_farthest_place_is_farther_than_the_places_tried_either_side_of_it(self) -> None:
        tail = self.tail
        for name, axis in (("right", tool.RIGHT), ("up", tool.UP)):
            angles = OWN[name]["mean"]
            far = self.found["ways"][name]["mean"]["farthest"]
            self.assertGreater(far["share"], 0.0)
            self.assertLess(far["share"], 1.0)
            for other in (far["share"] - 0.05, far["share"] + 0.05):
                tip = tail.tip_at(sweep.values(angles * other, WAY[name])) - tail.tip_at({})
                self.assertLess(abs(float(tip[axis])), far["reach_m"])

    def test_the_path_written_is_the_mean_limits_in_twenty_steps(self) -> None:
        for name in tool.WAYS:
            path = np.asarray(self.found["ways"][name]["path_m"])
            self.assertEqual(path.shape, (21, 3))
            np.testing.assert_allclose(path, tool.path(self.tail, WAY[name], OWN[name]["mean"], self.tail.tip_at({}), 20), atol=1e-12)
        self.assertEqual((tool.STEPS, tool.MAIN), (20, "mean"))

    def test_a_finer_grid_writes_the_same_twenty_steps(self) -> None:
        with mock.patch.object(tool, "crossing", return_value=None), mock.patch.object(tool, "grounded", return_value={}):
            finer = tool.study(self.tail, OWN, UNDER, 0.025, 0.005)
        self.assertEqual(finer["plan"]["shares_tried"], 41)
        for name in tool.WAYS:
            np.testing.assert_allclose(finer["ways"][name]["path_m"], self.found["ways"][name]["path_m"], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "a multiple of 20 steps"):
            tool.study(self.tail, OWN, UNDER, 0.1, 0.005)

    def test_the_crossings_and_the_ground_are_those_found_for_each_row(self) -> None:
        for name in tool.WAYS:
            for row in tool.ROWS:
                one = self.found["ways"][name][row]
                self.assertEqual(one["meets"], tool.crossing(self.tail, WAY[name], OWN[name][row], self.tail.tip_at({}), 0.05, 0.005))
                self.assertEqual(one["ground"], tool.grounded(self.tail, WAY[name], OWN[name][row], UNDER, self.tail.tip_at({}), 0.05, 0.005))
        ways = self.found["ways"]
        # To the sides the bars close on the block, by the mean and the greatest limits and not by the least. Down and up they do not.
        self.assertIsNone(ways["right"]["least"]["meets"])
        self.assertEqual(ways["right"]["most"]["meets"]["parts"][0][:2], [0, COUNT])
        self.assertEqual(ways["left"]["most"]["meets"]["parts"][0][:2], [0, COUNT])
        self.assertLess(ways["right"]["most"]["meets"]["share"], 1.0)
        self.assertIsNone(ways["up"]["most"]["meets"])
        # Only the swing down goes to the ground.
        self.assertIsNotNone(ways["down"]["mean"]["ground"]["walked"])
        for name in ("right", "left", "up"):
            self.assertEqual(ways[name]["mean"]["ground"], {"walked": None, "at_rest": None})

    def test_the_neighbours_that_cross_are_counted_at_rest_and_at_the_whole_of_each_rows_limits(self) -> None:
        # In place of the count, how far round the pose it is asked of has turned in all.
        with mock.patch.object(tool, "beside", side_effect=lambda tail, turns: round(sum(abs(one) for one in turns.values()))), mock.patch.object(tool, "crossing", return_value=None), mock.patch.object(tool, "grounded", return_value={}):
            found = tool.study(self.tail, OWN, UNDER, 0.05, 0.005)
        self.assertEqual(found["tail"]["neighbours_crossing"], 0)
        for name in tool.WAYS:
            for row in tool.ROWS:
                self.assertEqual(found["ways"][name][row]["whole"]["neighbours_crossing"], round(float(OWN[name][row].sum())))

    def test_the_equal_angles_are_held_against_the_mean_limits(self) -> None:
        for name, (_, axis) in tool.WAYS.items():
            told = self.found["ways"][name]
            self.assertEqual(told["equal"], tool.alike(self.tail, WAY[name], OWN[name], axis, self.tail.tip_at({}), told["mean"]["farthest"], 20))


class Main(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        root = Path(cls.folder.name)
        meshes = made()[1]
        centres = np.array([[-LONG * k, 0.0, 0.0] for k in range(COUNT)])
        holds = [["root"], *[[f"bone_{k + 1}"] for k in range(COUNT)]]
        starts = chain.origins(centres)
        shapes: dict[str, Any] = {"centres": centres, "axes": np.stack([np.eye(3)] * COUNT), "allow": np.array(30.0), "holds": np.array(json.dumps(holds))}
        for index, held in enumerate(holds):
            for bone in held:
                shapes[f"{bone}.points"] = np.asarray(meshes[bone].points) + starts[index]
                shapes[f"{bone}.faces"] = np.array(meshes[bone].faces)
        np.savez(root / "tail.npz", **shapes)
        rows = {way: [[float(own["least"][k]), float(own["mean"][k]), float(own["most"][k]), 8, 0, 0, 0] for k in range(COUNT)] for way, own in OWN.items()}
        cls.tables = {
            "joints": {"version": "bones-v6", "source": {"tail": {**SOURCE, "sha256": "tt"}}, "joints": [[*centre.tolist(), 0.0] for centre in centres], "model": {"allow_deg": 30.0}},
            "sides": {"version": "bones-v7", "source": {"tail": {"sha256": "tt"}}, "with_chevrons": {way: rows[way] for way in ("right", "left")}},
            "ups": {"version": "bones-v8", "source": {"tail": {"sha256": "tt"}}, "with_chevrons": {way: rows[way] for way in ("down", "up")}},
            "join": {
                "version": "bones-v10",
                "source": {"tail": {"sha256": "tt"}, "leg": {"sha256": "ll"}},
                "right": {"centre": {"carried": [0.6, 0.10, 0.2]}},
                "left": {"centre": {"carried": [0.7, 0.14, -0.2]}},
            },
            "stood": {"version": "bones-v3", "source": {**SOURCE, "what": "made-up legs", "sha256": "ll"}, "own_height": {"hip_height_m": 2.0, "rest_hip_height_m": 3.5}},
        }
        for name, table in cls.tables.items():
            (root / f"{name}.json").write_text(json.dumps(table), encoding="utf-8")
        cls.root = root
        cls.asked = ["--shapes", str(root / "tail.npz"), *[word for name in cls.tables for word in (f"--{name}", str(root / f"{name}.json"))]]
        cls.out = root / "out" / "sweep.json"
        cls.said = cls.run_it(["--out", str(cls.out)])

    @classmethod
    def run_it(cls, more: list[str], asked: list[str] | None = None) -> str:
        heard = io.StringIO()
        with contextlib.redirect_stdout(heard):
            tool.main([*(cls.asked if asked is None else asked), *more])
        return heard.getvalue()

    def swapped(self, name: str, table: dict[str, Any]) -> list[str]:
        """What is asked, with one table changed for another written beside it."""
        other = self.root / f"other-{name}.json"
        other.write_text(json.dumps(table), encoding="utf-8")
        return [str(other) if one == str(self.root / f"{name}.json") else one for one in self.asked]

    def test_the_table_is_written_with_where_it_came_from(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(list(table), ["about", "version", "source", "plan", "tail", "ways"])
        self.assertEqual(table["version"], "bones-v14")
        self.assertEqual(table["about"], tool.ABOUT)
        self.assertEqual(list(table["source"]), ["tail", "leg", "tables", "shapes"])
        self.assertEqual(table["source"]["tail"], {**SOURCE, "sha256": "tt"})
        self.assertEqual(table["source"]["leg"], {**SOURCE, "what": "made-up legs", "sha256": "ll"})
        self.assertEqual(table["source"]["tables"], {"joints": "bones-v6", "sides": "bones-v7", "ups": "bones-v8", "join": "bones-v10", "stood": "bones-v3"})
        self.assertEqual(table["source"]["shapes"], "tail.npz")
        self.assertTrue(self.out.read_text(encoding="utf-8").endswith("\n"))

    def test_what_is_written_is_the_study_of_the_bones_handed_over(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        tail = sweep.chained(*made())
        found = tool.study(tail, OWN, {"walked": 0.12 - 2.0, "at_rest": 0.12 - 3.5})
        self.assertIsNone(tool.differing({key: table[key] for key in found}, json.loads(tool.dump(tool.tidy(found, tool.WRITTEN))), within=1e-9))
        self.assertEqual(table["plan"]["shares_tried"], 101)
        self.assertEqual(table["plan"]["found_within"], 0.001)
        self.assertEqual(tool.WRITTEN, 6)

    def test_what_is_said_is_what_was_found(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        ways = table["ways"]
        self.assertTrue(self.said.startswith("bones tail sweep: with every joint at the same share of its own mean limit the tip reaches "))
        self.assertIn(f"{ways['right']['mean']['farthest']['reach_m']:.2f} m to the right and {ways['left']['mean']['farthest']['reach_m']:.2f} m to the left", self.said)
        self.assertIn(f"turned {ways['right']['mean']['farthest']['turned_deg']:.0f}° and {ways['left']['mean']['farthest']['turned_deg']:.0f}° in all", self.said)
        self.assertIn(f"{ways['down']['mean']['farthest']['reach_m']:.2f} m down and {ways['up']['mean']['farthest']['reach_m']:.2f} m up", self.said)
        self.assertIn(f"right at {ways['right']['mean']['meets']['turned_deg']:.0f}°, left at {ways['left']['mean']['meets']['turned_deg']:.0f}°, down at no share, up at no share", self.said)
        self.assertIn(f"reaches the ground at {ways['down']['mean']['ground']['walked']['turned_deg']:.0f}° with the hips as walked", self.said)

    def test_a_saved_table_is_verified_and_a_changed_one_is_not(self) -> None:
        before = self.out.read_bytes()
        study, found = tool.study, []

        def once(*given: Any) -> Any:
            """The study run the first time it is asked for, from the files, and what that run found each time after."""
            if not found:
                found.append(study(*given))
            return found[0]

        with mock.patch.object(tool, "study", once):
            self.assertIn("agrees with sweep.json", self.run_it(["--out", str(self.out), "--verify"]))
            self.assertEqual(self.out.read_bytes(), before)
            table = json.loads(before)
            table["ways"]["left"]["most"]["farthest"]["reach_m"] *= 1.0001
            other = self.root / "other.json"
            other.write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaises(SystemExit) as stopped:
                self.run_it(["--out", str(other), "--verify"])
            self.assertIn("the saved table is not what was found: ways.left.most.farthest.reach_m", str(stopped.exception))
            # A figure that differs by less than a part in a million is the same figure.
            table = json.loads(before)
            table["ways"]["left"]["most"]["farthest"]["reach_m"] *= 1.0000001
            other.write_text(json.dumps(table), encoding="utf-8")
            self.assertIn("agrees with other.json", self.run_it(["--out", str(other), "--verify"]))
            # A table that is verified is left as it was, and not written again from what was found.
            self.assertEqual(json.loads(other.read_text(encoding="utf-8")), table)
        self.assertEqual(len(found), 1)
        self.assertEqual(tool.AGREES, 1e-6)

    def test_verifying_writes_nothing(self) -> None:
        with mock.patch.object(tool, "study", return_value=tool.study(sweep.chained(*made()), OWN, {"walked": 0.12 - 2.0, "at_rest": 0.12 - 3.5}, 0.05, 0.005)):
            with self.assertRaises(SystemExit):
                self.run_it(["--out", str(self.out), "--verify"])
            with self.assertRaises(FileNotFoundError):
                self.run_it(["--out", str(self.root / "none" / "sweep.json"), "--verify"])
        self.assertFalse((self.root / "none").exists())

    def test_tables_of_other_archives_are_refused(self) -> None:
        for name in ("sides", "ups", "join"):
            other = json.loads(json.dumps(self.tables[name]))
            other["source"]["tail"]["sha256"] = "zz"
            with self.subTest(table=name), self.assertRaises(SystemExit) as stopped:
                self.run_it(["--out", str(self.root / "no.json")], self.swapped(name, other))
            self.assertIn(f"the {name} table was not written from the archive the tail's joints were found in", str(stopped.exception))
        other = json.loads(json.dumps(self.tables["stood"]))
        other["source"]["sha256"] = "zz"
        with self.assertRaises(SystemExit) as stopped:
            self.run_it(["--out", str(self.root / "no.json")], self.swapped("stood", other))
        self.assertIn("the hip join study's table was not written from the archive the standing study read", str(stopped.exception))
        self.assertFalse((self.root / "no.json").exists())

    def test_joints_that_are_not_the_tables_are_refused(self) -> None:
        other = json.loads(json.dumps(self.tables["joints"]))
        other["joints"][3][0] += 0.002
        with self.assertRaises(SystemExit) as stopped:
            self.run_it(["--out", str(self.root / "no.json")], self.swapped("joints", other))
        self.assertIn("bones tail sweep: the joints in tail.npz are not the ones the table holds", str(stopped.exception))
        self.assertEqual(tool.SAME, 1e-3)

    def test_a_model_that_does_not_rest_where_the_scan_has_the_bones_is_refused(self) -> None:
        with mock.patch.object(chain, "astray", return_value=2e-9), self.assertRaises(SystemExit) as stopped:
            self.run_it(["--out", str(self.root / "no.json")])
        self.assertIn("the joint model at rest puts a corner 2.00e-09 m from where the scan has it", str(stopped.exception))
        with mock.patch.object(chain, "astray", return_value=0.9e-9), mock.patch.object(tool, "study", side_effect=RuntimeError("read")), self.assertRaisesRegex(RuntimeError, "read"):
            self.run_it(["--out", str(self.root / "no.json")])
        self.assertEqual(tool.PLACED, 1e-9)

    def test_the_tail_read_is_the_chain_the_bones_were_made_as(self) -> None:
        tail = tool.read(self.root / "tail.npz", self.tables["joints"])
        wanted = sweep.chained(*made())
        self.assertEqual(tail.parts, wanted.parts)
        np.testing.assert_allclose(tail.tip, wanted.tip, atol=1e-12)
        for got, shape in zip(tail.shapes, wanted.shapes, strict=True):
            np.testing.assert_allclose(got.corners, shape.corners, atol=1e-12)
        # A joint may be turned as far as the bending studies gave up at, whatever the joints' table allowed.
        self.assertEqual({(one.low, one.high) for one in tail.model.coordinates.values()}, {(-bend.CAP, bend.CAP)})


if __name__ == "__main__":
    unittest.main()
