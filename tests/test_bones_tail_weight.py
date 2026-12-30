"""Where a tail's own weight puts an animal's, on a made-up tail of four bars and an animal of three lumps.

The first bar is twice as wide and twice as high as the others, so it is
four times their volume and the bars carry 4, 1, 1 and 1 sevenths of the
tail. Turned at its first joint alone the tail swings as one stiff rod, so
where its weight goes is a sine and a cosine that can be written out. No
deposit is read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import sys
import tempfile
import unittest
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_tail_weight as tool
from bones import balance, chain, clear, simm, sweep, tail_weight
from bones.made_up import block

COUNT = 4
# The bars' middles are half a metre behind their joints, which are a metre apart, so the tail's own centre is this far behind the first joint.
BACK = (4 * 0.5 + 1.5 + 2.5 + 3.5) / 7
# Half the first bar's width, and half the others'.
WIDE, THIN = 0.1, 0.05
VOLUMES = np.array([0.036, 0.009, 0.009, 0.009])
FULL = np.array([90.0, 0.0, 0.0, 0.0])
HIP = np.array([0.5, 2.0, -0.2])
# One tail, a fifth of the animal.
FIFTH = {"middle": 0.2}
CLEAR: dict[str, Any] = {"meets": None, "farthest": {"share": 0.5}}


def mesh(low: tuple[float, float, float], high: tuple[float, float, float]) -> simm.Mesh:
    points, faces = block(low, high, 2)
    return simm.Mesh(points, tuple(tuple(int(corner) for corner in face) for face in faces))


def bars() -> dict[str, simm.Mesh]:
    out = {"root": mesh((0.05, -0.3, -0.3), (0.6, 0.3, 0.3))}
    for k in range(COUNT):
        half = WIDE if k == 0 else THIN
        out[f"bone_{k + 1}"] = mesh((-0.95, -half, -half), (-0.05, half, half))
    return out


def made() -> sweep.Chain:
    bones = [f"bone_{k + 1}" for k in range(COUNT)]
    centres = np.array([[-1.0 * k, 0.0, 0.0] for k in range(COUNT)])
    model = chain.model("a made-up tail", "root", bones, centres, np.stack([np.eye(3)] * COUNT), [["root"], *[[bone] for bone in bones]], 90.0)
    return sweep.chained(model, bars())


def shifted(to: Any, roll: float = 0.0) -> np.ndarray:
    """A matrix that puts the scan's frame at a place, rolled about the way the animal faces."""
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    out = np.eye(4)
    out[:3, :3] = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    out[:3, 3] = to
    return out


def surface(low: tuple[float, float, float], high: tuple[float, float, float]) -> clear.Shape:
    points, faces = block(low, high, 2)
    return clear.Shape(points, faces, np.empty((0, 3)))


# The legs stand ahead of the hip, out of the tail's way.
LEGS = {"femur": ((0.6, 0.0, -0.05), (0.7, 1.5, 0.05)), "femur_L": ((0.6, 0.0, -0.45), (0.7, 1.5, -0.35))}


def stood(roll: float = 0.0) -> tool.Animal:
    """An animal of a tonne with its weight at 0.57 forward, 1.77 up and midway between its feet's lines."""
    return tool.Animal(
        ("pelvis", "femur", "femur_L"),
        np.array([700.0, 150.0, 150.0]),
        np.array([[0.6, 2.1, -0.2], [0.5, 1.0, 0.0], [0.5, 1.0, -0.4]]),
        0,
        shifted(HIP, roll),
        HIP.copy(),
        {"ground": np.array([[0.0, 0.0], [1.2, 0.0]]), "ground2": np.array([[0.0, -0.4], [1.2, -0.4]])},
        {name: surface(*ends) for name, ends in LEGS.items()},
    )


def weighed(animal: tool.Animal | None = None) -> tool.Weighed:
    tail = made()
    return tool.Weighed(animal or stood(), tail, tail_weight.shares(VOLUMES), np.tile([-0.5, 0.0, 0.0], (COUNT, 1)))


def right(degrees: float) -> dict[str, float]:
    return {"joint_1_side": degrees}


class Hulls(unittest.TestCase):
    def test_a_blocks_hull_is_the_block(self) -> None:
        volume, centre = tail_weight.hull(block((1.0, -2.0, 0.5), (2.0, 0.0, 3.5), 3)[0])
        self.assertAlmostEqual(volume, 1.0 * 2.0 * 3.0, places=12)
        np.testing.assert_allclose(centre, [1.5, -1.0, 2.0], atol=1e-12)

    def test_a_pyramids_centre_is_not_the_middle_of_its_corners_box(self) -> None:
        volume, centre = tail_weight.hull(np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]))
        self.assertAlmostEqual(volume, 27.0 / 6.0, places=12)
        np.testing.assert_allclose(centre, [0.75, 0.75, 0.75], atol=1e-12)

    def test_a_hull_is_weighed_by_what_it_holds_and_not_by_its_corners(self) -> None:
        # A block with a pyramid on one end: the block holds 1 with its centre at 0.5, the pyramid 1 with its centre a quarter of its height of 3 past the face.
        points = np.vstack([block((0.0, -0.5, -0.5), (1.0, 0.5, 0.5), 1)[0], [[4.0, 0.0, 0.0]]])
        volume, centre = tail_weight.hull(points)
        self.assertAlmostEqual(volume, 2.0, places=12)
        np.testing.assert_allclose(centre, [(0.5 + 1.75) / 2.0, 0.0, 0.0], atol=1e-12)

    def test_what_lies_inside_changes_nothing(self) -> None:
        outer = block((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1)[0]
        volume, centre = tail_weight.hull(np.vstack([outer, [[0.9, 0.9, 0.9], [0.8, 0.9, 0.7]]]))
        self.assertAlmostEqual(volume, 1.0, places=12)
        np.testing.assert_allclose(centre, [0.5, 0.5, 0.5], atol=1e-12)


class Shares(unittest.TestCase):
    def test_each_bone_carries_its_part_of_the_volume(self) -> None:
        np.testing.assert_allclose(tail_weight.shares(VOLUMES), [4 / 7, 1 / 7, 1 / 7, 1 / 7], atol=1e-14)

    def test_a_power_leans_the_weight_towards_the_great_or_shares_it_alike(self) -> None:
        np.testing.assert_allclose(tail_weight.shares(VOLUMES, 2.0), [16 / 19, 1 / 19, 1 / 19, 1 / 19], atol=1e-14)
        np.testing.assert_allclose(tail_weight.shares(VOLUMES, 0.0), [0.25] * 4, atol=1e-14)

    def test_bones_without_a_volume_are_refused(self) -> None:
        for volumes in ([1.0, 0.0], [1.0, -1.0], [], [[1.0, 2.0]]):
            with self.subTest(volumes=volumes), self.assertRaisesRegex(ValueError, "a volume for every bone"):
                tail_weight.shares(np.array(volumes))

    def test_what_lies_behind_a_bone_leaves_the_bone_out(self) -> None:
        held = np.array([0.4, 0.3, 0.2, 0.1])
        self.assertAlmostEqual(tail_weight.behind(held, 1), 0.6)
        self.assertAlmostEqual(tail_weight.behind(held, 3), 0.1)
        self.assertAlmostEqual(tail_weight.behind(held, 0), 1.0)
        self.assertEqual(tail_weight.behind(held, 4), 0.0)
        for bone in (-1, 5):
            with self.subTest(bone=bone), self.assertRaisesRegex(ValueError, "bones 1 to 4"):
                tail_weight.behind(held, bone)

    def test_the_power_that_puts_a_share_behind_a_bone(self) -> None:
        # By volume 3/7 lie behind the first bar, and by the volume's square 3/19.
        self.assertAlmostEqual(tail_weight.leaning(VOLUMES, 1, 3 / 7), 1.0, places=9)
        self.assertAlmostEqual(tail_weight.leaning(VOLUMES, 1, 3 / 19), 2.0, places=9)

    def test_a_share_no_power_gives_is_refused(self) -> None:
        # Shared alike 3/4 lie behind the first bar, which is the most a power can put there.
        for share in (0.76, 0.0):
            with self.subTest(share=share), self.assertRaisesRegex(ValueError, "no power from nothing to 8"):
                tail_weight.leaning(VOLUMES, 1, share)


class Centres(unittest.TestCase):
    def test_at_rest_each_bones_centre_is_where_its_bar_is(self) -> None:
        got = tail_weight.places(made(), np.tile([-0.5, 0.01, 0.02], (COUNT, 1)), {})
        np.testing.assert_allclose(got, [[-0.5 - k, 0.01, 0.02] for k in range(COUNT)], atol=1e-12)

    def test_a_bones_centre_goes_with_its_bone(self) -> None:
        # The third joint a quarter turn to the right: the last two bars point to the right of the third joint.
        got = tail_weight.places(made(), np.tile([-0.5, 0.0, 0.0], (COUNT, 1)), {"joint_3_side": 90.0})
        np.testing.assert_allclose(got, [[-0.5, 0, 0], [-1.5, 0, 0], [-2.0, 0, 0.5], [-2.0, 0, 1.5]], atol=1e-12)

    def test_a_centre_for_every_bone_is_asked(self) -> None:
        with self.assertRaises(ValueError):
            tail_weight.places(made(), np.zeros((COUNT - 1, 3)), {})

    def test_the_tails_centre_is_its_bones_counted_by_what_they_carry(self) -> None:
        got = tail_weight.centre(made(), tail_weight.shares(VOLUMES), np.tile([-0.5, 0.0, 0.0], (COUNT, 1)), {})
        np.testing.assert_allclose(got, [-BACK, 0.0, 0.0], atol=1e-12)

    def test_several_things_have_one_mass_centre(self) -> None:
        total, at = tail_weight.together([1.0, 3.0], np.array([[0.0, 0.0, 4.0], [4.0, 8.0, 0.0]]))
        self.assertEqual(total, 4.0)
        np.testing.assert_allclose(at, [3.0, 6.0, 1.0], atol=1e-14)
        with self.assertRaisesRegex(ValueError, "no mass between them"):
            tail_weight.together([0.0, 0.0], np.zeros((2, 3)))

    def test_a_part_taken_off_and_put_back_changes_nothing(self) -> None:
        whole, part = np.array([1.0, 2.0, 3.0]), np.array([-5.0, 0.0, 1.0])
        left = tail_weight.without(10.0, whole, 2.0, part)
        np.testing.assert_allclose(left, [2.5, 2.5, 3.5], atol=1e-14)
        np.testing.assert_allclose(tail_weight.together([8.0, 2.0], np.array([left, part]))[1], whole, atol=1e-14)
        for heavy in (10.0, 11.0, -1.0):
            with self.subTest(part=heavy), self.assertRaisesRegex(ValueError, "weighs less than the whole"):
                tail_weight.without(10.0, whole, heavy, part)


class Published(unittest.TestCase):
    def test_the_three_tails_are_the_least_the_median_and_the_greatest(self) -> None:
        rows = [["a", "min", 1, 0.1], ["b", "min", 1, 0.4], ["c", "max", 1, 0.2], ["d", "max", 1, 0.9]]
        got = tool.tails(rows)
        self.assertEqual(tuple(got), tool.TAILS)
        np.testing.assert_allclose(list(got.values()), [0.1, 0.3, 0.9])

    def test_the_published_rows_are_four_adults_twice(self) -> None:
        rows = tool.PUBLISHED["rows"]
        self.assertEqual(sorted((row[0], row[1]) for row in rows), sorted((name, model) for name in ("Carnegie", "Sue", "Stan", "MOR") for model in ("min", "max")))
        got = tool.tails(rows)
        np.testing.assert_allclose([got[name] for name in tool.TAILS], [0.099, 0.1435, 0.221], atol=1e-12)


class Weights(unittest.TestCase):
    def test_the_animal_weighs_what_it_did_before_its_tail_was_split_out(self) -> None:
        w = weighed()
        self.assertEqual(w.total, 1000.0)
        np.testing.assert_allclose(w.weight, [0.57, 1.77, -0.2], atol=1e-12)
        for share in (0.0, 0.1, 0.4):
            with self.subTest(share=share):
                np.testing.assert_allclose(w.summed(share, {}), w.weight, atol=1e-12)

    def test_what_is_left_of_the_lump_balances_the_tail(self) -> None:
        left, at = weighed().rest_of(0.2)
        self.assertAlmostEqual(left, 500.0)
        # 700 kg at 0.6 are 200 kg at the tail's centre and 500 kg somewhere ahead.
        np.testing.assert_allclose(at, [(700 * 0.6 - 200 * (0.5 - BACK)) / 500, (700 * 2.1 - 200 * 2.0) / 500, -0.2], atol=1e-12)

    def test_the_animals_weight_goes_the_tails_way_by_the_tails_share(self) -> None:
        w = weighed()
        for degrees in (30.0, 90.0):
            c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            way = BACK * np.array([1 - c, 0.0, s])
            with self.subTest(degrees=degrees):
                np.testing.assert_allclose(w.tail_at(right(degrees)) - w.tail_at({}), way, atol=1e-12)
                np.testing.assert_allclose(w.summed(0.2, right(degrees)) - w.weight, 0.2 * way, atol=1e-12)

    def test_a_scan_that_lies_rolled_swings_its_tail_rolled(self) -> None:
        w = weighed(stood(roll=30.0))
        # To the scan's right is half down in the ground's frame, and the rest to the right.
        np.testing.assert_allclose(w.tail_at(right(90.0)) - w.tail_at({}), BACK * np.array([1.0, -0.5, math.sqrt(0.75)]), atol=1e-12)
        np.testing.assert_allclose(w.summed(0.2, right(90.0)) - w.weight, 0.2 * BACK * np.array([1.0, -0.5, math.sqrt(0.75)]), atol=1e-12)


class Ended(unittest.TestCase):
    def test_the_lowest_corner_is_the_tails_and_not_the_hips(self) -> None:
        w = weighed()
        self.assertAlmostEqual(tool.lowest(w, {}), 2.0 - WIDE, places=12)
        self.assertAlmostEqual(tool.lowest(w, {"joint_1_down": 90.0}), 2.0 - 3.95, places=12)

    def test_a_vertebra_and_the_leg_it_crosses_are_named(self) -> None:
        # A post beside the hip, where the third bar comes to lie when the tail points to the right.
        post = replace(stood(), legs={**stood().legs, "femur": surface((0.48, 0.0, 2.3), (0.52, 2.5, 2.35))})
        self.assertEqual(tool.against(weighed(post), {}), [])
        self.assertEqual(tool.against(weighed(post), right(90.0)), [(3, "femur")])
        self.assertEqual(tool.against(weighed(post), right(-90.0)), [])

    def test_with_nothing_in_the_way_the_joints_end_it(self) -> None:
        self.assertEqual(tool.stopped(weighed(), "right", FULL, CLEAR), (1.0, tool.LIMIT, None))

    def test_its_own_bones_end_it_where_the_swing_study_found_them_clear_to(self) -> None:
        told = {**CLEAR, "meets": {"clear_to_share": 0.62, "share": 0.63}}
        self.assertEqual(tool.stopped(weighed(), "right", FULL, told), (0.62, tool.OWN, None))

    def test_the_ground_ends_it_at_the_last_share_found_above_it(self) -> None:
        until, by, leg = tool.stopped(weighed(), "down", FULL, CLEAR)
        self.assertEqual((by, leg), (tool.GROUND, None))
        # The last bar's lower corner, 3.95 behind the joint and 0.05 under it, is two metres down.
        angle = math.degrees(math.asin(2.0 / math.hypot(3.95, THIN)) - math.atan2(THIN, 3.95))
        self.assertLessEqual(until * 90.0, angle)
        self.assertGreater(until * 90.0, angle - 0.001 * 90.0)

    def test_whichever_comes_first_ends_it(self) -> None:
        for clear_to, by in ((0.2, tool.OWN), (0.9, tool.GROUND)):
            with self.subTest(clear_to=clear_to):
                got = tool.stopped(weighed(), "down", FULL, {**CLEAR, "meets": {"clear_to_share": clear_to}})
                self.assertEqual(got[1], by)

    def test_a_leg_ends_it_and_is_named(self) -> None:
        # A post level with the hip, 45° round to the right: the third bar's side comes to it a little before.
        post = replace(stood(), legs={"tibia": surface((0.5 - 1.81, 1.5, -0.2 + 1.77), (0.5 - 1.77, 2.5, -0.2 + 1.81))})
        until, by, leg = tool.stopped(weighed(post), "right", FULL, CLEAR)
        self.assertEqual((by, leg), (tool.LEG, [(3, "tibia")]))
        self.assertEqual(tool.against(weighed(post), right(until * 90.0)), [])
        self.assertTrue(tool.against(weighed(post), right((until + 0.001) * 90.0)))
        self.assertTrue(43.0 < until * 90.0 < 45.0)
        # Behind what ends the swing sooner a leg is not asked for.
        self.assertEqual(tool.stopped(weighed(post), "right", FULL, {**CLEAR, "meets": {"clear_to_share": 0.3}}), (0.3, tool.OWN, None))


class Swings(unittest.TestCase):
    def test_a_swing_tells_each_of_its_poses(self) -> None:
        got, path = tool.swing(weighed(), "right", FULL, FIFTH, CLEAR, (1.0, tool.LIMIT))
        self.assertEqual(path.shape, (101, 4))
        for name, share in (("stopped", 1.0), ("farthest", 1.0), ("quarter_turn", 1.0), ("tip_farthest", 0.5)):
            c, s = math.cos(math.radians(90 * share)), math.sin(math.radians(90 * share))
            with self.subTest(pose=name):
                self.assertAlmostEqual(got[name]["share"], share)
                self.assertAlmostEqual(got[name]["turned_deg"], 90.0 * share)
                np.testing.assert_allclose(got[name]["tail_moved_m"], BACK * np.array([1 - c, 0, s]), atol=1e-12)
                np.testing.assert_allclose(got[name]["weight_moved_m"]["middle"], 0.2 * BACK * np.array([1 - c, 0, s]), atol=1e-12)
        self.assertEqual((got["turned_deg"], got["stopped"]["by"]), (90.0, tool.LIMIT))

    def test_the_turn_told_is_every_joints_together(self) -> None:
        got = tool.at_share(weighed(), "right", np.array([30.0, 10.0, 0.0, 6.0]), 0.5, {"one": 1.0})
        self.assertAlmostEqual(got["turned_deg"], 23.0, places=12)

    def test_the_path_ends_where_the_swing_does_and_nothing_past_it_is_told(self) -> None:
        got, path = tool.swing(weighed(), "right", FULL, FIFTH, CLEAR, (0.4567, tool.OWN))
        np.testing.assert_allclose(path[:, 0], [*np.arange(46) / 100, 0.4567], atol=1e-12)
        np.testing.assert_allclose(path[:, 3], BACK * np.sin(np.radians(90.0 * path[:, 0])), atol=1e-12)
        self.assertEqual((got["farthest"]["share"], got["stopped"]["share"], got["stopped"]["by"]), (0.4567, 0.4567, tool.OWN))
        self.assertIsNone(got["quarter_turn"])
        self.assertIsNone(got["tip_farthest"])

    def test_an_end_at_one_of_the_shares_tried_is_written_once(self) -> None:
        path = tool.swing(weighed(), "right", FULL, FIFTH, CLEAR, (0.25, tool.OWN))[1]
        np.testing.assert_allclose(path[:, 0], np.arange(26) / 100, atol=1e-12)

    def test_farthest_is_by_the_ways_own_axis(self) -> None:
        # Turned half round at the first joint the tail is farthest to the side a quarter of the way there, and ends farthest forward.
        got = tool.swing(weighed(), "right", np.array([80.0, 80.0, 20.0, 0.0]), FIFTH, CLEAR, (1.0, tool.LIMIT))[0]
        path = tool.swing(weighed(), "right", np.array([80.0, 80.0, 20.0, 0.0]), FIFTH, CLEAR, (1.0, tool.LIMIT))[1]
        self.assertAlmostEqual(got["farthest"]["tail_moved_m"][2], float(path[:, 3].max()), places=12)
        self.assertLess(got["farthest"]["share"], 1.0)
        down = tool.swing(weighed(), "down", FULL, FIFTH, CLEAR, (0.3, tool.GROUND))[0]
        self.assertAlmostEqual(down["farthest"]["tail_moved_m"][1], -BACK * math.sin(math.radians(27.0)), places=12)

    def test_the_weight_leaves_the_feet_once_it_is_past_a_line(self) -> None:
        # The line is 0.2 to the side and the weight goes 0.2 of the tail's way.
        angle = math.degrees(math.asin(0.2 / (0.2 * BACK)))
        got = tool.swing(weighed(), "right", FULL, {"light": 0.05, **FIFTH}, CLEAR, (1.0, tool.LIMIT))[0]["leaves_feet"]
        self.assertIsNone(got["light"])
        self.assertAlmostEqual(got["middle"]["share"], math.ceil(angle / 0.9) / 100, places=12)
        self.assertAlmostEqual(got["middle"]["turned_deg"], math.ceil(angle / 0.9) * 0.9, places=9)

    def test_the_weight_can_leave_the_feet_ahead(self) -> None:
        # Feet that end 0.1 ahead of the weight: it leaves them forward before it leaves them to the side.
        short = replace(stood(), feet={"ground": np.array([[0.0, 0.8], [0.67, 0.8]]), "ground2": np.array([[0.0, -1.2], [0.67, -1.2]])})
        got = tool.swing(weighed(short), "right", FULL, FIFTH, CLEAR, (1.0, tool.LIMIT))[0]["leaves_feet"]["middle"]
        angle = math.degrees(math.acos(1 - 0.1 / (0.2 * BACK)))
        self.assertAlmostEqual(got["share"], math.ceil(angle / 0.9) / 100, places=12)

    def test_over_one_foot(self) -> None:
        path = tool.swing(weighed(), "left", FULL, FIFTH, CLEAR, (1.0, tool.LIMIT))[1]
        got = tool.one_foot(0.2, path, FULL, {"light": 0.05, **FIFTH})
        self.assertIsNone(got["light"])
        angle = math.degrees(math.asin(0.2 / (0.2 * BACK)))
        share = math.ceil(angle / 0.9) / 100
        self.assertAlmostEqual(got["middle"]["share"], share, places=12)
        self.assertAlmostEqual(got["middle"]["turned_deg"], 90 * share, places=9)
        self.assertAlmostEqual(got["middle"]["forward_m"], 0.2 * BACK * (1 - math.cos(math.radians(90 * share))), places=12)


# The made-up limits: the first joint alone turns, and the least goes 60° and the greatest 90°.
# The steeper tail is asked for behind a bone the made-up tail has.
LEANING = {**tool.STEEPER, "share": 3 / 19, "behind": 1}
OWN = {name: {"least": FULL * (2 / 3), "mean": FULL * (8 / 9), "most": FULL} for name in ("right", "left", "down", "up")}
TOLD = {"ways": {name: {row: {**CLEAR, "turned_deg": float(own[row].sum())} for row in own} for name, own in OWN.items()}}
WALKED: dict[str, Any] = {
    "version": "bones-v11",
    "source": {"tail": {"sha256": "tt"}, "leg": {"sha256": "ll"}},
    "hips": {"mass_centre": {"midline": -0.2}},
    "cases": {"wide_midline": {"carried_m": 0.5, "feet": {"pes_m": [0.0, 1.2], "lines_z": {"ground": 0.0, "ground2": -0.4}}}},
}


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with mock.patch.object(tool, "STEEPER", LEANING):
            cls.found = tool.study(stood(), made(), OWN, TOLD, WALKED)

    def test_it_tells_the_animal_the_tail_and_what_is_left(self) -> None:
        found = self.found
        self.assertEqual(
            list(found),
            ["plan", "published", "animal", "tail", "rest_of_body", "no_tail", "ways", "one_foot", "carried", "steeper", "two_ways_within_m"],
        )
        self.assertEqual((found["animal"]["total_kg"], found["animal"]["lump_kg"]), (1000.0, 700.0))
        self.assertAlmostEqual(found["animal"]["weight_ahead_of_hips_m"], 0.07, places=12)
        self.assertAlmostEqual(found["animal"]["inside_m"], 0.2, places=12)
        self.assertAlmostEqual(found["tail"]["behind_hips_m"], BACK, places=12)
        self.assertAlmostEqual(found["tail"]["hulls_m3"], 0.063, places=12)
        self.assertAlmostEqual(found["tail"]["behind_thirteenth"], 3 / 7, places=12)
        np.testing.assert_allclose(found["tail"]["held"], [[4 / 7, -0.5, 0, 0], *[[1 / 7, -0.5, 0, 0]] * 3], atol=1e-12)
        self.assertAlmostEqual(found["tail"]["tails"]["middle"]["kg"], 143.5, places=9)
        for name, share in (("light", 0.099), ("middle", 0.1435), ("heavy", 0.221)):
            with self.subTest(tail=name):
                left = 700 - 1000 * share
                self.assertAlmostEqual(found["rest_of_body"][name]["kg"], left, places=9)
                self.assertAlmostEqual(found["rest_of_body"][name]["ahead_of_hips_m"], (700 * 0.1 + 1000 * share * BACK) / left, places=12)
                np.testing.assert_allclose(found["rest_of_body"][name]["centre"], [0.5 + (70 + 1000 * share * BACK) / left, (700 * 2.1 - 1000 * share * 2.0) / left, -0.2], atol=1e-12)
                # The rest of the animal without its tail: its weight falls ahead by the tail's share of the way between the two.
                ahead = (0.57 - share * (0.5 - BACK)) / (1 - share)
                self.assertAlmostEqual(found["no_tail"][name]["weight"][0], ahead, places=12)
                self.assertAlmostEqual(found["no_tail"][name]["moved_m"], ahead - 0.57, places=12)
                self.assertAlmostEqual(found["no_tail"][name]["ahead_of_feet_m"], ahead - 1.2, places=12)

    def test_each_way_and_row_is_the_swing_as_far_as_it_goes(self) -> None:
        found = self.found
        self.assertEqual(list(found["ways"]), ["right", "left", "down", "up"])
        w = weighed()
        for name, way in found["ways"].items():
            for row in ("least", "mean", "most"):
                with self.subTest(way=name, row=row):
                    until, by, _ = tool.stopped(w, name, OWN[name][row], CLEAR)
                    self.assertEqual((way[row]["stopped"]["share"], way[row]["stopped"]["by"], way[row]["leg"]), (until, by, None))
                    self.assertEqual(by, tool.GROUND if name == "down" else tool.LIMIT)
        self.assertEqual([found["ways"][name]["reach_along"] for name in found["ways"]], ["right", "right", "up", "up"])
        self.assertIsNone(found["ways"]["right"]["mean"]["quarter_turn"])
        self.assertAlmostEqual(found["ways"]["right"]["most"]["quarter_turn"]["share"], 1.0, places=12)

    def test_the_path_written_is_every_fifth_share_and_the_end(self) -> None:
        path = np.array(self.found["ways"]["left"]["tail_path"])
        np.testing.assert_allclose(path[:, 0], np.arange(21) / 20, atol=1e-12)
        np.testing.assert_allclose(path[:, 3], -BACK * np.sin(np.radians(80.0 * path[:, 0])), atol=1e-12)
        down = np.array(self.found["ways"]["down"]["tail_path"])
        self.assertEqual(down[-1, 0], self.found["ways"]["down"]["mean"]["stopped"]["share"])

    def test_the_feet_asked_for_are_the_walks_and_the_tracks(self) -> None:
        feet = self.found["one_foot"]
        np.testing.assert_allclose([one["lines_apart_m"] for one in feet], [0.4, 0.25, 0.16, 0.08], atol=1e-12)
        np.testing.assert_allclose([one["needs_m"] for one in feet], [0.2, 0.125, 0.08, 0.04], atol=1e-12)
        # At the mean limits the first joint goes 80°, so the middle tail takes the weight 0.1435 of 1.3364 to the side: 0.1918.
        self.assertIsNone(feet[0]["right"]["middle"])
        self.assertIsNotNone(feet[0]["right"]["heavy"])
        angle = math.degrees(math.asin(0.125 / (0.1435 * BACK)))
        for side in ("right", "left"):
            self.assertAlmostEqual(feet[1][side]["middle"]["share"], math.ceil(angle / 0.8) / 100, places=12)

    def test_what_the_pelvis_still_has_to_be_carried(self) -> None:
        carried = self.found["carried"]
        self.assertAlmostEqual(carried["weight_follows"], 0.8, places=12)
        self.assertEqual(carried["pelvis_m"], 0.5)
        most = BACK * math.sin(math.radians(80.0))
        self.assertAlmostEqual(carried["with_tail_m"]["light"], 2 * (0.2 - 0.099 * most) / 0.8, places=12)
        self.assertAlmostEqual(carried["with_tail_m"]["middle"], 2 * (0.2 - 0.1435 * most) / 0.8, places=12)
        # The heavy tail goes past the foot, which does not ask the pelvis back the other way.
        self.assertEqual(carried["with_tail_m"]["heavy"], 0.0)

    def test_a_swing_that_turns_back_and_a_foot_that_reaches_less_far(self) -> None:
        # The first joint goes to 90° and the second to 60°, past where the weight is farthest out, and the left foot ends 0.2 m behind the right one.
        own = {name: {**rows, "mean": np.array([90.0, 60.0, 0.0, 0.0])} for name, rows in OWN.items()}
        # The first bar carries 4/7 at its half, and the other three 3/7 a metre and a half past its end.
        side = [5 / 7 * math.sin(math.radians(0.9 * k)) + 9 / 14 * math.sin(math.radians(1.5 * k)) for k in range(101)]
        self.assertGreater(max(side), side[-1] + 0.1)
        animal = dataclasses.replace(stood(), feet={"ground": np.array([[0.1, 0.0], [1.2, 0.0]]), "ground2": np.array([[0.1, -0.4], [1.0, -0.4]])})
        with mock.patch.object(tool, "STEEPER", LEANING):
            found = tool.study(animal, made(), own, TOLD, WALKED)
        self.assertAlmostEqual(found["carried"]["with_tail_m"]["light"], 2 * (0.2 - 0.099 * max(side)) / 0.8, places=12)
        self.assertAlmostEqual(found["no_tail"]["light"]["ahead_of_feet_m"], found["no_tail"]["light"]["weight"][0] - 1.2, places=12)

    def test_the_steeper_tail_is_the_middle_one_with_more_of_it_near_the_hip(self) -> None:
        steeper = self.found["steeper"]
        self.assertAlmostEqual(steeper["power"], 2.0, places=9)
        near = (16 * 0.5 + 1.5 + 2.5 + 3.5) / 19
        self.assertAlmostEqual(steeper["behind_hips_m"], near, places=9)
        self.assertEqual(list(steeper["ways"]), ["right", "left", "down", "up"])
        got = steeper["ways"]["right"]["farthest"]["weight_moved_m"]
        self.assertEqual(list(got), ["middle"])
        self.assertAlmostEqual(got["middle"][2], 0.1435 * near * math.sin(math.radians(80.0)), places=9)

    def test_two_ways_that_differ_are_refused(self) -> None:
        def off(self: tool.Weighed, share: float, turns: Mapping[str, float]) -> np.ndarray:
            return self.weight + share * (self.tail_at(turns) - self.tail_at({})) + 2e-9

        with (
            mock.patch.object(tool, "STEEPER", LEANING),
            mock.patch.object(tool.Weighed, "summed", off),
            self.assertRaisesRegex(SystemExit, "two ways of finding the weight are 2.00e-09 m apart"),
        ):
            tool.study(stood(), made(), OWN, TOLD, WALKED)


SOURCE = {"what": "made up", "doi": "none", "paper": "none", "file": "made.zip", "bytes": 1, "licence": {"datacite": "none"}}


def filmed() -> dict[str, Any]:
    """The walks' poses: two walks, of which the second is the stance's, and in its first frame the animal of `stood`."""
    order = ["femur", "pelvis", "femur_L"]
    places = {"femur": [0.5, 2.0, 0.0], "pelvis": [0.4, 1.9, -0.1], "femur_L": [0.5, 2.0, -0.4]}
    first = np.stack([shifted(places[name]) for name in order])
    second = np.stack([shifted(np.array(places[name]) + 1.0) for name in order])
    return {
        "segments": np.array(order),
        "pelvis": np.array(["pelvis"]),
        "walks": np.array(["file", tool.STANCE]),
        "scan_to_pelvis": shifted([0.1, 0.1, -0.1]),
        "file.world": np.stack([second, second]),
        f"{tool.STANCE}.world": np.stack([first, second]),
        f"{tool.STANCE}.weight": np.array([[0.57, 1.77, -0.2], [9.0, 9.0, 9.0]]),
    }


def handed(film: Mapping[str, Any]) -> dict[str, Any]:
    """The legs' bones in their own segments' frames, marked with the poses they were handed over with."""
    out: dict[str, Any] = {"parts": np.array(["femur", "femur_L"]), "marked": np.array(clear.marked(film, ["file", tool.STANCE]))}
    for name, (low, high) in LEGS.items():
        points, faces = block(low, high, 2)
        out[f"shape.{name}.corners"] = points - np.array([0.5, 2.0, 0.0 if name == "femur" else -0.4])
        out[f"shape.{name}.faces"] = faces.astype(np.int32)
    return out


# The pelvis's centre is off to one side in the file, and is put at the midline the walk's table gives, in the pelvis's own frame.
WEIGHED: dict[str, Any] = {
    "version": "bones-v4",
    "source": {**SOURCE, "what": "made-up legs", "sha256": "ll"},
    "weight": {
        "segments": {
            "pelvis": {"mass_kg": 700.0, "centre": [0.2, 0.2, 5.0]},
            "femur": {"mass_kg": 150.0, "centre": [0.0, -1.0, 0.0]},
            "femur_L": {"mass_kg": 150.0, "centre": [0.0, -1.0, 0.0]},
        }
    },
}
STANDS = {**WALKED, "hips": {"mass_centre": {"midline": -0.1}}}


class Standing(unittest.TestCase):
    def test_the_first_frame_of_the_stances_walk_is_read(self) -> None:
        film = filmed()
        got, wanted = tool.standing(film, handed(film), WEIGHED, STANDS), stood()
        self.assertEqual((got.names, got.pelvis), (wanted.names, wanted.pelvis))
        for name in ("masses", "at", "seat", "hips"):
            with self.subTest(what=name):
                np.testing.assert_allclose(getattr(got, name), getattr(wanted, name), atol=1e-12)
        self.assertEqual(list(got.feet), list(wanted.feet))
        self.assertEqual(list(got.legs), list(wanted.legs))
        for foot in got.feet:
            np.testing.assert_allclose(got.feet[foot], wanted.feet[foot], atol=1e-12)
        for part in got.legs:
            np.testing.assert_allclose(got.legs[part].corners, wanted.legs[part].corners, atol=1e-12)
            np.testing.assert_array_equal(got.legs[part].faces, wanted.legs[part].faces)

    def test_another_walks_first_frame_is_read_when_it_is_asked_for(self) -> None:
        film = filmed()
        film["file.weight"] = film[f"{tool.STANCE}.weight"] + 1.0
        first, other = tool.standing(film, handed(film), WEIGHED, STANDS), tool.standing(film, handed(film), WEIGHED, STANDS, "file")
        np.testing.assert_allclose(other.at - first.at, 1.0, atol=1e-12)
        np.testing.assert_allclose(other.hips - first.hips, 1.0, atol=1e-12)

    def test_a_pose_that_weighs_otherwise_is_refused(self) -> None:
        film = filmed()
        for by, refused in ((0.5e-6, False), (2e-6, True)):
            film[f"{tool.STANCE}.weight"][0, 1] = 1.77 + by
            with self.subTest(by=by):
                if refused:
                    with self.assertRaisesRegex(SystemExit, "does not weigh what the walking study found"):
                        tool.standing(film, handed(film), WEIGHED, STANDS)
                else:
                    tool.standing(film, handed(film), WEIGHED, STANDS)

    def test_legs_of_other_poses_are_refused(self) -> None:
        film = filmed()
        legs = handed(film)
        film["file.world"][0, 0, 0, 3] += 1e-9
        with self.assertRaisesRegex(SystemExit, "not handed over with these poses"):
            tool.standing(film, legs, WEIGHED, STANDS)


class Main(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        patched = mock.patch.object(tool, "STEEPER", LEANING)
        patched.start()
        cls.addClassCleanup(patched.stop)
        centres = np.array([[-1.0 * k, 0.0, 0.0] for k in range(COUNT)])
        holds = [["root"], *[[f"bone_{k + 1}"] for k in range(COUNT)]]
        starts, meshes = chain.origins(centres), bars()
        shapes: dict[str, Any] = {"centres": centres, "axes": np.stack([np.eye(3)] * COUNT), "allow": np.array(30.0), "holds": np.array(json.dumps(holds))}
        for index, held in enumerate(holds):
            for bone in held:
                shapes[f"{bone}.points"] = np.asarray(meshes[bone].points) + starts[index]
                shapes[f"{bone}.faces"] = np.array(meshes[bone].faces)
        np.savez(cls.root / "tail.npz", **shapes)
        film = filmed()
        np.savez(cls.root / "film.npz", **film)
        np.savez(cls.root / "legs.npz", **handed(film))
        # The least, the mean and the greatest limit of each joint, one row a joint as the bending studies write them. No joint may be turned more than its cap.
        cls.own = {name: {row: np.array([30.0 if row == "least" else 35.0 if row == "mean" else 40.0, 0.0, 0.0, 0.0]) for row in ("least", "mean", "most")} for name in OWN}
        rows = {name: [[float(own["least"][k]), float(own["mean"][k]), float(own["most"][k]), 8, 0, 0, 0] for k in range(COUNT)] for name, own in cls.own.items()}
        cls.told = {name: {row: {**CLEAR, "turned_deg": float(own[row].sum())} for row in own} for name, own in cls.own.items()}
        both = {"tail": {"sha256": "tt"}, "leg": {"sha256": "ll"}}
        cls.tables = {
            "joints": {"version": "bones-v6", "source": {"tail": {**SOURCE, "sha256": "tt"}}, "joints": [[*centre.tolist(), 0.0] for centre in centres], "model": {"allow_deg": 30.0}},
            "sides": {"version": "bones-v7", "source": {"tail": {"sha256": "tt"}}, "with_chevrons": {way: rows[way] for way in ("right", "left")}},
            "ups": {"version": "bones-v8", "source": {"tail": {"sha256": "tt"}}, "with_chevrons": {way: rows[way] for way in ("down", "up")}},
            "swung": {"version": "bones-v14", "source": both, "ways": cls.told},
            "weighed": WEIGHED,
            "walked": STANDS,
        }
        for name, table in cls.tables.items():
            (cls.root / f"{name}.json").write_text(json.dumps(table), encoding="utf-8")
        files = [word for name, one in (("shapes", "tail"), ("film", "film"), ("legs", "legs")) for word in (f"--{name}", str(cls.root / f"{one}.npz"))]
        cls.asked = [*files, *[word for name in cls.tables for word in (f"--{name}", str(cls.root / f"{name}.json"))]]
        cls.out = cls.root / "out" / "weight.json"
        cls.said = cls.run_it(["--out", str(cls.out)])

    @classmethod
    def run_it(cls, more: list[str], asked: list[str] | None = None) -> str:
        heard = io.StringIO()
        with contextlib.redirect_stdout(heard):
            tool.main([*(cls.asked if asked is None else asked), *more])
        return heard.getvalue()

    def swapped(self, name: str, table: dict[str, Any]) -> list[str]:
        other = self.root / f"other-{name}.json"
        other.write_text(json.dumps(table), encoding="utf-8")
        return [str(other) if one == str(self.root / f"{name}.json") else one for one in self.asked]

    def test_the_table_says_where_it_came_from(self) -> None:
        text = self.out.read_text(encoding="utf-8")
        table = json.loads(text)
        self.assertEqual(list(table)[:4], ["about", "version", "source", "plan"])
        self.assertEqual((table["version"], table["about"]), ("bones-v15", tool.ABOUT))
        self.assertEqual(table["source"]["tail"], {**SOURCE, "sha256": "tt"})
        self.assertEqual(table["source"]["leg"], {**SOURCE, "what": "made-up legs", "sha256": "ll"})
        self.assertEqual(
            table["source"]["tables"],
            {"joints": "bones-v6", "sides": "bones-v7", "ups": "bones-v8", "swung": "bones-v14", "weighed": "bones-v4", "walked": "bones-v11"},
        )
        self.assertEqual((table["source"]["shapes"], table["source"]["stance"]), ("tail.npz", "film.npz, the first frame of wide_midline.0"))
        self.assertTrue(text.endswith("\n"))

    def test_what_is_written_is_the_study_of_what_was_handed_over(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        found = tool.study(stood(), made(), self.own, {"ways": self.told}, STANDS)
        self.assertIsNone(tool.differing({key: table[key] for key in found}, json.loads(tool.dump(tool.tidy(found, tool.WRITTEN))), within=1e-6))
        self.assertEqual(tool.WRITTEN, 6)

    def test_what_is_said_is_what_was_found(self) -> None:
        table = json.loads(self.out.read_text(encoding="utf-8"))
        most = 0.1435 * BACK * math.sin(math.radians(35.0))
        # 143.5 kg, which rounds either way.
        self.assertRegex(self.said, "a tail of 14[34] kg in an animal of 1000 kg")
        self.assertIn(f"with no tail the weight falls {table['no_tail']['middle']['ahead_of_feet_m']:.2f} m ahead of the feet", self.said)
        self.assertIn(f"has its own weight {BACK:.2f} m behind the hips", self.said)
        self.assertIn(f"takes the animal's weight {most:.3f} m to the right and {most:.3f} m to the left, where one foot is 0.200 m away", self.said)

    def test_a_saved_table_is_verified_and_a_changed_one_is_not(self) -> None:
        before = self.out.read_bytes()
        found = tool.study(stood(), made(), self.own, {"ways": self.told}, STANDS)
        self.assertIn("agrees with weight.json", self.run_it(["--out", str(self.out), "--verify"]))
        self.assertEqual(self.out.read_bytes(), before)
        with mock.patch.object(tool, "study", return_value=found):
            for by, refused in ((1.0001, True), (1.0000001, False)):
                table = json.loads(before)
                table["ways"]["left"]["most"]["farthest"]["tail_moved_m"][2] *= by
                other = self.root / "other.json"
                other.write_text(json.dumps(table), encoding="utf-8")
                with self.subTest(by=by):
                    if refused:
                        with self.assertRaisesRegex(SystemExit, r"the saved table is not what was found: ways\.left\.most\.farthest\.tail_moved_m"):
                            self.run_it(["--out", str(other), "--verify"])
                    else:
                        self.assertIn("agrees with other.json", self.run_it(["--out", str(other), "--verify"]))
                    # A table that is verified is left as it was.
                    self.assertEqual(json.loads(other.read_text(encoding="utf-8")), table)

    def test_tables_of_other_archives_are_refused(self) -> None:
        cases = [(name, "tail", "the archive the tail's joints were found in") for name in ("sides", "ups", "swung", "walked")]
        for name, which, said in [*cases, *[(name, "leg", "the archive the balance study weighed") for name in ("swung", "walked")]]:
            other = json.loads(json.dumps(self.tables[name]))
            other["source"][which]["sha256"] = "zz"
            with self.subTest(table=name, archive=which), self.assertRaisesRegex(SystemExit, f"the {name} table was not written from {said}"):
                self.run_it(["--out", str(self.root / "no.json")], self.swapped(name, other))
        self.assertFalse((self.root / "no.json").exists())

    def test_a_swing_made_with_other_limits_is_refused(self) -> None:
        other = json.loads(json.dumps(self.tables["swung"]))
        other["ways"]["up"]["most"]["turned_deg"] += 0.02
        with self.assertRaisesRegex(SystemExit, "the swung table's up swing by the most limits was not made with the limits handed over"):
            self.run_it(["--out", str(self.root / "no.json")], self.swapped("swung", other))


class Feet(unittest.TestCase):
    def test_the_margin_is_to_the_nearest_edge_of_what_the_feet_touch(self) -> None:
        animal = stood()
        outline = balance.outline(np.concatenate(list(animal.feet.values())))
        self.assertAlmostEqual(balance.within(tool.flat(np.array([0.57, 1.77, -0.2])), outline), 0.2, places=12)
        self.assertEqual(tool.flat(np.array([1.0, 2.0, 3.0])), (1.0, 3.0))


if __name__ == "__main__":
    unittest.main()
