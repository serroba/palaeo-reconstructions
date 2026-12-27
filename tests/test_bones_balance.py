"""Tests for weighing a jointed model and saying where its weight falls, on a made-up pair of legs."""

from __future__ import annotations

import itertools
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_balance
import bones_stand
from bones import balance, made_up, simm, stand
from bones.made_up import HEAVY, PAIR

MODEL = simm.read_joints(HEAVY)
REST = simm.placed(MODEL, None, "floor")
PLANTS = {"floor": REST["floor"], "floor_L": REST["floor_L"]}
SIDEWAYS = ("roll", "knee_varus", "hip_abduction", "hip_rotation")
STANCE = bones_stand.stance(MODEL, moved="hips", planted=("floor", "floor_L"), stands_in="floor", fold=("hip_extension", "knee_angle", "ankle_angle"), sideways=SIDEWAYS)
TOES = {"floor": ("sole", "ankle"), "floor_L": ("sole_L", "ankle_L")}
SCALES = bones_balance.scales(MODEL, TOES, "ankle_angle", "floor", STANCE)
HINGES = ("ankle_angle", "knee_angle")
AHEAD = (1.0, 0.0, 0.0)


def anywhere(seed: int) -> dict[str, float]:
    random = np.random.default_rng(seed)
    return {name: float(random.uniform(told.low, told.high)) for name, told in MODEL.coordinates.items()}


def lowered(by: tuple[float, float, float] = (0.05, -0.2, 0.0)) -> np.ndarray:
    return stand.moved(STANCE.rest, by, 0.0, 0.0, 0.0, STANCE.pivot)


def grid(count: int = 9) -> bones_balance.Scouts:
    steps = [np.linspace(MODEL.coordinates[name].low, MODEL.coordinates[name].high, count) for name in HINGES]
    return bones_balance.level(SCALES, HINGES, list(itertools.product(*steps)))


class ReaderTest(unittest.TestCase):
    def test_a_segments_mass_and_mass_centre_are_read(self) -> None:
        self.assertEqual(MODEL.segments["hips"].mass, 60.0)
        self.assertEqual(MODEL.segments["hips"].centre, (0.3, -0.1, 0.0))
        self.assertEqual(MODEL.segments["thigh_L"].centre, (0.02, -0.5, -0.01))

    def test_a_segment_that_gives_none_has_no_mass_and_its_centre_at_its_origin(self) -> None:
        bare = simm.read_joints(PAIR)
        self.assertEqual(bare.segments["hips"].mass, 0.0)
        self.assertEqual(bare.segments["hips"].centre, (0.0, 0.0, 0.0))
        self.assertEqual(MODEL.segments["floor"].centre, (0.0, 0.0, 0.0))

    def test_a_mass_centre_that_is_not_three_numbers_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "hips gives its mass centre 2 numbers"):
            simm.read_joints(PAIR.replace("beginsegment hips\n", "beginsegment hips\nmasscenter 0.1 0.2\n"))

    def test_a_weight_is_written_only_into_a_segment_that_is_there(self) -> None:
        with self.assertRaisesRegex(ValueError, "nose is not a segment"):
            made_up.weighing(PAIR, {"nose": (1.0, (0.0, 0.0, 0.0))})


class WeighedTest(unittest.TestCase):
    def test_the_whole_is_the_sum_and_its_centre_the_mean_by_mass(self) -> None:
        total, centre = balance.weighed(MODEL, REST)
        self.assertEqual(total, 84.0)
        by_hand = np.zeros(3)
        for name, mass, own in (("hips", 60.0, (0.3, -0.1, 0.0)), ("thigh", 8.0, (0.02, -0.5, 0.01)), ("thigh_L", 8.0, (0.02, -0.5, -0.01))):
            by_hand += mass * (REST[name][:3, :3] @ np.array(own) + REST[name][:3, 3])
        for name in ("shin", "shin_L"):
            by_hand += 3.0 * (REST[name][:3, :3] @ np.array([0.01, 0.6, 0.0]) + REST[name][:3, 3])
        for name in ("foot", "foot_L"):
            by_hand += 1.0 * (REST[name][:3, :3] @ np.array([0.2, 0.0, 0.0]) + REST[name][:3, 3])
        np.testing.assert_allclose(centre, by_hand / 84.0, atol=1e-12)

    def test_the_centre_goes_with_the_model_whatever_it_is_read_from(self) -> None:
        for seed in range(8):
            values = anywhere(seed)
            from_floor = balance.weighed(MODEL, simm.placed(MODEL, values, "floor"))[1]
            from_hips = balance.weighed(MODEL, simm.placed(MODEL, values, "hips"))[1]
            hips = simm.placed(MODEL, values, "floor")["hips"]
            np.testing.assert_allclose(from_floor, hips[:3, :3] @ from_hips + hips[:3, 3], atol=1e-12)

    def test_only_what_is_placed_is_weighed(self) -> None:
        total, centre = balance.weighed(MODEL, {"hips": REST["hips"]})
        self.assertEqual(total, 60.0)
        np.testing.assert_allclose(centre, REST["hips"][:3, :3] @ np.array([0.3, -0.1, 0.0]) + REST["hips"][:3, 3], atol=1e-12)

    def test_a_model_with_no_mass_has_no_mass_centre(self) -> None:
        bare = simm.read_joints(PAIR)
        with self.assertRaisesRegex(ValueError, "no mass"):
            balance.weighed(bare, simm.placed(bare, None, "floor"))


class MomentTest(unittest.TestCase):
    def test_what_a_leg_carries_is_named_from_the_hips_down(self) -> None:
        load = balance.carried(MODEL, "hips", "floor_L")
        self.assertEqual([one.name for one, _ in load], ["thigh_L", "shin_L", "foot_L", "floor_L"])
        self.assertEqual([(joint.name, forward) for _, (joint, forward) in load], [("hip_L", False), ("knee_L", False), ("ankle_L", False), ("sole_L", False)])

    def test_the_moment_is_mass_times_distance_as_the_reader_places_the_leg(self) -> None:
        for seed, foot, along in itertools.product(range(5), ("floor", "floor_L"), (AHEAD, (0.0, 0.0, 1.0), (0.3, -0.5, 0.8))):
            with self.subTest(seed=seed, foot=foot, along=along):
                values = anywhere(seed)
                at = stand.moved(STANCE.rest, (0.1 * seed, -0.05 * seed, 0.02), 7.0 * seed, -3.0 * seed, 2.0 * seed)
                hung = simm.placed(MODEL, values, "hips")
                mark = "_L" if foot.endswith("_L") else ""
                want = sum(
                    MODEL.segments[name + mark].mass * float(np.array(along) @ (at @ hung[name + mark] @ np.array([*MODEL.segments[name + mark].centre, 1.0]))[:3])
                    for name in ("thigh", "shin", "foot")
                )
                self.assertAlmostEqual(balance.moment(MODEL, at, balance.carried(MODEL, "hips", foot), values, along)[0], want, places=10)

    def test_the_slopes_are_how_fast_the_moment_changes(self) -> None:
        load = balance.carried(MODEL, "hips", "floor")
        at = lowered()
        step = 1e-5
        for seed in range(5):
            values = anywhere(seed)
            slopes = balance.moment(MODEL, at, load, values, AHEAD)[1]
            # The floor weighs nothing, so the joint that only moves the floor moves no weight.
            self.assertEqual(set(slopes), set(stand.turned_by(MODEL, stand.chain(MODEL, "hips", "foot"))))
            self.assertNotIn("roll", slopes)
            for name, slope in slopes.items():
                with self.subTest(seed=seed, name=name):
                    up = balance.moment(MODEL, at, load, {**values, name: values[name] + step}, AHEAD)[0]
                    down = balance.moment(MODEL, at, load, {**values, name: values[name] - step}, AHEAD)[0]
                    self.assertAlmostEqual(slope, (up - down) / (2.0 * step), places=6)

    def test_a_segment_with_no_mass_adds_nothing_and_a_heavier_one_adds_more(self) -> None:
        values = anywhere(3)
        whole = balance.carried(MODEL, "hips", "floor")
        self.assertEqual(whole[-1][0].mass, 0.0)
        self.assertEqual(balance.moment(MODEL, lowered(), whole, values, AHEAD)[0], balance.moment(MODEL, lowered(), whole[:-1], values, AHEAD)[0])
        doubled = tuple((replace(one, mass=2.0 * one.mass), link) for one, link in whole)
        self.assertAlmostEqual(balance.moment(MODEL, lowered(), doubled, values, AHEAD)[0], 2.0 * balance.moment(MODEL, lowered(), whole, values, AHEAD)[0], places=10)


class TouchingTest(unittest.TestCase):
    def test_the_first_two_joints_of_a_foot_are_down_in_any_pose(self) -> None:
        joints = {joint.name: joint for joint in MODEL.joints}
        for seed in range(5):
            world = simm.placed(MODEL, anywhere(seed), "floor")
            down = balance.touching(MODEL, world, REST, ("sole", "ankle"))
            np.testing.assert_allclose(down, [simm.centre(MODEL, joints["sole"], world), simm.centre(MODEL, joints["ankle"], world)], atol=1e-12)

    def test_a_later_joint_counts_only_while_it_is_no_higher_than_it_rests(self) -> None:
        bent = simm.placed(MODEL, {"ankle_angle": -30.0}, "floor")
        marks = ("sole", "ankle", "knee")
        # Bent, the knee is lower than it rests, so it is still down. Seen the other way round it has risen.
        self.assertLess(bent["shin"][1, 3], REST["shin"][1, 3] - 0.01)
        self.assertEqual(len(balance.touching(MODEL, bent, REST, marks)), 3)
        self.assertEqual(len(balance.touching(MODEL, REST, bent, marks)), 2)
        self.assertEqual(len(balance.touching(MODEL, REST, bent, marks, flat=0.1)), 3)
        self.assertEqual(len(balance.touching(MODEL, REST, REST, marks)), 3)

    def test_the_first_two_joints_count_however_far_above_rest_they_are(self) -> None:
        # Against a rest a tenth of a metre lower, every joint has risen. The segment joined to the ground is still on it.
        sunk = {name: np.array(at) - np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]) for name, at in REST.items()}
        self.assertEqual(len(balance.touching(MODEL, REST, sunk, ("sole", "ankle", "knee"))), 2)
        self.assertEqual(len(balance.touching(MODEL, REST, sunk, ("sole", "ankle"))), 2)

    def test_nothing_past_a_joint_that_has_risen_counts(self) -> None:
        bent = simm.placed(MODEL, {"ankle_angle": -30.0}, "floor")
        self.assertEqual(len(balance.touching(MODEL, REST, bent, ("sole", "ankle", "knee", "sole_L"))), 2)

    def test_a_foot_takes_two_joints_to_say(self) -> None:
        with self.assertRaisesRegex(ValueError, "two joints"):
            balance.touching(MODEL, REST, REST, ("sole",))


class StretchTest(unittest.TestCase):
    def test_inside_is_the_distance_to_the_nearer_end_and_less_than_nothing_outside(self) -> None:
        self.assertAlmostEqual(balance.inside(0.3, (0.0, 1.0)), 0.3)
        self.assertAlmostEqual(balance.inside(0.8, (0.0, 1.0)), 0.2)
        self.assertAlmostEqual(balance.inside(1.25, (0.0, 1.0)), -0.25)
        self.assertAlmostEqual(balance.inside(-0.1, (1.0, 0.0)), -0.1)
        self.assertEqual(balance.inside(0.0, (0.0, 1.0)), 0.0)

    def test_covered_is_the_least_and_the_greatest_distance_along_a_direction(self) -> None:
        points = np.array([[0.0, 5.0, 1.0], [-0.4, 0.0, 3.0], [0.2, 9.0, -2.0]])
        self.assertEqual(balance.covered(points, AHEAD), (-0.4, 0.2))
        self.assertEqual(balance.covered(points, (0.0, 0.0, 1.0)), (-2.0, 3.0))


class OutlineTest(unittest.TestCase):
    def test_the_outline_is_the_corners_round_the_points_in_order(self) -> None:
        # Two feet a step apart: four ends, a point between them and one twice over.
        points = [[0.0, 0.0], [-0.4, 0.0], [1.0, -0.16], [0.6, -0.16], [0.3, -0.08], [0.0, 0.0], [-0.2, 0.0]]
        corners = balance.outline(points)
        self.assertEqual(sorted(map(tuple, corners.tolist())), [(-0.4, 0.0), (0.0, 0.0), (0.6, -0.16), (1.0, -0.16)])
        # In order round it, the same way all the way: every corner turns left.
        ahead, after = np.roll(corners, -1, axis=0) - corners, np.roll(corners, -2, axis=0) - np.roll(corners, -1, axis=0)
        self.assertTrue((ahead[:, 0] * after[:, 1] - ahead[:, 1] * after[:, 0] > 0.0).all())

    def test_points_in_one_line_give_its_two_ends_and_one_point_itself(self) -> None:
        np.testing.assert_array_equal(balance.outline([[0.0, 0.0], [-0.43, 0.0], [-0.2, 0.0], [-0.654, 0.0]]), [[-0.654, 0.0], [0.0, 0.0]])
        np.testing.assert_array_equal(balance.outline([[1.0, 1.0], [3.0, 3.0], [2.0, 2.0]]), [[1.0, 1.0], [3.0, 3.0]])
        np.testing.assert_array_equal(balance.outline([[0.5, -0.1], [0.5, -0.1]]), [[0.5, -0.1]])
        self.assertEqual(balance.outline(np.zeros((0, 2))).shape, (0, 2))

    def test_within_is_the_distance_to_the_nearest_side_and_less_than_nothing_outside(self) -> None:
        box = balance.outline([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
        self.assertAlmostEqual(balance.within((0.5, 0.3), box), 0.3)
        self.assertAlmostEqual(balance.within((1.9, 0.5), box), 0.1)
        self.assertAlmostEqual(balance.within((1.0, 1.0), box), 0.0)
        self.assertAlmostEqual(balance.within((1.0, 1.25), box), -0.25)
        # Past a corner it is the distance to the corner, not to a side's line.
        self.assertAlmostEqual(balance.within((2.3, 1.4), box), -0.5)
        # The order the corners are given in does not change what is inside.
        self.assertAlmostEqual(balance.within((0.5, 0.3), box[::-1]), 0.3)
        self.assertAlmostEqual(balance.within((1.0, 1.25), box[::-1]), -0.25)

    def test_an_outline_with_no_area_holds_a_point_only_on_it(self) -> None:
        line = balance.outline([[-0.43, 0.0], [0.0, 0.0]])
        self.assertEqual(balance.within((-0.2, 0.0), line), 0.0)
        self.assertAlmostEqual(balance.within((-0.2, 0.05), line), -0.05)
        self.assertAlmostEqual(balance.within((0.3, 0.4), line), -0.5)
        self.assertAlmostEqual(balance.within((3.0, 4.0), balance.outline([[0.0, 0.0]])), -5.0)
        with self.assertRaisesRegex(ValueError, "at least one point"):
            balance.within((0.0, 0.0), np.zeros((0, 2)))


class AimTest(unittest.TestCase):
    """The solver's choosing step, given something of the caller's to make least."""

    def aim(self, sign: float, calls: list[tuple[float, ...]] | None = None) -> stand.Aim:
        load = balance.carried(MODEL, "hips", "floor")

        def aim(values: dict[str, float]) -> tuple[float, dict[str, float]]:
            if calls is not None:
                calls.append(tuple(values.values()))
            far, grows = balance.moment(MODEL, lowered(), load, values, AHEAD)
            return sign * far, {name: sign * slope for name, slope in grows.items()}

        return aim  # type: ignore[return-value]

    def far(self, found: stand.Held) -> float:
        return balance.moment(MODEL, lowered(), balance.carried(MODEL, "hips", "floor"), found.values, AHEAD)[0]

    def test_an_aim_takes_the_place_of_the_departure_from_a_pose(self) -> None:
        plain = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], wide=True)
        back = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], wide=True, aim=self.aim(1.0))
        forward = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], wide=True, aim=self.aim(-1.0))
        for found in (plain, back, forward):
            self.assertTrue(found.held and found.least)
        self.assertLess(self.far(back), self.far(plain) - 1e-4)
        self.assertGreater(self.far(forward), self.far(plain) + 1e-4)
        # What departs least is still the pose chosen with no aim, and how far each departs is still said.
        self.assertLess(plain.departs, back.departs)
        self.assertLess(plain.departs, forward.departs)

    def test_no_pose_beside_the_one_found_does_better(self) -> None:
        back = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], wide=True, aim=self.aim(1.0))
        tried = 0
        for name, nudge in itertools.product(("roll", "knee_varus", "hip_rotation"), (-0.5, 0.5)):
            told = MODEL.coordinates[name]
            beside = float(np.clip(back.values[name] + nudge, told.low, told.high))
            if beside == back.values[name]:
                continue
            near = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], start=back.values, pinned={name: beside}, choose=False, tries=0)
            if near.held:
                tried += 1
                self.assertGreaterEqual(self.far(near), self.far(back) - 1e-6)
        self.assertGreaterEqual(tried, 2)

    def test_with_coordinates_pinned_the_equalities_that_say_nothing_are_left_out(self) -> None:
        flat = {name: 0.0 for name in SIDEWAYS}
        found = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], pinned=flat, aim=self.aim(1.0))
        self.assertTrue(found.held and found.least)
        # Kept in, they stop the search before it ends.
        with mock.patch.object(stand, "SAYS", -1.0):
            stuck = stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], pinned=flat, aim=self.aim(1.0))
        self.assertTrue(stuck.held)
        self.assertFalse(stuck.least)

    def test_the_aim_is_asked_once_for_its_value_and_its_slope_at_a_pose(self) -> None:
        calls: list[tuple[float, ...]] = []
        stand.plant(MODEL, "hips", lowered(), "floor", PLANTS["floor"], aim=self.aim(1.0, calls))
        self.assertGreater(len(calls), 3)
        self.assertTrue(all(before != after for before, after in itertools.pairwise(calls)))

    def test_each_planted_foot_is_given_its_own_aim(self) -> None:
        plain = stand.hold(MODEL, "hips", lowered(), PLANTS, wide=True)
        one = stand.hold(MODEL, "hips", lowered(), PLANTS, wide=True, aims={"floor": self.aim(1.0)})
        self.assertTrue(one.held and one.least)
        self.assertAlmostEqual(one.values["knee_angle_L"], plain.values["knee_angle_L"], places=6)
        self.assertGreater(abs(one.values["roll"] - plain.values["roll"]) + abs(one.values["knee_angle"] - plain.values["knee_angle"]), 0.1)


class ScalesTest(unittest.TestCase):
    def test_the_scales_hold_the_mass_and_what_the_feet_cover_at_rest(self) -> None:
        self.assertEqual(SCALES.total, 84.0)
        self.assertEqual(SCALES.pes, (-0.4, 0.0))
        self.assertEqual(SCALES.flat, (-0.4, 0.0))
        self.assertAlmostEqual(SCALES.middle, -0.2)
        self.assertEqual(SCALES.in_plane, {name + mark: 0.0 for mark in ("", "_L") for name in SIDEWAYS})
        self.assertEqual(set(SCALES.toes_flat) - set(SCALES.in_plane), {"ankle_angle", "ankle_angle_L"})
        self.assertEqual([one.name for one, _ in SCALES.load["floor_L"]], ["thigh_L", "shin_L", "foot_L", "floor_L"])

    def test_feet_that_are_not_the_ones_planted_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "not the segments planted"):
            bones_balance.scales(MODEL, {"floor": ("sole", "ankle")}, "ankle_angle", "floor", STANCE)

    def test_a_foot_not_wholly_down_at_rest_is_refused(self) -> None:
        with mock.patch.object(balance, "touching", return_value=np.zeros((2, 3))), self.assertRaisesRegex(ValueError, "not on the ground along every joint"):
            bones_balance.scales(MODEL, {"floor": ("sole", "ankle", "knee"), "floor_L": ("sole_L", "ankle_L", "knee_L")}, "ankle_angle", "floor", STANCE)

    def test_a_pose_is_judged_by_where_its_weight_falls_inside_what_its_feet_cover(self) -> None:
        rest = bones_balance.judged(SCALES, None)
        centre = balance.weighed(MODEL, REST)[1]
        np.testing.assert_allclose(rest["weight"], centre, atol=1e-12)
        self.assertEqual(rest["covers"], [-0.4, 0.0])
        self.assertAlmostEqual(rest["inside_m"], min(centre[0] + 0.4, -centre[0]))
        self.assertGreater(rest["inside_m"], 0.1)
        self.assertTrue(rest["toes_flat"])
        np.testing.assert_allclose(rest["side_covers"], [-0.16, 0.0], atol=1e-12)
        self.assertAlmostEqual(rest["side_inside_m"], min(centre[2] + 0.16, -centre[2]))
        # Rolled, a foot covers less ground fore and aft and none of the made-up model's weight moves forward.
        rolled = bones_balance.judged(SCALES, {"roll": 40.0})
        self.assertEqual(rolled["covers"], [-0.4, 0.0])
        leant = bones_balance.judged(SCALES, {"ankle_angle": -40.0, "ankle_angle_L": -40.0})
        self.assertLess(leant["inside_m"], 0.0)
        self.assertGreater(leant["weight"][0], 0.0)

    def test_the_toes_are_flat_only_while_every_joint_named_of_every_foot_is_down(self) -> None:
        three = bones_balance.scales(MODEL, {"floor": ("sole", "ankle", "knee"), "floor_L": ("sole_L", "ankle_L", "knee_L")}, "ankle_angle", "floor", STANCE)
        self.assertEqual((three.pes, three.flat), ((-0.4, 0.0), (-0.5, 0.0)))
        rest = bones_balance.judged(three, None)
        self.assertTrue(rest["toes_flat"])
        self.assertEqual(rest["covers"], [-0.5, 0.0])
        # Bent eight degrees, one foot's third joint is seven millimetres higher than it rests, and that foot no longer counts it.
        lifted = bones_balance.judged(three, {"ankle_angle": -8.0})
        self.assertGreater(simm.placed(MODEL, {"ankle_angle": -8.0}, "floor")["shin"][1, 3], REST["shin"][1, 3] + 0.005)
        self.assertFalse(lifted["toes_flat"])
        both = bones_balance.judged(three, {"ankle_angle": -8.0, "ankle_angle_L": -8.0})
        self.assertFalse(both["toes_flat"])
        np.testing.assert_allclose(both["covers"], [-0.4, 0.0], atol=1e-12)

    def test_the_body_is_the_mass_the_legs_hang_from_times_how_far_forward_it_is(self) -> None:
        at = lowered((0.3, -0.1, 0.0))
        self.assertAlmostEqual(bones_balance.body(SCALES, at), 60.0 * (at @ np.array([0.3, -0.1, 0.0, 1.0]))[0])

    def test_the_two_ways_of_weighing_agree_and_a_wrong_weight_shows(self) -> None:
        found = bones_balance.posed(SCALES, (0.05, -0.2, 0.0), "middle")
        right = bones_balance.entry(SCALES, (0.05, -0.2, 0.0), found.values, "a pose")
        self.assertLess(bones_balance.two_ways(SCALES, [right]), 1e-6)
        wrong = {**right, "weight": [right["weight"][0] + 0.01, *right["weight"][1:]]}
        self.assertAlmostEqual(bones_balance.two_ways(SCALES, [right, wrong]), 0.01, places=5)

    def test_an_entry_says_where_which_pose_and_how_it_weighs(self) -> None:
        found = bones_balance.posed(SCALES, (0.05, -0.2, 0.0), "middle")
        one = bones_balance.entry(SCALES, (0.05, -0.2, 0.0), found.values, "a pose")
        self.assertEqual((one["by"], one["turn"], one["how"]), ([0.05, -0.2, 0.0], [0.0, 0.0, 0.0], "a pose"))
        self.assertEqual(set(one["values"]), set(MODEL.coordinates))
        self.assertEqual(one["inside_m"], bones_balance.judged(SCALES, one["values"])["inside_m"])


class PosedTest(unittest.TestCase):
    def test_the_three_kinds_put_the_weight_back_forward_and_nearest_the_middle(self) -> None:
        by = (0.05, -0.2, 0.0)
        found = {kind: bones_balance.posed(SCALES, by, kind) for kind in ("back", "middle", "forward")}
        falls = {kind: bones_balance.forward_of(SCALES, one) for kind, one in found.items()}
        for one in found.values():
            self.assertTrue(one.held and one.least)
            self.assertLess(stand.apart(simm.placed(MODEL, one.values, "floor")["floor_L"], PLANTS["floor_L"]), 1e-6)
        self.assertLess(falls["back"], falls["forward"] - 1e-3)
        self.assertLessEqual(falls["back"], falls["middle"] + 1e-6)
        self.assertLessEqual(falls["middle"], falls["forward"] + 1e-6)
        self.assertLessEqual(abs(falls["middle"] - SCALES.middle), min(abs(falls["back"] - SCALES.middle), abs(falls["forward"] - SCALES.middle)) + 1e-6)

    def test_each_aim_says_how_it_grows_as_it_does_grow(self) -> None:
        at = lowered()
        values = bones_balance.posed(SCALES, (0.05, -0.2, 0.0), "middle").values
        for kind in ("back", "forward", "middle"):
            for foot, aim in bones_balance.aims(SCALES, at, kind).items():
                said = aim(values)[1]
                self.assertTrue(said)
                for name, slope in said.items():
                    told = MODEL.coordinates[name]
                    step = 1e-3 if values[name] + 1e-3 <= told.high else -1e-3
                    grew = (aim({**values, name: values[name] + step})[0] - aim({**values, name: values[name] - step})[0]) / (2 * step)
                    self.assertAlmostEqual(slope, grew, delta=1e-6 + 1e-4 * abs(grew), msg=f"{kind} {foot} {name}")

    def test_back_and_forward_aim_opposite_ways_and_the_middle_at_the_middle_of_the_feet(self) -> None:
        # A place where the weight can be brought to the middle of the feet: back of it one way, forward of it the other.
        by = (-0.02, -0.2, 0.0)
        at = lowered(by)
        back, forward, middle = (bones_balance.aims(SCALES, at, kind) for kind in ("back", "forward", "middle"))
        found = {kind: bones_balance.posed(SCALES, by, kind) for kind in ("back", "forward", "middle")}
        falls = {kind: bones_balance.forward_of(SCALES, one) for kind, one in found.items()}
        self.assertLess(falls["back"], SCALES.middle - 5e-3)
        self.assertGreater(falls["forward"], SCALES.middle + 5e-3)
        values = found["back"].values
        for foot in PLANTS:
            self.assertEqual(forward[foot](values)[0], -back[foot](values)[0])
            self.assertEqual(forward[foot](values)[1], {name: -slope for name, slope in back[foot](values)[1].items()})
        # Each leg is given half of what the body leaves, so with the weight at the middle both legs' aims are nothing.
        self.assertAlmostEqual(falls["middle"], SCALES.middle, places=5)
        for aim in middle.values():
            self.assertLess(aim(found["middle"].values)[0], 1e-9)
        # With the weight elsewhere the two legs' aims are, between them, how far the weight is from the middle.
        self.assertAlmostEqual(sum(math.sqrt(aim(values)[0]) for aim in middle.values()), abs(falls["back"] - SCALES.middle), places=5)

    def test_how_far_short_a_pose_falls_is_counted_by_its_kind(self) -> None:
        found = bones_balance.posed(SCALES, (0.05, -0.2, 0.0), "middle")
        far = bones_balance.forward_of(SCALES, found)
        self.assertEqual(bones_balance.short_of(SCALES, found, "back"), far)
        self.assertEqual(bones_balance.short_of(SCALES, found, "forward"), -far)
        self.assertEqual(bones_balance.short_of(SCALES, found, "middle"), abs(far - SCALES.middle))

    def test_the_best_of_what_the_starts_end_at_is_kept(self) -> None:
        by = (0.05, -0.2, 0.0)
        back = bones_balance.posed(SCALES, by, "back")
        forward = bones_balance.posed(SCALES, by, "forward")
        seen: list[dict[str, float] | None] = []
        answers = iter([replace(forward, least=True), replace(back, least=True)])

        def hold(*args: object, start: dict[str, float] | None = None, **more: object) -> stand.Held:
            seen.append(start)
            return next(answers)

        with mock.patch.object(stand, "hold", side_effect=hold):
            kept = bones_balance.posed(SCALES, by, "back", [forward.values, back.values])
        self.assertEqual(seen, [forward.values, back.values])
        self.assertIs(kept.values, back.values)

    def test_with_no_start_that_ends_the_solvers_own_starts_are_tried(self) -> None:
        by = (0.05, -0.2, 0.0)
        good = bones_balance.posed(SCALES, by, "back")
        asked: list[dict[str, object]] = []

        def hold(*args: object, **more: object) -> stand.Held:
            asked.append(more)
            return replace(good, least=bool(more.get("wide")))

        with mock.patch.object(stand, "hold", side_effect=hold):
            bones_balance.posed(SCALES, by, "back", [good.values])
        self.assertEqual([(one.get("tries"), bool(one.get("wide"))) for one in asked], [(0, False), (None, True)])


class ScoutTest(unittest.TestCase):
    def test_stepped_poses_stand_level_on_both_feet_and_are_weighed(self) -> None:
        poses = grid()
        self.assertEqual(poses.stepped, 81)
        self.assertGreater(len(poses.leads), 20)
        self.assertLess(len(poses.leads), 81)
        self.assertLess(poses.kept, 1e-9)
        self.assertEqual((poses.gaps.shape, len(poses.values), len(poses.flat)), ((len(poses.leads), 2), len(poses.leads), len(poses.leads)))
        for gap, lead, values, flat in zip(poses.gaps, poses.leads, poses.values, poses.flat, strict=True):
            world = simm.placed(MODEL, values, "floor")
            np.testing.assert_allclose(world["hips"][:3, :3], REST["hips"][:3, :3], atol=1e-9)
            np.testing.assert_allclose(world["hips"][:2, 3] - REST["hips"][:2, 3], gap, atol=1e-12)
            self.assertAlmostEqual(lead, balance.weighed(MODEL, world)[1][0] - gap[0])
            self.assertEqual(values["knee_angle_L"], values["knee_angle"])
            self.assertEqual(bool(flat), values["ankle_angle"] == 0.0)
            self.assertTrue(-65.0 <= values["hip_extension"] <= 45.0)

    def test_a_scout_is_the_stepped_pose_near_a_place_that_is_nearest_what_is_asked(self) -> None:
        names = [{"which": float(k)} for k in range(5)]
        poses = bones_balance.Scouts(
            np.array([[0.0, 0.0], [0.05, -0.05], [-0.08, 0.02], [0.5, 0.0], [0.02, 0.3]]),
            np.array([-0.32, -0.1, -0.5, -0.9, 0.9]),
            np.array([False, True, False, True, True]),
            tuple(names),
            9,
            0.0,
        )
        here = (0.0, 0.0, 0.0)
        self.assertEqual(bones_balance.scout(SCALES, poses, here, "back"), [names[2]])
        self.assertEqual(bones_balance.scout(SCALES, poses, here, "forward"), [names[1]])
        self.assertEqual(bones_balance.scout(SCALES, poses, here, "middle"), [names[1]])
        self.assertEqual(bones_balance.scout(SCALES, poses, here, "back", flat=True), [names[1]])
        # Where it looks counts: the weight falls a pose's lead ahead of the hips, wherever they are.
        self.assertEqual(bones_balance.scout(SCALES, poses, (0.08, 0.0, 0.0), "middle"), [names[0]])
        self.assertEqual(bones_balance.scout(SCALES, poses, (2.0, 0.0, 0.0), "back"), [])
        self.assertEqual(bones_balance.scout(SCALES, poses, here, "back", cell=0.01), [names[0]])

    def test_poses_drawn_at_random_are_set_beside_the_farthest_found(self) -> None:
        cells = [(across, high) for across in range(-2, 4) for high in range(-4, 0)]
        back = bones_balance.posed(SCALES, (-0.3, -0.3, 0.0), "back")
        forward = bones_balance.posed(SCALES, (0.3, -0.3, 0.0), "forward")
        self.assertLess(bones_balance.forward_of(SCALES, back), bones_balance.forward_of(SCALES, forward) - 0.5)
        # Leads far enough apart take in every pose drawn. The same two the wrong way round take in none.
        wide = {"back": {at: replace(back) for at in cells}, "forward": {at: replace(forward) for at in cells}}
        found = bones_balance.drawn(SCALES, wide, HINGES, 400)
        self.assertEqual((found["poses"], found["hinges"], found["allowed_m"]), (400, list(HINGES), bones_balance.ALLOWED))
        self.assertGreater(found["placed"], 10)
        self.assertLess(found["placed"], found["level"])
        self.assertEqual((found["outside"], found["worst_outside_m"]), (0, 0.0))
        self.assertLess(found["feet_kept_m"], 1e-9)
        narrow = bones_balance.drawn(SCALES, {"back": wide["forward"], "forward": wide["back"]}, HINGES, 400)
        self.assertEqual(narrow["outside"], narrow["placed"])
        self.assertGreater(narrow["worst_outside_m"], 0.1)
        self.assertEqual(bones_balance.drawn(SCALES, wide, HINGES, 400), found)


# A small map as the standing study writes one: places held in the plane, one held only out of it, and two not held.
REACH = {"cell_m": 0.1, "across": [-3, 4], "high": [-3, -1], "rows": ["########", "#######+", ".######."]}


class MapTest(unittest.TestCase):
    def test_the_standing_studys_map_is_read_as_places(self) -> None:
        marks = bones_balance.places(REACH)
        self.assertEqual(len(marks), 24)
        self.assertEqual((marks[(-3, -1)], marks[(4, -2)], marks[(-3, -3)], marks[(4, -3)], marks[(0, -3)]), ("#", "+", ".", ".", "#"))

    def test_every_place_is_marked_by_whether_a_pose_keeps_the_weight_over_the_feet(self) -> None:
        scouts = grid()
        chart, found = bones_balance.mapped(SCALES, REACH, scouts)
        self.assertEqual((chart["across"], chart["high"], chart["cell_m"]), ([-3, 4], [-3, -1], 0.1))
        self.assertEqual(chart["places"], 21)
        self.assertEqual([len(row) for row in chart["rows"]], [8, 8, 8])
        self.assertEqual((chart["rows"][1][-1], chart["rows"][2][0], chart["rows"][2][-1]), ("+", ".", "."))
        marks = "".join(chart["rows"])
        self.assertEqual(chart["every_pose"] + chart["some_pose_on_pes"] + chart["only_toes_flat"], chart["balanced"])
        self.assertEqual(chart["balanced"] + chart["no_pose"], 21)
        self.assertEqual((marks.count("#"), marks.count("o"), marks.count("f"), marks.count("-")), (chart["every_pose"], chart["some_pose_on_pes"], chart["only_toes_flat"], chart["no_pose"]))
        self.assertEqual(chart["ended"]["middle"], 21)
        # A mark of balance is a pose found and weighed. Far forward and far back there is none.
        for down, row in enumerate(chart["rows"]):
            for along, mark in enumerate(row):
                at = (-3 + along, -1 - down)
                if mark in "#o":
                    self.assertGreaterEqual(bones_balance.judged(SCALES, found["middle"][at].values)["inside_m"], 0.0)
                if mark == "#":
                    for kind in ("back", "forward"):
                        self.assertGreaterEqual(balance.inside(bones_balance.forward_of(SCALES, found[kind][at]), SCALES.pes), 0.0)
                if mark == "-":
                    self.assertLess(bones_balance.judged(SCALES, found["middle"][at].values)["inside_m"], 0.0)
        self.assertEqual(chart["rows"][0][0], "-")
        self.assertEqual(chart["rows"][0][-1], "-")
        self.assertIn(chart["rows"][0][3], "#o")
        self.assertGreaterEqual(chart["spread"]["most_m"], 0.0)
        self.assertEqual(chart["spread"]["most_m"], chart["spread"]["forward"] - chart["spread"]["back"])
        self.assertEqual((chart["out_of_plane"]["places"], chart["out_of_plane"]["held"]), (1, 1))

    def test_a_place_is_marked_by_where_its_three_poses_put_the_weight(self) -> None:
        pes = (-0.4, 0.0)
        # Every pose between the farthest back and the farthest forward: both have to be over the part always down.
        self.assertEqual(bones_balance.mark(-0.3, -0.1, -0.2, False, pes), "#")
        self.assertEqual(bones_balance.mark(-0.4, 0.0, -0.2, True, pes), "#")
        # One of them off it, and the middle one on: some pose.
        self.assertEqual(bones_balance.mark(-0.5, -0.1, -0.2, False, pes), "o")
        self.assertEqual(bones_balance.mark(-0.3, 0.1, -0.2, True, pes), "o")
        self.assertEqual(bones_balance.mark(-0.5, 0.1, -0.2, False, pes), "o")
        # None of the three on it: only what a pose with the toes flat can do is left.
        self.assertEqual(bones_balance.mark(-0.6, -0.41, -0.45, True, pes), "f")
        self.assertEqual(bones_balance.mark(-0.6, -0.41, -0.45, False, pes), "-")
        self.assertEqual(bones_balance.mark(0.01, 0.2, 0.05, False, pes), "-")

    def test_a_pose_with_the_toes_flat_marks_a_place_only_if_its_weight_is_over_the_feet(self) -> None:
        scouts = grid()
        plain, _ = bones_balance.mapped(SCALES, REACH, scouts)
        real = bones_balance.over

        def over(w: bones_balance.Scales, cells: list[tuple[int, int]], kind: str, pinned: dict[str, float] | None, *more: object) -> dict[tuple[int, int], stand.Held]:
            # Asked for the toes flat, hand back the poses found without: they hold the feet and leave the weight behind them.
            if len(more) > 1 and more[1]:
                return real(w, cells, "middle", w.in_plane, scouts)
            return real(w, cells, kind, pinned, *more)  # type: ignore[arg-type]

        with mock.patch.object(bones_balance, "over", side_effect=over):
            chart, found = bones_balance.mapped(SCALES, REACH, scouts)
        self.assertGreaterEqual(len(found["flat"]), 2)
        for one in found["flat"].values():
            self.assertLess(bones_balance.judged(SCALES, one.values)["inside_m"], 0.0)
        self.assertEqual(chart["only_toes_flat"], 0)
        self.assertEqual(chart["rows"], plain["rows"])

    def test_a_place_the_standing_study_holds_and_this_one_cannot_stops_the_study(self) -> None:
        with mock.patch.object(bones_balance, "over", return_value={}), self.assertRaisesRegex(SystemExit, "21 places the standing study holds were not held here"):
            bones_balance.mapped(SCALES, REACH, grid())

    def test_the_poses_over_a_map_each_hold_the_feet_where_they_are_asked(self) -> None:
        cells = [(0, -2), (1, -2), (0, -3)]
        held = bones_balance.over(SCALES, cells, "middle", SCALES.in_plane, grid())
        self.assertEqual(set(held), set(cells))
        for at, one in held.items():
            world = simm.placed(MODEL, one.values, "floor")
            np.testing.assert_allclose(world["hips"][:3, 3] - REST["hips"][:3, 3], [0.1 * at[0], 0.1 * at[1], 0.0], atol=1e-6)
            self.assertLess(stand.apart(world["floor_L"], PLANTS["floor_L"]), 1e-6)
            self.assertTrue(all(abs(one.values[name]) < 1e-9 for name in SCALES.in_plane))


class EdgeTest(unittest.TestCase):
    def test_an_edge_is_the_last_millimetre_at_which_a_pose_keeps_the_weight_over_the_feet(self) -> None:
        scouts = grid()
        reached, pose = bones_balance.edge(SCALES, scouts, 0.2, 1.0, 0, False, 1.0, 0.05, "the farthest forward")
        self.assertEqual(reached, round(reached, 3))
        self.assertEqual((pose["by"], pose["how"]), ([reached, -0.2, 0.0], "the farthest forward"))
        self.assertGreaterEqual(pose["inside_m"], 0.0)
        self.assertLess(pose["inside_m"], 0.003)
        past = bones_balance.posed(SCALES, (reached + 0.003, -0.2, 0.0), "middle", [pose["values"]], SCALES.in_plane)
        self.assertLess(balance.inside(bones_balance.forward_of(SCALES, past), SCALES.pes), 0.0)
        # The weight is then at the front of what the feet cover, and going back it is at the back of it.
        self.assertAlmostEqual(pose["weight"][0], 0.0, delta=0.003)
        behind, back = bones_balance.edge(SCALES, scouts, 0.2, -1.0, 0, False, 1.0, 0.05, "the farthest back")
        self.assertAlmostEqual(back["weight"][0], -0.4, delta=0.003)
        self.assertEqual(back["by"], [-behind, -0.2, 0.0])

    def test_an_edge_looked_for_from_where_nothing_is_balanced_stops_the_study(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no pose keeps the weight over the feet"):
            bones_balance.edge(replace(SCALES, pes=(5.0, 6.0)), grid(), 0.2, 1.0, 0, False, 1.0, 0.05, "nowhere")


class ToolTest(unittest.TestCase):
    def test_a_standing_table_from_another_archive_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            found, stood = Path(folder) / "bones.json", Path(folder) / "stand.json"
            found.write_text(json.dumps({"sources": {"leg": {"sha256": "aa", "bytes": 1}}}), encoding="utf-8")
            stood.write_text(json.dumps({"source": {"sha256": "bb"}}), encoding="utf-8")
            asked = ["bones_balance.py", "--leg", str(Path(folder) / "none.zip"), "--found", str(found), "--stood", str(stood)]
            with mock.patch.object(sys, "argv", asked), self.assertRaisesRegex(SystemExit, "was not written from the archive the inventory read"):
                bones_balance.main()

    def test_the_real_feet_and_hinges_are_named(self) -> None:
        self.assertEqual(bones_balance.TOES, {"ground": ("foot", "phalanx_1", "mtp"), "ground2": ("foot_L", "phalanx_1_L", "mtp_L")})
        self.assertEqual(bones_balance.BENDS, "phalanx_angle")
        self.assertIn(bones_balance.BENDS, bones_stand.STEPPED)


if __name__ == "__main__":
    unittest.main()
