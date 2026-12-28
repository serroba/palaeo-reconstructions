"""Tests for standing a jointed model on planted feet, on a made-up pair of legs."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_stand
from bones import simm, stand, table
from bones.made_up import PAIR

MODEL = simm.read_joints(PAIR)
REST = simm.placed(MODEL, None, "floor")
PLANTS = {"floor": REST["floor"], "floor_L": REST["floor_L"]}


def anywhere(seed: int, margin: float = 0.1) -> dict[str, float]:
    """Every coordinate somewhere in its range, clear of the ends by a share of it."""
    random = np.random.default_rng(seed)
    return {name: float(random.uniform(told.low + margin * (told.high - told.low), told.high - margin * (told.high - told.low))) for name, told in MODEL.coordinates.items()}


def swapped(values: dict[str, float]) -> dict[str, float]:
    """The same pose seen in a mirror: each leg given the other's coordinates."""
    return {(name[:-2] if name.endswith("_L") else name + "_L"): at for name, at in values.items()}


class ChainTest(unittest.TestCase):
    def test_a_chain_names_the_joints_between_and_which_way_each_is_walked(self) -> None:
        down = stand.chain(MODEL, "hips", "floor")
        self.assertEqual([(joint.name, forward) for joint, forward in down], [("hip", False), ("knee", False), ("ankle", False), ("sole", False)])
        across = stand.chain(MODEL, "floor", "floor_L")
        self.assertEqual(
            [(joint.name, forward) for joint, forward in across],
            [("sole", True), ("ankle", True), ("knee", True), ("hip", True), ("hip_L", False), ("knee_L", False), ("ankle_L", False), ("sole_L", False)],
        )
        self.assertEqual(stand.chain(MODEL, "shin", "shin"), ())

    def test_a_chain_places_its_last_segment_where_the_reader_does(self) -> None:
        for seed in range(20):
            values = anywhere(seed, 0.0)
            for root, end in (("hips", "floor"), ("hips", "floor_L"), ("floor", "floor_L"), ("floor_L", "shin")):
                with self.subTest(seed=seed, root=root, end=end):
                    mine = stand.through(MODEL, stand.chain(MODEL, root, end), values)
                    np.testing.assert_allclose(mine, simm.placed(MODEL, values, root)[end], atol=1e-12)

    def test_the_slopes_are_how_fast_the_chain_changes(self) -> None:
        links = stand.chain(MODEL, "floor", "floor_L")
        step = 1e-5
        for seed in range(6):
            values = anywhere(seed)
            total, slopes = stand.through_sloped(MODEL, links, values)
            np.testing.assert_allclose(total, stand.through(MODEL, links, values), atol=1e-12)
            self.assertEqual(set(slopes), set(MODEL.coordinates))
            for name in MODEL.coordinates:
                with self.subTest(seed=seed, coordinate=name):
                    up = stand.through(MODEL, links, {**values, name: values[name] + step})
                    down = stand.through(MODEL, links, {**values, name: values[name] - step})
                    np.testing.assert_allclose(slopes[name], (up - down) / (2 * step), atol=1e-8)
                    self.assertGreater(float(np.abs(slopes[name]).max()), 1e-4)

    def test_a_joint_that_slides_has_a_slope_too(self) -> None:
        sliding = simm.read_joints(PAIR.replace("tx constant 0.0\nty constant 1.2\ntz constant 0.0\nr1 function same(knee_varus)", "tx constant 0.0\nty function same(knee_varus)\ntz constant 0.0\nr1 function same(knee_varus)"))
        knee = next(joint for joint in sliding.joints if joint.name == "knee")
        values = {"knee_varus": -12.0, "knee_angle": 25.0}
        total, slopes = stand.sloped(sliding, knee, values)
        np.testing.assert_allclose(total, simm.across(sliding, knee, values), atol=1e-12)
        for name in ("knee_varus", "knee_angle"):
            up = simm.across(sliding, knee, {**values, name: values[name] + 1e-5})
            down = simm.across(sliding, knee, {**values, name: values[name] - 1e-5})
            np.testing.assert_allclose(slopes[name], (up - down) / 2e-5, atol=1e-8)

    def test_the_coordinates_of_a_chain_come_in_the_files_order(self) -> None:
        self.assertEqual(
            stand.turned_by(MODEL, stand.chain(MODEL, "hips", "floor_L")),
            ("roll_L", "ankle_angle_L", "knee_varus_L", "knee_angle_L", "hip_abduction_L", "hip_rotation_L", "hip_extension_L"),
        )
        self.assertEqual(stand.turned_by(MODEL, stand.chain(MODEL, "thigh", "shin")), ("knee_varus", "knee_angle"))

    def test_segments_that_are_not_there_or_not_joined_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "pelvis is no segment"):
            stand.chain(MODEL, "pelvis", "floor")
        with self.assertRaisesRegex(ValueError, "toe is no segment"):
            stand.chain(MODEL, "hips", "toe")
        alone = simm.read_joints(PAIR + "\nbeginsegment lonely\nendsegment\n")
        with self.assertRaisesRegex(ValueError, "no joint reaches lonely from hips"):
            stand.chain(alone, "hips", "lonely")


class MeasureTest(unittest.TestCase):
    def test_moved_turns_about_another_point_when_one_is_given(self) -> None:
        rest = REST["hips"]
        pivot = rest[:3, 3] + np.array([0.0, 0.0, -0.05])
        turned = stand.moved(rest, (0.1, 0.0, 0.0), yaw=90.0, about=pivot)
        # The point turned about only shifts, and the origin swings round it: a yaw of a quarter turn takes what lay to the right round to the front.
        np.testing.assert_allclose(turned[:3, 3], pivot + [0.1, 0.0, 0.0] + [0.05, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(turned[:3, :3], stand.moved(rest, yaw=90.0)[:3, :3], atol=1e-15)
        np.testing.assert_allclose(stand.moved(rest, (0.1, 0.2, 0.3), about=pivot), stand.moved(rest, (0.1, 0.2, 0.3)), atol=1e-15)
        np.testing.assert_allclose(stand.moved(rest, pitch=25.0, about=rest[:3, 3]), stand.moved(rest, pitch=25.0), atol=1e-15)

    def test_moved_shifts_a_segment_and_turns_it_about_its_own_origin(self) -> None:
        rest = REST["hips"]
        np.testing.assert_allclose(stand.moved(rest), rest, atol=1e-15)
        shifted = stand.moved(rest, (0.1, -0.2, 0.3))
        np.testing.assert_allclose(shifted[:3, 3], rest[:3, 3] + [0.1, -0.2, 0.3], atol=1e-15)
        np.testing.assert_allclose(shifted[:3, :3], rest[:3, :3], atol=1e-15)
        turned = stand.moved(rest, yaw=90.0)
        np.testing.assert_allclose(turned[:3, 3], rest[:3, 3], atol=1e-15)
        # Yaw is about the axis that points up: what faced forward now faces left.
        np.testing.assert_allclose(turned[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(stand.moved(rest, pitch=90.0)[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(stand.moved(rest, roll=90.0)[:3, :3] @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)
        both = stand.moved(rest, yaw=30.0, pitch=20.0, roll=10.0)[:3, :3]
        order = simm.turn((1.0, 0.0, 0.0), 10.0) @ simm.turn((0.0, 0.0, 1.0), 20.0) @ simm.turn((0.0, 1.0, 0.0), 30.0)
        np.testing.assert_allclose(both, order[:3, :3], atol=1e-12)

    def test_apart_is_how_far_the_farthest_mark_lies(self) -> None:
        here = REST["floor_L"]
        self.assertEqual(stand.apart(here, here), 0.0)
        self.assertAlmostEqual(stand.apart(stand.moved(here, (0.03, 0.0, -0.04)), here), 0.05, places=12)
        # Turned by a small angle about its own origin, a mark half a metre out moves by the chord of that angle.
        self.assertAlmostEqual(stand.apart(stand.moved(here, yaw=2.0), here), 2 * stand.REACH * np.sin(np.radians(1.0)), places=12)

    def test_six_vanishes_at_the_place_and_only_near_it(self) -> None:
        here = REST["floor_L"]
        np.testing.assert_allclose(stand.six(here, here), 0.0, atol=1e-15)
        off = stand.six(stand.moved(here, (0.01, 0.02, 0.03), yaw=1.0), here)
        np.testing.assert_allclose(off[:3], [0.01, 0.02, 0.03], atol=1e-12)
        np.testing.assert_allclose(off[3:], [0.0, stand.REACH * np.sin(np.radians(1.0)), 0.0], atol=1e-12)

    def test_departure_counts_each_coordinate_as_a_share_of_its_range(self) -> None:
        self.assertEqual(stand.departure(MODEL, {"knee_angle": 0.0, "roll": 0.0}), 0.0)
        self.assertAlmostEqual(stand.departure(MODEL, {"knee_angle": 50.0, "roll": 9.0}), 0.5**2 + 0.1**2, places=12)
        self.assertAlmostEqual(stand.departure(MODEL, {"knee_angle": 50.0}, {"knee_angle": 40.0}), 0.1**2, places=12)

    def test_the_ends_of_a_range_are_found(self) -> None:
        self.assertEqual(stand.at_ends(MODEL, {"knee_angle": 90.0, "roll": 0.0, "ankle_angle": -1e-9, "hip_extension": -64.99}), ("knee_angle", "ankle_angle"))


class PlantTest(unittest.TestCase):
    def stood(self, seed: int) -> tuple[dict[str, float], np.ndarray, dict[str, np.ndarray]]:
        """A pose the pair can certainly stand in: where its hips and its other floor then are."""
        values = anywhere(seed)
        placed = simm.placed(MODEL, values, "floor")
        return values, placed["hips"], {"floor": placed["floor"], "floor_L": placed["floor_L"]}

    def test_both_feet_are_held_and_the_file_read_its_own_way_agrees(self) -> None:
        for seed in range(12):
            with self.subTest(seed=seed):
                _, hips, plants = self.stood(seed)
                found = stand.hold(MODEL, "hips", hips, plants)
                self.assertTrue(found.held)
                self.assertLess(found.off, 1e-9)
                self.assertEqual(list(found.values), list(MODEL.coordinates))
                for name, at in found.values.items():
                    self.assertTrue(MODEL.coordinates[name].low <= at <= MODEL.coordinates[name].high, name)
                # The file runs from one floor up to the hips and down to the other. Read that way, both are where they were put.
                read = simm.placed(MODEL, found.values, "floor")
                self.assertLess(stand.apart(read["hips"], hips), 1e-9)
                self.assertLess(stand.apart(read["floor_L"], plants["floor_L"]), 1e-9)

    def test_the_pose_chosen_departs_no_more_than_the_pose_it_started_from(self) -> None:
        for seed in range(12):
            with self.subTest(seed=seed):
                values, hips, plants = self.stood(seed)
                found = stand.hold(MODEL, "hips", hips, plants, start=values, tries=0)
                self.assertTrue(found.least)
                self.assertAlmostEqual(found.departs, stand.departure(MODEL, found.values), places=12)
                self.assertLessEqual(found.departs, stand.departure(MODEL, values) + 1e-9)

    def test_no_pose_near_the_one_chosen_departs_less(self) -> None:
        # This leg has one coordinate to spare. Pinned a little to either side of where it was chosen, the pose that is left departs more,
        # unless none is left: a pose chosen with another coordinate at an end of its range, or within a degree of one, has
        # nowhere to go on that side.
        compared = 0
        for seed in range(12):
            _, hips, plants = self.stood(seed)
            for foot, spare in (("floor", "roll"), ("floor_L", "roll_L")):
                found = stand.plant(MODEL, "hips", hips, foot, plants[foot])
                self.assertTrue(found.least)
                for by in (-0.5, 0.5):
                    with self.subTest(seed=seed, foot=foot, by=by):
                        beside = stand.plant(MODEL, "hips", hips, foot, plants[foot], start=found.values, pinned={spare: found.values[spare] + by}, tries=0)
                        if beside.held:
                            compared += 1
                            self.assertGreater(beside.departs, found.departs)
                        else:
                            room = min(min(at - MODEL.coordinates[name].low, MODEL.coordinates[name].high - at) for name, at in found.values.items())
                            self.assertLess(room, 1.0)
        self.assertGreater(compared, 20)

    def test_looking_wide_finds_a_fold_that_departs_less(self) -> None:
        # From the third made-up pose the left leg folds two ways, and the search stops first at the one that departs more.
        _, hips, plants = self.stood(3)
        near = stand.plant(MODEL, "hips", hips, "floor_L", plants["floor_L"])
        wide = stand.plant(MODEL, "hips", hips, "floor_L", plants["floor_L"], wide=True)
        self.assertTrue(near.least and wide.least and near.held and wide.held)
        self.assertLess(wide.departs, near.departs - 0.1)
        self.assertLess(near.values["knee_angle_L"], 0.0)
        self.assertGreater(wide.values["knee_angle_L"], 0.0)
        for seed in range(8):
            _, hips, plants = self.stood(seed)
            with self.subTest(seed=seed):
                self.assertLessEqual(stand.hold(MODEL, "hips", hips, plants, wide=True).departs, stand.hold(MODEL, "hips", hips, plants).departs + 1e-9)

    def test_the_pose_leant_toward_decides_the_pose_and_not_the_feet(self) -> None:
        _, hips, plants = self.stood(3)
        folded = {name: 0.5 * (told.low + told.high) for name, told in MODEL.coordinates.items()}
        near_rest = stand.hold(MODEL, "hips", hips, plants, wide=True)
        near_fold = stand.hold(MODEL, "hips", hips, plants, lean=folded, wide=True)
        self.assertTrue(near_rest.held and near_fold.held and near_rest.least and near_fold.least)
        self.assertGreater(max(abs(near_rest.values[name] - near_fold.values[name]) for name in MODEL.coordinates), 1.0)
        # Each is the nearer of the two to the pose it leant toward.
        self.assertLess(stand.departure(MODEL, near_rest.values), stand.departure(MODEL, near_fold.values) - 1e-6)
        self.assertLess(stand.departure(MODEL, near_fold.values, folded), stand.departure(MODEL, near_rest.values, folded) - 1e-6)
        self.assertAlmostEqual(near_fold.departs, stand.departure(MODEL, near_fold.values, folded), places=12)

    def test_hips_out_of_reach_are_said_to_be_and_by_how_far(self) -> None:
        up = stand.moved(REST["hips"], (0.0, 1.0, 0.0))
        found = stand.hold(MODEL, "hips", up, PLANTS)
        self.assertFalse(found.held)
        self.assertFalse(found.least)
        # The legs at rest are within a centimetre of full stretch, so hips a metre higher leave the feet most of a metre short.
        # What is given is the best the marks could be brought to between them, which is a little under the shortfall.
        self.assertGreater(found.off, 0.8)
        self.assertLess(found.off, 1.0)
        for name, at in found.values.items():
            self.assertTrue(MODEL.coordinates[name].low <= at <= MODEL.coordinates[name].high, name)

    def test_a_pinned_coordinate_stays_and_the_others_make_up_for_it(self) -> None:
        values, hips, plants = self.stood(5)
        free = stand.plant(MODEL, "hips", hips, "floor", plants["floor"])
        pinned = stand.plant(MODEL, "hips", hips, "floor", plants["floor"], pinned={"roll": values["roll"]}, start=values, tries=0)
        self.assertTrue(free.held and pinned.held)
        self.assertEqual(pinned.values["roll"], values["roll"])
        # With its one spare coordinate pinned where the pose was made, the pose it was made in is the one left near it.
        for name in free.values:
            self.assertAlmostEqual(pinned.values[name], values[name], places=6, msg=name)
        self.assertNotIn("roll", pinned.ends)
        elsewhere = stand.plant(MODEL, "hips", hips, "floor", plants["floor"], pinned={"roll": values["roll"] + 20.0, "knee_varus": values["knee_varus"]})
        self.assertFalse(elsewhere.held)
        with self.assertRaisesRegex(ValueError, "toe_roll is no coordinate"):
            stand.plant(MODEL, "hips", hips, "floor", plants["floor"], pinned={"toe_roll": 0.0})

    def test_a_coordinate_with_no_room_is_left_where_it_is(self) -> None:
        stiff = simm.read_joints(PAIR.replace("begingencoord roll\nrange -45.0 45.0", "begingencoord roll\nrange 0.0 0.0"))
        rest = simm.placed(stiff, None, "floor")
        found = stand.plant(stiff, "hips", stand.moved(rest["hips"], (0.0, -0.2, 0.0)), "floor", rest["floor"])
        self.assertTrue(found.held)
        self.assertEqual(found.values["roll"], 0.0)
        self.assertEqual(stand.departure(stiff, {"roll": 0.0}), 0.0)

    def test_without_choosing_the_feet_are_held_and_no_pose_is_claimed(self) -> None:
        _, hips, plants = self.stood(7)
        found = stand.hold(MODEL, "hips", hips, plants, choose=False)
        self.assertTrue(found.held)
        self.assertFalse(found.least)
        chosen = stand.hold(MODEL, "hips", hips, plants)
        self.assertLessEqual(chosen.departs, found.departs + 1e-9)

    def test_a_start_is_where_the_search_begins(self) -> None:
        values, hips, plants = self.stood(8)
        # From the pose itself nothing has to move, so the pose is given back.
        found = stand.hold(MODEL, "hips", hips, plants, start=values, choose=False, tries=0)
        for name, at in values.items():
            self.assertAlmostEqual(found.values[name], at, places=9, msg=name)

    def test_every_coordinate_at_an_end_is_named(self) -> None:
        low = stand.moved(REST["hips"], (0.0, -1.2, 0.0))
        found = stand.hold(MODEL, "hips", low, PLANTS, choose=False)
        for name in found.ends:
            told = MODEL.coordinates[name]
            self.assertLessEqual(min(found.values[name] - told.low, told.high - found.values[name]), stand.AT_END)
        for name in set(found.values) - set(found.ends):
            told = MODEL.coordinates[name]
            self.assertGreater(min(found.values[name] - told.low, told.high - found.values[name]), stand.AT_END)


class ChoosingAgainTest(unittest.TestCase):
    """SLSQP can arrive at the least pose and run on to its last iteration without saying so."""

    def chosen(self, silent: int) -> tuple[stand.Held, int]:
        import scipy.optimize

        real, calls = scipy.optimize.minimize, 0

        def quiet(*given: object, **named: object) -> object:
            nonlocal calls
            calls += 1
            found = real(*given, **named)
            if calls <= silent:
                found.success = False
            return found

        hips = simm.placed(MODEL, anywhere(5), "floor")["hips"]
        with mock.patch.object(scipy.optimize, "minimize", quiet):
            return stand.plant(MODEL, "hips", hips, "floor", REST["floor"], tries=0), calls

    def test_a_solver_that_does_not_say_it_has_ended_is_begun_again_where_it_stopped(self) -> None:
        plain, once = self.chosen(0)
        again, twice = self.chosen(1)
        self.assertTrue(plain.least and again.least)
        self.assertEqual((once, twice), (1, 2))
        for name, value in plain.values.items():
            self.assertAlmostEqual(again.values[name], value, places=4)

    def test_a_solver_that_never_says_so_leaves_the_pose_held_and_not_chosen(self) -> None:
        found, calls = self.chosen(99)
        self.assertEqual(calls, stand.ROUNDS)
        self.assertTrue(found.held)
        self.assertFalse(found.least)

    def test_a_pose_the_solver_hands_back_that_departs_more_than_where_it_began_is_not_taken(self) -> None:
        import scipy.optimize

        hips = simm.placed(MODEL, anywhere(5), "floor")["hips"]
        began = stand.plant(MODEL, "hips", hips, "floor", REST["floor"], choose=False, tries=0)
        self.assertTrue(began.held)
        # Another pose that holds the same foot under the same hips, farther from rest than where the choosing begins.
        others = [stand.plant(MODEL, "hips", hips, "floor", REST["floor"], choose=False, start=anywhere(seed), tries=0) for seed in range(20, 40)]
        worse = max((one for one in others if one.held), key=lambda one: one.departs)
        self.assertGreater(worse.departs, began.departs + 1e-3)
        names = [name for name in stand.turned_by(MODEL, stand.chain(MODEL, "hips", "floor")) if MODEL.coordinates[name].high > MODEL.coordinates[name].low]

        def worse_and_sure(*given: object, **named: object) -> object:
            del given, named
            return mock.Mock(x=np.array([worse.values[name] for name in names]), success=True)

        with mock.patch.object(scipy.optimize, "minimize", worse_and_sure):
            found = stand.plant(MODEL, "hips", hips, "floor", REST["floor"], tries=0)
        self.assertTrue(found.held)
        self.assertFalse(found.least)
        for name, value in began.values.items():
            self.assertAlmostEqual(found.values[name], value, places=6)


class HoldTest(unittest.TestCase):
    def test_the_whole_is_only_as_good_as_its_worst_foot(self) -> None:
        legs = {foot: dict.fromkeys(stand.turned_by(MODEL, stand.chain(MODEL, "hips", foot)), 0.0) for foot in PLANTS}
        left = next(iter(legs["floor_L"]))
        cases = (
            ([(0.0, True, True), (0.3, False, False)], (0.3, False, False)),
            ([(0.3, False, False), (0.0, True, True)], (0.3, False, False)),
            ([(0.0, True, False), (0.0, True, True)], (0.0, True, False)),
            ([(0.0, True, True), (0.0, True, True)], (0.0, True, True)),
        )
        for each, whole in cases:
            with self.subTest(each=each):
                found = [stand.Held(legs[foot], off, held, least, 0.25, (left,) if foot == "floor_L" else ()) for foot, (off, held, least) in zip(PLANTS, each, strict=True)]
                with mock.patch.object(stand, "plant", side_effect=found):
                    both = stand.hold(MODEL, "hips", REST["hips"], PLANTS)
                self.assertEqual((both.off, both.held, both.least), whole)
                self.assertEqual((both.departs, both.ends), (0.5, (left,)))
                self.assertEqual(sorted(both.values), sorted({**legs["floor"], **legs["floor_L"]}))

    def test_two_planted_segments_on_one_leg_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "floor and foot are both held by ankle_angle"):
            stand.hold(MODEL, "hips", REST["hips"], {"floor": REST["floor"], "foot": REST["foot"]})

    def test_at_rest_nothing_moves(self) -> None:
        found = stand.hold(MODEL, "hips", REST["hips"], PLANTS)
        self.assertTrue(found.held and found.least)
        self.assertLess(found.departs, 1e-12)
        for name, at in found.values.items():
            self.assertAlmostEqual(at, 0.0, places=5, msg=name)

    def test_hips_moved_to_one_side_stand_as_the_mirror_of_hips_moved_to_the_other(self) -> None:
        for by in ((0.0, -0.3, 0.12), (0.1, -0.2, -0.07)):
            with self.subTest(by=by):
                one = stand.hold(MODEL, "hips", stand.moved(REST["hips"], by), PLANTS)
                other = stand.hold(MODEL, "hips", stand.moved(REST["hips"], (by[0], by[1], -by[2])), PLANTS)
                self.assertTrue(one.held and other.held and one.least and other.least)
                mirrored = swapped(other.values)
                for name, at in one.values.items():
                    self.assertAlmostEqual(at, mirrored[name], places=4, msg=name)
                self.assertAlmostEqual(one.departs, other.departs, places=9)

    def test_without_choosing_the_search_stops_at_the_first_foot_it_cannot_hold(self) -> None:
        up = stand.moved(REST["hips"], (0.0, 1.0, 0.0))
        found = stand.hold(MODEL, "hips", up, PLANTS, choose=False)
        self.assertFalse(found.held)
        self.assertEqual(set(found.values), set(stand.turned_by(MODEL, stand.chain(MODEL, "hips", "floor"))))
        self.assertEqual(set(stand.hold(MODEL, "hips", up, PLANTS).values), set(MODEL.coordinates))

    def test_no_plants_ask_for_nothing(self) -> None:
        found = stand.hold(MODEL, "hips", REST["hips"], {})
        self.assertTrue(found.held)
        self.assertEqual(found.values, {})
        self.assertEqual(found.off, 0.0)


def pretend(held: bool) -> stand.Held:
    return stand.Held({}, 0.0 if held else 1.0, held, False, 0.0, ())


class FarthestTest(unittest.TestCase):
    def test_the_last_distance_held_is_found_to_within_the_fineness_asked(self) -> None:
        asked: list[float] = []

        def until(edge: float):
            def one(far: float, before: stand.Held | None) -> stand.Held:
                asked.append(far)
                return pretend(far <= edge)

            return one

        for edge in (0.3721, 0.05, 0.9999):
            with self.subTest(edge=edge):
                reached, pose = stand.farthest(until(edge), 2.0, 0.1, 0.001)
                self.assertLessEqual(reached, edge)
                self.assertGreater(reached, edge - 0.001)
                self.assertIsNotNone(pose)
        self.assertLessEqual(max(asked), 1.0 + 0.1)

    def test_a_path_held_to_its_end_stops_at_its_end_and_one_never_held_at_its_start(self) -> None:
        reached, pose = stand.farthest(lambda far, before: pretend(True), 0.75, 0.2, 0.001)
        self.assertEqual(reached, 0.75)
        self.assertIsNotNone(pose)
        self.assertEqual(stand.farthest(lambda far, before: pretend(False), 0.75, 0.2, 0.001), (0.0, None))

    def test_each_step_starts_from_the_last_pose_held(self) -> None:
        given: list[stand.Held | None] = []

        def one(far: float, before: stand.Held | None) -> stand.Held:
            given.append(before)
            return stand.Held({"far": far}, 0.0, far <= 0.25, False, 0.0, ())

        reached, pose = stand.farthest(one, 1.0, 0.1, 0.01)
        assert pose is not None
        self.assertEqual(pose.values["far"], reached)
        self.assertIsNone(given[0])
        for before in given[1:]:
            assert before is not None
            self.assertLessEqual(before.values["far"], 0.25)

    def test_the_hips_of_the_pair_come_down_until_a_leg_gives_out(self) -> None:
        def lowered(far: float, before: stand.Held | None) -> stand.Held:
            return stand.hold(MODEL, "hips", stand.moved(REST["hips"], (0.0, -far, 0.0)), PLANTS, start=before.values if before else None, choose=False)

        reached, pose = stand.farthest(lowered, 2.0, 0.2, 0.002)
        assert pose is not None
        self.assertTrue(pose.held)
        self.assertGreater(reached, 0.3)
        self.assertLess(reached, 1.9)
        self.assertFalse(lowered(reached + 0.004, pose).held)


class FloodTest(unittest.TestCase):
    def test_a_region_is_filled_from_inside_and_stops_at_its_edge(self) -> None:
        cells = {(x, y) for x in range(-6, 7) for y in range(-6, 7)}
        disc = {cell for cell in cells if cell[0] ** 2 + cell[1] ** 2 <= 16}
        asked: list[tuple[int, int]] = []

        def one(cell: tuple[int, int], before: stand.Held | None) -> stand.Held:
            asked.append(cell)
            return pretend(cell in disc)

        found = stand.flood(one, (0, 0), cells)
        self.assertEqual(set(found), disc)
        # Nothing is asked beyond the cells beside the region.
        self.assertTrue(all(any((cell[0] + dx, cell[1] + dy) in disc for dx, dy in ((0, 0), *stand.BESIDE)) for cell in asked))

    def test_a_region_joined_only_at_a_corner_is_followed(self) -> None:
        cells = {(x, y) for x in range(6) for y in range(6)}
        stair = {(k, k) for k in range(6)}
        self.assertEqual(set(stand.flood(lambda cell, before: pretend(cell in stair), (0, 0), cells)), stair)

    def test_a_cell_is_tried_again_from_each_held_cell_beside_it(self) -> None:
        cells = {(x, 0) for x in range(4)} | {(x, 1) for x in range(4)}
        tries: dict[tuple[int, int], int] = {}

        def one(cell: tuple[int, int], before: stand.Held | None) -> stand.Held:
            tries[cell] = tries.get(cell, 0) + 1
            # (2, 1) is only found at the second asking, which comes from the second held cell beside it.
            return pretend(cell[1] == 0 or cell == (1, 1) or (cell == (2, 1) and tries[cell] == 2))

        found = stand.flood(one, (0, 0), cells)
        self.assertIn((2, 1), found)
        self.assertEqual(tries[(2, 1)], 2)
        # (0, 1) is never held, and is asked once from each of the three held cells beside it, corners included, and no more.
        self.assertNotIn((0, 1), found)
        self.assertEqual(tries[(0, 1)], 3)
        self.assertEqual(tries[(3, 1)], 3)

    def test_a_region_apart_is_found_only_by_probing(self) -> None:
        cells = {(x, 0) for x in range(12)}
        two = {(0, 0), (1, 0), (8, 0), (9, 0)}
        self.assertEqual(set(stand.flood(lambda cell, before: pretend(cell in two), (0, 0), cells)), {(0, 0), (1, 0)})
        self.assertEqual(set(stand.flood(lambda cell, before: pretend(cell in two), (0, 0), cells, probe=4)), two)

    def test_a_first_cell_that_is_not_held_or_not_there_finds_nothing(self) -> None:
        cells = {(0, 0), (1, 0)}
        self.assertEqual(stand.flood(lambda cell, before: pretend(False), (0, 0), cells), {})
        self.assertEqual(stand.flood(lambda cell, before: pretend(True), (5, 5), cells), {})

    def test_the_pose_beside_is_handed_on(self) -> None:
        cells = {(x, 0) for x in range(3)}
        seen: dict[tuple[int, int], stand.Held | None] = {}

        def one(cell: tuple[int, int], before: stand.Held | None) -> stand.Held:
            seen[cell] = before
            return stand.Held({"x": float(cell[0])}, 0.0, True, False, 0.0, ())

        stand.flood(one, (0, 0), cells)
        self.assertIsNone(seen[(0, 0)])
        self.assertEqual(seen[(1, 0)].values, {"x": 0.0})  # type: ignore[union-attr]
        self.assertEqual(seen[(2, 0)].values, {"x": 1.0})  # type: ignore[union-attr]


class TableTest(unittest.TestCase):
    def test_tidy_keeps_so_many_figures_all_the_way_down(self) -> None:
        self.assertEqual(table.tidy({"a": [1.23456789, {"b": -0.000123456}], "c": 7, "d": "x"}), {"a": [1.235, {"b": -0.0001235}], "c": 7, "d": "x"})
        self.assertEqual(table.tidy(-0.00000001, 2), -1e-08)
        # A float that rounds to nothing is written as zero and not as minus zero.
        self.assertEqual(str(table.tidy(-0.0)), "0.0")

    def test_what_is_dumped_reads_back_the_same(self) -> None:
        value = {"about": {"a": "one"}, "rows": ["#" * 60, "." * 60], "poses": {"rest": {"by": [0.0, 1.5, -2.0], "chosen": True}}, "count": 3}
        written = table.dump(value)
        self.assertEqual(json.loads(written), value)
        # One line to an innermost record, and one to a long row.
        self.assertIn('"rest": {"by": [0.0, 1.5, -2.0], "chosen": true}', written.splitlines()[-4])
        self.assertEqual(sum(line.strip().startswith('"' + "#" * 60) for line in written.splitlines()), 1)

    def test_differing_says_where_and_allows_numbers_a_share_apart(self) -> None:
        self.assertIsNone(table.differing({"a": [1, {"b": 2.5}]}, {"a": [1, {"b": 2.5}]}))
        self.assertEqual(table.differing({"a": [1, {"b": 2.5}]}, {"a": [1, {"b": 2.6}]}), "a.1.b: 2.5 for 2.6")
        self.assertEqual(table.differing({"a": 1}, {"a": 1, "c": 2}), "c: only in one")
        self.assertEqual(table.differing({"a": [1, 2]}, {"a": [1]}), "a: [1, 2] for [1]")
        self.assertIsNone(table.differing({"a": 1000.0}, {"a": 1000.05}, within=1e-4))
        # A file is told of by its path from a root, with strokes between its parts, or by its name alone when it lies outside.
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(table.named(root / "docs" / "bones" / "v6" / "tail.json", root), "docs/bones/v6/tail.json")
        self.assertEqual(table.named(root / "docs" / ".." / "docs" / "tail.json", root), "docs/tail.json")
        self.assertEqual(table.named(root.parent / "elsewhere" / "tail.json", root), "tail.json")
        self.assertEqual(table.differing({"a": 1000.0}, {"a": 1000.2}, within=1e-4), "a: 1000.0 for 1000.2")
        # Near nothing the share is of one, so that two small numbers are not held to their own size.
        self.assertIsNone(table.differing({"a": 1e-9}, {"a": 5e-5}, within=1e-4))
        # Words and truths are never near enough.
        self.assertEqual(table.differing({"a": True}, {"a": False}, within=10.0), "a: True for False")
        self.assertEqual(table.differing({"a": "x"}, {"a": "y"}, within=10.0), "a: 'x' for 'y'")


class ArchiveTest(unittest.TestCase):
    """The study opens an archive only if it is the one the inventory read."""

    def packed(self) -> bytes:
        held = io.BytesIO()
        with zipfile.ZipFile(held, "w") as archive:
            archive.writestr("legs/pair.jnt", PAIR)
        return held.getvalue()

    def test_the_archive_named_is_opened(self) -> None:
        data = self.packed()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legs.zip"
            path.write_bytes(data)
            source = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "folder": "legs", "joints": "pair.jnt"}
            model = bones_stand.joints(path, source)
        self.assertEqual(sorted(model.coordinates), sorted(MODEL.coordinates))

    def test_any_other_archive_is_refused(self) -> None:
        data = self.packed()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legs.zip"
            path.write_bytes(data)
            right = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "folder": "legs", "joints": "pair.jnt"}
            for wrong in ({**right, "sha256": "0" * 64}, {**right, "bytes": len(data) + 1}):
                with self.assertRaisesRegex(SystemExit, "is not the archive the inventory read"):
                    bones_stand.joints(path, wrong)


class StudyPiecesTest(unittest.TestCase):
    def test_easing_starts_and_ends_at_rest_and_never_turns_back(self) -> None:
        steps = [bones_stand.eased(k / 50) for k in range(51)]
        self.assertEqual((steps[0], steps[-1]), (0.0, 1.0))
        self.assertTrue(all(b >= a for a, b in itertools.pairwise(steps)))
        self.assertAlmostEqual(steps[25], 0.5)
        # Slow at the ends and fastest in the middle: the first step is a small part of the middle one.
        self.assertLess(steps[1] - steps[0], 0.2 * (steps[26] - steps[25]))
        self.assertLess(steps[50] - steps[49], 0.2 * (steps[26] - steps[25]))

    def test_only_a_coordinate_taken_to_an_end_is_said_to_have_moved_there(self) -> None:
        rest = {name: told.default for name, told in MODEL.coordinates.items()}
        self.assertEqual(bones_stand.moved_to_an_end(MODEL, rest), [])
        name = next(name for name, told in MODEL.coordinates.items() if told.high - told.default > 1.0)
        self.assertEqual(bones_stand.moved_to_an_end(MODEL, {**rest, name: MODEL.coordinates[name].high - 0.2}), [name])
        self.assertEqual(bones_stand.moved_to_an_end(MODEL, {**rest, name: MODEL.coordinates[name].high - 0.8}), [])


if __name__ == "__main__":
    unittest.main()
