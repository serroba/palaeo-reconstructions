"""Fitting a rigged model's lengths to a skeleton's: the arithmetic and the saved numbers.

Every shape and length in the arithmetic tests is made up. The last tests
read the numbers saved beside the review page. They check that those
numbers agree with each other, not that the animal is right.
"""

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = bool(importlib.util.find_spec("numpy"))
if HAVE:
    import numpy as np
    import refit_maths as maths

NEEDS = "needs NumPy"
REVIEW = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "refit-v1"
# A made-up model in file units and the skeleton it is fitted to, in metres.
MODEL = {
    "trunk": 2.0,
    "thigh.L": 1.0,
    "thigh.R": 0.8,
    "toe.L": 0.5,
    "head_length": 2.0,
    "head_width": 1.0,
    "neck_bones": 1.5,
    "neck_before": 0.5,
    "tail_bones": 4.0,
    "tail_before": 1.0,
    "whole": 9.0,
}
SKELETON = {
    "trunk": 20.0,
    "thigh": 12.0,
    "toe": 4.0,
    "head_length": 10.0,
    "head_width": 8.0,
    "neck": 8.0,
    "tail": 70.0,
}


def box(low, high):
    """A box as outward faces: unit normals and how far each face is from the origin."""
    normals = np.vstack([np.eye(3), -np.eye(3)])
    return normals, np.concatenate([np.array(high, float), -np.array(low, float)])


def corners(low, high):
    return np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])],
        dtype=float,
    )


@unittest.skipUnless(HAVE, NEEDS)
class FactorTest(unittest.TestCase):
    def test_the_trunk_sets_the_scale(self):
        self.assertEqual(maths.base(2.0, 20.0), 10.0)
        for trunks in ((0.0, 20.0), (2.0, 0.0), (-1.0, 20.0)):
            with self.assertRaises(ValueError):
                maths.base(*trunks)

    def test_a_segment_is_made_as_long_as_the_skeletons(self):
        self.assertAlmostEqual(maths.straight(1.0, 12.0, 10.0), 1.2)
        self.assertAlmostEqual(maths.straight(1.0, 12.0, 10.0) * 1.0 * 10.0, 12.0)
        with self.assertRaises(ValueError):
            maths.straight(0.0, 12.0, 10.0)

    def test_a_run_of_bones_allows_for_the_part_no_factor_reaches(self):
        # A tail of 4 units hangs 1 unit behind the hip. 7 units are wanted.
        self.assertAlmostEqual(maths.chain(70.0, 10.0, 1.0, 4.0), 1.5)
        # A neck of 1.5 units starts 0.5 units behind the shoulder.
        self.assertAlmostEqual(maths.chain(8.0, 10.0, -0.5, 1.5), 1.3 / 1.5)
        with self.assertRaises(ValueError):
            maths.chain(8.0, 10.0, 0.0, 0.0)

    def test_the_head_by_its_box_is_as_long_and_as_wide_as_the_skull(self):
        # By length it would be halved. By width it must stay at 0.8.
        self.assertAlmostEqual(maths.head(2.0, 1.0, 10.0, 8.0, 10.0), 0.8)
        self.assertAlmostEqual(maths.head(2.0, 1.0, 10.0, 4.0, 10.0), 0.5)

    def test_a_taper_runs_from_the_body_to_the_head(self):
        self.assertEqual(maths.taper(1, 0.5), [0.75])
        found = maths.taper(4, 0.6)
        self.assertEqual(len(found), 4)
        for value, wanted in zip(found, (0.95, 0.85, 0.75, 0.65), strict=True):
            self.assertAlmostEqual(value, wanted)
        self.assertEqual(maths.taper(3, 1.0), [1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            maths.taper(0, 0.5)

    def test_every_part_gets_its_factor(self):
        found = maths.factors(MODEL, SKELETON)
        self.assertEqual(found["scale"], 10.0)
        self.assertAlmostEqual(found["thigh.L"], 1.2)
        self.assertAlmostEqual(found["thigh.R"], 1.5)
        self.assertAlmostEqual(found["toe.L"], 0.8)
        self.assertAlmostEqual(found["head"], 0.8)
        self.assertAlmostEqual(found["neck"], 1.3 / 1.5)
        self.assertAlmostEqual(found["tail"], 1.5)
        # Lengths that are not fitted get no factor.
        self.assertNotIn("whole", found)
        self.assertNotIn("trunk", found)

    def test_a_factor_that_can_only_be_a_wrong_measurement_is_refused(self):
        with self.assertRaisesRegex(ValueError, "thigh.L"):
            maths.factors({**MODEL, "thigh.L": 0.01}, SKELETON)

    def test_a_refitted_model_is_compared_with_the_skeleton(self):
        found = maths.off({"thigh.L": 1.2, "thigh.R": 1.26, "whole": 9.0}, SKELETON, 10.0)
        self.assertEqual(set(found), {"thigh.L", "thigh.R"})
        self.assertAlmostEqual(found["thigh.L"], 0.0)
        self.assertAlmostEqual(found["thigh.R"], 0.05)

    def test_two_animals_are_compared_frame_by_frame(self):
        self.assertAlmostEqual(maths.followed([0.0, 0.1, 0.2], [0.0, 0.3, 0.2]), 0.2)
        self.assertEqual(maths.followed([], []), 0.0)
        with self.assertRaises(ValueError):
            maths.followed([0.0], [0.0, 0.1])


@unittest.skipUnless(HAVE, NEEDS)
class StretchTest(unittest.TestCase):
    def test_a_stretch_lengthens_one_way_and_keeps_the_others(self):
        way = np.array([3.0, 4.0, 0.0])
        made = maths.stretch(way, 2.0)
        np.testing.assert_allclose(made @ way, 2 * way)
        np.testing.assert_allclose(made @ np.array([-4.0, 3.0, 0.0]), [-4.0, 3.0, 0.0])
        np.testing.assert_allclose(made @ np.array([0.0, 0.0, 5.0]), [0.0, 0.0, 5.0])
        # A stretch is the same turned round: it has no left or right of its own.
        np.testing.assert_allclose(made, maths.stretch(-way, 2.0))

    def test_a_stretch_can_narrow_what_is_across_it(self):
        made = maths.stretch(np.array([0.0, 2.0, 0.0]), 1.5, 0.5)
        np.testing.assert_allclose(made, np.diag([0.5, 1.5, 0.5]))
        np.testing.assert_allclose(maths.stretch(np.array([1.0, 1.0, 1.0]), 0.7, 0.7), 0.7 * np.eye(3))
        with self.assertRaises(ValueError):
            maths.stretch(np.zeros(3), 2.0)

    def test_a_joint_follows_the_joints_before_it(self):
        # A leg of three joints. The thigh is doubled and the shank halved.
        pivots = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, -3.0], [1.0, 0.0, -3.0]])
        stretches = np.array(
            [
                maths.stretch(pivots[1] - pivots[0], 2.0),
                maths.stretch(pivots[2] - pivots[1], 0.5),
                np.eye(3),
                np.eye(3),
            ]
        )
        moved = maths.carried([-1, 0, 1, 2], pivots, stretches)
        np.testing.assert_allclose(moved, [[0, 0, 0], [0, 0, -2], [0, 0, -3], [1, 0, -3]])

    def test_a_length_between_two_joints_is_scaled_whatever_way_the_bone_points(self):
        # The next joint lies off to one side of the first. Stretching along
        # the line between them scales that length and nothing else.
        pivots = np.array([[0.0, 0.0, 0.0], [0.3, -0.4, -1.2]])
        made = maths.stretch(pivots[1] - pivots[0], 0.72)
        moved = maths.carried([-1, 0], pivots, np.array([made, np.eye(3)]))
        self.assertAlmostEqual(
            float(np.linalg.norm(moved[1] - moved[0])),
            0.72 * float(np.linalg.norm(pivots[1] - pivots[0])),
        )

    def test_joints_must_be_listed_after_the_joint_they_hang_from(self):
        with self.assertRaises(ValueError):
            maths.carried([1, -1], np.zeros((2, 3)), np.repeat(np.eye(3)[None], 2, axis=0))

    def test_the_skin_follows_each_joint_by_its_share(self):
        pivots = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        stretches = np.array([maths.stretch(np.array([0.0, 0.0, -1.0]), 2.0), np.eye(3)])
        moved = maths.carried([-1, 0], pivots, stretches)
        points = np.array([[0.1, 0.0, -0.5], [0.1, 0.0, -1.5], [0.1, 0.0, -1.0], [5.0, 5.0, 5.0]])
        shares = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.0, 0.0]])
        found = maths.skinned(points, shares, pivots, moved, stretches)
        # Skin on the thigh is stretched with it and keeps its distance from the bone.
        np.testing.assert_allclose(found[0], [0.1, 0.0, -1.0])
        # Skin below the knee is carried down and not stretched.
        np.testing.assert_allclose(found[1], [0.1, 0.0, -2.5])
        # At the joint itself both bones agree, so shared skin does not tear.
        np.testing.assert_allclose(found[2], [0.1, 0.0, -2.0])
        # Skin that follows no joint stays where it was.
        np.testing.assert_allclose(found[3], [5.0, 5.0, 5.0])

    def test_nothing_moves_when_nothing_is_stretched(self):
        pivots = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        same = np.repeat(np.eye(3)[None], 3, axis=0)
        moved = maths.carried([-1, 0, 1], pivots, same)
        np.testing.assert_allclose(moved, pivots)
        points = np.array([[0.3, 0.7, 0.1], [0.2, 1.9, 0.8]])
        shares = np.array([[0.2, 0.8, 0.0], [0.0, 0.4, 0.6]])
        np.testing.assert_allclose(maths.skinned(points, shares, pivots, moved, same), points)


@unittest.skipUnless(HAVE, NEEDS)
class FitTest(unittest.TestCase):
    def test_the_lowest_point_of_a_curve_is_found(self):
        where, value = maths.golden(lambda x: (x - 0.3) ** 2 + 2.0, -5.0, 5.0, 60)
        self.assertAlmostEqual(where, 0.3, places=6)
        self.assertAlmostEqual(value, 2.0)

    def test_the_lowest_point_of_a_bowl_of_planes_is_found(self):
        # A four-sided funnel with its point at (1, -2), 3 high.
        slopes = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
        heights = np.array([2.0, 4.0, 7.0, -1.0])
        u, v, height = maths.lowest(slopes, heights, 10.0)
        self.assertAlmostEqual(u, 1.0, places=5)
        self.assertAlmostEqual(v, -2.0, places=5)
        self.assertAlmostEqual(height, 3.0, places=5)

    def test_points_outside_a_shape_are_told_from_points_inside(self):
        found = maths.beyond(
            np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, -2.0, 0.5], [0.9, 0.9, 0.9]]),
            *box((-1, -1, -1), (1, 1, 1)),
        )
        np.testing.assert_allclose(found, [-1.0, 0.5, 1.0, -0.1])

    def test_a_shape_is_slid_to_where_it_fits_best(self):
        room = box((-1, -1, -1), (1, 3, 2))
        middle = np.array([0.0, 1.0, 0.5])
        # A unit box in a room 2 by 4 by 3, wherever it starts: the width
        # leaves the least to spare.
        for low in ((-0.5, 3.0, -4.0), (-0.5, 300.0, 75.0)):
            shape = corners(low, tuple(value + 1.0 for value in low))
            along, up, left = maths.settle(shape, *room, middle)
            self.assertAlmostEqual(left, -0.5, places=5)
            slid = shape + np.array([0.0, along, up])
            self.assertLessEqual(float(maths.beyond(slid, *room).max()), -0.5 + 1e-5)

    def test_a_shape_too_wide_sticks_out_however_it_is_slid(self):
        shape = corners((-2.0, 0.0, 0.0), (2.0, 1.0, 1.0))
        found = maths.settle(shape, *box((-1, -1, -1), (1, 3, 2)), np.array([0.0, 1.0, 0.5]))
        self.assertAlmostEqual(found[2], 1.0, places=5)

    def test_a_shape_fills_a_room_of_its_own_size_exactly(self):
        shape = corners((-1.0, 5.0, 5.0), (1.0, 9.0, 8.0))
        along, up, left = maths.settle(shape, *box((-1, -1, -1), (1, 3, 2)), np.zeros(3))
        self.assertAlmostEqual(left, 0.0, places=5)
        self.assertAlmostEqual(along, -6.0, places=4)
        self.assertAlmostEqual(up, -6.0, places=4)

    def test_the_smallest_room_that_holds_a_shape(self):
        room = box((-2, -4, -6), (2, 4, 6))
        middle = np.zeros(3)
        # The same shape at half the size, wherever it starts.
        for shift in ((0.0, 0.0, 0.0), (0.0, 30.0, -7.0), (0.0, -4000.0, 900.0)):
            shape = corners((-1, -2, -3), (1, 2, 3)) + np.array(shift)
            self.assertAlmostEqual(maths.smallest(shape, *room, middle), 0.5, places=5)
        # A shape wide for its length is held by its width.
        wide = corners((-1.5, -1, -1), (1.5, 1, 1))
        self.assertAlmostEqual(maths.smallest(wide, *room, middle), 0.75, places=5)
        # Sliding is free along Y and Z, so where the room is scaled about
        # along them does not matter.
        self.assertAlmostEqual(
            maths.smallest(wide, *room, np.array([0.0, 3.0, -5.0])), 0.75, places=5
        )

    def test_a_shape_is_not_slid_sideways(self):
        # Off the mid-plane by 1, the shape needs a room that reaches it.
        shape = corners((0.0, -1, -1), (2.0, 1, 1))
        self.assertAlmostEqual(
            maths.smallest(shape, *box((-2, -4, -6), (2, 4, 6)), np.zeros(3)), 1.0, places=5
        )

    def test_the_point_a_room_is_scaled_about_must_be_in_it(self):
        shape, room = corners((-1, -1, -1), (1, 1, 1)), box((-2, -4, -6), (2, 4, 6))
        for fit in (maths.smallest, maths.settle):
            with self.assertRaises(ValueError):
                fit(shape, *room, np.array([0.0, 5.0, 0.0]))


class SavedNumbersTest(unittest.TestCase):
    """What was saved beside the review page agrees with itself."""

    @classmethod
    def setUpClass(cls):
        cls.refit = json.loads((REVIEW / "refit.json").read_text(encoding="utf-8"))
        cls.skeleton = json.loads((REVIEW / "skeleton.json").read_text(encoding="utf-8"))

    def test_the_skeleton_is_the_one_the_refit_used(self):
        self.assertEqual(self.refit["skeleton_m"], self.skeleton["lengths"])
        self.assertEqual(self.refit["skeleton_widths_m"], self.skeleton["widths"])
        self.assertEqual(self.refit["source"]["skeleton"], self.skeleton["source"])
        self.assertEqual(self.refit["version"], self.skeleton["version"])

    def test_the_scale_makes_the_two_trunks_as_long(self):
        scale = self.refit["metres_for_one_file_unit"]
        self.assertGreater(scale, 0)
        for animal in ("original_m", "refit_m"):
            self.assertAlmostEqual(
                self.refit[animal]["trunk"], self.skeleton["lengths"]["trunk"], places=3
            )

    def test_every_fitted_length_is_the_skeletons(self):
        wanted = self.skeleton["lengths"]
        fitted = [name for name in self.refit["factor"] if name != "head"]
        self.assertEqual(len(fitted), 16)
        for name in fitted:
            found = self.refit["refit_m"][name]
            self.assertLess(abs(found / wanted[name.partition(".")[0]] - 1), 0.005, name)

    def test_each_limb_factor_is_the_refit_over_the_original(self):
        for name, factor in self.refit["factor"].items():
            if "." not in name:
                continue
            ratio = self.refit["refit_m"][name] / self.refit["original_m"][name]
            self.assertLess(abs(ratio / factor - 1), 0.002, name)

    def test_the_head_is_scaled_evenly_and_no_smaller_than_its_box_allows(self):
        factor = self.refit["factor"]["head"]
        for name in ("head_length", "head_width", "head_height"):
            ratio = self.refit["refit_m"][name] / self.refit["original_m"][name]
            self.assertLess(abs(ratio / factor - 1), 0.002, name)
        self.assertGreaterEqual(factor, self.refit["head_factor_by_box"])
        self.assertLess(factor, 1.0)

    def test_what_was_not_fitted_did_not_change(self):
        for name in ("hip_apart", "shoulder_apart", "trunk_width", "trunk_depth"):
            self.assertAlmostEqual(
                self.refit["refit_m"][name], self.refit["original_m"][name], places=3
            )

    def test_the_neck_narrows_towards_the_head(self):
        girths = self.refit["neck_girth"]
        self.assertEqual(girths, sorted(girths, reverse=True))
        self.assertLess(girths[0], 1.0)
        self.assertGreater(girths[-1], self.refit["factor"]["head"])

    def test_every_clip_keeps_the_refit_on_the_originals_ground(self):
        self.assertEqual(set(self.refit["ground"]), {"01_Idle", "02_Walk", "03_Run", "04_Attack"})
        for name, found in self.refit["ground"].items():
            self.assertLess(found["lowest_points_apart_m"], 0.001, name)
            self.assertGreaterEqual(found["planted_foot_left_hanging_m"], 0.0, name)
            self.assertLessEqual(
                found["pelvis_raised_m"]["least"], found["pelvis_raised_m"]["most"], name
            )

    def test_volumes_and_shares_are_possible(self):
        volumes = self.refit["skin_volume_m3"]
        self.assertTrue(0 < volumes["refit"] < volumes["original"])
        for animal in self.refit["bones"].values():
            for hull in animal["by_hull"].values():
                self.assertTrue(0.0 <= hull["outside_share"] <= 1.0)
                self.assertGreaterEqual(hull["farthest_outside_m"], 0.0)
        self.assertTrue(math.isfinite(self.refit["metres_for_one_file_unit"]))


if __name__ == "__main__":
    unittest.main()
