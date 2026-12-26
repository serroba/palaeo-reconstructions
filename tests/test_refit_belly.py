"""Tests for the arithmetic that brings a belly down over the bones of its trunk.

The animals here are made up: ovals of bone inside ovals of skin, whose
answers are known. One class holds the arithmetic to the by-direction
studies' own, which is made with SciPy. The last two check the numbers
and pictures the ninth refit's review holds.
"""

import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
if HAVE:
    import numpy as np
    import refit_belly_chart as drawing
    import refit_belly_maths as belly
    import refit_motion_chart as chart
    from bodyvolume import direction, direction_rule
    from scipy.spatial import ConvexHull

NEEDS = "needs NumPy and SciPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "refit-v9"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
FACTORS = (1.08, 1.04, 1.18)


def oval(size, at=(0.0, 0.0, 0.0), around=24, rings=12):
    """The points and triangles of an oval solid, its triangles' corners in order as seen from outside."""
    points = [(0.0, 0.0, 1.0)]
    for ring in range(1, rings):
        tilt = math.pi * ring / rings
        points += [(math.sin(tilt) * math.cos(2 * math.pi * at_ / around), math.sin(tilt) * math.sin(2 * math.pi * at_ / around), math.cos(tilt)) for at_ in range(around)]
    points.append((0.0, 0.0, -1.0))
    faces = []
    for at_ in range(around):
        after = (at_ + 1) % around
        faces.append((0, 1 + at_, 1 + after))
        last = 1 + (rings - 2) * around
        faces.append((len(points) - 1, last + after, last + at_))
        for ring in range(rings - 2):
            a, b = 1 + ring * around, 1 + (ring + 1) * around
            faces += [(a + at_, b + at_, b + after), (a + at_, b + after, a + after)]
    return np.array(points) * np.array(size) + np.array(at), np.array(faces, dtype=np.int64)


def hull_edges(points):
    """Each edge of the convex hull of some points, once."""
    return belly.edges_of(ConvexHull(points).simplices.astype(np.int64))


def animal(skin_deep=0.45, at=(5.0, 0.0, 2.0)):
    """A made-up trunk that runs along Y: bones a metre deep, a skin of another depth, and one side of the skin a limb's."""
    bones, _ = oval((0.3, 1.5, 0.5), at)
    skin, faces = oval((0.5, 2.0, skin_deep), at, around=48, rings=24)
    share = np.where(skin[:, 0] > at[0] + 0.3, 0.0, 1.0)
    head = np.array([at[0], at[1] + 3.0, at[2]])
    return {"bones": bones, "edges": hull_edges(bones), "skin": skin, "faces": faces, "share": share, "head": head, "at": np.array(at)}


def fit_of(made, passes=5, ramp=0.3, rounds=12, near=0.002, share=None):
    share = made["share"] if share is None else share
    return belly.fitted(made["skin"], made["faces"], share, made["skin"], [made["bones"]], [made["edges"]], made["head"], FACTORS, ramp, passes, 0.5, rounds, near)


@unittest.skipUnless(HAVE, NEEDS)
class LaidAlongItsLengthTest(unittest.TestCase):
    def test_a_trunk_that_runs_along_y_keeps_the_scenes_axes(self):
        made = animal()
        about, axes = belly.laid(made["bones"], made["head"])
        np.testing.assert_allclose(about, made["at"], atol=1e-9)
        np.testing.assert_allclose(axes, np.eye(3), atol=1e-9)

    def test_its_head_says_which_way_is_forward(self):
        made = animal()
        _, axes = belly.laid(made["bones"], made["head"] - np.array([0.0, 6.0, 0.0]))
        np.testing.assert_allclose(axes, np.diag([-1.0, -1.0, 1.0]), atol=1e-9)

    def test_the_axes_are_at_right_angles_and_up_stays_up(self):
        turn = np.array([[math.cos(0.4), -math.sin(0.4), 0.0], [math.sin(0.4), math.cos(0.4), 0.0], [0.0, 0.0, 1.0]])
        made = animal()
        _, axes = belly.laid(made["bones"] @ turn.T, made["head"] @ turn.T)
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(axes[:, 2], [0.0, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(axes[:, 1], turn @ np.array([0.0, 1.0, 0.0]), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0)


@unittest.skipUnless(HAVE, NEEDS)
class CutTest(unittest.TestCase):
    def setUp(self):
        corners = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (0.0, 4.0) for z in (-0.5, 0.5)])
        self.box = (corners, hull_edges(corners))

    def test_a_station_cuts_a_box_where_its_edges_pass_it(self):
        found = belly.crossed(self.box, 1.0)
        np.testing.assert_allclose(found[:, 1], 1.0, atol=1e-12)
        # The four long edges, and the edges that cross a face from corner to corner, which lie between them.
        flat = {(round(x, 9), round(z, 9)) for x, _, z in found.tolist()}
        self.assertLessEqual({(-1.0, -0.5), (-1.0, 0.5), (1.0, -0.5), (1.0, 0.5)}, flat)
        self.assertTrue(all(abs(x) == 1.0 or abs(z) == 0.5 for x, z in flat))

    def test_a_station_beyond_a_box_cuts_nothing(self):
        self.assertEqual(len(belly.crossed(self.box, 5.0)), 0)

    def test_a_slab_holds_the_corners_within_it_and_both_cuts(self):
        within = belly.between(self.box, 1.0, 2.0)
        self.assertEqual(within.shape[1], 2)
        self.assertEqual(len(within), 2 * len(belly.crossed(self.box, 1.0)))
        # A slab that holds an end of the box holds that end's four corners and one cut.
        self.assertEqual(len(belly.between(self.box, -1.0, 2.0)), 4 + len(belly.crossed(self.box, 2.0)))

    def test_a_reach_is_how_far_points_go_in_each_direction(self):
        flat = np.array([[-1.0, -0.5], [1.0, -0.5], [1.0, 0.5], [-1.0, 0.5]])
        found = belly.reach(flat, belly.outward())
        self.assertAlmostEqual(found[0], 1.0)
        self.assertAlmostEqual(found[belly.UP], 0.5)
        self.assertAlmostEqual(found[belly.DOWN], 0.5)
        self.assertAlmostEqual(found[belly.WAYS // 8], 1.5 / math.sqrt(2))

    def test_directions_go_round_from_the_right_by_way_of_up(self):
        round_ = belly.outward()
        np.testing.assert_allclose(round_[[0, belly.UP, belly.WAYS // 2, belly.DOWN]], [[1, 0], [0, 1], [-1, 0], [0, -1]], atol=1e-12)
        np.testing.assert_allclose(round_, direction_rule.outward(), atol=1e-15)

    def test_the_middle_of_an_outline_is_its_centre_of_area(self):
        flat = np.array([[2.0, 1.0], [6.0, 1.0], [6.0, 3.0], [2.0, 3.0]])
        np.testing.assert_allclose(belly.outline_middle(flat), [4.0, 2.0], atol=1e-9)
        # A point inside adds nothing, and more points along a side add nothing.
        np.testing.assert_allclose(belly.outline_middle(np.vstack([flat, [[3.0, 2.0], [4.0, 1.0]]])), [4.0, 2.0], atol=1e-9)

    def test_stations_divide_the_hulls_length_evenly(self):
        bounds = belly.stations([self.box], 8)
        np.testing.assert_allclose(bounds, np.linspace(0.0, 4.0, 9), atol=1e-12)

    def test_every_slab_of_a_box_reaches_as_far_as_the_box(self):
        skin = (self.box[0] * np.array([1.5, 1.0, 2.0]), self.box[1])
        cut = belly.measured([self.box], skin, 8)
        np.testing.assert_allclose(cut.hull[:, [0, belly.UP, belly.DOWN]], np.tile([1.0, 0.5, 0.5], (8, 1)), atol=1e-9)
        np.testing.assert_allclose(cut.skin[:, [0, belly.UP, belly.DOWN]], np.tile([1.5, 1.0, 1.0], (8, 1)), atol=1e-9)
        np.testing.assert_allclose(cut.middle, 0.0, atol=1e-9)
        np.testing.assert_allclose(cut.length, 0.5, atol=1e-12)

    def test_only_skin_the_bodys_own_bones_hold_is_measured(self):
        made = animal()
        points, edges = belly.own_skin(made["skin"], made["faces"], made["share"])
        self.assertEqual(len(points), int((made["share"] >= belly.OWN).sum()))
        self.assertLess(len(edges), len(belly.edges_of(made["faces"])))
        self.assertLessEqual(float(points[:, 0].max()), made["at"][0] + 0.3)
        whole = belly.region(made["skin"], made["faces"], np.ones(len(made["skin"])), [made["bones"]], [made["edges"]], made["head"])
        own = belly.region(made["skin"], made["faces"], made["share"], [made["bones"]], [made["edges"]], made["head"])
        self.assertLess(float(own.skin[10, 0]), float(whole.skin[10, 0]) - 0.1)
        self.assertAlmostEqual(float(own.skin[10, belly.WAYS // 2]), float(whole.skin[10, belly.WAYS // 2]))


@unittest.skipUnless(HAVE, NEEDS)
class AsTheByDirectionStudiesCutTest(unittest.TestCase):
    """The cuts made here without SciPy are the cuts `bodyvolume.direction` makes with it."""

    @classmethod
    def setUpClass(cls):
        # A trunk that runs neither along an axis nor level across, with a limb's skin down one side.
        turn = np.array([[math.cos(0.3), -math.sin(0.3), 0.0], [math.sin(0.3), math.cos(0.3), 0.0], [0.0, 0.0, 1.0]])
        made = animal()
        bones, skin = made["bones"] * np.array([1.0, 1.0, 1.0]), made["skin"]
        bones = bones + np.array([0.0, 0.2, -0.03]) * ((bones[:, 1:2] - made["at"][1]) ** 2)
        cls.made = {**made, "bones": bones @ turn.T, "skin": skin @ turn.T, "head": made["head"] @ turn.T}
        cls.made["edges"] = hull_edges(cls.made["bones"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "animal.npz"
            np.savez(path, skin=cls.made["skin"], faces=made["faces"], share=made["share"], head=cls.made["head"], **{"hull Torso 1": cls.made["bones"]})
            cls.theirs = direction_rule.field(direction.fossil_slabs(path, "Torso"))
        cls.mine = belly.region(cls.made["skin"], made["faces"], made["share"], [cls.made["bones"]], [cls.made["edges"]], cls.made["head"])

    def test_the_hull_reaches_the_same(self):
        np.testing.assert_allclose(self.mine.hull, self.theirs.hull, atol=1e-9)

    def test_the_skin_reaches_the_same(self):
        np.testing.assert_allclose(self.mine.skin, self.theirs.skin, atol=1e-9)

    def test_the_middles_and_the_lengths_are_the_same(self):
        np.testing.assert_allclose(self.mine.middle, self.theirs.middle, atol=1e-9)
        np.testing.assert_allclose(self.mine.length, self.theirs.length, atol=1e-9)

    def test_the_rule_gives_the_same_skin(self):
        np.testing.assert_allclose(belly.blend(), direction_rule.blend(), atol=1e-15)
        theirs = direction_rule.predicted(self.theirs, direction_rule.blend() @ np.log(FACTORS))
        np.testing.assert_allclose(belly.predicted(self.mine.hull, *FACTORS), theirs, atol=1e-9)

    def test_the_lowest_bone_is_the_same(self):
        mine, theirs = belly.lowest(self.mine), direction_rule.lowest(self.theirs)
        self.assertEqual(mine["slab"], theirs["slab"])
        self.assertAlmostEqual(mine["bone_outside"], theirs["bone_outside_m"], places=9)
        self.assertAlmostEqual(mine["skin_over_hull_below"], theirs["skin_over_hull_below"], places=9)


@unittest.skipUnless(HAVE, NEEDS)
class RuleTest(unittest.TestCase):
    def test_straight_up_down_and_to_a_side_take_one_factor_each(self):
        found = belly.blend()
        np.testing.assert_allclose(found.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(found[[belly.UP, belly.DOWN, 0, belly.WAYS // 2]], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], atol=1e-12)

    def test_a_reach_is_the_hulls_times_its_factor(self):
        hull = np.full((3, belly.WAYS), 2.0)
        found = belly.predicted(hull, *FACTORS)
        np.testing.assert_allclose(found[:, [belly.UP, belly.DOWN, 0]], np.tile(2.0 * np.array(FACTORS), (3, 1)), atol=1e-12)
        self.assertTrue((found >= 2.0 * min(FACTORS) - 1e-12).all() and (found <= 2.0 * max(FACTORS) + 1e-12).all())


@unittest.skipUnless(HAVE, NEEDS)
class DeepenedTest(unittest.TestCase):
    def setUp(self):
        slabs = 4
        self.cut = belly.Cut(np.ones((slabs, belly.WAYS)), np.ones((slabs, belly.WAYS)), np.array([[0.0, 0.2]] * slabs), np.linspace(0.0, 4.0, slabs + 1))

    def test_the_move_is_whole_along_the_hull_and_eases_to_nothing_beyond_it(self):
        along = np.array([-1.5, -1.0, -0.5, 0.0, 2.0, 4.0, 4.5, 5.0, 6.0])
        np.testing.assert_allclose(belly.fade(along, self.cut.bounds, 1.0), [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-12)

    def test_a_height_below_the_middle_is_multiplied_and_nothing_else_moves(self):
        points = np.array([[0.3, 2.0, 0.2], [0.3, 2.0, 0.9], [0.3, 2.0, -0.3], [-0.7, 2.0, -0.8]])
        moves = belly.deepened(points, self.cut, np.full(4, 1.5), 1.0)
        np.testing.assert_allclose(moves[:, :2], 0.0, atol=1e-15)
        np.testing.assert_allclose(moves[:, 2], [0.0, 0.0, -0.25, -0.5], atol=1e-12)

    def test_the_lowest_point_of_a_slab_lands_where_its_number_puts_it(self):
        number = 1.3
        low = np.array([[0.0, 2.0, 0.2 - 0.8]])
        moved = low + belly.deepened(low, self.cut, np.full(4, number), 1.0)
        self.assertAlmostEqual(0.2 - float(moved[0, 2]), 0.8 * number)

    def test_a_number_is_taken_between_the_slabs_on_either_side(self):
        deeper = np.array([1.0, 1.0, 2.0, 2.0])
        points = np.array([[0.0, y, -0.8] for y in (0.5, 1.5, 2.0, 2.5, 3.5)])
        np.testing.assert_allclose(belly.deepened(points, self.cut, deeper, 1.0)[:, 2], [0.0, 0.0, -0.5, -1.0, -1.0], atol=1e-12)

    def test_numbers_of_one_move_nothing(self):
        points = np.random.default_rng(3).normal(size=(50, 3))
        np.testing.assert_allclose(belly.deepened(points, self.cut, np.ones(4), 1.0), 0.0, atol=1e-15)


@unittest.skipUnless(HAVE, NEEDS)
class FittedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.made = animal()
        cls.fit = fit_of(cls.made)
        cls.about, cls.axes = belly.laid(cls.made["bones"], cls.made["head"])

    def cut_of(self, points):
        made = self.made
        return belly.region(points, made["faces"], made["share"], [made["bones"]], [made["edges"]], made["head"])

    def test_the_bones_showed_below_the_skin(self):
        low = belly.lowest(self.fit.before)
        self.assertIn(low["slab"], (9, 10))
        self.assertAlmostEqual(low["bone_outside"], 0.05, delta=0.01)

    def test_only_slabs_whose_skin_is_short_are_asked(self):
        down = belly.DOWN
        short = self.fit.before.skin[:, down] < self.fit.guess[:, down]
        np.testing.assert_array_equal(self.fit.asked, short)
        self.assertTrue(self.fit.asked.any() and not self.fit.asked.all())
        np.testing.assert_allclose(self.fit.deeper[~self.fit.asked], 1.0)
        # A slab at the end of a run may be given all it needs by its neighbour, and is then left at one.
        self.assertTrue((self.fit.deeper >= 1.0).all())
        self.assertGreater(float(np.median(self.fit.deeper[self.fit.asked])), 1.05)

    def test_the_lowest_points_come_to_where_the_rule_puts_them(self):
        self.assertLess(min(self.fit.left), 0.05)
        self.assertLess(min(self.fit.left), self.fit.left[0])

    def test_the_round_kept_is_the_one_that_left_least(self):
        down = belly.DOWN
        after = self.cut_of(self.made["skin"] + self.fit.moves)
        np.testing.assert_allclose(after.skin, self.fit.after.skin, atol=1e-9)
        off = float(np.abs(after.skin[self.fit.asked, down] / self.fit.guess[self.fit.asked, down] - 1).max())
        self.assertAlmostEqual(off, min(self.fit.left), places=9)

    def test_the_bones_are_covered(self):
        low = belly.lowest(self.fit.after)
        self.assertLess(low["bone_outside"], -0.01)
        self.assertAlmostEqual(low["skin_over_hull_below"], FACTORS[1], delta=0.03)

    def test_nothing_moves_sideways_along_the_trunk_or_upward(self):
        moves = self.fit.moves
        self.assertLess(float(np.abs(moves[:, :2]).max()), 1e-12)
        self.assertLessEqual(float(moves[:, 2].max()), 1e-12)
        self.assertGreater(float(-moves[:, 2].min()), 0.05)

    def test_the_back_does_not_move(self):
        top = self.made["skin"][:, 2] > self.made["at"][2] + 0.25
        self.assertLess(float(np.abs(self.fit.moves[top]).max()), 1e-4)
        np.testing.assert_allclose(self.fit.after.skin[:, belly.UP], self.fit.before.skin[:, belly.UP], atol=1e-6)
        np.testing.assert_allclose(self.fit.after.hull, self.fit.before.hull, atol=0)

    def test_a_limbs_skin_moves_only_as_evening_carries(self):
        limb = self.made["share"] < belly.OWN
        self.assertGreater(float(np.abs(self.fit.moves[limb]).max()), 0.0)
        self.assertLess(float(np.abs(self.fit.moves[limb]).max()), 0.5 * float(np.abs(self.fit.moves).max()))
        unevened = fit_of(self.made, passes=0)
        self.assertLess(float(np.abs(unevened.moves[limb]).max()), 1e-12)
        own = (self.made["skin"] - self.about) @ self.axes
        raw = belly.deepened(own, unevened.before, unevened.deeper, 0.3) * (~limb)[:, None]
        np.testing.assert_allclose(unevened.moves, raw @ self.axes.T, atol=1e-12)

    def test_before_evening_nothing_at_the_middle_of_the_bones_or_above_it_moves(self):
        unevened = fit_of(self.made, passes=0)
        level = float(unevened.before.middle[:, 1].max()) + float(self.about[2])
        self.assertLess(float(np.abs(unevened.moves[self.made["skin"][:, 2] >= level]).max()), 1e-12)

    def test_the_trunk_gets_no_wider(self):
        sides = [0, belly.WAYS // 2]
        self.assertTrue((self.fit.after.skin[:, sides] <= self.fit.before.skin[:, sides] + 1e-9).all())

    def test_points_in_one_place_move_as_one(self):
        made = dict(self.made)
        # A seam: a second point where one already is, held by a limb.
        twin = int(np.argmin(made["skin"][:, 2]))
        made["skin"] = np.vstack([made["skin"], made["skin"][twin]])
        made["share"] = np.append(made["share"], 0.0)
        fit = fit_of(made)
        np.testing.assert_allclose(fit.moves[-1], fit.moves[twin], atol=1e-12)
        self.assertGreater(float(np.abs(fit.moves[twin]).max()), 0.01)

    def test_a_skin_that_is_deep_enough_everywhere_is_refused(self):
        with self.assertRaises(ValueError):
            fit_of(animal(skin_deep=0.6))

    def test_an_animal_that_stands_elsewhere_and_faces_another_way_moves_the_same(self):
        turn = np.array([[math.cos(0.7), -math.sin(0.7), 0.0], [math.sin(0.7), math.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
        shift = np.array([-3.0, 8.0, 0.5])
        made = dict(self.made)
        for what in ("bones", "skin", "head"):
            made[what] = self.made[what] @ turn.T + shift
        made["edges"] = hull_edges(made["bones"])
        fit = belly.fitted(made["skin"], made["faces"], made["share"], self.made["skin"], [made["bones"]], [made["edges"]], made["head"], FACTORS, 0.3, 5, 0.5, 12, 0.002)
        np.testing.assert_allclose(fit.moves, self.fit.moves @ turn.T, atol=1e-7)
        np.testing.assert_allclose(fit.deeper, self.fit.deeper, atol=1e-7)


@unittest.skipUnless(HAVE, NEEDS)
class LowestTest(unittest.TestCase):
    def test_it_is_the_slab_whose_hull_reaches_lowest_and_says_how_the_skin_lies_there(self):
        hull, skin = np.ones((3, belly.WAYS)), np.ones((3, belly.WAYS))
        hull[:, belly.DOWN], skin[:, belly.DOWN] = [0.5, 0.9, 0.6], [0.7, 0.8, 0.9]
        middle = np.array([[0.0, 0.0], [0.0, 0.1], [0.0, -0.5]])
        found = belly.lowest(belly.Cut(hull, skin, middle, np.linspace(0.0, 3.0, 4)))
        self.assertEqual(found["slab"], 2)
        self.assertAlmostEqual(found["along"], 2.5 / 3)
        self.assertAlmostEqual(found["bone_outside"], -0.3)
        self.assertAlmostEqual(found["skin_over_hull_below"], 1.5)


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "refit.json").read_text(encoding="utf-8"))
        cls.eighth = json.loads((REVIEWS / "refit-v8" / "refit.json").read_text(encoding="utf-8"))
        cls.rule = json.loads((ROOT / "docs" / "body-volume" / "direction-v3" / "results.json").read_text(encoding="utf-8"))
        cls.moving, cls.frames, cls.trunk = cls.told["in_motion"], cls.told["by_frame"], cls.told["trunk"]

    def test_they_are_built_on_the_eighth_refit_and_the_third_by_direction_study_as_they_stand(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v9")
        self.assertEqual(source["built_on"], "refit-v8")
        self.assertEqual(hashlib.sha256((ROOT / source["numbers_of_that"]).read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(hashlib.sha256((ROOT / source["rule"]).read_bytes()).hexdigest(), source["rule_sha256"])
        self.assertEqual(source["study_of_that_sha256"], self.rule["study"]["study_sha256"])
        self.assertEqual(source["model_sha256"], self.eighth["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.eighth["metres_for_one_file_unit"])
        self.assertEqual(self.told["skin"]["triangles"], 29356)

    def test_the_factors_are_the_rule_that_study_chose(self):
        chosen = self.rule["factors_of_the_chosen_rule"]["from_all"]
        self.assertEqual(self.rule["chosen_rule"], "three")
        for way in ("above", "below", "sides"):
            self.assertAlmostEqual(self.told["source"]["factors"][way], chosen[way], places=4)

    def test_the_settings_are_the_ones_the_page_gives(self):
        settings = self.told["settings"]
        self.assertEqual((settings["slabs"], settings["ways_round_a_slab"], settings["own_share_least"]), (20, 48, 0.5))
        self.assertEqual((settings["ramp_m"], settings["evened_passes"], settings["evened_by"]), (1.0, 5, 0.5))
        self.assertEqual((settings["rounds_at_most"], settings["near_enough"], settings["within"]), (12, 0.002, 0.02))
        self.assertEqual((settings["moved_m"], settings["high_m"], settings["sideways_m"]), (0.001, 0.3, 0.01))
        self.assertEqual((settings["near_m"], settings["one_frame_in"]), (self.eighth["settings"]["near_m"], 1))

    def test_the_trunk_was_cut_as_the_third_by_direction_study_saved_it(self):
        there = self.rule["fossil"]["knees at 0.5"]
        self.assertLess(self.told["checks"]["cut_as_saved_m"], 2e-5)
        for mine, theirs in (
            (self.trunk["along_m"], there["along_m"]),
            (self.trunk["skin_bottom_m"]["knees"], there["side"]["skin_bottom"]),
            (self.trunk["hull_bottom_m"], there["side"]["hull_bottom"]),
            (self.trunk["skin_top_m"]["knees"], there["side"]["skin_top"]),
        ):
            np.testing.assert_allclose(mine, theirs, atol=2e-4)

    def test_the_rules_skin_is_the_hull_times_its_factors(self):
        factors = self.told["source"]["factors"]
        about = (np.array(self.trunk["hull_top_m"]) + np.array(self.trunk["hull_bottom_m"])) / 2
        half = (np.array(self.trunk["hull_top_m"]) - np.array(self.trunk["hull_bottom_m"])) / 2
        # A hull's reach up and its reach down are from the middle of its outline, which is not midway between them.
        top, bottom = np.array(self.trunk["predicted_top_m"]), np.array(self.trunk["predicted_bottom_m"])
        hull_top, hull_bottom = np.array(self.trunk["hull_top_m"]), np.array(self.trunk["hull_bottom_m"])
        middle = (top - factors["above"] * hull_top) / (1 - factors["above"])
        np.testing.assert_allclose(middle - bottom, factors["below"] * (middle - hull_bottom), atol=5e-4)
        self.assertTrue((np.abs(middle - about) < half).all())

    def test_what_is_said_of_each_slab_is_what_its_heights_say(self):
        trunk = self.trunk
        for key in ("knees", "belly"):
            np.testing.assert_allclose(trunk["short_below_m"][key], np.array(trunk["skin_bottom_m"][key]) - np.array(trunk["predicted_bottom_m"]), atol=2e-4)
            np.testing.assert_allclose(trunk["bone_below_skin_m"][key], np.array(trunk["skin_bottom_m"][key]) - np.array(trunk["hull_bottom_m"]), atol=2e-4)
        self.assertEqual(trunk["asked"], [short > 0 for short in trunk["short_below_m"]["knees"]])
        for asked, deeper in zip(trunk["asked"], trunk["deeper"], strict=True):
            self.assertTrue(deeper >= 1 if asked else deeper == 1)

    def test_the_lowest_bone_is_the_slab_whose_hull_reaches_lowest(self):
        at = int(np.argmin(self.trunk["hull_bottom_m"]))
        for key in ("knees", "belly"):
            low = self.told["lowest_bone"][key]
            self.assertEqual(low["slab"], at)
            self.assertAlmostEqual(low["bone_outside"], self.trunk["bone_below_skin_m"][key][at], places=5)
        self.assertEqual(self.told["lowest_bone"]["knees"]["slab"], self.rule["fossil"]["knees at 0.5"]["lowest_bone"]["slab"])
        self.assertAlmostEqual(self.told["lowest_bone"]["knees"]["bone_outside"], self.rule["fossil"]["knees at 0.5"]["lowest_bone"]["bone_outside_m"], places=4)

    def test_blenders_mix_of_the_keys_is_the_skin_the_arithmetic_gives(self):
        self.assertLess(self.told["checks"]["mixed_apart_m"], 1e-4)
        self.assertEqual(self.told["skin"]["shape_keys"], 16)
        self.assertEqual({what: self.told["skin"][what] for what in self.eighth["skin"]}, self.eighth["skin"])

    def test_skin_that_did_not_move_at_rest_never_moves(self):
        self.assertLess(self.told["checks"]["still_apart_m"], 1e-4)

    def test_the_eighth_refits_animal_and_the_artists_measure_as_the_eighth_refit_saved_them(self):
        for name in CLIPS:
            for key, theirs in (("original", "original"), ("knees", "knees")):
                for what in ("pairs", "side_by_side", "apart_at_rest", "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.eighth["by_frame"][name][theirs][what], (name, key, what))

    def test_every_frame_of_every_clip_was_measured(self):
        for name, count in CLIPS.items():
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            self.assertEqual(self.told["clips"][name]["plays"], self.eighth["turned"][name]["plays"])
            for key in ("original", "knees", "belly"):
                for what in ("pairs", "twice_m3", "side_by_side", "apart_at_rest"):
                    self.assertEqual(len(self.frames[name][key][what]), count, (name, key, what))
            self.assertEqual(len(self.frames[name]["belly"]["belly_above_the_floor_m"]), count)

    def test_what_is_said_of_a_clip_is_what_its_frames_say(self):
        for name in CLIPS:
            for key in ("knees", "belly"):
                for what in ("pairs", "side_by_side", "apart_at_rest"):
                    said, frames = self.moving[name][key]["crossing"][what], self.frames[name][key][what]
                    self.assertAlmostEqual(said["mean"], sum(frames) / len(frames), delta=1e-4 * max(1.0, said["mean"]), msg=(name, key, what))
                    self.assertEqual(said["most"], max(frames), (name, key, what))
                    self.assertEqual(frames[said["at_most"]], max(frames), (name, key, what))
                by_part = self.moving[name][key]["crossing"]["pairs_by_part_mean"]
                self.assertAlmostEqual(sum(by_part.values()), self.moving[name][key]["crossing"]["pairs"]["mean"], delta=0.01)
            low = self.moving[name]["belly"]["belly_above_the_floor_m"]
            self.assertAlmostEqual(low["least"], min(self.frames[name]["belly"]["belly_above_the_floor_m"]), places=6)

    def test_the_totals_are_the_frames_added_up(self):
        for key in ("original", "knees", "belly"):
            for what in ("pairs", "side_by_side", "apart_at_rest"):
                self.assertEqual(self.told["totals"][key][what], sum(sum(self.frames[name][key][what]) for name in CLIPS), (key, what))
        self.assertEqual(self.told["totals"]["knees"], {"pairs": 23334, "side_by_side": 492, "apart_at_rest": 1885})

    def test_the_charts_are_drawn_from_these_numbers(self):
        self.assertEqual((REVIEW / "belly.svg").read_text(encoding="utf-8"), chart.figure(self.told, **drawing.IN_MOTION))
        self.assertEqual((REVIEW / "trunk.svg").read_text(encoding="utf-8"), drawing.trunk(self.told))
        for name in ("belly.svg", "trunk.svg"):
            root = ET.fromstring((REVIEW / name).read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"))
            self.assertTrue(any(child.tag.endswith("title") for child in root))


@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review says, read from the numbers it holds."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "refit.json").read_text(encoding="utf-8"))
        cls.beside = json.loads((REVIEW / "beside-rule.json").read_text(encoding="utf-8"))
        cls.rule = json.loads((ROOT / "docs" / "body-volume" / "direction-v3" / "results.json").read_text(encoding="utf-8"))
        cls.trunk, cls.moving, cls.totals = cls.told["trunk"], cls.told["in_motion"], cls.told["totals"]
        cls.was, cls.now, cls.strict = (cls.beside["fossil"][name] for name in ("knees at 0.5", "belly at 0.5", "belly at 0.98"))

    def test_the_belly_lay_above_the_rules_in_nineteen_slabs_of_twenty(self):
        self.assertEqual(sum(self.trunk["asked"]), 19)
        short = np.array(self.trunk["short_below_m"]["knees"])
        self.assertAlmostEqual(float(short.max()), 0.233, places=3)
        self.assertAlmostEqual(float(np.median(short[:13])), 0.165, places=2)

    def test_it_now_lies_within_a_centimetre_of_the_rules_where_it_was_asked(self):
        short = np.array(self.trunk["short_below_m"]["belly"])[self.trunk["asked"]]
        self.assertLessEqual(float(np.abs(short).max()), 0.0105)
        self.assertLess(self.trunk["off_where_asked"]["most"], 0.011)
        self.assertEqual(len(self.trunk["left_after_each_round"]), 12)

    def test_the_hull_showed_below_the_skin_in_fifteen_slabs_and_now_shows_in_none(self):
        was, now = np.array(self.trunk["bone_below_skin_m"]["knees"]), np.array(self.trunk["bone_below_skin_m"]["belly"])
        self.assertEqual(int((was > 0).sum()), 15)
        self.assertAlmostEqual(float(was.max()), 0.196, places=3)
        self.assertTrue((now < -0.028).all() and (now > -0.054).all())

    def test_the_lowest_bone_is_covered(self):
        low = self.told["lowest_bone"]
        self.assertAlmostEqual(low["knees"]["bone_outside"], 0.105, places=3)
        self.assertAlmostEqual(low["belly"]["bone_outside"], -0.045, places=3)
        self.assertAlmostEqual(low["belly"]["skin_over_hull_below"], self.told["source"]["factors"]["below"], delta=0.002)

    def test_the_back_and_the_width_are_the_eighth_refits(self):
        np.testing.assert_allclose(self.trunk["skin_top_m"]["belly"], self.trunk["skin_top_m"]["knees"], atol=1e-5)
        np.testing.assert_allclose(self.trunk["width_m"]["belly"], self.trunk["width_m"]["knees"], atol=1e-5)
        moved = self.told["moved"]
        self.assertEqual(moved["upward_most_m"], 0.0)
        self.assertLess(moved["sideways_most_m"], 1e-6)
        self.assertLess(moved["above_the_hulls_middle_most_m"]["30 cm"], 0.001)
        self.assertAlmostEqual(moved["above_the_hulls_middle_most_m"]["0 cm"], 0.02, places=3)

    def test_a_thirteenth_of_the_skins_points_move_and_none_a_limb_holds_alone(self):
        moved = self.told["moved"]
        self.assertEqual((moved["points"], moved["of"]), (2161, 28633))
        self.assertAlmostEqual(moved["most_m"], 0.237, places=3)
        self.assertEqual(moved["own_share_none"]["points"], 0)
        self.assertEqual(moved["own_share_under_half"]["points"], 401)

    def test_the_trunks_hull_stands_half_as_far_outside_the_skin_and_no_longer_under_it(self):
        was, now = (self.told["at_rest"][key]["trunk_farthest_bone"] for key in ("knees", "belly"))
        self.assertAlmostEqual(was["outside_m"], 0.128, places=3)
        self.assertAlmostEqual(now["outside_m"], 0.060, places=3)
        # It stood out underneath at the hips' end. What is left is at the shoulders' end, on one side.
        self.assertEqual((was["slab"], now["slab"]), (0, 18))
        self.assertLess(was["above_the_hulls_middle_m"], -0.7)
        self.assertLess(abs(now["above_the_hulls_middle_m"]), 0.05)
        self.assertGreater(abs(now["across_m"]), 0.4)
        for key in ("knees", "belly"):
            self.assertAlmostEqual(self.told["at_rest"][key]["bones"]["Torso"]["farthest_surely_outside_m"], self.told["at_rest"][key]["trunk_farthest_bone"]["outside_m"], places=6)

    def test_no_other_regions_bones_are_covered_better_or_worse_at_rest(self):
        was, now = (self.told["at_rest"][key]["bones"] for key in ("knees", "belly"))
        for region in was:
            if region != "Torso":
                self.assertAlmostEqual(was[region]["farthest_surely_outside_m"], now[region]["farthest_surely_outside_m"], places=6, msg=region)

    def test_in_the_walk_and_the_run_the_trunks_hull_still_stands_out_in_some_frame(self):
        out = {name[3:]: [self.moving[name][key]["bones_farthest_surely_outside_m"]["Torso"] for key in ("knees", "belly")] for name in CLIPS}
        self.assertLess(out["Idle"][1], 0.065)
        self.assertLess(out["Attack"][1], 0.08)
        self.assertGreater(out["Walk"][1], 0.12)
        self.assertGreater(out["Run"][1], 0.14)
        for was, now in out.values():
            self.assertLessEqual(now, was)

    def test_what_is_left_outside_is_at_the_shoulders_side_in_every_clip(self):
        for name in CLIPS:
            where = self.moving[name]["belly"]["trunk_farthest_bone"]
            self.assertEqual(where["slab"], 18, name)
            self.assertTrue(0.42 < abs(where["across_m"]) < 0.47, name)
            self.assertLess(abs(where["above_the_hulls_middle_m"]), 0.06, name)
            self.assertAlmostEqual(where["outside_m"], self.moving[name]["belly"]["bones_farthest_surely_outside_m"]["Torso"], places=6, msg=name)

    def test_the_setting_built_is_the_one_that_crosses_itself_least_in_the_frames_tried(self):
        trials = self.told["trials"]
        self.assertEqual(trials["one_frame_in"], 40)
        self.assertEqual(sum(len(frames) for frames in trials["frames"].values()), 11)
        self.assertEqual(trials["eighth"], {"pairs": 625, "side_by_side": 11, "apart_at_rest": 33})
        self.assertEqual((trials["eighth_at_rest"]["pairs"], trials["eighth_at_rest"]["by_part"]["trunk"]), (27, 4))
        built, *others = trials["tried"]
        self.assertEqual((built["ramp_m"], built["moved_by"]), (1.0, "own skin whole"))
        self.assertEqual(built["sampled"], {"pairs": 621, "side_by_side": 10, "apart_at_rest": 40})
        self.assertAlmostEqual(built["skin_volume_m3"], self.told["at_rest"]["belly"]["skin_volume_m3"], places=6)
        self.assertAlmostEqual(built["off_most"], self.told["trunk"]["off_where_asked"]["most"], places=6)
        self.assertEqual(built["at_rest"]["pairs"], self.told["at_rest"]["belly"]["crossing"]["pairs"])
        for other in others:
            self.assertGreater(other["sampled"]["pairs"], built["sampled"]["pairs"], other)
            self.assertGreaterEqual(other["at_rest"]["pairs"], built["at_rest"]["pairs"], other)
        self.assertLessEqual(built["sampled"]["pairs"], trials["eighth"]["pairs"])
        tried = {(one["ramp_m"], one["moved_by"]): one for one in trials["tried"]}
        # A short easing makes the trunk cross itself behind the hips. A move by share folds a thigh's skin into the belly's.
        self.assertEqual([tried[(ramp, "own skin whole")]["at_rest"]["by_part"]["trunk"] for ramp in (0.25, 0.5, 1.0, 2.0)], [10, 11, 3, 4])
        self.assertEqual(tried[(1.0, "share")]["sampled"], {"pairs": 682, "side_by_side": 25, "apart_at_rest": 35})
        self.assertEqual(tried[(0.5, "share")]["sampled"]["pairs"], 745)

    def test_the_skin_was_shallower_than_the_rules_from_back_to_belly(self):
        was, now = self.was["hind_two_thirds"], self.now["hind_two_thirds"]
        self.assertAlmostEqual(was["height_short_m"], 0.128, places=3)
        self.assertAlmostEqual(was["belly_short_m"], 0.165, places=3)
        self.assertAlmostEqual(was["back_over_m"], 0.025, places=3)
        self.assertAlmostEqual(was["slide_m"], 0.089, places=3)
        self.assertLess(abs(now["belly_short_m"]), 0.001)
        self.assertAlmostEqual(now["back_over_m"], was["back_over_m"], places=5)

    def test_the_skin_holds_a_fifth_of_a_cubic_metre_more(self):
        was, now = (self.told["at_rest"][key]["skin_volume_m3"] for key in ("knees", "belly"))
        self.assertAlmostEqual(was, 9.047, places=3)
        self.assertAlmostEqual(now, 9.254, places=3)
        self.assertAlmostEqual(now / was - 1, 0.023, places=3)

    def test_it_crosses_itself_no_more_often_and_a_leg_meets_the_body_an_eighth_more(self):
        was, now, artist = self.totals["knees"], self.totals["belly"], self.totals["original"]
        self.assertEqual(now, {"pairs": 23179, "side_by_side": 610, "apart_at_rest": 2111})
        self.assertLess(now["pairs"], was["pairs"])
        self.assertAlmostEqual(now["apart_at_rest"] / was["apart_at_rest"] - 1, 0.12, places=2)
        self.assertLess(now["apart_at_rest"], artist["apart_at_rest"])
        self.assertLess(now["side_by_side"], artist["side_by_side"] / 6)

    def test_no_leg_meets_the_body_standing_idle_or_walking(self):
        for name in ("01_Idle", "02_Walk"):
            self.assertEqual(self.moving[name]["belly"]["crossing"]["apart_at_rest"]["most"], 0, name)
        self.assertEqual(self.moving["01_Idle"]["belly"]["crossing"]["side_by_side"]["most"], 0)
        self.assertEqual(self.moving["02_Walk"]["belly"]["crossing"]["side_by_side"]["most"], 7)
        self.assertEqual(self.moving["02_Walk"]["knees"]["crossing"]["side_by_side"]["most"], 4)

    def test_the_attack_is_where_a_leg_meets_the_deeper_belly_more(self):
        was, now = (self.moving["04_Attack"][key]["crossing"]["apart_at_rest"] for key in ("knees", "belly"))
        self.assertEqual((was["most"], now["most"]), (63, 87))
        self.assertAlmostEqual(was["mean"], 19.0, places=1)
        self.assertAlmostEqual(now["mean"], 21.1, places=1)
        run_was, run_now = (self.moving["03_Run"][key]["crossing"]["apart_at_rest"] for key in ("knees", "belly"))
        self.assertEqual((run_was["most"], run_now["most"]), (23, 23))

    def test_the_belly_stays_far_above_the_floor(self):
        for name in CLIPS:
            self.assertGreater(self.moving[name]["belly"]["belly_above_the_floor_m"]["least"], 0.9, name)

    def test_the_third_studys_own_code_measures_the_eighth_refit_as_it_did(self):
        self.assertEqual(self.was, self.rule["fossil"]["knees at 0.5"])
        self.assertEqual(self.beside["chosen_rule"], self.rule["chosen_rule"])
        self.assertEqual(self.beside["factors_of_the_chosen_rule"]["from_all"], self.rule["factors_of_the_chosen_rule"]["from_all"])
        self.assertEqual(self.beside["study"]["study"], "adult-belly.blend")
        # The same hull on another stand, where Blender keeps its points with other rounding: a corner more or less.
        mine, theirs = self.beside["study"]["trunk_hull"], self.rule["study"]["trunk_hull"]
        self.assertEqual(mine["points"], theirs["points"])
        self.assertLessEqual(abs(mine["corners"] - theirs["corners"]), 2)

    def test_by_that_code_the_trunk_is_as_near_the_rule_as_a_living_animal_held_out(self):
        was, now = self.was["by_rule"]["three"], self.now["by_rule"]["three"]
        self.assertAlmostEqual(was["reach"], 0.139, places=3)
        self.assertAlmostEqual(now["reach"], 0.071, places=3)
        held = [self.rule["held_out"][key]["three"]["reach"] for key in self.rule["held_out"]]
        self.assertTrue(min(held) < now["reach"] < max(held))
        self.assertAlmostEqual(was["below"], 0.152, places=3)
        self.assertLess(abs(now["below"]), 0.001)
        for way in ("above", "width"):
            self.assertAlmostEqual(was[way], now[way], places=4, msg=way)
        self.assertAlmostEqual(now["height"], -0.029, places=3)
        self.assertAlmostEqual(now["slide"], 0.026, places=3)
        self.assertAlmostEqual(now["slide_tail_end"], 0.034, places=3)
        self.assertEqual((self.was["slabs_below_every_animal"], self.now["slabs_below_every_animal"]), (18, 0))

    def test_the_two_counts_of_the_trunks_skin_now_stand_either_side_of_the_rules_volume(self):
        own, strict = self.now["volume_m3"], self.strict["volume_m3"]
        self.assertAlmostEqual(own["predicted"], 5.239, places=3)
        self.assertAlmostEqual(own["skin"], 5.733, places=3)
        self.assertAlmostEqual(strict["skin"], 5.064, places=3)
        self.assertAlmostEqual(self.was["volume_m3"]["skin"], 5.410, places=3)
        self.assertGreater(own["skin"], own["most"])
        self.assertLess(strict["skin"], strict["least"])
        self.assertAlmostEqual(own["skin"] / own["predicted"] - 1, 0.094, places=3)
        self.assertAlmostEqual(strict["skin"] / strict["predicted"] - 1, -0.033, places=3)

    def test_the_tools_own_cut_is_the_third_studys(self):
        np.testing.assert_allclose(self.trunk["skin_bottom_m"]["belly"], self.now["side"]["skin_bottom"], atol=2e-4)
        np.testing.assert_allclose(self.trunk["predicted_bottom_m"], self.now["side"]["predicted_bottom"], atol=2e-4)
        self.assertAlmostEqual(self.told["lowest_bone"]["belly"]["bone_outside"], self.now["lowest_bone"]["bone_outside_m"], places=4)


if __name__ == "__main__":
    unittest.main()
