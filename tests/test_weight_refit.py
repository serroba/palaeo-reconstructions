"""The refitted adult's weights shared across the folds its clips make: the arithmetic and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other, with the chart drawn from them, and with the sixth
refit's, not that the animal is right.
"""

import hashlib
import importlib.util
import itertools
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
    import refit_fold_chart as before
    import refit_fold_maths as fold
    import refit_motion_chart as chart
    import refit_weight_chart as drawing
    import refit_weight_maths as weigh

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}


def sheet(height, across=21, wide=2.0):
    """A flat square sheet of points at one height, with its triangles."""
    steps = np.linspace(-wide / 2, wide / 2, across)
    points = np.array([[x, y, height] for x in steps for y in steps], dtype=float)
    faces = []
    for row in range(across - 1):
        for column in range(across - 1):
            a = row * across + column
            faces += [(a, a + 1, a + across), (a + 1, a + across + 1, a + across)]
    return points, np.array(faces, dtype=np.int64)


def turned(angle, about):
    """The three rows of the matrix that turns space by an angle round a line along x through a point."""
    cos, sin = math.cos(angle), math.sin(angle)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])
    hinge = np.asarray(about, dtype=float)
    return np.hstack([turn, (hinge - turn @ hinge)[:, None]])


STILL = np.hstack([np.eye(3), np.zeros((3, 1))]) if HAVE else None


@unittest.skipUnless(HAVE, NEEDS)
class AgainstTest(unittest.TestCase):
    NAMES = ("trunk", "thigh L", "thigh R", "shank L", "neck", "upper arm R", "other")
    LIMBS, BODY = ("thigh", "shank", "upper arm"), ("trunk", "neck")

    def marked(self, pairs, owner):
        return weigh.against(np.array(pairs, dtype=np.int64).reshape(-1, 2), np.array(owner, dtype=np.int64), self.NAMES, self.LIMBS, self.BODY).tolist()

    def test_a_limb_through_the_body_is_marked_whichever_comes_first(self):
        self.assertEqual(self.marked([(0, 1), (1, 0), (2, 3)], [0, 1, 5, 4]), [True, True, True])

    def test_a_side_does_not_make_a_limb_another_part(self):
        self.assertEqual(self.marked([(0, 1), (0, 2)], [0, 1, 2]), [True, True])

    def test_two_limbs_two_parts_of_the_body_or_one_part_alone_are_not(self):
        # Thigh with shank, thigh with its fellow, trunk with neck, thigh with itself.
        self.assertEqual(self.marked([(0, 1), (0, 2), (3, 4), (0, 0)], [1, 3, 2, 0, 4]), [False, False, False, False])

    def test_a_part_that_is_neither_is_never_marked(self):
        self.assertEqual(self.marked([(0, 1), (0, 2)], [6, 1, 0]), [False, False])

    def test_no_pairs_are_no_marks(self):
        self.assertEqual(self.marked([], [0, 1]), [])


@unittest.skipUnless(HAVE, NEEDS)
class GapTest(unittest.TestCase):
    def setUp(self):
        # Three triangles: one at the origin, one a step along x, one three steps up.
        corner = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.points = np.vstack([corner, corner + (1.5, 0.0, 0.0), corner + (0.0, 0.0, 3.0)])
        self.faces = np.arange(9, dtype=np.int64).reshape(3, 3)

    def gaps(self, pairs):
        return weigh.gap(self.points, self.faces, np.array(pairs, dtype=np.int64).reshape(-1, 2)).tolist()

    def test_it_is_the_least_distance_between_a_corner_of_one_and_a_corner_of_the_other(self):
        # The first's corner at x 1 and the second's at x 1.5.
        self.assertEqual(self.gaps([(0, 1)]), [0.5])
        self.assertEqual(self.gaps([(0, 2)]), [3.0])

    def test_it_is_the_same_whichever_triangle_comes_first(self):
        self.assertEqual(self.gaps([(1, 2), (2, 1)]), [self.gaps([(1, 2)])[0]] * 2)

    def test_triangles_that_share_a_corner_are_no_distance_apart(self):
        faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64)
        self.assertEqual(weigh.gap(self.points, faces, np.array([[0, 1]])).tolist(), [0.0])

    def test_no_pairs_are_no_distances(self):
        self.assertEqual(self.gaps([]), [])
        self.assertEqual(self.gaps(np.zeros((0, 2))), [])


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    def test_the_motion_chart_is_told_three_animals_each_with_a_colour_of_its_own(self):
        series = drawing.IN_MOTION["series"]
        self.assertEqual([key for key, *_ in series], ["original", "folds", "shared"])
        self.assertEqual(len({colour for *_, colour in series}), 3)
        # An animal keeps the colour it has in the sixth refit's chart.
        theirs = {key: colour for key, *_, colour in before.IN_MOTION["series"]}
        for key, *_, colour in series:
            if key in theirs:
                self.assertEqual(colour, theirs[key], key)

    def test_it_is_told_three_rows_and_the_last_is_every_pair(self):
        rows = drawing.IN_MOTION["rows"]
        self.assertEqual([what for what, *_ in rows], ["side_by_side", "apart_at_rest", "pairs"])
        self.assertEqual({times for *_, times in rows}, {1.0})

    def test_a_chart_told_its_rows_draws_them_and_no_others(self):
        frames = {"frames": [0, 1, 2], **{key: {"near": [3, 1, 2], "far": [0, 5, 0]} for key in ("a", "b")}}
        numbers = {"by_frame": {"02_Walk": frames}}
        series = (("a", "The first", "first", "#257de0"), ("b", "The second", "second", "#f47230"))
        drawn = chart.figure(numbers, series=series, rows=(("far", "Far apart", 1.0),))
        self.assertIn("Far apart", drawn)
        self.assertNotIn("Space held twice", drawn)
        both = chart.figure(numbers, series=series, rows=(("near", "Near", 1.0), ("far", "Far apart", 1.0)))
        self.assertGreater(len(both), len(drawn))
        self.assertIn("Near", both)


@unittest.skipUnless(HAVE, NEEDS)
class LimitedTest(unittest.TestCase):
    def test_the_largest_are_kept_and_add_up_to_one(self):
        out = weigh.limited(np.array([[0.1, 0.4, 0.2, 0.3]]), 2)
        np.testing.assert_allclose(out, [[0.0, 4 / 7, 0.0, 3 / 7]])

    def test_a_point_within_the_limit_is_only_made_to_add_up_to_one(self):
        np.testing.assert_allclose(weigh.limited(np.array([[0.0, 0.5, 0.0, 1.5]]), 2), [[0.0, 0.25, 0.0, 0.75]])
        np.testing.assert_allclose(weigh.limited(np.array([[0.2, 0.2]]), 4), [[0.5, 0.5]])

    def test_weights_that_already_add_up_to_one_are_not_changed(self):
        mine = np.array([[0.25, 0.0, 0.75, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(weigh.limited(mine, 4), mine)

    def test_of_two_equal_weights_the_earlier_bone_is_kept(self):
        np.testing.assert_allclose(weigh.limited(np.array([[0.3, 0.2, 0.3, 0.2]]), 3), [[0.375, 0.25, 0.375, 0.0]])

    def test_each_point_is_limited_alone(self):
        out = weigh.limited(np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]]), 1)
        np.testing.assert_allclose(out, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    def test_a_point_no_bone_holds_is_left_with_none(self):
        np.testing.assert_array_equal(weigh.limited(np.zeros((2, 3)), 2), np.zeros((2, 3)))

    def test_what_is_given_is_not_changed(self):
        mine = np.array([[0.1, 0.4, 0.2, 0.3]])
        weigh.limited(mine, 1)
        np.testing.assert_array_equal(mine, [[0.1, 0.4, 0.2, 0.3]])

    def test_a_point_must_be_left_a_bone_and_no_weight_is_less_than_nothing(self):
        with self.assertRaises(ValueError):
            weigh.limited(np.array([[1.0]]), 0)
        with self.assertRaises(ValueError):
            weigh.limited(np.array([[1.5, -0.5]]), 2)


@unittest.skipUnless(HAVE, NEEDS)
class BlendedTest(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0.0, 1.0, 0.0], [0.3, 2.0, 0.5], [1.0, -1.0, 2.0]])
        self.quarter = turned(math.pi / 2, (0.0, 0.0, 0.0))

    def test_bones_that_have_not_moved_leave_the_skin_where_it_is(self):
        weights = np.array([[0.2, 0.8], [1.0, 0.0], [0.5, 0.5]])
        np.testing.assert_allclose(weigh.blended(self.points, weights, np.array([STILL, STILL])), self.points)

    def test_a_point_one_bone_holds_goes_where_that_bone_takes_it(self):
        out = weigh.blended(self.points[:1], np.array([[0.0, 1.0]]), np.array([STILL, self.quarter]))
        np.testing.assert_allclose(out, [[0.0, 0.0, 1.0]], atol=1e-12)

    def test_a_point_two_bones_share_goes_part_of_the_way_and_ends_nearer_the_joint(self):
        out = weigh.blended(self.points[:1], np.array([[0.5, 0.5]]), np.array([STILL, self.quarter]))
        np.testing.assert_allclose(out, [[0.0, 0.5, 0.5]], atol=1e-12)
        # Half and half through a right angle: seven tenths as far from the joint, the cosine of half the angle.
        self.assertAlmostEqual(float(np.linalg.norm(out)), math.cos(math.pi / 4))

    def test_weights_count_as_shares_of_their_sum(self):
        turns = np.array([STILL, self.quarter])
        np.testing.assert_allclose(weigh.blended(self.points, np.array([[0.2, 0.6]] * 3), turns), weigh.blended(self.points, np.array([[0.25, 0.75]] * 3), turns))

    def test_a_point_no_bone_holds_stays_where_it_is(self):
        out = weigh.blended(self.points, np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), np.array([STILL, self.quarter]))
        np.testing.assert_allclose(out[[0, 2]], self.points[[0, 2]])
        self.assertGreater(float(np.linalg.norm(out[1] - self.points[1])), 1.0)

    def test_points_with_the_same_weights_are_moved_by_one_mixture_of_the_bones(self):
        turns = np.array([STILL, turned(0.7, (0.0, -1.0, 0.3)), turned(-0.4, (0.0, 2.0, 0.0))])
        weights = np.tile([0.5, 0.3, 0.2], (3, 1))
        mixture = np.tensordot(weights[0], turns, axes=1)
        out = weigh.blended(self.points, weights, turns)
        np.testing.assert_allclose(out, self.points @ mixture[:, :3].T + mixture[:, 3])
        # So what lies between two of them is turned and stretched by that mixture and by nothing else.
        np.testing.assert_allclose(out[1] - out[0], mixture[:, :3] @ (self.points[1] - self.points[0]))

    def test_there_must_be_a_matrix_for_each_bone(self):
        with self.assertRaises(ValueError):
            weigh.blended(self.points, np.ones((3, 2)), np.array([STILL]))
        with self.assertRaises(ValueError):
            weigh.blended(self.points, np.ones((3, 1)), np.eye(3)[None])


@unittest.skipUnless(HAVE, NEEDS)
class SharedTest(unittest.TestCase):
    """Two sheets a tenth apart, the upper held by a limb's bone and the lower by the body's."""

    APART, REACH = 0.1, 0.5

    def setUp(self):
        upper, cut = sheet(self.APART / 2)
        lower, _ = sheet(-self.APART / 2)
        self.many = len(upper)
        self.points = np.vstack([upper, lower])
        self.faces = np.vstack([cut, cut + self.many])
        self.area = fold.area_of(self.points, self.faces)
        # The limb's bone is the second.
        self.weights = np.repeat([[0.0, 1.0], [1.0, 0.0]], self.many, axis=0)
        self.seeds = np.linalg.norm(self.points[:, :2], axis=1) < 0.15
        # The limb swings down through the body about a hinge beside the sheets.
        self.turns = np.array([STILL, turned(-0.35, (0.0, -1.5, self.APART / 2))])

    def above(self, weights):
        """How far each point of the upper sheet is above the one that lay under it, along what was straight up, once the limb has swung."""
        now = weigh.blended(self.points, weights, self.turns)
        mixture = np.tensordot(weights[: self.many], self.turns, axes=1)[:, :, :3]
        up = mixture[:, :, 2]
        return ((now[: self.many] - now[self.many :]) * up).sum(axis=1) / np.linalg.norm(up, axis=1)

    def test_swung_the_upper_sheet_goes_through_the_lower(self):
        self.assertLess(float(self.above(self.weights).min()), -0.3)

    def test_shared_the_two_sheets_take_nearly_the_same_weights_where_all_of_the_mean_is_taken(self):
        new, share = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        whole = share[: self.many] >= 1
        self.assertGreater(int(whole.sum()), 20)
        between = np.abs(new[: self.many, 1] - new[self.many :, 1])[whole]
        self.assertLess(float(between.max()), 0.12)
        # Each sheet leans to its own bone, so they are not quite the same.
        self.assertGreater(float(between.min()), 0.0)
        self.assertTrue((new[: self.many, 1][whole] > new[self.many :, 1][whole]).all())

    def test_shared_the_upper_sheet_stays_above_the_lower_there(self):
        new, share = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        whole = share[: self.many] >= 1
        self.assertGreater(float(self.above(new)[whole].min()), 0.0)

    def test_the_longer_the_reach_the_nearer_the_two_sheets_weights(self):
        between = []
        for reach in (0.2, 0.5, 1.0):
            new, share = weigh.shared(self.points, self.weights, self.area, self.seeds, reach, 0.2, 0.6)
            whole = share[: self.many] >= 1
            between.append(float(np.abs(new[: self.many, 1] - new[self.many :, 1])[whole].mean()))
        self.assertGreater(between[0], between[1])
        self.assertGreater(between[1], between[2])

    def test_every_point_s_weights_still_add_up_to_one(self):
        new, _ = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        np.testing.assert_allclose(new.sum(axis=1), 1.0)
        self.assertGreaterEqual(float(new.min()), 0.0)

    def test_beyond_the_fade_nothing_is_changed(self):
        new, share = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        far = fold.nearest(self.points, self.points[self.seeds]) >= 0.6
        self.assertGreater(int(far.sum()), 100)
        np.testing.assert_array_equal(new[far], self.weights[far])
        self.assertEqual(float(share[far].max()), 0.0)

    def test_weights_that_are_the_same_everywhere_are_not_changed(self):
        level = np.tile([0.3, 0.7], (len(self.points), 1))
        new, _ = weigh.shared(self.points, level, self.area, self.seeds, self.REACH, 0.2, 0.6)
        np.testing.assert_allclose(new, level, atol=1e-12)

    def test_with_no_seed_nothing_is_changed(self):
        new, share = weigh.shared(self.points, self.weights, self.area, np.zeros(len(self.points), dtype=bool), self.REACH, 0.2, 0.6)
        np.testing.assert_array_equal(new, self.weights)
        self.assertEqual(float(share.max()), 0.0)

    def test_what_is_given_is_not_changed(self):
        before = self.weights.copy()
        weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        np.testing.assert_array_equal(self.weights, before)

    def test_how_much_changed_hands_is_half_of_what_the_weights_differ_by(self):
        new, share = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        went = weigh.handed(self.weights, new)
        np.testing.assert_allclose(went[: self.many], 1.0 - new[: self.many, 1])
        self.assertEqual(float(went[share == 0].max()), 0.0)
        self.assertLess(float(went.max()), 0.5)
        np.testing.assert_allclose(weigh.handed(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])), [1.0])


def box(low, high):
    """A closed box as twelve triangles, their corners in order as seen from outside."""
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    points = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64) * (high - low) + low
    faces = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
        dtype=np.int64,
    )
    return points, faces


@unittest.skipUnless(HAVE, NEEDS)
class WoundTest(unittest.TestCase):
    """How many times a closed skin goes round a place."""

    def setUp(self):
        self.points, self.faces = box((0, 0, 0), (2, 1, 1))

    def test_the_box_faces_outwards(self):
        centre = self.points.mean(axis=0)
        a, b, c = (self.points[self.faces[:, corner]] for corner in range(3))
        self.assertTrue(((np.cross(b - a, c - a) * (a - centre)).sum(axis=1) > 0).all())

    def test_a_place_inside_is_gone_round_once_and_a_place_outside_not_at_all(self):
        about = np.array([[1.0, 0.5, 0.5], [0.01, 0.01, 0.01], [1.99, 0.9, 0.1], [3.0, 0.5, 0.5], [1.0, 0.5, -0.01], [-5.0, 7.0, 2.0]])
        np.testing.assert_allclose(weigh.wound(self.points, self.faces, about), [1, 1, 1, 0, 0, 0], atol=1e-9)

    def test_a_place_that_two_parts_of_one_skin_both_hold_is_gone_round_twice(self):
        other, cut = box((1, 0.25, 0.25), (3, 0.75, 0.75))
        points, faces = np.vstack([self.points, other]), np.vstack([self.faces, cut + len(self.points)])
        about = np.array([[1.5, 0.5, 0.5], [0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [2.5, 0.9, 0.5]])
        np.testing.assert_allclose(weigh.wound(points, faces, about), [2, 1, 1, 0], atol=1e-9)

    def test_a_skin_inside_out_is_gone_round_the_other_way(self):
        np.testing.assert_allclose(weigh.wound(self.points, self.faces[:, ::-1], np.array([[1.0, 0.5, 0.5], [3.0, 0.5, 0.5]])), [-1, 0], atol=1e-9)

    def test_it_is_the_same_wherever_the_skin_stands_and_however_large_it_is(self):
        about = np.array([[1.0, 0.5, 0.5], [3.0, 0.5, 0.5]])
        moved = weigh.wound(self.points * 40.0 + 300.0, self.faces, about * 40.0 + 300.0)
        np.testing.assert_allclose(moved, [1, 0], atol=1e-9)

    def test_no_places_give_no_numbers(self):
        self.assertEqual(len(weigh.wound(self.points, self.faces, np.zeros((0, 3)))), 0)


@unittest.skipUnless(HAVE, NEEDS)
class LeadsTest(unittest.TestCase):
    """The same two sheets, with the limb's told to lead: it keeps its weights and the body's sheet takes them."""

    APART, REACH = 0.1, 0.5

    def setUp(self):
        upper, cut = sheet(self.APART / 2)
        lower, _ = sheet(-self.APART / 2)
        self.many = len(upper)
        self.points = np.vstack([upper, lower])
        self.area = fold.area_of(self.points, np.vstack([cut, cut + self.many]))
        self.weights = np.repeat([[0.0, 1.0], [1.0, 0.0]], self.many, axis=0)
        self.seeds = np.linalg.norm(self.points[:, :2], axis=1) < 0.15
        self.leads = np.arange(len(self.points)) < self.many
        self.turns = np.array([STILL, turned(-0.35, (0.0, -1.5, self.APART / 2))])

    def shared(self, **how):
        told = {"points": self.points, "weights": self.weights, "area": self.area, "seeds": self.seeds, "reach": self.REACH, "full": 0.2, "fade": 0.6, "leads": self.leads}
        return weigh.shared(**{**told, **how})

    def test_the_leading_sheet_keeps_every_weight(self):
        new, share = self.shared()
        np.testing.assert_array_equal(new[self.leads], self.weights[self.leads])
        self.assertEqual(float(share[self.leads].max()), 0.0)

    def test_the_other_sheet_takes_the_leading_sheets_weights_where_all_of_the_mean_is_taken(self):
        new, share = self.shared()
        whole = share >= 1
        self.assertGreater(int(whole.sum()), 20)
        self.assertFalse(whole[self.leads].any())
        np.testing.assert_allclose(new[whole], np.tile([0.0, 1.0], (int(whole.sum()), 1)), atol=1e-12)

    def test_swung_the_leading_sheet_is_where_its_bone_takes_it_and_the_other_goes_with_it(self):
        new, share = self.shared()
        whole = share[self.many :] >= 1
        own = weigh.blended(self.points, self.weights, self.turns)
        now = weigh.blended(self.points, new, self.turns)
        np.testing.assert_allclose(now[: self.many], own[: self.many], atol=1e-12)
        # The two sheets are as far apart there as they lay, for both are moved by the one bone.
        between = np.linalg.norm(now[: self.many] - now[self.many :], axis=1)[whole]
        np.testing.assert_allclose(between, self.APART, atol=1e-12)
        # Told nothing, both sheets pay: the limb's is left behind its bone.
        both, _ = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        behind = np.linalg.norm(weigh.blended(self.points, both, self.turns) - own, axis=1)[: self.many]
        self.assertGreater(float(behind.max()), 0.05)

    def test_between_the_two_lengths_the_other_sheet_takes_part_of_each(self):
        new, share = self.shared()
        part = (share > 0) & (share < 1)
        self.assertGreater(int(part.sum()), 20)
        np.testing.assert_allclose(new[part, 1], share[part], atol=1e-12)
        np.testing.assert_allclose(new.sum(axis=1), 1.0)

    def test_a_point_with_no_leading_skin_in_reach_keeps_its_own_weights(self):
        # The upper sheet is lifted out of the reach of the lower.
        points = self.points.copy()
        points[: self.many, 2] += 2.0
        new, share = self.shared(points=points)
        np.testing.assert_array_equal(new, self.weights)
        self.assertEqual(float(share.max()), 0.0)

    def test_with_no_leading_skin_or_no_seed_nothing_is_changed(self):
        for how in ({"leads": np.zeros(len(self.points), dtype=bool)}, {"seeds": np.zeros(len(self.points), dtype=bool)}):
            new, share = self.shared(**how)
            np.testing.assert_array_equal(new, self.weights)
            self.assertEqual(float(share.max()), 0.0)

    def test_a_reach_for_each_point_is_taken_as_one_is(self):
        one, _ = self.shared()
        each, _ = self.shared(reach=np.full(len(self.points), self.REACH))
        np.testing.assert_array_equal(one, each)

    def test_the_share_must_fall_over_some_length(self):
        with self.assertRaises(ValueError):
            self.shared(full=0.6, fade=0.6)

    def test_taking_the_mean_of_both_the_other_sheet_goes_part_of_the_way_and_the_leading_sheet_keeps_its_weights(self):
        new, share = self.shared(alone=False)
        np.testing.assert_array_equal(new[self.leads], self.weights[self.leads])
        whole = share >= 1
        self.assertGreater(int(whole.sum()), 20)
        self.assertFalse(whole[self.leads].any())
        # About half of the skin within reach of a point of the lower sheet is the limb's.
        self.assertGreater(float(new[whole, 1].min()), 0.3)
        self.assertLess(float(new[whole, 1].max()), 0.6)
        np.testing.assert_allclose(new.sum(axis=1), 1.0)

    def test_taking_the_mean_of_both_the_other_sheet_has_what_it_has_when_no_skin_leads(self):
        new, _ = self.shared(alone=False)
        both, _ = weigh.shared(self.points, self.weights, self.area, self.seeds, self.REACH, 0.2, 0.6)
        np.testing.assert_allclose(new[~self.leads], both[~self.leads], atol=1e-12)


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v7" / "refit.json").read_text(encoding="utf-8"))
        cls.sixth = json.loads((REVIEWS / "refit-v6" / "refit.json").read_text(encoding="utf-8"))
        cls.rest, cls.moving, cls.frames = cls.told["at_rest"], cls.told["in_motion"], cls.told["by_frame"]

    def test_they_are_built_on_the_sixth_refit_as_it_stands(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v7")
        self.assertEqual(source["built_on"], "refit-v6")
        self.assertEqual(hashlib.sha256((ROOT / source["numbers_of_that"]).read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(source["model_sha256"], self.sixth["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.sixth["metres_for_one_file_unit"])
        self.assertEqual(self.told["points_stood_on"], self.sixth["points_stood_on"])

    def test_the_settings_are_the_ones_the_page_gives(self):
        settings = self.told["settings"]
        self.assertEqual(settings["near_m"], 0.15)
        self.assertEqual(settings["reaches_tried_m"], [0.15, 0.2, 0.25, 0.3, 0.4])
        self.assertEqual([settings[name] for name in ("gain", "full_m", "fade_m")], [0.1, 0.1, 0.3])
        self.assertEqual(settings["most_bones_a_point"], 4)
        self.assertEqual(settings["limb_skin"], "shared")
        self.assertEqual(next(iter(settings["limb_skin_means"])), "shared")
        self.assertEqual(settings["one_frame_in"], 1)
        self.assertEqual(settings["epsilon_m2"], self.sixth["settings"]["epsilon_m2"])
        self.assertEqual(settings["step_m"], self.sixth["settings"]["step_m"])
        for what, value in self.sixth["skin"].items():
            self.assertEqual(self.told["skin"][what], value, what)
        self.assertEqual(self.told["skin"]["most_bones_a_point"], 4)

    def test_every_pair_of_a_limb_through_the_body_is_a_fold_or_a_meeting(self):
        seeds = self.told["seeds"]
        self.assertEqual(seeds["side_by_side"] + seeds["apart_at_rest"], seeds["limb_through_body"])
        self.assertEqual(sum(seeds["apart_at_rest_m"].values()), seeds["limb_through_body"])
        self.assertLessEqual(seeds["different"], seeds["limb_through_body"])
        for what in ("side_by_side", "apart_at_rest"):
            self.assertEqual(sum(one[what] for one in seeds["by_clip"].values()), seeds[what], what)
            # They are the sixth refit's pairs, frame by frame, counted on the copy before its weights are changed.
            # The copy stands elsewhere and is drawn with other rounding, so the two counts may differ a little.
            for name in CLIPS:
                again = sum(self.frames[name]["folds"][what])
                self.assertAlmostEqual(seeds["by_clip"][name][what], again, delta=0.03 * again + 5, msg=(name, what))
        near = sum(many for span, many in seeds["apart_at_rest_m"].items() if float(span.split(" to ")[1]) <= self.told["settings"]["near_m"])
        self.assertEqual(near, seeds["side_by_side"])

    def test_every_seed_and_every_fold_pair_is_of_one_fold(self):
        folds, seeds = self.told["folds"], self.told["seeds"]
        self.assertEqual(sum(one["seeds"] for one in folds), seeds["places"])
        self.assertEqual(sum(one["pairs"] for one in folds), seeds["side_by_side"])
        tried = [f"{reach:.2f}" for reach in self.told["settings"]["reaches_tried_m"]]
        for one in folds:
            self.assertEqual(sum(one["by_part"].values()), one["pairs"])
            self.assertEqual(one["named_for"], next(iter(one["by_part"])))
            # The reaches are tried from the shortest. A fold takes the first that leaves nothing, or else the last
            # before one that leaves less than a tenth fewer than it, and nothing longer is tried.
            left, gain = one["left"], self.told["settings"]["gain"]
            self.assertEqual(list(left), tried[: len(left)])
            pairs = [found["pairs"] for found in left.values()]
            self.assertTrue(all(many > 0 for many in pairs[:-1]))
            gained = [after <= (1 - gain) * before for before, after in itertools.pairwise(pairs)]
            self.assertTrue(all(gained[:-1]))
            stopped_short = bool(gained) and not gained[-1]
            self.assertEqual(f"{one['reach_m']:.2f}", list(left)[-2 if stopped_short else -1])
            if not stopped_short and pairs[-1]:
                self.assertEqual(len(left), len(tried))
            for found in left.values():
                self.assertLessEqual(found["most_in_a_frame"], found["pairs"])

    def test_the_artists_animal_and_the_sixth_refits_measure_as_the_sixth_refit_saved_them(self):
        mine, theirs = self.rest["sixth"], self.sixth["at_rest"]["after"]
        self.assertEqual(mine["crossing"]["pairs"], theirs["crossing"]["pairs"])
        self.assertEqual(mine["crossing"]["kinds"], theirs["crossing"]["kinds"])
        self.assertEqual(mine["twice_m3"], theirs["twice_m3"])
        self.assertEqual(self.rest["original"]["crossing"]["pairs"], self.sixth["at_rest"]["original"]["crossing"]["pairs"])
        for name in CLIPS:
            for key in ("original", "folds"):
                for what in ("pairs", "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.sixth["by_frame"][name][key][what], (name, key, what))
            self.assertEqual(self.frames[name]["folds"]["not_in_original"], self.sixth["by_frame"][name]["folds"]["not_in_original"])

    def test_at_rest_the_skin_is_the_sixth_refits_point_for_point(self):
        after, sixth = self.rest["after"], self.rest["sixth"]
        self.assertLess(self.rest["moved_m"], 1e-6)
        self.assertAlmostEqual(after["volume_m3"], sixth["volume_m3"], delta=1e-6 * sixth["volume_m3"])
        self.assertAlmostEqual(after["twice_m3"], sixth["twice_m3"], delta=1e-4)
        # It crosses itself as it did before its weights were changed. Against the sixth's own skin, which
        # stands elsewhere and is drawn with other rounding, the count may differ by a few pairs.
        self.assertLessEqual(abs(after["crossing"]["pairs"] - self.rest["pairs_as_copied"]), 4)
        self.assertLessEqual(abs(after["crossing"]["pairs"] - sixth["crossing"]["pairs"]), 8)
        self.assertEqual(after["crossing"]["side_by_side"] + after["crossing"]["apart_at_rest"], 0)
        for region, found in sixth["bones"].items():
            self.assertAlmostEqual(after["bones"][region]["farthest_outside_m"], found["farthest_outside_m"], delta=1e-4, msg=region)

    def test_every_frame_of_every_clip_was_measured(self):
        for name, count in CLIPS.items():
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            for key in ("original", "folds", "shared"):
                for what in ("pairs", "twice_m3", "side_by_side", "apart_at_rest"):
                    self.assertEqual(len(self.frames[name][key][what]), count, (name, key, what))

    def test_what_is_said_of_a_clip_is_what_its_frames_say(self):
        for name in CLIPS:
            for key in ("original", "folds", "shared"):
                for what in ("pairs", "side_by_side", "apart_at_rest"):
                    series, said = self.frames[name][key][what], self.moving[name][key]["crossing"][what]
                    self.assertEqual((said["least"], said["most"]), (min(series), max(series)), (name, key, what))
                    self.assertAlmostEqual(said["mean"], sum(series) / len(series), delta=1e-3 * max(said["mean"], 1))
                    self.assertEqual(said["at_most"], series.index(max(series)))
                self.assertEqual(self.moving[name][key]["twice_m3"]["most"], max(self.frames[name][key]["twice_m3"]))
                # A pair of a limb through the body is one of all the pairs.
                for every, near, far in zip(*(self.frames[name][key][what] for what in ("pairs", "side_by_side", "apart_at_rest")), strict=True):
                    self.assertLessEqual(near + far, every)

    def test_the_trial_that_changes_nothing_is_what_was_built(self):
        fitted = self.told["trials"]["as fitted"]
        self.assertEqual(fitted["reach_m"], [one["reach_m"] for one in self.told["folds"]])
        self.assertEqual(fitted["seeds"], self.told["seeds"]["places"])
        self.assertEqual(fitted["points"], self.told["shared"]["points"])
        self.assertEqual(fitted["bones_a_point"], self.told["shared"]["most_bones_a_point"])
        # Played twice in one run, the same weights give the same count to within a few pairs: a pair of triangles
        # that barely touch comes and goes with the last digit of where Blender draws a point.
        for what in ("side_by_side", "pairs"):
            self.assertLessEqual(abs(fitted[what] - sum(sum(self.frames[name]["shared"][what]) for name in CLIPS)), 5, what)
        far = max(self.moving[name]["shared"]["from_the_sixth_m"]["most"] for name in CLIPS)
        self.assertAlmostEqual(fitted["farthest_from_the_sixth_m"], far, delta=1e-4)
        self.assertEqual(fitted["limb_skin"], "shared")
        self.assertEqual(fitted["most_of_a_weight_from_the_fitted"], 0.0)
        for what in ("bones_farthest_outside_m", "bones_farthest_surely_outside_m"):
            for name in CLIPS:
                for region, value in fitted[what][name].items():
                    self.assertAlmostEqual(value, self.moving[name]["shared"][what][region], delta=1e-6, msg=(what, name, region))

    def test_every_other_trial_changes_some_weight_and_says_what_a_limbs_skin_does(self):
        trials = self.told["trials"]
        self.assertEqual(next(iter(trials)), "as fitted")
        kinds = set(self.told["settings"]["limb_skin_means"])
        for label, one in trials.items():
            self.assertIn(one["limb_skin"], kinds, label)
            self.assertEqual(one["side_by_side"] <= one["pairs"], True, label)
            if label == "as fitted":
                continue
            same = one["reach_m"] == trials["as fitted"]["reach_m"] or (isinstance(one["reach_m"], float) and {one["reach_m"]} == set(trials["as fitted"]["reach_m"]))
            only_reach = label.startswith("every fold at")
            if not (only_reach and same):
                self.assertGreater(one["most_of_a_weight_from_the_fitted"], 0.0, label)
        self.assertEqual({one["limb_skin"] for one in trials.values()}, kinds)
        # A limb's skin that keeps its weights is skin that is not changed.
        for label, one in trials.items():
            if one["limb_skin"] != "shared":
                self.assertLess(one["points"], trials["as fitted"]["points"], label)

    def test_a_hull_is_no_farther_out_once_checked_than_the_rays_say(self):
        wrong = 0
        for name, frames in CLIPS.items():
            for key in ("folds", "shared"):
                found = self.moving[name][key]
                self.assertNotIn("bones_farthest_outside_m", self.moving[name]["original"])
                for region, by_rays in found["bones_farthest_outside_m"].items():
                    sure, mistaken = found["bones_farthest_surely_outside_m"][region], found["bones_mistaken"][region]
                    self.assertLessEqual(sure, by_rays + 1e-12, (name, key, region))
                    self.assertLessEqual(mistaken["frames"], frames)
                    self.assertEqual(mistaken["frames"] == 0, mistaken["most_in_a_frame"] == 0)
                    if not mistaken["frames"]:
                        self.assertEqual(sure, by_rays, (name, key, region))
                    wrong += mistaken["frames"]
        # The rays do miscount somewhere, which is why the check is there.
        self.assertGreater(wrong, 0)
        for key in ("sixth", "after"):
            for region, found in self.rest[key]["bones"].items():
                self.assertLessEqual(found["farthest_surely_outside_m"], found["farthest_outside_m"] + 1e-12, (key, region))
        for label, one in self.told["trials"].items():
            if "bones_farthest_outside_m" in one:
                for name in CLIPS:
                    for region, by_rays in one["bones_farthest_outside_m"][name].items():
                        self.assertLessEqual(one["bones_farthest_surely_outside_m"][name][region], by_rays + 1e-12, (label, name, region))

    def test_a_point_is_held_by_four_bones_at_most_and_few_points_are_changed(self):
        shared, skin = self.told["shared"], self.told["skin"]
        self.assertLessEqual(shared["most_bones_a_point"], 4)
        self.assertLessEqual(shared["places_wholly"], shared["places"])
        self.assertLess(shared["places"], skin["places"])
        self.assertLess(shared["points"], skin["points"])
        self.assertLessEqual(shared["handed"]["points_over_a_half"], shared["handed"]["points_over_a_tenth"])
        self.assertLessEqual(shared["handed"]["points_over_a_tenth"], shared["points"])
        self.assertLessEqual(shared["handed"]["most"], 1.0)

    def test_blender_draws_the_skin_where_the_arithmetic_puts_it(self):
        self.assertLess(self.told["arithmetic"]["drawn_within_m"], 1e-4)

    def test_the_chart_is_drawn_from_these_numbers(self):
        drawn = (REVIEWS / "refit-v7" / "weights.svg").read_text(encoding="utf-8")
        self.assertEqual(chart.figure(self.told, **drawing.IN_MOTION), drawn)

    def test_the_feet_are_where_the_sixth_refit_has_them(self):
        for name in CLIPS:
            self.assertLess(max(self.told["ground"][name].values()), 1e-3, name)


@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v7" / "refit.json").read_text(encoding="utf-8"))
        cls.rest, cls.moving, cls.frames, cls.trials = cls.told["at_rest"], cls.told["in_motion"], cls.told["by_frame"], cls.told["trials"]
        cls.count = sum(CLIPS.values())

    def total(self, key, what):
        return sum(sum(self.frames[name][key][what]) for name in CLIPS)

    def test_a_limb_through_the_body_is_a_fold_or_a_meeting_and_few_lie_between(self):
        seeds = self.told["seeds"]
        spans = seeds["apart_at_rest_m"]
        self.assertEqual((seeds["limb_through_body"], seeds["side_by_side"], seeds["apart_at_rest"]), (8450, 3609, 4841))
        self.assertEqual(sum(spans.values()), seeds["limb_through_body"])
        self.assertEqual(spans["0.6 to 1"] + spans["1 to 3"], 3320)
        self.assertEqual(spans["0.15 to 0.2"], min(spans.values()))
        self.assertLess(spans["0.15 to 0.2"], 0.3 * spans["0.1 to 0.15"])

    def test_the_meetings_are_in_the_run_and_the_attack_and_the_folds_in_every_clip(self):
        by_clip = self.told["seeds"]["by_clip"]
        self.assertEqual([by_clip[name]["apart_at_rest"] for name in CLIPS], [0, 31, 612, 4198])
        self.assertEqual([by_clip[name]["side_by_side"] for name in CLIPS], [291, 1245, 768, 1305])

    def test_there_are_two_folds_and_each_takes_its_own_reach(self):
        hips, neck = self.told["folds"]
        self.assertEqual((hips["named_for"], hips["seeds"], hips["pairs"], hips["reach_m"]), ("thigh L × trunk", 193, 3314, 0.2))
        self.assertEqual((neck["named_for"], neck["seeds"], neck["pairs"], neck["reach_m"]), ("neck × upper arm L", 39, 295, 0.15))
        self.assertEqual([hips["left"][reach]["pairs"] for reach in ("0.15", "0.20", "0.25")], [2085, 860, 819])
        self.assertGreater(hips["left"]["0.25"]["pairs"], 0.9 * hips["left"]["0.20"]["pairs"])
        self.assertEqual(neck["left"]["0.15"]["pairs"], 0)

    def test_the_sheets_of_a_fold_stay_side_by_side(self):
        self.assertEqual((self.total("folds", "side_by_side"), self.total("shared", "side_by_side")), (3601, 860))
        self.assertEqual(max(self.frames["01_Idle"]["shared"]["side_by_side"]), 0)
        self.assertEqual(sum(1 for pairs in self.frames["02_Walk"]["shared"]["side_by_side"] if not pairs), 69)
        for name in CLIPS:
            before, after = (self.moving[name][key]["crossing"]["side_by_side"] for key in ("folds", "shared"))
            self.assertLess(after["mean"], 0.65 * before["mean"], name)
            self.assertLess(after["most"], before["most"], name)

    def test_it_crosses_itself_less_than_the_sixth_refit_in_all_but_nine_frames(self):
        fewer = sum(a < b for name in CLIPS for a, b in zip(self.frames[name]["shared"]["pairs"], self.frames[name]["folds"]["pairs"], strict=True))
        more = {name: sum(a > b for a, b in zip(self.frames[name]["shared"]["pairs"], self.frames[name]["folds"]["pairs"], strict=True)) for name in CLIPS}
        self.assertEqual((fewer, more), (380, {"01_Idle": 0, "02_Walk": 4, "03_Run": 2, "04_Attack": 0}))
        self.assertEqual([round(self.total(key, "pairs") / self.count, 1) for key in ("original", "folds", "shared")], [80.3, 83.4, 67.7])
        under = {key: sum(a <= b for name in CLIPS for a, b in zip(self.frames[name][key]["pairs"], self.frames[name]["original"]["pairs"], strict=True)) for key in ("folds", "shared")}
        self.assertEqual(under, {"folds": 301, "shared": 336})

    def test_the_knee_against_the_flank_is_as_it_was(self):
        self.assertEqual((self.total("folds", "apart_at_rest"), self.total("shared", "apart_at_rest")), (4841, 4730))
        before, after = (self.moving["04_Attack"][key] for key in ("folds", "shared"))
        self.assertGreater(after["crossing"]["apart_at_rest"]["mean"], 0.95 * before["crossing"]["apart_at_rest"]["mean"])
        self.assertGreater(after["twice_m3"]["most"], 0.8 * before["twice_m3"]["most"])
        self.assertGreater(after["twice_m3"]["most"], 3 * self.moving["04_Attack"]["original"]["twice_m3"]["most"])
        self.assertEqual(after["crossing"]["kinds_most"]["shank × trunk"], before["crossing"]["kinds_most"]["shank × trunk"])

    def test_the_neck_and_the_upper_arms_no_longer_meet_in_any_frame(self):
        for name in CLIPS:
            self.assertEqual(self.moving[name]["shared"]["crossing"]["kinds_most"].get("neck × upper arm", 0), 0, name)

    def test_at_rest_it_is_the_sixth_refits_skin(self):
        self.assertLess(self.rest["moved_m"], 1e-6)
        self.assertEqual(self.rest["after"]["volume_m3"], self.rest["sixth"]["volume_m3"])
        self.assertEqual((self.rest["sixth"]["crossing"]["pairs"], self.rest["pairs_as_copied"], self.rest["after"]["crossing"]["pairs"]), (32, 28, 27))

    def test_under_a_tenth_of_the_skin_has_new_weights(self):
        shared, skin = self.told["shared"], self.told["skin"]
        self.assertEqual((shared["places"], shared["places_wholly"], shared["points"]), (1275, 507, 2522))
        self.assertLess(shared["points"], 0.1 * skin["points"])
        self.assertLess(shared["places"], 0.1 * skin["places"])
        self.assertEqual((shared["handed"]["points_over_a_tenth"], shared["handed"]["points_over_a_half"]), (905, 0))
        self.assertAlmostEqual(shared["handed"]["most"], 0.45, delta=0.005)
        self.assertEqual((shared["bones_of_a_mean"], shared["most_bones_a_point"]), (9, 4))

    def test_the_shared_skin_goes_up_to_two_fifths_of_a_metre_from_the_sixth_refits(self):
        far = {name: self.moving[name]["shared"]["from_the_sixth_m"]["most"] for name in CLIPS}
        self.assertEqual([round(far[name] * 100) for name in CLIPS], [9, 40, 41, 28])
        self.assertEqual(max(int(self.moving[name]["shared"]["points_over_1cm_from_the_sixth"]["most"]) for name in CLIPS), 988)

    def test_once_checked_the_bones_are_covered_as_the_sixth_refit_covers_them(self):
        for region in self.rest["after"]["bones"]:
            mine, sixth = (max(self.moving[name][key]["bones_farthest_surely_outside_m"][region] for name in CLIPS) for key in ("shared", "folds"))
            self.assertLessEqual(mine, sixth + 0.001, region)
            self.assertGreaterEqual(mine, sixth - 0.002, region)

    def test_the_rays_miscount_on_this_animal_and_never_on_the_sixth_refits(self):
        wrong = {key: {region: sum(self.moving[name][key]["bones_mistaken"][region]["frames"] for name in CLIPS) for region in self.rest["after"]["bones"]} for key in ("folds", "shared")}
        self.assertFalse(any(wrong["folds"].values()), wrong["folds"])
        self.assertEqual({region: frames for region, frames in wrong["shared"].items() if frames}, {"Humeral": 1, "MT": 5, "Pes": 3, "Shank": 14, "Thigh": 15})
        by_rays = {region: max(self.moving[name]["shared"]["bones_farthest_outside_m"][region] for name in CLIPS) for region in ("Thigh", "MT", "Shank")}
        self.assertEqual({region: round(far * 100, 1) for region, far in by_rays.items()}, {"Thigh": 20.0, "MT": 8.7, "Shank": 8.2})
        for key in ("sixth", "after"):
            self.assertFalse(any(one["mistaken"] for one in self.rest[key]["bones"].values()), key)

    def test_the_reach_is_what_matters(self):
        reaches = ("0.15", "0.20", "0.25", "0.30", "0.40")
        self.assertEqual([self.trials[f"every fold at {reach} m"]["side_by_side"] for reach in reaches], [2085, 860, 819, 808, 802])
        far = [self.trials[f"every fold at {reach} m"]["farthest_from_the_sixth_m"] for reach in reaches]
        self.assertEqual(far, sorted(far))
        walking = [self.trials[f"every fold at {reach} m"]["side_by_side_mean"]["02_Walk"] for reach in reaches[1:]]
        attack = [self.trials[f"every fold at {reach} m"]["side_by_side_mean"]["04_Attack"] for reach in reaches[1:]]
        self.assertEqual(walking, sorted(walking))
        self.assertEqual(attack, sorted(attack, reverse=True))

    def test_both_sheets_have_to_give(self):
        fitted = self.trials["as fitted"]
        kept = self.trials["a limb's skin keeps its weights, the body's takes the mean of both"]
        leads = self.trials["a limb's skin keeps its weights, the body's takes the limb's"]
        self.assertEqual((fitted["side_by_side"], kept["side_by_side"], leads["side_by_side"]), (860, 3142, 1769))
        self.assertGreater(leads["pairs"], self.total("folds", "pairs"))
        self.assertGreater(leads["farthest_from_the_sixth_m"], 1.0)
        self.assertLess(fitted["pairs"], min(kept["pairs"], leads["pairs"]))

    def test_the_other_choices_hardly_matter(self):
        others = (
            "all of the mean within 0.05 m",
            "none of the mean beyond 0.20 m",
            "none of the mean beyond 0.60 m",
            "sheets within 0.40 m of each other at rest",
            "every limb through the body, however far apart at rest",
            "as many bones a point as the mean gives",
        )
        left = [self.trials[label]["side_by_side"] for label in others]
        self.assertEqual((min(left), max(left)), (853, 860))
        every = self.trials["every limb through the body, however far apart at rest"]
        self.assertEqual(every["seeds"] - self.trials["as fitted"]["seeds"], 131)
        self.assertAlmostEqual(every["apart_at_rest_mean"]["04_Attack"], self.trials["as fitted"]["apart_at_rest_mean"]["04_Attack"], delta=0.2)


if __name__ == "__main__":
    unittest.main()
