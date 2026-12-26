"""How far two triangles pass through each other: the arithmetic of `tools/crossing_maths.py`.

Every triangle in these tests is made up here, so that the length two
of them share can be worked out by hand, or found a second way: by
asking where each side of one goes through the other. Whether Blender's
own tree names the same pairs is `just crossing-depth-check`, which
needs Blender.
"""

import importlib.util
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
    import crossing_maths as depth
    import numpy as np

NEEDS = "needs NumPy"
# A triangle in the ground, and one that stands through it along the line y = 0.5 from x = 0.25 to x = 1.75.
GROUND = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (0.0, 4.0, 0.0)]
BLADE = [(0.25, 0.5, -1.0), (1.75, 0.5, -1.0), (1.0, 0.5, 1.0)]


def through(side, triangle):
    """Where a side goes through a triangle, or nothing: a second way to the line two triangles share."""
    start, end = side
    a, b, c = triangle
    normal = np.cross(b - a, c - a)
    before, after = np.dot(start - a, normal), np.dot(end - a, normal)
    if before * after > 0 or before == after:
        return None
    spot = start + (end - start) * before / (before - after)
    for one, other in ((a, b), (b, c), (c, a)):
        if np.dot(np.cross(other - one, spot - one), normal) < 0:
            return None
    return spot


def by_sides(one, other):
    """The length two triangles share, by where the sides of each go through the other."""
    spots = []
    for triangle, across in ((one, other), (other, one)):
        for at in range(3):
            spot = through((triangle[at], triangle[(at + 1) % 3]), across)
            if spot is not None:
                spots.append(spot)
    return max((float(np.linalg.norm(a - b)) for a in spots for b in spots), default=0.0)


@unittest.skipUnless(HAVE, NEEDS)
class SharedTest(unittest.TestCase):
    def length(self, one, other):
        found, flat = depth.shared(np.array([one], dtype=float), np.array([other], dtype=float))
        return float(found[0]), bool(flat[0])

    def test_a_blade_through_the_ground_shares_the_line_it_cuts(self):
        # At the ground the blade is half as wide as at its foot: from x = 0.625 to x = 1.375.
        self.assertEqual(self.length(GROUND, BLADE), (0.75, False))

    def test_either_triangle_may_come_first(self):
        self.assertEqual(self.length(BLADE, GROUND), (0.75, False))

    def test_the_order_of_a_triangles_corners_does_not_matter(self):
        for turn in ((1, 2, 0), (2, 0, 1), (0, 2, 1)):
            with self.subTest(turn=turn):
                self.assertAlmostEqual(self.length([GROUND[at] for at in turn], [BLADE[at] for at in turn])[0], 0.75, places=12)

    def test_a_blade_that_ends_above_the_ground_shares_nothing(self):
        lifted = [(x, y, z + 1.5) for x, y, z in BLADE]
        self.assertEqual(self.length(GROUND, lifted), (0.0, False))

    def test_a_blade_beside_the_ground_shares_nothing(self):
        aside = [(x + 10.0, y, z) for x, y, z in BLADE]
        self.assertEqual(self.length(GROUND, aside), (0.0, False))

    def test_a_blade_that_only_touches_with_its_tip_shares_nothing(self):
        tip = [(0.25, 0.5, 1.0), (1.75, 0.5, 1.0), (1.0, 0.5, 0.0)]
        self.assertEqual(self.length(GROUND, tip), (0.0, False))

    def test_only_what_both_triangles_reach_is_shared(self):
        # The blade cuts the ground's plane from x = 3 to x = 5, and the ground ends on that line at x = 3.5.
        long = [(2.0, 0.5, -1.0), (6.0, 0.5, -1.0), (4.0, 0.5, 1.0)]
        self.assertAlmostEqual(self.length(GROUND, long)[0], 0.5, places=12)

    def test_two_triangles_in_one_plane_are_marked_and_given_no_length(self):
        over = [(1.0, 1.0, 0.0), (5.0, 1.0, 0.0), (1.0, 5.0, 0.0)]
        self.assertEqual(self.length(GROUND, over), (0.0, True))

    def test_level_planes_that_stand_apart_are_not_one_plane(self):
        above = [(x, y, 0.5) for x, y, _ in GROUND]
        self.assertEqual(self.length(GROUND, above), (0.0, False))

    def test_a_triangle_with_no_area_has_nothing_and_is_not_marked(self):
        line = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0)]
        self.assertEqual(self.length(GROUND, line), (0.0, False))
        self.assertEqual(self.length(line, BLADE), (0.0, False))

    def test_two_triangles_on_one_corner_share_the_line_from_it(self):
        # The second stands on the ground's first corner and cuts the ground along x = y, as far as its far side reaches: to (0.3, 0.3).
        on_corner = [(0.0, 0.0, 0.0), (0.6, 0.0, 1.0), (0.0, 0.6, -1.0)]
        self.assertAlmostEqual(self.length(GROUND, on_corner)[0], 0.3 * math.sqrt(2), places=12)

    def test_two_triangles_on_one_corner_that_part_there_share_nothing(self):
        away = [(0.0, 0.0, 0.0), (-1.0, 0.0, 1.0), (0.0, -1.0, 1.0)]
        self.assertEqual(self.length(GROUND, away), (0.0, False))

    def test_many_pairs_agree_with_where_sides_go_through(self):
        random = np.random.default_rng(11)
        one = random.uniform(-1, 1, (3000, 3, 3))
        other = random.uniform(-1, 1, (3000, 3, 3))
        found, flat = depth.shared(one, other)
        self.assertFalse(flat.any())
        again = np.array([by_sides(a, b) for a, b in zip(one, other, strict=True)])
        self.assertGreater(int((again > 0).sum()), 500)
        self.assertEqual(int((found > 0).sum()), int((again > 0).sum()))
        np.testing.assert_allclose(found, again, rtol=0, atol=1e-12)

    def test_a_pair_needs_a_triangle_from_each_list(self):
        with self.assertRaises(ValueError):
            depth.shared(np.zeros((2, 3, 3)), np.zeros((3, 3, 3)))

    def test_no_pairs_give_no_lengths(self):
        found, flat = depth.shared(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))
        self.assertEqual((len(found), len(flat)), (0, 0))


@unittest.skipUnless(HAVE, NEEDS)
class LeaningTest(unittest.TestCase):
    def lean(self, one, other):
        return float(depth.leaning(np.array([one], dtype=float), np.array([other], dtype=float))[0])

    def test_a_wall_stands_square_to_the_ground(self):
        self.assertAlmostEqual(self.lean(GROUND, BLADE), 90.0, places=12)

    def test_two_triangles_in_level_planes_do_not_lean(self):
        self.assertAlmostEqual(self.lean(GROUND, [(x, y, 2.0) for x, y, _ in GROUND]), 0.0, places=12)

    def test_a_roof_at_forty_five_degrees(self):
        roof = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 1.0)]
        self.assertAlmostEqual(self.lean(GROUND, roof), 45.0, places=12)

    def test_the_way_a_triangle_faces_does_not_matter(self):
        roof = [(0.0, 0.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 0.0)]
        self.assertAlmostEqual(self.lean(GROUND, roof), 45.0, places=12)

    def test_a_triangle_with_no_area_gives_ninety(self):
        self.assertEqual(self.lean(GROUND, [(0.0, 0.0, 0.0)] * 3), 90.0)


@unittest.skipUnless(HAVE, NEEDS)
class CornersTest(unittest.TestCase):
    # Six triangles about one point, one far off, and one with two corners in one place.
    FAN = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 6), (0, 6, 1), (7, 8, 9), (1, 1, 2)])

    def test_corners_in_common_are_counted(self):
        pairs = np.array([(0, 1), (0, 2), (0, 6), (0, 0)])
        self.assertEqual(depth.corners_shared(self.FAN, pairs).tolist(), [2, 1, 0, 3])

    def test_the_place_of_a_corner_in_its_list_does_not_matter(self):
        turned = np.array([(2, 0, 1), (3, 0, 2)])
        self.assertEqual(depth.corners_shared(turned, np.array([(0, 1)])).tolist(), [2])

    def test_no_pairs_give_no_counts(self):
        self.assertEqual(len(depth.corners_shared(self.FAN, np.zeros((0, 2), dtype=np.int64))), 0)

    def test_every_pair_with_just_one_corner_in_common_is_listed(self):
        # Of the fan's fifteen pairs six are neighbours with a side in common. The triangle with two corners in one place is in none.
        self.assertEqual(depth.sharing_one_corner(self.FAN).tolist(), [[0, 2], [0, 3], [0, 4], [1, 3], [1, 4], [1, 5], [2, 4], [2, 5], [3, 5]])

    def test_triangles_with_nothing_in_common_give_no_pairs(self):
        self.assertEqual(depth.sharing_one_corner(np.arange(12).reshape(4, 3)).shape, (0, 2))
        self.assertEqual(depth.sharing_one_corner(np.zeros((0, 3), dtype=np.int64)).shape, (0, 2))

    def test_every_listed_pair_has_one_corner_in_common_and_none_is_left_out(self):
        random = np.random.default_rng(5)
        soup = random.integers(0, 40, (120, 3))
        found = depth.sharing_one_corner(soup)
        whole = [at for at, (a, b, c) in enumerate(soup.tolist()) if len({a, b, c}) == 3]
        every = np.array([(a, b) for at, a in enumerate(whole) for b in whole[at + 1 :]])
        self.assertEqual(found.tolist(), every[depth.corners_shared(soup, every) == 1].tolist())
        self.assertGreater(len(found), 100)

    def test_a_far_corner_stands_off_the_other_plane_by_its_height(self):
        # On the ground's first corner stands a triangle whose far corners are 1 above and 1 below the ground.
        points = np.array([*GROUND, (0.6, 0.0, 1.0), (0.0, 0.6, -1.0)])
        corners = np.array([(0, 1, 2), (0, 3, 4)])
        self.assertEqual(depth.standing_off(points, corners, np.array([(0, 1)])).tolist(), [1.0])

    def test_the_nearer_of_the_two_triangles_answers(self):
        # A triangle with no corner in common whose lowest corner is a quarter above the ground: its plane is farther from every corner of the ground.
        points = np.array([*GROUND, (1.0, 1.0, 0.25), (2.0, 1.0, 3.0), (1.0, 2.0, 3.0)])
        corners = np.arange(6).reshape(2, 3)
        self.assertEqual(depth.standing_off(points, corners, np.array([(0, 1)])).tolist(), [0.25])
        self.assertEqual(depth.standing_off(points, corners, np.array([(1, 0)])).tolist(), [0.25])

    def test_a_corner_in_common_is_not_asked(self):
        # The corner in common stands in both planes. Were it asked, every pair on a corner would stand off by nothing.
        points = np.array([*GROUND, (0.6, 0.0, 0.5), (0.0, 0.6, -2.0)])
        self.assertEqual(depth.standing_off(points, np.array([(0, 1, 2), (0, 3, 4)]), np.array([(0, 1)])).tolist(), [0.5])
        self.assertEqual(depth.standing_off(points, np.array([(1, 2, 0), (4, 0, 3)]), np.array([(0, 1)])).tolist(), [0.5])

    def test_a_side_that_lies_in_the_other_plane_stands_off_by_nothing(self):
        points = np.array([*GROUND, (1.0, 1.0, 0.0), (0.0, 0.6, -2.0)])
        self.assertEqual(depth.standing_off(points, np.array([(0, 1, 2), (0, 3, 4)]), np.array([(0, 1)])).tolist(), [0.0])

    def test_a_triangle_with_no_area_is_asked_nothing(self):
        points = np.array([*GROUND, (5.0, 5.0, 5.0)])
        corners = np.array([(0, 1, 2), (0, 0, 1), (3, 3, 3)])
        self.assertEqual(depth.standing_off(points, corners, np.array([(0, 1), (1, 2)])).tolist(), [math.inf, math.inf])
        # A whole triangle beside one with no area still says how far that one's corner stands off its own plane.
        self.assertEqual(depth.standing_off(points, corners, np.array([(0, 2)])).tolist(), [5.0])
        self.assertEqual(len(depth.standing_off(points, corners, np.zeros((0, 2), dtype=np.int64))), 0)

    def test_a_side_that_runs_on_from_a_side_lies_along_it(self):
        # A second triangle's side from the ground's first corner runs part of the way along the ground's own first side.
        points = np.array([*GROUND, (2.0, 0.0, 0.0), (0.0, -1.0, 1.0)])
        corners = np.array([(0, 1, 2), (0, 3, 4)])
        self.assertEqual(depth.side_along_side(points, corners, np.array([(0, 1), (1, 0)])).tolist(), [0.0, 0.0])
        # Listed from another corner it is the same pair.
        self.assertEqual(depth.side_along_side(points, np.array([(1, 2, 0), (4, 0, 3)]), np.array([(0, 1)])).tolist(), [0.0])

    def test_two_sides_at_an_angle_give_its_sine(self):
        # A side at thirty degrees to the ground's first side, and nothing nearer: the other sides stand a right angle or more away.
        points = np.array([*GROUND, (math.cos(math.radians(30)), -math.sin(math.radians(30)), 0.0), (-1.0, -1.0, 1.0)])
        self.assertAlmostEqual(float(depth.side_along_side(points, np.array([(0, 1, 2), (0, 3, 4)]), np.array([(0, 1)]))[0]), 0.5, places=12)

    def test_sides_that_run_opposite_ways_do_not_lie_along_each_other(self):
        # The second triangle's side runs back from the corner along the ground's first side: the two touch at the corner alone.
        points = np.array([*GROUND, (-2.0, 0.0, 0.0), (-1.0, -1.0, 1.0)])
        self.assertEqual(depth.side_along_side(points, np.array([(0, 1, 2), (0, 3, 4)]), np.array([(0, 1)])).tolist(), [math.inf])

    def test_only_a_pair_on_one_corner_is_asked_for_its_sides(self):
        points = np.array([*GROUND, (2.0, 0.0, 0.0), (0.0, -1.0, 1.0), (5.0, 5.0, 5.0)])
        corners = np.array([(0, 1, 2), (0, 1, 4), (3, 4, 5)])
        # Two corners in common, and none.
        self.assertEqual(depth.side_along_side(points, corners, np.array([(0, 1), (0, 2)])).tolist(), [math.inf, math.inf])
        self.assertEqual(len(depth.side_along_side(points, corners, np.zeros((0, 2), dtype=np.int64))), 0)

    def test_a_point_is_as_high_off_a_plane_as_blender_would_make_it(self):
        # A triangle of area a half in the ground, listed so that its normal by this arithmetic points down: a point one above it stands at minus one, which is twice the area.
        triangle = np.array([[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]])
        self.assertEqual(depth.heights_in_singles(triangle, np.array([(0.25, 0.25, 1.0)])).tolist(), [-1.0])
        self.assertEqual(depth.heights_in_singles(triangle[:, ::-1], np.array([(0.25, 0.25, 1.0)])).tolist(), [1.0])
        self.assertEqual(depth.heights_in_singles(4 * triangle, np.array([(0.25, 0.25, 1.0)])).tolist(), [-16.0])
        self.assertEqual(depth.heights_in_singles(triangle, np.array([(0.25, 0.25, 1.0)])).dtype, np.float32)

    def test_the_second_corner_is_always_exactly_in_its_own_plane(self):
        scatter = np.random.default_rng(3)
        triangles = scatter.uniform(-4.0, 4.0, (500, 3, 3)).astype(np.float32).astype(np.float64)
        self.assertFalse(depth.heights_in_singles(triangles, triangles[:, 1]).any())
        # Another corner is in the plane too, and what the rounding leaves is for some exactly nothing and for some not.
        left = depth.heights_in_singles(triangles, triangles[:, 0])
        self.assertTrue((left == 0).any())
        self.assertTrue((left != 0).any())
        self.assertLess(float(np.abs(left).max()), 1e-4)

    def test_a_pair_is_lost_where_the_corner_in_common_is_second_in_both_lists(self):
        scatter = np.random.default_rng(4)
        ones = scatter.uniform(-4.0, 4.0, (300, 3, 3)).astype(np.float32).astype(np.float64)
        others = scatter.uniform(-4.0, 4.0, (300, 3, 3)).astype(np.float32).astype(np.float64)
        others[:, 1] = ones[:, 1]
        second = np.ones(300, dtype=np.int64)
        self.assertTrue(depth.lost_on_a_corner(ones, others, second, second).all())

    def test_a_pair_is_lost_only_where_a_height_is_exactly_nothing(self):
        scatter = np.random.default_rng(5)
        ones = scatter.uniform(-4.0, 4.0, (400, 3, 3)).astype(np.float32).astype(np.float64)
        others = scatter.uniform(-4.0, 4.0, (400, 3, 3)).astype(np.float32).astype(np.float64)
        # The corner in common is second in the first list and first in the second.
        others[:, 0] = ones[:, 1]
        second, first = np.ones(400, dtype=np.int64), np.zeros(400, dtype=np.int64)
        lost = depth.lost_on_a_corner(ones, others, second, first)
        self.assertEqual(lost.tolist(), (depth.heights_in_singles(others, ones[:, 1]) == 0).tolist())
        self.assertTrue(lost.any())
        self.assertFalse(lost.all())
        # Second in neither list, nothing is lost whatever the heights are.
        others[:, 0], ones[:, 0] = ones[:, 0].copy(), ones[:, 0]
        self.assertFalse(depth.lost_on_a_corner(ones, others, first, first).any())
        self.assertEqual(len(depth.lost_on_a_corner(ones[:0], others[:0], first[:0], first[:0])), 0)

    def test_which_triangle_is_first_does_not_matter(self):
        scatter = np.random.default_rng(6)
        ones = scatter.uniform(-4.0, 4.0, (200, 3, 3)).astype(np.float32).astype(np.float64)
        others = scatter.uniform(-4.0, 4.0, (200, 3, 3)).astype(np.float32).astype(np.float64)
        others[:, 2] = ones[:, 1]
        second, third = np.ones(200, dtype=np.int64), np.full(200, 2, dtype=np.int64)
        self.assertEqual(depth.lost_on_a_corner(ones, others, second, third).tolist(), depth.lost_on_a_corner(others, ones, third, second).tolist())

    def test_the_triangles_of_a_pair_are_taken_by_their_corners(self):
        points = np.arange(30, dtype=float).reshape(10, 3)
        one, other = depth.of_pairs(points, self.FAN, np.array([(0, 6)]))
        self.assertEqual(one.tolist(), [points[[0, 1, 2]].tolist()])
        self.assertEqual(other.tolist(), [points[[7, 8, 9]].tolist()])


@unittest.skipUnless(HAVE, NEEDS)
class SearchTest(unittest.TestCase):
    def test_boxes_that_touch_are_found_as_by_asking_every_pair(self):
        random = np.random.default_rng(3)
        low = random.uniform(0, 10, (500, 3))
        high = low + random.uniform(0, 1.5, (500, 3))
        first, second = np.triu_indices(500, k=1)
        touch = ((low[first] <= high[second]) & (low[second] <= high[first])).all(axis=1)
        every = np.stack([first[touch], second[touch]], axis=1)
        self.assertGreater(len(every), 200)
        self.assertEqual(depth.boxes_touching(low, high).tolist(), every.tolist())

    def test_holding_few_pairs_at_once_finds_the_same(self):
        random = np.random.default_rng(4)
        low = random.uniform(0, 5, (200, 3))
        high = low + random.uniform(0, 1.0, (200, 3))
        self.assertEqual(depth.boxes_touching(low, high, most=7).tolist(), depth.boxes_touching(low, high).tolist())

    def test_boxes_that_share_only_a_face_touch(self):
        low = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.5, 0.0, 0.0)])
        high = low + 1.0
        self.assertEqual(depth.boxes_touching(low, high).tolist(), [[0, 1]])

    def test_the_axis_the_boxes_spread_on_does_not_matter(self):
        low = np.array([(0.0, 0.0, 0.0), (0.0, 0.5, 9.0), (0.0, 0.5, 0.5), (0.0, 7.0, 0.0)])
        high = low + 1.0
        for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            with self.subTest(order=order):
                self.assertEqual(depth.boxes_touching(low[:, order], high[:, order]).tolist(), [[0, 2]])

    def test_fewer_than_two_boxes_give_no_pairs(self):
        self.assertEqual(depth.boxes_touching(np.zeros((1, 3)), np.ones((1, 3))).shape, (0, 2))
        self.assertEqual(depth.boxes_touching(np.zeros((0, 3)), np.zeros((0, 3))).shape, (0, 2))

    def test_a_box_needs_both_corners_the_right_way_up(self):
        with self.assertRaises(ValueError):
            depth.boxes_touching(np.zeros((2, 3)), np.ones((3, 3)))
        with self.assertRaises(ValueError):
            depth.boxes_touching(np.ones((2, 3)), np.zeros((2, 3)))

    def soup(self):
        random = np.random.default_rng(7)
        middle = random.uniform(0, 4, (300, 1, 3))
        points = (middle + random.uniform(-0.5, 0.5, (300, 3, 3))).reshape(-1, 3)
        corners = np.arange(900).reshape(300, 3)
        # Two pairs are given a corner in common, and one triangle two corners in one place.
        corners[5, 0], corners[9, 1], corners[20, 2] = corners[6, 0], corners[10, 2], corners[20, 1]
        return points, corners

    def test_a_whole_skin_is_searched_as_by_asking_every_pair(self):
        points, corners = self.soup()
        pairs, lengths = depth.crossing_apart(points, corners)
        first, second = np.triu_indices(300, k=1)
        every = np.stack([first, second], axis=1)
        length, _ = depth.shared(*depth.of_pairs(points, corners, every))
        keep = (depth.corners_shared(corners, every) == 0) & (length > 0) & (every != 20).all(axis=1)
        self.assertGreater(int(keep.sum()), 50)
        self.assertEqual(pairs.tolist(), every[keep].tolist())
        self.assertEqual(lengths.tolist(), length[keep].tolist())

    def test_the_search_leaves_out_pairs_on_a_corner_and_triangles_with_no_area(self):
        points, corners = self.soup()
        found = {tuple(pair) for pair in depth.crossing_apart(points, corners)[0].tolist()}
        self.assertNotIn((5, 6), found)
        self.assertNotIn((9, 10), found)
        self.assertFalse(any(20 in pair for pair in found))

    def test_two_triangles_that_cross_are_one_pair_with_its_length(self):
        points = np.array(GROUND + BLADE)
        pairs, lengths = depth.crossing_apart(points, np.arange(6).reshape(2, 3))
        self.assertEqual((pairs.tolist(), lengths.tolist()), ([[0, 1]], [0.75]))

    def knot(self):
        """A soup in which many triangles hang on a few corners, so that pairs on a corner cross as well as pairs with none."""
        random = np.random.default_rng(11)
        points = random.uniform(0, 1, (60, 3))
        corners = np.array([random.choice(60, 3, replace=False) for _ in range(150)])
        return points, corners, depth.sharing_one_corner(corners)

    def test_the_count_by_the_lengths_is_the_search_and_the_pairs_on_a_corner_together(self):
        points, corners, on_a_corner = self.knot()
        floor = 0.05
        first, second = np.triu_indices(len(corners), k=1)
        every = np.stack([first, second], axis=1)
        length, _ = depth.shared(*depth.of_pairs(points, corners, every))
        common = depth.corners_shared(corners, every)
        asked = ((common == 0) & (length > 0)) | ((common == 1) & (length > floor))
        found = depth.pairs_by_the_lengths(points, corners, on_a_corner, floor)
        self.assertEqual(found.tolist(), every[asked].tolist())
        # Both kinds are there, and no two triangles with two corners in common.
        kinds = depth.corners_shared(corners, found)
        self.assertGreater(int((kinds == 0).sum()), 50)
        self.assertGreater(int((kinds == 1).sum()), 50)
        self.assertFalse((kinds == 2).any())

    def test_a_least_length_leaves_out_the_pairs_a_move_could_undo(self):
        points, corners, on_a_corner = self.knot()
        every = depth.pairs_by_the_lengths(points, corners, on_a_corner, 0.05)
        least = 0.02
        kept = depth.pairs_by_the_lengths(points, corners, on_a_corner, 0.05, least)
        length, _ = depth.shared(*depth.of_pairs(points, corners, every))
        kinds = depth.corners_shared(corners, every)
        stays = np.where(kinds == 0, length >= least, depth.standing_off(points, corners, every) >= least)
        self.assertEqual(kept.tolist(), every[stays].tolist())
        self.assertLess(len(kept), len(every))
        self.assertGreater(len(kept), 0)
        # With no least length nothing is left out.
        self.assertEqual(depth.pairs_by_the_lengths(points, corners, on_a_corner, 0.05, 0.0).tolist(), every.tolist())

    def test_a_skin_with_no_crossing_has_no_pairs(self):
        points = np.array([*GROUND, (0.0, 0.0, 5.0), (4.0, 0.0, 5.0), (0.0, 4.0, 5.0)])
        corners = np.arange(6).reshape(2, 3)
        self.assertEqual(depth.pairs_by_the_lengths(points, corners, depth.sharing_one_corner(corners), 0.01).shape, (0, 2))

    def test_a_floor_below_nothing_is_refused(self):
        points, corners, on_a_corner = self.knot()
        with self.assertRaises(ValueError):
            depth.pairs_by_the_lengths(points, corners, on_a_corner, -1.0)
        with self.assertRaises(ValueError):
            depth.pairs_by_the_lengths(points, corners, on_a_corner, 0.01, -1.0)

    def test_each_pair_comes_with_the_length_a_move_could_undo_it_by(self):
        points, corners, on_a_corner = self.knot()
        pairs, undone_by = depth.crossings(points, corners, on_a_corner, 0.05)
        self.assertEqual(pairs.tolist(), depth.pairs_by_the_lengths(points, corners, on_a_corner, 0.05).tolist())
        length, _ = depth.shared(*depth.of_pairs(points, corners, pairs))
        kinds = depth.corners_shared(corners, pairs)
        wanted = np.where(kinds == 0, length, depth.standing_off(points, corners, pairs))
        self.assertEqual(undone_by.tolist(), wanted.tolist())
        self.assertTrue((undone_by > 0).all())
        with self.assertRaises(ValueError):
            depth.crossings(points, corners, on_a_corner, -1.0)

    def test_the_pairs_come_in_order_the_lower_triangle_first(self):
        points, corners, on_a_corner = self.knot()
        pairs, _ = depth.crossings(points, corners, on_a_corner, 0.05)
        self.assertTrue((pairs[:, 0] < pairs[:, 1]).all())
        self.assertEqual(pairs.tolist(), sorted(pairs.tolist()))


@unittest.skipUnless(HAVE, NEEDS)
class BesideTest(unittest.TestCase):
    def test_two_counts_are_set_beside_each_other_frame_by_frame(self):
        told = depth.set_beside([3, 0, 5, 2], [1, 0, 9, 2])
        self.assertEqual(told, {"frames": 4, "mine": 10.0, "theirs": 12.0, "frames_with_more": 1, "frames_with_fewer": 1, "most_more_in_a_frame": 2.0, "most_fewer_in_a_frame": 4.0, "most_of_mine_in_a_frame": 5.0, "at_most_of_mine": 2})

    def test_a_count_that_is_never_the_larger_has_no_most(self):
        told = depth.set_beside([1, 1], [1, 4])
        self.assertEqual((told["frames_with_more"], told["most_more_in_a_frame"], told["most_fewer_in_a_frame"]), (0, 0.0, 3.0))

    def test_the_first_frame_of_the_most_is_given(self):
        self.assertEqual(depth.set_beside([2, 7, 7], [0, 0, 0])["at_most_of_mine"], 1)

    def test_counts_of_other_lengths_or_of_no_frame_are_refused(self):
        with self.assertRaises(ValueError):
            depth.set_beside([1, 2], [1])
        with self.assertRaises(ValueError):
            depth.set_beside([], [])


@unittest.skipUnless(HAVE, NEEDS)
class CountingTest(unittest.TestCase):
    def test_lengths_under_each_floor_are_counted(self):
        self.assertEqual(depth.grazing(np.array([0.0, 0.002, 0.02, 0.5]), (0.001, 0.01, 1.0)), {"0.001": 1, "0.01": 2, "1": 4})

    def test_each_pair_is_kept_with_its_length(self):
        self.assertEqual(depth.keyed(np.array([(3, 9), (4, 5)]), np.array([0.5, 0.25])), {(3, 9): 0.5, (4, 5): 0.25})

    def test_a_length_for_each_pair_is_asked(self):
        with self.assertRaises(ValueError):
            depth.keyed(np.array([(3, 9), (4, 5)]), np.array([0.5]))

    def test_with_no_floor_every_pair_that_shares_a_line_is_kept(self):
        mine = {(1, 2): 0.5, (3, 4): 0.0, (5, 6): 1e-9}
        theirs = {(1, 2): 0.4, (7, 8): 0.2}
        self.assertEqual(depth.agreeing(mine, theirs, 0.0), {"mine": 2, "theirs": 2, "both": 1, "only_mine": 1, "only_theirs": 1})

    def test_a_floor_leaves_out_short_pairs_of_both(self):
        mine = {(1, 2): 0.5, (5, 6): 0.001, (7, 8): 0.05}
        theirs = {(1, 2): 0.4, (5, 6): 0.5, (7, 8): 0.2}
        self.assertEqual(depth.agreeing(mine, theirs, 0.1), {"mine": 1, "theirs": 3, "both": 1, "only_mine": 0, "only_theirs": 2})

    def test_a_pair_just_at_the_floor_is_kept(self):
        self.assertEqual(depth.agreeing({(1, 2): 0.1}, {}, 0.1)["mine"], 1)

    def test_a_floor_is_a_length(self):
        with self.assertRaises(ValueError):
            depth.agreeing({}, {}, -1.0)


if __name__ == "__main__":
    unittest.main()
