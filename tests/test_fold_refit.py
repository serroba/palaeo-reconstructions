"""The refitted adult's folds parted: the arithmetic, the pictures made of numbers and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other, with the chart drawn from them, and with the fifth
refit's and the motion check's, not that the animal is right.
"""

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = bool(importlib.util.find_spec("numpy"))
if HAVE:
    import numpy as np
    import refit_fold_chart as drawing
    import refit_fold_maths as fold
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
ARMS, THIGHS = "neck × upper arm", "thigh × trunk"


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


def two(*shapes):
    """Several shapes as one skin."""
    points, faces, count = [], [], 0
    for mine, cut in shapes:
        points.append(mine)
        faces.append(cut + count)
        count += len(mine)
    return np.vstack(points), np.vstack(faces)


@unittest.skipUnless(HAVE, NEEDS)
class AreaTest(unittest.TestCase):
    def test_the_points_of_a_sheet_stand_for_all_of_it(self):
        points, faces = sheet(0.0)
        area = fold.area_of(points, faces)
        self.assertAlmostEqual(float(area.sum()), 4.0)
        self.assertTrue((area > 0).all())

    def test_a_corner_of_two_triangles_stands_for_a_third_of_each(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        np.testing.assert_allclose(fold.area_of(points, faces), [1 / 3, 1 / 6, 1 / 3, 1 / 6])

    def test_a_point_no_triangle_has_stands_for_nothing(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 5.0]])
        self.assertEqual(float(fold.area_of(points, np.array([[0, 1, 2]], dtype=np.int64))[3]), 0.0)


@unittest.skipUnless(HAVE, NEEDS)
class NearestTest(unittest.TestCase):
    def test_it_is_the_distance_to_whichever_is_nearest(self):
        points = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        some = np.array([[0.0, 4.0, 0.0], [9.0, 0.0, 0.0]])
        np.testing.assert_allclose(fold.nearest(points, some), [4.0, 5.0, 1.0])

    def test_many_points_are_worked_through_in_parts(self):
        spread = np.random.default_rng(7).uniform(-1, 1, (3 * fold.AT_ONCE + 5, 3))
        some = spread[::50]
        plain = np.linalg.norm(spread[:, None, :] - some[None, :, :], axis=2).min(axis=1)
        np.testing.assert_allclose(fold.nearest(spread, some), plain)

    def test_it_says_which_is_nearest(self):
        points = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        some = np.array([[0.0, 4.0, 0.0], [9.0, 0.0, 0.0]])
        far, which = fold.nearest_of(points, some)
        np.testing.assert_allclose(far, [4.0, 5.0, 1.0])
        self.assertEqual(which.tolist(), [0, 0, 1])

    def test_there_must_be_something_to_be_near(self):
        with self.assertRaises(ValueError):
            fold.nearest(np.zeros((2, 3)), np.zeros((0, 3)))


@unittest.skipUnless(HAVE, NEEDS)
class GroupedTest(unittest.TestCase):
    def test_points_near_each_other_are_one_group(self):
        points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.4, 0.0, 0.0], [5.3, 0.0, 0.0], [9.0, 0.0, 0.0]])
        self.assertEqual(fold.grouped(points, 0.5).tolist(), [0, 1, 0, 1, 2])

    def test_a_chain_of_near_points_joins_its_ends(self):
        chain = np.array([[step * 0.4, 0.0, 0.0] for step in range(10)])
        self.assertEqual(set(fold.grouped(chain, 0.5).tolist()), {0})
        self.assertEqual(fold.grouped(chain, 0.3).tolist(), list(range(10)))

    def test_groups_are_numbered_in_the_order_of_their_first_point(self):
        points = np.array([[9.0, 0.0, 0.0], [0.0, 0.0, 0.0], [9.1, 0.0, 0.0], [0.1, 0.0, 0.0]])
        self.assertEqual(fold.grouped(points, 0.5).tolist(), [0, 1, 0, 1])

    def test_points_just_as_far_apart_as_allowed_are_together(self):
        points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        self.assertEqual(fold.grouped(points, 0.5).tolist(), [0, 0])
        self.assertEqual(fold.grouped(points, 0.49).tolist(), [0, 1])

    def test_no_points_are_no_groups_and_a_distance_is_not_less_than_nothing(self):
        self.assertEqual(len(fold.grouped(np.zeros((0, 3)), 0.5)), 0)
        with self.assertRaises(ValueError):
            fold.grouped(np.zeros((2, 3)), -0.1)


@unittest.skipUnless(HAVE, NEEDS)
class SeededTest(unittest.TestCase):
    def setUp(self):
        self.faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.int64)

    def test_the_corners_of_a_new_pair_are_seeds(self):
        marked = fold.seeded(np.array([[0, 2]]), np.zeros((0, 2), dtype=np.int64), self.faces, 9)
        self.assertEqual(np.flatnonzero(marked).tolist(), [0, 1, 2, 4, 5, 6])

    def test_a_pair_the_other_skin_has_too_seeds_nothing(self):
        pairs = np.array([[0, 2], [1, 3]])
        marked = fold.seeded(pairs, np.array([[0, 2]]), self.faces, 9)
        self.assertEqual(np.flatnonzero(marked).tolist(), [2, 3, 4, 6, 7, 8])
        self.assertFalse(fold.seeded(pairs, pairs, self.faces, 9).any())

    def test_no_pairs_are_no_seeds(self):
        self.assertFalse(fold.seeded(np.zeros((0, 2), dtype=np.int64), np.array([[0, 1]]), self.faces, 9).any())


@unittest.skipUnless(HAVE, NEEDS)
class MeanMoveTest(unittest.TestCase):
    def setUp(self):
        self.points, faces = sheet(0.0)
        self.weight = fold.area_of(self.points, faces)
        self.all = np.arange(len(self.points))

    def test_a_move_that_is_the_same_everywhere_is_its_own_mean(self):
        level = np.tile([0.1, -0.2, 0.3], (len(self.points), 1))
        np.testing.assert_allclose(fold.mean_move(self.points, level, self.weight, 0.5, self.all), level, atol=1e-12)

    def test_a_point_with_nothing_in_reach_keeps_its_own_move(self):
        move = np.random.default_rng(3).normal(size=(len(self.points), 3))
        np.testing.assert_allclose(fold.mean_move(self.points, move, self.weight, 0.05, self.all), move, atol=1e-12)

    def test_the_nearer_and_the_larger_count_for_more(self):
        points = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.8, 0.0, 0.0]])
        move = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        even = np.ones(3)
        at = np.array([0])
        self.assertGreater(float(fold.mean_move(points, move, even, 1.0, at)[0, 0]), 0)
        self.assertLess(float(fold.mean_move(points, move, np.array([1.0, 1.0, 50.0]), 1.0, at)[0, 0]), 0)

    def test_several_moves_side_by_side_are_each_meant_alone(self):
        rng = np.random.default_rng(11)
        first, other = rng.normal(size=(len(self.points), 3)), rng.normal(size=(len(self.points), 3))
        some = self.all[::7]
        together = fold.mean_move(self.points, np.hstack([first, other]), self.weight, 0.4, some)
        np.testing.assert_allclose(together[:, :3], fold.mean_move(self.points, first, self.weight, 0.4, some))
        np.testing.assert_allclose(together[:, 3:], fold.mean_move(self.points, other, self.weight, 0.4, some))

    def test_a_reach_for_each_point_is_the_reach_of_the_mean_taken_there(self):
        move = np.random.default_rng(13).normal(size=(len(self.points), 3))
        left = self.points[:, 0] < 0
        each = np.where(left, 0.2, 0.6)
        mixed = fold.mean_move(self.points, move, self.weight, each, self.all)
        np.testing.assert_allclose(mixed[left], fold.mean_move(self.points, move, self.weight, 0.2, self.all)[left])
        np.testing.assert_allclose(mixed[~left], fold.mean_move(self.points, move, self.weight, 0.6, self.all)[~left])
        np.testing.assert_allclose(
            fold.mean_move(self.points, move, self.weight, np.full(len(self.points), 0.4), self.all), fold.mean_move(self.points, move, self.weight, 0.4, self.all)
        )

    def test_a_reach_must_have_some_length(self):
        with self.assertRaises(ValueError):
            fold.mean_move(self.points, np.zeros_like(self.points), self.weight, 0.0, self.all)
        each = np.full(len(self.points), 0.3)
        each[5] = 0.0
        with self.assertRaises(ValueError):
            fold.mean_move(self.points, np.zeros_like(self.points), self.weight, each, self.all)


@unittest.skipUnless(HAVE, NEEDS)
class PartedTest(unittest.TestCase):
    """Two sheets a tenth of a metre apart. The upper one is taken down through the lower."""

    def setUp(self):
        self.across = 21
        (self.low, low_faces), (self.high, high_faces) = sheet(0.0, self.across), sheet(0.1, self.across)
        self.points, self.faces = two((self.low, low_faces), (self.high, high_faces))
        self.count = len(self.low)
        self.move = np.zeros_like(self.points)
        self.move[self.count :, 2] = -0.25
        self.weight = fold.area_of(self.points, self.faces)
        # The seeds are the middle of both sheets: where a refit's crossing was found.
        middle = np.linalg.norm(self.points[:, :2], axis=1) < 0.15
        self.seeds = middle
        self.far = fold.nearest(self.points, self.points[self.seeds])

    def parted(self, reach=0.25):
        return fold.parted(self.points, self.move, self.weight, self.seeds, reach, 0.3, 0.6)

    def test_the_longer_the_reach_the_nearer_the_sheets_stay_to_how_they_lay(self):
        gaps = []
        for reach in (0.15, 0.25, 0.5, 1.0):
            change, share = self.parted(reach)
            after = self.points + self.move + change
            whole = (share[: self.count] >= 1) & (share[self.count :] >= 1)
            gaps.append(float((after[self.count :, 2] - after[: self.count, 2])[whole].min()))
        # With a reach no longer than the sheets are apart times the move, they still cross.
        self.assertLess(gaps[0], 0)
        self.assertEqual(gaps, sorted(gaps))
        self.assertGreater(gaps[-1], 0.07)

    def test_moved_the_upper_sheet_is_under_the_lower(self):
        after = self.points + self.move
        self.assertTrue((after[self.count :, 2] < after[: self.count, 2]).all())

    def test_parted_the_upper_sheet_is_above_the_lower_wherever_all_of_the_mean_is_taken(self):
        change, share = self.parted()
        after = self.points + self.move + change
        whole = (share[: self.count] >= 1) & (share[self.count :] >= 1)
        self.assertGreater(int(whole.sum()), 20)
        # Each sheet's mean leans to its own move, so they come nearer than they lay. They do not meet.
        gap = after[self.count :, 2] - after[: self.count, 2]
        self.assertGreater(float(gap[whole].min()), 0.02)
        self.assertLess(float(gap[whole].max()), 0.1)
        # Both went down, by something between nothing and the upper sheet's whole move.
        went = (self.move + change)[:, 2]
        for sheet_ in (went[: self.count][whole], went[self.count :][whole]):
            self.assertTrue(((sheet_ < -0.05) & (sheet_ > -0.2)).all())

    def test_beyond_the_fade_nothing_is_changed(self):
        change, share = self.parted()
        beyond = self.far >= 0.6
        self.assertGreater(int(beyond.sum()), 20)
        self.assertEqual(float(np.abs(change[beyond]).max()), 0.0)
        self.assertEqual(float(share[beyond].max()), 0.0)

    def test_the_share_falls_from_all_to_none_between_the_two_lengths(self):
        _, share = self.parted()
        self.assertTrue((share[self.far <= 0.3] == 1).all())
        between = (self.far > 0.31) & (self.far < 0.59)
        self.assertTrue(((share[between] > 0) & (share[between] < 1)).all())
        order = np.argsort(self.far[between])
        self.assertTrue((np.diff(share[between][order]) <= 1e-12).all())

    def test_a_move_that_is_the_same_everywhere_is_not_changed(self):
        level = np.tile([0.1, -0.2, 0.3], (len(self.points), 1))
        change, _ = fold.parted(self.points, level, self.weight, self.seeds, 0.25, 0.3, 0.6)
        self.assertLess(float(np.abs(change).max()), 1e-12)

    def test_with_no_seed_nothing_is_changed(self):
        change, share = fold.parted(self.points, self.move, self.weight, np.zeros(len(self.points), dtype=bool), 0.25, 0.3, 0.6)
        self.assertFalse(change.any())
        self.assertFalse(share.any())

    def test_several_moves_are_parted_alike(self):
        other = np.random.default_rng(5).normal(size=self.move.shape)
        together, _ = fold.parted(self.points, np.hstack([self.move, other]), self.weight, self.seeds, 0.25, 0.3, 0.6)
        np.testing.assert_allclose(together[:, :3], self.parted()[0])
        np.testing.assert_allclose(together[:, 3:], fold.parted(self.points, other, self.weight, self.seeds, 0.25, 0.3, 0.6)[0])

    def test_a_reach_for_each_point_parts_each_part_of_the_skin_by_its_own(self):
        left = self.points[:, 0] < 0
        each = np.where(left, 0.25, 0.5)
        mixed, _ = fold.parted(self.points, self.move, self.weight, self.seeds, each, 0.3, 0.6)
        short, long_ = self.parted(0.25)[0], self.parted(0.5)[0]
        np.testing.assert_allclose(mixed[left], short[left])
        np.testing.assert_allclose(mixed[~left], long_[~left])

    def test_the_share_must_fall_over_some_length(self):
        for full, fade in ((0.3, 0.3), (0.4, 0.3), (-0.1, 0.3)):
            with self.assertRaises(ValueError):
                fold.parted(self.points, self.move, self.weight, self.seeds, 0.25, full, fade)


@unittest.skipUnless(HAVE, NEEDS)
class KeepsTest(unittest.TestCase):
    """A thin ring beside a wall. The ring is taken towards the wall and made half as wide."""

    def setUp(self):
        turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        self.ring = np.column_stack([0.05 * np.cos(turn), np.zeros_like(turn), 0.05 * np.sin(turn)])
        wall, _ = sheet(0.0, 15, 1.0)
        self.wall = wall[:, [0, 2, 1]] + [0.0, 0.0, 0.0]
        self.wall[:, 0] += 0.3
        self.points = np.vstack([self.ring, self.wall])
        self.of_ring = np.arange(len(self.points)) < len(self.ring)
        self.move = np.zeros_like(self.points)
        self.move[self.of_ring] = -0.5 * self.ring + [0.2, 0.0, 0.0]
        self.weight = np.ones(len(self.points))

    def width(self, change):
        after = (self.points + self.move + change)[self.of_ring]
        return float(np.ptp(after[:, 0]))

    def test_the_mean_of_the_moves_all_round_a_thin_limb_is_where_it_went_and_not_how_it_was_narrowed(self):
        change, _ = fold.parted(self.points, self.move, self.weight, self.of_ring, 0.5, 0.2, 0.4)
        self.assertAlmostEqual(self.width(np.zeros_like(self.move)), 0.05, places=6)
        self.assertGreater(self.width(change), 0.09)

    def test_skin_that_keeps_its_shape_is_carried_and_stays_as_narrow(self):
        change, share = fold.parted(self.points, self.move, self.weight, self.of_ring, 0.5, 0.2, 0.4, keeps=self.of_ring.astype(float))
        # The space between the ring and the wall is pressed together a little, and the ring with it.
        self.assertAlmostEqual(self.width(change), 0.05, delta=0.01)
        # It is carried: the ring no longer goes all of its own way, and the wall goes with it.
        went = (self.move + change)[:, 0]
        self.assertLess(float(went[self.of_ring].mean()), 0.2)
        self.assertGreater(float(went[self.of_ring].mean()), 0.0)
        self.assertGreater(float(went[~self.of_ring][share[~self.of_ring] >= 1].mean()), 0.0)

    def test_keeping_nothing_is_keeping_none(self):
        plain, _ = fold.parted(self.points, self.move, self.weight, self.of_ring, 0.5, 0.2, 0.4)
        none, _ = fold.parted(self.points, self.move, self.weight, self.of_ring, 0.5, 0.2, 0.4, keeps=np.zeros(len(self.points)))
        np.testing.assert_allclose(none, plain)


@unittest.skipUnless(HAVE, NEEDS)
class CutTest(unittest.TestCase):
    def box(self):
        points = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
        sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return points, np.array([cut for a, b, c, d in sides for cut in ((a, b, c), (a, c, d))], dtype=np.int64)

    def test_a_plane_meets_a_box_all_the_way_round_it(self):
        points, faces = self.box()
        lengths, of = fold.cut(points, faces, 0.3, axis=1)
        self.assertEqual(len(lengths), 8)
        self.assertAlmostEqual(float(np.linalg.norm(lengths[:, 0] - lengths[:, 1], axis=1).sum()), 4.0)
        np.testing.assert_allclose(lengths[:, :, 1], 0.3)
        # Only the four sides the plane passes through are met: not the two it lies along.
        self.assertTrue(all(np.ptp(points[faces[at], 1]) > 0 for at in of))

    def test_a_plane_that_misses_or_only_touches_meets_nothing(self):
        points, faces = self.box()
        for value in (-0.5, 0.0, 1.0, 1.5):
            lengths, of = fold.cut(points, faces, value, axis=2)
            self.assertEqual(lengths.shape, (0, 2, 3))
            self.assertEqual(len(of), 0)

    def test_each_length_names_its_triangle(self):
        points, faces = self.box()
        lengths, of = fold.cut(points, faces, 0.5, axis=0)
        for (a, b), at in zip(lengths, of, strict=True):
            corners = points[faces[at]]
            for end in (a, b):
                self.assertTrue((end >= corners.min(axis=0) - 1e-12).all() and (end <= corners.max(axis=0) + 1e-12).all())


@unittest.skipUnless(HAVE, NEEDS)
class SectionsTest(unittest.TestCase):
    def picture(self, **more):
        lines = [(0.0, 0.0, 0.5, 0.5, "trunk"), (0.5, 0.5, 1.0, 0.2, "thigh"), (0.2, 0.9, 0.8, 0.9, "")]
        how = {"panels": [("Before", lines), ("After", lines[:2])], "window": (0.0, 1.0, 0.0, 1.0), "parts": [("trunk", "Trunk"), ("thigh", "Thigh")]}
        how.update(more)
        return drawing.sections("A cut", "Seen from the front.", how["panels"], how["window"], how["parts"])

    def test_it_is_a_picture_a_browser_can_read(self):
        drawn = self.picture()
        root = ElementTree.fromstring(drawn)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertEqual(drawn, self.picture())
        self.assertNotIn("nan", drawn)

    def test_every_panel_is_named_and_drawn_at_one_scale(self):
        drawn = self.picture()
        for name in ("Before", "After"):
            self.assertIn(f">{name}</text>", drawn)
        widths = {line.split('width="')[1].split('"')[0] for line in drawn.splitlines() if line.startswith("<clipPath")}
        self.assertEqual(len(widths), 1)
        self.assertIn("20 cm", drawn)

    def test_a_named_part_has_its_colour_and_other_skin_is_grey(self):
        drawn = self.picture()
        self.assertEqual(drawn.count(f'stroke="{drawing.COLOURS[0]}" stroke-width="2" stroke-linecap="round" clip-path'), 2)
        self.assertEqual(drawn.count(f'stroke="{drawing.COLOURS[1]}" stroke-width="2" stroke-linecap="round" clip-path'), 2)
        self.assertEqual(drawn.count(f'stroke="{drawing.OTHER}" stroke-width="2" stroke-linecap="round" clip-path'), 1)
        self.assertIn(">Other skin</text>", drawn)
        self.assertNotIn(">Other skin</text>", self.picture(panels=[("After", [(0.0, 0.0, 0.5, 0.5, "trunk")])]))

    def test_text_is_never_in_a_part_s_colour(self):
        for line in self.picture().splitlines():
            if line.startswith("<text"):
                self.assertFalse(any(f'fill="{colour}"' in line for colour in drawing.COLOURS), line)

    def test_it_refuses_what_it_cannot_draw(self):
        with self.assertRaises(ValueError):
            self.picture(window=(1.0, 1.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            self.picture(panels=[])
        with self.assertRaises(ValueError):
            self.picture(parts=[(str(at), str(at)) for at in range(len(drawing.COLOURS) + 1)])

    def test_the_motion_chart_is_told_three_animals_each_with_a_colour_of_its_own(self):
        series = drawing.IN_MOTION["series"]
        self.assertEqual([key for key, *_ in series], ["original", "seat", "folds"])
        self.assertEqual(len({colour for *_, colour in series}), 3)
        # An animal keeps the colour it has in the motion check's chart.
        theirs = {key: colour for key, *_, colour in chart.SERIES}
        for key, *_, colour in series:
            if key in theirs:
                self.assertEqual(colour, theirs[key], key)


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v6" / "refit.json").read_text(encoding="utf-8"))
        cls.fifth = json.loads((REVIEWS / "refit-v5" / "refit.json").read_text(encoding="utf-8"))
        cls.motion = json.loads((REVIEWS / "refit-motion-v1" / "motion.json").read_text(encoding="utf-8"))
        cls.rest, cls.moving, cls.frames = cls.told["at_rest"], cls.told["in_motion"], cls.told["by_frame"]

    def test_they_are_built_on_the_studies_as_they_stand(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v6")
        self.assertEqual(source["built_on"], "refit-v5")
        for what, digest in (("numbers_of_that", "numbers_sha256"), ("estimates_from", "estimates_sha256"), ("motion_check", "motion_check_sha256")):
            self.assertEqual(hashlib.sha256((ROOT / source[what]).read_bytes()).hexdigest(), source[digest], what)
        self.assertEqual(source["model_sha256"], self.fifth["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.fifth["metres_for_one_file_unit"])
        self.assertEqual(self.told["fitted_to"], self.fifth["fitted_to"])

    def test_the_settings_are_the_ones_the_page_gives(self):
        settings = self.told["settings"]
        self.assertEqual(settings["reaches_tried_m"], [0.15, 0.2, 0.25, 0.3, 0.4])
        self.assertEqual([settings[name] for name in ("full_m", "fade_m")], [0.1, 0.3])
        self.assertEqual(settings["keeps_its_shape"], [])
        self.assertEqual(settings["lead"], 1.0)
        self.assertEqual(settings["one_frame_in"], 1)
        self.assertEqual(settings["epsilon_m2"], self.motion["settings"]["epsilon_m2"])
        self.assertEqual(settings["step_m"], self.motion["settings"]["step_m"])
        self.assertEqual(self.told["skin"], self.motion["skin"])

    def test_every_seed_and_every_pair_is_of_one_fold(self):
        folds, seeds = self.told["folds"], self.told["seeds"]
        self.assertEqual(sum(one["seeds"] for one in folds), seeds["places"])
        self.assertEqual(sum(one["pairs"] for one in folds), seeds["of_them_not_the_firsts"])
        tried = [f"{reach:.2f}" for reach in self.told["settings"]["reaches_tried_m"]]
        for one in folds:
            self.assertLessEqual(one["between_two_parts"], one["pairs"])
            # A fold takes the first reach tried that leaves nothing, and no longer one is tried.
            left = one["left_between_two_parts"]
            self.assertEqual(list(left), tried[: len(left)])
            self.assertEqual(f"{one['reach_m']:.2f}", list(left)[-1])
            self.assertEqual(left[list(left)[-1]], 0)
            self.assertTrue(all(many > 0 for many in list(left.values())[:-1]))

    def test_the_fifth_refits_skin_measures_as_that_refit_and_the_motion_check_saved_it(self):
        mine, theirs = self.rest["fifth"], self.motion["at_rest"]["seat"]
        self.assertEqual(mine["crossing"]["pairs"], theirs["crossing"]["pairs"])
        self.assertEqual(mine["crossing"]["kinds"], theirs["crossing"]["kinds"])
        self.assertEqual(mine["twice_m3"], theirs["twice_m3"])
        self.assertEqual(self.rest["original"]["crossing"]["pairs"], self.motion["at_rest"]["original"]["crossing"]["pairs"])
        self.assertEqual(self.rest["first"]["crossing"]["pairs"], self.motion["at_rest_only"]["lengths"]["crossing"]["pairs"])
        self.assertEqual(self.told["held_m3"]["fifth"], self.fifth["for_each_estimate"][self.told["fitted_to"]]["holds_m3"])
        self.assertEqual(self.told["amount_of_the_fifth"], self.fifth["amount"])
        self.assertEqual(self.told["points_stood_on"], self.fifth["points_stood_on"])
        for name in CLIPS:
            for key in ("original", "seat"):
                for what in ("pairs", "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.motion["by_frame"][name][key][what], (name, key, what))
            self.assertEqual(self.frames[name]["seat"]["not_in_original"], self.motion["by_frame"][name]["seat"]["not_in_original"])

    def test_every_frame_of_every_clip_was_measured(self):
        for name, count in CLIPS.items():
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            for key in ("original", "seat", "folds"):
                self.assertEqual(len(self.frames[name][key]["pairs"]), count)
                self.assertEqual(len(self.frames[name][key]["twice_m3"]), count)

    def test_what_is_said_of_a_clip_is_what_its_frames_say(self):
        for name in CLIPS:
            for key in ("seat", "folds"):
                pairs, said = self.frames[name][key]["pairs"], self.moving[name][key]["crossing"]["pairs"]
                self.assertEqual((said["least"], said["most"]), (min(pairs), max(pairs)))
                self.assertAlmostEqual(said["mean"], sum(pairs) / len(pairs), delta=1e-3 * max(said["mean"], 1))
                self.assertEqual(said["at_most"], pairs.index(max(pairs)))
                twice = self.frames[name][key]["twice_m3"]
                self.assertEqual(self.moving[name][key]["twice_m3"]["most"], max(twice))

    def test_the_seeds_are_the_pairs_the_first_refit_has_not(self):
        seeds = self.told["seeds"]
        self.assertEqual(seeds["pairs_in_the_fifth"], self.rest["fifth"]["crossing"]["pairs"])
        self.assertEqual(seeds["of_them_not_the_firsts"], self.rest["fifth"]["crossing"]["not_in_first"])
        self.assertEqual(sum(seeds["by_part"].values()), seeds["of_them_not_the_firsts"])
        self.assertLess(seeds["places"], self.told["parted"]["places_wholly"])
        self.assertLess(self.told["parted"]["places_wholly"], self.told["parted"]["places"])
        self.assertLess(self.told["parted"]["places"], self.told["skin"]["places"])

    def test_the_chart_is_drawn_from_these_numbers(self):
        drawn = (REVIEWS / "refit-v6" / "folds.svg").read_text(encoding="utf-8")
        self.assertEqual(chart.figure(self.told, **drawing.IN_MOTION), drawn)

    def test_the_feet_are_where_the_fifth_refit_has_them(self):
        for name in CLIPS:
            self.assertLess(max(self.told["ground"][name].values()), 1e-3, name)


@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v6" / "refit.json").read_text(encoding="utf-8"))
        cls.rest, cls.moving, cls.frames = cls.told["at_rest"], cls.told["in_motion"], cls.told["by_frame"]

    def test_at_rest_the_skin_crosses_itself_less_than_the_artists_does(self):
        pairs = {key: one["crossing"]["pairs"] for key, one in self.rest.items()}
        self.assertEqual([pairs[key] for key in ("original", "first", "fifth", "after")], [45, 48, 283, 32])
        self.assertEqual(self.rest["fifth"]["crossing"]["not_in_first"], 270)
        self.assertEqual(self.rest["after"]["crossing"]["not_in_first"], 6)
        self.assertLess(pairs["after"], pairs["original"])

    def test_no_thigh_is_in_the_belly_and_no_arm_in_the_chest(self):
        before, after = self.rest["fifth"]["crossing"]["kinds"], self.rest["after"]["crossing"]["kinds"]
        self.assertEqual((before[THIGHS], before[ARMS]), (90, 86))
        self.assertNotIn(THIGHS, after)
        self.assertNotIn(ARMS, after)
        self.assertFalse(any("×" in kind for kind in after), after)

    def test_it_was_the_left_thigh_alone(self):
        sided = self.rest["fifth"]["crossing"]["sided"]
        self.assertEqual(sided["thigh L × trunk"], 90)
        self.assertNotIn("thigh R × trunk", sided)
        self.assertEqual((sided["neck × upper arm L"], sided["neck × upper arm R"]), (51, 35))

    def test_the_space_held_twice_is_all_but_gone(self):
        self.assertAlmostEqual(self.rest["fifth"]["twice_m3"], 0.00368, delta=1e-5)
        self.assertLess(self.rest["after"]["twice_m3"], 5e-5)

    def test_three_folds_have_one_sheet_through_another_and_each_takes_its_own_reach(self):
        folds = {one["named_for"]: one for one in self.told["folds"] if one["between_two_parts"]}
        self.assertEqual(len(self.told["folds"]), 7)
        self.assertEqual({name: (one["between_two_parts"], one["reach_m"]) for name, one in folds.items()}, {"thigh L × trunk": (90, 0.25), "neck × upper arm R": (36, 0.2), "neck × upper arm L": (51, 0.15)})
        self.assertEqual(folds["thigh L × trunk"]["left_between_two_parts"], {"0.15": 61, "0.20": 18, "0.25": 0})
        self.assertEqual(folds["neck × upper arm R"]["left_between_two_parts"], {"0.15": 10, "0.20": 0})
        # The other four are creases of one part, and take the shortest.
        self.assertEqual([one["reach_m"] for one in self.told["folds"] if not one["between_two_parts"]], [0.15] * 4)
        self.assertEqual(sum(one["pairs"] for one in self.told["folds"] if not one["between_two_parts"]), 15)

    def test_every_key_is_fitted_again_to_what_the_fifth_refit_fitted_it_to(self):
        held, missed, amount = self.told["held_m3"], self.told["missed_by"], self.told["amount"]
        for name, wanted in held["estimated"].items():
            self.assertLess(missed[name], 1e-5, name)
            self.assertAlmostEqual(held["after"][name] / wanted, 1.0, delta=1e-5, msg=name)
            self.assertTrue(0.0 < amount[name] < 1.0, name)
        # Parted, an upper arm holds a quarter more, and its keys take it a tenth of the way farther in.
        self.assertAlmostEqual(held["parted_at_the_fifths_values"]["Humeral"] / held["estimated"]["Humeral"], 1.26, delta=0.01)
        self.assertAlmostEqual(amount["Humeral"] - self.told["amount_of_the_fifth"]["Humeral"], 0.10, delta=0.01)
        # Nothing else moves far: no other value by more than two hundredths.
        for name, value in amount.items():
            if name != "Humeral":
                self.assertLess(abs(value - self.told["amount_of_the_fifth"][name]), 0.02, name)

    def test_parted_the_skin_holds_a_quarter_of_a_percent_less_until_it_is_fitted_again(self):
        held = self.told["held_m3"]
        self.assertAlmostEqual(1 - held["parted_at_the_fifths_values"]["Trunk"] / held["fifth"]["Trunk"], 0.0025, delta=2e-4)
        self.assertAlmostEqual(held["after"]["Trunk"], held["estimated"]["Trunk"], delta=1e-3)

    def test_the_bones_are_covered_as_they_were(self):
        before, after = self.rest["fifth"]["bones"], self.rest["after"]["bones"]
        for region, one in after.items():
            self.assertLessEqual(one["farthest_outside_m"], before[region]["farthest_outside_m"] + 2e-3, region)
            self.assertLessEqual(one["outside_share"], before[region]["outside_share"] + 0.01, region)

    def test_no_one_reach_both_parts_the_skin_and_leaves_an_upper_arm_at_its_estimate(self):
        trials, settings = self.told["trials"], self.told["settings"]
        fitted, estimate = trials["as fitted"], self.told["held_m3"]["estimated"]["Humeral"]
        self.assertEqual(len(trials), 12)
        self.assertEqual(fitted["reach_m"], [one["reach_m"] for one in self.told["folds"]])
        for name in ("full_m", "fade_m", "keeps_its_shape", "lead"):
            self.assertEqual(fitted[name], settings[name], name)
        # Worked out and not drawn by the rig, the same skin crosses itself in a pair or two more or fewer.
        self.assertLessEqual(abs(fitted["pairs"] - self.rest["after"]["crossing"]["pairs"]), 4)
        self.assertAlmostEqual(fitted["upper_arm_m3"], self.told["held_m3"]["after"]["Humeral"], delta=1e-6)
        self.assertEqual((fitted["upper_arm_with_chest"], fitted["thigh_with_trunk"]), (0, 0))
        self.assertLess(fitted["amount_of_the_upper_arms"], 1.0)
        for reach in settings["reaches_tried_m"]:
            one = trials[f"every fold at {reach:.2f} m"]
            self.assertEqual(one["reach_m"], reach)
            if reach < 0.25:
                # Short of the hips' reach the left thigh is still in the belly.
                self.assertAlmostEqual(one["upper_arm_m3"] / estimate, 1.0, delta=1e-3, msg=reach)
                self.assertGreater(one["thigh_with_trunk"], 10, reach)
            else:
                # At it and beyond, an upper arm is too wide for its keys to bring back.
                self.assertEqual(one["amount_of_the_upper_arms"], 1.0, reach)
                self.assertGreater(one["upper_arm_m3"] / estimate, 1.09, reach)
                self.assertLess(one["thigh_with_trunk"], 5, reach)
            self.assertGreaterEqual(one["pairs"], fitted["pairs"], reach)

    def test_the_two_lengths_the_mean_fades_over_hardly_matter(self):
        trials = self.told["trials"]
        fitted, estimate = trials["as fitted"], self.told["held_m3"]["estimated"]["Humeral"]
        for label in ("all of the mean within 0.05 m", "none of the mean beyond 0.20 m", "none of the mean beyond 0.40 m", "none of the mean beyond 0.60 m"):
            one = trials[label]
            self.assertLessEqual(abs(one["pairs"] - fitted["pairs"]), 4, label)
            self.assertEqual((one["upper_arm_with_chest"], one["thigh_with_trunk"]), (0, 0), label)
            self.assertAlmostEqual(one["upper_arm_m3"] / estimate, 1.0, delta=1e-3, msg=label)
            self.assertAlmostEqual(one["farthest_m"], fitted["farthest_m"], delta=2e-3, msg=label)

    def test_arms_that_keep_their_shape_stay_in_the_chest(self):
        trials = self.told["trials"]
        for label in ("arms keep their shape", "arms keep their shape and count 8 times"):
            one = trials[label]
            self.assertGreater(one["upper_arm_with_chest"], 30, label)
            self.assertEqual(one["thigh_with_trunk"], 0, label)
            self.assertGreater(one["pairs"], 2 * trials["as fitted"]["pairs"], label)
        # Counting the arms' skin for more brings the chest to the arms: fewer pairs, and nearly twice as far a move.
        self.assertLess(trials["arms keep their shape and count 8 times"]["pairs"], trials["arms keep their shape"]["pairs"])
        self.assertGreater(trials["arms keep their shape and count 8 times"]["farthest_m"], 1.7 * trials["as fitted"]["farthest_m"])

    def test_few_points_move_and_none_far(self):
        moved = self.told["moved"]
        self.assertLess(moved["by_parting"]["points_moved_over_1cm"] / moved["points"], 0.04)
        self.assertLess(moved["by_parting"]["farthest_m"], 0.09)
        self.assertLess(self.told["parted"]["places"] / self.told["skin"]["places"], 0.13)
        self.assertEqual(self.told["steps"]["parting"]["over_10cm"], 0)

    def test_in_motion_it_crosses_itself_less_in_every_clip(self):
        for name in CLIPS:
            before, after = self.moving[name]["seat"]["crossing"], self.moving[name]["folds"]["crossing"]
            self.assertLess(after["pairs"]["mean"], 0.55 * before["pairs"]["mean"], name)
            self.assertLess(after["not_in_original"]["mean"], 0.45 * before["not_in_original"]["mean"], name)
            self.assertLess(after["pairs"]["most"], before["pairs"]["most"], name)

    def test_idle_and_walk_come_down_to_the_artists_own(self):
        for name in ("01_Idle", "02_Walk"):
            mine = sum(self.frames[name]["folds"]["pairs"]) / CLIPS[name]
            artists = sum(self.frames[name]["original"]["pairs"]) / CLIPS[name]
            self.assertLess(mine, artists + 5, name)

    def test_the_attack_still_takes_a_thigh_into_the_belly(self):
        before, after = self.moving["04_Attack"]["seat"], self.moving["04_Attack"]["folds"]
        self.assertGreater(after["crossing"]["kinds_most"][THIGHS], 100)
        self.assertGreater(after["twice_m3"]["most"], 0.8 * before["twice_m3"]["most"])
        self.assertNotIn(THIGHS, self.rest["after"]["crossing"]["kinds"])


if __name__ == "__main__":
    unittest.main()
