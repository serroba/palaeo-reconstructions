"""Whether the bones of one leg clear the bones of the other, on made-up boxes and a made-up walk.

A box has corners all over its faces, so how many of them lie inside
another box, how far apart two boxes are and how far apart they are
sideways are all known beforehand. No deposit is read.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_clear
import crossing_maths
from bones import clear, fit
from bones.made_up import block

# A square of the side view that no corner of the boxes below lies on the edge of.
CELL = 0.03
# Where the boxes start, off any edge of a square.
OFF = 0.013


def shape(low: tuple[float, float, float], high: tuple[float, float, float], parts: int = 4) -> clear.Shape:
    return clear.joined([block(low, high, parts)])


def meeting(right: clear.Shape, left: clear.Shape) -> clear.Met:
    return clear.met(right, left, clear.seen(right.fine, CELL), clear.seen(left.fine, CELL), cKDTree(right.corners))


Box = tuple[tuple[float, float, float], tuple[float, float, float]]


def curve(one: Box, other: Box) -> float:
    """How long the line is along which the surfaces of two boxes cut each other, where no face of one lies in the plane of a face of the other.

    What the two boxes share is a box. Each of its faces is a piece of a
    face of one of the two, and the line runs along each of its twelve
    edges where the two faces that meet there are not of the same box.
    """
    (low_one, high_one), (low_other, high_other) = (np.array(one[0]), np.array(one[1])), (np.array(other[0]), np.array(other[1]))
    low, high = np.maximum(low_one, low_other), np.minimum(high_one, high_other)
    if (high <= low).any():
        return 0.0
    mine_low, mine_high = low_one > low_other, high_one < high_other
    total = 0.0
    for along in range(3):
        first, second = (axis for axis in range(3) if axis != along)
        total += sum(high[along] - low[along] for a in (mine_low[first], mine_high[first]) for b in (mine_low[second], mine_high[second]) if a != b)
    return float(total)


# Two boxes whose corners line up, the right one wholly to the right of the left one, 0.05 m off.
APART_RIGHT: Box = ((OFF, OFF, 0.10), (OFF + 0.4, OFF + 0.4, 0.50))
APART_LEFT: Box = ((OFF, OFF, -0.35), (OFF + 0.4, OFF + 0.4, 0.05))
# Two boxes that overlap: the left one reaches 0.15 m past the right one's left face and stands half a step off it the other two ways.
IN_RIGHT: Box = ((OFF, OFF, 0.0), (OFF + 0.4, OFF + 0.4, 0.4))
IN_LEFT: Box = ((OFF + 0.05, OFF + 0.05, -0.25), (OFF + 0.45, OFF + 0.45, 0.15))


class SurfaceTest(unittest.TestCase):
    def test_the_made_up_box_is_closed_faces_out_and_holds_what_its_sides_say(self) -> None:
        corners, faces = block((0.0, 0.0, 0.0), (0.4, 0.2, 0.1), 4)
        self.assertEqual((len(corners), len(faces), fit.closed(faces)), (98, 192, 0))
        self.assertAlmostEqual(clear.volume(corners, faces), 0.4 * 0.2 * 0.1, places=12)
        self.assertAlmostEqual(clear.volume(corners, faces[:, ::-1]), -0.4 * 0.2 * 0.1, places=12)
        triangles = corners[faces]
        out = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.assertTrue((np.einsum("ij,ij->i", out, triangles.mean(axis=1) - corners.mean(axis=0)) > 0).all())

    def test_finer_lays_points_over_each_triangle_no_farther_apart_than_asked(self) -> None:
        corners = np.array([[0.0, 0.0, 0.0], [0.23, 0.0, 0.0], [0.0, 0.11, 0.0], [0.0, 0.0, 0.031]])
        faces = np.array([[0, 1, 2], [0, 3, 2]])
        fine = clear.finer(corners, faces, 0.04)
        # The first triangle's longest side is 0.255 m, seven steps of no more than 0.04 m, and the second's 0.114 m, three.
        self.assertEqual(len(fine), 8 * 9 // 2 + 4 * 5 // 2)
        flat, upright = fine[np.abs(fine[:, 2]) < 1e-15], fine[np.abs(fine[:, 0]) < 1e-15]
        self.assertEqual(len(flat), 36 + 4)
        self.assertEqual(len(upright), 10 + 8)
        self.assertTrue(bool(np.all((flat[:, 0] >= 0.0) & (flat[:, 1] >= 0.0) & (flat[:, 0] / 0.23 + flat[:, 1] / 0.11 <= 1.0 + 1e-12))))
        for corner in corners:
            self.assertLess(float(np.linalg.norm(fine - corner, axis=1).min()), 1e-15)
        # No point of the first triangle is farther than a step from another of it.
        mine = fine[:36]
        apart = np.linalg.norm(mine[:, None] - mine[None], axis=2) + np.eye(36)
        self.assertLess(float(apart.min(axis=1).max()), 0.04)
        self.assertGreater(float(apart.min(axis=1).max()), 0.11 / 7 - 1e-12)

    def test_finer_gives_a_small_triangle_its_corners_and_refuses_no_length(self) -> None:
        corners = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0]])
        faces = np.array([[0, 1, 2]])
        np.testing.assert_allclose(np.sort(clear.finer(corners, faces, 0.05), axis=0), np.sort(corners, axis=0))
        self.assertEqual(len(clear.finer(corners, faces, 0.02)), 10)
        self.assertEqual(clear.finer(corners, faces[:0], 0.02).shape, (0, 3))
        # Left to itself it lays points no farther apart than half a square of the side view.
        self.assertEqual(len(clear.finer(corners, faces)), len(clear.finer(corners, faces, clear.CELL / 2)))
        self.assertEqual(len(clear.finer(corners, faces)), 6 * 7 // 2)
        for none in (0.0, -0.01):
            with self.assertRaisesRegex(ValueError, "some length apart"):
                clear.finer(corners, faces, none)

    def test_a_surface_is_seen_in_every_square_it_covers(self) -> None:
        box = shape((OFF, OFF, 0.0), (OFF + 0.4, OFF + 0.4, 0.3), parts=2)
        # Its corners alone are 0.2 m apart and fall in nine squares of 0.02 m. It covers 21 squares each way.
        self.assertEqual(len(clear.seen(box.corners).squares), 9)
        view = clear.seen(box.fine)
        self.assertEqual(len(view.squares), 21 * 21)
        np.testing.assert_allclose(view.least, 0.0, atol=1e-15)
        np.testing.assert_allclose(view.most, 0.3, atol=1e-15)

    def test_joined_makes_one_surface_of_several(self) -> None:
        one = block((0.0, 0.0, 0.0), (0.2, 0.2, 0.2), 2)
        other = block((1.0, 0.0, 0.0), (1.3, 0.1, 0.1), 2)
        whole = clear.joined([one, other])
        self.assertEqual((len(whole.corners), len(whole.faces)), (len(one[0]) + len(other[0]), len(one[1]) + len(other[1])))
        np.testing.assert_array_equal(whole.faces[: len(one[1])], one[1])
        np.testing.assert_array_equal(whole.faces[len(one[1]) :], other[1] + len(one[0]))
        np.testing.assert_allclose(whole.corners[len(one[0]) :], other[0])
        self.assertAlmostEqual(clear.volume(whole.corners, whole.faces), 0.2**3 + 0.3 * 0.1 * 0.1, places=12)
        np.testing.assert_allclose(whole.fine, clear.finer(whole.corners, whole.faces))

    def test_joined_refuses_nothing_and_what_is_not_corners_and_triangles(self) -> None:
        corners, faces = block((0.0, 0.0, 0.0), (0.2, 0.2, 0.2), 2)
        with self.assertRaisesRegex(ValueError, "one bone or more"):
            clear.joined([])
        for points, triangles in ((corners[:, :2], faces), (corners, faces[:, :2]), (corners.ravel(), faces)):
            with self.assertRaisesRegex(ValueError, "corners in space"):
                clear.joined([(points, triangles)])

    def test_a_mirror_image_lies_on_the_other_side_and_still_faces_out(self) -> None:
        right = shape((0.1, 0.2, 0.3), (0.5, 0.4, 0.6))
        left = clear.mirrored(right)
        np.testing.assert_allclose(left.corners, right.corners * [1.0, 1.0, -1.0])
        np.testing.assert_allclose(left.fine, right.fine * [1.0, 1.0, -1.0])
        self.assertAlmostEqual(clear.volume(left.corners, left.faces), 0.4 * 0.2 * 0.3, places=12)
        self.assertEqual(fit.inside(np.array([[0.3, 0.3, -0.45], [0.3, 0.3, 0.45]]), left.corners, left.faces).tolist(), [True, False])
        np.testing.assert_allclose(clear.mirrored(right, side=0).corners, right.corners * [-1.0, 1.0, 1.0])

    def test_a_surface_moved_by_a_matrix_keeps_its_triangles(self) -> None:
        still = shape((0.0, 0.0, 0.0), (0.4, 0.2, 0.1))
        world = np.eye(4)
        world[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        world[:3, 3] = [1.0, 2.0, 3.0]
        there = still.at(world)
        np.testing.assert_allclose(there.corners, still.corners @ world[:3, :3].T + [1.0, 2.0, 3.0])
        np.testing.assert_allclose(there.fine, still.fine @ world[:3, :3].T + [1.0, 2.0, 3.0])
        self.assertIs(there.faces, still.faces)

    def test_the_longest_side_of_a_box_cut_in_squares_runs_corner_to_corner_of_its_largest_square(self) -> None:
        self.assertAlmostEqual(clear.longest(shape((0.0, 0.0, 0.0), (0.4, 0.2, 0.1), 4)), float(np.hypot(0.1, 0.05)), places=12)


class SideViewTest(unittest.TestCase):
    def test_points_are_gathered_by_the_square_they_fall_in(self) -> None:
        points = np.array([[0.01, 0.01, 0.5], [0.02, 0.025, -0.2], [0.04, 0.01, 0.3], [-0.01, 0.01, 0.9], [0.01, 0.01, 0.1]])
        view = clear.seen(points, CELL)
        self.assertEqual(len(view.squares), 3)
        self.assertEqual(sorted(zip(view.least.tolist(), view.most.tolist(), strict=True)), [(-0.2, 0.5), (0.3, 0.3), (0.9, 0.9)])
        self.assertTrue((np.diff(view.squares) > 0).all())

    def test_which_way_is_sideways_can_be_chosen(self) -> None:
        points = np.array([[0.5, 0.01, 0.01], [-0.2, 0.02, 0.025]])
        view = clear.seen(points, CELL, side=0)
        self.assertEqual((view.least.tolist(), view.most.tolist()), ([-0.2], [0.5]))

    def test_no_points_are_seen_in_no_squares(self) -> None:
        view = clear.seen(np.empty((0, 3)), CELL)
        self.assertEqual((len(view.squares), len(view.least), len(view.most)), (0, 0, 0))
        self.assertIsNone(clear.beside(view, clear.seen(np.array([[0.01, 0.01, 0.0]]), CELL)))

    def test_a_square_has_a_size_and_the_points_a_reach(self) -> None:
        for cell in (0.0, -0.02):
            with self.assertRaisesRegex(ValueError, "has a size"):
                clear.seen(np.zeros((1, 3)), cell)
        with self.assertRaisesRegex(ValueError, "too far"):
            clear.seen(np.array([[CELL * clear.SPAN, 0.0, 0.0]]), CELL)
        self.assertEqual(len(clear.seen(np.array([[CELL * (clear.SPAN // 2 - 0.5), -CELL * (clear.SPAN // 2 - 1.5), 0.0]]), CELL).squares), 1)

    def test_two_squares_are_never_given_one_number(self) -> None:
        # One step forward and a whole span back up would be the same number if the two were not kept apart.
        points = np.array([[0.5 * CELL, 0.5 * CELL, 1.0], [1.5 * CELL, -0.5 * CELL, 2.0], [0.5 * CELL, 1.5 * CELL, 3.0], [-0.5 * CELL, 0.5 * CELL, 4.0]])
        self.assertEqual(len(clear.seen(points, CELL).squares), 4)

    def test_the_gap_is_the_least_over_the_squares_both_are_seen_in(self) -> None:
        right = clear.seen(np.array([[0.01, 0.01, 0.30], [0.01, 0.01, 0.50], [0.04, 0.01, 0.10], [0.07, 0.01, -5.0]]), CELL)
        left = clear.seen(np.array([[0.01, 0.01, -0.20], [0.01, 0.01, 0.05], [0.04, 0.01, 0.02], [0.10, 0.01, 9.0]]), CELL)
        gap = clear.beside(right, left)
        assert gap is not None
        self.assertAlmostEqual(gap, 0.08, places=12)
        back = clear.beside(left, right)
        assert back is not None
        self.assertAlmostEqual(back, -0.70, places=12)

    def test_bones_seen_in_no_square_together_have_no_gap(self) -> None:
        right = clear.seen(np.array([[0.01, 0.01, 0.3]]), CELL)
        left = clear.seen(np.array([[0.01, 0.04, 0.3], [0.04, 0.01, 0.3]]), CELL)
        self.assertIsNone(clear.beside(right, left))


class CrossedTest(unittest.TestCase):
    def test_boxes_apart_cross_nowhere_and_are_not_searched(self) -> None:
        with mock.patch.object(crossing_maths, "boxes_touching", wraps=crossing_maths.boxes_touching) as searched:
            self.assertEqual(clear.crossed(shape(*APART_RIGHT), shape(*APART_LEFT)), (0, 0.0))
        searched.assert_not_called()

    def test_boxes_that_overlap_cut_each_other_along_the_line_their_sides_say(self) -> None:
        right, left = shape(*IN_RIGHT), shape(*IN_LEFT)
        self.assertAlmostEqual(curve(IN_RIGHT, IN_LEFT), 2 * 0.15 + 4 * 0.35, places=12)
        pairs, length = clear.crossed(right, left)
        self.assertGreater(pairs, 16)
        self.assertAlmostEqual(length, curve(IN_RIGHT, IN_LEFT), places=9)
        back_pairs, back_length = clear.crossed(left, right)
        self.assertEqual(back_pairs, pairs)
        self.assertAlmostEqual(back_length, length, places=9)

    def test_a_small_box_sunk_in_the_side_of_a_large_one_cuts_it_round_its_own_girth(self) -> None:
        large: Box = ((OFF, OFF, 0.0), (OFF + 0.8, OFF + 0.8, 0.8))
        small: Box = ((OFF + 0.31, OFF + 0.31, -0.05), (OFF + 0.39, OFF + 0.39, 0.17))
        pairs, length = clear.crossed(shape(*large, parts=8), shape(*small, parts=2))
        self.assertGreater(pairs, 0)
        self.assertAlmostEqual(length, 4 * 0.08, places=9)
        self.assertAlmostEqual(curve(large, small), 4 * 0.08, places=12)

    def test_each_crossing_pair_is_told_with_its_length_and_the_first_surfaces_triangle(self) -> None:
        large = shape((OFF, OFF, 0.0), (OFF + 0.8, OFF + 0.8, 0.8), parts=8)
        small = shape((OFF + 0.31, OFF + 0.31, -0.05), (OFF + 0.39, OFF + 0.39, 0.17), parts=2)
        length, where = clear.cuts(large, small)
        self.assertEqual(where.shape, (len(length), 3, 3))
        self.assertEqual((len(length), float(length.sum())), clear.crossed(large, small))
        self.assertTrue(bool((length > 0).all()))
        # The large one is cut in the one face the small one is sunk in, and the small one in the lower half of its sides.
        np.testing.assert_allclose(where[:, :, 2], 0.0, atol=1e-15)
        back, there = clear.cuts(small, large)
        self.assertEqual(len(back), len(length))
        self.assertAlmostEqual(float(there[:, :, 2].min()), -0.05, places=12)
        self.assertAlmostEqual(float(there[:, :, 2].max()), 0.06, places=12)
        for one, other in ((shape(*APART_RIGHT), shape(*APART_LEFT)), (large, shape((OFF + 0.31, OFF + 0.31, 0.11), (OFF + 0.39, OFF + 0.39, 0.17)))):
            none, nowhere = clear.cuts(one, other)
            self.assertEqual((none.shape, nowhere.shape), ((0,), (0, 3, 3)))

    def test_two_triangles_that_share_less_than_the_floor_only_graze(self) -> None:
        flat = clear.Shape(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1, 2]]), np.empty((0, 3)))

        def blade(wide: float) -> clear.Shape:
            """A triangle standing through the flat one, as wide as asked at its foot and half that where it passes through."""
            return clear.Shape(np.array([[0.3, 0.25, -1.0], [0.3 + wide, 0.25, -1.0], [0.3 + wide / 2, 0.25, 1.0]]), np.array([[0, 1, 2]]), np.empty((0, 3)))

        thin, thick = blade(1e-6), blade(1e-5)
        self.assertEqual(clear.FLOOR, 1e-6)
        length, where = clear.touching(flat, thin)
        self.assertEqual((length.shape, where.shape), ((1,), (1, 3, 3)))
        self.assertAlmostEqual(float(length[0]), 5e-7, places=12)
        for one, other in ((flat, thin), (thin, flat)):
            self.assertEqual(clear.crossed(one, other), (0, 0.0))
            self.assertEqual(clear.crossed(one, other, 1e-7)[0], 1)
            self.assertEqual(clear.crossed(one, other, 0.0)[0], 1)
        pairs, cut = clear.crossed(flat, thick)
        self.assertEqual(pairs, 1)
        self.assertAlmostEqual(cut, 5e-6, places=12)
        with self.assertRaisesRegex(ValueError, "a floor is a length"):
            clear.cuts(flat, thin, -1e-9)
        for blade_, crossing, grazing in ((thin, 0, 1), (thick, 1, 0)):
            one = clear.met(flat, blade_, clear.seen(flat.corners), clear.seen(blade_.corners), cKDTree(flat.corners))
            self.assertEqual((one.crossing, one.grazing), (crossing, grazing))
            self.assertAlmostEqual(one.longest, 5e-7 if grazing else 5e-6, places=12)
            self.assertEqual(one.cut > 0.0, bool(crossing))

    def test_of_blades_that_cross_and_blades_that_graze_the_ones_that_cross_are_kept_with_their_own_places(self) -> None:
        flat = clear.Shape(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1, 2]]), np.empty((0, 3)))

        def blades(*asked: tuple[float, float]) -> clear.Shape:
            """Triangles standing through the flat one, each as wide as asked at its foot and half that where it passes through, and at the height asked."""
            corners = [corner for wide, high in asked for corner in ([0.3, high, -1.0], [0.3 + wide, high, -1.0], [0.3 + wide / 2, high, 1.0])]
            return clear.Shape(np.array(corners), np.arange(len(corners)).reshape(-1, 3), np.empty((0, 3)))

        # Two that cross, 4 mm and 6 mm, and one that grazes, which is the first, the second or the last of the three.
        for order in (((1e-6, 0.1), (8e-3, 0.2), (12e-3, 0.3)), ((8e-3, 0.2), (1e-6, 0.1), (12e-3, 0.3)), ((8e-3, 0.2), (12e-3, 0.3), (1e-6, 0.1))):
            with self.subTest(order=order):
                three = blades(*order)
                length, where = clear.cuts(three, flat)
                self.assertEqual((length.shape, where.shape), ((2,), (2, 3, 3)))
                # Each line kept is told with the triangle it is a line of: the 4 mm one at the height of 0.2 and the 6 mm one at 0.3.
                for long, there in zip(length.tolist(), where, strict=True):
                    self.assertAlmostEqual(float(there[0, 1]), 0.2 if long < 5e-3 else 0.3, places=12)
                self.assertAlmostEqual(float(length.sum()), 10e-3, places=9)
                one = clear.met(flat, three, clear.seen(flat.corners), clear.seen(three.corners), cKDTree(flat.corners))
                self.assertEqual((one.crossing, one.grazing), (2, 1))
                self.assertAlmostEqual(one.cut, 10e-3, places=9)
                # The longest line is the one of the 6 mm blade, and not the sum of the three.
                self.assertAlmostEqual(one.longest, 6e-3, places=9)

    def test_boxes_that_graze_where_their_edges_meet_are_counted_the_same_either_way_round(self) -> None:
        # The left box stands half a step off the right one, so edges of one meet diagonals of the other at a point, and such a pair shares what rounding leaves.
        right, left = shape(*IN_RIGHT), shape(*IN_LEFT)
        length, _ = clear.cuts(right, left)
        back, _ = clear.cuts(left, right)
        self.assertEqual(len(length), len(back))
        self.assertGreater(float(min(length.min(), back.min())), 0.01)
        every, _ = clear.touching(right, left)
        self.assertLess(float(every[every <= clear.FLOOR].max(initial=0.0)), 1e-12)
        self.assertEqual(int((every > clear.FLOOR).sum()), len(length))

    def test_a_box_wholly_inside_another_crosses_nothing(self) -> None:
        self.assertEqual(clear.crossed(shape((OFF, OFF, 0.0), (OFF + 0.8, OFF + 0.8, 0.8)), shape((OFF + 0.31, OFF + 0.31, 0.11), (OFF + 0.39, OFF + 0.39, 0.17))), (0, 0.0))

    def test_only_the_triangles_whose_boxes_touch_the_box_round_the_other_surface_are_searched(self) -> None:
        # A small box sunk in one face of a large one: few of the large one's triangles reach it, and they all lie in that face.
        large = shape((OFF, OFF, 0.0), (OFF + 0.8, OFF + 0.8, 0.8), parts=8)
        small = shape((OFF + 0.31, OFF + 0.31, -0.05), (OFF + 0.39, OFF + 0.39, 0.17), parts=2)

        def reaching(mine: clear.Shape, low: np.ndarray, high: np.ndarray) -> np.ndarray:
            triangles = mine.corners[mine.faces]
            kept: np.ndarray = triangles[np.all((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high), axis=1)]
            return kept

        mine = reaching(large, small.corners.min(axis=0), small.corners.max(axis=0))
        theirs = reaching(small, mine.min(axis=(0, 1)), mine.max(axis=(0, 1)))
        self.assertLess(len(mine), len(large.faces) // 20)
        self.assertGreater(len(mine), 0)
        # The small one's end inside the large one touches the box round the large one and not the box round those few.
        self.assertLess(len(theirs), len(reaching(small, large.corners.min(axis=0), large.corners.max(axis=0))))
        with mock.patch.object(crossing_maths, "boxes_touching", wraps=crossing_maths.boxes_touching) as searched:
            clear.crossed(large, small)
        self.assertEqual(len(searched.call_args.args[0]), len(mine) + len(theirs))

    def test_two_triangles_of_one_surface_are_never_a_pair(self) -> None:
        # Two boxes of one surface that pass through each other, and another surface whose box touches both and crosses neither.
        tangle = clear.joined([block(*IN_RIGHT), block(*IN_LEFT)])
        self.assertGreater(clear.crossed(shape(*IN_RIGHT), shape(*IN_LEFT))[0], 0)
        bystander = shape((OFF + 0.41, OFF + 0.41, 0.16), (OFF + 0.6, OFF + 0.6, 0.6))
        for one, other in ((tangle, bystander), (bystander, tangle)):
            self.assertEqual(clear.crossed(one, other), (0, 0.0))

    def test_boxes_whose_boxes_touch_and_whose_triangles_do_not_cross_nowhere(self) -> None:
        # A slab laid slantwise across the corner of a box: the box round it reaches into the box, and it does not.
        box = shape((OFF, OFF, 0.0), (OFF + 0.4, OFF + 0.4, 0.4))
        corners, faces = block((-0.2, -0.01, -0.2), (0.2, 0.01, 0.2), 2)
        turn = np.array([[np.sqrt(0.5), np.sqrt(0.5), 0.0], [-np.sqrt(0.5), np.sqrt(0.5), 0.0], [0.0, 0.0, 1.0]])
        slab = clear.joined([(corners @ turn.T + [OFF + 0.5, OFF + 0.5, 0.2], faces)])
        self.assertLess(float(slab.corners[:, 0].min()), OFF + 0.39)
        self.assertLess(float(slab.corners[:, 1].min()), OFF + 0.39)
        self.assertGreater(float(slab.corners[:, :2].sum(axis=1).min()), 2 * OFF + 0.9)
        self.assertEqual(clear.crossed(box, slab), (0, 0.0))
        self.assertEqual(clear.crossed(slab, box), (0, 0.0))


class MetTest(unittest.TestCase):
    def test_boxes_side_by_side_are_as_far_apart_as_they_were_set(self) -> None:
        one = meeting(shape(*APART_RIGHT), shape(*APART_LEFT))
        self.assertAlmostEqual(one.apart, 0.05, places=12)
        self.assertEqual((one.crossing, one.cut), (0, 0.0))
        assert one.beside is not None
        self.assertAlmostEqual(one.beside, 0.05, places=12)

    def test_boxes_that_overlap_are_told_with_what_crosses_and_how_far_they_overlap_sideways(self) -> None:
        right, left = shape(*IN_RIGHT), shape(*IN_LEFT)
        one = meeting(right, left)
        self.assertEqual((one.crossing, one.cut), clear.crossed(right, left))
        self.assertGreater(one.crossing, 0)
        assert one.beside is not None
        self.assertAlmostEqual(one.beside, -0.15, places=12)
        self.assertAlmostEqual(one.apart, float(np.linalg.norm(right.corners[:, None] - left.corners[None], axis=2).min()), places=12)

    def test_boxes_that_share_no_square_from_the_side_have_no_sideways_gap(self) -> None:
        one = meeting(shape((OFF, OFF, 0.1), (OFF + 0.4, OFF + 0.4, 0.5)), shape((OFF + 1.0, OFF, -0.35), (OFF + 1.4, OFF + 0.4, 0.05)))
        self.assertIsNone(one.beside)
        self.assertAlmostEqual(one.apart, float(np.hypot(0.6, 0.05)), places=12)


# A made-up animal of boxes: each leg four parts one above the other, the right leg's on the right, and two bones of a pelvis above them.
# Each part's low and high end, and how far its inner face is from the middle. No two parts are equally far, so no least is a tie.
LEVELS = {"femur": (1.5, 2.0, 0.10), "tibiotarsus": (1.0, 1.45, 0.11), "meta": (0.5, 0.95, 0.12), "pes": (0.0, 0.45, 0.13)}
THICK = 0.2
# Where each part's own frame is at rest. A left part's is its right part's mirror image.
REST = {
    "pelvis": (0.0, 2.0, 0.0),
    "femur": (0.0, 2.0, 0.2),
    "tibiotarsus": (0.1, 1.5, 0.2),
    "meta": (0.0, 1.0, 0.2),
    "pes": (0.1, 0.5, 0.2),
    "ground": (0.0, 0.0, 0.2),
}
# How each frame of the made-up walk moves a part from where it rests, and which feet are down in it. No face of a moved box lies in a face of another.
MOVES: tuple[tuple[dict[str, tuple[float, float, float]], tuple[bool, bool]], ...] = (
    ({}, (True, True)),
    ({"meta": (0.03, 0.02, -0.27)}, (True, True)),
    ({"pes_L": (0.03, 0.02, 0.5)}, (True, False)),
    ({"tibiotarsus": (0.03, 0.9, -0.13)}, (True, False)),
    ({"pelvis": (0.03, -0.21, -0.12)}, (False, True)),
    ({"femur": (0.03, 0.02, -0.28)}, (True, True)),
)
SHA = "0f" * 32


def boxes() -> dict[str, Box]:
    """Every bone of the made-up animal where it rests."""
    out: dict[str, Box] = {}
    for name, (low, high, inner) in LEVELS.items():
        out[name] = ((OFF, OFF + low, inner), (OFF + THICK, OFF + high, inner + THICK))
        out[f"{name}_L"] = ((OFF, OFF + low, -inner - THICK), (OFF + THICK, OFF + high, -inner))
    out["hip_a"] = ((OFF, OFF + 2.05, -0.05), (OFF + THICK, OFF + 2.25, 0.05))
    out["hip_b"] = ((OFF, OFF + 2.6, -0.05), (OFF + THICK, OFF + 2.8, 0.05))
    return out


def shifted(box: Box, by: tuple[float, float, float]) -> Box:
    low, high = np.add(box[0], by), np.add(box[1], by)
    return (float(low[0]), float(low[1]), float(low[2])), (float(high[0]), float(high[1]), float(high[2]))


def nearest(one: Box, other: Box) -> float:
    """The least distance from a corner of one box's surface to a corner of the other's, every corner tried against every other."""
    mine, theirs = block(*one)[0], block(*other)[0]
    return float(np.linalg.norm(mine[:, None] - theirs[None], axis=2).min())


def frame_of(at: tuple[float, float, float], turned: float = 0.0) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = [[np.cos(turned), -np.sin(turned), 0.0], [np.sin(turned), np.cos(turned), 0.0], [0.0, 0.0, 1.0]]
    out[:3, 3] = at
    return out


def made_up(moves: tuple[tuple[dict[str, tuple[float, float, float]], tuple[bool, bool]], ...] = MOVES) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The made-up animal's bones as the inventory writes them, and two walks of it as the hip walk study writes them.

    The first walk is the moves handed over, and the second stands at rest
    for as many frames with both feet down. The left foot has no bone, the
    ground under the right foot has a shape that was not written, and the
    two middle parts of each leg rest in frames that are turned.
    """
    rest = dict(REST)
    rest.update({f"{name}_L": (at[0], at[1], -at[2]) for name, at in REST.items() if name not in ("pelvis", "ground")})
    rest["ground2"] = (0.0, 0.0, -0.2)
    order = sorted(rest)
    turned = {"tibiotarsus": 0.5, "tibiotarsus_L": -0.5, "meta": -0.3, "meta_L": 0.3}
    frames = {name: frame_of(at, turned.get(name, 0.0)) for name, at in rest.items()}
    bones = {
        "femur.asc": "femur",
        "femur_L.asc": "femur_L",
        "plate.asc": "ground",
        "meta.asc": "meta",
        "meta_L.asc": "meta_L",
        "hip_a.asc": "pelvis",
        "hip_b.asc": "pelvis",
        "pes.asc": "pes",
        "tibiotarsus.asc": "tibiotarsus",
        "tibiotarsus_L.asc": "tibiotarsus_L",
    }
    shapes: dict[str, np.ndarray] = {}
    for bone, box in boxes().items():
        if f"{bone}.asc" in bones:
            shapes[f"leg.{bone}.asc.points"], shapes[f"leg.{bone}.asc.faces"] = block(*box)
    film: dict[str, np.ndarray] = {
        "segments": np.array(order),
        "feet": np.array(["ground", "ground2"]),
        "pelvis": np.array(["pelvis"]),
        "rest": np.array([frames[name] for name in order]),
        "bones": np.array(list(bones)),
        "bone_segment": np.array(list(bones.values())),
        "walks": np.array(["file", "wide.0"]),
    }
    world = np.array([[frame_of(by.get(name, (0.0, 0.0, 0.0))) @ frames[name] for name in order] for by, _ in moves])
    film["file.world"] = world
    film["file.down"] = np.array([down for _, down in moves], dtype=bool)
    film["file.by"] = world[:, order.index("pelvis"), :3, 3] - np.array(rest["pelvis"])
    film["wide.0.world"] = np.array([[frames[name] for name in order]] * len(moves))
    film["wide.0.down"] = np.ones((len(moves), 2), dtype=bool)
    film["wide.0.by"] = np.zeros((len(moves), 3))
    return shapes, film


def walked_of(film: dict[str, np.ndarray]) -> dict[str, object]:
    """The hip walk study's table as it would tell of the made-up walks."""

    def told(walk: str) -> dict[str, object]:
        by = film[f"{walk}.by"][:, clear.SIDE]
        return {"frames": len(by), "both_down": int(film[f"{walk}.down"].all(axis=1).sum()), "pelvis_right_m": [float(by.min()), float(by.max())]}

    return {
        "version": "bones-v11",
        "source": {"leg": {"sha256": SHA}},
        "film": {"walks": ["file", "wide.0"]},
        "cases": {
            "file": {"hips_m": 0.4, "mass_centre": "file", "feet": {"lines_z": {"ground": 0.2, "ground2": -0.2}}, "film": told("file")},
            "wide": {"hips_m": 0.6, "mass_centre": "midline", "feet": {"lines_z": {"ground": 0.3, "ground2": -0.3}}, "film": {}},
        },
        "track": {"series": {"wide": {"walks": [{"track_m": 0.5, **told("wide.0")}]}}},
    }


FOUND = {"version": "bones-v1", "sources": {"leg": {"what": "a made-up leg", "doi": "none", "paper": "none", "file": "made-up.zip", "bytes": 1, "sha256": SHA, "licence": "none"}}}


class PartsTest(unittest.TestCase):
    def test_every_right_part_is_paired_with_every_left_part(self) -> None:
        asked = bones_clear.pairs()
        self.assertEqual(len(asked), 16)
        self.assertEqual(len(set(asked)), 16)
        self.assertEqual(asked[0], ("femur", "femur_L"))
        self.assertEqual(asked[1], ("femur", "tibiotarsus_L"))
        self.assertEqual(asked[-1], ("pes", "pes_L"))
        self.assertEqual(bones_clear.pairs((("a", "b"), ("c",))), [("a", "c"), ("b", "c")])

    def test_the_groups_split_the_pairs_by_whether_each_part_is_above_its_knee(self) -> None:
        asked, groups = bones_clear.pairs(), bones_clear.grouped()
        self.assertEqual([asked[k] for k in groups["thighs"]], [("femur", "femur_L")])
        self.assertEqual(len(groups["thigh_and_below"]), 6)
        self.assertTrue(all(("femur" in (right, left.removesuffix("_L"))) and (right, left) != ("femur", "femur_L") for right, left in (asked[k] for k in groups["thigh_and_below"])))
        self.assertEqual(len(groups["below_the_knee"]), 9)
        self.assertEqual(sorted(k for members in groups.values() for k in members), list(range(16)))

    def test_every_part_of_either_leg_hangs_against_every_bone_of_the_pelvis(self) -> None:
        hanging = bones_clear.hung(["a", "b"])
        self.assertEqual(len(hanging), 16)
        self.assertEqual(hanging[:3], [("femur", "a"), ("femur", "b"), ("tibiotarsus", "a")])
        self.assertEqual(hanging[8], ("femur_L", "a"))
        self.assertEqual(bones_clear.stem("ilium_R3.asc"), "ilium_R3")
        self.assertEqual(bones_clear.stem("a.b.asc"), "a.b")

    def test_a_walk_is_cut_where_the_feet_on_the_ground_change(self) -> None:
        down = [(True, True), (True, True), (True, False), (False, True), (False, True), (False, False), (True, True)]
        self.assertEqual(bones_clear.stretches(down), [(1, 2, "both"), (3, 3, "right"), (4, 5, "left"), (6, 6, "neither"), (7, 7, "both")])
        self.assertEqual(bones_clear.stretches([(True, True)]), [(1, 1, "both")])
        self.assertEqual(bones_clear.stretches([]), [])

    def test_a_reach_is_from_the_least_of_one_row_to_the_greatest_of_another(self) -> None:
        gap = np.nan
        self.assertEqual(bones_clear.reach(np.array([gap, 0.2, 0.1]), np.array([gap, 0.5, 0.7])), [0.1, 0.7])
        self.assertEqual(bones_clear.reach(np.array([[gap, 0.2], [-0.1, gap]]), np.array([[gap, 0.5], [0.3, gap]])), [-0.1, 0.5])
        self.assertIsNone(bones_clear.reach(np.array([gap, gap]), np.array([gap, gap])))
        self.assertIsNone(bones_clear.reach(np.array([]), np.array([])))

    def test_the_least_of_a_row_with_gaps_is_told_with_its_frame(self) -> None:
        self.assertEqual(bones_clear.least(np.array([np.nan, 0.3, -0.2, np.nan, 0.1])), (-0.2, 3))
        self.assertEqual(bones_clear.least(np.array([np.nan, np.nan])), (None, None))
        self.assertEqual(bones_clear.least(np.array([])), (None, None))

    def test_a_walk_of_a_series_is_told_by_its_place_in_the_series(self) -> None:
        walked = {
            "cases": {"wide": {"hips_m": 0.6, "mass_centre": "midline"}},
            "track": {"series": {"wide": {"walks": [{"track_m": 0.5, "frames": 4}, {"track_m": 0.3, "frames": 6}]}}},
        }
        for walk, lines, frames in (("wide.0", 0.5, 4), ("wide.1", 0.3, 6)):
            said = bones_clear.told_of(walked, walk)
            self.assertEqual((said["hips_m"], said["mass_centre"], said["feet_lines_m"], said["film"]["frames"]), (0.6, "midline", lines, frames))

    def test_several_things_asked_at_once_come_back_in_the_order_asked(self) -> None:
        asked = [-3.0, 2.0, -1.0, 5.0]
        self.assertEqual(bones_clear.each(abs, asked, 1), [3.0, 2.0, 1.0, 5.0])
        self.assertEqual(bones_clear.each(abs, asked, 2), [3.0, 2.0, 1.0, 5.0])
        with mock.patch.object(bones_clear, "ProcessPoolExecutor") as pool:
            self.assertEqual(bones_clear.each(abs, asked[:1], 4), [3.0])
            self.assertEqual(bones_clear.each(abs, asked, 1), [3.0, 2.0, 1.0, 5.0])
        pool.assert_not_called()
        with mock.patch.object(bones_clear, "ProcessPoolExecutor") as pool:
            bones_clear.each(abs, asked, 8)
        pool.assert_called_once_with(max_workers=4)


class ShapedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.shapes, self.film = made_up()
        self.order = [str(name) for name in self.film["segments"]]

    def test_each_part_is_one_surface_in_its_own_frame_and_lands_where_its_bone_is(self) -> None:
        parts, hips, told = bones_clear.shaped(self.shapes, self.film)
        self.assertEqual(sorted(parts), sorted(name for leg in bones_clear.LEGS for name in leg))
        self.assertEqual(list(hips), ["hip_a", "hip_b"])
        where = boxes()
        for name, shape in (*parts.items(), *hips.items()):
            segment = name if name in parts else "pelvis"
            placed = shape.at(self.film["rest"][self.order.index(segment)])
            np.testing.assert_allclose(placed.corners.min(axis=0), where[name][0], atol=1e-12)
            np.testing.assert_allclose(placed.corners.max(axis=0), where[name][1], atol=1e-12)
            self.assertAlmostEqual(clear.volume(shape.corners, shape.faces), float(np.prod(np.subtract(where[name][1], where[name][0]))), places=12)
        # A part whose frame is turned is not where its bone is until it is placed.
        self.assertGreater(float(np.abs(parts["meta"].corners.min(axis=0) - np.subtract(where["meta"][0], self.film["rest"][self.order.index("meta")][:3, 3])).max()), 0.01)
        self.assertEqual(told["femur"]["files"], ["femur.asc"])
        self.assertEqual((told["femur"]["corners"], told["femur"]["triangles"], told["femur"]["open_edges"]), (98, 192, 0))
        self.assertAlmostEqual(told["femur"]["holds_m3"], 0.2 * 0.5 * 0.2, places=12)
        self.assertAlmostEqual(told["femur"]["longest_side_m"], float(np.hypot(0.05, 0.125)), places=12)
        # How wide a part is is taken as it rests and not in its own frame, which for these two is turned.
        for name, wide in (("femur", 0.2), ("meta", 0.2), ("tibiotarsus_L", 0.2), ("pes_L", 0.2), ("hip_a", 0.1)):
            self.assertAlmostEqual(told[name]["wide_m"], wide, places=12)
        # Where a bone reaches sideways is counted from the place midway between the hips.
        for name in ("femur", "meta_L", "hip_a"):
            np.testing.assert_allclose(told[name]["sideways_m"], [where[name][0][2], where[name][1][2]], atol=1e-12)
        self.assertEqual(told["hip_a"]["files"], ["hip_a.asc"])
        self.assertEqual(told["hip_a"]["of"], "pelvis")
        self.assertNotIn("of", told["femur"])
        self.assertNotIn("mirrored_from", told["femur_L"])

    def test_where_a_bone_reaches_sideways_does_not_hang_on_where_the_animal_stands(self) -> None:
        _, _, told = bones_clear.shaped(self.shapes, self.film)
        aside = 0.07
        shapes = {key: value + (0.0, 0.0, aside) if key.endswith(".points") else value for key, value in self.shapes.items()}
        film = dict(self.film)
        film["rest"] = np.array(self.film["rest"], dtype=np.float64)
        film["rest"][:, 2, 3] += aside
        _, _, moved = bones_clear.shaped(shapes, film)
        for name, one in told.items():
            np.testing.assert_allclose(moved[name]["sideways_m"], one["sideways_m"], atol=1e-12)
            self.assertAlmostEqual(moved[name]["wide_m"], one["wide_m"], places=12)
            self.assertAlmostEqual(one["sideways_m"][1] - one["sideways_m"][0], one["wide_m"], places=12)
        # The made-up animal's hips are as far to one side of its middle as to the other, so its pelvis's bones reach as far each way.
        np.testing.assert_allclose(told["hip_a"]["sideways_m"], [-0.05, 0.05], atol=1e-12)

    def test_a_part_with_no_bone_carries_the_mirror_image_of_the_other_legs(self) -> None:
        parts, _, told = bones_clear.shaped(self.shapes, self.film)
        self.assertEqual(told["pes_L"]["files"], [])
        self.assertEqual(told["pes_L"]["mirrored_from"], "pes")
        self.assertNotIn("mirrored_from", told["pes"])
        self.assertAlmostEqual(told["pes_L"]["holds_m3"], 0.2 * 0.45 * 0.2, places=12)
        np.testing.assert_allclose(parts["pes_L"].corners, parts["pes"].corners * [1.0, 1.0, -1.0], atol=1e-15)
        # The other way round: a right part with no bone takes the left one's.
        shapes = {key: value for key, value in self.shapes.items() if ".meta.asc." not in key}
        mirrored, _, said = bones_clear.shaped(shapes, self.film)
        self.assertEqual(said["meta"]["mirrored_from"], "meta_L")
        np.testing.assert_allclose(mirrored["meta"].corners, mirrored["meta_L"].corners * [1.0, 1.0, -1.0], atol=1e-15)

    def test_two_bones_of_one_part_are_one_surface(self) -> None:
        extra = block((OFF, OFF + 3.0, 0.5), (OFF + 0.1, OFF + 3.1, 0.6), 2)
        shapes = dict(self.shapes)
        shapes["leg.knob.asc.points"], shapes["leg.knob.asc.faces"] = extra
        film = dict(self.film)
        film["bones"] = np.array([*self.film["bones"], "knob.asc"])
        film["bone_segment"] = np.array([*self.film["bone_segment"], "femur"])
        parts, _, told = bones_clear.shaped(shapes, film)
        self.assertEqual(told["femur"]["files"], ["femur.asc", "knob.asc"])
        self.assertEqual(told["femur"]["corners"], 98 + len(extra[0]))
        self.assertAlmostEqual(told["femur"]["holds_m3"], 0.02 + 0.001, places=12)
        self.assertEqual(len(parts["femur"].faces), 192 + len(extra[1]))

    def test_a_surface_with_a_triangle_missing_is_told_with_its_open_edges(self) -> None:
        shapes = dict(self.shapes)
        shapes["leg.femur.asc.faces"] = shapes["leg.femur.asc.faces"][1:]
        _, _, told = bones_clear.shaped(shapes, self.film)
        self.assertEqual((told["femur"]["triangles"], told["femur"]["open_edges"]), (191, 3))
        self.assertEqual((told["femur_L"]["triangles"], told["femur_L"]["open_edges"]), (192, 0))

    def test_a_part_neither_leg_has_a_bone_for_is_refused_and_so_is_a_pelvis_with_none(self) -> None:
        shapes = {key: value for key, value in self.shapes.items() if ".pes.asc." not in key}
        with self.assertRaisesRegex(SystemExit, "neither pes nor pes_L has a bone"):
            bones_clear.shaped(shapes, self.film)
        shapes = {key: value for key, value in self.shapes.items() if ".hip_" not in key}
        with self.assertRaisesRegex(SystemExit, "pelvis has no bone"):
            bones_clear.shaped(shapes, self.film)


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shapes, cls.film = made_up()
        cls.walked = walked_of(cls.film)
        cls.found, cls.series = bones_clear.study(cls.shapes, cls.film, cls.walked)
        cls.walk = cls.found["walks"]["file"]
        cls.at = boxes()

    def cut(self, one: str, other: str, frame: int) -> float:
        """How long the made-up boxes of two bones cut each other in a frame, counted from one, by their sides."""
        by = MOVES[frame - 1][0]

        def placed(name: str) -> Box:
            part = name if name in bones_clear.LEGS[0] + bones_clear.LEGS[1] else "pelvis"
            return shifted(self.at[name], by.get(part, (0.0, 0.0, 0.0)))

        return curve(placed(one), placed(other))

    def test_what_is_measured_and_of_what_is_written_down(self) -> None:
        self.assertEqual(self.found["measure"], {"square_m": 0.02, "points_within_m": 0.01, "sideways": "z", "floor_m": 1e-6})
        self.assertEqual(len(self.found["pairs"]), 16)
        self.assertEqual(self.found["pairs"][5], "tibiotarsus/tibiotarsus_L")
        self.assertEqual(self.found["groups"]["thighs"], ["femur/femur_L"])
        self.assertEqual(self.found["pelvis_pairs"][:2], ["femur/hip_a", "femur/hip_b"])
        self.assertEqual(len(self.found["pelvis_pairs"]), 16)
        self.assertEqual(list(self.found["walks"]), ["file", "wide.0"])
        self.assertEqual(self.found["bones"]["pes_L"]["mirrored_from"], "pes")

    def test_each_walk_carries_what_the_hip_walk_study_says_of_it(self) -> None:
        self.assertEqual((self.walk["hips_m"], self.walk["mass_centre"]), (0.4, "file"))
        self.assertAlmostEqual(self.walk["feet_lines_m"], 0.4, places=12)
        wide = self.found["walks"]["wide.0"]
        self.assertEqual((wide["hips_m"], wide["mass_centre"], wide["feet_lines_m"]), (0.6, "midline", 0.5))

    def test_a_pair_that_crosses_in_one_frame_is_told_with_how_long_the_cut_is_and_how_far_it_overlaps(self) -> None:
        for pair, frame, gap in (("meta/meta_L", 2, -0.03), ("pes/pes_L", 3, -0.24), ("femur/femur_L", 6, -0.08)):
            with self.subTest(pair=pair):
                one = self.walk["pairs"][pair]
                right, left = pair.split("/")
                self.assertEqual((one["through_frames"], one["longest_cut_frame"], one["overlap_frames"], one["seen_together_frames"]), (1, frame, 1, 6))
                self.assertGreater(one["most_crossing"], 8)
                self.assertGreater(self.cut(right, left, frame), 0.5)
                self.assertAlmostEqual(one["longest_cut_m"], self.cut(right, left, frame), places=9)
                self.assertAlmostEqual(one["least_beside_m"], gap, places=12)
                self.assertEqual(one["least_beside_frame"], frame)

    def test_a_pair_that_never_crosses_is_told_with_how_near_it_comes(self) -> None:
        one = self.walk["pairs"]["tibiotarsus/tibiotarsus_L"]
        self.assertEqual((one["through_frames"], one["most_crossing"], one["longest_cut_m"], one["longest_cut_frame"], one["overlap_frames"]), (0, 0, 0.0, None, 0))
        # In the frame the right one is lifted to the pelvis the two are not seen in one place from the side.
        self.assertEqual(one["seen_together_frames"], 5)
        self.assertAlmostEqual(one["least_beside_m"], 0.22, places=12)
        self.assertAlmostEqual(one["least_apart_m"], 0.22, places=12)
        lifted = self.walk["pairs"]["tibiotarsus/femur_L"]
        self.assertEqual((lifted["through_frames"], lifted["seen_together_frames"], lifted["least_beside_frame"], lifted["least_apart_frame"]), (0, 1, 4, 4))
        self.assertAlmostEqual(lifted["least_beside_m"], 0.08, places=12)
        self.assertAlmostEqual(lifted["least_apart_m"], nearest(shifted(self.at["tibiotarsus"], MOVES[3][0]["tibiotarsus"]), self.at["femur_L"]), places=12)
        never = self.walk["pairs"]["femur/tibiotarsus_L"]
        self.assertEqual((never["seen_together_frames"], never["least_beside_m"], never["least_beside_frame"], never["overlap_frames"]), (0, None, None, 0))
        self.assertAlmostEqual(never["least_apart_m"], nearest(shifted(self.at["femur"], MOVES[5][0]["femur"]), self.at["tibiotarsus_L"]), places=12)
        self.assertEqual(never["least_apart_frame"], 6)

    def test_the_groups_sum_their_pairs(self) -> None:
        groups = self.walk["groups"]
        thighs, mixed, below = groups["thighs"], groups["thigh_and_below"], groups["below_the_knee"]
        self.assertEqual((thighs["pairs"], thighs["through_frames"], thighs["longest_cut_frame"], thighs["overlap_frames"]), (1, 1, 6, 1))
        self.assertEqual((thighs["least_beside_frame"], thighs["least_beside_pair"]), (6, "femur/femur_L"))
        self.assertAlmostEqual(thighs["least_beside_m"], -0.08, places=12)
        self.assertEqual((mixed["pairs"], mixed["through_frames"], mixed["longest_cut_m"], mixed["longest_cut_frame"], mixed["overlap_frames"]), (6, 0, 0.0, None, 0))
        self.assertEqual((mixed["least_beside_frame"], mixed["least_beside_pair"]), (4, "tibiotarsus/femur_L"))
        self.assertAlmostEqual(mixed["least_beside_m"], 0.08, places=12)
        self.assertEqual((below["pairs"], below["through_frames"], below["overlap_frames"]), (9, 2, 2))
        self.assertEqual((below["least_beside_frame"], below["least_beside_pair"]), (3, "pes/pes_L"))
        self.assertAlmostEqual(below["least_beside_m"], -0.24, places=12)
        cuts = {2: self.cut("meta", "meta_L", 2), 3: self.cut("pes", "pes_L", 3)}
        self.assertGreater(abs(cuts[2] - cuts[3]), 0.01)
        longest = max(cuts, key=lambda frame: cuts[frame])
        self.assertEqual(below["longest_cut_frame"], longest)
        self.assertAlmostEqual(below["longest_cut_m"], cuts[longest], places=9)
        self.assertAlmostEqual(below["least_apart_m"], min(self.walk["pairs"][pair]["least_apart_m"] for pair in self.found["groups"]["below_the_knee"]), places=12)

    def test_a_groups_longest_cut_is_of_one_frame_and_not_of_each_pairs_own(self) -> None:
        moves = (*MOVES, ({"meta": (0.03, 0.02, -0.27), "pes_L": (0.03, 0.02, 0.5)}, (True, True)))
        shapes, film = made_up(moves)
        found, _ = bones_clear.study(shapes, film, walked_of(film))
        below = found["walks"]["file"]["groups"]["below_the_knee"]
        self.assertEqual((below["through_frames"], below["longest_cut_frame"]), (3, 7))
        self.assertAlmostEqual(below["longest_cut_m"], self.cut("meta", "meta_L", 2) + self.cut("pes", "pes_L", 3), places=9)

    def test_each_leg_is_measured_against_each_bone_of_the_pelvis_where_the_pelvis_is(self) -> None:
        hip = self.walk["pelvis"]
        shin, thigh = hip["pairs"]["tibiotarsus/hip_a"], hip["pairs"]["femur_L/hip_a"]
        self.assertEqual((shin["through_frames"], shin["longest_cut_frame"]), (1, 4))
        self.assertAlmostEqual(shin["longest_cut_m"], self.cut("tibiotarsus", "hip_a", 4), places=9)
        # The pelvis is moved down on to the left thigh in one frame, and its bones go with it.
        self.assertEqual((thigh["through_frames"], thigh["longest_cut_frame"]), (1, 5))
        self.assertGreater(self.cut("femur_L", "hip_a", 5), 0.3)
        self.assertAlmostEqual(thigh["longest_cut_m"], self.cut("femur_L", "hip_a", 5), places=9)
        # Only the two pairs that cross are listed, and of the fourteen others the one that comes nearest: the right thigh, moved under the pelvis.
        self.assertEqual(sorted(hip["pairs"]), ["femur_L/hip_a", "tibiotarsus/hip_a"])
        self.assertNotIn("least_beside_m", shin)
        spared = hip["nearest_that_never_crosses"]
        self.assertEqual((spared["pair"], spared["least_apart_frame"]), ("femur/hip_a", 6))
        self.assertAlmostEqual(spared["least_apart_m"], nearest(shifted(self.at["femur"], MOVES[5][0]["femur"]), self.at["hip_a"]), places=12)
        self.assertLess(spared["least_apart_m"], 0.04)
        # Of each bone of the pelvis: the lower one is passed through in two frames, by the shin and by the left thigh, and the upper one in none.
        self.assertEqual(list(hip["bones"]), ["hip_a", "hip_b"])
        self.assertEqual((hip["bones"]["hip_a"]["through_frames"], hip["bones"]["hip_b"]["through_frames"]), (2, 0))
        self.assertLess(hip["bones"]["hip_a"]["least_apart_m"], hip["bones"]["hip_b"]["least_apart_m"])
        self.assertAlmostEqual(hip["bones"]["hip_b"]["least_apart_m"], nearest(shifted(self.at["tibiotarsus"], MOVES[3][0]["tibiotarsus"]), self.at["hip_b"]), places=12)
        thighs, below = hip["groups"]["thighs"], hip["groups"]["below_the_knee"]
        self.assertEqual((thighs["pairs"], thighs["through_frames"], thighs["by_leg"], thighs["longest_cut_frame"]), (4, 1, {"right": 0, "left": 1}, 5))
        self.assertEqual((below["pairs"], below["through_frames"], below["by_leg"], below["longest_cut_frame"]), (12, 1, {"right": 1, "left": 0}, 4))

    def test_a_cut_with_the_pelvis_is_told_with_how_far_below_the_legs_hip_it_lies(self) -> None:
        hip = self.walk["pelvis"]
        # Both hips rest 2 m up. The shin is lifted over its hip: its rows of triangles the pelvis's bone cuts reach from 0.0255 m to 0.363 m above it.
        np.testing.assert_allclose(hip["pairs"]["tibiotarsus/hip_a"]["cut_below_hip_m"], [-(OFF + 0.35), -(OFF + 0.0125)], atol=1e-12)
        # The pelvis's bone comes down on the left thigh, whose top is 0.013 m over its hip and whose second row from the top starts 0.237 m under it.
        np.testing.assert_allclose(hip["pairs"]["femur_L/hip_a"]["cut_below_hip_m"], [-OFF, 0.25 - OFF], atol=1e-12)
        self.assertNotIn("femur/hip_a", hip["pairs"])
        np.testing.assert_allclose(hip["groups"]["thighs"]["cut_below_hip_m"], [-OFF, 0.25 - OFF], atol=1e-12)
        np.testing.assert_allclose(hip["groups"]["below_the_knee"]["cut_below_hip_m"], [-(OFF + 0.35), -(OFF + 0.0125)], atol=1e-12)
        self.assertIsNone(self.found["rest"]["pelvis"]["groups"]["thighs"]["cut_below_hip_m"])
        at = self.found["pelvis_pairs"].index("tibiotarsus/hip_a")
        self.assertEqual(np.isfinite(self.series["file.pelvis.from"][:, at]).tolist(), [False, False, False, True, False, False])
        self.assertAlmostEqual(float(self.series["file.pelvis.to"][3, at]), -(OFF + 0.0125), places=12)

    def test_a_hip_that_is_lifted_takes_the_measure_of_its_legs_cuts_with_it(self) -> None:
        # The same walk with the right thigh 0.4 m higher in the frame its shin is cut: the cut lies 0.4 m further under the hip.
        moves = (*MOVES[:3], ({**MOVES[3][0], "femur": (0.0, 0.4, 0.31)}, MOVES[3][1]), *MOVES[4:])
        shapes, film = made_up(moves)
        found, _ = bones_clear.study(shapes, film, walked_of(film))
        np.testing.assert_allclose(found["walks"]["file"]["pelvis"]["pairs"]["tibiotarsus/hip_a"]["cut_below_hip_m"], [0.4 - (OFF + 0.35), 0.4 - (OFF + 0.0125)], atol=1e-12)

    def test_the_frames_are_counted_whole_and_stretch_by_stretch(self) -> None:
        self.assertEqual((self.walk["frames"], self.walk["feet_down"]), (6, {"both": 3, "one": 3}))
        self.assertEqual(self.walk["legs"], {"through_frames": 3, "clear_frames": 3})
        # Clear of everything in the first frame alone: in the fifth no leg is through the other, and a thigh is through the pelvis.
        self.assertEqual(self.walk["clear_frames"], 1)
        self.assertEqual(self.walk["pelvis"]["through_frames"], 2)
        told = [(one["from"], one["to"], one["down"], one["through_frames"], one["least_beside_frame"], one["least_beside_pair"], one["pelvis_through_frames"]) for one in self.walk["stretches"]]
        self.assertEqual(
            told,
            [(1, 2, "both", 1, 2, "meta/meta_L", 0), (3, 4, "right", 1, 3, "pes/pes_L", 1), (5, 5, "left", 0, 5, "femur/femur_L", 1), (6, 6, "both", 1, 6, "femur/femur_L", 0)],
        )
        for one, gap in zip(self.walk["stretches"], (-0.03, -0.24, 0.20, -0.08), strict=True):
            self.assertAlmostEqual(one["least_beside_m"], gap, places=12)

    def test_what_the_floor_leaves_out_is_told_of_each_walk(self) -> None:
        asked, hanging = bones_clear.pairs(), bones_clear.hung(["hip"])
        frames = 4
        series = {key: np.zeros((frames, len(asked))) for key in ("crossing", "cut", "grazing", "longest")}
        series.update({f"pelvis.{key}": np.zeros((frames, len(hanging))) for key in ("crossing", "cut", "grazing", "longest")})
        series.update({"apart": np.ones((frames, len(asked))), "pelvis.apart": np.ones((frames, len(hanging))), "beside": np.full((frames, len(asked)), np.nan)})
        series.update({"pelvis.from": np.full((frames, len(hanging)), np.nan), "pelvis.to": np.full((frames, len(hanging)), np.nan)})
        # Nothing in the first frame. In the second two pairs of bones only graze. In the third one of them crosses and grazes, and a part only grazes the hip. In the fourth a part is through the hip and two other bones only graze.
        series["grazing"][1, 0], series["longest"][1, 0] = 2, 3e-7
        series["grazing"][1, 3], series["longest"][1, 3] = 1, 1e-9
        series["crossing"][2, 0], series["cut"][2, 0], series["grazing"][2, 0], series["pelvis.grazing"][2, 1] = 3, 0.3, 1, 4
        series["longest"][2, 0], series["pelvis.longest"][2, 1] = 0.2, 2e-9
        series["pelvis.crossing"][3, 2], series["pelvis.cut"][3, 2], series["pelvis.from"][3, 2], series["pelvis.to"][3, 2], series["grazing"][3, 5] = 1, 0.1, 0.4, 0.5, 1
        series["pelvis.longest"][3, 2], series["longest"][3, 5] = 5e-5, 1e-8
        told = bones_clear.summed(series, asked, bones_clear.grouped(), hanging, [[True, True]] * frames)
        self.assertEqual(told["grazes"], {"frames": 3, "most_in_a_frame": 5, "pairs_of_bones_only_grazing": 4, "frames_only_grazing": 1})
        self.assertEqual((told["legs"]["through_frames"], told["pelvis"]["through_frames"], told["clear_frames"]), (1, 1, 2))
        self.assertEqual(list(told["by_floor_m"]), ["0", "1e-06", "1e-05", "0.0001", "0.001"])
        self.assertEqual([one["legs_through_frames"] for one in told["by_floor_m"].values()], [3, 1, 1, 1, 1])
        self.assertEqual([one["pelvis_through_frames"] for one in told["by_floor_m"].values()], [2, 1, 1, 0, 0])
        mine = self.walk["by_floor_m"]["1e-06"]
        self.assertEqual((mine["legs_through_frames"], mine["pelvis_through_frames"]), (self.walk["legs"]["through_frames"], self.walk["pelvis"]["through_frames"]))
        for shorter, longer in itertools.pairwise(self.walk["by_floor_m"].values()):
            self.assertGreaterEqual(shorter["legs_through_frames"], longer["legs_through_frames"])
            self.assertGreaterEqual(shorter["pelvis_through_frames"], longer["pelvis_through_frames"])
        self.assertEqual(self.walk["grazes"]["frames_only_grazing"], 0)

    def test_a_part_that_grazes_a_bone_of_the_pelvis_is_counted_apart_from_one_that_is_through_it(self) -> None:
        # What the search finds is put in its place: three pairs of triangles, the first sharing less than the floor and lying far above the other two.
        lines = np.array([5e-7, 5e-6, 2e-3])
        places = np.zeros((3, 3, 3))
        places[0, :, 1], places[1, :, 1], places[2, :, 1] = 100.0, 1.0, 2.0
        with mock.patch.object(clear, "touching", return_value=(lines, places)):
            _, series = bones_clear.study(self.shapes, self.film, self.walked)
        for walk in ("rest", "file", "wide.0"):
            with self.subTest(walk=walk):
                for key in ("", "pelvis."):
                    self.assertEqual(np.unique(series[f"{walk}.{key}crossing"]).tolist(), [2.0])
                    self.assertEqual(np.unique(series[f"{walk}.{key}grazing"]).tolist(), [1.0])
                    self.assertEqual(np.unique(series[f"{walk}.{key}longest"]).tolist(), [2e-3])
                    np.testing.assert_allclose(series[f"{walk}.{key}cut"], 5e-6 + 2e-3, rtol=0, atol=1e-12)
                # How far below the hip the triangles lie that cross, and not the one that only grazes.
                np.testing.assert_allclose(series[f"{walk}.pelvis.to"] - series[f"{walk}.pelvis.from"], 1.0, rtol=0, atol=1e-9)

    def test_the_pose_at_rest_is_the_one_the_poses_carry_and_not_a_walks_first_frame(self) -> None:
        shapes, film = made_up(MOVES[1:] + MOVES[:1])
        found, _ = bones_clear.study(shapes, film, walked_of(film))
        self.assertEqual(found["walks"]["file"]["stretches"][0]["through_frames"], 1)
        self.assertEqual(found["walks"]["file"]["pairs"]["meta/meta_L"]["longest_cut_frame"], 1)
        self.assertEqual((found["rest"]["frames"], found["rest"]["legs"]), (1, {"through_frames": 0, "clear_frames": 1}))

    def test_a_walk_that_stands_still_and_the_pose_at_rest_are_clear(self) -> None:
        for told, frames in ((self.found["walks"]["wide.0"], 6), (self.found["rest"], 1)):
            self.assertEqual((told["frames"], told["clear_frames"], told["legs"]), (frames, frames, {"through_frames": 0, "clear_frames": frames}))
            self.assertEqual(told["feet_down"], {"both": frames, "one": 0})
            self.assertEqual(told["grazes"], {"frames": 0, "most_in_a_frame": 0, "pairs_of_bones_only_grazing": 0, "frames_only_grazing": 0})
            self.assertEqual([(one["from"], one["to"], one["down"], one["through_frames"]) for one in told["stretches"]], [(1, frames, "both", 0)])
            self.assertAlmostEqual(told["groups"]["thighs"]["least_beside_m"], 0.20, places=12)
            self.assertAlmostEqual(told["groups"]["below_the_knee"]["least_beside_m"], 0.22, places=12)
            self.assertEqual(told["groups"]["below_the_knee"]["least_beside_pair"], "tibiotarsus/tibiotarsus_L")
            self.assertEqual(told["pelvis"]["groups"]["below_the_knee"]["through_frames"], 0)
            self.assertEqual(told["pelvis"]["through_frames"], 0)
            self.assertEqual(told["pelvis"]["pairs"], {})
            # The two thighs are as far from the pelvis's lower bone as each other, and which of them is named hangs on the last bit of a sum.
            self.assertIn(told["pelvis"]["nearest_that_never_crosses"]["pair"], ("femur/hip_a", "femur_L/hip_a"))
            self.assertEqual({bone: one["through_frames"] for bone, one in told["pelvis"]["bones"].items()}, {"hip_a": 0, "hip_b": 0})
            self.assertAlmostEqual(told["pelvis"]["bones"]["hip_a"]["least_apart_m"], float(np.hypot(0.05, 0.05)), places=12)
            self.assertGreater(told["pelvis"]["bones"]["hip_b"]["least_apart_m"], 0.3)
            self.assertAlmostEqual(told["pelvis"]["nearest_that_never_crosses"]["least_apart_m"], float(np.hypot(0.05, 0.05)), places=12)
        self.assertNotIn("hips_m", self.found["rest"])

    def test_every_frames_measures_are_kept_for_the_picture_tool(self) -> None:
        self.assertEqual([str(name) for name in self.series["walks"]], ["file", "wide.0"])
        self.assertEqual([str(name) for name in self.series["pairs"]], self.found["pairs"])
        self.assertEqual([str(name) for name in self.series["pelvis_pairs"]], self.found["pelvis_pairs"])
        kept = ("apart", "crossing", "cut", "beside", "grazing", "longest", "pelvis.apart", "pelvis.crossing", "pelvis.cut", "pelvis.from", "pelvis.to", "pelvis.grazing", "pelvis.longest")
        self.assertEqual(sorted(key[len("file.") :] for key in self.series if key.startswith("file.")), sorted(kept))
        for key, width in ((key, 16) for key in kept):
            self.assertEqual(self.series[f"file.{key}"].shape, (6, width))
            self.assertEqual(self.series[f"rest.{key}"].shape, (1, width))
        at = self.found["pairs"].index("meta/meta_L")
        self.assertEqual((self.series["file.crossing"][:, at] > 0).tolist(), [False, True, False, False, False, False])
        self.assertAlmostEqual(float(self.series["file.cut"][1, at]), self.cut("meta", "meta_L", 2), places=9)
        self.assertTrue(np.isnan(self.series["file.beside"][0, self.found["pairs"].index("femur/meta_L")]))
        self.assertEqual(float(np.abs(self.series["wide.0.crossing"]).sum()), 0.0)

    def test_the_surfaces_measured_are_kept_as_they_were_measured(self) -> None:
        parts, hips, _ = bones_clear.shaped(self.shapes, self.film)
        self.assertEqual([str(name) for name in self.series["parts"]], list(parts))
        self.assertEqual([str(name) for name in self.series["hips"]], ["hip_a", "hip_b"])
        for name, shape in (*parts.items(), *hips.items()):
            np.testing.assert_array_equal(self.series[f"shape.{name}.corners"], shape.corners)
            np.testing.assert_array_equal(self.series[f"shape.{name}.faces"], shape.faces)
        self.assertEqual(str(self.series["marked"]), clear.marked(self.film, ["file", "wide.0"]))

    def test_a_walk_measured_several_at_once_is_the_same(self) -> None:
        found, series = bones_clear.study(self.shapes, self.film, self.walked, jobs=2)
        self.assertEqual(found, self.found)
        for key, values in self.series.items():
            np.testing.assert_array_equal(series[key], values)

    def test_poses_that_are_not_the_hip_walk_studys_are_refused(self) -> None:
        film = dict(self.film)
        film["walks"] = np.array(["file", "wide.1"])
        with self.assertRaisesRegex(SystemExit, "not of the walks the hip walk study's table names"):
            bones_clear.study(self.shapes, film, self.walked)
        for key, changed, why in (
            ("file.world", self.film["file.world"][:5], "not as many"),
            ("file.down", ~self.film["file.down"], "not both feet down as often"),
            ("wide.0.by", self.film["wide.0.by"] + [0.0, 0.0, 2e-6], "pelvis of wide.0 is not carried from side to side"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, why):
                bones_clear.study(self.shapes, {**self.film, key: changed}, self.walked)
        # A pelvis carried along or up and down by another path is none of the table's business, and nor is one within what the table is written to.
        moved = {**self.film, "wide.0.by": self.film["wide.0.by"] + [0.3, -0.2, 5e-7]}
        self.assertEqual(bones_clear.study(self.shapes, moved, self.walked)[0], self.found)

    def test_the_poses_are_marked_by_their_matrices(self) -> None:
        walks = ["file", "wide.0"]
        mark = clear.marked(self.film, walks)
        self.assertEqual(len(mark), 64)
        self.assertEqual(clear.marked(dict(self.film), walks), mark)
        world = self.film["wide.0.world"].copy()
        world[3, 2, 0, 3] += 1e-12
        self.assertNotEqual(clear.marked({**self.film, "wide.0.world": world}, walks), mark)
        self.assertNotEqual(clear.marked(self.film, walks[:1]), mark)


class ToolTest(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.shapes, self.film = made_up()
        self.walked = walked_of(self.film)
        np.savez(self.root / "bones.npz", **self.shapes)
        np.savez(self.root / "film.npz", **self.film)
        (self.root / "bones.json").write_text(json.dumps(FOUND), encoding="utf-8")
        (self.root / "walk.json").write_text(json.dumps(self.walked), encoding="utf-8")

    def run_tool(self, *more: str) -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            bones_clear.main(
                [
                    *("--shapes", str(self.root / "bones.npz"), "--film", str(self.root / "film.npz"), "--found", str(self.root / "bones.json"), "--walked", str(self.root / "walk.json")),
                    *("--out", str(self.root / "out" / "clear.json"), "--series", str(self.root / "kept" / "clear.npz"), "--jobs", "1"),
                    *more,
                ]
            )
        return said.getvalue()

    def test_the_table_and_every_frames_measures_are_written(self) -> None:
        said = self.run_tool()
        table = json.loads((self.root / "out" / "clear.json").read_text(encoding="utf-8"))
        self.assertEqual(table["version"], "bones-v12")
        self.assertEqual(table["about"], bones_clear.ABOUT)
        self.assertEqual(table["source"]["leg"], FOUND["sources"]["leg"])
        self.assertEqual(table["source"]["tables"], {"found": "bones-v1", "walked": "bones-v11"})
        self.assertEqual(table["source"]["poses"]["walks"], 2)
        self.assertEqual(table["source"]["poses"]["sha256_of_matrices"], clear.marked(self.film, ["file", "wide.0"]))
        self.assertEqual(table["walks"]["file"]["groups"]["below_the_knee"]["through_frames"], 2)
        self.assertAlmostEqual(table["walks"]["file"]["groups"]["below_the_knee"]["least_beside_m"], -0.24, places=7)
        self.assertEqual(table["rest"]["clear_frames"], 1)
        with np.load(self.root / "kept" / "clear.npz", allow_pickle=False) as kept:
            self.assertEqual(kept["file.crossing"].shape, (6, 16))
            self.assertEqual([str(name) for name in kept["walks"]], ["file", "wide.0"])
            self.assertEqual(str(kept["marked"]), table["source"]["poses"]["sha256_of_matrices"])
            self.assertEqual(kept["shape.pes_L.faces"].shape, (192, 3))
        self.assertIn("bones clear: 2 walks", said)
        self.assertIn("in 0 frames of 6 at the fewest (wide.0, feet's lines 0.500 m apart) and in 2 at the most (file, 0.400 m)", said)
        self.assertIn("a bone of a leg passes through a bone of the pelvis in 0 to 2 frames of a walk", said)
        self.assertIn("neither happens in 1 to 6 frames of a walk", said)
        self.assertNotIn("agrees", said)

    def test_verifying_writes_nothing_and_agrees_with_what_was_written(self) -> None:
        self.run_tool()
        out, kept = self.root / "out" / "clear.json", self.root / "kept" / "clear.npz"
        before = (out.read_bytes(), kept.stat().st_mtime_ns)
        kept.unlink()
        self.assertIn("agrees with clear.json", self.run_tool("--verify"))
        self.assertEqual(out.read_bytes(), before[0])
        self.assertFalse(kept.exists())

    def test_verifying_fails_on_a_table_that_is_not_what_is_found(self) -> None:
        self.run_tool()
        out = self.root / "out" / "clear.json"
        table = json.loads(out.read_text(encoding="utf-8"))
        table["walks"]["file"]["pairs"]["pes/pes_L"]["least_beside_m"] = -0.2401
        out.write_text(json.dumps(table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, r"saved table is not what was found: .*pes/pes_L.*least_beside_m") as caught:
            self.run_tool("--verify")
        self.assertNotIn("poses handed over", str(caught.exception))

    def test_verifying_on_other_poses_says_that_they_are_other_poses(self) -> None:
        self.run_tool()
        moves = (*MOVES[:5], ({"femur": (0.03, 0.02, -0.26)}, (True, True)))
        _, film = made_up(moves)
        np.savez(self.root / "film.npz", **film)
        with self.assertRaisesRegex(SystemExit, "poses handed over are not the ones the saved table was measured on"):
            self.run_tool("--verify")

    def test_a_walk_table_from_another_archive_is_refused(self) -> None:
        walked = {**self.walked, "source": {"leg": {"sha256": "1e" * 32}}}
        (self.root / "walk.json").write_text(json.dumps(walked), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not written from the archive the inventory read"):
            self.run_tool()
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
