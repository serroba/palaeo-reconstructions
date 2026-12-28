"""Setting a chain of bones with the ends at each joint parallel and in line.

Everything here is tried on made-up shapes. A chain is laid out straight,
every joint is then put out by a known swing, a known turn and nothing
else, and the rule must bring it back. No scan is read.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import bend, chain, straight, tail
from bones.parts import Part

# The made-up chain runs back from its root along -x, as the scanned tail does: the bones are LONG and the gaps GAP.
LONG, GAPS = 0.30, (0.04, 0.05, 0.03)
BACK, UP, RIGHT = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
# What each joint is put out by: degrees the line between the two middles is swung and the axis it is swung about, and
# degrees the bone behind is turned about the middle of its own end and the axis of that. Each axis is square to the
# chain, so nothing is rolled.
OUT = ((7.0, UP, 11.0, RIGHT), (-5.0, RIGHT, 6.0, UP), (9.0, chain.unit(UP + RIGHT), -8.0, chain.unit(UP - RIGHT)))
# A chain that is neither at nought nor square to the frame: the same chain, moved and turned as a whole.
TILT = bend.about(np.array([0.3, -0.5, 0.8]), 37.0)
PLACE = np.array([-1.2, 0.4, 0.25])


def laid() -> tuple[chain.Face, list[tuple[chain.Face, chain.Face]]]:
    """A straight chain: the root's end at nought facing back, and three bones behind it, every end square to the chain."""
    ends, x = [], 0.0
    for gap in GAPS:
        ends.append((chain.Face(np.array([x - gap, 0.0, 0.0]), -BACK), chain.Face(np.array([x - gap - LONG, 0.0, 0.0]), BACK)))
        x -= gap + LONG
    return chain.Face(np.zeros(3), BACK), ends


def put_out(root: chain.Face, ends: list[tuple[chain.Face, chain.Face]]) -> tuple[list[tuple[chain.Face, chain.Face]], list[straight.Placed]]:
    """The chain with every joint put out, tip first so that each joint's fault is carried by what lies behind it."""
    placed = [straight.STILL] * (len(ends) + 1)
    for k in reversed(range(len(ends))):
        before = root if k == 0 else ends[k - 1][1]
        swing, about_, turn, axis = OUT[k]
        swung = bend.about(about_, swing)
        turned = bend.about(axis, turn)
        middle = before.centre + swung @ (ends[k][0].centre - before.centre)
        here = straight.Placed(turned, middle - turned @ ends[k][0].centre)
        for j in range(k + 1, len(placed)):
            placed[j] = straight.Placed(here.turn @ placed[j].turn, here.turn @ placed[j].shift + here.shift)
    return [(placed[k + 1].carried(front), placed[k + 1].carried(back)) for k, (front, back) in enumerate(ends)], placed


def box(low: tuple[float, float, float], high: tuple[float, float, float]) -> Part:
    """A closed box of twelve triangles, each facing out."""
    (x0, y0, z0), (x1, y1, z1) = low, high
    points = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float64)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    faces = np.array([corner for a, b, c, d in quads for corner in ((a, b, c), (a, c, d))], dtype=np.int64)
    return Part(points, faces)


def dish(apex: tuple[float, float, float], hole: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A hollow end facing +x: a square rim in the plane x = 0, and four triangles running in to an apex behind it.

    With `hole`, the triangle on the animal's left is left out, as a steep
    part of a hollow end is left out of its patch.
    """
    points = np.array([[0.0, -1.0, -1.0], [0.0, 1.0, -1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0], list(apex)])
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    return points, faces[1:] if hole else faces


class TurnTest(unittest.TestCase):
    def test_the_least_turn_takes_one_direction_to_the_other_about_an_axis_square_to_both(self) -> None:
        one, other = chain.unit(np.array([1.0, 2.0, -0.5])), chain.unit(np.array([-0.3, 1.0, 2.0]))
        turn = straight.least(one, other)
        np.testing.assert_allclose(turn @ one, other, atol=1e-12)
        self.assertAlmostEqual(straight.angle(turn), straight.between(one, other))
        # The axis is left where it is by the turn, and is square to both directions.
        axis = chain.unit(np.cross(one, other))
        np.testing.assert_allclose(turn @ axis, axis, atol=1e-12)
        # Any other turn that does it goes farther: this one with a roll about where it ends.
        self.assertGreater(straight.angle(bend.about(other, 20.0) @ turn), straight.angle(turn))

    def test_a_direction_is_left_alone_and_an_opposite_one_refused(self) -> None:
        one = chain.unit(np.array([0.2, -1.0, 0.4]))
        np.testing.assert_array_equal(straight.least(one, 3.0 * one), np.eye(3))
        with self.assertRaisesRegex(ValueError, "no least turn"):
            straight.least(one, -one)

    def test_how_far_a_turn_turns_is_read_back_from_it(self) -> None:
        for degrees in (0.0, 1e-4, 12.5, 90.0, 179.0):
            with self.subTest(degrees=degrees):
                self.assertAlmostEqual(straight.angle(bend.about(np.array([0.3, -0.5, 0.8]), degrees)), degrees, places=9)

    def test_a_share_of_a_turn_is_about_the_same_axis(self) -> None:
        axis = np.array([0.3, -0.5, 0.8])
        whole = bend.about(axis, 40.0)
        np.testing.assert_allclose(straight.part(whole, 0.25), bend.about(axis, 10.0), atol=1e-12)
        np.testing.assert_allclose(straight.part(whole, 0.5) @ straight.part(whole, 0.5), whole, atol=1e-12)
        np.testing.assert_allclose(straight.part(whole, 1.0), whole, atol=1e-12)
        np.testing.assert_array_equal(straight.part(whole, 0.0), np.eye(3))
        np.testing.assert_array_equal(straight.part(np.eye(3), 0.5), np.eye(3))
        with self.assertRaisesRegex(ValueError, "half turn"):
            straight.part(np.diag([1.0, -1.0, -1.0]), 0.5)

    def test_the_degrees_between_two_directions_do_not_hang_on_their_lengths(self) -> None:
        self.assertAlmostEqual(straight.between(np.array([2.0, 0.0, 0.0]), np.array([0.0, 0.0, 5.0])), 90.0)
        self.assertAlmostEqual(straight.between(np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])), 45.0)
        self.assertAlmostEqual(straight.between(UP, -UP), 180.0)


class EndTest(unittest.TestCase):
    def test_a_flat_end_faces_out_of_its_bone_from_its_middle(self) -> None:
        bone = box((-0.3, -0.07, -0.1), (0.0, 0.07, 0.1))
        front, back = np.array([2, 3]), np.array([0, 1])
        for patch, x, way in ((front, 0.0, -BACK), (back, -0.3, BACK)):
            found = straight.face(bone.points, bone.faces, patch)
            np.testing.assert_allclose(found.centre, [x, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(found.normal, way, atol=1e-12)

    def test_an_end_is_what_the_joints_study_finds_it_to_be(self) -> None:
        bone = Part(box((-0.3, -0.07, -0.1), (0.0, 0.07, 0.1)).points @ TILT.T + PLACE, box((0, 0, 0), (1, 1, 1)).faces)
        for way in (TILT @ -BACK, TILT @ BACK):
            theirs = tail.facing(bone, way)
            mine = straight.face(bone.points, bone.faces, theirs.faces)
            np.testing.assert_allclose(mine.centre, theirs.centre, atol=1e-12)
            np.testing.assert_allclose(mine.normal, theirs.normal, atol=1e-12)

    def test_a_patch_of_no_area_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "some area"):
            straight.face(np.zeros((3, 3)), np.array([[0, 1, 2]]), np.array([0]))

    def test_the_edges_of_a_patch_are_those_one_triangle_has_and_no_other(self) -> None:
        _, faces = dish((-0.5, 0.0, 0.0))
        whole = straight.loops(faces, np.arange(4))
        self.assertEqual([run.tolist() for run in whole], [[0, 1, 2, 3]])
        # Two triangles that share no edge have an edge each, joined at the corner they share.
        self.assertEqual([run.tolist() for run in straight.loops(faces, np.array([0, 2]))], [[0, 1, 2, 3, 4]])
        # A closed surface has none.
        cube = box((0, 0, 0), (1, 1, 1))
        self.assertEqual(straight.loops(cube.faces, np.arange(12)), [])
        with self.assertRaisesRegex(ValueError, "no edge"):
            straight.edge(cube.points, cube.faces, np.arange(12), -BACK)

    def test_a_hollow_end_with_a_flat_rim_faces_the_same_way_by_both_measures_wherever_its_hollow_is_deepest(self) -> None:
        # The triangles of a surface, each counted by its area, come to what its edge encloses: the apex has no say.
        for apex in ((-0.5, 0.0, 0.0), (-0.9, 0.6, -0.7)):
            with self.subTest(apex=apex):
                points, faces = dish(apex)
                by_area = straight.face(points, faces, np.arange(4))
                by_edge = straight.edge(points, faces, np.arange(4), -BACK)
                np.testing.assert_allclose(by_area.normal, -BACK, atol=1e-12)
                np.testing.assert_allclose(by_edge.normal, -BACK, atol=1e-12)
                np.testing.assert_allclose(by_edge.centre, np.zeros(3), atol=1e-12)
        # The middle by area lies inside the hollow, and the middle of the edge on the rim.
        self.assertLess(float(straight.face(*dish((-0.5, 0.0, 0.0)), np.arange(4)).centre[0]), 0.0)

    def test_a_part_left_out_of_the_patch_turns_the_one_measure_and_not_the_sheet_on_the_rims_corners(self) -> None:
        points, faces = dish((-0.5, 0.0, 0.0), hole=True)
        by_area = straight.face(points, faces, np.arange(3))
        # What is left has the apex on its edge, so the sheet is laid on five corners that do not lie flat.
        by_edge = straight.edge(points, faces, np.arange(3), -BACK)
        self.assertGreater(straight.between(by_area.normal, -BACK), 5.0)
        self.assertGreater(straight.between(by_area.normal, by_edge.normal), 1.0)
        # The triangle left out lay on the left and faced forward and to the right, so what is left faces more to the left.
        self.assertLess(float(by_area.normal @ RIGHT), 0.0)
        self.assertAlmostEqual(float(by_area.normal @ UP), 0.0)

    def test_the_outer_edge_is_the_one_that_reaches_farthest_across(self) -> None:
        # A flat square plate with a square hole in it, tilted: eight triangles between the two squares.
        outer = [[0.0, -1.0, -1.0], [0.0, 1.0, -1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0]]
        inner = [[-0.2, -0.3, -0.3], [-0.2, 0.3, -0.3], [0.2, 0.3, 0.3], [0.2, -0.3, 0.3]]
        points = np.array(outer + inner)
        faces = np.array([corner for k in range(4) for corner in ((k, (k + 1) % 4, 4 + k), ((k + 1) % 4, 4 + (k + 1) % 4, 4 + k))], dtype=np.int64)
        runs = sorted(run.tolist() for run in straight.loops(faces, np.arange(8)))
        self.assertEqual(runs, [[0, 1, 2, 3], [4, 5, 6, 7]])
        np.testing.assert_allclose(straight.edge(points, faces, np.arange(8), -BACK).normal, -BACK, atol=1e-12)
        np.testing.assert_allclose(straight.edge(points, faces, np.arange(8), BACK).normal, BACK, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "three corners"):
            straight.edge(points[:3], np.array([[0, 1, 1]]), np.array([0]), -BACK)


class MoveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root, self.ends = laid()
        self.out, self.put = put_out(self.root, self.ends)

    def test_a_chain_laid_straight_needs_nothing(self) -> None:
        for one in straight.moves(self.root, self.ends):
            self.assertAlmostEqual(one.swing, 0.0, places=6)
            self.assertAlmostEqual(one.turn, 0.0, places=6)
            self.assertAlmostEqual(one.step, 0.0)
        for here in straight.posed(self.root, self.ends):
            np.testing.assert_allclose(here.turn, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(here.shift, np.zeros(3), atol=1e-12)

    def test_what_each_joint_was_put_out_by_is_what_it_takes_to_set_it(self) -> None:
        found = straight.moves(self.root, self.out)
        for k, (one, (swing, _, turn, _)) in enumerate(zip(found, OUT, strict=True)):
            with self.subTest(joint=k + 1):
                self.assertAlmostEqual(one.swing, abs(swing))
                # The bone behind was carried round with the swing and then turned: the two ends are that far from parallel.
                carried = bend.about(OUT[k][3], turn) @ -BACK
                self.assertAlmostEqual(one.turn, straight.between(carried, -BACK))
                # The middle goes along a chord of the round it was swung on.
                self.assertAlmostEqual(one.step, 2 * GAPS[k] * np.sin(np.radians(abs(swing)) / 2))

    def test_the_rule_brings_the_chain_back_to_where_it_was_laid(self) -> None:
        placed = straight.posed(self.root, self.out)
        np.testing.assert_array_equal(placed[0].turn, np.eye(3))
        np.testing.assert_array_equal(placed[0].shift, np.zeros(3))
        for k, ((front, back), (was_front, was_back)) in enumerate(zip(self.out, self.ends, strict=True)):
            for end, was in ((front, was_front), (back, was_back)):
                moved = placed[k + 1].carried(end)
                np.testing.assert_allclose(moved.centre, was.centre, atol=1e-12)
                np.testing.assert_allclose(moved.normal, was.normal, atol=1e-12)
            # Each bone as a whole is put back, and not only its two ends.
            np.testing.assert_allclose(placed[k + 1].turn @ self.put[k + 1].turn, np.eye(3), atol=1e-12)

    def test_the_gap_between_the_two_middles_is_kept_at_every_share(self) -> None:
        for share in (0.0, 0.25, 0.5, 1.0):
            placed = straight.posed(self.root, self.out, share)
            before = self.root
            for k, (front, back) in enumerate(self.out):
                with self.subTest(share=share, joint=k + 1):
                    self.assertAlmostEqual(float(np.linalg.norm(placed[k + 1].carried(front).centre - before.centre)), GAPS[k])
                before = placed[k + 1].carried(back)

    def test_a_share_of_the_way_leaves_that_share_less_to_do(self) -> None:
        whole = straight.moves(self.root, self.out)
        for share in (0.25, 0.5):
            placed = straight.posed(self.root, self.out, share)
            left = straight.moves(self.root, [(here.carried(front), here.carried(back)) for here, (front, back) in zip(placed[1:], self.out, strict=True)])
            for was, now in zip(whole, left, strict=True):
                self.assertAlmostEqual(now.swing, (1 - share) * was.swing)
                self.assertAlmostEqual(now.turn, (1 - share) * was.turn)

    def test_none_of_the_way_moves_nothing_and_a_share_outside_is_refused(self) -> None:
        for here in straight.posed(self.root, self.out, 0.0):
            np.testing.assert_allclose(here.turn, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(here.shift, np.zeros(3), atol=1e-12)
        for share in (-0.1, 1.1):
            with self.assertRaisesRegex(ValueError, "between none of it and all of it"):
                straight.posed(self.root, self.out, share)

    def test_the_chain_goes_with_its_root_when_it_is_moved_and_turned_as_a_whole(self) -> None:
        there = straight.Placed(TILT, PLACE)
        root = there.carried(self.root)
        out = [(there.carried(front), there.carried(back)) for front, back in self.out]
        placed = straight.posed(root, out)
        for k, ((front, back), (was_front, was_back)) in enumerate(zip(out, self.ends, strict=True)):
            for end, was in ((front, was_front), (back, was_back)):
                moved, wanted = placed[k + 1].carried(end), there.carried(was)
                np.testing.assert_allclose(moved.centre, wanted.centre, atol=1e-12)
                np.testing.assert_allclose(moved.normal, wanted.normal, atol=1e-12)

    def test_a_bone_rolled_about_its_own_line_is_left_rolled(self) -> None:
        # The ends of a rolled bone still face along the chain: the rule sees nothing to set.
        rolled = straight.Placed(bend.about(BACK, 25.0), np.zeros(3))
        ends = [self.ends[0], (rolled.carried(self.ends[1][0]), rolled.carried(self.ends[1][1])), self.ends[2]]
        for here in straight.posed(self.root, ends):
            np.testing.assert_allclose(here.turn, np.eye(3), atol=1e-12)

    def test_a_placing_moves_corners_and_ends_alike(self) -> None:
        there = straight.Placed(TILT, PLACE)
        points = np.array([[0.1, 0.2, 0.3], [-1.0, 0.5, 2.0]])
        np.testing.assert_allclose(there.put(points), points @ TILT.T + PLACE)
        moved = there.carried(chain.Face(points[0], UP))
        np.testing.assert_allclose(moved.centre, TILT @ points[0] + PLACE)
        np.testing.assert_allclose(moved.normal, TILT @ UP)
        np.testing.assert_array_equal(straight.STILL.put(points), points)


class JointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root, self.ends = laid()
        self.out, _ = put_out(self.root, self.ends)
        self.scan = chain.joints(self.root, self.out, UP)
        self.ups = np.array([one.axes[:, 1] for one in self.scan])

    def test_with_nothing_moved_the_joints_are_the_ones_the_chain_has_as_it_lies(self) -> None:
        still = straight.posed(self.root, self.out, 0.0)
        for mine, theirs in zip(straight.jointed(self.root, self.out, still, self.ups), self.scan, strict=True):
            np.testing.assert_allclose(mine.centre, theirs.centre, atol=1e-12)
            np.testing.assert_allclose(mine.axes, theirs.axes, atol=1e-12)
            self.assertAlmostEqual(mine.gap, theirs.gap)
            self.assertAlmostEqual(mine.wedge, theirs.wedge)
            self.assertAlmostEqual(mine.aside, theirs.aside)

    def test_set_all_the_way_every_joint_has_its_ends_parallel_and_in_line_midway_across_its_gap(self) -> None:
        placed = straight.posed(self.root, self.out)
        x = 0.0
        for k, one in enumerate(straight.jointed(self.root, self.out, placed, self.ups)):
            with self.subTest(joint=k + 1):
                self.assertAlmostEqual(one.wedge, 0.0, places=5)
                self.assertAlmostEqual(one.aside, 0.0)
                self.assertAlmostEqual(one.gap, GAPS[k])
                np.testing.assert_allclose(one.centre, [x - GAPS[k] / 2, 0.0, 0.0], atol=1e-12)
                np.testing.assert_allclose(one.axes[:, 0], -BACK, atol=1e-12)
            x -= GAPS[k] + LONG

    def test_a_joints_up_goes_with_the_bone_in_front_where_the_frames_up_would_turn_over(self) -> None:
        # The whole chain behind the root hangs down and back under itself: 120 degrees about the axis across.
        hung = straight.Placed(bend.about(RIGHT, 120.0), np.zeros(3))
        placed = [straight.STILL, *([hung] * len(self.ends))]
        ups = np.array([UP] * len(self.ends))
        found = straight.jointed(self.root, self.ends, placed, ups)
        for k, one in enumerate(found[1:], start=1):
            with self.subTest(joint=k + 1):
                # The joint's up is the bones' own upper side, which now points down and back.
                np.testing.assert_allclose(one.axes[:, 1], hung.turn @ UP, atol=1e-12)
                self.assertLess(float(one.axes[:, 1] @ UP), 0.0)
                # Made from the frame's up, as the joints study makes it, it would be the bones' under side.
                np.testing.assert_allclose(chain.joint(hung.carried(self.ends[k - 1][1]), hung.carried(self.ends[k][0]), one.axes[:, 0], UP).axes[:, 1], -(hung.turn @ UP), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(one.axes)), 1.0)

    def test_a_joints_up_is_not_taken_from_the_bone_behind(self) -> None:
        # The last two bones are rolled about the chain's own line, which moves no end and leaves every end facing as it did.
        rolled = straight.Placed(bend.about(BACK, 40.0), np.zeros(3))
        placed = [straight.STILL, straight.STILL, rolled, rolled]
        found = straight.jointed(self.root, self.ends, placed, np.array([UP] * len(self.ends)))
        # The second joint has an unrolled bone in front of it and a rolled one behind, and the third a rolled one either side.
        np.testing.assert_allclose(found[1].axes[:, 1], UP, atol=1e-12)
        np.testing.assert_allclose(found[2].axes[:, 1], rolled.turn @ UP, atol=1e-12)

    def test_a_placing_and_an_up_are_wanted_for_every_bone(self) -> None:
        with self.assertRaisesRegex(ValueError, "for every bone"):
            straight.jointed(self.root, self.ends, [straight.STILL] * 3, self.ups)
        with self.assertRaisesRegex(ValueError, "for every bone"):
            straight.jointed(self.root, self.ends, [straight.STILL] * 4, self.ups[:2])


class ClosestTest(unittest.TestCase):
    def test_the_least_distance_between_two_sets_of_points_is_found_among_many(self) -> None:
        rng = np.random.default_rng(3)
        mine = rng.random((1300, 3))
        theirs = rng.random((700, 3)) + [2.0, 0.0, 0.0]
        by_hand = min(float(np.linalg.norm(one - theirs, axis=1).min()) for one in mine)
        self.assertAlmostEqual(straight.closest(mine, theirs), by_hand)
        # The nearest pair lies in the last of the lots the points are taken in.
        mine[-1] = theirs[5] + [0.0, 0.0, 1e-3]
        self.assertAlmostEqual(straight.closest(mine, theirs), 1e-3)
        self.assertEqual(straight.closest(theirs[:3], theirs[2:9]), 0.0)


if __name__ == "__main__":
    unittest.main()
