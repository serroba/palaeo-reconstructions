"""A skin hung on another skeleton's bones, on made-up bones and a made-up skin of boxes. No deposit and no study is read.

The made-up leg hangs straight, its hip, knee and ankle a metre apart, and
the rig's lies elsewhere, leans and is of other lengths. Each part of the
skin is a box round one of the rig's bones, so once it is hung every
distance between a bone and the skin can be written out by hand.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_skin as tool
from bones import clear, fit, skin
from bones.simm import Array, moved
from bones.table import dump, tidy

# Half as wide as a skin box, half as wide as a bone, and how far along itself, as a share of its length, a skin box goes past each joint.
WIDE, THIN, PAST = 0.19, 0.05, 0.12
FRAMES = 5


def box(low: Any, high: Any) -> tuple[Array, skin.Faces]:
    """A box's eight corners and its twelve triangles, facing out."""
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)
    sides = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return corners, np.array([(a, b, c) for a, b, c, d in sides] + [(a, c, d) for a, b, c, d in sides], dtype=np.int64)


def about(axis: int, degrees: float) -> Array:
    """A turn about one of the three axes, as four by four."""
    turn, one, other = math.radians(degrees), (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(4)
    out[one, one] = out[other, other] = math.cos(turn)
    out[other, one], out[one, other] = math.sin(turn), -math.sin(turn)
    return out


class Laying(unittest.TestCase):
    own = skin.Line(np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 3.0]), np.array([0.0, 5.0, 1.0]))
    onto = skin.Line(np.array([0.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))

    def test_a_bones_own_axes_are_along_it_and_square(self) -> None:
        found = skin.axes(self.own)
        np.testing.assert_allclose(found[:, 0], [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(found[:, 1], [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(found.T @ found, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(found)), 1.0)

    def test_a_bone_with_no_length_or_no_roll_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "some length"):
            skin.axes(skin.Line(np.ones(3), np.ones(3), np.array([0.0, 0.0, 1.0])))
        with self.assertRaisesRegex(ValueError, "nothing of its roll"):
            skin.axes(skin.Line(np.zeros(3), np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])))

    def test_a_bone_is_laid_joint_on_joint_stretched_along_itself_and_no_thicker(self) -> None:
        matrix = skin.laid(self.own, self.onto)
        points = np.array([self.own.start, self.own.end, [1.0, 1.0, 3.5], [1.25, 2.0, 3.0]])
        # Along the bone two metres became three. Half a metre along the folding axis stays half, and a quarter to the third side a quarter.
        np.testing.assert_allclose(moved(points, matrix), [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 0.5, 0.0], [0.0, 0.0, -0.25]], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(matrix[:3, :3])), 1.5)

    def test_a_limb_folds_about_the_axis_that_points_to_the_right(self) -> None:
        for last in ([0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]):
            np.testing.assert_allclose(skin.folding(np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array(last)), [0.0, 0.0, 1.0], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "no folding axis"):
            skin.folding(np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]))
        # A billionth of a metre out of line is no fold either.
        with self.assertRaisesRegex(ValueError, "no folding axis"):
            skin.folding(np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1e-9, 0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "no folding axis"):
            skin.folding(np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.5, 0.5]))

    def test_a_turn_is_found_under_a_stretch(self) -> None:
        turn = about(2, 40.0) @ about(0, -25.0)
        np.testing.assert_allclose(skin.turn_in(turn @ np.diag([1.3, 1.3, 1.3, 1.0])), turn[:3, :3], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(skin.turn_in(np.diag([1.0, 1.0, -2.0, 1.0])))), 1.0)

    def test_a_helper_takes_half_the_fold_and_stays_at_the_joint_of_the_bone_behind(self) -> None:
        joint = np.array([0.0, 1.0, 0.0])
        before, behind = skin.shifted(np.array([5.0, 0.0, 0.0])) @ about(2, 10.0), skin.shifted(np.array([0.0, 0.0, 2.0])) @ about(2, 70.0) @ np.diag([1.0, 1.5, 1.0, 1.0])
        found = skin.between(before, behind, joint)
        np.testing.assert_allclose(found[:3, :3], about(2, 40.0)[:3, :3], atol=1e-12)
        np.testing.assert_allclose(moved(joint[None], found), moved(joint[None], behind), atol=1e-12)


class Mixing(unittest.TestCase):
    def test_shares_are_added_up_for_the_carrier_each_bone_goes_with(self) -> None:
        shares = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]])
        found = skin.gathered(shares, ["a", "b", "c"], {"a": "x", "b": "y", "c": "x"}, ["y", "x"])
        np.testing.assert_allclose(found, [[0.3, 0.7], [0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "one carrier"):
            skin.gathered(shares, ["a", "b", "c"], {"a": "x", "b": "y"}, ["y", "x"])

    def test_a_point_goes_where_its_carriers_take_it_by_their_shares(self) -> None:
        matrices = np.array([skin.shifted(np.array([1.0, 0.0, 0.0])), about(2, 90.0)])
        points = np.array([[2.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
        found = skin.skinned(points, np.array([[1.0, 0.0], [0.0, 1.0], [0.25, 0.75]]), matrices)
        np.testing.assert_allclose(found, [[3.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.75, 1.5, 1.0]], atol=1e-12)

    def test_a_chain_turned_about_its_joints(self) -> None:
        joints = [np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        root = skin.shifted(np.array([0.0, 0.0, 3.0]))
        first, second = skin.turned_about(joints, [about(2, 90.0), about(2, 180.0)], root)
        np.testing.assert_allclose(moved(np.array(joints), first), [[0.0, 2.0, 3.0], [1.0, 2.0, 3.0]], atol=1e-12)
        # The second joint is carried by the first bone, and what lay a metre under it now lies a metre above.
        np.testing.assert_allclose(moved(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), second), [[1.0, 2.0, 3.0], [1.0, 3.0, 3.0]], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "one joint"):
            skin.turned_about(joints, [np.eye(4)], root)


class Surfaces(unittest.TestCase):
    def setUp(self) -> None:
        self.corners, self.faces = box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))

    def test_split_points_are_taken_as_one(self) -> None:
        # Every triangle with three points of its own, and one that comes to nothing once two of them are one.
        points = np.vstack([self.corners[self.faces].reshape(-1, 3), [[9.0, 9.0, 9.0]], self.corners[:1] + 1e-9])
        faces = np.vstack([np.arange(36).reshape(-1, 3), [[0, 36, 37]]])
        first, by = skin.welded(points, faces)
        self.assertEqual((len(first), len(by)), (9, 12))
        self.assertEqual(skin.unmatched(np.arange(36).reshape(-1, 3)), 36)
        self.assertEqual(skin.unmatched(by), 0)
        np.testing.assert_allclose(points[first][by], points[faces[:12]], atol=1e-8)

    def test_sides_no_triangle_meets_are_counted(self) -> None:
        self.assertEqual(skin.unmatched(self.faces), 0)
        self.assertEqual(skin.unmatched(self.faces[1:]), 3)
        # A triangle turned to face in leaves its own three sides and its neighbours' three with no other to run against.
        self.assertEqual(skin.unmatched(np.vstack([self.faces[1:], self.faces[:1, ::-1]])), 6)
        self.assertEqual(skin.unmatched(np.empty((0, 3), dtype=np.int64)), 0)

    def test_a_point_is_gone_round_once_inside_and_not_at_all_outside(self) -> None:
        points = np.array([[0.5, 1.0, 1.5], [0.5, 1.0, 3.5], [0.5, 1.0, -0.5], [1.5, 1.0, 1.5], [0.01, 0.01, 0.01], [40.0, 0.0, 0.0]])
        for cell in (0.03, 0.5, 10.0):
            self.assertEqual(skin.around(points, self.corners, self.faces, cell).tolist(), [1, 0, 0, 0, 1, 0])
        self.assertEqual(skin.around(points[:1], self.corners, self.faces[:, ::-1]).tolist(), [-1])
        self.assertEqual(skin.around(np.empty((0, 3)), self.corners, self.faces).tolist(), [])
        # A few points close together, far inside triangles that reach many squares past them every way.
        few = np.array([[x, y, 1.5] for x in (0.40, 0.45, 0.52) for y in (0.90, 0.97, 1.04)])
        for cell in (0.01, 0.03):
            self.assertEqual(skin.around(few, self.corners, self.faces, cell).tolist(), [1] * 9)
        # Inside two boxes at once.
        other, more = box((0.25, 0.5, 1.0), (0.75, 1.5, 2.0))
        both = np.vstack([self.faces, more + 8])
        self.assertEqual(skin.around(points[[0, 4]], np.vstack([self.corners, other]), both).tolist(), [2, 1])

    def test_a_line_through_corners_and_shared_sides_is_counted_once(self) -> None:
        # A roof whose top corner, ridges and the seam across its floor lie right above and below the points asked.
        corners = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 1.0]])
        faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 2, 1], [0, 3, 2]])
        self.assertEqual(skin.unmatched(faces), 0)
        points = np.array([[1.0, 1.0, 0.5], [0.5, 0.5, 0.25], [1.5, 0.5, 0.25], [1.0, 1.0, -0.5], [0.5, 0.5, -0.5], [1.0, 1.0, 1.5], [0.0, 0.0, -1.0], [2.0, 2.0, -1.0], [1.0, 0.0, -1.0]])
        self.assertEqual(skin.around(points, corners, faces).tolist(), [1, 1, 1, 0, 0, 0, 0, 0, 0])

    def test_the_holes_of_an_open_piece_are_closed_each_by_a_lid(self) -> None:
        # The box without its two ends along the third axis, the first with its rim at 0 and the other at 3.
        ends = self.corners[self.faces][:, :, 2].std(axis=1) == 0
        open_box = self.faces[~ends]
        fans, rims = skin.lids(open_box, len(self.corners))
        self.assertEqual((len(fans), sorted({float(z) for z in self.corners[rim][:, 2]} for rim in rims)), (8, [{0.0}, {3.0}]))
        self.assertEqual([len(rim) for rim in rims], [4, 4])
        closed = np.vstack([open_box, fans])
        self.assertEqual(skin.unmatched(closed), 0)
        points = np.vstack([self.corners, *(self.corners[rim].mean(axis=0) for rim in rims)])
        asked = np.array([[0.5, 1.0, 0.1], [0.5, 1.0, 2.9], [0.2, 0.3, 1.0], [0.5, 1.0, 3.1], [0.5, 1.0, -0.1]])
        self.assertEqual(skin.around(asked, points, closed).tolist(), [1, 1, 1, 0, 0])
        # Two triangles gone that share a corner make one hole, and two that do not make two.
        for gone, holes in (((0, 7), None), ((0, 1), None)):
            left = np.delete(self.faces, gone, axis=0)
            fans, rims = skin.lids(left, len(self.corners))
            shared = len(set(self.faces[gone[0]]) & set(self.faces[gone[1]]))
            self.assertEqual((len(rims), skin.unmatched(np.vstack([left, fans]))), (1 if shared else 2, 0), holes)
        # A skin with no hole needs none.
        fans, rims = skin.lids(self.faces, len(self.corners))
        self.assertEqual((fans.shape, rims), ((0, 3), []))

    def test_it_agrees_with_the_solid_angles(self) -> None:
        drawn = np.random.default_rng(5)
        turn = (about(0, 33.0) @ about(1, 21.0))[:3, :3]
        corners, points = self.corners @ turn.T, (drawn.random((400, 3)) * 4 - 0.5) @ turn.T
        found = skin.around(points, corners, self.faces)
        np.testing.assert_allclose(found, fit.winding(points, corners, self.faces), atol=1e-6)
        self.assertGreater(int(found.sum()), 20)

    def test_how_far_a_point_is_from_a_triangle(self) -> None:
        triangle = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
        points = np.array([[0.5, 0.5, 3.0], [1.0, -2.0, 0.0], [-3.0, -4.0, 0.0], [2.0, 2.0, 1.0], [5.0, 0.0, 4.0], [0.5, 0.5, 0.0]])
        for faces in (triangle, triangle[:, ::-1]):
            np.testing.assert_allclose(skin.from_triangles(points, faces), [3.0, 2.0, 5.0, math.sqrt(3.0), 5.0, 0.0], atol=1e-12)
        # One with no area is a line.
        np.testing.assert_allclose(skin.from_triangles(np.array([[1.0, 1.0, 0.0]]), np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])), [1.0])

    def test_how_far_a_point_is_from_a_surface(self) -> None:
        points = np.array([[0.5, 1.0, 1.4], [0.5, 1.0, 3.5], [2.0, 3.0, 4.0], [-1.0, 1.0, 1.5]])
        np.testing.assert_allclose(skin.off(points, self.corners, self.faces), [0.5, 0.5, math.sqrt(3.0), 1.0], atol=1e-12)
        drawn = np.random.default_rng(6).random((60, 3)) * 5 - 1
        np.testing.assert_allclose(skin.off(drawn, self.corners, self.faces), skin.from_triangles(drawn, self.corners[self.faces]), atol=1e-12)
        self.assertEqual(skin.off(np.empty((0, 3)), self.corners, self.faces).shape, (0,))

    def test_points_are_thinned_to_one_in_each_cube(self) -> None:
        points = np.array([[0.5, 0.5, 0.5], [0.9, 0.1, 0.2], [1.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [0.4, 0.4, 0.4]])
        self.assertEqual(skin.thinned(points, 1.0).tolist(), [0, 2, 3])
        with self.assertRaisesRegex(ValueError, "has a size"):
            skin.thinned(points, 0.0)


# The made-up published leg: where each segment's own nought is with the leg hanging straight, and its bone as a box or, for the toes, a spike.
NOUGHTS = {"thigh": 3.0, "shin": 2.0, "metatarsus": 1.0, "toes": 0.1, "toe_base": 0.1}
BONES = {"thigh": (-0.9, 0.1), "shin": (-0.9, -0.1), "metatarsus": (-0.8, -0.1)}
FILE_HALF, WALK_HALF = 0.1, 0.15
ORDER = ("ground", *(tool.LEGS[side][part] for side in tool.SIDES for part in NOUGHTS), tool.PELVIS)
# Down the rig's right leg from the hip to the tip of the third toe; the left is its mirror image.
RIG = np.array([[0.0, 3.6, 0.6], [0.2, 2.2, 0.6], [0.0, 1.1, 0.6], [0.1, 0.2, 0.6], [0.7, 0.0, 0.6]])


def spike() -> tuple[Array, skin.Faces]:
    """Toes that end in one point, half a metre ahead of their base and a tenth of a metre under it."""
    corners = np.array([[-0.1, -THIN, -THIN], [-0.1, -THIN, THIN], [-0.1, THIN, THIN], [-0.1, THIN, -THIN], [0.5, -0.1, 0.0]])
    return corners, np.array([[0, 1, 2], [0, 2, 3], [1, 0, 4], [2, 1, 4], [3, 2, 4], [0, 3, 4]])


def film() -> dict[str, Any]:
    """The made-up walk: the legs a little farther apart than the file has them, the right swung forward and the left back, each about its own hip, and all of it carried forward and up."""
    rest = np.tile(np.eye(4), (len(ORDER), 1, 1))
    worlds = np.tile(np.eye(4), (FRAMES, len(ORDER), 1, 1))
    for side, sign in zip(tool.SIDES, (1.0, -1.0), strict=True):
        for part, up in NOUGHTS.items():
            k = ORDER.index(tool.LEGS[side][part])
            rest[k, :3, 3] = (0.0, up, sign * FILE_HALF)
            for frame in range(FRAMES):
                swing = skin.shifted(np.array([0.0, 3.0, sign * WALK_HALF])) @ about(2, sign * 8.0 * frame) @ skin.shifted(np.array([0.0, -3.0, 0.0]))
                # The shank and all under it fold back at the knee as well.
                fold = np.eye(4) if part == "thigh" else skin.shifted(np.array([0.0, 2.0, 0.0])) @ about(2, -5.0 * frame) @ skin.shifted(np.array([0.0, -2.0, 0.0]))
                worlds[frame, k] = swing @ fold @ skin.shifted(np.array([0.0, up, 0.0]))
    rest[ORDER.index(tool.PELVIS), :3, 3] = worlds[:, ORDER.index(tool.PELVIS), :3, 3] = (0.0, 3.0, 0.0)
    for frame in range(FRAMES):
        worlds[frame] = skin.shifted(np.array([0.3 * frame, 0.02 * frame, 0.0])) @ worlds[frame]
    down = np.ones((FRAMES, 2), dtype=bool)
    down[2:, 1] = False
    return {"segments": np.array(ORDER), "rest": rest, "walks": np.array([tool.WALK]), f"{tool.WALK}.world": worlds, f"{tool.WALK}.down": down}


def shapes() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for side in tool.SIDES:
        for part, name in tool.LEGS[side].items():
            if part in BONES:
                low, high = BONES[part]
                corners, faces = box((-THIN, low, -THIN), (THIN, high, THIN))
            elif part == "toes":
                corners, faces = spike()
            else:
                continue
            out[f"shape.{name}.corners"], out[f"shape.{name}.faces"] = corners, faces
    for k, name in enumerate(tool.HIPS):
        out[f"shape.{name}.corners"], out[f"shape.{name}.faces"] = box((-0.4 + 0.1 * k, 0.3, -THIN), (-0.35 + 0.1 * k, 0.5, THIN))
    out["marked"] = np.array(clear.marked(film(), [tool.WALK]))
    return out


def adult(wide: float = WIDE, shank: float | None = None, past: float = PAST, ahead: float = 1.0) -> dict[str, Any]:
    """A skin of boxes round the rig's bones, one for each and one for the body, each held whole by its bone; the helpers and the first toe hold a box each inside another."""
    names, heads, tails, points, faces, shares = [], [], [], [], [], []

    def add(name: str, head: Any, tail: Any, piece: tuple[Array, skin.Faces] | None) -> None:
        names.append(name)
        heads.append(head)
        tails.append(tail)
        if piece is not None:
            faces.append(piece[1] + sum(len(one) for one in points))
            points.append(piece[0])
            shares.append((len(names) - 1, len(piece[0])))

    add("DEF-spine", (0.0, 3.6, 0.0), (0.0, 4.6, 0.0), box((-1.0, 3.4, -0.5), (ahead, 4.4, 0.5)))
    for side, sign in zip(tool.SIDES, (1.0, -1.0), strict=True):
        line = RIG * [1.0, 1.0, sign]
        for k, name in enumerate(("DEF-thigh", "DEF-shin", "DEF-metatarsus")):
            add(f"{name}.{side}", line[k], line[k + 1], None)
        add(f"DEF-toe.III.01.{side}", line[3], (line[3] + line[4]) / 2, None)
        add(f"DEF-toe.III.04.{side}", (line[3] + line[4]) / 2, line[4], None)
        for k, part in enumerate(("DEF-thigh", "DEF-shin", "DEF-metatarsus", "DEF-toe.III.01")):
            half = shank if shank is not None and part == "DEF-shin" else wide
            along = line[k + 1] - line[k]
            corners, sides = box((-past, -half, -half), (1.0 + past, half, half))
            square = skin.axes(skin.Line(line[k], line[k + 1], np.array([0.0, 0.0, 1.0])))
            there = line[k] + corners[:, :1] * along + corners[:, 1:2] * square[:, 1] + corners[:, 2:] * square[:, 2]
            faces.append(sides + sum(len(one) for one in points))
            points.append(there)
            shares.append((names.index(f"{part}.{side}"), len(there)))
        for name, k in (("DEF-hip_helper", 0), ("DEF-knee_helper", 1), ("DEF-toe.I.01", 3)):
            add(f"{name}.{side}", line[k], line[k] + [0.0, 0.1, 0.0], box(line[k] - 0.02, line[k] + 0.02))
    held = np.zeros((sum(count for _, count in shares), len(names)))
    first = 0
    for k, count in shares:
        held[first : first + count, k] = 1.0
        first += count
    # The rig's own clip: at rest, and then with the right shank alone pushed into the left one.
    still = np.tile(np.eye(4), (2, len(names), 1, 1))
    still[1, names.index("DEF-shin.R"), 2, 3] = -1.2
    return {
        "points": np.vstack(points),
        "faces": np.vstack(faces),
        "shares": held,
        "bones": np.array(names),
        "heads": np.array(heads, dtype=np.float64),
        "tails": np.array(tails, dtype=np.float64),
        "clip.still": still,
        "study_sha256": np.array("made up"),
    }


class Hanging(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.film, cls.shapes, cls.adult = film(), shapes(), adult()
        cls.hung = tool.hung(cls.adult, cls.film, cls.shapes)
        cls.rest = tool.straight(cls.film)

    def test_each_bone_of_the_rig_goes_with_one_part(self) -> None:
        names = ["DEF-thigh.R", "DEF-shin.L", "DEF-metatarsus.R", "DEF-toe.I.02.L", "DEF-toe.IV.01.L", "DEF-hip_helper.R", "DEF-knee_helper.L", "DEF-spine", "DEF-upper_arm.R", "DEF-tail.003"]
        self.assertEqual(
            list(tool.holds(names).values()), ["thigh.R", "shin.L", "metatarsus.R", "metatarsus.L", "toes.L", "hip.R", "knee.L", "body", "body", "body"]
        )
        self.assertLessEqual(set(tool.holds(names).values()), set(tool.CARRIERS))
        self.assertEqual(len(set(tool.CARRIERS)), 13)

    def test_the_rule_puts_a_joint_half_way_between_two_bones(self) -> None:
        # The thigh bone's top, half way from its foot at 2.1 to the shank's head at 1.9, and from the shank's foot at 1.1 to the metatarsus's head at 0.9.
        for side, sign in zip(tool.SIDES, (1.0, -1.0), strict=True):
            np.testing.assert_allclose(self.hung.there[side][:3], [[0.0, 3.1, sign * WALK_HALF], [0.0, 2.0, sign * WALK_HALF], [0.0, 1.0, sign * WALK_HALF]], atol=1e-9)
            np.testing.assert_allclose(self.hung.there[side][3:], [[0.0, 0.1, sign * WALK_HALF], [0.5, 0.0, sign * WALK_HALF]], atol=1e-9)
            np.testing.assert_allclose(self.hung.centres[side][:, 1], [3.0, 2.0, 1.0, 0.1], atol=1e-12)

    def test_the_legs_hang_as_far_apart_as_the_walk_has_them(self) -> None:
        for side, sign in zip(tool.SIDES, (1.0, -1.0), strict=True):
            for name in tool.LEGS[side].values():
                self.assertAlmostEqual(float(self.rest[ORDER.index(name), 2, 3]), sign * WALK_HALF)
        np.testing.assert_allclose(self.rest[ORDER.index(tool.PELVIS)], self.film["rest"][ORDER.index(tool.PELVIS)])
        np.testing.assert_allclose(self.hung.hips, [1.2, 2 * WALK_HALF], atol=1e-9)

    def test_hung_straight_every_joint_of_the_rig_lies_on_its_own(self) -> None:
        matrices = dict(zip(tool.CARRIERS, self.hung.carried(self.rest), strict=True))
        for side in tool.SIDES:
            for k, part in enumerate(tool.PARTS):
                ends = moved(self.hung.own[side][k : k + 2], matrices[f"{part}.{side}"])
                np.testing.assert_allclose(ends, self.hung.there[side][k : k + 2], atol=1e-9)
                told = self.hung.laid[f"{part}.{side}"]
                self.assertAlmostEqual(told["stretch"], told["bones_m"] / told["rig_m"])
            np.testing.assert_allclose(moved(self.hung.own[side][:1], matrices[f"hip.{side}"]), self.hung.there[side][:1], atol=1e-9)
            np.testing.assert_allclose(moved(self.hung.own[side][1:2], matrices[f"knee.{side}"]), self.hung.there[side][1:2], atol=1e-9)
            # The axis a leg folds about points to the right in the rig and on the published bones.
            for part in tool.PARTS:
                np.testing.assert_allclose(matrices[f"{part}.{side}"][:3, :3] @ [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], atol=1e-9)
        self.assertAlmostEqual(self.hung.laid["thigh.R"]["bones_m"], 1.1)
        self.assertAlmostEqual(self.hung.laid["thigh.R"]["rig_m"], math.hypot(0.2, 1.4))
        # The body is shifted so that the middles between the hips agree, and no more.
        np.testing.assert_allclose(matrices["body"], skin.shifted(np.array([0.0, 3.1 - 3.6, 0.0])), atol=1e-9)

    def test_a_leg_set_out_goes_to_its_own_side_and_the_body_stays(self) -> None:
        world = self.film[f"{tool.WALK}.world"][3]
        near, far = (dict(zip(tool.CARRIERS, self.hung.carried(world, out), strict=True)) for out in (0.0, 0.25))
        for name in tool.CARRIERS:
            by = {"R": 0.25, "L": -0.25}.get(name.rpartition(".")[2], 0.0)
            np.testing.assert_allclose(far[name], skin.shifted(np.array([0.0, 0.0, by])) @ near[name], atol=1e-9)

    def test_each_helper_goes_between_its_own_two_bones(self) -> None:
        found = dict(zip(tool.CARRIERS, self.hung.carried(self.film[f"{tool.WALK}.world"][3]), strict=True))
        for side in tool.SIDES:
            for name, before, behind, k in (("hip", "body", f"thigh.{side}", 0), ("knee", f"thigh.{side}", f"shin.{side}", 1)):
                np.testing.assert_allclose(found[f"{name}.{side}"], skin.between(found[before], found[behind], self.hung.own[side][k]), atol=1e-12)

    def test_a_triangle_between_two_parts_is_of_the_leg_and_of_neither(self) -> None:
        held = [tool.CARRIERS.index(name) for name in ("thigh.R", "thigh.R", "shin.R", "body", "hip.R", "thigh.L")]
        one = replace(self.hung, points=np.zeros((6, 3)), shares=np.eye(len(tool.CARRIERS))[held], faces=np.array([[0, 1, 4], [0, 1, 2], [0, 1, 3], [0, 1, 5]]))
        found = {name: some.tolist() for name, some in tool.sorted_out(one).items() if len(some)}
        self.assertEqual(found, {"leg.R": [[0, 1, 4], [0, 1, 2]], "thighs.R": [[0, 1, 4]]})

    def test_a_hole_in_the_skin_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "not closed"):
            tool.hung({**self.adult, "faces": self.adult["faces"][1:]}, self.film, self.shapes)

    def test_the_triangles_are_sorted_by_who_holds_them(self) -> None:
        faces = tool.sorted_out(self.hung)
        # Each part is a box of twelve triangles; the thigh and shank have their helper's and the foot the first toe's.
        self.assertEqual({name: len(some) for name, some in faces.items()}, {f"{group}.{side}": count for side in "RL" for group, count in (("leg", 84), ("thighs", 24), ("shanks", 24), ("feet", 36))})
        for name, some in faces.items():
            side = 1.0 if name.endswith(".R") else -1.0
            self.assertTrue((self.hung.points[some][..., 2] * side > 0).all())


class Measuring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.film, cls.shapes = film(), shapes()

    def test_a_part_is_asked_against_the_like_part_alone(self) -> None:
        # The right thigh is run through by the left shank and by nothing else.
        corners, faces = box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        at = {"thighs.R": 0.0, "shanks.L": 0.5, "thighs.L": 5.0, "shanks.R": 10.0, "feet.R": 15.0, "feet.L": 20.0}
        points = np.vstack([corners + [by, by / 100, by / 90] for by in at.values()])
        mine = {name: faces + 8 * k for k, name in enumerate(at)}
        whole = {f"leg.{side}": np.vstack([some for name, some in mine.items() if name.endswith(side)]) for side in tool.SIDES}
        found = tool.crossings(points, mine | whole)
        self.assertGreater(found[0], 0)
        self.assertEqual(found[1:], [0, 0, 0])

    def asked(self, **skinny: float) -> tool.Asked:
        return tool.ready(tool.hung(adult(**skinny), self.film, self.shapes), self.shapes)

    def test_bones_wholly_in_the_skin_are_found_in_it_at_every_frame(self) -> None:
        asked = self.asked()
        for world in self.film[f"{tool.WALK}.world"]:
            found = tool.measured(asked, (world, 0.0))
            for side in tool.SIDES:
                for part in tool.PARTS:
                    self.assertEqual((found["outside"][f"{part}.{side}"], found["far"][f"{part}.{side}"], found["where"][f"{part}.{side}"]), (0.0, 0.0, None))

    def test_a_skin_thinner_than_its_bone_lets_all_its_corners_out(self) -> None:
        # The skin round the shank is 6 cm wide and the bone 10, so each corner of the bone is 2 cm out both ways. The skins above and below stop short of them.
        found = tool.measured(self.asked(shank=0.03, past=0.05), (tool.straight(self.film), 0.0))
        self.assertEqual(found["outside"]["shin.R"], 1.0)
        self.assertAlmostEqual(found["far"]["shin.R"], 0.02 * math.sqrt(2.0), places=9)
        self.assertEqual(found["outside"]["thigh.R"], 0.0)

    def test_where_the_farthest_point_is(self) -> None:
        asked = self.asked(shank=0.03, past=0.05)
        k, points = asked.bones["shin.L"]
        rest = tool.straight(self.film)
        found = tool.measured(asked, (rest, 0.0))
        there = moved(points[found["where"]["shin.L"]][None], rest[k])[0]
        np.testing.assert_allclose(np.abs(there - [0.0, 0.0, -WALK_HALF])[[0, 2]], [THIN, THIN], atol=1e-9)
        # A frame before it in which nothing is out.
        none = {**found, "outside": dict.fromkeys(found["outside"], 0.0), "far": dict.fromkeys(found["far"], 0.0), "where": dict.fromkeys(found["where"])}
        rows = tool.summed(asked, rest, [none, found, none], np.ones((3, 2), dtype=bool), 0.0)["outside"]
        self.assertEqual((rows["shin.L"]["frame"], rows["shin.L"]["share"], rows["shin.L"]["farthest_m"]), (2, [0.0, 1.0], found["far"]["shin.L"]))
        np.testing.assert_allclose(rows["shin.L"]["at"], there)
        self.assertEqual((rows["thigh.L"]["frame"], rows["thigh.L"]["at"]), (None, None))

    def test_the_farthest_of_all_the_hip_bones_is_found(self) -> None:
        # The body's skin ends 2 cm behind the front of the last hip bone but one's back, so that one is 2 and 7 cm out and the last 12 and 17.
        count = len(tool.HIPS)
        last = -0.4 + 0.1 * (count - 1)
        asked, rest = self.asked(ahead=last - 0.12), tool.straight(self.film)
        found = tool.measured(asked, (rest, 0.0))
        self.assertEqual(found["outside"]["hips"], 2 / count)
        self.assertAlmostEqual(found["far"]["hips"], 0.17, places=9)
        self.assertAlmostEqual(asked.bones["hips"][1][found["where"]["hips"]][0], last + 0.05)

    def test_a_leg_set_out_takes_its_bones_with_it(self) -> None:
        found = tool.measured(self.asked(), (self.film[f"{tool.WALK}.world"][2], 0.4))
        self.assertEqual(set(found["outside"].values()), {0.0})

    def test_legs_nearer_than_their_skin_is_wide_pass_through_each_other(self) -> None:
        # The middles are 30 cm apart and each skin reaches 19 cm in, so they meet until each leg is set out by 4 cm more.
        asked = self.asked()
        rest = tool.straight(self.film)
        for out, wanted in ((0.0, True), (0.035, True), (0.045, False), (0.3, False)):
            found = tool.through(asked, (rest, out))
            self.assertEqual([count > 0 for count in found], [wanted] * 4, out)
            self.assertEqual(found, tool.measured(asked, (rest, out))["through"])

    def test_the_sole_is_measured_under_the_bones(self) -> None:
        asked, rest = self.asked(), tool.straight(self.film)
        found = tool.measured(asked, (rest, 0.0))
        np.testing.assert_allclose(found["bone"], [0.0, 0.0], atol=1e-9)
        lowest = min(float(skin.skinned(asked.hung.points, asked.hung.shares, asked.hung.carried(rest))[np.unique(asked.faces["feet.R"]), 1].min()), 9.0)
        self.assertAlmostEqual(found["sole"][0], lowest)
        frames = [{**found, "bone": [found["bone"][0], 7.0]}, {**found, "sole": [found["sole"][0] - 0.5, 0.0], "bone": [0.25, 0.0]}]
        row = tool.summed(asked, rest, frames, np.array([[True, False], [True, True]]), 0.0)["sole"]
        np.testing.assert_allclose(row["R"]["thick_m"], [-lowest, 0.75 - lowest], atol=1e-9)
        # The left foot is down in the second frame alone.
        self.assertEqual(row["L"], {"skin_m": [0.0, 0.0], "bones_m": [0.0, 0.0], "thick_m": [0.0, 0.0]})

    def test_nothing_slides_where_the_joints_agree_and_the_hip_slides_where_they_do_not(self) -> None:
        one = tool.hung(adult(), self.film, self.shapes)
        rest, worlds = tool.straight(self.film), self.film[f"{tool.WALK}.world"]
        for row in tool.slides(one, rest[None], rest).values():
            np.testing.assert_allclose(row["slides_m"], [0.0, 0.0], atol=1e-9)
        # The rule's hip is 10 cm over the joint centre, so a leg swung by an angle leaves it by the chord of that angle. The knee and ankle agree.
        found = tool.slides(one, worlds, rest)
        chord = 2 * 0.1 * math.sin(math.radians(8.0 * (FRAMES - 1)) / 2)
        for name in ("thigh.R", "shin.R", "metatarsus.L", "toes.L"):
            np.testing.assert_allclose(found[name]["slides_m"], [0.0, chord], atol=1e-9)

    def test_how_far_a_foot_reaches_to_each_side(self) -> None:
        asked, rest = self.asked(), tool.straight(self.film)
        found = tool.feet(asked.hung, asked.faces, self.shapes, rest)
        for side in tool.SIDES:
            np.testing.assert_allclose(found[side]["skin_m"], [-WIDE, WIDE], atol=1e-9)
            np.testing.assert_allclose(found[side]["bones_m"], [-THIN, THIN], atol=1e-9)
        # It is the toes' base that they are measured from.
        there = {side: places + [[0.0, 0.0, 0.03 * (k == 3)] for k in range(5)] for side, places in asked.hung.there.items()}
        found = tool.feet(replace(asked.hung, there=there), asked.faces, self.shapes, rest)
        np.testing.assert_allclose(found["R"]["skin_m"], [-WIDE - 0.03, WIDE - 0.03], atol=1e-9)

    def test_counting_and_spreading(self) -> None:
        self.assertEqual(tool.counted([[3, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]]), {"any": 2, "thighs": 0, "shanks": 1, "feet": 0})
        self.assertEqual(tool.spread([3.0, -1.0, 2.0]), [-1.0, 3.0])
        self.assertEqual(tool.each(abs, [-1, 2, -3], 1), [1, 2, 3])
        self.assertEqual(tool.each(abs, [-1, 2, -3], 2), [1, 2, 3])


class Whole(unittest.TestCase):
    """The tool from its files to its table and back."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.found, cls.series = tool.study(adult(), film(), shapes())

    def test_the_table_and_the_arrays_agree(self) -> None:
        found, series = self.found, self.series
        self.assertEqual(found["cases"]["as_scanned"]["through"], {"frames": FRAMES, **tool.counted(series["as_scanned.through"].tolist())})
        self.assertEqual(found["cases"]["as_scanned"]["through"]["thighs"], FRAMES)
        self.assertAlmostEqual(found["cases"]["set_out"]["set_out_m"], 0.45)
        self.assertEqual(found["cases"]["set_out"]["through"]["any"], 0)
        self.assertEqual(found["apart"]["rows"][0][1], 1)
        # A leg set out by 5 cm clears the other.
        self.assertEqual(found["apart"]["clear"], {"each_leg_out_m": 0.05, "frames": FRAMES, "any": 0, "thighs": 0, "shanks": 0, "feet": 0})
        self.assertEqual(found["artist"]["still"]["through"], {"frames": 2, "any": 1, "thighs": 0, "shanks": 1, "feet": 0})
        for side in tool.SIDES:
            np.testing.assert_allclose([found["joints"][side][name]["apart_m"] for name in tool.JOINTS], [0.1, 0.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(found["artist"]["still"]["toe_bases_apart_m"], [1.2, 1.2])
        np.testing.assert_allclose(series["out"], [0.0, 0.45, 0.05], atol=1e-9)
        one = tool.hung(adult(), film(), shapes())
        world = film()[f"{tool.WALK}.world"][2]
        for name, out in zip(series["cases"], series["out"], strict=True):
            np.testing.assert_allclose(series[f"{name}.carried"][2], one.carried(world, float(out)), atol=1e-9)

    def test_the_arrays_say_what_each_carrier_goes_with(self) -> None:
        series = self.series
        rows = {str(name): (str(a), str(b), str(c)) for name, a, b, c in zip(series["carriers"], series["follows"], series["before"], series["behind"], strict=True)}
        self.assertEqual(rows["body"], ("pelvis", "", ""))
        self.assertEqual(rows["shin.L"], ("tibiotarsus_L", "", ""))
        self.assertEqual(rows["hip.R"], ("", "body", "thigh.R"))
        self.assertEqual(rows["knee.L"], ("", "thigh.L", "shin.L"))
        world = dict(zip(ORDER, film()[f"{tool.WALK}.world"][2], strict=True))
        for k, name in enumerate(rows):
            wanted = world[rows[name][0]] @ series["onto"][k] if rows[name][0] else None
            if wanted is None:
                np.testing.assert_allclose(series["onto"][k], np.eye(4))
            else:
                np.testing.assert_allclose(series["as_scanned.carried"][2, k], wanted, atol=1e-9)
        lines = dict(zip(rows, series["lines"], strict=True))
        np.testing.assert_allclose(lines["shin.R"], RIG[1:3])
        np.testing.assert_allclose(lines["knee.R"][0], RIG[1])
        np.testing.assert_allclose(lines["body"][0], [0.0, 3.6, 0.0], atol=1e-12)

    def test_the_legs_are_clear_when_no_part_of_them_meets(self) -> None:
        # The thighs clear from the start and the feet at 0.2 m.
        with mock.patch.object(tool, "through", side_effect=lambda _, job: [3, 0, 0, 3] if job[1] < 0.19 else [0, 0, 0, 0]):
            found, _ = tool.study(adult(), film(), shapes())
        self.assertEqual(found["apart"]["clear"]["each_leg_out_m"], 0.2)

    def test_legs_that_never_clear_are_refused(self) -> None:
        with mock.patch.object(tool, "SET_OUT", (0.0, 0.01)), self.assertRaisesRegex(SystemExit, "however far"):
            tool.study(adult(), film(), shapes())

    def run_on(self, folder: Path, *more: str) -> str:
        told = io.StringIO()
        asked = [f"--{name}={folder / file}" for name, file in (("adult", "adult.npz"), ("film", "film.npz"), ("shapes", "shapes.npz"), ("walked", "walk.json"), ("cleared", "clear.json"), ("out", "out/skin.json"), ("worn", "worn/worn.npz"))]
        with contextlib.redirect_stdout(told):
            tool.main([*asked, "--jobs=1", *more])
        return told.getvalue()

    def test_it_writes_its_table_and_holds_a_saved_one_to_it(self) -> None:
        kept = {key: "made up" for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "adult.npz", **adult())
            np.savez(folder / "film.npz", **film())
            np.savez(folder / "shapes.npz", **shapes())
            walked = {"version": "v11", "cases": {tool.CASE: {"hips_m": 2 * WALK_HALF}}}
            cleared = {"version": "v12", "source": {"leg": kept, "poses": {"sha256_of_matrices": str(shapes()["marked"])}}}
            (folder / "walk.json").write_text(json.dumps(walked), encoding="utf-8")
            (folder / "clear.json").write_text(json.dumps(cleared), encoding="utf-8")
            with mock.patch.object(tool, "study", return_value=(self.found, self.series)):
                said = self.run_on(folder)
                self.assertIn(f"in {FRAMES} of {FRAMES} frames with the hips as scanned and in 0 with each leg 0.450 m farther out", said)
                table = json.loads((folder / "out" / "skin.json").read_text(encoding="utf-8"))
                self.assertEqual(table["cases"], json.loads(dump(tidy(self.found["cases"], tool.WRITTEN))))
                self.assertEqual((table["version"], table["source"]["adult"]["sha256"], table["source"]["leg"]), (tool.VERSION, "made up", kept))
                with np.load(folder / "worn" / "worn.npz", allow_pickle=False) as worn:
                    self.assertEqual(sorted(worn.files), sorted([*self.series, "marked"]))
                # Written another way, so that writing it again would show.
                kept_text = json.dumps(table)
                (folder / "out" / "skin.json").write_text(kept_text, encoding="utf-8")
                self.assertIn("agrees with skin.json", self.run_on(folder, "--verify"))
                self.assertEqual((folder / "out" / "skin.json").read_text(encoding="utf-8"), kept_text)
                table["hips"]["rig_m"] += 1e-3
                (folder / "out" / "skin.json").write_text(json.dumps(table), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "not what was found: hips.rig_m"):
                    self.run_on(folder, "--verify")
                (folder / "walk.json").write_text(json.dumps({**walked, "cases": {tool.CASE: {"hips_m": 0.31}}}), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "as wide as the walking study"):
                    self.run_on(folder)
                cleared["source"]["poses"]["sha256_of_matrices"] = "another"
                (folder / "clear.json").write_text(json.dumps(cleared), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "not the ones the clearance study measured"):
                    self.run_on(folder)


if __name__ == "__main__":
    unittest.main()
