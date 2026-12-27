"""The readers for published bones: a SIMM model's bones and joints, and a scan split into its parts."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_inventory as inventory
from bones import parts, simm

BONE = """NORM_ASCII
4 4
0.000000 1.000000 -2.000000 0.000000 0.000000 1.000000
0.0 0.0 0.0 0 0 1
1.0 0.0 0.0 0 0 1
0.0 -2.0 0.0 0 0 1
0.0 0.0 1.0 0 0 1
3 0 1 2
3 0 1 3
3 0 2 3
3 1 2 3
"""

# A made-up leg: a shin on the ground, a thigh on the shin and a hip on the thigh, with a second thigh hung from the hip.
JOINTS = """/* made by hand */
name Made-up leg

beginsegment ground
endsegment

beginsegment shin
bone shin.asc
mass 2.5
endsegment

beginsegment thigh
bone thigh.asc
bone kneecap.asc none
endsegment

beginsegment hips
endsegment

beginsegment thigh_L
endsegment

beginjoint ankle
segments ground shin
order t r1 r2 r3
axis1 1.0 0.0 0.0
axis2 0.0 1.0 0.0
axis3 0.0 0.0 1.0
tx constant 0.5
ty constant 0.0
tz constant 0.0
r1 constant 0.0
r2 constant 0.0
r3 function f1(ankle_angle)
endjoint

beginjoint knee
segments shin thigh
order r3 r1 r2 t
axis1 1.0 0.0 0.0
axis2 0.0 1.0 0.0
axis3 0.0 0.0 1.0
tx constant 0.0
ty constant 2.0 /* the thigh's length */
tz constant 0.0
r1 constant 0.0
r2 constant 0.0
r3 function f1(knee_angle)
endjoint

beginjoint hip
segments thigh hips
order r3 r1 r2 t
axis1 1.0 0.0 0.0
axis2 0.0 1.0 0.0
axis3 0.0 0.0 1.0
tx constant 0.0
ty constant 0.0
tz constant -0.25
r1 constant 0.0
r2 constant 0.0
r3 constant 0.0
endjoint

beginjoint hip_L
segments thigh_L hips
order r3 r1 r2 t
axis1 1.0 0.0 0.0
axis2 0.0 1.0 0.0
axis3 0.0 0.0 1.0
tx constant 0.0
ty constant 0.0
tz constant 0.25
r1 constant 0.0
r2 constant 0.0
r3 function f2(hip_L_angle)
endjoint

begingencoord ankle_angle
range -90.0 0.0
endgencoord

begingencoord knee_angle
range -10.0 90.0
endgencoord

begingencoord hip_L_angle
range 10.0 45.0
endgencoord

beginnaturalcubicspline f1
(-360.0,-360.0)
( 360.0, 360.0)
endnaturalcubicspline

beginnaturalcubicspline f2
( -45.0,  45.0)
(  45.0, -45.0)
endnaturalcubicspline
"""


def at(matrix: np.ndarray, point: tuple[float, float, float]) -> np.ndarray:
    return simm.moved(np.array([point], dtype=np.float64), matrix)[0]


class BoneFileTest(unittest.TestCase):
    def test_a_bone_file_gives_its_corners_and_faces(self) -> None:
        mesh = simm.read_bone(BONE.replace("\n", "\r\n"))
        self.assertEqual(mesh.points.shape, (4, 3))
        self.assertEqual(mesh.points[2].tolist(), [0.0, -2.0, 0.0])
        self.assertEqual(mesh.faces, ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)))

    def test_a_file_that_is_not_what_it_says_is_refused(self) -> None:
        for broken, why in (
            (BONE.replace("NORM_ASCII", "solid"), "does not begin NORM_ASCII"),
            (BONE.replace("3 1 2 3\n", ""), "ends early"),
            (BONE.replace("3 1 2 3", "3 1 2 4"), "names a corner"),
            (BONE.replace("3 1 2 3", "4 1 2 3"), "says 4 corners and lists 3"),
            (BONE.replace("-2.000000 0.000000 0.000000 1.000000", "-2.000000 0.000000 0.000000 1.500000"), "own box"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                simm.read_bone(broken)


class JointFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = simm.read_joints(JOINTS)

    def test_the_file_gives_segments_joints_coordinates_and_functions(self) -> None:
        model = self.model
        self.assertEqual(model.name, "Made-up leg")
        self.assertEqual(list(model.segments), ["ground", "shin", "thigh", "hips", "thigh_L"])
        self.assertEqual(model.segments["thigh"].bones, ("thigh.asc", "kneecap.asc"))
        self.assertEqual(model.segments["shin"].mass, 2.5)
        self.assertEqual([(joint.name, joint.parent, joint.child) for joint in model.joints], [("ankle", "ground", "shin"), ("knee", "shin", "thigh"), ("hip", "thigh", "hips"), ("hip_L", "thigh_L", "hips")])
        knee = model.joints[1]
        self.assertEqual(knee.order, ("r3", "r1", "r2", "t"))
        self.assertEqual(knee.moves["ty"], simm.Move(constant=2.0))
        self.assertEqual(knee.moves["r3"], simm.Move(function="f1", coordinate="knee_angle"))
        self.assertEqual((model.coordinates["knee_angle"].low, model.coordinates["knee_angle"].high, model.coordinates["knee_angle"].default), (-10.0, 90.0, 0.0))
        # A coordinate whose range leaves zero out starts at the end of its range nearest zero.
        self.assertEqual(model.coordinates["hip_L_angle"].default, 10.0)
        self.assertEqual(model.functions["f2"], ((-45.0, 45.0), (45.0, -45.0)))

    def test_a_joint_that_names_what_the_file_lacks_is_refused(self) -> None:
        for broken, why in (
            (JOINTS.replace("r3 function f1(knee_angle)", "r3 function f9(knee_angle)"), "does not define"),
            (JOINTS.replace("r3 function f1(knee_angle)", "r3 function f1(elbow)"), "does not define"),
            (JOINTS.replace("segments shin thigh", "segments shin wing"), "which is no segment"),
            (JOINTS.replace("order r3 r1 r2 t\naxis1 1.0 0.0 0.0\naxis2 0.0 1.0 0.0\naxis3 0.0 0.0 1.0\ntx constant 0.0\nty constant 2.0", "order r3 r1 t\naxis1 1.0 0.0 0.0\naxis2 0.0 1.0 0.0\naxis3 0.0 0.0 1.0\ntx constant 0.0\nty constant 2.0"), "has the order"),
            (JOINTS.replace("ty constant 2.0 /* the thigh's length */\n", ""), "does not give ty"),
            (JOINTS.replace("r3 function f1(knee_angle)", "r3 spline f1"), "neither a constant nor a function"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                simm.read_joints(broken)

    def test_with_every_coordinate_at_rest_each_segment_stands_at_its_joints_translation(self) -> None:
        world = simm.placed(self.model, {"hip_L_angle": 10.0})
        np.testing.assert_allclose(world["shin"][:3, 3], (0.5, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(world["thigh"][:3, 3], (0.5, 2.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(world["hips"][:3, 3], (0.5, 2.0, -0.25), atol=1e-12)

    def test_a_turn_is_counter_clockwise_seen_down_its_axis(self) -> None:
        np.testing.assert_allclose(at(simm.turn((0, 0, 1), 90), (1, 0, 0)), (0, 1, 0), atol=1e-12)
        np.testing.assert_allclose(at(simm.turn((0, 0, 2), 90), (1, 0, 0)), (0, 1, 0), atol=1e-12)
        np.testing.assert_allclose(at(simm.turn((1, 0, 0), 90), (0, 1, 0)), (0, 0, 1), atol=1e-12)

    def test_a_joints_centre_keeps_its_place_in_both_segments_at_every_angle(self) -> None:
        knee = self.model.joints[1]
        for angle in (-10.0, 0.0, 35.0, 90.0):
            with self.subTest(angle=angle):
                world = simm.placed(self.model, {"knee_angle": angle, "ankle_angle": -20.0})
                centre = simm.centre(self.model, knee, world)
                # In the shin it is the shin's origin, and in the thigh the point one thigh's length below the hip.
                np.testing.assert_allclose(centre, at(world["shin"], (0, 0, 0)), atol=1e-12)
                np.testing.assert_allclose(centre, at(world["thigh"], (0, -2.0, 0)), atol=1e-12)
        # A knee bent a right angle lays the thigh back along the ground's -X.
        world = simm.placed(self.model, {"knee_angle": 90.0})
        np.testing.assert_allclose(world["thigh"][:3, 3], (0.5 - 2.0, 0.0, 0.0), atol=1e-12)

    def test_a_joint_that_translates_first_turns_about_where_it_was_carried_to(self) -> None:
        ankle = self.model.joints[0]
        for angle in (-90.0, -30.0, 0.0):
            world = simm.placed(self.model, {"ankle_angle": angle})
            np.testing.assert_allclose(simm.centre(self.model, ankle, world), (0.5, 0.0, 0.0), atol=1e-12)
        mixed = simm.Joint("mixed", "ground", "shin", ("r1", "t", "r2", "r3"), ankle.axes, ankle.moves)
        with self.assertRaisesRegex(ValueError, "no one centre"):
            simm.centre(self.model, mixed, simm.placed(self.model))

    def test_a_segment_reached_against_its_joint_is_placed_by_the_joint_turned_round(self) -> None:
        world = simm.placed(self.model, {"hip_L_angle": 10.0})
        # The left thigh is the parent of the hips, which are already placed: its origin lies half a metre to the left.
        centre = simm.centre(self.model, self.model.joints[3], world)
        np.testing.assert_allclose(centre, at(world["thigh_L"], (0, 0, 0)), atol=1e-12)
        np.testing.assert_allclose(centre, at(world["hips"], (0, 0, -0.25)), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(centre - simm.centre(self.model, self.model.joints[2], world))), 0.5)
        # f2 turns the coordinate round: +10 on the coordinate is -10 about the axis.
        self.assertAlmostEqual(simm.value(self.model, self.model.joints[3].moves["r3"], {"hip_L_angle": 10.0}), -10.0)

    def test_a_value_outside_the_range_its_authors_gave_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside the range"):
            simm.placed(self.model, {"knee_angle": 120.0})
        with self.assertRaisesRegex(ValueError, "is no coordinate"):
            simm.placed(self.model, {"elbow": 1.0})
        with self.assertRaisesRegex(ValueError, "is no segment"):
            simm.placed(self.model, root="floor")

    def test_only_a_straight_line_function_is_read(self) -> None:
        curved = simm.read_joints(JOINTS.replace("( 360.0, 360.0)\n", "( 0.0, 10.0)\n( 360.0, 360.0)\n"))
        with self.assertRaisesRegex(ValueError, "only a straight line"):
            simm.placed(curved)


def tetrahedron(at_: tuple[float, float, float], size: float = 1.0) -> np.ndarray:
    corners = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float64) * size + at_
    return corners[np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])]


def stl(triangles: np.ndarray) -> bytes:
    records = np.zeros(len(triangles), dtype=parts.RECORD)
    records["corners"] = triangles
    return b"made by hand".ljust(80) + len(triangles).to_bytes(4, "little") + records.tobytes()


class ScanTest(unittest.TestCase):
    def test_a_binary_stl_gives_its_triangles_and_a_wrong_length_is_refused(self) -> None:
        soup = np.concatenate([tetrahedron((0, 0, 0)), tetrahedron((5, 0, 0), 2.0)])
        np.testing.assert_allclose(parts.read_stl(stl(soup)), soup)
        with self.assertRaisesRegex(ValueError, "not a binary STL"):
            parts.read_stl(stl(soup)[:-1])
        with self.assertRaisesRegex(ValueError, "too short"):
            parts.read_stl(b"solid")

    def test_surfaces_that_touch_nowhere_come_apart_largest_first(self) -> None:
        big = np.concatenate([tetrahedron((5, 0, 0)), tetrahedron((5, 0, 0)) * (1, 1, -1)])
        found = parts.split(np.concatenate([tetrahedron((0, 0, 0)), big]))
        self.assertEqual([len(part.points) for part in found], [5, 4])
        self.assertEqual(found[1].centre.tolist(), [0.5, 0.5, 0.5])
        self.assertEqual(found[1].size.tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(found[1].faces.shape, (4, 3))
        self.assertEqual(sorted(set(found[1].faces.ravel().tolist())), [0, 1, 2, 3])
        self.assertTrue(parts.closed(found[1]))
        # Two tetrahedra back to back share a face twice over, so that edge has four triangles.
        self.assertFalse(parts.closed(found[0]))
        self.assertFalse(parts.closed(parts.split(tetrahedron((0, 0, 0))[:3])[0]))
        with self.assertRaisesRegex(ValueError, "rows of three points"):
            parts.split(np.zeros((4, 3)))

    def test_two_rows_that_draw_together_are_followed_from_where_they_are_far_apart(self) -> None:
        place = np.arange(40, dtype=np.float64)
        upper = np.arange(40) % 2 == 0
        # The upper row falls from 10 to meet a lower row that rises from 0, and runs on alone past its end.
        height = np.where(upper, 10.0 - 0.22 * place, 0.02 * place)
        height[36:] = 10.0 - 0.22 * place[36:]
        upper[36:] = True
        shuffled = np.random.default_rng(3).permutation(40)
        found = parts.rows(place[shuffled], height[shuffled])
        self.assertEqual(found.tolist(), upper[shuffled].tolist())
        # Taken by height alone, the far end of the upper row would be put with the lower.
        self.assertLess(height[39], height[1:36:2].max() + 1.0)
        with self.assertRaisesRegex(ValueError, "do not fall into two rows"):
            parts.rows(place, np.where(np.arange(40) == 0, 10.0, 0.0))
        with self.assertRaisesRegex(ValueError, "too few parts"):
            parts.rows(place[:5], height[:5])

    def test_two_rows_that_droop_faster_than_they_are_apart_are_followed_by_their_slope(self) -> None:
        place = np.arange(40, dtype=np.float64)
        upper = np.arange(40) % 2 == 0
        # Level and ten apart near the hip, then both fall away together, at last by more a bone than the rows are apart.
        droop = 0.15 * np.clip(place - 7.0, 0.0, None) ** 2
        height = np.where(upper, 10.0, 0.0) - droop
        self.assertEqual(parts.rows(place, height).tolist(), upper.tolist())
        # By the last bone of a row alone, a bone of the upper row would be put with the lower: it lies nearer the lower row's last.
        self.assertLess(abs(height[38] - height[37]), abs(height[38] - height[36]))

    def test_a_line_through_parts_is_measured_along_its_bends(self) -> None:
        def at(*where: float) -> parts.Part:
            return parts.Part(np.array([where, where], dtype=np.float64), np.zeros((0, 3), dtype=np.int64))

        self.assertAlmostEqual(parts.strung([at(0, 0, 0), at(3, 4, 0), at(3, 0, 0)]), 9.0)

    def test_a_tail_is_its_largest_part_and_two_rows_in_order_from_it(self) -> None:
        hip = np.concatenate([tetrahedron((10, 0, 0), 3.0), tetrahedron((10, 0, 0), 3.0) * (1, 1, -1) + (0, 0, 0)])
        pieces = [hip]
        for k in range(10):
            pieces.append(tetrahedron((8.0 - k, 2.0 - 0.1 * k, 0), 0.5))
            pieces.append(tetrahedron((8.5 - k, 0.0, 0), 0.3))
        mixed = [pieces[k] for k in np.random.default_rng(5).permutation(len(pieces))]
        found = parts.tail(parts.split(np.concatenate(mixed)), up=1)
        self.assertEqual((found.along, found.back), (0, -1.0))
        self.assertEqual(len(found.hip.points), 5)
        self.assertEqual([round(float(part.centre[0]), 2) for part in found.vertebrae], [round(8.25 - k, 2) for k in range(10)])
        self.assertEqual([round(float(part.centre[0]), 2) for part in found.chevrons], [round(8.65 - k, 2) for k in range(10)])
        self.assertAlmostEqual(parts.strung(found.vertebrae), 9 * float(np.hypot(1.0, 0.1)))
        with self.assertRaisesRegex(ValueError, "axis given as up"):
            parts.tail(parts.split(np.concatenate(mixed)), up=0)
        with self.assertRaisesRegex(ValueError, "too few parts"):
            parts.tail(parts.split(np.concatenate(pieces[:5])), up=1)


class InventoryTest(unittest.TestCase):
    def test_an_archive_that_is_not_the_one_read_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as made:
            path = Path(made) / "other.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("readme.txt", "another archive")
            with self.assertRaisesRegex(SystemExit, "is not the archive this study read"):
                inventory.checked(path, inventory.LEG)

    def test_a_stand_in_is_told_from_a_bone_by_its_faces(self) -> None:
        self.assertEqual(inventory.kind(simm.read_bone(BONE)), "bone")
        self.assertEqual(inventory.kind(simm.Mesh(np.zeros((4, 3)), ((0, 1, 2, 3),))), "stand-in")
        self.assertEqual(inventory.surfaces(simm.read_bone(BONE)), 1)

    def test_a_mirrored_bone_is_known_whatever_order_its_corners_come_in(self) -> None:
        right = np.random.default_rng(7).normal(size=(50, 3))
        left = (right * (1, 1, -1))[np.random.default_rng(8).permutation(50)]
        self.assertTrue(inventory.same_corners(right * (1, 1, -1), left))
        self.assertFalse(inventory.same_corners(right, left))
        self.assertFalse(inventory.same_corners(right * (1, 1, -1), left + (0, 0, 1e-4)))
        self.assertFalse(inventory.same_corners(right[:49] * (1, 1, -1), left))

    def test_the_scans_axes_are_turned_without_mirroring(self) -> None:
        turned = inventory.turned(np.array([[1000.0, 2000.0, 3000.0]]))
        self.assertEqual(turned.tolist(), [[2.0, 3.0, 1.0]])
        frame = np.eye(3)[:, list(inventory.SCAN_AXES)]
        self.assertAlmostEqual(float(np.linalg.det(frame)), 1.0)

    def test_two_tables_are_compared_entry_by_entry(self) -> None:
        self.assertIsNone(inventory.differing({"a": [1, {"b": 2.5}]}, {"a": [1, {"b": 2.5}]}))
        self.assertEqual(inventory.differing({"a": [1, {"b": 2.5}]}, {"a": [1, {"b": 2.6}]}), "a.1.b: 2.5 for 2.6")
        self.assertEqual(inventory.differing({"a": 1}, {"a": 1, "c": 2}), "c: only in one")
        self.assertEqual(inventory.differing({"a": [1, 2]}, {"a": [1]}), "a: [1, 2] for [1]")

    def test_the_legs_lengths_are_set_beside_the_hulls(self) -> None:
        found = {"joint_to_joint": {"thigh": 1.0, "shank": 2.0, "metatarsus": 0.5}, "rule_on_bones": {"thigh": 1.2, "shank": 1.9}, "across": {"hips_apart": 0.2}}
        hulls = {"lengths": {"thigh": 1.1, "shank": 1.8, "metatarsus": 0.6}, "widths": {"hip_apart": 0.7}}
        beside = inventory.beside(found, hulls)
        self.assertAlmostEqual(beside["thigh"]["rule_over_joints"], 1.2)
        self.assertAlmostEqual(beside["shank"]["hulls_over_joints"], 0.9)
        self.assertAlmostEqual(beside["thigh"]["hulls_over_rule"], 1.1 / 1.2)
        self.assertAlmostEqual(beside["hip_to_ankle"]["hulls"], 2.9)
        self.assertAlmostEqual(beside["hip_to_ankle"]["hulls_over_joints"], 2.9 / 3.0)
        self.assertAlmostEqual(beside["knee_below_hip"]["hulls_lower_by"], 0.1)
        self.assertAlmostEqual(beside["thigh_over_shank"]["joint_to_joint"], 0.5)
        self.assertAlmostEqual(beside["thigh_over_shank"]["rule_on_bones"], 1.2 / 1.9)
        self.assertAlmostEqual(beside["thigh_over_shank"]["hulls"], 1.1 / 1.8)
        self.assertEqual(beside["metatarsus"], {"joint_to_joint": 0.5, "hulls": 0.6, "hulls_over_joints": 1.2})
        self.assertEqual(beside["hips_apart"], {"model": 0.2, "hulls": 0.7})

    def test_the_tool_needs_both_archives(self) -> None:
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            inventory.main(["--leg", "missing.zip"])


if __name__ == "__main__":
    unittest.main()
