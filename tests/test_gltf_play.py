"""Playing a glTF file by its specification's rules: the arithmetic of `tools/gltf_play.py`.

Every file in these tests is made up here, a few points on two joints,
so that what the rules give can be worked out by hand. Whether Blender
agrees is `just refit-export-check`, which needs Blender.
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
    import gltf_play as player
    import numpy as np

NEEDS = "needs NumPy"
KINDS = {"f": (5126, "<f4"), "B": (5121, "u1"), "H": (5123, "<u2")}
TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}
NO_TYPE = "of no type the file knows, until a test names one"
QUARTER = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))


class Maker:
    """Builds the binary chunk of a made-up file and the accessors that read it."""

    def __init__(self):
        self.binary = bytearray()
        self.doc = {"asset": {"version": "2.0"}, "buffers": [{}], "bufferViews": [], "accessors": [], "nodes": [], "meshes": [], "skins": [], "animations": []}

    def add(self, rows, kind="f", **more):
        held = np.asarray(rows, dtype=KINDS[kind][1])
        held = held.reshape(len(held), -1)
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": held.nbytes})
        self.binary += held.tobytes()
        self.doc["accessors"].append({"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": KINDS[kind][0], "count": len(held), "type": TYPES.get(held.shape[1], NO_TYPE), **more})
        return len(self.doc["accessors"]) - 1

    def model(self):
        self.doc["buffers"][0]["byteLength"] = len(self.binary)
        return player.Model(self.doc, bytes(self.binary))


def moved(translation):
    out = np.eye(4)
    out[:3, 3] = translation
    return out


def two_joints(mesh_node=None, clip=None, weights=None, targets=None):
    """Two joints one above the other, each a unit up from the one before, and three points bound to them.

    The first point is the lower joint's alone, the last the upper one's,
    and the middle one is shared by half. The file writes a matrix column
    after column, so the inverse bind matrices are written transposed.
    """
    made = Maker()
    points = [(0.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 3.0, 0.0)]
    shares = weights or [(1.0, 0.0, 0.0, 0.0), (0.5, 0.5, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)]
    binds = [np.linalg.inv(moved((0, 1, 0))).T.ravel(), np.linalg.inv(moved((0, 2, 0))).T.ravel()]
    part = {"attributes": {"POSITION": made.add(points), "JOINTS_0": made.add([(0, 1, 0, 0)] * 3, "B"), "WEIGHTS_0": made.add(shares)}, "indices": made.add([0, 1, 2], "H")}
    mesh = {"name": "Skin", "primitives": [part]}
    if targets:
        part["targets"] = [{"POSITION": made.add(target)} for target, _ in targets]
        mesh["weights"] = [amount for _, amount in targets]
    made.doc["meshes"].append(mesh)
    made.doc["nodes"] += [
        {"name": "low", "translation": [0, 1, 0], "children": [1]},
        {"name": "high", "translation": [0, 1, 0]},
        {"name": "Skin", "mesh": 0, "skin": 0, **(mesh_node or {})},
    ]
    made.doc["skins"].append({"joints": [0, 1], "inverseBindMatrices": made.add(binds)})
    for name, tracks in (clip or {}).items():
        samplers, channels = [], []
        for node, path, times, values, how in tracks:
            samplers.append({"input": made.add(times), "output": made.add(values), "interpolation": how})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})
        made.doc["animations"].append({"name": name, "samplers": samplers, "channels": channels})
    return made


@unittest.skipUnless(HAVE, NEEDS)
class ColumnTest(unittest.TestCase):
    def test_floats_come_back_as_they_were_written(self):
        made = Maker()
        at = made.add([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
        np.testing.assert_allclose(player.column(made.doc, bytes(made.binary), at), [(1, 2, 3), (4, 5, 6)])

    def test_whole_numbers_stay_whole(self):
        made = Maker()
        at = made.add([(0, 1, 2, 3)], "H")
        self.assertEqual(player.column(made.doc, bytes(made.binary), at).tolist(), [[0, 1, 2, 3]])

    def test_numbers_the_file_calls_normalised_come_back_as_fractions(self):
        made = Maker()
        at = made.add([(255, 0, 51, 0)], "B", normalized=True)
        np.testing.assert_allclose(player.column(made.doc, bytes(made.binary), at), [(1.0, 0.0, 0.2, 0.0)])
        self.assertEqual(player.column(made.doc, bytes(made.binary), at, raw=True).tolist(), [[255, 0, 51, 0]])

    def test_rows_laid_between_other_rows_are_found_by_their_stride(self):
        made = Maker()
        at = made.add([(1.0, 2.0, 3.0, 9.0, 9.0), (4.0, 5.0, 6.0, 9.0, 9.0)])
        made.doc["bufferViews"][0]["byteStride"] = 20
        made.doc["accessors"][at]["type"] = "VEC3"
        np.testing.assert_allclose(player.column(made.doc, bytes(made.binary), at), [(1, 2, 3), (4, 5, 6)])

    def test_a_sparse_accessor_is_refused_rather_than_misread(self):
        made = Maker()
        at = made.add([(1.0, 2.0, 3.0)])
        made.doc["accessors"][at]["sparse"] = {"count": 1}
        with self.assertRaises(ValueError):
            player.column(made.doc, bytes(made.binary), at)


@unittest.skipUnless(HAVE, NEEDS)
class TurnTest(unittest.TestCase):
    def test_no_rotation_turns_nothing(self):
        np.testing.assert_allclose(player.turned(np.array([0.0, 0.0, 0.0, 1.0])), np.eye(3), atol=1e-12)

    def test_a_quarter_turn_about_z_takes_x_to_y(self):
        np.testing.assert_allclose(player.turned(np.array(QUARTER)) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)

    def test_a_rotation_that_is_not_of_unit_length_turns_as_if_it_were(self):
        np.testing.assert_allclose(player.turned(3 * np.array(QUARTER)), player.turned(np.array(QUARTER)), atol=1e-12)

    def test_a_node_is_scaled_then_turned_then_moved(self):
        own = player.composed(np.array([0.0, 0.0, 5.0]), np.array(QUARTER), np.array([2.0, 1.0, 1.0]))
        np.testing.assert_allclose(own @ [1.0, 0.0, 0.0, 1.0], [0.0, 2.0, 5.0, 1.0], atol=1e-12)


@unittest.skipUnless(HAVE, NEEDS)
class ArcTest(unittest.TestCase):
    still = np.array([0.0, 0.0, 0.0, 1.0])
    quarter = np.array(QUARTER)

    def test_part_of_the_way_is_that_part_of_the_angle(self):
        for part in (0.0, 0.25, 0.5, 0.8, 1.0):
            with self.subTest(part=part):
                self.assertAlmostEqual(float(player.apart(self.still, player.arc(self.still, self.quarter, np.array(part)))), part * math.pi / 2, places=12)

    def test_the_short_way_round_is_taken(self):
        np.testing.assert_allclose(
            player.turned(player.arc(self.still, -self.quarter, np.array(0.5))), player.turned(player.arc(self.still, self.quarter, np.array(0.5))), atol=1e-12
        )

    def test_a_quarter_of_the_way_is_not_where_a_straight_blend_is(self):
        """Why the export is compared a quarter of the way between keys: half-way, an arc and a straight blend agree."""
        straight = 0.75 * self.still + 0.25 * self.quarter
        self.assertGreater(float(player.apart(straight, player.arc(self.still, self.quarter, np.array(0.25)))), 0.01)
        halfway = 0.5 * self.still + 0.5 * self.quarter
        self.assertLess(float(player.apart(halfway, player.arc(self.still, self.quarter, np.array(0.5)))), 1e-12)

    def test_two_rotations_that_almost_agree_do_not_divide_by_nothing(self):
        near = np.array([0.0, 0.0, 1e-12, 1.0])
        self.assertTrue(np.isfinite(player.arc(self.still, near, np.array(0.3))).all())

    def test_a_rotation_and_its_negative_are_no_angle_apart(self):
        self.assertAlmostEqual(float(player.apart(self.quarter, -self.quarter)), 0.0, places=12)


@unittest.skipUnless(HAVE, NEEDS)
class BlendedTest(unittest.TestCase):
    times = np.array([1.0, 2.0, 4.0])
    values = np.array([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 4.0, 0.0)])

    def test_before_the_first_key_the_first_is_held(self):
        np.testing.assert_allclose(player.blended(self.times, self.values, 0.0), (0, 0, 0))

    def test_after_the_last_key_the_last_is_held(self):
        np.testing.assert_allclose(player.blended(self.times, self.values, 9.0), (2, 4, 0))

    def test_between_two_keys_a_value_is_blended_by_time(self):
        np.testing.assert_allclose(player.blended(self.times, self.values, 2.5), (2, 1, 0))

    def test_at_a_key_the_key_is_given(self):
        np.testing.assert_allclose(player.blended(self.times, self.values, 2.0), (2, 0, 0))

    def test_a_step_holds_the_earlier_key(self):
        np.testing.assert_allclose(player.blended(self.times, self.values, 3.9, "STEP"), (2, 0, 0))

    def test_a_rotation_is_blended_along_its_arc(self):
        turns = np.array([(0.0, 0.0, 0.0, 1.0), QUARTER])
        found = player.blended(np.array([0.0, 1.0]), turns, 0.25, round_=True)
        self.assertAlmostEqual(float(player.apart(turns[0], found)), math.pi / 8, places=12)

    def test_a_spline_is_refused_rather_than_played_as_a_line(self):
        with self.assertRaises(ValueError):
            player.blended(self.times, self.values, 2.5, "CUBICSPLINE")


@unittest.skipUnless(HAVE, NEEDS)
class ModelTest(unittest.TestCase):
    def test_at_rest_every_point_is_where_the_file_stores_it(self):
        model = two_joints().model()
        np.testing.assert_allclose(model.drawn(2, model.placed())[0], [(0, 1, 0), (0, 2, 0), (0, 3, 0)], atol=1e-12)

    def test_a_child_stands_after_its_parent(self):
        np.testing.assert_allclose(two_joints().model().placed()[1][:3, 3], (0, 2, 0))

    def test_a_point_follows_the_joint_that_holds_it(self):
        clip = {"Bend": [(1, "rotation", [0.0, 1.0], [(0.0, 0.0, 0.0, 1.0), QUARTER], "LINEAR")]}
        model = two_joints(clip=clip).model()
        found = model.drawn(2, model.placed("Bend", 1.0))[0]
        # The upper joint is at (0, 2, 0). A quarter turn about Z takes the point a unit above it to a unit beside it.
        np.testing.assert_allclose(found[2], (-1, 2, 0), atol=1e-6)
        np.testing.assert_allclose(found[0], (0, 1, 0), atol=1e-6)

    def test_a_point_shared_by_two_joints_is_half_way_between_where_each_would_take_it(self):
        clip = {"Bend": [(1, "rotation", [0.0, 1.0], [(0.0, 0.0, 0.0, 1.0), QUARTER], "LINEAR")]}
        model = two_joints(clip=clip).model()
        np.testing.assert_allclose(model.drawn(2, model.placed("Bend", 1.0))[0][1], (0, 2, 0), atol=1e-6)
        clip = {"Rise": [(1, "translation", [0.0, 1.0], [(0.0, 1.0, 0.0), (0.0, 3.0, 0.0)], "LINEAR")]}
        model = two_joints(clip=clip).model()
        np.testing.assert_allclose(model.drawn(2, model.placed("Rise", 1.0))[0], [(0, 1, 0), (0, 3, 0), (0, 5, 0)], atol=1e-6)

    def test_the_node_that_holds_a_skin_does_not_move_it(self):
        model = two_joints(mesh_node={"translation": [9, 9, 9], "scale": [3, 3, 3]}).model()
        np.testing.assert_allclose(model.drawn(2, model.placed())[0], [(0, 1, 0), (0, 2, 0), (0, 3, 0)], atol=1e-12)

    def test_a_turned_child_of_an_unevenly_scaled_parent_is_sheared_as_the_matrices_say(self):
        clip = {"Shear": [
            (0, "scale", [0.0, 1.0], [(1.0, 1.0, 1.0), (2.0, 1.0, 1.0)], "LINEAR"),
            (1, "rotation", [0.0, 1.0], [(0.0, 0.0, 0.0, 1.0), QUARTER], "LINEAR"),
        ]}  # fmt: skip
        model = two_joints(clip=clip).model()
        low = player.composed(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.array([2.0, 1.0, 1.0]))
        high = low @ player.composed(np.array([0.0, 1.0, 0.0]), np.array(QUARTER), np.array([1.0, 1.0, 1.0]))
        want = (high @ np.linalg.inv(moved((0, 2, 0))) @ [0.0, 3.0, 0.0, 1.0])[:3]
        np.testing.assert_allclose(model.drawn(2, model.placed("Shear", 1.0))[0][2], want, atol=1e-6)
        np.testing.assert_allclose(want, (-2, 2, 0), atol=1e-6)

    def test_a_mesh_without_a_skin_goes_where_its_node_does(self):
        made = two_joints(clip={"Rise": [(1, "translation", [0.0, 1.0], [(0.0, 1.0, 0.0), (0.0, 3.0, 0.0)], "LINEAR")]})
        made.doc["meshes"].append({"name": "Eye", "primitives": [{"attributes": {"POSITION": made.add([(0.5, 0.0, 0.0)])}}]})
        made.doc["nodes"].append({"name": "Eye", "mesh": 1, "translation": [0, 0, 1]})
        made.doc["nodes"][1]["children"] = [3]
        model = made.model()
        np.testing.assert_allclose(model.drawn(3, model.placed("Rise", 1.0))[0], [(0.5, 4, 1)], atol=1e-6)

    def test_morph_targets_are_added_before_the_joints_move_a_point(self):
        rise = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        clip = {"Bend": [(1, "rotation", [0.0, 1.0], [(0.0, 0.0, 0.0, 1.0), QUARTER], "LINEAR")]}
        model = two_joints(clip=clip, targets=[(rise, 0.5)]).model()
        # The top point is half a unit higher before the turn, so it ends a unit and a half beside the joint.
        np.testing.assert_allclose(model.drawn(2, model.placed("Bend", 1.0))[0][2], (-1.5, 2, 0), atol=1e-6)
        np.testing.assert_allclose(model.drawn(2, model.placed("Bend", 1.0), morph=np.array([0.0]))[0][2], (-1, 2, 0), atol=1e-6)

    def test_a_clip_is_as_long_as_its_last_key_and_its_keys_are_every_tracks(self):
        clip = {"Both": [
            (0, "translation", [0.0, 2.0], [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0)], "STEP"),
            (1, "rotation", [0.0, 0.5, 1.0], [(0.0, 0.0, 0.0, 1.0)] * 3, "LINEAR"),
        ]}  # fmt: skip
        model = two_joints(clip=clip).model()
        self.assertEqual(model.seconds("Both"), 2.0)
        self.assertEqual(model.keys("Both").tolist(), [0.0, 0.5, 1.0, 2.0])

    def test_joints_and_meshes_are_found_by_name(self):
        model = two_joints().model()
        self.assertEqual(model.joints(0), ["low", "high"])
        self.assertEqual(model.meshes(), {"Skin": 2})

    def test_a_node_placed_by_a_matrix_is_refused(self):
        made = two_joints()
        made.doc["nodes"][0]["matrix"] = np.eye(4).ravel().tolist()
        with self.assertRaises(ValueError):
            made.model()

    def test_nodes_that_are_not_trees_are_refused(self):
        made = two_joints()
        made.doc["nodes"][1]["children"] = [0]
        with self.assertRaises(ValueError):
            made.model()


@unittest.skipUnless(HAVE, NEEDS)
class SurfaceTest(unittest.TestCase):
    square = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
    corners = np.array([(0, 1, 2), (0, 2, 3)])

    def test_points_in_one_place_share_it(self):
        place = player.welded(self.square)
        self.assertEqual(place[1], place[4])
        self.assertEqual(len(set(place.tolist())), 4)

    def test_a_flat_sheet_faces_one_way_everywhere(self):
        place = player.welded(self.square)
        np.testing.assert_allclose(player.smooth(self.square, self.corners, place)[place[:4]], [(0, 0, 1)] * 4, atol=1e-12)

    def test_a_larger_triangle_counts_for_more(self):
        points = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 3.0)])
        corners = np.array([(0, 1, 2), (0, 3, 1)])
        found = player.smooth(points, corners, np.arange(4))[0]
        # The upright triangle is three times the flat one, so the shared corner faces three parts along Y to one along Z.
        np.testing.assert_allclose(found, np.array([0.0, 3.0, 1.0]) / math.sqrt(10), atol=1e-12)

    def test_a_place_no_triangle_uses_faces_nowhere(self):
        self.assertEqual(player.smooth(self.square, self.corners[:1], np.arange(5))[3].tolist(), [0.0, 0.0, 0.0])

    def test_leaning_is_the_angle_between_two_ways(self):
        np.testing.assert_allclose(player.leaning(np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]), np.array([(0.0, 0.0, 2.0), (1.0, 0.0, 0.0)])), [0.0, 90.0], atol=1e-9)

    def test_weight_beyond_the_four_largest_joints_is_what_is_dropped(self):
        shares = np.array([(0.4, 0.3, 0.2, 0.05, 0.05), (0.0, 1.0, 0.0, 0.0, 0.0), (0.2, 0.2, 0.2, 0.2, 0.2)])
        np.testing.assert_allclose(player.dropped(shares), [0.05, 0.0, 0.2], atol=1e-12)
        np.testing.assert_allclose(player.dropped(shares[:, :3]), [0.0, 0.0, 0.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
