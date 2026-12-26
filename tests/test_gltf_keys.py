"""Thinning a glTF file's keys: the arithmetic of `tools/gltf_keys.py`.

Every clip in these tests is made up here, a few keys on one or two
joints, so that which keys a viewer's blend gives back can be worked out
by hand. Whether Blender writes and reads such a file is
`just export-keys-check`, which needs Blender.
"""

import copy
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
    import candidate
    import gltf_keys as keys
    import gltf_play as player
    import numpy as np

NEEDS = "needs NumPy"
TYPES = {1: "SCALAR", 3: "VEC3", 4: "VEC4"}
STEP = 1 / 120


def about_z(angle):
    """A turn about Z as a file writes one: x, y, z, w."""
    return (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))


class Maker:
    """Builds the binary chunk of a made-up file and the accessors that read it."""

    def __init__(self):
        self.binary = bytearray()
        self.doc = {"asset": {"version": "2.0"}, "buffers": [{}], "bufferViews": [], "accessors": [], "nodes": [{"name": "low", "children": [1]}, {"name": "high"}], "meshes": [], "animations": []}

    def add(self, rows, **more):
        held = np.asarray(rows, dtype="<f4")
        held = held.reshape(len(held), -1)
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": held.nbytes})
        self.binary += held.tobytes()
        self.doc["accessors"].append({"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": 5126, "count": len(held), "type": TYPES[held.shape[1]], **more})
        return len(self.doc["accessors"]) - 1

    def clip(self, name, tracks):
        samplers, channels = [], []
        for node, path, times, values, how in tracks:
            # A file says the first and the last of a value's moments, as a single float keeps them.
            ends = {"min": [float(np.float32(times[0]))], "max": [float(np.float32(times[-1]))]}
            samplers.append({"input": self.add(times, **ends), "output": self.add(values), "interpolation": how})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})
        self.doc["animations"].append({"name": name, "samplers": samplers, "channels": channels})
        self.doc["buffers"][0]["byteLength"] = len(self.binary)
        return self.doc, bytes(self.binary)


def swing():
    """Nine keys a 120th of a second apart on two joints.

    The low joint turns evenly about one axis, which its two end keys
    say. It stays where it is for four keys and then rises evenly, which
    three say. The high joint rises and falls about the same key, is
    scaled in steps and has a turn of two keys.
    """
    times = [at * STEP for at in range(9)]
    flat_then_up = [(0.0, 0.0 if at < 4 else 0.1 * (at - 4), 0.0) for at in range(9)]
    up_then_down = [(0.0, 0.1 * (4 - abs(at - 4)), 0.0) for at in range(9)]
    return Maker().clip(
        "Swing",
        [
            (0, "rotation", times, [about_z(0.1 * at) for at in range(9)], "LINEAR"),
            (0, "translation", times, flat_then_up, "LINEAR"),
            (1, "translation", times, up_then_down, "LINEAR"),
            (1, "scale", times, [(1.0 + at // 3, 1.0, 1.0) for at in range(9)], "STEP"),
            (1, "rotation", [0.0, 8 * STEP], [about_z(0.0), about_z(0.3)], "LINEAR"),
        ],
    )


@unittest.skipUnless(HAVE, NEEDS)
class ToleranceTest(unittest.TestCase):
    def test_one_length_is_a_tolerance_for_each_kind_of_value(self):
        found = keys.tolerances(1e-5, 8.0)
        # An angle that moves a point a metre away by the length, the length in the file's units, and a stretch of a metre by it.
        self.assertEqual(found, {"rotation": 1e-5, "translation": 1.25e-6, "scale": 1e-5})

    def test_a_length_below_nothing_or_a_unit_of_nothing_is_refused(self):
        with self.assertRaises(ValueError):
            keys.tolerances(-1e-5, 10.0)
        with self.assertRaises(ValueError):
            keys.tolerances(1e-5, 0.0)


@unittest.skipUnless(HAVE, NEEDS)
class OffTest(unittest.TestCase):
    def test_a_key_on_the_straight_blend_is_nothing_from_it(self):
        times = np.arange(5.0)
        values = np.outer(times, (1.0, -2.0, 0.5))
        np.testing.assert_allclose(keys.off(times, values, 0, 4, False), [0, 0, 0], atol=1e-12)

    def test_a_value_is_as_far_as_its_farthest_number(self):
        times = np.arange(3.0)
        values = np.array([(0.0, 0.0, 0.0), (0.3, 1.0, -0.2), (2.0, 2.0, 2.0)])
        np.testing.assert_allclose(keys.off(times, values, 0, 2, False), [1.2])

    def test_the_blend_is_taken_at_the_keys_own_moment(self):
        # A key a quarter of the way in time is compared with a quarter of the way in value.
        times = np.array([0.0, 1.0, 4.0])
        values = np.array([(0.0,), (1.0,), (4.0,)])
        np.testing.assert_allclose(keys.off(times, values, 0, 2, False), [0.0], atol=1e-12)

    def test_an_even_turn_about_one_axis_is_on_the_arc(self):
        times = np.arange(5.0)
        values = np.array([about_z(0.3 * at) for at in range(5)])
        np.testing.assert_allclose(keys.off(times, values, 0, 4, True), [0, 0, 0], atol=1e-9)

    def test_a_rotation_is_as_far_as_the_angle_between(self):
        times = np.arange(3.0)
        values = np.array([about_z(0.0), about_z(0.2 + 0.01), about_z(0.4)])
        np.testing.assert_allclose(keys.off(times, values, 0, 2, True), [0.01], atol=1e-9)

    def test_a_rotation_written_with_the_other_sign_is_the_same_rotation(self):
        times = np.arange(3.0)
        values = np.array([about_z(0.0), tuple(-number for number in about_z(0.2)), about_z(0.4)])
        np.testing.assert_allclose(keys.off(times, values, 0, 2, True), [0.0], atol=1e-9)


@unittest.skipUnless(HAVE, NEEDS)
class ChoosingTest(unittest.TestCase):
    def setUp(self):
        self.fine = np.arange(2001) / 2000
        self.bend = (self.fine**2)[:, None]

    def test_a_straight_run_keeps_its_two_ends_either_way(self):
        times = np.arange(9.0)
        values = np.outer(times, (1.0, 2.0, 3.0))
        for choose in (keys.farthest_first, keys.one_pass):
            self.assertEqual(choose(times, values, 1e-9).tolist(), [True, *[False] * 7, True])

    def test_a_corner_is_kept_either_way(self):
        times = np.arange(9.0)
        values = np.array([(0.0 if at < 4 else at - 4.0,) for at in range(9)])
        for choose in (keys.farthest_first, keys.one_pass):
            self.assertEqual(np.flatnonzero(choose(times, values, 1e-9)).tolist(), [0, 4, 8])

    def test_one_or_two_keys_are_all_kept(self):
        for count in (1, 2):
            times, values = np.arange(float(count)), np.zeros((count, 3))
            for choose in (keys.farthest_first, keys.one_pass):
                self.assertTrue(choose(times, values, 1.0).all())

    def test_with_no_tolerance_only_keys_on_the_blend_are_dropped(self):
        times = np.arange(6.0)
        values = np.array([(0.0,), (1.0,), (2.0,), (3.5,), (5.0,), (6.5,)])
        self.assertEqual(np.flatnonzero(keys.farthest_first(times, values, 0.0)).tolist(), [0, 2, 5])

    def test_farthest_first_leaves_no_dropped_key_beyond_its_tolerance(self):
        for tolerance in (1e-6, 1e-4, 1e-2):
            keep = keys.farthest_first(self.fine, self.bend, tolerance)
            self.assertLessEqual(keys.left_out(self.fine, self.bend, keep), tolerance)
            self.assertLess(keep.sum(), len(self.fine))

    def test_farthest_first_keeps_more_keys_for_a_smaller_tolerance(self):
        kept = [int(keys.farthest_first(self.fine, self.bend, tolerance).sum()) for tolerance in (1e-2, 1e-4, 1e-6)]
        self.assertEqual(kept, sorted(kept))
        self.assertLess(kept[0], kept[-1])

    def test_one_pass_leaves_a_slow_bend_far_beyond_its_tolerance(self):
        # Each key is near the blend from the last key kept to the very next one, and the keys dropped before it are not asked again.
        tolerance = 1e-4
        keep = keys.one_pass(self.fine, self.bend, tolerance)
        self.assertGreater(keys.left_out(self.fine, self.bend, keep), 50 * tolerance)
        self.assertLess(keep.sum(), keys.farthest_first(self.fine, self.bend, tolerance).sum())

    def test_a_turn_the_long_way_round_keeps_its_middle(self):
        # From nothing to two thirds of a turn through one third: the shorter arc between the ends goes the other way.
        times = np.arange(3.0)
        values = np.array([about_z(0.0), about_z(2 * math.pi / 3), about_z(4 * math.pi / 3)])
        for choose in (keys.farthest_first, keys.one_pass):
            self.assertTrue(choose(times, values, 1e-3, True).all())

    def test_an_even_turn_keeps_its_two_ends(self):
        times = np.arange(9.0)
        values = np.array([about_z(0.1 * at) for at in range(9)])
        for choose in (keys.farthest_first, keys.one_pass):
            self.assertEqual(int(choose(times, values, 1e-7, True).sum()), 2)

    def test_what_is_left_out_is_nothing_when_every_key_is_kept(self):
        self.assertEqual(keys.left_out(self.fine, self.bend, np.ones(len(self.fine), dtype=bool)), 0.0)

    def test_keys_that_are_no_clip_are_refused(self):
        with self.assertRaises(ValueError):
            keys.farthest_first(np.array([0.0, 1.0, 1.0]), np.zeros((3, 3)), 0.1)
        with self.assertRaises(ValueError):
            keys.one_pass(np.array([0.0, 1.0]), np.zeros((3, 3)), 0.1)
        with self.assertRaises(ValueError):
            keys.farthest_first(np.array([0.0, 1.0]), np.zeros((2, 3)), -0.1)
        with self.assertRaises(ValueError):
            keys.left_out(np.arange(3.0), np.zeros((3, 1)), np.array([False, True, True]))


@unittest.skipUnless(HAVE, NEEDS)
class ThinnedTest(unittest.TestCase):
    def setUp(self):
        self.doc, self.binary = swing()
        self.tolerance = keys.tolerances(1e-6, 1.0)
        self.out, self.grown, self.told = keys.thinned(self.doc, self.binary, self.tolerance)

    def rows(self, doc, binary, index):
        return player.column(doc, binary, index)

    def test_it_says_how_many_keys_it_kept(self):
        self.assertEqual((self.told["keys"], self.told["kept"]), (9 * 4 + 2, 2 + 3 + 3 + 9 + 2))
        self.assertEqual(self.told["clips"], {"Swing": {"keys": 38, "kept": 19}})
        self.assertEqual((self.told["values_thinned"], self.told["values_left_as_they_are"]), (3, 2))
        self.assertEqual(self.told["way"], "farthest")

    def test_an_even_turn_is_left_its_two_ends_and_a_corner_three_keys(self):
        samplers = self.out["animations"][0]["samplers"]
        counts = [self.out["accessors"][sampler["input"]]["count"] for sampler in samplers]
        self.assertEqual(counts, [2, 3, 3, 9, 2])
        np.testing.assert_allclose(self.rows(self.out, self.grown, samplers[1]["input"]).ravel(), [0.0, 4 * STEP, 8 * STEP])

    def test_the_keys_kept_are_the_files_own_to_the_last_bit(self):
        before, after = self.doc["animations"][0]["samplers"], self.out["animations"][0]["samplers"]
        for at, kept in ((0, [0, 8]), (1, [0, 4, 8]), (2, [0, 4, 8])):
            was = self.rows(self.doc, self.binary, before[at]["output"])[kept]
            now = self.rows(self.out, self.grown, after[at]["output"])
            self.assertEqual(was.tobytes(), now.tobytes())
            self.assertEqual(self.out["accessors"][after[at]["output"]]["type"], self.doc["accessors"][before[at]["output"]]["type"])

    def test_values_left_with_the_same_moments_share_them(self):
        samplers = self.out["animations"][0]["samplers"]
        self.assertEqual(samplers[1]["input"], samplers[2]["input"])
        self.assertNotEqual(samplers[0]["input"], samplers[1]["input"])
        self.assertEqual(self.told["sets_of_moments"], 2)

    def test_the_moments_say_their_first_and_last_as_the_specification_asks(self):
        for at in (0, 1):
            entry = self.out["accessors"][self.out["animations"][0]["samplers"][at]["input"]]
            self.assertEqual((entry["type"], entry["componentType"]), ("SCALAR", 5126))
            self.assertEqual(entry["min"], [0.0])
            self.assertAlmostEqual(entry["max"][0], 8 * STEP, places=7)

    def test_a_value_held_in_steps_or_of_two_keys_is_left_as_it_is(self):
        before, after = self.doc["animations"][0]["samplers"], self.out["animations"][0]["samplers"]
        for at in (3, 4):
            self.assertEqual(after[at], before[at])

    def test_the_file_it_was_given_is_not_changed(self):
        doc, binary = swing()
        self.assertEqual(self.doc, doc)
        self.assertEqual(self.binary, binary)

    def test_the_buffer_is_as_long_as_it_says_and_ends_on_a_fourth_byte(self):
        self.assertEqual(self.out["buffers"][0]["byteLength"], len(self.grown))
        self.assertEqual(len(self.grown) % 4, 0)
        for view in self.out["bufferViews"]:
            self.assertEqual(view["byteOffset"] % 4, 0)
            self.assertLessEqual(view["byteOffset"] + view["byteLength"], len(self.grown))

    def test_no_dropped_key_is_beyond_its_tolerance(self):
        for path, far in self.told["farthest_key_left_out"].items():
            self.assertLessEqual(far, self.tolerance[path], path)

    def test_with_the_unused_keys_dropped_the_file_is_smaller_and_plays_as_it_did(self):
        packed = candidate.compact(self.out, self.grown)
        self.assertLess(len(packed), len(self.binary))
        self.assertEqual(len(self.out["accessors"]), 2 + 3 + 2 + 2)
        whole, thin = player.Model(self.doc, self.binary), player.Model(self.out, packed)
        for step in range(33):
            seconds = step * STEP / 4
            np.testing.assert_allclose(thin.placed("Swing", seconds), whole.placed("Swing", seconds), atol=2e-6)

    def test_in_one_pass_this_clip_is_thinned_to_the_same_keys(self):
        out, _, told = keys.thinned(self.doc, self.binary, self.tolerance, "pass")
        self.assertEqual(told["kept"], self.told["kept"])
        self.assertEqual(told["way"], "pass")
        self.assertEqual([out["accessors"][sampler["input"]]["count"] for sampler in out["animations"][0]["samplers"]], [2, 3, 3, 9, 2])

    def test_a_looser_tolerance_drops_the_corner_too(self):
        _, _, told = keys.thinned(self.doc, self.binary, keys.tolerances(1.0, 1.0))
        self.assertEqual(told["kept"], 2 + 2 + 2 + 9 + 2)
        self.assertAlmostEqual(told["farthest_key_left_out"]["translation"], 0.4, places=6)

    def test_keys_that_two_kinds_of_value_share_are_left_as_they_are(self):
        doc = copy.deepcopy(self.doc)
        doc["animations"][0]["channels"].append({"sampler": 1, "target": {"node": 1, "path": "scale"}})
        out, _, told = keys.thinned(doc, self.binary, self.tolerance)
        self.assertEqual(out["animations"][0]["samplers"][1], doc["animations"][0]["samplers"][1])
        self.assertEqual((told["values_thinned"], told["values_left_as_they_are"]), (2, 3))

    def test_the_made_up_clip_and_the_thinned_one_keep_the_specifications_rules(self):
        self.assertEqual(keys.faults(self.doc, self.binary), [])
        self.assertEqual(keys.faults(self.out, self.grown), [])
        self.assertEqual(keys.faults(self.out, candidate.compact(self.out, self.grown)), [])

    def test_keys_that_break_a_rule_are_named(self):
        made = Maker()
        doc, binary = made.clip("Bad", [(0, "translation", [0.0, 0.5, 0.5], np.zeros((3, 3)), "LINEAR"), (0, "scale", [0.0, 1.0], np.ones((3, 3)), "LINEAR")])
        del doc["accessors"][2]["min"]
        self.assertEqual(
            keys.faults(doc, binary),
            ["Bad, value 0: its moments do not rise from nothing or later", "Bad, value 1: the file does not say the first and the last of its moments", "Bad, value 1: it has not one value for each moment"],
        )

    def test_a_way_it_does_not_know_or_a_file_of_two_buffers_is_refused(self):
        with self.assertRaises(ValueError):
            keys.thinned(self.doc, self.binary, self.tolerance, "by eye")
        doc = copy.deepcopy(self.doc)
        doc["buffers"].append({"byteLength": 0})
        with self.assertRaises(ValueError):
            keys.thinned(doc, self.binary, self.tolerance)


if __name__ == "__main__":
    unittest.main()
