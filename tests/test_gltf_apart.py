"""Where two glTF files differ: the differing bytes named by what they are for.

The files here are made up: a triangle with its places, normals and
tangents, a picture, a clip of two keys, a skin's matrix and a second
mesh whose places and normals are interleaved in one view. One byte or
one number is changed at a time and the comparison must name its use.
The last test changes one tangent of the catalogue's reference model.
"""

import copy
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import candidate
import gltf_apart as apart

REFERENCE = ROOT / "species" / "tyrannosaurus-rex" / "reference" / "tyrannosaurus.glb"
FLOAT, SHORT = 5126, 5123
# Where each stretch of the made-up block starts.
PLACES, NORMALS, TANGENTS, INDICES, PICTURE, TIMES, VALUES, BIND, WOVEN, END = 0, 36, 72, 120, 128, 140, 148, 180, 244, 292


def made():
    """A file's statements and its block of bytes."""
    block = bytearray(END)
    struct.pack_into("<9f", block, PLACES, 0, 0, 0, 1, 0, 0, 0, 1, 0)
    struct.pack_into("<9f", block, NORMALS, 0, 0, 1, 0, 0, 1, 0, 0, 1)
    struct.pack_into("<12f", block, TANGENTS, 0.3762, 0.7227, 0.5797, 1, 1, 0, 0, 1, 1, 0, 0, -1)
    struct.pack_into("<3H", block, INDICES, 0, 1, 2)
    block[PICTURE : PICTURE + 10] = b"RIFFabWEBP"
    struct.pack_into("<2f", block, TIMES, 0.0, 0.5)
    struct.pack_into("<8f", block, VALUES, 0, 0, 0, 1, 0, 0.6, 0, 0.8)
    struct.pack_into("<16f", block, BIND, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    # Two points of a second mesh, each a place and then a normal.
    struct.pack_into("<12f", block, WOVEN, 2, 0, 0, 0, 0, 1, 3, 0, 0, 0, 1, 0)
    doc = {
        "asset": {"version": "2.0", "generator": "made up"},
        "buffers": [{"byteLength": END}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": PLACES, "byteLength": 36},
            {"buffer": 0, "byteOffset": NORMALS, "byteLength": 36},
            {"buffer": 0, "byteOffset": TANGENTS, "byteLength": 48},
            {"buffer": 0, "byteOffset": INDICES, "byteLength": 6},
            {"buffer": 0, "byteOffset": PICTURE, "byteLength": 10},
            {"buffer": 0, "byteOffset": TIMES, "byteLength": 8},
            {"buffer": 0, "byteOffset": VALUES, "byteLength": 32},
            {"buffer": 0, "byteOffset": BIND, "byteLength": 64},
            {"buffer": 0, "byteOffset": WOVEN, "byteLength": 48, "byteStride": 24},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": FLOAT, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": FLOAT, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": FLOAT, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": SHORT, "count": 3, "type": "SCALAR"},
            {"bufferView": 5, "componentType": FLOAT, "count": 2, "type": "SCALAR"},
            {"bufferView": 6, "componentType": FLOAT, "count": 2, "type": "VEC4"},
            {"bufferView": 7, "componentType": FLOAT, "count": 1, "type": "MAT4"},
            {"bufferView": 8, "componentType": FLOAT, "count": 2, "type": "VEC3"},
            {"bufferView": 8, "byteOffset": 12, "componentType": FLOAT, "count": 2, "type": "VEC3"},
            {"bufferView": 0, "componentType": FLOAT, "count": 0, "type": "VEC3"},
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2}, "indices": 3}]},
            {"primitives": [{"attributes": {"POSITION": 7, "NORMAL": 8}}]},
        ],
        "images": [{"bufferView": 4, "mimeType": "image/webp"}],
        "skins": [{"inverseBindMatrices": 6, "joints": [0]}],
        "animations": [{"samplers": [{"input": 4, "output": 5}], "channels": []}],
    }
    return doc, bytes(block)


def with_float(block, at, value):
    changed = bytearray(block)
    struct.pack_into("<f", changed, at, value)
    return bytes(changed)


def with_byte(block, at):
    changed = bytearray(block)
    changed[at] ^= 0x40
    return bytes(changed)


class UsesTest(unittest.TestCase):
    def test_each_accessor_is_named_for_what_it_holds(self):
        doc, _ = made()
        self.assertEqual(
            apart.uses(doc),
            {0: "POSITION", 1: "NORMAL", 2: "TANGENT", 3: apart.INDICES, 4: apart.TIMES, 5: apart.VALUES, 6: apart.BIND, 7: "POSITION", 8: "NORMAL"},
        )

    def test_a_morph_target_is_named_as_one(self):
        doc, _ = made()
        doc["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 9}]
        self.assertEqual(apart.uses(doc)[9], "morph target POSITION")

    def test_the_stretches_lie_in_order_and_an_empty_accessor_has_none(self):
        doc, _ = made()
        laid = apart.spans(doc)
        self.assertEqual([span.start for span in laid], [PLACES, NORMALS, TANGENTS, INDICES, PICTURE, TIMES, VALUES, BIND, WOVEN, WOVEN + 12])
        self.assertEqual([span.end for span in laid], [36, 72, 120, 126, 138, 148, 180, 244, WOVEN + 36, END])


class ApartTest(unittest.TestCase):
    def setUp(self):
        self.doc, self.block = made()

    def found(self, block, doc=None):
        return apart.apart(self.doc, self.block, self.doc if doc is None else doc, block)

    def test_a_file_is_the_same_as_itself(self):
        found = self.found(self.block)
        self.assertTrue(found.same)
        self.assertEqual((found.bytes, dict(found.by_use)), (0, {}))
        self.assertEqual(apart.told(found), "the same, byte for byte")
        self.assertEqual(apart.beyond(found, {}), "")

    def test_one_number_of_one_tangent_a_ten_thousandth_apart_is_named_as_that(self):
        found = self.found(with_float(self.block, TANGENTS + 8, 0.5798))
        self.assertFalse(found.same)
        self.assertEqual(list(found.by_use), ["TANGENT"])
        self.assertEqual(found.by_use["TANGENT"].values, 1)
        self.assertAlmostEqual(found.by_use["TANGENT"].largest, 1e-4, places=6)
        self.assertEqual(apart.told(found), "apart in 1 of the numbers of TANGENT, by 0.0001 at most")

    def test_it_is_allowed_only_if_the_caller_allows_that_much_of_that_use(self):
        found = self.found(with_float(self.block, TANGENTS + 8, 0.5798))
        self.assertEqual(apart.beyond(found, {}), "1 of the numbers of TANGENT differ")
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.5e-4}), "")
        self.assertEqual(apart.beyond(found, {"TANGENT": 5e-5}), "a number of TANGENT differs by 0.0001, and 5e-05 is allowed")
        self.assertEqual(apart.beyond(found, {"NORMAL": 1.0}), "1 of the numbers of TANGENT differ")

    def test_two_numbers_of_one_tangent_are_counted_as_two(self):
        block = with_float(with_float(self.block, TANGENTS, 0.3763), TANGENTS + 4, 0.7225)
        found = self.found(block)
        self.assertEqual(found.by_use["TANGENT"].values, 2)
        self.assertAlmostEqual(found.by_use["TANGENT"].largest, 2e-4, places=6)

    def test_a_moved_point_is_not_a_tangent(self):
        found = self.found(with_float(with_float(self.block, TANGENTS + 8, 0.5798), PLACES + 12, 1.001))
        self.assertEqual(list(found.by_use), ["POSITION", "TANGENT"])
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.5e-4}), "1 of the numbers of POSITION differ")

    def test_a_turned_normal_is_named(self):
        found = self.found(with_float(self.block, NORMALS + 4, 0.01))
        self.assertEqual(list(found.by_use), ["NORMAL"])
        self.assertAlmostEqual(found.by_use["NORMAL"].largest, 0.01, places=6)

    def test_an_index_is_read_as_the_whole_number_it_is(self):
        changed = bytearray(self.block)
        struct.pack_into("<H", changed, INDICES + 2, 2)
        found = self.found(bytes(changed))
        self.assertEqual(dict(found.by_use), {apart.INDICES: apart.Use(1, 1.0)})

    def test_a_clip_is_named_by_its_times_and_its_values(self):
        self.assertEqual(list(self.found(with_float(self.block, TIMES + 4, 0.51)).by_use), [apart.TIMES])
        self.assertEqual(list(self.found(with_float(self.block, VALUES + 20, 0.61)).by_use), [apart.VALUES])
        self.assertEqual(list(self.found(with_float(self.block, BIND + 60, 1.5)).by_use), [apart.BIND])

    def test_a_picture_is_counted_in_bytes(self):
        found = self.found(with_byte(with_byte(self.block, PICTURE + 4), PICTURE + 5))
        self.assertEqual(dict(found.by_use), {apart.PICTURE: apart.Use(2, 0.0)})
        self.assertEqual(apart.told(found), "apart in 2 bytes of pictures")
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.0}), "2 bytes of pictures differ")

    def test_a_byte_no_statement_describes_is_said_to_be_one(self):
        # The two bytes after the indices only bring the next stretch to a multiple of four.
        found = self.found(with_byte(self.block, INDICES + 7))
        self.assertEqual(dict(found.by_use), {apart.ELSEWHERE: apart.Use(1, 0.0)})
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.0}), "1 bytes no statement describes differ")

    def test_where_places_and_normals_are_woven_each_byte_goes_to_its_own(self):
        place = self.found(with_float(self.block, WOVEN + 24, 3.5))
        self.assertEqual(list(place.by_use), ["POSITION"])
        self.assertAlmostEqual(place.by_use["POSITION"].largest, 0.5, places=6)
        normal = self.found(with_float(self.block, WOVEN + 24 + 12 + 4, 0.9))
        self.assertEqual(list(normal.by_use), ["NORMAL"])
        self.assertAlmostEqual(normal.by_use["NORMAL"].largest, 0.1, places=6)
        first = self.found(with_float(self.block, WOVEN + 12, 0.25))
        self.assertEqual(list(first.by_use), ["NORMAL"])

    def test_statements_that_differ_are_not_allowed_whatever_the_bytes(self):
        other = copy.deepcopy(self.doc)
        other["asset"]["generator"] = "another"
        found = self.found(self.block, other)
        self.assertFalse(found.same)
        self.assertEqual((found.statements, found.lengths, found.bytes), (False, True, 0))
        self.assertEqual(apart.told(found), "apart in their statements")
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.0}), "their statements differ")

    def test_blocks_of_two_lengths_are_not_compared_byte_for_byte(self):
        found = self.found(self.block + b"\0\0\0\0")
        self.assertEqual((found.statements, found.lengths, found.bytes, dict(found.by_use)), (True, False, 0, {}))
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.0}), "their bytes are not of one length")

    def test_a_difference_far_into_a_long_block_is_found(self):
        doc, block = made()
        long = block + bytes(3 * apart.BLOCK)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": END, "byteLength": 3 * apart.BLOCK})
        doc["images"].append({"bufferView": 9, "mimeType": "image/webp"})
        at = END + 2 * apart.BLOCK + 17
        self.assertEqual(apart.differing(long, with_byte(long, at)), [at])
        self.assertEqual(dict(apart.apart(doc, long, doc, with_byte(long, at)).by_use), {apart.PICTURE: apart.Use(1, 0.0)})


class WhereTest(unittest.TestCase):
    def test_each_number_that_differs_is_named_by_its_stretch_and_its_place_in_it(self):
        doc, block = made()
        found = apart.apart(doc, block, doc, with_float(with_float(block, TANGENTS + 8, 0.5798), PLACES + 12, 1.001))
        self.assertEqual(found.where, ((PLACES, 3), (TANGENTS, 2)))
        self.assertEqual(found.numbers, 2)

    def test_a_file_like_the_first_has_no_such_number(self):
        doc, block = made()
        self.assertEqual((apart.apart(doc, block, doc, block).where, apart.apart(doc, block, doc, block).numbers), ((), 0))


class TallyTest(unittest.TestCase):
    def setUp(self):
        self.doc, self.block = made()
        self.one = with_float(self.block, TANGENTS + 8, 0.5798)
        self.two = with_float(self.one, TANGENTS + 16, 0.9999)

    def test_runs_that_all_wrote_the_first_file_are_one_file(self):
        found = apart.tally([(self.doc, self.block)] * 4)
        self.assertEqual((found.files, found.distinct, found.as_the_first, found.unlike), (4, 1, 4, 0))
        self.assertEqual((found.uses, found.numbers, found.places, found.largest), ((), (0, 0, 0), 0, 0.0))

    def test_runs_that_part_in_tangents_are_counted_by_file_and_by_number(self):
        files = [(self.doc, block) for block in (self.block, self.one, self.two, self.one, self.block)]
        found = apart.tally(files)
        self.assertEqual((found.files, found.distinct, found.as_the_first, found.unlike), (5, 3, 2, 0))
        self.assertEqual((found.uses, found.numbers, found.places), (("TANGENT",), (1, 2, 1, 0), 2))
        self.assertAlmostEqual(found.largest, 1e-4, places=6)

    def test_what_is_saved_gives_the_fewest_the_middle_and_the_most(self):
        files = [(self.doc, block) for block in (self.block, self.one, self.two, self.one, self.block)]
        told = apart.tally(files).told()
        self.assertEqual(told["numbers_that_differ_from_the_first"], {"fewest": 0, "middle": 1.0, "most": 2})
        self.assertEqual((told["files"], told["different_files"], told["as_the_first"], told["what_differs"], told["different_numbers_that_differ_in_any"]), (5, 3, 2, ["TANGENT"], 2))

    def test_a_file_that_states_other_things_is_another_file_and_is_said_to_be_unlike(self):
        other = copy.deepcopy(self.doc)
        other["asset"]["generator"] = "another"
        found = apart.tally([(self.doc, self.block), (other, self.block), (self.doc, self.block + bytes(4))])
        self.assertEqual((found.files, found.distinct, found.as_the_first, found.unlike), (3, 3, 1, 2))

    def test_one_file_alone_is_one_file(self):
        found = apart.tally([(self.doc, self.block)])
        self.assertEqual((found.files, found.distinct, found.as_the_first, found.numbers), (1, 1, 1, ()))
        self.assertEqual(found.told()["numbers_that_differ_from_the_first"], {"fewest": 0, "middle": 0.0, "most": 0})


class ReferenceTest(unittest.TestCase):
    def test_one_tangent_of_the_catalogues_model_changed_is_found_as_one_tangent(self):
        doc, block = candidate.split_glb(REFERENCE.read_bytes())
        self.assertTrue(apart.apart(doc, block, doc, block).same)
        tangents = [span for span in apart.spans(doc) if span.use == "TANGENT"]
        self.assertTrue(tangents)
        span = max(tangents, key=lambda found: found.end - found.start)
        at = span.start + 1000 * span.step + 8
        value = struct.unpack_from("<f", block, at)[0]
        found = apart.apart(doc, block, doc, with_float(block, at, value + 1e-4))
        self.assertEqual(list(found.by_use), ["TANGENT"])
        self.assertEqual(found.by_use["TANGENT"].values, 1)
        self.assertAlmostEqual(found.by_use["TANGENT"].largest, 1e-4, places=6)
        self.assertEqual(apart.beyond(found, {"TANGENT": 1.5e-4}), "")


if __name__ == "__main__":
    unittest.main()
