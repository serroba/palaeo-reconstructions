"""The plain-Python half of the web candidate export: reading, stamping and describing a GLB.

These tests need nothing beyond the standard library. The Blender half is
exercised by `just candidate` and `just candidate-check`, which CI does not run.
"""

import copy
import json
import math
import struct
import unittest

from tools import candidate
from tools import catalogue as cat

REX = cat.ROOT / "species/tyrannosaurus-rex"
META = json.loads((REX / "manifest.json").read_text())
REF = META["reference"]
WHITE, TINT = (1.0, 1.0, 1.0), (0.5, 0.25, 0.125)


def webp(kind, width, height):
    """The first bytes of a WebP image of each of the three kinds."""
    if kind == "VP8 ":
        body = b"\0\0\0\x9d\x01\x2a" + struct.pack("<HH", width, height)
    elif kind == "VP8L":
        body = b"\x2f" + struct.pack("<I", (width - 1) | (height - 1) << 14)
    else:
        body = b"\0\0\0\0" + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    chunk = kind.encode() + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


class Builder:
    """Packs rows into a binary chunk, one buffer view and one accessor at a time."""

    def __init__(self):
        self.binary, self.views, self.accessors = bytearray(), [], []

    def view(self, data):
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary += data
        return len(self.views) - 1

    def add(self, rows, kind="VEC3", code="f", component=5126, **extra):
        flat = [v for row in rows for v in (row if isinstance(row, tuple) else (row,))]
        entry = {"bufferView": self.view(struct.pack(f"<{len(flat)}{code}", *flat)),
                 "componentType": component, "count": len(rows), "type": kind, **extra}
        self.accessors.append(entry)
        return len(self.accessors) - 1

    def sparse(self, count, moved):
        places = self.view(struct.pack(f"<{len(moved)}H", *moved))
        values = self.view(b"".join(struct.pack("<3f", *v) for v in moved.values()))
        self.accessors.append({"componentType": 5126, "count": count, "type": "VEC3", "sparse": {
            "count": len(moved), "indices": {"bufferView": places, "componentType": 5123},
            "values": {"bufferView": values}}})
        return len(self.accessors) - 1


def model(turn=30.0, normal=(0.0, 0.0, 1.0)):
    """Two squares on a two-joint rig: one white, one tinted, with a lip shape and a one-second clip."""
    b = Builder()
    square = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    parts = []
    for material, colour in enumerate((WHITE, TINT)):
        attributes = {"POSITION": b.add(square), "NORMAL": b.add([normal] * 4),
                      "TEXCOORD_0": b.add([p[:2] for p in square], "VEC2"), "COLOR_0": b.add([colour] * 4)}
        parts.append({"attributes": attributes, "material": material,
                      "indices": b.add([0, 1, 2, 0, 2, 3], "SCALAR", "H", 5123),
                      "targets": [{"POSITION": b.sparse(4, {2: (0.0, 0.0, 0.5)})}]})
    identity = tuple(float(i % 5 == 0) for i in range(16))
    half = math.radians(turn) / 2
    times = b.add([0.0, 1.0], "SCALAR", min=[0.0], max=[1.0])
    turns = b.add([(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, math.sin(half), math.cos(half))], "VEC4")
    weights = b.add([0.0, 1.0], "SCALAR")
    picture = b.view(webp("VP8X", 64, 32))
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Rig", "children": [1, 3]}, {"name": "hip", "children": [2]},
                  {"name": "head"}, {"name": "Skin", "mesh": 0, "skin": 0}],
        "meshes": [{"name": "Skin", "primitives": parts, "weights": [0.0], "extras": {"targetNames": ["Lip"]}}],
        "materials": [{"name": "Body", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                      {"name": "Lips", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                       "normalTexture": {"index": 0}}],
        "textures": [{"extensions": {"EXT_texture_webp": {"source": 0}}}],
        "images": [{"name": "skin", "mimeType": "image/webp", "bufferView": picture}],
        "skins": [{"joints": [1, 2], "inverseBindMatrices": b.add([identity, identity], "MAT4")}],
        "animations": [{"name": "01_Idle", "channels": [
            {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
            {"sampler": 1, "target": {"node": 3, "path": "weights"}}],
            "samplers": [{"input": times, "output": turns}, {"input": times, "output": weights}]}],
        "accessors": b.accessors, "bufferViews": b.views, "buffers": [{"byteLength": len(b.binary)}],
    }
    return doc, bytes(b.binary)


def contents(doc, binary):
    """Every value a viewer would read from the meshes, skin and clips, by name."""
    found = {}
    for number, part in enumerate(doc["meshes"][0]["primitives"]):
        for name, index in {**part["attributes"], "indices": part["indices"]}.items():
            found[number, name] = candidate.accessor(doc, binary, index)
        found[number, "target"] = candidate.accessor(doc, binary, part["targets"][0]["POSITION"])
    found["bind"] = candidate.accessor(doc, binary, doc["skins"][0]["inverseBindMatrices"])
    for number, sampler in enumerate(doc["animations"][0]["samplers"]):
        found[number, "keys"] = [candidate.accessor(doc, binary, sampler[k]) for k in ("input", "output")]
    return found


class ReadingTests(unittest.TestCase):
    def test_a_written_file_reads_back_the_same(self):
        doc, binary = model()
        longer = binary + b"\x01"
        data = candidate.join_glb(doc, longer)
        self.assertEqual(len(data) % 4, 0)
        again, chunk = candidate.split_glb(data)
        self.assertEqual(again, doc)
        self.assertEqual(chunk, longer + b"\0" * (-len(longer) % 4))
        with self.assertRaisesRegex(ValueError, "shorter"):
            candidate.join_glb(doc, binary[:-8])

    def test_sparse_values_replace_only_their_own_rows(self):
        doc, binary = model()
        target = doc["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]
        self.assertEqual(candidate.accessor(doc, binary, target),
                         [(0, 0, 0), (0, 0, 0), (0.0, 0.0, 0.5), (0, 0, 0)])

    def test_a_stride_skips_the_bytes_between_rows(self):
        doc = {"bufferViews": [{"byteOffset": 4, "byteLength": 20, "byteStride": 12}],
               "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC2"}]}
        binary = b"skip" + struct.pack("<5f", 1, 2, 99, 3, 4)
        self.assertEqual(candidate.accessor(doc, binary, 0), [(1.0, 2.0), (3.0, 4.0)])

    def test_webp_size_for_each_kind_of_file(self):
        for kind in ("VP8 ", "VP8L", "VP8X"):
            self.assertEqual(candidate.webp_size(webp(kind, 2048, 768)), (2048, 768))
        with self.assertRaisesRegex(ValueError, "WebP"):
            candidate.webp_size(b"\x89PNG" + bytes(40))

    def test_what_the_small_model_holds(self):
        doc, binary = model()
        self.assertEqual(candidate.triangles(doc), 4)
        self.assertEqual(candidate.joints(doc), (["hip", "head"], {"hip": None, "head": "hip"}))
        self.assertEqual(candidate.clips(doc), {"01_Idle": {
            "seconds": 1.0, "keys": 2, "joint_channels": 1, "weight_channels": 1}})
        self.assertEqual(candidate.morph_targets(doc), {"Skin": {
            "targets": 1, "names": ["Lip"], "weights": [0.0], "primitives": 2}})
        slots = candidate.texture_slots(doc, binary)
        self.assertEqual(slots["Lips"]["normalTexture"]["size"], (64, 32))
        self.assertEqual(slots["Body"], {"baseColorTexture": slots["Lips"]["baseColorTexture"]})
        use = candidate.bytes_by_use(doc)
        self.assertEqual(use["textures"], len(webp("VP8X", 64, 32)))
        self.assertEqual(use["morph_targets"], 2 * (2 + 12))
        self.assertEqual(use["animation"], 8 + 32 + 8)

    def test_the_reference_reads_as_the_catalogue_records_it(self):
        doc, binary = candidate.split_glb((REX / REF["model"]).read_bytes())
        self.assertEqual(candidate.triangles(doc), REF["triangles"])
        names, parents = candidate.joints(doc)
        self.assertEqual(len(names), REF["joints"])
        self.assertIn(parents[REF["roles"]["jaw"]], names)
        clips = candidate.clips(doc)
        self.assertEqual({n: c["weight_channels"] for n, c in clips.items()}, dict.fromkeys(REF["clips_seconds"], 0))
        for name, seconds in REF["clips_seconds"].items():
            self.assertAlmostEqual(clips[name]["seconds"], seconds, places=3)
            self.assertEqual(clips[name]["keys"], round(seconds * 30) + 1)
        self.assertEqual(candidate.morph_targets(doc), {})
        pictures = candidate.images(doc, binary)
        self.assertEqual(len(pictures), REF["images"])
        self.assertEqual(max(p["size"] for p in pictures), (2048, 2048))
        self.assertEqual({p["mime"] for p in pictures}, {"image/webp"})
        self.assertEqual(sum(candidate.bytes_by_use(doc).values()), sum(v["byteLength"] for v in doc["bufferViews"]))


class MotionTests(unittest.TestCase):
    def test_weights_blend_between_keys_and_hold_outside_them(self):
        doc, binary = model()
        for seconds, weight in ((-1, 0), (0, 0), (0.25, 0.25), (1, 1), (5, 1)):
            self.assertAlmostEqual(candidate.weights_at(doc, binary, "01_Idle", seconds)[0], weight)

    def test_equal_clips_agree_and_a_turned_joint_is_measured(self):
        doc, binary = model()
        same = candidate.compare_clips(doc, binary, *model())["01_Idle"]
        self.assertEqual(same, {"translation": 0.0, "rotation": 0.0, "scale": 0.0, "time": 0.0})
        turned = candidate.compare_clips(doc, binary, *model(turn=31.0))["01_Idle"]
        self.assertAlmostEqual(turned["rotation"], 1.0, places=4)

    def test_a_joint_keyed_differently_is_refused(self):
        doc, binary = model()
        other, other_binary = model()
        other["animations"][0]["channels"][0]["target"]["path"] = "translation"
        with self.assertRaisesRegex(ValueError, "head rotation missing"):
            candidate.compare_clips(doc, binary, other, other_binary)

    def test_small_angles_are_not_lost_to_rounding(self):
        # Single precision leaves a unit quaternion's dot product about 1e-7 from one.
        # An arc cosine turns that into a twentieth of a degree. These must not.
        tiny = math.radians(1e-4)
        self.assertAlmostEqual(candidate.turn((0, 0, 0, 1), (0, 0, math.sin(tiny / 2), math.cos(tiny / 2))), 1e-4, 9)
        self.assertAlmostEqual(candidate.turn((0, 0, 0, 1), (0, 0, 0, -1)), 0)
        self.assertAlmostEqual(candidate.angle((1, 0, 0), (math.cos(tiny), math.sin(tiny), 0)), 1e-4, 9)
        self.assertAlmostEqual(candidate.angle((1, 0, 0), (-1, 0, 0)), 180)

    def test_keys_must_already_sit_on_whole_frames(self):
        self.assertEqual(candidate.whole_frame(240.00002), 240)
        self.assertEqual(candidate.whole_frame(-0.0), 0)
        with self.assertRaisesRegex(ValueError, "between two keys"):
            candidate.whole_frame(4.5)


class RepairTests(unittest.TestCase):
    def test_white_colours_go_and_a_tint_stays(self):
        doc, binary = model()
        before = contents(doc, binary)
        self.assertEqual(candidate.drop_white_colours(doc, binary), ["Body"])
        packed = candidate.compact(doc, binary)
        self.assertEqual(len(binary) - len(packed), 4 * 12)
        self.assertEqual(len(doc["accessors"]), 15)
        self.assertNotIn("COLOR_0", doc["meshes"][0]["primitives"][0]["attributes"])
        after = contents(doc, packed)
        self.assertEqual(after.pop((1, "COLOR_0")), [TINT] * 4)
        del before[0, "COLOR_0"], before[1, "COLOR_0"]
        self.assertEqual(after, before)
        self.assertEqual(candidate.texture_slots(doc, packed)["Body"]["baseColorTexture"]["size"], (64, 32))
        self.assertEqual(cat.read_glb(candidate.join_glb(doc, packed)), doc)
        self.assertEqual(candidate.drop_white_colours(doc, packed), [])
        self.assertEqual(candidate.compact(doc, packed), packed)

    def test_white_is_recognised_in_whole_number_colours(self):
        doc, _ = model()
        doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]] = {
            "bufferView": 0, "componentType": 5121, "count": 4, "type": "VEC3", "normalized": True}
        doc["bufferViews"][0] = {"byteOffset": 0, "byteLength": 12}
        self.assertEqual(candidate.drop_white_colours(doc, b"\xff" * 12 + bytes(400)), ["Body"])

    def test_a_skinned_mesh_moves_to_the_top_of_the_scene(self):
        doc, _ = model()
        self.assertEqual(candidate.lift_skinned_meshes(doc), ["Skin"])
        self.assertEqual(doc["scenes"][0]["nodes"], [0, 3])
        self.assertEqual(doc["nodes"][0]["children"], [1])
        self.assertEqual(candidate.lift_skinned_meshes(doc), [])

    def test_a_mesh_under_a_moved_parent_is_left_alone_and_reported(self):
        doc, _ = model()
        doc["nodes"][0]["translation"] = [0, 1, 0]
        with self.assertRaisesRegex(ValueError, "Cannot lift Skin"):
            candidate.lift_skinned_meshes(doc)

    def test_normals_are_compared_where_a_vertex_kept_its_place(self):
        doc, binary = model()
        self.assertEqual(candidate.normal_change(doc, binary, *model(), "Lips"), [0.0] * 4)
        tilted = (0.0, math.sin(math.radians(20)), math.cos(math.radians(20)))
        angles = candidate.normal_change(*model(normal=tilted), doc, binary, "Lips")
        self.assertEqual(len(angles), 4)
        for angle in angles:
            self.assertAlmostEqual(angle, 20, places=4)
        # Read the texture coordinates from the normals' bytes. Two of the four vertices keep theirs.
        moved, moved_binary = model()
        names = moved["meshes"][0]["primitives"][1]["attributes"]
        moved["accessors"][names["TEXCOORD_0"]]["bufferView"] = moved["accessors"][names["NORMAL"]]["bufferView"]
        self.assertEqual(len(candidate.normal_change(moved, moved_binary, doc, binary, "Lips")), 2)

    def test_source_normals_are_looked_up_at_their_own_place(self):
        doc, binary = model()
        square = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
        tilted = (0.0, math.sin(math.radians(20)), math.cos(math.radians(20)))
        corners = [(place, place[:2], (0.0, 0.0, 1.0)) for place in square]
        self.assertEqual(candidate.normals_carried(doc, binary, "Lips", corners), ([0.0] * 4, 0))
        corners[0] = (square[0], square[0][:2], tilted)
        corners.append(((5.0, 5.0, 5.0), (0.0, 0.0), tilted))
        angles, missing = candidate.normals_carried(doc, binary, "Lips", corners)
        self.assertEqual((len(angles), missing), (4, 1))
        self.assertAlmostEqual(max(angles), 20, places=4)

    def test_spread_of_a_list(self):
        self.assertEqual(candidate.summarise([3, 1, 2, 4]), {"max": 4, "mean": 2.5, "p99": 4, "count": 4})
        self.assertEqual(candidate.summarise(range(1, 201))["p99"], 198)
        self.assertEqual(candidate.share_over([0.2, 0.9, 1.0, 1.1, 30], 1.0), 0.4)
        self.assertEqual(candidate.share_over(iter([0, 0]), 1.0), 0)
        with self.assertRaisesRegex(ValueError, "Nothing"):
            candidate.share_over([], 1.0)
        with self.assertRaisesRegex(ValueError, "Nothing"):
            candidate.summarise([])


class RecordTests(unittest.TestCase):
    CHANGES = "Lips added by this project."

    def test_the_stamp_keeps_the_original_credit_and_names_who_changed_the_model(self):
        doc, _ = candidate.split_glb((REX / REF["model"]).read_bytes())
        candidate.stamp(doc, META["provenance"], self.CHANGES, "0.2.0")
        cat.check_model(doc, REF, META["provenance"])
        extras = doc["asset"]["extras"]
        self.assertEqual(doc["asset"]["copyright"], META["provenance"]["credit"])
        self.assertEqual((extras["modified_by"], extras["changes"], extras["candidate"]),
                         ("Palaeo Reconstructions", self.CHANGES, "0.2.0"))
        self.assertEqual(extras["modification_license"], candidate.PROJECT_LICENCE)
        self.assertIn("generator", doc["asset"])

    def test_the_credit_text_puts_the_artist_first_and_says_it_is_unpublished(self):
        lines = candidate.credits(META, self.CHANGES).splitlines()
        origin = META["provenance"]
        self.assertEqual(lines[:3], [origin["credit"], origin["page"], origin["licence"]])
        self.assertIn("Modified by Palaeo Reconstructions", lines[3])
        self.assertIn(self.CHANGES, lines)
        self.assertIn("Not published", lines[-1])

    def test_candidate_expectations_do_not_loosen_the_reference_check(self):
        doc = cat.read_glb((REX / REF["model"]).read_bytes())
        before = copy.deepcopy(REF)
        wanted = candidate.expectations(REF, 44628)
        self.assertEqual(REF, before)
        self.assertEqual({k for k in REF if REF[k] != wanted[k]}, {"triangles"})
        cat.check_model(doc, REF, META["provenance"])
        with self.assertRaisesRegex(ValueError, "Triangle count changed"):
            cat.check_model(doc, wanted, META["provenance"])
        with self.assertRaisesRegex(ValueError, "Missing candidate triangle count"):
            candidate.expectations(REF, 0)

    def test_the_bundle_lists_a_digest_and_a_size_for_every_file(self):
        files = {"tyrannosaurus.glb": b"model", "tyrannosaurus.webp": b"poster", "check.json": b"{}"}
        extra = {"clips_seconds": REF["clips_seconds"], "triangles": 44628}
        bundle = candidate.bundle(META, "0.2.0", files, "tyrannosaurus.glb", "tyrannosaurus.webp", extra)
        self.assertEqual((bundle["status"], bundle["version"]), ("local-candidate", "0.2.0"))
        self.assertEqual(bundle["viewer_clips"], ["01_Idle", "02_Walk"])
        self.assertEqual(bundle["baseline"], {"version": REF["version"], "sha256": REF["sha256"]})
        self.assertEqual(bundle["budget_bytes"], REF["budget_bytes"])
        for name, data in files.items():
            self.assertEqual(bundle["sha256"][name], cat.digest(data))
            self.assertEqual(bundle["bytes"][name], len(data))
        json.dumps(bundle)
        with self.assertRaisesRegex(ValueError, "missing clip"):
            candidate.bundle(META, "0.2.0", files, "a", "b", {"clips_seconds": {"01_Idle": 8}})


if __name__ == "__main__":
    unittest.main()
