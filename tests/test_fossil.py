"""Bone hulls read from a file, and a body estimated from them.

Every shape, animal, archive and error table here is made up. Neither
published dataset is needed to run these tests and none of it is repeated.
"""

import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "trimesh"))
if HAVE:
    import numpy as np
    import trimesh
    from bodyvolume import artistic, fossil, outline, skeleton, source
    from bodyvolume.estimate import LOG_FIT, MEAN, MEDIAN, PLAIN_HULL, Animal, factor

NEEDS = "needs NumPy, SciPy and trimesh"
CORNERS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
# The six faces of that box, each wound to face outward.
QUADS = [
    (1, 2, 4, 3),
    (5, 7, 8, 6),
    (1, 5, 6, 2),
    (3, 4, 8, 7),
    (1, 3, 7, 5),
    (2, 6, 8, 4),
]


def box(name, low, size, first=1):
    """OBJ text of one box, and the number its next vertex would have."""
    lines = [f"o {name}"]
    lines += [
        "v "
        + " ".join(f"{a + c * s:g}" for a, c, s in zip(low, corner, size, strict=True))
        for corner in CORNERS
    ]
    lines += ["f " + " ".join(str(first + i - 1) for i in quad) for quad in QUADS]
    return "\n".join(lines), first + 8


def animal_text():
    """A made-up skeleton: a torso, a tail in two separate parts, a head and one leg."""
    text, at = [], 1
    for name, low, size in (
        ("Torso", (0, 0, -1), (4, 2, 2)),
        ("Tail1", (-2, 0.5, -0.5), (2, 1, 1)),
        ("tail2", (-5, 0.5, -0.25), (2, 0.5, 0.5)),
        ("Head", (4, 0.5, -0.5), (1, 1, 1)),
        ("Thigh", (1, -2, 0.5), (0.5, 2, 0.5)),
    ):
        found, at = box(name, low, size, at)
        text.append(found)
    return "\n".join(text) + "\n"


def donors(group, ratios, count=5):
    """Animals whose skin is an exact multiple of the hull, at several sizes."""
    return [
        Animal(
            f"{group}_{i}",
            group,
            {region: 0.01 * (i + 1) for region in ratios},
            {region: 0.01 * (i + 1) * ratio for region, ratio in ratios.items()},
        )
        for i in range(count)
    ]


# Skin ÷ hull in the made-up groups. Birds have no tail.
BIRDS = {"Head": 1.0, "Torso": 1.5, "Thigh": 4.0}
CROCS = {"Head": 1.0, "Torso": 1.25, "Tail": 3.0, "Thigh": 5.0}


@unittest.skipUnless(HAVE, NEEDS)
class ObjTest(unittest.TestCase):
    def test_objects_keep_their_own_points_and_faces(self):
        parts = skeleton.read_obj(animal_text())
        self.assertEqual(list(parts), ["Torso", "Tail1", "tail2", "Head", "Thigh"])
        self.assertEqual(parts["Tail1"].points.shape, (8, 3))
        self.assertEqual(parts["Tail1"].points.min(axis=0).tolist(), [-2, 0.5, -0.5])
        self.assertEqual(len(parts["Head"].faces), 6)
        self.assertEqual(max(max(face) for face in parts["Head"].faces), 7)

    def test_faces_may_count_back_from_the_last_vertex(self):
        text = "o A\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf -4 -2 -3\nf 1/1/1 2/2 4\n"
        part = skeleton.read_obj(text)["A"]
        self.assertEqual(part.faces, ((0, 2, 1), (0, 1, 3)))

    def test_broken_files_are_refused(self):
        for text in (
            "v 0 0 0\nf 1 1 1\n",
            "o A\nv 0 0 0\nf 1 2 3\n",
            "o A\nv 0 0 0\no A\n",
        ):
            with self.assertRaises(ValueError):
                skeleton.read_obj(text)

    def test_object_without_faces_is_left_out(self):
        self.assertEqual(list(skeleton.read_obj("o Empty\nv 0 0 0\n")), [])

    def test_written_hulls_read_back_closed_and_facing_out(self):
        rng = np.random.default_rng(1)
        shapes = {
            "Torso": rng.normal(size=(40, 3)),
            "Head": rng.normal(size=(12, 3)) + 5,
        }
        parts = skeleton.read_obj(skeleton.obj_text(shapes))
        self.assertEqual(list(parts), ["Torso", "Head"])
        for name, points in shapes.items():
            self.assertAlmostEqual(
                skeleton.enclosed_volume(parts[name]),
                skeleton.hull_volume(points),
                places=5,
            )
            # Outward faces give a positive volume before the absolute value is taken.
            first = parts[name]
            signed = sum(
                np.dot(first.points[a], np.cross(first.points[b], first.points[c]))
                for a, b, c in first.faces
            )
            self.assertGreater(signed, 0)


@unittest.skipUnless(HAVE, NEEDS)
class ShapeTest(unittest.TestCase):
    def test_volume_of_a_box(self):
        part = skeleton.read_obj(box("Torso", (1, 2, 3), (2, 3, 4))[0])["Torso"]
        self.assertAlmostEqual(skeleton.hull_volume(part.points), 24)
        self.assertAlmostEqual(skeleton.enclosed_volume(part), 24)
        np.testing.assert_allclose(skeleton.centre_of_volume(part.points), [2, 3.5, 5])

    def test_flat_or_few_points_have_no_volume(self):
        flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 2, 0]], float)
        self.assertEqual(skeleton.hull_volume(flat), 0)
        self.assertEqual(skeleton.hull_volume(flat[:3]), 0)

    def test_centre_of_volume_is_not_the_mean_of_the_corners(self):
        # A pyramid: its corners average a quarter of the way up, its volume a quarter too,
        # but extra points on the base must not move the answer.
        base = [[x, 0, z] for x in (-1, 1) for z in (-1, 1)] + [
            [0, 0, 0.5],
            [0.3, 0, 0],
        ]
        points = np.array([*base, [0, 4, 0]], float)
        np.testing.assert_allclose(
            skeleton.centre_of_volume(points), [0, 1, 0], atol=1e-12
        )

    def test_expanding_multiplies_volume_and_keeps_length_and_centre(self):
        rng = np.random.default_rng(2)
        points = rng.normal(size=(30, 3)) * [3, 1, 1] + [5, 0, 0]
        grown = skeleton.expand(points, 2.5, 0)
        self.assertAlmostEqual(
            skeleton.hull_volume(grown) / skeleton.hull_volume(points), 2.5, places=9
        )
        np.testing.assert_allclose(grown[:, 0], points[:, 0])
        np.testing.assert_allclose(
            skeleton.centre_of_volume(grown),
            skeleton.centre_of_volume(points),
            atol=1e-9,
        )
        shrunk = skeleton.expand(points, 0.64, 1)
        np.testing.assert_allclose(shrunk[:, 1], points[:, 1])
        self.assertAlmostEqual(
            skeleton.hull_volume(shrunk) / skeleton.hull_volume(points), 0.64, places=9
        )
        with self.assertRaises(ValueError):
            skeleton.expand(points, 0, 0)

    def test_long_axis_is_fore_and_aft_or_up(self):
        parts = skeleton.read_obj(animal_text())
        self.assertEqual(skeleton.long_axis(parts["Torso"].points), 0)
        self.assertEqual(skeleton.long_axis(parts["Thigh"].points), 1)

    def test_other_side_is_the_mirror_across_the_body(self):
        points = np.array([[1.0, 2.0, 3.0]])
        self.assertEqual(skeleton.mirrored(points).tolist(), [[1, 2, -3]])


@unittest.skipUnless(HAVE, NEEDS)
class RegionTest(unittest.TestCase):
    def test_part_names_map_to_regions_whatever_their_number_or_case(self):
        for name, region in (
            ("Neck2", "Neck"),
            ("tail2", "Tail"),
            ("Forearn", "Forearm"),
            ("Torso.001", "Torso"),
            ("UpperArm", "Humeral"),
            ("MD", "Hand"),
            ("PD", "Pes"),
            ("MT", "MT"),
        ):
            self.assertEqual(skeleton.region_of(name), region)
        with self.assertRaisesRegex(ValueError, "TailSail"):
            skeleton.region_of("TailSail")

    def test_parts_of_a_region_are_totalled_three_ways(self):
        found = skeleton.regions(skeleton.read_obj(animal_text()))
        self.assertEqual(list(found), ["Head", "Torso", "Tail", "Thigh"])
        tail = found["Tail"]
        self.assertEqual(tail.parts, ("Tail1", "tail2"))
        self.assertEqual(len(tail.pieces), 2)
        self.assertAlmostEqual(tail.each_piece, 2 + 0.5)
        self.assertAlmostEqual(tail.as_given, 2 + 0.5)
        # One hull also spans the metre between the two parts.
        self.assertGreater(tail.one_hull, 3)
        self.assertAlmostEqual(found["Torso"].one_hull, 16)

    def test_part_made_of_separate_surfaces_is_taken_apart(self):
        # Two toes under one name, a metre apart, and a flat scrap with no volume.
        first, at = box("PD", (0, 0, 0), (1, 0.5, 0.5))
        second, at = box("x", (2, 0, 0), (1, 0.5, 0.5), at)
        scrap = "\n".join(
            ["v 5 0 0", "v 6 0 0", "v 5 1 0", f"f {at} {at + 1} {at + 2}"]
        )
        text = "\n".join([first, *second.splitlines()[1:], scrap]) + "\n"
        part = skeleton.read_obj(text)["PD"]
        apart = skeleton.pieces(part)
        self.assertEqual([len(points) for points in apart], [8, 8])
        foot = skeleton.regions({"PD": part})["Pes"]
        self.assertAlmostEqual(foot.each_piece, 0.5)
        self.assertAlmostEqual(foot.as_given, 0.5)
        # One hull also takes in the gap between the toes and the scrap.
        self.assertGreater(foot.one_hull, 0.75)

    def test_surface_without_shared_vertices_stays_one_piece(self):
        lines, count = ["o Torso"], 0
        for quad in QUADS:
            lines += [
                "v " + " ".join(str(c) for c in CORNERS[corner - 1]) for corner in quad
            ]
            lines.append("f " + " ".join(str(count + i + 1) for i in range(4)))
            count += 4
        part = skeleton.read_obj("\n".join(lines) + "\n")["Torso"]
        self.assertEqual(len(part.points), 24)
        self.assertEqual(len(skeleton.pieces(part)), 1)

    def test_whole_body_counts_each_limb_twice(self):
        volumes = {"Head": 1.0, "Torso": 16.0, "Tail": 3.0, "Thigh": 0.5}
        self.assertAlmostEqual(skeleton.whole(volumes), 21)
        self.assertAlmostEqual(skeleton.whole(volumes, ("Tail",)), 18)


@unittest.skipUnless(HAVE, NEEDS)
class ArchiveTest(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as made:
            made.writestr("Creature.obj", animal_text())
        self.data = buffer.getvalue()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "hulls.zip"
        self.path.write_bytes(self.data)

    def test_archive_with_another_checksum_is_refused(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            skeleton.member(self.path, "Creature.obj")

    def test_one_file_is_read_from_the_expected_archive(self):
        digest = hashlib.sha256(self.data).hexdigest()
        with mock.patch.object(skeleton, "THEROPODS_SHA256", digest):
            self.assertEqual(skeleton.member(self.path, "Creature.obj"), animal_text())
            with (
                mock.patch.object(skeleton, "LARGEST", 10),
                self.assertRaisesRegex(ValueError, "claims"),
            ):
                skeleton.member(self.path, "Creature.obj")


@unittest.skipUnless(HAVE, NEEDS)
class EstimateTest(unittest.TestCase):
    def table(self):
        found = (
            donors("bird", BIRDS)
            + donors("crocodilian", CROCS)
            + donors(
                "lepidosaur", {"Head": 1.2, "Torso": 1.0, "Tail": 2.0, "Thigh": 5.0}
            )
        )
        return source.Table(tuple(found), "", {}, {}, True)

    def heldout(self, folder, sha=None):
        cell = {
            rule: {"n": 6, "signed": [-20.0, -50.0, 25.0]}
            for rule in (MEDIAN, MEAN, LOG_FIT)
        }
        designs = {name for names in fossil.OUTSIDE.values() for name in names}
        path = Path(folder) / "results.json"
        path.write_text(
            json.dumps(
                {
                    "source": {"archive_sha256": sha or source.SHA256},
                    "holdouts": {
                        name: {"cells": {"Body without tail": cell}} for name in designs
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    def build(self, folder, sha=None):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as made:
            made.writestr("Creature.obj", animal_text())
        hulls = Path(folder) / "hulls.zip"
        hulls.write_bytes(buffer.getvalue())
        digest = hashlib.sha256(buffer.getvalue()).hexdigest()
        with (
            mock.patch.object(skeleton, "THEROPODS_SHA256", digest),
            mock.patch.object(source, "table", return_value=self.table()),
        ):
            results = fossil.build(
                hulls, "Creature", Path("unused.zip"), self.heldout(folder, sha)
            )
            return results, fossil.shapes(hulls, "Creature", results)

    def test_missing_region_is_borrowed_and_named(self):
        table = self.table()
        predict, borrowed = fossil.learned(
            table.group("bird"), table.group("crocodilian"), MEDIAN
        )
        self.assertEqual(borrowed, ["Tail"])
        self.assertAlmostEqual(predict["Tail"](2.0), 6.0)
        self.assertAlmostEqual(predict["Thigh"](2.0), 8.0)
        self.assertNotIn("Neck", predict)

    def test_estimate_sums_the_hulls_a_region_was_cut_into(self):
        rules = {"Tail": factor(3.0), "Torso": factor(2.0)}
        found = fossil.estimate({"Tail": [2.0, 0.5, 0.0], "Torso": [16.0]}, rules)
        self.assertEqual(found, {"Tail": 7.5, "Torso": 32.0})
        with self.assertRaisesRegex(ValueError, "Head"):
            fossil.estimate({"Head": [1.0]}, rules)

    def test_mass_uses_lighter_neck_and_torso_and_counts_both_limbs(self):
        volumes = {"Head": 1.0, "Neck": 1.0, "Torso": 1.0, "Thigh": 1.0, "MT": 0.5}
        self.assertEqual(fossil.mass(volumes), 1000 + 800 + 850 + 2000 + 1000)
        # Only the neck and the metatarsus are held at their hulls.
        hulls = {
            "Head": [2.0],
            "Neck": [0.75, 0.5],
            "Torso": [3.0],
            "Thigh": [3.0],
            "MT": [0.4],
        }
        self.assertEqual(
            fossil.floored(volumes, hulls),
            {"Head": 1.0, "Neck": 1.25, "Torso": 1.0, "Thigh": 1.0, "MT": 0.5},
        )

    def test_implied_volume_is_median_then_lowest_then_highest(self):
        found = fossil.implied(10.0, [-20.0, -50.0, 25.0])
        self.assertEqual([round(v, 3) for v in found], [12.5, 8.0, 20.0])

    def test_every_number_follows_from_the_made_up_ratios(self):
        with tempfile.TemporaryDirectory() as folder:
            results, drawn = self.build(folder)
        self.assertEqual(results["animal"], "Creature")
        self.assertEqual(results["extent_m"], [10, 4, 2])
        self.assertEqual(results["regions"]["Tail"]["parts"], ["Tail1", "tail2"])
        self.assertEqual(results["regions"]["Thigh"]["copies"], 2)
        # Head 1 + torso 16 + both thighs 1, and the tail as two hulls of 2 and 0.5.
        self.assertEqual(results["hull_whole_body"]["each_piece"], 20.5)
        self.assertEqual(results["regions"]["Tail"]["pieces"], 2)
        self.assertEqual(results["primary"], "each_piece")
        # The torso at 850 kilograms per cubic metre and the rest at 1000.
        self.assertEqual(results["hull_mass_kg"]["each_piece"], 4500 + 16 * 850)
        bird = results["estimates"]["bird"]
        self.assertEqual(bird[PLAIN_HULL]["borrowed"], [])
        self.assertEqual(bird[MEDIAN]["borrowed"], ["Tail"])
        # The tail comes from the ten non-avian donors, whose middle ratio is 2.5.
        self.assertEqual(
            bird[MEDIAN]["each_piece"]["regions"],
            {"Head": 1.0, "Torso": 24.0, "Tail": 6.25, "Thigh": 2.0},
        )
        self.assertEqual(bird[MEDIAN]["each_piece"]["body"], 35.25)
        self.assertEqual(bird[MEDIAN]["each_piece"]["body_without_tail"], 29.0)
        self.assertEqual(bird[MEDIAN]["each_piece"]["mass_kg"], 11250 + 24 * 850)
        croc = results["estimates"]["crocodilian"][MEDIAN]
        self.assertEqual(croc["borrowed"], [])
        self.assertEqual(croc["one_hull"]["body_without_tail"], 1 + 20 + 2 * 2.5)
        # An exact power law is an exact ratio, so the fitted line agrees with it.
        fitted = results["estimates"]["crocodilian"][LOG_FIT]["one_hull"]
        self.assertAlmostEqual(fitted["body_without_tail"], 26.0, places=3)
        implied = croc["implied_body_without_tail"]
        self.assertEqual(set(implied), set(fossil.OUTSIDE["crocodilian"]))
        self.assertEqual(implied["bird_from_crocodilian"]["volume"], [32.5, 20.8, 52.0])
        self.assertNotIn("implied_body_without_tail", bird[PLAIN_HULL])
        # The torso hull is 16 and the largest donor's is 0.05.
        self.assertEqual(results["reach"]["bird"]["Torso"]["times_larger"], 320.0)
        self.assertNotIn("Tail", results["reach"]["bird"])
        self.assertEqual(json.loads(fossil.dump(results)), results)
        # The drawn shapes hold the estimated volumes.
        self.assertEqual(set(drawn), {"bones", "bird", "crocodilian"})
        self.assertAlmostEqual(skeleton.hull_volume(drawn["bird"]["Torso"][0]), 24.0)
        self.assertAlmostEqual(
            skeleton.hull_volume(drawn["crocodilian"]["Thigh"][0]), 2.5
        )
        # Each piece of the tail is widened on its own and they add up to the estimate.
        self.assertEqual(len(drawn["bones"]["Tail"]), 2)
        self.assertAlmostEqual(
            sum(skeleton.hull_volume(piece) for piece in drawn["bird"]["Tail"]), 6.25
        )

    def test_results_from_another_table_are_refused(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "different table"),
        ):
            self.build(folder, sha="0" * 64)

    def test_figure_is_well_formed_and_draws_both_views(self):
        with tempfile.TemporaryDirectory() as folder:
            results, drawn = self.build(folder)
        root = ElementTree.fromstring(outline.figure(results, drawn))
        space = "{http://www.w3.org/2000/svg}"
        polygons = root.findall(f"{space}polygon")
        # Five pieces in the side view. From above the thigh is drawn on both sides.
        self.assertEqual(len(polygons), 3 * (5 + 6))
        text = " ".join(node.text or "" for node in root.iter(f"{space}text"))
        for words in (
            "Creature",
            "Side",
            "From above",
            "1 m",
            "bird factors",
            "crocodilian",
        ):
            self.assertIn(words, text)
        dashed = [p for p in polygons if p.get("stroke-dasharray")]
        self.assertEqual(len(dashed), 11)


def model_file(folder, skin=(1, 2, 4), closed=True):
    """A made-up model: a box for a skin, a smaller box, and three resting joints."""
    scene = trimesh.Scene()
    box = trimesh.creation.box(extents=skin)
    if not closed:
        box.update_faces(np.arange(len(box.faces)) > 0)
    scene.add_geometry(box, node_name="Skin")
    scene.add_geometry(trimesh.creation.box(extents=(0.1, 0.1, 0.1)), node_name="Eye")
    for name, place in (
        ("DEF-thigh.L", (0, 1, 0)),
        ("DEF-shin.L", (0, 0.5, 0)),
        ("DEF-metatarsus.L", (0, 0.5, 0.25)),
        ("DEF-head", (0, 0, 1)),
        ("DEF-upperarm.L", (0, 1, 1.5)),
        ("DEF-thigh.R", (1, 1, 0)),
        ("Camera", (9, 9, 9)),
    ):
        matrix = np.eye(4)
        matrix[:3, 3] = place
        scene.graph.update(
            frame_to=name, frame_from=scene.graph.base_frame, matrix=matrix
        )
    path = Path(folder) / "model.glb"
    path.write_bytes(scene.export(file_type="glb"))
    return path


@unittest.skipUnless(HAVE, NEEDS)
class SectionTest(unittest.TestCase):
    def test_slices_of_a_box_have_its_cross_section(self):
        part = skeleton.read_obj(box("Torso", (1, 2, 3), (2, 3, 4))[0])["Torso"]
        for axis, area in ((0, 12), (1, 8), (2, 6)):
            low = part.points[:, axis].min()
            found = skeleton.section_areas(
                part.points,
                part.faces,
                axis,
                np.array([low - 1, low + 0.5, low + 1, low + 9]),
            )
            np.testing.assert_allclose(found, [0, area, area, 0], atol=1e-9)

    def test_slices_add_up_to_the_volume(self):
        rng = np.random.default_rng(3)
        corners, faces = skeleton.hull_mesh(rng.normal(size=(60, 3)))
        edges = np.linspace(corners[:, 0].min(), corners[:, 0].max(), 2001)
        middle = (edges[:-1] + edges[1:]) / 2
        areas = skeleton.section_areas(corners, faces, 0, middle)
        self.assertAlmostEqual(
            float(areas.sum() * (edges[1] - edges[0])),
            skeleton.hull_volume(corners),
            places=4,
        )

    def test_hollow_inside_a_solid_is_subtracted(self):
        outer = skeleton.read_obj(box("A", (0, 0, 0), (4, 4, 4))[0])["A"]
        inner = skeleton.read_obj(box("B", (1, 1, 1), (2, 2, 2))[0])["B"]
        points = np.vstack([outer.points, inner.points])
        # The inner box faces inward, as the wall of a cavity does.
        faces = [
            *outer.faces,
            *(tuple(i + 8 for i in reversed(face)) for face in inner.faces),
        ]
        found = skeleton.section_areas(points, faces, 0, np.array([0.5, 2.0]))
        np.testing.assert_allclose(found, [16, 12], atol=1e-9)

    def test_faces_are_fanned_into_triangles(self):
        self.assertEqual(
            skeleton.triangles([(0, 1, 2, 3), (4, 5, 6)]).tolist(),
            [[0, 1, 2], [0, 2, 3], [4, 5, 6]],
        )


@unittest.skipUnless(HAVE, NEEDS)
class ModelTest(unittest.TestCase):
    def test_skin_is_the_largest_closed_piece_and_joints_are_the_rig(self):
        with tempfile.TemporaryDirectory() as folder:
            path = model_file(folder)
            model = artistic.read(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(model.sha256, digest)
        self.assertAlmostEqual(model.volume, 8.0, places=5)
        self.assertAlmostEqual(model.length, 4.0, places=5)
        self.assertEqual(
            sorted(model.joints),
            [
                "DEF-head",
                "DEF-metatarsus.L",
                "DEF-shin.L",
                "DEF-thigh.L",
                "DEF-thigh.R",
                "DEF-upperarm.L",
            ],
        )
        self.assertEqual(model.joints["DEF-thigh.L"].tolist(), [0, 1, 0])

    def test_open_skin_is_refused(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "closed"),
        ):
            artistic.read(model_file(folder, closed=False))

    def test_volume_goes_with_the_cube_of_each_anchor(self):
        found = skeleton.regions(skeleton.read_obj(animal_text()))
        with tempfile.TemporaryDirectory() as folder:
            model = artistic.read(model_file(folder))
        compared = artistic.compare(model, found, 10.0)
        anchors = compared["anchors"]
        # The made-up skeleton has no shank and no arm, so three anchors apply.
        self.assertEqual(list(anchors), ["whole length", "thigh", "head"])
        # The head pivot is a metre short of the skin's front face, whose
        # corners are half a unit to the side and one up or down. The head
        # hull is a unit cube.
        self.assertAlmostEqual(anchors["head"]["model_units"], 1.5, places=5)
        self.assertAlmostEqual(anchors["head"]["skeleton_m"], math.sqrt(3), places=6)
        self.assertAlmostEqual(anchors["whole length"]["scale"], 2.5, places=5)
        self.assertAlmostEqual(
            anchors["whole length"]["volume_m3"], 8 * 2.5**3, places=3
        )
        # Hip to knee is 0.5 in the model. The thigh hull is 0.5 by 2 by 0.5,
        # so its greatest length is corner to corner.
        scale = math.sqrt(4.5) / 0.5
        self.assertAlmostEqual(anchors["thigh"]["skeleton_m"], math.sqrt(4.5), places=6)
        self.assertAlmostEqual(anchors["thigh"]["scale"], scale, places=5)
        self.assertAlmostEqual(anchors["thigh"]["length_m"], 4 * scale, places=4)
        self.assertAlmostEqual(anchors["thigh"]["volume_m3"], 8 * scale**3, places=2)
        self.assertAlmostEqual(
            artistic.chain(model.joints, artistic.ANCHORS["thigh and shank"][0]), 0.75
        )

    def test_trunk_is_measured_between_the_tops_of_the_limb_hulls(self):
        thigh, at = box("Thigh", (1, -2, 0.5), (0.5, 2, 0.5))
        arm, _ = box("UpperArm", (4, -1, 0.5), (0.5, 1, 0.5), at)
        found = skeleton.regions(skeleton.read_obj(thigh + "\n" + arm + "\n"))
        np.testing.assert_allclose(
            artistic.above(found["Thigh"].points), [1.25, 0, 0.75]
        )
        with tempfile.TemporaryDirectory() as folder:
            model = artistic.read(model_file(folder))
        trunk = artistic.compare(model, found, 10.0)["anchors"]["hip to shoulder"]
        # The pivots are 1.5 apart in the model and the hull tops 3 apart.
        self.assertAlmostEqual(trunk["model_units"], 1.5, places=6)
        self.assertAlmostEqual(trunk["skeleton_m"], 3.0, places=6)
        self.assertAlmostEqual(trunk["volume_m3"], 64.0, places=3)

    def test_contours_of_a_box_are_its_outline(self):
        with tempfile.TemporaryDirectory() as folder:
            model = artistic.read(model_file(folder))
        # Seen along its length the skin is a 1 by 2 rectangle: four edges.
        edges = artistic.contours(model, 2)
        self.assertEqual(edges.shape, (4, 2, 3))
        self.assertAlmostEqual(
            float(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1).sum()), 6
        )
        # In the skeleton's axes the model's length runs along X and its width along Z.
        moved = artistic.placed(
            edges, 2.0, np.array([0.0, 1.0, 0.0]), np.array([5.0, 0, 0])
        )
        np.testing.assert_allclose(
            np.ptp(moved.reshape(-1, 3), axis=0), [0, 4, 2], atol=1e-6
        )
        np.testing.assert_allclose(
            moved.reshape(-1, 3).max(axis=0), [9, 0, 1], atol=1e-6
        )
        np.testing.assert_allclose(artistic.hips(model), [0.5, 1, 0])

    def test_profile_is_in_metres_from_the_tail_tip(self):
        with tempfile.TemporaryDirectory() as folder:
            model = artistic.read(model_file(folder))
        x, area = artistic.profile(model, 3.0, stations=8)
        np.testing.assert_allclose(x, np.arange(0.75, 12, 1.5), atol=1e-5)
        np.testing.assert_allclose(area, 2 * 9.0, atol=1e-4)

    def test_chart_draws_every_body_and_the_model(self):
        with tempfile.TemporaryDirectory() as folder:
            results, drawn = EstimateTest().build(folder)
            model = artistic.read(model_file(folder))
        along = fossil.curves(drawn, stations=40)
        self.assertEqual(set(along), {"bones", "bird", "crocodilian"})
        x, area = along["bird"]
        # Slices add up to the body: both thighs counted.
        self.assertAlmostEqual(
            float(area.sum() * (x[1] - x[0])),
            results["estimates"]["bird"][MEDIAN]["each_piece"]["body"],
            delta=0.2,
        )
        found = skeleton.regions(skeleton.read_obj(animal_text()))
        results["model"] = {"drawn_at": "thigh", **artistic.compare(model, found, 10.0)}
        along["model"] = artistic.profile(model, 4.0, stations=40)
        root = ElementTree.fromstring(outline.profile(results, along))
        space = "{http://www.w3.org/2000/svg}"
        self.assertEqual(len(root.findall(f"{space}polyline")), 3)
        self.assertEqual(len(root.findall(f"{space}polygon")), 1)
        text = " ".join(node.text or "" for node in root.iter(f"{space}text"))
        for words in (
            "Creature",
            "Bone hulls",
            "Bird factors",
            "Finished model",
            "same thigh length",
            "610.9",
            "tail tip",
        ):
            self.assertIn(words, text)
        without = dict(along)
        del without["model"]
        self.assertEqual(
            len(
                ElementTree.fromstring(outline.profile(results, without)).findall(
                    f"{space}polyline"
                )
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
