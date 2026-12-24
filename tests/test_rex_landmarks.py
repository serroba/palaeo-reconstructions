"""REX-08. The arithmetic behind the head measurements, and the table it produced.

None of this needs Blender. The table is a measurement of an artistic model.
These tests check that it is consistent, not that it matches a fossil.
"""

import hashlib
import json
import math
import unittest
from pathlib import Path

from tools import rex_landmark_maths as rm

ROOT = Path(__file__).resolve().parents[1]
SPECIES = ROOT / "species" / "tyrannosaurus-rex"
TABLE = SPECIES / "reviews" / "rex-08" / "landmarks.json"
# The table is rounded to six places. Two rounded values can differ by this.
ROUNDING = 2e-6


class GeometryTests(unittest.TestCase):
    def assertPoint(self, found, expected, places=9):
        for a, b in zip(found, expected, strict=True):
            self.assertAlmostEqual(a, b, places=places)

    def test_rotate_x_is_right_handed(self):
        self.assertPoint(rm.rotate_x((1, 2, 0), 90), (1, 0, 2))
        self.assertPoint(rm.rotate_x((1, 0, 2), 90), (1, -2, 0))
        self.assertPoint(rm.rotate_x((3, 1, 1), 0), (3, 1, 1))

    def test_a_larger_jaw_angle_lifts_the_front_of_the_jaw(self):
        # The lip tools count the angle up as the jaw closes.
        front = (0, 0.14, 0)
        self.assertGreater(rm.rotate_x(front, 5)[2], front[2])
        self.assertLess(rm.rotate_x(front, -5)[2], front[2])

    def test_off_axis_is_zero_for_a_pure_hinge(self):
        half = math.radians(20) / 2
        self.assertAlmostEqual(rm.off_axis((math.cos(half), math.sin(half), 0, 0)), 0)
        self.assertAlmostEqual(rm.off_axis((math.cos(half), 0, math.sin(half), 0)), 20)

    def test_angle_between(self):
        self.assertAlmostEqual(rm.angle_between((1, 0, 0), (0, 3, 0)), 90)
        self.assertAlmostEqual(rm.angle_between((2, 0, 0), (5, 0, 0)), 0)
        self.assertAlmostEqual(rm.angle_between((1, 0, 0), (-1, 0, 0)), 180)
        with self.assertRaises(ValueError):
            rm.angle_between((0, 0, 0), (1, 0, 0))

    def test_reflect(self):
        self.assertPoint(rm.reflect((2, 3, 4), (1, 0, 0), 0), (-2, 3, 4))
        self.assertPoint(rm.reflect((2, 3, 4), (1, 0, 0), 0.5), (-1, 3, 4))
        normal = rm.unit((0.9, -0.3, 0.1))
        point = (0.02, 0.11, 0.03)
        there = rm.reflect(point, normal, 0.004)
        self.assertPoint(rm.reflect(there, normal, 0.004), point)
        # The midpoint of a point and its image lies on the plane.
        middle = rm.mean([point, there])
        self.assertAlmostEqual(rm.dot(middle, normal), 0.004)

    def test_eigen(self):
        values = [v for v, _ in rm.eigen([[2, 0, 0], [0, 1, 0], [0, 0, 3]])]
        self.assertEqual(values, [1, 2, 3])
        found = rm.eigen([[2, 1, 0], [1, 2, 0], [0, 0, 5]])
        for (value, vector), expected in zip(found, (1, 3, 5), strict=True):
            self.assertAlmostEqual(value, expected)
            turned = [
                sum(row[k] * vector[k] for k in range(3))
                for row in ([2, 1, 0], [1, 2, 0], [0, 0, 5])
            ]
            self.assertPoint(turned, [value * c for c in vector])

    def test_mirror_plane_recovers_a_known_plane(self):
        normal = rm.unit((0.95, 0.2, -0.1))
        offset = 0.013
        points = [
            (0.01 * (i % 5) - 0.02, 0.02 * (i % 7), 0.015 * (i % 3) - 0.01)
            for i in range(60)
        ]
        pairs = [(p, rm.reflect(p, normal, offset)) for p in points]
        found, at = rm.mirror_plane(pairs, (1, 0, 0))
        self.assertPoint(found, normal)
        self.assertAlmostEqual(at, offset)
        # The guess only chooses which way the normal points.
        flipped, behind = rm.mirror_plane(pairs, (-1, 0, 0))
        self.assertPoint(flipped, [-c for c in normal])
        self.assertAlmostEqual(behind, -offset)

    def test_project(self):
        centre, right, up = (0, 0.075, 0.03), (0, -1, 0), (0, 0, 1)
        size = (1400, 1000)
        self.assertEqual(rm.project(centre, centre, right, up, 0.36, size), (700, 500))
        edge = rm.project((0, 0.075 - 0.18, 0.03), centre, right, up, 0.36, size)
        self.assertPoint(edge, (1400, 500))
        higher = rm.project((0, 0.075, 0.04), centre, right, up, 0.36, size)
        self.assertLess(higher[1], 500)
        # Distance toward the camera does not move an orthographic point.
        nearer = rm.project((0.2, 0.075, 0.03), centre, right, up, 0.36, size)
        self.assertEqual(nearer, (700, 500))


class SurfaceTests(unittest.TestCase):
    def test_weld_joins_points_at_one_place(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 4e-7), (2, 0, 0)]
        ids, first = rm.weld(points)
        self.assertEqual(ids, [0, 1, 0, 1, 2])
        self.assertEqual(first, [0, 1, 4])

    def test_neighbours(self):
        self.assertEqual(
            rm.neighbours([(0, 1, 2), (1, 2, 3)], 5),
            [[1, 2], [0, 2, 3], [0, 1, 3], [1, 2], []],
        )

    def test_peaks_on_a_line_of_vertices(self):
        links = [[1], [0, 2], [1, 3], [2, 4], [3]]
        height = dict(enumerate([0, 2, 1, 3, 0.5]))
        # Vertex 2 drowns at height 2 and vertex 4 at height 3. Vertex 0 is the
        # deepest, so it keeps the whole rise to the top of the line.
        self.assertEqual(
            rm.peaks(links, height, set(height)), [(0, 3), (2, 1), (4, 2.5)]
        )

    def test_peaks_looks_only_at_the_members(self):
        links = [[1], [0, 2], [1, 3], [2, 4], [3]]
        height = dict(enumerate([0, 2, 1, 3, 0.5]))
        self.assertEqual(rm.peaks(links, height, {0, 1, 2}), [(0, 2), (2, 1)])
        # Two patches that do not touch each keep their own deepest point.
        self.assertEqual(rm.peaks(links, height, {0, 1, 3, 4}), [(0, 2), (4, 2.5)])

    def test_negated_height_finds_high_points(self):
        links = [[1], [0, 2], [1]]
        up = {0: 1.0, 1: 3.0, 2: 2.0}
        found = rm.peaks(links, {v: -h for v, h in up.items()}, set(up))
        self.assertEqual(found, [(1, 2.0)])

    def test_tooth_and_gum_colours(self):
        ivory, gum, shadow = (0.77, 0.70, 0.58), (0.59, 0.36, 0.31), (0.3, 0.28, 0.2)
        self.assertTrue(rm.is_tooth_colour(ivory))
        self.assertFalse(rm.is_tooth_colour(gum))
        self.assertFalse(rm.is_tooth_colour(shadow))
        self.assertFalse(rm.is_tooth_colour((0, 0, 0)))
        self.assertTrue(rm.is_gum_colour(gum))
        self.assertFalse(rm.is_gum_colour(ivory))
        self.assertFalse(rm.is_gum_colour((0, 0, 0)))

    def test_grow_crosses_edges_and_stops_at_refused_faces(self):
        faces = {0: (0, 1, 2), 1: (1, 2, 3), 2: (2, 3, 4), 3: (3, 4, 5), 4: (5, 6, 7)}
        around = {}
        for face, corners in faces.items():
            for v in corners:
                around.setdefault(v, []).append(face)
        self.assertEqual(rm.grow([0], faces, around, lambda f: True), {0, 1, 2, 3})
        self.assertEqual(rm.grow([0], faces, around, lambda f: f != 2), {0, 1})
        # Face 4 touches face 3 at one corner only. A corner is not an edge.
        self.assertNotIn(4, rm.grow([3], faces, around, lambda f: True))
        self.assertEqual(rm.grow([2], faces, around, lambda f: f != 2), set())

    def test_nearest_measures_in_plan(self):
        tips = [(0, 0, 0), (1, 0, 9), (0, 1, 0)]
        self.assertEqual(rm.nearest((0.9, 0.1, 0), tips), 1)
        self.assertEqual(rm.nearest((0.1, 0.1, 50), tips), 0)
        self.assertEqual(rm.nearest((0.5, 0, 0), tips), 0)


class RowTests(unittest.TestCase):
    def test_row_summary_orders_from_the_front(self):
        tips = {"c": (0, 1, 0), "a": (0, 4, 0), "b": (3, 4, 0), "d": (0, 0, 0)}
        row = rm.row_summary(tips)
        self.assertEqual(row["order"], ["a", "b", "c", "d"])
        self.assertEqual((row["first"], row["middle"], row["last"]), ("a", "b", "d"))
        self.assertEqual(row["count"], 4)
        self.assertAlmostEqual(row["length_along_tips"], 3 + math.hypot(3, 3) + 1)
        self.assertAlmostEqual(row["length_straight"], 4)
        self.assertAlmostEqual(row["length_fore_aft"], 4)

    def test_middle_of_an_odd_row_and_an_empty_row(self):
        tips = {n: (0, -n, 0) for n in range(9)}
        self.assertEqual(rm.row_summary(tips)["middle"], 4)
        self.assertEqual(rm.row_summary({}), {"order": [], "count": 0})

    def test_chain_length(self):
        self.assertEqual(rm.chain_length([]), 0)
        self.assertEqual(rm.chain_length([(1, 1, 1)]), 0)
        self.assertAlmostEqual(rm.chain_length([(0, 0, 0), (3, 4, 0), (3, 4, 2)]), 7)

    def test_stations_start_where_lips_v1_put_them(self):
        self.assertIsNone(rm.zone(0.0549))
        self.assertEqual(rm.zone(0.055), "rear")
        self.assertEqual(rm.zone(0.0799), "rear")
        self.assertEqual(rm.zone(0.08), "middle")
        self.assertEqual(rm.zone(0.1299), "middle")
        self.assertEqual(rm.zone(0.13), "front")

    def test_spread(self):
        found = rm.spread([3, 1, 2, 4])
        self.assertEqual((found["count"], found["median"], found["max"]), (4, 3, 4))
        self.assertAlmostEqual(found["rms"], math.sqrt(30 / 4))
        self.assertEqual(rm.spread(range(100))["p95"], 95)
        self.assertEqual(rm.spread([]), {"count": 0})


class RecordTests(unittest.TestCase):
    def test_rounded(self):
        found = rm.rounded({1: (0.12345678, -0.0000001), "b": [True, None, "x", 3]})
        self.assertEqual(found, {"1": [0.123457, 0.0], "b": [True, None, "x", 3]})
        self.assertEqual(math.copysign(1, found["1"][1]), 1)

    def test_as_json_reads_back_and_keeps_points_on_one_line(self):
        record = {
            "tip": [0.1, -0.2, 0.3],
            "frame": [[1.0, 0.0], [0.0, 1.0]],
            "rows": {"order": ["UR1", "UR2"], "count": 2, "none": None, "empty": {}},
            "list": [{"a": 1}, {"b": [2, 3]}],
            "bare": [],
        }
        text = rm.as_json(record)
        self.assertEqual(json.loads(text), record)
        self.assertIn('"tip": [0.1, -0.2, 0.3]', text)
        self.assertIn(' "frame": [\n  [1.0, 0.0],\n  [0.0, 1.0]\n ]', text)

    def test_differences(self):
        a = {"x": [1.0, 2.0], "name": "UR1", "deep": {"n": 3, "flag": True}}
        self.assertEqual(rm.differences(a, json.loads(json.dumps(a))), [])
        near = {"x": [1.0, 2.000001], "name": "UR1", "deep": {"n": 3, "flag": True}}
        self.assertEqual(rm.differences(a, near, 2e-6), [])
        self.assertEqual(len(rm.differences(a, near)), 1)
        self.assertIn("/x/1", rm.differences(a, near)[0])
        other = {"x": [1.0], "name": "UL1", "deep": {"n": 3}}
        found = rm.differences(a, other)
        self.assertEqual(len(found), 3)
        self.assertTrue(any("flag is missing" in line for line in found))
        # True is not the number one.
        self.assertEqual(len(rm.differences({"v": True}, {"v": 1.0})), 1)


class TableTests(unittest.TestCase):
    """The committed table. Rerun `tools/rex_landmarks.py -- --publish` to replace it."""

    @classmethod
    def setUpClass(cls):
        cls.table = json.loads(TABLE.read_text())
        cls.crowns = cls.table["teeth"]["crowns"]

    def test_it_was_measured_on_the_adult_in_this_checkout(self):
        source = self.table["source"]
        master = ROOT / source["file"]
        self.assertEqual(master, SPECIES / "source" / "adult.blend")
        self.assertEqual(
            hashlib.sha256(master.read_bytes()).hexdigest(), source["sha256"]
        )

    def test_it_is_written_the_way_the_tool_writes_it(self):
        self.assertEqual(TABLE.read_text(), rm.as_json(self.table) + "\n")
        self.assertEqual(rm.rounded(self.table), self.table)

    def test_nothing_claims_review_or_a_real_length(self):
        self.assertIn("Specialist review pending", self.table["status"])
        self.assertIn("Not calibrated", self.table["units"])

    def test_every_landmark_says_how_it_was_found_and_what_it_stands_for(self):
        allowed = set(self.table["found_vocabulary"]) - {"proxy_for"}
        for name, mark in self.table["landmarks"].items():
            with self.subTest(name):
                self.assertIn(mark["found"], allowed)
                self.assertTrue(mark["proxy_for"])
                self.assertTrue(mark["how"])
                places = [mark[k] for k in ("head", "jaw") if k in mark]
                self.assertEqual(len(places), 1)
                self.assertEqual(len(places[0]), 3)
        for entry in self.table["unknown"]:
            self.assertTrue(entry["landmark"] and entry["reason"])

    def test_rows_and_crowns_agree(self):
        rows = self.table["teeth"]["rows"]
        named = [name for row in rows.values() for name in row["order"]]
        self.assertEqual(sorted(named), sorted(self.crowns))
        for key, row in rows.items():
            jaw, side = key.split("_")
            tips = {name: self.crowns[name]["tip"] for name in row["order"]}
            again = rm.row_summary(tips)
            self.assertEqual(again["order"], row["order"])
            for name in row["order"]:
                self.assertEqual(
                    (self.crowns[name]["jaw"], self.crowns[name]["side"]), (jaw, side)
                )
            for length in ("length_along_tips", "length_straight", "length_fore_aft"):
                self.assertAlmostEqual(again[length], row[length], delta=ROUNDING * 12)
            for place in ("first", "middle", "last"):
                self.assertEqual(again[place], row[place])
                mark = self.table["landmarks"][f"{key}_{place}_tooth"]
                frame = "head" if jaw == "upper" else "jaw"
                self.assertEqual(mark[frame], self.crowns[row[place]]["tip"])
        self.assertEqual(
            self.table["symmetry"]["tooth_counts"],
            {key: row["count"] for key, row in rows.items()},
        )

    def test_every_crown_has_one_station(self):
        stations = self.table["teeth"]["stations"]["crowns"]
        placed = [name for members in stations.values() for name in members]
        self.assertEqual(sorted(placed), sorted(self.crowns))
        for key, members in stations.items():
            station, side = key.split("_")
            for name in members:
                crown = self.crowns[name]
                self.assertEqual((crown["station"], crown["side"]), (station, side))
                self.assertEqual(rm.zone(crown["tip"][1]), station)

    def test_the_three_review_frames_follow_the_hinge(self):
        rest = self.table["jaw"]["study_rest_deg"]
        chin = self.table["landmarks"]["lower_jaw_front"]["jaw"]
        for frame in ("67", "92", "151"):
            measured = self.table["frames"][frame]
            opening = measured["opening_from_study_rest_deg"]
            self.assertAlmostEqual(
                rest - measured["jaw_angle_deg"], opening, delta=ROUNDING
            )
            for a, b in zip(measured["chin"], rm.rotate_x(chin, -opening), strict=True):
                self.assertAlmostEqual(a, b, delta=ROUNDING)
            self.assertEqual(sorted(measured["tips"]), sorted(self.crowns))
            for name, tip in measured["tips"].items():
                crown = self.crowns[name]
                if crown["jaw"] == "upper":
                    # The upper crowns do not move in the head frame.
                    self.assertLess(rm.distance(tip["tip"], crown["tip"]), 5e-6)
                elif crown["least_jaw_weight"] >= 0.999:
                    # A crown that follows only the jaw sits where the hinge puts it.
                    hinge = rm.rotate_x(crown["tip"], -opening)
                    self.assertLess(rm.distance(tip["tip"], hinge), 3e-5)
                    self.assertLess(tip["off_rigid_hinge"], 3e-5)
        self.assertEqual(self.table["frames"]["151"]["opening_from_study_rest_deg"], 0)
        self.assertGreater(
            self.table["frames"]["92"]["opening_from_study_rest_deg"],
            self.table["frames"]["67"]["opening_from_study_rest_deg"],
        )

    def test_the_crossing_count_repeats_the_lips_v1_table(self):
        poses = self.table["jaw"]["held_poses"]["poses"]
        self.assertEqual(
            poses["bite_sample"]["crossing_triangle_pairs"],
            {"rear": 0, "middle": 21, "front": 0},
        )
        self.assertEqual(
            poses["proposed_rest"]["crossing_triangle_pairs"],
            {"rear": 0, "middle": 0, "front": 0},
        )

    def test_the_views_are_the_ones_the_table_lists(self):
        for name, view in self.table["views"].items():
            self.assertEqual(
                view["files"], [f"views/{frame}-{name}.webp" for frame in (67, 92, 151)]
            )
            for file in view["files"]:
                picture = TABLE.parent / file
                self.assertTrue(picture.is_file(), file)
                self.assertLess(picture.stat().st_size, 400_000, file)
            pivot = rm.project(
                (0, 0, 0),
                view["centre"],
                view["right"],
                view["up"],
                view["width"],
                view["pixels"],
            )
            for a, b in zip(pivot, view["pivot_pixel"], strict=True):
                self.assertAlmostEqual(a, b, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
