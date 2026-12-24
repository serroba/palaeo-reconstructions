"""Rings round bone hulls, the solids lofted through them and a study planned from them.

Every shape, animal, archive and factor here is made up. Neither published
dataset is needed to run these tests and none of it is repeated.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "trimesh"))
if HAVE:
    import numpy as np
    from bodyvolume import envelope, sample, skeleton, source, study, surface
    from bodyvolume.estimate import Animal

NEEDS = "needs NumPy, SciPy and trimesh"
# A value that should be zero comes out as rounding noise near 1e-17, and the
# last digit of that noise differs between machines. Wherever a compared value
# can be zero, allow this much either way. The shapes here are about 1 across.
NOISE = 1e-12
CORNERS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
# The six faces of that box, each wound to face outward, counted from 0.
QUADS = [
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
]
# A made-up skeleton: name of each hull, its low corner and its size.
PARTS = (
    ("Torso", (0, 0, -1), (4, 2, 2)),
    ("Tail1", (-2, 0.5, -0.5), (2, 1, 1)),
    ("tail2", (-4, 0.75, -0.25), (2, 0.5, 0.5)),
    ("Head", (4, 0.5, -0.5), (1, 1, 1)),
    ("Thigh", (1, -2, 0.5), (0.5, 2, 0.5)),
    ("pd1", (1, -2.2, 0.5), (0.6, 0.2, 0.2)),
    ("pd2", (1, -2.2, 0.8), (0.6, 0.2, 0.2)),
)
HULLS = {"Head": 1.0, "Torso": 16.0, "Tail": 2.5, "Thigh": 0.5, "Pes": 0.048}
# Made-up volumes to scale each region to. The head's is below its hull.
WANTED = {
    "bird": {"Head": 0.81, "Torso": 20.0, "Tail": 5.0, "Thigh": 2.0, "Pes": 0.096},
    "crocodilian": {"Head": 1.0, "Torso": 24.0, "Tail": 7.5, "Thigh": 1.5, "Pes": 0.06},
}


def box(low, size):
    """The eight corners of a box."""
    return np.array(low, dtype=float) + np.array(CORNERS, dtype=float) * np.array(
        size, dtype=float
    )


def animal_text():
    """The made-up skeleton as the text of an OBJ file."""
    lines = []
    for at, (name, low, size) in enumerate(PARTS):
        lines.append(f"o {name}")
        lines += [
            "v " + " ".join(f"{c:g}" for c in corner) for corner in box(low, size)
        ]
        lines += ["f " + " ".join(str(8 * at + i + 1) for i in quad) for quad in QUADS]
    return "\n".join(lines) + "\n"


def bones():
    return skeleton.regions(skeleton.read_obj(animal_text()))


def prism(outline, length=1.0):
    """Points of a bar along X whose cut across X is a flat outline in Y and Z."""
    return np.array([(x, y, z) for x in (0.0, length) for y, z in outline])


def inside(ring, point, slack=1e-9):
    """True if a flat point is in a ring whose corners go round anticlockwise."""
    edge = np.roll(ring, -1, axis=0) - ring
    to = point - ring
    return bool((edge[:, 0] * to[:, 1] - edge[:, 1] * to[:, 0] >= -slack).all())


def turn(degrees):
    return np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])


@unittest.skipUnless(HAVE, NEEDS)
class SurfaceTest(unittest.TestCase):
    def test_faces_are_fanned_from_their_first_corner(self):
        fanned = surface.fan([(4, 5, 6, 7), (0, 1, 2)])
        self.assertEqual(fanned.tolist(), [[4, 5, 6], [4, 6, 7], [0, 1, 2]])
        self.assertEqual(surface.fan([]).shape, (0, 3))

    def test_volume_of_a_box_wherever_it_stands(self):
        for low in ((0, 0, 0), (-7, 3, 11)):
            self.assertAlmostEqual(surface.enclosed(box(low, (2, 3, 4)), QUADS), 24.0)

    def test_surface_facing_inward_counts_as_negative(self):
        inward = [quad[::-1] for quad in QUADS]
        self.assertAlmostEqual(
            surface.enclosed(box((0, 0, 0), (1, 1, 1)), inward), -1.0
        )

    def test_closed_means_every_edge_is_shared_once_each_way(self):
        self.assertTrue(surface.closed(QUADS))
        self.assertFalse(surface.closed(QUADS[:-1]))
        self.assertFalse(surface.closed([QUADS[0][::-1], *QUADS[1:]]))
        self.assertFalse(surface.closed([*QUADS, QUADS[0]]))


@unittest.skipUnless(HAVE, NEEDS)
class RingTest(unittest.TestCase):
    def test_even_directions_divide_a_full_turn(self):
        found = envelope.even(4)
        np.testing.assert_allclose(
            found, [turn(a) for a in (45, 135, 225, 315)], atol=NOISE
        )

    def test_ring_holds_every_point_and_every_side_touches_one(self):
        points = np.random.default_rng(7).normal(size=(40, 2))
        outward = envelope.even(16)
        ring = envelope.around(points, outward)
        self.assertTrue(all(inside(ring, point) for point in points))
        farthest = (points @ outward.T).max(axis=0)
        for k, way in enumerate(outward):
            # Side k runs from corner k to the next and lies against the points.
            self.assertAlmostEqual(float(ring[k] @ way), farthest[k])
            self.assertAlmostEqual(float(ring[(k + 1) % 16] @ way), farthest[k])

    def test_ring_goes_round_anticlockwise(self):
        ring = envelope.around(
            np.random.default_rng(1).normal(size=(9, 2)), envelope.even(12)
        )
        x, y = ring[:, 0], ring[:, 1]
        self.assertGreater(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()), 0)

    def test_one_point_gives_a_ring_shrunk_onto_it(self):
        ring = envelope.around(np.array([[2.0, 3.0]]), envelope.even(8))
        np.testing.assert_allclose(ring, np.tile([2.0, 3.0], (8, 1)), atol=NOISE)

    def test_ring_halfway_between_two_has_corners_halfway(self):
        rng = np.random.default_rng(3)
        outward = envelope.even(10)
        low = envelope.reach(rng.normal(size=(20, 2)), outward)
        high = envelope.reach(rng.normal(size=(20, 2)) * 3 + 1, outward)
        both = envelope.polygon(np.stack([low, high]), outward)
        np.testing.assert_allclose(
            both[0], envelope.polygon(low, outward), atol=NOISE
        )
        np.testing.assert_allclose(
            envelope.polygon((low + high) / 2, outward),
            (both[0] + both[1]) / 2,
            atol=NOISE,
        )

    def test_middle_is_the_centre_of_area_not_of_the_corners(self):
        tapered = np.array([(0, 0), (4, 0), (4, 1), (0, 3)], dtype=float)
        np.testing.assert_allclose(envelope.middle(tapered), [5 / 3, 13 / 12])

    def test_middle_of_a_ring_without_area_is_the_mean_of_its_corners(self):
        np.testing.assert_allclose(envelope.middle(np.tile([2.0, 3.0], (6, 1))), [2, 3])
        line = np.array([(0, 0), (1, 1), (2, 2), (1, 1)], dtype=float)
        np.testing.assert_allclose(envelope.middle(line), [1, 1])


@unittest.skipUnless(HAVE, NEEDS)
class CutTest(unittest.TestCase):
    def setUp(self):
        self.piece = envelope.solid(box((0, 0, 0), (2, 1, 1)))

    def test_cut_through_a_box_is_its_cross_section(self):
        met = envelope.cut(self.piece, 0, 0.5)
        self.assertTrue((met[:, 0] == 0.5).all())
        np.testing.assert_allclose(np.ptp(met, axis=0), [0, 1, 1], atol=NOISE)

    def test_cut_at_the_very_end_is_the_end_face_and_past_it_nothing(self):
        self.assertEqual(len(envelope.cut(self.piece, 0, 2.0)), 4)
        self.assertEqual(len(envelope.cut(self.piece, 0, 2.5)), 0)

    def test_stretch_between_two_stations_keeps_the_corners_in_it(self):
        held = envelope.swept(self.piece, 0, 1.5, 3.0)
        self.assertEqual(float(held[:, 0].min()), 1.5)
        self.assertEqual(float(held[:, 0].max()), 2.0)


@unittest.skipUnless(HAVE, NEEDS)
class FacingTest(unittest.TestCase):
    def test_sides_turn_to_face_the_way_a_box_does(self):
        found = envelope.facing([box((0, 0, 0), (3, 1, 2))], 0, 8)
        self.assertEqual(found.shape, (8, 2))
        np.testing.assert_allclose(np.linalg.norm(found, axis=1), 1.0)
        for degrees in (0, 90, 180, 270):
            self.assertLess(
                float(np.linalg.norm(found - turn(degrees), axis=1).min()), 1e-9
            )
        # The other four keep the middle of a part no face looks into.
        angles = np.degrees(np.arctan2(found[:, 1], found[:, 0])) % 360
        spare = [a for a in angles if min(a % 90, 90 - a % 90) > 1e-6]
        self.assertEqual(len(spare), 4)
        for angle in spare:
            self.assertAlmostEqual(angle % 45, 22.5)

    def test_directions_go_round_once(self):
        points = np.random.default_rng(5).normal(size=(60, 3)) * (3, 1, 1)
        found = envelope.facing([points], 0)
        steps = np.diff(np.unwrap(np.arctan2(found[:, 1], found[:, 0])))
        self.assertGreaterEqual(float(steps.min()), envelope.LEAST * (1 - 1e-9))
        self.assertLess(float(steps.sum()), 2 * math.pi)

    def test_the_most_surface_in_a_part_wins_it(self):
        # Two long sides face 10 and 30 degrees. With eight sides both fall in
        # the first part, and the longer one is the one a ring side faces.
        start = np.zeros(2)
        along_10, along_30 = turn(100), turn(120)
        outline = [
            start,
            start + 1 * along_10,
            start + 1 * along_10 + 3 * along_30,
            (-4.0, -1.0),
        ]
        found = envelope.facing([prism(outline)], 0, 8)
        self.assertLess(float(np.linalg.norm(found - turn(30), axis=1).min()), 1e-9)
        self.assertGreater(float(np.linalg.norm(found - turn(10), axis=1).min()), 0.1)

    def test_two_sides_never_face_almost_the_same_way(self):
        # Long sides that face 44.8 and 45.2 degrees fall either side of the
        # line between two parts. The shorter gives way to its part's middle.
        start = np.zeros(2)
        corner = start + 2 * turn(134.8)
        outline = [start, corner, corner + 1 * turn(135.2), (-2.0, 0.0)]
        found = envelope.facing([prism(outline)], 0, 8)
        self.assertLess(float(np.linalg.norm(found - turn(44.8), axis=1).min()), 1e-9)
        self.assertLess(float(np.linalg.norm(found - turn(67.5), axis=1).min()), 1e-9)
        about_45 = np.linalg.norm(found - turn(45), axis=1) < 2 * envelope.LEAST
        self.assertEqual(int(about_45.sum()), 1)


@unittest.skipUnless(HAVE, NEEDS)
class LoftTest(unittest.TestCase):
    def setUp(self):
        self.bone = box((0, 0, -0.5), (2, 1, 1))
        self.body = envelope.loft([self.bone], 0, rings=8, sides=8)

    def volume(self, body, scale=1.0):
        return surface.enclosed(envelope.shaped(body, scale), body.faces)

    def test_box_is_lofted_as_itself(self):
        self.assertTrue(surface.closed(self.body.faces))
        self.assertAlmostEqual(self.volume(self.body), 2.0)
        self.assertEqual(self.body.rings.shape[1:], (8, 3))
        self.assertEqual(len(self.body.sides), (len(self.body.stations) - 1) * 8)
        self.assertEqual([len(cap) for cap in self.body.caps], [8, 8])

    def test_rings_lie_flat_across_the_axis_from_one_end_to_the_other(self):
        stations = self.body.stations
        self.assertEqual((float(stations[0]), float(stations[-1])), (0.0, 2.0))
        self.assertTrue((np.diff(stations) > 0).all())
        self.assertTrue((self.body.rings[:, :, 0] == stations[:, None]).all())
        np.testing.assert_allclose(
            self.body.centres[:, 1:],
            np.tile([0.5, 0.0], (len(stations), 1)),
            atol=NOISE,
        )
        self.assertEqual(self.body.across, (1, 2))

    def test_limb_is_lofted_along_its_own_length(self):
        body = envelope.loft([box((1, -2, 0.5), (0.5, 2, 0.5))], 1, rings=6)
        self.assertEqual(body.across, (2, 0))
        self.assertEqual(
            (float(body.stations[0]), float(body.stations[-1])), (-2.0, 0.0)
        )
        self.assertAlmostEqual(self.volume(body), 0.5)
        self.assertTrue(surface.closed(body.faces))

    def test_solid_holds_a_made_up_bone_and_little_more(self):
        points = np.random.default_rng(11).normal(size=(80, 3)) * (2.0, 0.6, 0.3)
        body = envelope.loft([points], 0)
        hull = skeleton.hull_volume(points)
        length = float(np.ptp(points[:, 0]))
        beyond = envelope.outside(body, envelope.shaped(body), points)
        self.assertLess(float(beyond.max()), 1e-3 * length)
        self.assertGreater(self.volume(body), hull * (1 - 1e-3))
        self.assertLess(self.volume(body), hull * 1.03)

    def test_blunt_step_between_two_pieces_is_held_whole(self):
        wide, narrow = box((0, 0, 0), (1, 1, 1)), box((1, 0.3, 0.3), (1, 0.4, 0.4))
        body = envelope.loft([wide, narrow], 0)
        self.assertIn(1.0, body.stations.tolist())
        both = np.vstack([wide, narrow])
        self.assertLess(
            float(envelope.outside(body, envelope.shaped(body), both).max()), 1e-9
        )
        self.assertGreater(self.volume(body), 1.16)
        self.assertLess(self.volume(body), 1.16 * 1.001)

    def test_gap_between_two_pieces_is_bridged(self):
        body = envelope.loft([box((0, 0, 0), (1, 1, 1)), box((2, 0, 0), (1, 1, 1))], 0)
        self.assertTrue(((body.stations > 1) & (body.stations < 2)).any())
        self.assertAlmostEqual(self.volume(body), 3.0)

    def test_piece_ends_that_all_but_meet_share_one_ring(self):
        body = envelope.loft(
            [box((0, 0, 0), (1, 1, 1)), box((1 + 1e-9, 0, 0), (1, 1, 1))], 0
        )
        near = body.stations[np.abs(body.stations - 1) < 1e-6]
        self.assertEqual(len(near), 1)

    def test_scaling_keeps_length_and_centres_and_squares_the_volume(self):
        moved = envelope.shaped(self.body, 1.5).reshape(self.body.rings.shape)
        self.assertTrue((moved[:, :, 0] == self.body.rings[:, :, 0]).all())
        # A centre at zero comes out as rounding noise, which differs by machine.
        np.testing.assert_allclose(
            moved.mean(axis=1), self.body.rings.mean(axis=1), atol=NOISE
        )
        np.testing.assert_allclose(
            np.ptp(moved[0], axis=0), [0, 1.5, 1.5], atol=NOISE
        )
        self.assertAlmostEqual(self.volume(self.body, 1.5), 2.0 * 2.25)

    def test_fitted_scale_holds_the_target(self):
        scale = envelope.fitted(self.body, 3.0)
        self.assertAlmostEqual(scale, math.sqrt(1.5))
        self.assertAlmostEqual(self.volume(self.body, scale), 3.0)
        with self.assertRaises(ValueError):
            envelope.fitted(self.body, 0.0)

    def test_distance_outside_is_measured_across_the_axis(self):
        points = envelope.shaped(self.body)
        where = np.array(
            [(1.0, 0.5, 0.0), (1.0, 2.0, 0.0), (1.0, 0.5, -1.25), (-5.0, 0.5, 0.0)]
        )
        # The last point is past the end but inside the end's outline.
        np.testing.assert_allclose(
            envelope.outside(self.body, points, where), [0, 1.0, 0.75, 0], atol=NOISE
        )

    def test_bone_shows_outside_a_solid_scaled_below_it(self):
        shrunk = envelope.shaped(self.body, 0.5)
        beyond = envelope.outside(self.body, shrunk, self.bone)
        np.testing.assert_allclose(beyond, math.hypot(0.25, 0.25))


@unittest.skipUnless(HAVE, NEEDS)
class SampleTest(unittest.TestCase):
    def test_made_up_plan_is_closed_and_adds_up(self):
        numbers, arrays = sample.plan()
        self.assertEqual(numbers["shapes"], ["bones", "wide"])
        along = {
            name: about["lofted_along"] for name, about in numbers["regions"].items()
        }
        self.assertEqual(along, {"Torso": "x", "Thigh": "y", "Pes": None})
        for name, about in numbers["regions"].items():
            if about["lofted_along"]:
                faces = (
                    arrays[f"skin.{name}.sides"].tolist()
                    + arrays[f"skin.{name}.caps"].tolist()
                )
            else:
                faces = arrays[f"skin.{name}.triangles"].tolist()
            self.assertTrue(surface.closed(faces), name)
            for shape in numbers["shapes"]:
                self.assertAlmostEqual(
                    surface.enclosed(arrays[f"skin.{name}.{shape}"], faces),
                    about["volume"][shape],
                )
            self.assertAlmostEqual(
                about["volume"]["wide"],
                about["volume"]["bones"] * sample.WIDER[name] ** 2,
            )
            self.assertEqual(about["pieces"], 2 if name == "Pes" else 1)
        hulls = {name: about["hull"] for name, about in numbers["regions"].items()}
        for name, volume in {"Torso": 0.18, "Thigh": 0.01, "Pes": 0.0048}.items():
            self.assertAlmostEqual(hulls[name], volume)
        self.assertAlmostEqual(numbers["hull_whole_body"], 0.18 + 2 * 0.01 + 2 * 0.0048)
        for shape in numbers["shapes"]:
            self.assertAlmostEqual(
                numbers["whole_body"][shape],
                sum(
                    r["copies"] * r["volume"][shape]
                    for r in numbers["regions"].values()
                ),
            )


@unittest.skipUnless(HAVE, NEEDS)
class PlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = bones()
        cls.numbers, cls.arrays = study.build(cls.found, WANTED)

    def faces(self, name):
        if f"skin.{name}.triangles" in self.arrays:
            return self.arrays[f"skin.{name}.triangles"].tolist()
        return (
            self.arrays[f"skin.{name}.sides"].tolist()
            + self.arrays[f"skin.{name}.caps"].tolist()
        )

    def test_made_up_hulls_are_what_the_plan_reads(self):
        self.assertEqual(list(self.numbers["regions"]), list(HULLS))
        for name, volume in HULLS.items():
            self.assertAlmostEqual(self.numbers["regions"][name]["hull"], volume)
        self.assertEqual(self.numbers["shapes"], ["bones", "bird", "crocodilian"])

    def test_each_region_is_lofted_along_its_length_but_feet_stay_hulls(self):
        along = {
            name: about["lofted_along"]
            for name, about in self.numbers["regions"].items()
        }
        self.assertEqual(
            along, {"Head": "x", "Torso": "x", "Tail": "x", "Thigh": "y", "Pes": None}
        )
        self.assertIsNone(self.numbers["regions"]["Pes"]["rings"])
        self.assertIsNone(self.numbers["regions"]["Pes"]["bones_outside_mm"])
        self.assertEqual(self.numbers["regions"]["Tail"]["pieces"], 2)
        self.assertEqual(self.numbers["regions"]["Pes"]["pieces"], 2)

    def test_every_solid_is_closed_and_holds_what_the_plan_says(self):
        for name, about in self.numbers["regions"].items():
            faces = self.faces(name)
            self.assertTrue(surface.closed(faces), name)
            for shape in self.numbers["shapes"]:
                self.assertAlmostEqual(
                    surface.enclosed(self.arrays[f"skin.{name}.{shape}"], faces),
                    about["volume"][shape],
                )

    def test_solid_of_bones_alone_is_the_box_it_wraps(self):
        for name in ("Head", "Torso", "Thigh", "Pes"):
            self.assertAlmostEqual(
                self.numbers["regions"][name]["volume"]["bones"], HULLS[name]
            )
        # The tail steps from one box to a smaller one, which costs a sliver.
        tail = self.numbers["regions"]["Tail"]["volume"]["bones"]
        self.assertGreater(tail, 2.5)
        self.assertLess(tail, 2.5 * 1.001)

    def test_other_shapes_hold_the_volume_they_were_scaled_to(self):
        for name, about in self.numbers["regions"].items():
            for shape, wanted in WANTED.items():
                self.assertEqual(about["target"][shape], wanted[name])
                self.assertAlmostEqual(about["volume"][shape], wanted[name])
                self.assertAlmostEqual(
                    about["scale"][shape],
                    math.sqrt(wanted[name] / about["volume"]["bones"]),
                )
            self.assertEqual(about["scale"]["bones"], 1.0)

    def test_whole_body_counts_each_limb_twice(self):
        for shape, wanted in WANTED.items():
            total = sum(
                v * (2 if name in ("Thigh", "Pes") else 1) for name, v in wanted.items()
            )
            self.assertAlmostEqual(self.numbers["whole_body"][shape], total)
            self.assertAlmostEqual(self.numbers["target_whole_body"][shape], total)
        self.assertAlmostEqual(
            self.numbers["hull_whole_body"], 16 + 2.5 + 1 + 2 * 0.548
        )

    def test_bones_stay_inside_unless_a_region_is_scaled_below_them(self):
        for name in ("Head", "Torso", "Tail", "Thigh"):
            outside = self.numbers["regions"][name]["bones_outside_mm"]
            self.assertLess(outside["bones"], 1e-6)
            self.assertLess(outside["crocodilian"], 1e-6)
        # A head of 0.81 is the unit box scaled to 0.9 across: 5 cm each way.
        head = self.numbers["regions"]["Head"]["bones_outside_mm"]["bird"]
        self.assertAlmostEqual(head, math.hypot(50, 50))

    def test_published_rule_widens_each_hull_about_its_own_centre(self):
        faces = self.arrays["bone.Tail.1.faces"].tolist()
        self.assertTrue(surface.closed(faces))
        each = [
            surface.enclosed(self.arrays[f"bone.Tail.{count}.bird"], faces)
            for count in (1, 2)
        ]
        self.assertAlmostEqual(sum(each), WANTED["bird"]["Tail"])
        for count in (1, 2):
            before = self.arrays[f"bone.Tail.{count}.bones"]
            after = self.arrays[f"bone.Tail.{count}.bird"]
            np.testing.assert_allclose(
                after.mean(axis=0), before.mean(axis=0), atol=NOISE
            )
            np.testing.assert_allclose(
                np.ptp(after, axis=0) / np.ptp(before, axis=0), [1, 2**0.5, 2**0.5]
            )
        # A foot's solid is those widened hulls themselves.
        np.testing.assert_allclose(
            self.arrays["skin.Pes.bird"],
            np.vstack([self.arrays[f"bone.Pes.{count}.bird"] for count in (1, 2)]),
            atol=NOISE,
        )

    def test_region_that_fits_no_plan_is_refused(self):
        with self.assertRaises(KeyError):
            study.build(self.found, {"bird": {"Head": 1.0}})


@unittest.skipUnless(HAVE, NEEDS)
class CommandTest(unittest.TestCase):
    def table(self):
        ratios = {
            "bird": {"Head": 1.0, "Torso": 1.5, "Thigh": 4.0, "Pes": 2.0},
            "crocodilian": {
                "Head": 0.9,
                "Torso": 1.25,
                "Tail": 3.0,
                "Thigh": 3.0,
                "Pes": 1.5,
            },
            "lepidosaur": {
                "Head": 1.2,
                "Torso": 1.0,
                "Tail": 3.0,
                "Thigh": 5.0,
                "Pes": 2.5,
            },
        }
        found = [
            Animal(
                f"{group}_{i}",
                group,
                {region: 0.01 * (i + 1) for region in each},
                {region: 0.01 * (i + 1) * ratio for region, ratio in each.items()},
            )
            for group, each in ratios.items()
            for i in range(5)
        ]
        return source.Table(tuple(found), "", {}, {}, True)

    def test_command_writes_the_plan_and_its_numbers(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as made:
            made.writestr("Creature.obj", animal_text())
        digest = hashlib.sha256(buffer.getvalue()).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            hulls = Path(folder) / "hulls.zip"
            hulls.write_bytes(buffer.getvalue())
            out, made_in = Path(folder) / "out", Path(folder) / "made"
            argv = ["study.py", str(hulls), "unused.zip", "--animal", "Creature"]
            argv += ["--out", str(out), "--build", str(made_in)]
            with (
                mock.patch.object(skeleton, "THEROPODS_SHA256", digest),
                mock.patch.object(source, "table", return_value=self.table()),
                mock.patch.object(sys, "argv", argv),
                mock.patch("builtins.print"),
            ):
                study.main()
            plan = json.loads((made_in / "plan.json").read_text(encoding="utf-8"))
            arrays = np.load(made_in / "plan.npz", allow_pickle=False)
            numbers = json.loads((out / "envelope.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["animal"], "Creature")
            self.assertEqual(plan["version"], study.VERSION)
            self.assertEqual(plan["source"]["hulls"]["archive_sha256"], digest)
            self.assertEqual(plan["titles"]["bones"], "Bones only")
            self.assertEqual(plan["settings"]["sides"], envelope.CORNERS)
            # The made-up donors' skin is an exact multiple of their hull.
            torso = plan["regions"]["Torso"]
            self.assertAlmostEqual(torso["target"]["bird"], 16 * 1.5)
            self.assertAlmostEqual(torso["volume"]["crocodilian"], 16 * 1.25)
            # No bird here has a tail, so its factor comes from the others.
            self.assertAlmostEqual(plan["regions"]["Tail"]["target"]["bird"], 2.5 * 3.0)
            self.assertAlmostEqual(
                plan["whole_body"]["bird"], plan["target_whole_body"]["bird"]
            )
            self.assertEqual(
                len(arrays["skin.Torso.bird"]), len(arrays["skin.Torso.bones"])
            )
            # The page's copy holds the same numbers to four figures.
            self.assertEqual(numbers["regions"]["Torso"]["target"]["bird"], 24.0)
            self.assertEqual(set(numbers), set(plan))


if __name__ == "__main__":
    unittest.main()
