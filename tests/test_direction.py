"""How far a skin stands off the hull of its bones, by direction.

Every solid, animal and archive here is made up, so that each answer is
known beforehand. The published scan is not needed to run these tests
and none of it is repeated. The last tests read the numbers and the
pictures the review saved, and draw the pictures again from the numbers.
"""

import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
if HAVE:
    import numpy as np
    from bodyvolume import direction, direction_chart, envelope
    from bodyvolume.estimate import Animal

NEEDS = "needs NumPy and SciPy"
REVIEW = ROOT / "docs" / "body-volume" / "direction-v1"
# The twelve triangles of a box whose corners are counted x first, then y, then z.
BOX = (
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
)  # fmt: skip


def box(low, high):
    """The corners and triangles of a box between two corners."""
    corners = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    return np.array(corners, dtype=float), np.array(BOX, dtype=np.int64)


def joined(*surfaces):
    """Several surfaces as one: their points one after another, their triangles renumbered."""
    points, faces, count = [], [], 0
    for corners, triangles in surfaces:
        points.append(corners)
        faces.append(triangles + count)
        count += len(corners)
    return np.vstack(points), np.vstack(faces)


def solid(low, high):
    """A box as a hull to be cut: across, along, up."""
    return envelope.solid(box(low, high)[0])


def skin(low, high):
    return direction.mesh(*box(low, high))


def TWO_HULLS():
    """Two hulls of one region, the second half the size of the first each way, meeting at 5.25 of 10."""
    return [solid((-1, 0, -0.5), (1, 5.25, 0.5)), solid((-0.5, 5.25, -0.25), (0.5, 10, 0.25))]


def tube(half_wide, half_tall, twist, low=0.0, high=10.0, rings=81, round_=96):
    """An oval tube along the second axis that leans over more and more towards its low end.

    `twist` is the lean in degrees at the low end. The high end stands upright.
    """
    points = []
    for ring in range(rings):
        share = ring / (rings - 1)
        lean = math.radians(twist * (1 - share))
        for step in range(round_):
            angle = 2 * math.pi * step / round_
            x, z = half_wide * math.cos(angle), half_tall * math.sin(angle)
            points.append(
                (x * math.cos(lean) - z * math.sin(lean), low + (high - low) * share, x * math.sin(lean) + z * math.cos(lean))
            )
    faces = []
    for ring in range(rings - 1):
        for step in range(round_):
            a, b = ring * round_ + step, ring * round_ + (step + 1) % round_
            faces.extend(((a, b, b + round_), (a, b + round_, a + round_)))
    return direction.mesh(np.array(points), np.array(faces, dtype=np.int64))


@unittest.skipUnless(HAVE, NEEDS)
class Axes(unittest.TestCase):
    def test_a_frame_is_square_and_puts_the_animals_right_across(self):
        axes = direction.frame(np.array([0.0, 2.0, 0.0]), np.array([0.0, 0.3, 1.0]))
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(axes, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0)
        # An animal that faces the other way has its right on the other side.
        back = direction.frame(np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(back[:, 0], [-1.0, 0.0, 0.0], atol=1e-12)

    def test_a_region_that_runs_straight_up_is_refused(self):
        with self.assertRaises(ValueError):
            direction.frame(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 3.0]))

    def test_the_leading_way_is_the_longest_and_is_turned_to_a_target(self):
        points = np.array([(t, t, 0.1 * (t % 2)) for t in range(10)], dtype=float)
        way = direction.leading(points)
        self.assertAlmostEqual(abs(float(way @ np.array([1.0, 1.0, 0.0]))) / math.sqrt(2), 1.0, places=3)
        target = np.array([-1.0, -1.0, 0.0])
        self.assertGreater(float(direction.towards(way, target) @ target), 0)
        self.assertGreater(float(direction.towards(-way, target) @ target), 0)

    def test_a_tapering_region_is_pointed_at_its_thick_end(self):
        thin = box((-0.1, 0, -0.1), (0.1, 5, 0.1))[0]
        thick = box((-1, 5, -1), (1, 10, 1))[0]
        points = np.vstack([thin, thick])
        for along in (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])):
            np.testing.assert_allclose(direction.thick_end_first(points, along), [0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            direction.thick_end_first(thick[:1], np.array([0.0, 1.0, 0.0]))


@unittest.skipUnless(HAVE, NEEDS)
class Surfaces(unittest.TestCase):
    def test_a_point_no_triangle_uses_is_left_out(self):
        points = np.array([(0, 0, 0), (9, 9, 9), (1, 0, 0), (0, 1, 0), (7, 7, 7)], dtype=float)
        made = direction.mesh(points, np.array([(0, 2, 3)], dtype=np.int64))
        np.testing.assert_allclose(made.corners, points[[0, 2, 3]])
        self.assertEqual(sorted(map(tuple, made.edges.tolist())), [(0, 1), (0, 2), (1, 2)])

    def test_an_obj_file_is_read_with_its_faces_fanned(self):
        text = "# made up\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\nv 0 0 1\nf -1 -5 -4\n"
        points, faces = direction.read_surface(text)
        self.assertEqual(points.shape, (5, 3))
        self.assertEqual(faces.tolist(), [[0, 1, 2], [0, 2, 3], [4, 0, 1]])
        for bad in ("v 0 0 0\nf 1 2 3\n", "v 0 0 0\nf 1 -2 1\n"):
            with self.assertRaises(ValueError):
                direction.read_surface(bad)

    def test_the_area_inside_an_outline(self):
        square = np.array([(0, 0), (2, 0), (2, 3), (0, 3)], dtype=float)
        self.assertAlmostEqual(direction.area(square), 6.0)
        self.assertAlmostEqual(direction.area(square[::-1]), 6.0)


@unittest.skipUnless(HAVE, NEEDS)
class Placed(unittest.TestCase):
    """A hull 2 across and 1 high, and skins round it whose reach is known."""

    HULL = ((-1, 0, -0.5), (1, 10, 0.5))

    def test_a_skin_twice_the_hull_both_ways(self):
        found = direction.slabs([solid(*self.HULL)], skin((-2, 0, -1), (2, 10, 1)))
        self.assertEqual(len(found), direction.SLABS)
        self.assertAlmostEqual(found[0].along, 0.025)
        self.assertAlmostEqual(found[-1].along, 0.975)
        for slab in found:
            self.assertAlmostEqual(slab.length, 0.5)
            for kind in ("wide", "tall", "above", "below"):
                self.assertAlmostEqual(getattr(slab, kind), 2.0, places=9, msg=kind)
            self.assertAlmostEqual(slab.sides_apart, 0.0, places=9)
            # Two outlines of one shape, one twice the other: four times the area.
            self.assertAlmostEqual(direction.area(slab.cover) / direction.area(slab.ring), 4.0, places=9)

    def test_a_skin_that_hangs_low_is_split_above_and_below(self):
        found = direction.slabs([solid(*self.HULL)], skin((-3, 0, -1.5), (3, 10, 0.5)))
        for slab in found:
            self.assertAlmostEqual(slab.wide, 3.0, places=9)
            self.assertAlmostEqual(slab.tall, 2.0, places=9)
            self.assertAlmostEqual(slab.above, 1.0, places=9)
            self.assertAlmostEqual(slab.below, 3.0, places=9)

    def test_a_skin_that_leans_to_one_side_is_told(self):
        found = direction.slabs([solid(*self.HULL)], skin((-1, 0, -1), (3, 10, 1)))
        for slab in found:
            self.assertAlmostEqual(slab.wide, 2.0, places=9)
            self.assertAlmostEqual(slab.sides_apart, 0.5, places=9)

    def test_a_slab_with_no_skin_beside_it_is_left_out(self):
        # The skin starts inside the eleventh slab. A slab takes what lies on its own two stations too.
        short = skin((-2, 5.25, -1), (2, 10, 1))
        found = direction.slabs([solid(*self.HULL)], short)
        self.assertEqual(len(found), 10)
        self.assertAlmostEqual(found[0].along, 0.525)
        every = direction.cuts([solid(*self.HULL)], short)
        self.assertEqual([slab is None for slab in every], [True] * 10 + [False] * 10)
        self.assertIsNone(direction.outlines(every[0]))

    def test_a_slab_takes_all_the_skin_it_is_given(self):
        both = direction.mesh(*joined(box((-2, 0, -1), (2, 10, 1)), box((-2, 0, -9), (2, 10, -8))))
        for slab in direction.slabs([solid(*self.HULL)], both):
            self.assertAlmostEqual(slab.below, 18.0, places=9)
            self.assertAlmostEqual(slab.above, 2.0, places=9)

    def test_two_hulls_of_one_region_are_cut_as_one(self):
        # They meet inside the eleventh slab, which then holds the wider of the two.
        found = direction.slabs(TWO_HULLS(), skin((-2, 0, -1), (2, 10, 1)))
        self.assertEqual([round(slab.wide, 9) for slab in found], [2.0] * 11 + [4.0] * 9)
        self.assertEqual([round(slab.tall, 9) for slab in found], [2.0] * 11 + [4.0] * 9)

    def test_the_outlines_kept_for_drawing_have_the_hulls_half_height_as_their_unit(self):
        every = direction.cuts([tube(1.0, 0.5, 0.0)], tube(2.0, 1.5, 0.0))
        kept = direction.outlines(every[3])
        self.assertAlmostEqual(kept["along"], 0.175)
        hull, cover = np.array(kept["hull"]), np.array(kept["skin"])
        self.assertEqual(hull.shape, (direction.SIDES, 2))
        # The unit is half the height of the hull's 48-sided outline, which stands a little off a round hull.
        np.testing.assert_allclose([hull[:, 1].min(), hull[:, 1].max()], [-1.0, 1.0], atol=2e-3)
        np.testing.assert_allclose([hull[:, 0].min(), hull[:, 0].max()], [-2.0, 2.0], atol=0.03)
        np.testing.assert_allclose([cover[:, 1].min(), cover[:, 1].max()], [-3.0, 3.0], atol=0.03)
        np.testing.assert_allclose([cover[:, 0].min(), cover[:, 0].max()], [-4.0, 4.0], atol=0.04)


@unittest.skipUnless(HAVE, NEEDS)
class Upright(unittest.TestCase):
    """A skin that is not placed on its bones, and lies over as a dead animal's tail does."""

    def test_an_oval_is_the_same_about_its_two_axes_only(self):
        angles = np.linspace(0, 2 * math.pi, 400, endpoint=False)
        oval = np.stack([np.cos(angles), 2 * np.sin(angles)], axis=1)
        scores = direction.unlike(oval)
        self.assertEqual(len(scores), direction.LINES)
        self.assertLess(scores[0], 1e-3)
        self.assertLess(scores[90], 1e-3)
        self.assertGreater(scores[45], 0.2)
        leant = direction.turned(oval, 30.0)
        self.assertEqual(int(np.argmin(direction.unlike(leant)[60:180])) + 60, 120)

    def test_points_are_turned_from_across_towards_up(self):
        np.testing.assert_allclose(direction.turned(np.array([(1.0, 0.0)]), 90.0), [(0.0, 1.0)], atol=1e-12)
        np.testing.assert_allclose(direction.turned(np.array([(0.0, 1.0)]), 90.0), [(-1.0, 0.0)], atol=1e-12)

    def test_the_upright_is_followed_and_never_taken_for_the_line_across(self):
        angles = np.linspace(0, 2 * math.pi, 400, endpoint=False)
        oval = np.stack([np.cos(angles), 2 * np.sin(angles)], axis=1)
        self.assertEqual(direction.leaning(direction.turned(oval, 10.0), 90.0), 100.0)
        self.assertEqual(direction.leaning(direction.turned(oval, -12.0), 90.0), 78.0)
        # An upright that has gone farther than one slab allows is followed as far as that.
        self.assertEqual(direction.leaning(direction.turned(oval, 40.0), 90.0), 90.0 + direction.WINDOW)
        # The line across is as good a mirror as the upright. It is too far round to be tried.
        self.assertEqual(direction.leaning(oval, 90.0), 90.0)
        self.assertLess(direction.unlike(oval)[0], direction.STEADY)
        # A round outline says nothing, and the upright stays where it was.
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self.assertEqual(direction.leaning(circle, 97.0), 97.0)

    def test_a_tube_that_lies_over_is_measured_as_if_it_stood(self):
        hull = tube(0.5, 1.0, 0.0)
        lying = tube(1.5, 2.0, 60.0, low=100.0, high=130.0)
        found = direction.slabs([hull], lying, placed=False)
        self.assertEqual(len(found), direction.SLABS)
        for slab in found:
            self.assertAlmostEqual(slab.wide, 3.0, delta=0.06)
            self.assertAlmostEqual(slab.tall, 2.0, delta=0.04)
            self.assertAlmostEqual(slab.hull_lean, 0.0, delta=1.0)
        self.assertAlmostEqual(found[-1].skin_lean, 0.0, delta=3.0)
        self.assertAlmostEqual(found[0].skin_lean, 60.0, delta=3.0)
        leans = [slab.skin_lean for slab in found]
        self.assertEqual(leans, sorted(leans, reverse=True))
        # Taken as it lies, the same tube would be said to be far wider towards its tip.
        self.assertGreater(direction.slabs([hull], tube(1.5, 2.0, 60.0), placed=True)[0].wide, 3.6)

    def test_a_skin_measured_by_itself_has_no_above_or_below(self):
        found = direction.slabs([solid((-1, 0, -0.5), (1, 10, 0.5))], skin((48, -7, 9), (52, 3, 11)), placed=False)
        summed = direction.summed(found, False)
        self.assertFalse(summed["bones_placed_in_skin"])
        self.assertNotIn("above", summed)
        self.assertNotIn("sides_apart", summed)
        self.assertAlmostEqual(summed["wide"]["median"], 2.0, places=9)
        self.assertAlmostEqual(summed["tall"]["median"], 2.0, places=9)
        self.assertEqual(summed["most_lean_deg"], {"hull": 0.0, "skin": 0.0})
        self.assertIn("skin_lean_deg", summed["by_slab"][0])


@unittest.skipUnless(HAVE, NEEDS)
class Summed(unittest.TestCase):
    def test_the_middle_value_the_middle_half_and_the_ends(self):
        self.assertEqual(
            direction.spread([5, 1, 4, 2, 3]),
            {"median": 3.0, "lower_quartile": 2.0, "upper_quartile": 4.0, "least": 1.0, "most": 5.0},
        )
        with self.assertRaises(ValueError):
            direction.spread([])

    def test_a_slab_is_in_one_third_of_its_region(self):
        self.assertEqual(
            [direction.third_of(along) for along in (0.025, 0.325, 0.375, 0.65, 0.675, 0.975, 1.0)],
            ["tail_end", "tail_end", "middle", "middle", "head_end", "head_end", "head_end"],
        )

    def test_a_region_is_summed_whole_and_by_thirds(self):
        found = direction.summed(direction.slabs(TWO_HULLS(), skin((-2, 0, -1), (2, 10, 1))), True, unit=0.001)
        self.assertEqual(found["slabs"], 20)
        self.assertTrue(found["bones_placed_in_skin"])
        self.assertAlmostEqual(found["wide"]["median"], 2.0)
        self.assertAlmostEqual(found["wide"]["upper_quartile"], 4.0)
        self.assertAlmostEqual(found["wide"]["least"], 2.0)
        self.assertAlmostEqual(found["wide"]["most"], 4.0)
        self.assertAlmostEqual(found["thirds"]["tail_end"]["wide"], 2.0)
        self.assertAlmostEqual(found["thirds"]["head_end"]["wide"], 4.0)
        self.assertAlmostEqual(found["sides_apart"], 0.0)
        self.assertAlmostEqual(found["by_slab"][0]["hull_width_m"], 0.002)
        self.assertAlmostEqual(found["by_slab"][-1]["hull_width_m"], 0.001)
        self.assertAlmostEqual(found["by_slab"][0]["hull_height_m"], 0.001)
        # Eleven slabs hold 4 times their hull's outline and nine hold 16 times an outline a quarter as large.
        self.assertAlmostEqual(found["outline_volume"], 10 / (5.5 / 4 + 4.5 / 16), places=6)

    def test_saved_numbers_are_rounded_compared_and_written_a_row_a_line(self):
        made = {"a": {"b": 1.23456789, "c": [0.000123456789, 3]}, "rows": [{"x": 1.0}, {"x": 2.0}], "n": 7, "s": "é"}
        kept = direction.rounded(made)
        self.assertEqual(kept["a"], {"b": 1.23457, "c": [0.000123457, 3]})
        self.assertEqual(direction.differences(kept, made), [])
        text = direction.dump(kept)
        self.assertEqual(json.loads(text), kept)
        self.assertIn('\n  {"x": 1.0},\n', text)
        self.assertIn("é", text)
        apart = direction.differences(
            {"a": 1.0, "b": [1, 2], "c": "x", "d": 1, "e": 2.0, "g": {"h": [3.0]}},
            {"a": 1.001, "b": [1], "c": "y", "f": 2, "e": 2.0001, "g": {"h": [4.0]}},
        )
        self.assertEqual(len(apart), 6)
        self.assertIn("/g/h/0: 3.0 against 4.0", apart)
        self.assertEqual(direction.differences({"a": 0.0}, {"a": 1e-12}), [])


@unittest.skipUnless(HAVE, NEEDS)
class MadeUpAnimals(unittest.TestCase):
    """A fossil's arrays and a living animal's archive, each of boxes whose answers are known."""

    def arrays(self, folder, limb_share):
        body = box((-0.6, -6, -0.6), (0.6, 6, 0.6))
        limb = box((0.6, -2.9, -1.2), (1.0, -1.1, -0.6))
        points, faces = joined(body, limb)
        held = {
            "skin": points + [40.0, 0.0, 3.0],
            "faces": faces,
            "share": np.array([1.0] * 8 + [limb_share] * 8),
            "head": np.array([40.0, -6.5, 3.0]),
            "hull Neck 1": box((-0.25, -6, -0.25), (0.25, -5, 0.25))[0] + [40.0, 0.0, 3.0],
            "hull Neck 2": box((-0.25, -5, -0.25), (0.25, -4, 0.25))[0] + [40.0, 0.0, 3.0],
            "hull Torso 1": box((-0.5, -4, -0.5), (0.5, 0, 0.5))[0] + [40.0, 0.0, 3.0],
        }
        for number in range(4):
            held[f"hull Tail {number + 1}"] = (
                box((-0.25, 1.5 * number, -0.25), (0.25, 1.5 * number + 1.5, 0.25))[0] + [40.0, 0.0, 3.0]
            )
        path = Path(folder) / "made-up.npz"
        np.savez(path, **held)
        return path

    def test_a_fossils_body_is_measured_without_its_limbs(self):
        with tempfile.TemporaryDirectory() as folder:
            found = direction.fossil(self.arrays(folder, 0.0))
        self.assertEqual(found["skin_points"], 16)
        self.assertEqual(found["points_of_the_body"], 8)
        for name, ratio in (("Neck", 2.4), ("Torso", 1.2), ("Tail", 2.4)):
            region = found["regions"][name]
            self.assertEqual(region["slabs"], 20, name)
            for kind in ("wide", "tall", "above", "below"):
                self.assertAlmostEqual(region[kind]["median"], ratio, places=6, msg=f"{name} {kind}")
                self.assertAlmostEqual(region[kind]["least"], ratio, places=6, msg=f"{name} {kind}")
            self.assertEqual(list(region["by_share"]), ["0.5", "0.75", "0.9", "0.98"])
            self.assertEqual(sorted(region["outlines"]), ["head_end", "middle", "tail_end"])
        self.assertAlmostEqual(found["regions"]["Torso"]["hull_length_m"], 4.0)
        self.assertAlmostEqual(found["regions"]["Tail"]["hull_length_m"], 6.0)

    def test_where_a_limbs_skin_begins_moves_the_trunks_width_and_is_told(self):
        with tempfile.TemporaryDirectory() as folder:
            found = direction.fossil(self.arrays(folder, 0.6))
        trunk = found["regions"]["Torso"]
        self.assertEqual(found["points_of_the_body"], 16)
        # The limb hangs beside ten of the trunk's twenty slabs, on the animal's left as it faces -Y.
        self.assertAlmostEqual(trunk["wide"]["most"], 1.6, places=6)
        self.assertAlmostEqual(trunk["wide"]["least"], 1.2, places=6)
        self.assertAlmostEqual(trunk["wide"]["median"], 1.4, places=6)
        self.assertAlmostEqual(trunk["by_share"]["0.5"]["wide"], 1.4, places=6)
        self.assertAlmostEqual(trunk["by_share"]["0.75"]["wide"], 1.2, places=6)
        self.assertAlmostEqual(trunk["below"]["most"], 2.4, places=6)
        self.assertAlmostEqual(trunk["sides_apart"], 0.125, places=6)
        self.assertAlmostEqual(found["regions"]["Neck"]["wide"]["most"], 2.4, places=6)

    def archive(self, folder):
        """A scan whose length runs along z, whose right is -x and whose up is +y."""

        def obj(surface, scale=1.0, shift=(0.0, 0.0, 0.0)):
            points, faces = surface
            lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in (points * scale + shift)]
            lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
            return "\n".join(lines) + "\n"

        def taper(wide_far, wide_near, far, near):
            """A box along z that is one width at `far` and another at `near`."""
            corners = [
                (sx * w / 2, sy * w / 2, z)
                for sx in (-1, 1)
                for sy in (-1, 1)
                for z, w in ((far, wide_far), (near, wide_near))
            ]
            return np.array(corners, dtype=float), np.array(BOX, dtype=np.int64)

        hulls = {
            "Torso": obj(box((-3, -1, 0), (3, 1, 10))),
            "Neck": obj(box((-0.5, -0.5, 10), (0.5, 0.5, 12))),
            "Skull-left": obj(box((-1, -1, 12), (0, 1, 14))),
            "Skull-right": obj(box((0, -1, 12), (1, 1, 14))),
            "RFemur": obj(box((-6, -1, 0), (-4, 0, 1))),
            "RHumerus": obj(box((-6, -1, 9), (-4, 0, 10))),
            # The tail's hulls are in another unit about another place, thick end at the body.
            "Tail1": obj(box((-1, -1, -4), (1, 1, 0)), 0.001, (5.0, 5.0, 5.0)),
            "Tail2": obj(box((-0.5, -0.5, -8), (0.5, 0.5, -4)), 0.001, (5.0, 5.0, 5.0)),
        }
        skins = {
            "Torso": obj(box((-4, -3, 0), (4, 2, 10))),
            "Neck": obj(box((-1.5, -1, 10), (1.5, 1.5, 12))),
            "Tail": obj(taper(1.5, 3.0, -8.0, 0.0)),
        }
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as made:
            for name, text in hulls.items():
                made.writestr(f"Alligator/ConvexHulls/{name}_hull.obj", text)
            for name, text in skins.items():
                made.writestr(f"Alligator/BodyVolumes/{name}_Skin_C.obj", text)
        path = Path(folder) / "Alligator.zip"
        path.write_bytes(data.getvalue())
        return path, hashlib.sha256(data.getvalue()).hexdigest()

    def test_a_scan_is_measured_in_the_animals_own_axes(self):
        published = Animal(
            direction.ALLIGATOR_NAME,
            "crocodilian",
            {"Neck": 2e-9, "Torso": 120e-9, "Tail": 24e-9},
            {"Neck": 15e-9, "Torso": 400e-9, "Tail": 42e-9},
        )
        table = types.SimpleNamespace(animals=[published])
        with tempfile.TemporaryDirectory() as folder:
            path, checksum = self.archive(folder)
            with self.assertRaises(ValueError):
                direction.alligator(path)
            work = Path(folder) / "work"
            found = direction.alligator(path, table, work, expected=checksum)
            again = direction.alligator(path, table, work, expected=checksum)
            self.assertEqual(len(list(work.glob("*.npz"))), 11)
            with self.assertRaises(ValueError):
                direction.alligator(path, types.SimpleNamespace(animals=[]), work, expected=checksum)
        self.assertEqual(direction.rounded(found), direction.rounded(again))
        np.testing.assert_allclose(found["axes_in_the_scan"]["along"], [0, 0, 1], atol=1e-9)
        np.testing.assert_allclose(found["axes_in_the_scan"]["across"], [-1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(found["axes_in_the_scan"]["up"], [0, 1, 0], atol=1e-9)
        trunk = found["regions"]["Torso"]
        self.assertAlmostEqual(trunk["wide"]["median"], 8 / 6, places=6)
        self.assertAlmostEqual(trunk["tall"]["median"], 2.5, places=6)
        self.assertAlmostEqual(trunk["above"]["median"], 2.0, places=6)
        self.assertAlmostEqual(trunk["below"]["median"], 3.0, places=6)
        neck = found["regions"]["Neck"]
        self.assertAlmostEqual(neck["wide"]["median"], 3.0, places=6)
        self.assertAlmostEqual(neck["above"]["median"], 3.0, places=6)
        self.assertAlmostEqual(neck["below"]["median"], 2.0, places=6)
        tail = found["regions"]["Tail"]
        self.assertFalse(tail["bones_placed_in_skin"])
        self.assertNotIn("above", tail)
        self.assertEqual(tail["slabs"], 20)
        self.assertAlmostEqual(tail["hull_length_m"], 8 * direction.SCAN_UNIT, places=9)
        # The skin is 3 across at the body and 1.5 at the tip, over hulls 2 and then 1 across.
        self.assertAlmostEqual(tail["by_slab"][-1]["wide"], 1.5, delta=0.02)
        self.assertAlmostEqual(tail["by_slab"][0]["wide"], 1.59375, delta=0.02)
        self.assertAlmostEqual(tail["by_slab"][-1]["tall"], tail["by_slab"][-1]["wide"], places=6)
        checks = found["checks"]
        self.assertAlmostEqual(checks["Torso"]["hull_m3"], 120e-9, places=15)
        self.assertAlmostEqual(checks["Torso"]["skin_m3"], 400e-9, places=15)
        self.assertAlmostEqual(checks["Torso"]["published_ratio"], 400 / 120)
        self.assertAlmostEqual(checks["Tail"]["hull_m3"], 20e-9, places=15)
        self.assertGreater(checks["Tail"]["one_hull_m3"], checks["Tail"]["hull_m3"])
        self.assertAlmostEqual(checks["Tail"]["skin_m3"], 8 * (9 + 4.5 + 2.25) / 3 * 1e-9, places=15)

    def test_both_pictures_are_drawn_from_what_was_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            path, checksum = self.archive(folder)
            results = {"alligator": direction.alligator(path, expected=checksum)}
            alone = direction_chart.figures(direction.rounded(results))
            results["animals"] = {
                "original": {"label": "made up", **direction.fossil(self.arrays(folder, 0.0))},
                "knees": {"label": "made up", **direction.fossil(self.arrays(folder, 0.6))},
            }
            drawn = direction_chart.figures(direction.rounded(results))
        self.assertEqual(sorted(drawn), ["by-direction.svg", "cross-sections.svg"])
        for name, text in {**drawn, **{"alone " + name: text for name, text in alone.items()}}.items():
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"), name)
            self.assertIn("American alligator", text, name)
            self.assertEqual("eighth refit" in text, not name.startswith("alone"), name)
        # Twelve rows of three animals, less the two the scan's tail cannot say.
        self.assertEqual(drawn["by-direction.svg"].count('stroke-linecap="round"'), 34)
        self.assertEqual(alone["by-direction.svg"].count('stroke-linecap="round"'), 10)
        # A hull and a skin in each of three slabs of three regions for three animals.
        self.assertEqual(drawn["cross-sections.svg"].count('stroke-linejoin="round"'), 27)
        self.assertEqual(drawn["cross-sections.svg"].count(f'fill="{direction_chart.GRID}" stroke='), 27 + 1)


@unittest.skipUnless(HAVE, NEEDS)
class Saved(unittest.TestCase):
    """The numbers and pictures the review holds."""

    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((REVIEW / "results.json").read_text(encoding="utf-8"))

    def test_the_pictures_are_the_saved_numbers_drawn_again(self):
        for name, drawn in direction_chart.figures(self.results).items():
            self.assertEqual((REVIEW / name).read_text(encoding="utf-8"), drawn, name)

    def test_the_scan_was_read_as_its_authors_measured_it(self):
        checks = self.results["alligator"]["checks"]
        for name, check in checks.items():
            self.assertAlmostEqual(check["skin_m3"] / check["published_skin_m3"], 1.0, delta=0.001, msg=name)
        for name in ("Neck", "Torso"):
            self.assertAlmostEqual(checks[name]["hull_m3"] / checks[name]["published_hull_m3"], 1.0, delta=0.001, msg=name)
        # The paper's tail is one hull. The archive's two together hold less.
        self.assertAlmostEqual(checks["Tail"]["one_hull_m3"] / checks["Tail"]["published_hull_m3"], 1.0, delta=0.001)
        self.assertLess(checks["Tail"]["hull_m3"], checks["Tail"]["one_hull_m3"])
        self.assertEqual(self.results["alligator"]["archive_sha256"], direction.ALLIGATOR_SHA256)

    def test_the_numbers_the_review_quotes(self):
        gator = self.results["alligator"]["regions"]
        quoted = {
            ("Neck", "wide"): 3.51, ("Neck", "tall"): 2.36, ("Neck", "above"): 1.79, ("Neck", "below"): 3.24,
            ("Torso", "wide"): 1.13, ("Torso", "tall"): 1.11, ("Torso", "above"): 1.12, ("Torso", "below"): 1.09,
            ("Tail", "wide"): 2.86, ("Tail", "tall"): 1.81,
        }  # fmt: skip
        for (name, kind), value in quoted.items():
            self.assertAlmostEqual(gator[name][kind]["median"], value, delta=0.005, msg=f"alligator {name} {kind}")
        self.assertEqual(gator["Tail"]["most_lean_deg"], {"hull": 42.0, "skin": 61.0})
        self.assertNotIn("above", gator["Tail"])
        refit = self.results["animals"]["knees"]["regions"]
        quoted = {
            ("Neck", "wide"): 1.59, ("Neck", "tall"): 1.94, ("Neck", "above"): 1.54, ("Neck", "below"): 2.48,
            ("Torso", "wide"): 1.43, ("Torso", "tall"): 1.00, ("Torso", "above"): 1.14, ("Torso", "below"): 0.91,
            ("Tail", "wide"): 1.80, ("Tail", "tall"): 1.36, ("Tail", "above"): 1.20, ("Tail", "below"): 1.43,
        }  # fmt: skip
        for (name, kind), value in quoted.items():
            self.assertAlmostEqual(refit[name][kind]["median"], value, delta=0.005, msg=f"refit {name} {kind}")
        self.assertAlmostEqual(refit["Torso"]["by_share"]["0.98"]["wide"], 1.17, delta=0.005)
        self.assertEqual(
            list(self.results["animals"]),
            ["original", "lengths", "body", "wrap", "parts", "seat", "folds", "shared", "knees"],
        )

    def test_no_refit_moved_the_belly(self):
        below = {key: animal["regions"]["Torso"]["below"]["median"] for key, animal in self.results["animals"].items()}
        self.assertLess(max(below.values()), 1.0)
        self.assertAlmostEqual(max(below.values()), min(below.values()), delta=0.001)


if __name__ == "__main__":
    unittest.main()
