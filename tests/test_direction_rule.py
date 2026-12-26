"""Tests for the rule that predicts a trunk's skin from the hull of its bones.

The animals here are made up: fields of reaches whose answers are known,
and boxes in a made-up archive. The last class checks the numbers and
pictures the review holds.
"""

import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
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
    from bodyvolume import direction, direction_rule, direction_rule_chart, envelope

NEEDS = "needs NumPy and SciPy"
REVIEW = ROOT / "docs" / "body-volume" / "direction-v3"
SECOND = ROOT / "docs" / "body-volume" / "direction-v2"
BOX = (
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
)  # fmt: skip


def box(low, high):
    """The corners and triangles of a box between two corners."""
    corners = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    return np.array(corners, dtype=float), np.array(BOX, dtype=np.int64)


def obj(surface):
    points, faces = surface
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in points]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    return "\n".join(lines) + "\n"


def trunk(half_wide=1.0, half_tall=1.0, above=1.0, below=1.0, sides=1.0, slabs=20, long=4.0, taper=0.0):
    """A made-up trunk: an oval hull, and a skin that is the hull grown by three factors blended round.

    With `taper` the hull narrows towards its head end, so that no two
    slabs are alike.
    """
    round_ = direction_rule.outward()
    grown = np.exp(direction_rule.blend() @ np.log([above, below, sides]))
    shrink = 1.0 - taper * np.arange(slabs) / slabs
    oval = np.sqrt((half_wide * round_[:, 0]) ** 2 + (half_tall * round_[:, 1]) ** 2)
    hull = shrink[:, None] * oval[None, :]
    return direction_rule.Field(hull, hull * grown, np.zeros((slabs, 2)), np.full(slabs, long / slabs))


@unittest.skipUnless(HAVE, NEEDS)
class Reaches(unittest.TestCase):
    def test_directions_go_round_from_the_right_by_way_of_up(self):
        round_ = direction_rule.outward()
        self.assertEqual(len(round_), direction_rule.WAYS)
        np.testing.assert_allclose(np.linalg.norm(round_, axis=1), 1.0)
        for way, towards in (
            (direction_rule.RIGHT, (1, 0)),
            (direction_rule.UP, (0, 1)),
            (direction_rule.LEFT, (-1, 0)),
            (direction_rule.DOWN, (0, -1)),
        ):
            np.testing.assert_allclose(round_[way], towards, atol=1e-12)

    def test_a_field_holds_how_far_each_slab_reaches(self):
        square = np.array([(-1.0, -2.0), (1.0, -2.0), (1.0, 2.0), (-1.0, 2.0)])
        slabs = [
            direction.Slab((at + 0.5) / 3, 0.5, square, 1.5 * square + [0.0, 0.5], square, 1.5 * square, middle=(0.25, -0.5))
            for at in range(3)
        ]
        found = direction_rule.field(slabs, 0.001)
        self.assertEqual(found.hull.shape, (3, direction_rule.WAYS))
        for way, hull, skin in (
            (direction_rule.RIGHT, 1.0, 1.5),
            (direction_rule.LEFT, 1.0, 1.5),
            (direction_rule.UP, 2.0, 3.5),
            (direction_rule.DOWN, 2.0, 2.5),
        ):
            np.testing.assert_allclose(found.hull[:, way], 0.001 * hull)
            np.testing.assert_allclose(found.skin[:, way], 0.001 * skin)
        np.testing.assert_allclose(found.middle, [[0.00025, -0.0005]] * 3)
        np.testing.assert_allclose(found.length, 0.0005)
        np.testing.assert_allclose(found.half, 0.002)
        np.testing.assert_allclose(found.along, [0.00025, 0.00075, 0.00125])

    def test_a_slab_that_could_not_be_measured_is_told(self):
        with self.assertRaisesRegex(ValueError, "could not be measured"):
            direction_rule.field([None])

    def test_mirroring_makes_both_sides_alike_and_leaves_up_and_down(self):
        values = np.arange(direction_rule.WAYS, dtype=float)[None, :]
        found = direction_rule.mirrored(values)
        self.assertEqual(found[0, direction_rule.UP], values[0, direction_rule.UP])
        self.assertEqual(found[0, direction_rule.DOWN], values[0, direction_rule.DOWN])
        both = 0.5 * (values[0, direction_rule.RIGHT] + values[0, direction_rule.LEFT])
        self.assertEqual(found[0, direction_rule.RIGHT], both)
        self.assertEqual(found[0, direction_rule.LEFT], both)
        np.testing.assert_allclose(direction_rule.mirrored(found), found)

    def test_flesh_is_the_logarithm_of_skin_over_hull(self):
        np.testing.assert_allclose(direction_rule.flesh(trunk(above=1.2, below=1.2, sides=1.2)), math.log(1.2))

    def test_a_blend_gives_each_direction_its_share_of_three(self):
        shares = direction_rule.blend()
        np.testing.assert_allclose(shares.sum(axis=1), 1.0)
        np.testing.assert_allclose(shares[direction_rule.UP], (1, 0, 0), atol=1e-12)
        np.testing.assert_allclose(shares[direction_rule.DOWN], (0, 1, 0), atol=1e-12)
        np.testing.assert_allclose(shares[direction_rule.RIGHT], (0, 0, 1), atol=1e-12)
        np.testing.assert_allclose(shares[direction_rule.LEFT], (0, 0, 1), atol=1e-12)


@unittest.skipUnless(HAVE, NEEDS)
class Rules(unittest.TestCase):
    def test_each_rule_learns_what_it_is_said_to(self):
        known = trunk(1.0, 1.5, above=1.1, below=1.05, sides=1.3)
        own = direction_rule.flesh(known)
        np.testing.assert_array_equal(direction_rule.learned(known, "none"), np.zeros_like(own))
        np.testing.assert_allclose(direction_rule.learned(known, "even"), np.median(own))
        np.testing.assert_allclose(direction_rule.learned(known, "three"), own)
        np.testing.assert_allclose(direction_rule.learned(known, "round"), own)
        np.testing.assert_array_equal(direction_rule.learned(known, "place"), own)
        with self.assertRaisesRegex(ValueError, "no rule called"):
            direction_rule.learned(known, "other")
        self.assertEqual(list(direction_rule.RULES), ["none", "even", "three", "round", "place"])

    def test_the_three_factors_are_read_back_from_a_rule(self):
        known = trunk(1.0, 1.5, above=1.1, below=1.05, sides=1.3)
        found = direction_rule.factors(direction_rule.learned(known, "three"))
        for name, value in (("above", 1.1), ("below", 1.05), ("sides", 1.3)):
            self.assertAlmostEqual(found[name], value, places=12, msg=name)

    def test_a_rule_that_varies_along_is_kept_only_by_place(self):
        known = trunk(above=1.1, below=1.1, sides=1.1)
        skin = known.skin.copy()
        skin[:10] *= 1.2
        uneven = direction_rule.Field(known.hull, skin, known.middle, known.length)
        self.assertGreater(np.ptp(direction_rule.learned(uneven, "place")[:, 0]), 0.1)
        for rule in ("even", "three", "round"):
            self.assertAlmostEqual(float(np.ptp(direction_rule.learned(uneven, rule)[:, 0])), 0.0, msg=rule)

    def test_several_animals_count_alike(self):
        small, large = trunk(0.1, 0.1, 1.1, 1.1, 1.1), trunk(5.0, 5.0, 1.21, 1.21, 1.21)
        np.testing.assert_allclose(np.exp(direction_rule.rule_of([small, large], "even")), math.sqrt(1.1 * 1.21))
        with self.assertRaisesRegex(ValueError, "needs an animal"):
            direction_rule.rule_of([], "even")

    def test_a_prediction_is_the_hull_grown_by_the_rule(self):
        known = trunk(1.0, 2.0, above=1.1, below=1.05, sides=1.3)
        guess = direction_rule.predicted(known, direction_rule.learned(known, "three"))
        np.testing.assert_allclose(guess, known.skin)
        np.testing.assert_allclose(direction_rule.predicted(known, direction_rule.learned(known, "none")), known.hull)


@unittest.skipUnless(HAVE, NEEDS)
class Scores(unittest.TestCase):
    def test_the_space_inside_round_outlines(self):
        reaches = np.full((5, direction_rule.WAYS), 2.0)
        ways = direction_rule.WAYS
        self.assertAlmostEqual(direction_rule.volume(reaches, np.full(5, 0.5)), 2.5 * ways * 4.0 * math.tan(math.pi / ways))

    def test_a_slide_is_half_of_what_is_over_above_and_short_below(self):
        known = trunk(above=1.1, below=1.1, sides=1.1)
        guess = known.skin
        skin = known.skin.copy()
        skin[:, direction_rule.DOWN] -= 0.1
        low = direction_rule.Field(known.hull, skin, known.middle, known.length)
        np.testing.assert_allclose(direction_rule.slide(low, guess), 0.05)
        skin[:, direction_rule.UP] += 0.1
        risen = direction_rule.Field(known.hull, skin, known.middle, known.length)
        np.testing.assert_allclose(direction_rule.slide(risen, guess), 0.1)
        np.testing.assert_allclose(direction_rule.slide(known, guess), 0.0)

    def test_a_line_is_read_at_both_ends_of_a_region(self):
        along = np.arange(10) * 0.5 + 0.25
        tail, head = direction_rule.ends(2.0 + 3.0 * along, along)
        self.assertAlmostEqual(tail, 2.0)
        self.assertAlmostEqual(head, 17.0)

    def test_a_right_prediction_scores_nothing_and_a_large_one_its_excess(self):
        known = trunk(1.0, 1.5, above=1.1, below=1.05, sides=1.3)
        for value in direction_rule.scored(known, known.skin).values():
            self.assertAlmostEqual(value, 0.0, places=12)
        found = direction_rule.scored(known, 1.1 * known.skin)
        for name in ("reach", "reach_far", "height", "width", "above", "below"):
            self.assertAlmostEqual(found[name], 0.1, places=12, msg=name)
        self.assertAlmostEqual(found["volume"], 0.21, places=12)
        # A prediction that is too large above and below alike leaves the bones where they are.
        self.assertAlmostEqual(found["slide"], -0.5 * (1.1 - 1.05) * 0.1, places=12)

    def test_a_slide_is_scored_in_half_heights_of_the_hull(self):
        known = trunk(1.0, 2.0, above=1.1, below=1.1, sides=1.1)
        skin = known.skin.copy()
        skin[:, direction_rule.DOWN] -= 0.2
        low = direction_rule.Field(known.hull, skin, known.middle, known.length)
        found = direction_rule.scored(low, known.skin)
        self.assertAlmostEqual(found["slide"], 0.05)
        self.assertAlmostEqual(found["slide_tail_end"], 0.05)
        self.assertAlmostEqual(found["slide_head_end"], 0.05)
        self.assertAlmostEqual(found["height"], 4.4 / 4.2 - 1)


@unittest.skipUnless(HAVE, NEEDS)
class HeldOut(unittest.TestCase):
    def animals(self):
        return {
            "small": trunk(0.05, 0.04, 1.1, 1.05, 1.3, taper=0.3),
            "deep": trunk(0.5, 1.5, 1.1, 1.05, 1.3, taper=0.1),
            "wide": trunk(3.0, 1.0, 1.1, 1.05, 1.3),
        }

    def test_animals_that_share_three_factors_predict_one_another(self):
        held = direction_rule.held_out(self.animals())
        self.assertEqual(list(held), ["small", "deep", "wide"])
        for key, found in held.items():
            self.assertEqual(list(found), list(direction_rule.RULES), key)
            for rule in ("three", "round", "place"):
                for name, value in found[rule].items():
                    self.assertAlmostEqual(value, 0.0, places=9, msg=f"{key} {rule} {name}")
            self.assertGreater(found["none"]["reach"], 0.05, key)
            self.assertAlmostEqual(found["none"]["above"], 1 / 1.1 - 1, places=9, msg=key)
            self.assertAlmostEqual(found["none"]["below"], 1 / 1.05 - 1, places=9, msg=key)
            self.assertGreater(found["even"]["reach"], 0.01, key)

    def test_holding_one_out_needs_two(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            direction_rule.held_out({"one": trunk()})

    def test_the_mean_error_is_of_sizes_and_the_best_rule_has_the_least(self):
        scores = {
            "a": {rule: {"reach": error, "slide": -error} for rule, error in zip(direction_rule.RULES, (0.3, 0.1, 0.05, 0.07, 0.2), strict=True)},
            "b": {rule: {"reach": error, "slide": error} for rule, error in zip(direction_rule.RULES, (0.1, 0.1, 0.07, 0.03, 0.2), strict=True)},
        }
        found = direction_rule.mean_error(scores)
        for rule, value in zip(direction_rule.RULES, (0.2, 0.1, 0.06, 0.05, 0.2), strict=True):
            self.assertAlmostEqual(found[rule], value, msg=rule)
        self.assertEqual(direction_rule.mean_error(scores, "slide"), found)
        self.assertEqual(direction_rule.best(scores), "round")

    def test_of_rules_that_do_as_well_the_simplest_is_chosen(self):
        scores = {"a": {rule: {"reach": 0.1} for rule in direction_rule.RULES}}
        self.assertEqual(direction_rule.best(scores), "none")

    def test_the_lowest_bone_is_found_and_how_the_skin_lies_there(self):
        known = trunk(1.0, 2.0, 1.1, 1.05, 1.3, taper=0.5)
        found = direction_rule.lowest(known)
        self.assertEqual(found["slab"], 0)
        self.assertAlmostEqual(found["along"], 0.025)
        self.assertAlmostEqual(found["skin_over_hull_below"], 1.05)
        self.assertAlmostEqual(found["bone_outside_m"], -0.1)
        self.assertAlmostEqual(found["bone_outside_in_half_heights"], -0.05)
        # A hull that dips in one slab, under a skin that does not follow it.
        hull, middle = known.hull.copy(), known.middle.copy()
        middle[12, 1] -= 1.0
        skin = known.skin.copy()
        skin[12, direction_rule.DOWN] = hull[12, direction_rule.DOWN] - 0.25
        found = direction_rule.lowest(direction_rule.Field(hull, skin, middle, known.length))
        self.assertEqual(found["slab"], 12)
        self.assertAlmostEqual(found["bone_outside_m"], 0.25)
        self.assertAlmostEqual(found["bone_outside_in_half_heights"], 0.25 / known.half[12])

    def test_corners_of_a_hull_are_counted(self):
        points = np.vstack([box((0, 0, 0), (1, 1, 1))[0], [[0.5, 0.5, 0.5], [0.25, 0.5, 0.75]]])
        self.assertEqual(direction_rule.corners(points), {"points": 10, "corners": 8})

    def test_what_a_living_trunk_is(self):
        found = direction_rule.described(trunk(1.0, 1.5, 1.2, 1.2, 1.2, long=4.0))
        self.assertAlmostEqual(found["lowest_bone"]["skin_over_hull_below"], 1.2)
        self.assertEqual(found["slabs"], 20)
        self.assertAlmostEqual(found["hull_length_m"], 4.0)
        self.assertAlmostEqual(found["hull_height_m"], 3.0)
        self.assertAlmostEqual(found["factor_all_round"], 1.2)
        self.assertAlmostEqual(found["volume_over_hull"], 1.44)


@unittest.skipUnless(HAVE, NEEDS)
class Beside(unittest.TestCase):
    def setUp(self):
        self.animals = {
            "one": trunk(0.05, 0.04, 1.1, 1.05, 1.3),
            "other": trunk(0.5, 1.5, 1.1, 1.05, 1.3),
        }
        fossil = trunk(0.6, 1.0, 1.1, 1.05, 1.3, long=3.0)
        skin = fossil.skin.copy()
        skin[:, direction_rule.DOWN] -= 0.1
        self.fossil = direction_rule.Field(fossil.hull, skin, np.tile([0.0, 2.0], (20, 1)), fossil.length)
        self.found = direction_rule.beside(self.fossil, self.animals, "three")

    def test_a_short_belly_is_told_in_metres(self):
        found = self.found
        np.testing.assert_allclose(found["short_m"]["below"], 0.1)
        np.testing.assert_allclose(found["short_m"]["above"], 0.0, atol=1e-12)
        np.testing.assert_allclose(found["short_m"]["height"], 0.1)
        np.testing.assert_allclose(found["short_m"]["width"], 0.0, atol=1e-12)
        np.testing.assert_allclose(found["slide_m"], 0.05)
        self.assertEqual(found["slabs_below_every_animal"], 20)
        self.assertEqual(found["slabs_above_every_animal"], 0)
        self.assertEqual(found["slabs_wider_than_every_animal"], 0)
        hind = found["hind_two_thirds"]
        self.assertEqual(hind["slabs"], 13)
        self.assertAlmostEqual(hind["belly_short_m"], 0.1)
        self.assertAlmostEqual(hind["back_over_m"], 0.0)
        self.assertAlmostEqual(hind["height_short_m"], 0.1)
        self.assertAlmostEqual(hind["slide_m"], 0.05)

    def test_heights_are_about_the_middle_of_the_hulls_points(self):
        side = self.found["side"]
        np.testing.assert_allclose(side["hull_top"], 3.0)
        np.testing.assert_allclose(side["hull_bottom"], 1.0)
        np.testing.assert_allclose(side["predicted_top"], 3.1)
        np.testing.assert_allclose(side["predicted_bottom"], 0.95)
        np.testing.assert_allclose(side["skin_bottom"], 1.05)
        np.testing.assert_allclose(side["least_bottom"], side["most_bottom"])
        top = self.found["top"]
        np.testing.assert_allclose(top["hull"], 1.2)
        np.testing.assert_allclose(top["predicted"], 1.56)
        np.testing.assert_allclose(self.found["along_m"], (np.arange(20) + 0.5) * 0.15)

    def test_animals_that_disagree_give_a_least_and_a_most(self):
        animals = {"lean": trunk(1.0, 1.0, 1.0, 1.0, 1.0), "full": trunk(1.0, 1.0, 1.44, 1.44, 1.44)}
        found = direction_rule.beside(self.fossil, animals, "even")
        np.testing.assert_allclose(found["top"]["least"], 1.2)
        np.testing.assert_allclose(found["top"]["most"], 1.2 * 1.44)
        np.testing.assert_allclose(found["top"]["predicted"], 1.2 * 1.2)
        self.assertEqual(found["slabs_narrower_than_every_animal"], 0)
        self.assertLess(found["volume_m3"]["least"], found["volume_m3"]["predicted"])
        self.assertLess(found["volume_m3"]["predicted"], found["volume_m3"]["most"])
        self.assertAlmostEqual(found["volume_m3"]["least"], found["volume_m3"]["hull"])

    def test_outlines_are_drawn_in_a_slab_of_each_third(self):
        self.assertEqual(sorted(self.found["sections"]), ["head_end", "middle", "tail_end"])
        known = trunk(0.6, 2.0, 1.3, 1.3, 1.3)
        found = direction_rule.sections(known, 1.1 * known.hull, False)
        self.assertEqual(sorted(found), ["head_end", "middle", "tail_end"])
        for outlines in found.values():
            self.assertEqual(sorted(outlines), ["hull", "predicted", "skin"])
            hull = np.array(outlines["hull"])
            self.assertEqual(hull.shape, (direction_rule.WAYS, 2))
            self.assertAlmostEqual(float(hull[:, 1].max()), 2.0, places=3)
            self.assertAlmostEqual(float(hull[:, 0].min()), -0.6, places=3)
            self.assertAlmostEqual(float(np.array(outlines["predicted"])[:, 1].min()), -2.2, places=3)
            self.assertAlmostEqual(float(np.array(outlines["skin"])[:, 1].min()), -2.6, places=3)
        by_half = direction_rule.sections(known, 1.1 * known.hull, True)
        self.assertAlmostEqual(float(np.array(by_half["middle"]["hull"])[:, 1].max()), 1.0, places=3)
        self.assertAlmostEqual(float(np.array(by_half["middle"]["skin"])[:, 1].max()), 1.3, places=3)


@unittest.skipUnless(HAVE, NEEDS)
class Slabs(unittest.TestCase):
    """The slabs the rule is learned from are the slabs the two studies before measured."""

    def archive(self, folder):
        files = {
            "Bird/ConvexHulls/Body_hull.obj": obj(box((0, -1, -2), (10, 1, 2))),
            "Bird/BodyVolumes/Body_Skin.obj": obj(box((0, -1.5, -2.5), (10, 1.5, 3))),
            "Bird/BodyVolumes/Head_Skin.obj": obj(box((-3, -0.5, 0), (-1, 0.5, 1))),
            "Bird/BodyVolumes/LeftLeg_Skin.obj": obj(box((4, -2.5, -5), (5, -1.5, -2))),
            "Bird/BodyVolumes/LeftWing_Skin.obj": obj(box((1, -4, 0), (3, -1.5, 1))),
        }
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as made:
            for name, text in files.items():
                made.writestr(name, text)
        path = Path(folder) / "Bird.zip"
        path.write_bytes(data.getvalue())
        scan = direction.Scan(
            key="bird",
            label="Made-up bird",
            archive="Bird.zip",
            sha256=hashlib.sha256(data.getvalue()).hexdigest(),
            table="Avis_ficta",
            trunk="Bird/ConvexHulls/Body_hull.obj",
            head=("Bird/BodyVolumes/Head_Skin.obj",),
            side=("Bird/BodyVolumes/LeftLeg_Skin.obj", "Bird/BodyVolumes/LeftWing_Skin.obj"),
            side_is_right=False,
            parts=(direction.Part("Torso", ("Bird/ConvexHulls/Body_hull.obj",), ("Bird/BodyVolumes/Body_Skin.obj",)),),
        )
        return path, scan

    def test_a_scans_slabs_are_the_ones_its_measurement_sums(self):
        with tempfile.TemporaryDirectory() as folder:
            path, scan = self.archive(folder)
            found = direction.scan_slabs(path, scan, "Torso")
            measured = direction.scanned(path, scan)["regions"]["Torso"]
            with self.assertRaisesRegex(ValueError, "no region Tail"):
                direction.scan_slabs(path, scan, "Tail")
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                direction.scan_slabs(path, scan, "Torso")
        self.assertEqual(len(found), direction.SLABS)
        for kind in ("wide", "tall", "above", "below"):
            self.assertAlmostEqual(float(np.median([getattr(slab, kind) for slab in found])), measured[kind]["median"], msg=kind)
        known = direction_rule.field(found, scan.unit)
        np.testing.assert_allclose(known.skin[:, direction_rule.UP] / known.hull[:, direction_rule.UP], 1.5)
        np.testing.assert_allclose(known.skin[:, direction_rule.DOWN] / known.hull[:, direction_rule.DOWN], 1.25)
        np.testing.assert_allclose(known.skin[:, direction_rule.RIGHT] / known.hull[:, direction_rule.RIGHT], 1.5)
        np.testing.assert_allclose(known.length.sum(), 10 * scan.unit)

    def test_a_slab_keeps_where_the_middle_of_its_hull_lay(self):
        hull = envelope.solid(box((0, -1, 1), (10, 1, 5))[0] @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]]))
        skin = envelope.solid(box((0, -2, 0), (10, 2, 7))[0] @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]]))
        found = direction.cut([hull], skin, True, 3)
        self.assertAlmostEqual(found.middle[0], 0.0)
        self.assertAlmostEqual(found.middle[1], 3.0)
        self.assertEqual(direction.Slab(0.5, 1.0, found.bone, found.flesh, found.ring, found.cover).middle, (0.0, 0.0))

    def test_a_fossils_slabs_are_the_ones_its_measurement_sums(self):
        body = box((-0.6, -6, -0.6), (0.6, 6, 0.9))
        held = {
            "skin": body[0] + [40.0, 0.0, 3.0],
            "faces": body[1],
            "share": np.ones(8),
            "head": np.array([40.0, -6.5, 3.0]),
            "hull Neck 1": box((-0.25, -6, -0.25), (0.25, -5, 0.25))[0] + [40.0, 0.0, 3.0],
            "hull Neck 2": box((-0.25, -5, -0.25), (0.25, -4, 0.25))[0] + [40.0, 0.0, 3.0],
            "hull Torso 1": box((-0.5, -4, -0.5), (0.5, 0, 0.5))[0] + [40.0, 0.0, 3.0],
        }
        for number in range(4):
            held[f"hull Tail {number + 1}"] = box((-0.25, 1.5 * number, -0.25), (0.25, 1.5 * number + 1.5, 0.25))[0] + [40.0, 0.0, 3.0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "made-up.npz"
            np.savez(path, **held)
            found = direction.fossil_slabs(path, "Torso")
            measured = direction.fossil(path)["regions"]["Torso"]
            with self.assertRaisesRegex(ValueError, "no region Arm"):
                direction.fossil_slabs(path, "Arm")
        for kind in ("wide", "tall", "above", "below"):
            self.assertAlmostEqual(float(np.median([getattr(slab, kind) for slab in found])), measured[kind]["median"], msg=kind)
        known = direction_rule.field(found)
        np.testing.assert_allclose(known.skin[:, direction_rule.UP], 0.9)
        np.testing.assert_allclose(known.skin[:, direction_rule.DOWN], 0.6)
        np.testing.assert_allclose(known.hull[:, direction_rule.DOWN], 0.5)
        np.testing.assert_allclose(known.length.sum(), 4.0)


@unittest.skipUnless(HAVE, NEEDS)
class OtherAnimals(unittest.TestCase):
    """A later refit is set beside the rule by the code that set the first."""

    def written(self, folder, name, bottom):
        """A made-up animal as `tools/rex_skins.py` writes one: a trunk's hull a metre deep in a skin whose belly lies at `bottom`."""
        body = box((-0.6, -6, bottom), (0.6, 6, 0.9))
        held = {
            "skin": body[0] + [40.0, 0.0, 3.0],
            "faces": body[1],
            "share": np.ones(8),
            "head": np.array([40.0, -6.5, 3.0]),
            "hull Torso 1": box((-0.5, -4, -0.5), (0.5, 0, 0.5))[0] + [40.0, 0.0, 3.0],
        }
        np.savez(Path(folder) / f"{name}.npz", **held)

    def test_each_animal_named_is_measured_and_the_study_it_is_of_recorded(self):
        animals = {"one": trunk(0.05, 0.04, 1.1, 1.05, 1.3), "other": trunk(0.5, 1.5, 1.1, 1.05, 1.3)}
        wanted = (("shallow", 0.5), ("deep", 0.5), ("deep", 0.98))
        with tempfile.TemporaryDirectory() as folder:
            self.written(folder, "shallow", -0.4)
            self.written(folder, "deep", -0.6)
            told = {"study": "made-up.blend", "study_sha256": "0" * 64, "blender": "5.2", "animals": ["shallow", "deep"]}
            (Path(folder) / "skins.json").write_text(json.dumps(told), encoding="utf-8")
            found = direction_rule.fossils(animals, Path(folder), wanted, "three")
        self.assertEqual(found["study"], {"study": "made-up.blend", "study_sha256": "0" * 64, "blender": "5.2", "trunk_hull": {"points": 8, "corners": 8}})
        self.assertEqual(list(found["fossil"]), ["shallow at 0.5", "deep at 0.5", "deep at 0.98"])
        for name, (key, least) in zip(found["fossil"], wanted, strict=True):
            one = found["fossil"][name]
            self.assertEqual((one["animal"], one["least_weight"]), (key, least))
            self.assertEqual(sorted(one["by_rule"]), sorted(direction_rule.RULES))
            self.assertLessEqual({"along_m", "side", "top", "short_m", "lowest_bone", "hind_two_thirds", "volume_m3", "sections"}, set(one))
        self.assertAlmostEqual(found["fossil"]["shallow at 0.5"]["lowest_bone"]["bone_outside_m"], 0.1)
        self.assertAlmostEqual(found["fossil"]["deep at 0.5"]["lowest_bone"]["bone_outside_m"], -0.1)
        np.testing.assert_allclose(found["fossil"]["shallow at 0.5"]["short_m"]["below"], 0.5 * 1.05 - 0.4)
        np.testing.assert_allclose(found["fossil"]["deep at 0.5"]["short_m"]["below"], 0.5 * 1.05 - 0.6)
        self.assertEqual(found["fossil"]["deep at 0.5"]["by_rule"], found["fossil"]["deep at 0.98"]["by_rule"])

    def test_the_first_study_is_measured_by_the_same_code(self):
        results = json.loads((REVIEW / "results.json").read_text(encoding="utf-8"))
        self.assertEqual([(one["animal"], one["least_weight"]) for one in results["fossil"].values()], [tuple(one) for one in direction_rule.FOSSIL])
        self.assertEqual(list(results["about"]), list(direction_rule.about()))


@unittest.skipUnless(HAVE, NEEDS)
class Saved(unittest.TestCase):
    """The numbers and pictures the third review holds."""

    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((REVIEW / "results.json").read_text(encoding="utf-8"))
        cls.second = json.loads((SECOND / "results.json").read_text(encoding="utf-8"))

    def test_the_pictures_are_the_saved_numbers_drawn_again(self):
        drawn = direction_rule_chart.figures(self.results)
        self.assertEqual(sorted(drawn), ["held-out-sections.svg", "held-out.svg", "trunk-beside-rule.svg"])
        for name, picture in drawn.items():
            self.assertEqual((REVIEW / name).read_text(encoding="utf-8"), picture, name)
            root = ET.fromstring(picture)
            self.assertTrue(root.find("{http://www.w3.org/2000/svg}title").text, name)
            self.assertTrue(root.find("{http://www.w3.org/2000/svg}desc").text, name)

    def test_the_fossils_picture_is_left_out_where_it_was_not_measured(self):
        living = {key: value for key, value in self.results.items() if key != "fossil"}
        self.assertEqual(sorted(direction_rule_chart.figures(living)), ["held-out-sections.svg", "held-out.svg"])

    def test_the_living_trunks_are_the_second_studys(self):
        self.assertEqual(list(self.results["living"]), ["alligator", "caiman", "chicken"])
        for key, found in self.results["living"].items():
            before = self.second["scans"][key]["regions"]["Torso"]
            self.assertEqual(found["slabs"], before["slabs"], key)
            self.assertAlmostEqual(found["hull_length_m"], before["hull_length_m"], places=6, msg=key)

    def test_what_the_held_out_test_found(self):
        quoted = {
            "none": (0.136, 0.157, 0.094, 0.129),
            "even": (0.039, 0.067, 0.116, 0.074),
            "three": (0.073, 0.063, 0.066, 0.067),
            "round": (0.064, 0.062, 0.104, 0.077),
            "place": (0.062, 0.080, 0.094, 0.078),
        }
        for rule, (alligator, caiman, chicken, mean) in quoted.items():
            for key, value in (("alligator", alligator), ("caiman", caiman), ("chicken", chicken)):
                self.assertAlmostEqual(self.results["held_out"][key][rule]["reach"], value, delta=0.0005, msg=f"{key} {rule}")
            self.assertAlmostEqual(self.results["mean_error_of_reach"][rule], mean, delta=0.0005, msg=rule)
        self.assertEqual(self.results["chosen_rule"], "three")
        self.assertEqual(direction_rule.best(self.results["held_out"]), "three")
        for rule, value in direction_rule.mean_error(self.results["held_out"]).items():
            self.assertAlmostEqual(value, self.results["mean_error_of_reach"][rule], places=6, msg=rule)

    def test_what_the_chosen_rule_gets_right_and_how_far(self):
        chosen = {key: found["three"] for key, found in self.results["held_out"].items()}
        for key, height, width, slide in (("alligator", -0.062, 0.079, 0.008), ("caiman", 0.035, -0.028, -0.011), ("chicken", 0.042, -0.047, 0.001)):
            self.assertAlmostEqual(chosen[key]["height"], height, delta=0.0005, msg=key)
            self.assertAlmostEqual(chosen[key]["width"], width, delta=0.0005, msg=key)
            self.assertAlmostEqual(chosen[key]["slide"], slide, delta=0.0005, msg=key)
        self.assertAlmostEqual(self.results["mean_error_of_height"]["three"], 0.046, delta=0.0005)
        self.assertAlmostEqual(self.results["mean_error_of_width"]["three"], 0.051, delta=0.0005)
        self.assertAlmostEqual(self.results["mean_size_of_slide"]["three"], 0.007, delta=0.0005)
        self.assertLess(max(abs(found["below"]) for found in chosen.values()), 0.07)
        self.assertLess(max(abs(found["above"]) for found in chosen.values()), 0.06)

    def test_the_factors_of_the_chosen_rule(self):
        found = self.results["factors_of_the_chosen_rule"]
        self.assertEqual(list(found), ["from_all", "alligator", "caiman", "chicken"])
        for name, value in (("above", 1.08), ("below", 1.04), ("sides", 1.185)):
            self.assertAlmostEqual(found["from_all"][name], value, delta=0.005, msg=name)
            alone = [found[key][name] for key in ("alligator", "caiman", "chicken")]
            self.assertAlmostEqual(found["from_all"][name], math.prod(alone) ** (1 / 3), places=5, msg=name)

    def test_the_refits_belly_is_short_and_its_back_is_not(self):
        refit = self.results["fossil"]["knees at 0.5"]
        scored = refit["by_rule"]["three"]
        self.assertAlmostEqual(scored["below"], 0.152, delta=0.0005)
        self.assertAlmostEqual(scored["above"], -0.053, delta=0.0005)
        self.assertAlmostEqual(scored["height"], 0.059, delta=0.0005)
        self.assertAlmostEqual(scored["slide"], 0.087, delta=0.0005)
        # Below and slide are beyond every held-out animal's; above and height are not.
        held = [found["three"] for found in self.results["held_out"].values()]
        self.assertGreater(scored["below"], 2 * max(abs(found["below"]) for found in held))
        self.assertGreater(scored["slide"], 5 * max(abs(found["slide"]) for found in held))
        self.assertLess(abs(scored["above"]), max(abs(found["above"]) for found in held))
        self.assertLess(abs(scored["height"]), max(abs(found["height"]) for found in held))
        hind = refit["hind_two_thirds"]
        self.assertEqual(hind["slabs"], 13)
        self.assertAlmostEqual(hind["belly_short_m"], 0.165, delta=0.0005)
        self.assertAlmostEqual(hind["back_over_m"], 0.025, delta=0.0005)
        self.assertAlmostEqual(hind["slide_m"], 0.089, delta=0.0005)
        self.assertEqual(refit["slabs_below_every_animal"], 18)
        self.assertEqual(max(round(100 * value) for value in refit["short_m"]["below"]), 23)

    def test_only_the_fossils_lowest_bone_stands_out_of_its_skin(self):
        for key, share in (("alligator", -0.057), ("caiman", -0.120), ("chicken", -0.023)):
            found = self.results["living"][key]["lowest_bone"]
            self.assertAlmostEqual(found["bone_outside_in_half_heights"], share, delta=0.0005, msg=key)
            self.assertGreater(found["skin_over_hull_below"], 1.02, key)
        for key in ("knees at 0.5", "knees at 0.98", "original at 0.5"):
            found = self.results["fossil"][key]["lowest_bone"]
            self.assertEqual(found["slab"], 9, key)
            self.assertAlmostEqual(found["bone_outside_m"], 0.105, delta=0.0005, msg=key)
            self.assertAlmostEqual(found["bone_outside_in_half_heights"], 0.104, delta=0.0005, msg=key)
            self.assertAlmostEqual(found["skin_over_hull_below"], 0.902, delta=0.0005, msg=key)

    def test_the_belly_is_the_artists_and_no_refit_moved_it(self):
        first = self.results["fossil"]["original at 0.5"]["short_m"]["below"]
        refit = self.results["fossil"]["knees at 0.5"]["short_m"]["below"]
        for at in range(14):
            self.assertAlmostEqual(first[at], refit[at], delta=0.005, msg=str(at))
        self.assertGreater(refit[19] - first[19], 0.1)

    def test_the_belly_and_the_back_do_not_hang_on_where_a_limb_begins(self):
        loose, strict = self.results["fossil"]["knees at 0.5"], self.results["fossil"]["knees at 0.98"]
        self.assertEqual(strict["least_weight"], 0.98)
        for name in ("below", "above", "slide"):
            self.assertAlmostEqual(loose["by_rule"]["three"][name], strict["by_rule"]["three"][name], delta=0.002, msg=name)
        self.assertAlmostEqual(loose["by_rule"]["three"]["width"], -0.172, delta=0.0005)
        self.assertAlmostEqual(strict["by_rule"]["three"]["width"], 0.019, delta=0.0005)
        self.assertAlmostEqual(loose["volume_m3"]["predicted"], 5.24, delta=0.005)
        self.assertAlmostEqual(loose["volume_m3"]["skin"], 5.41, delta=0.005)
        self.assertAlmostEqual(strict["volume_m3"]["skin"], 4.76, delta=0.005)

    def test_the_artists_trunk_is_far_from_the_rule(self):
        first = self.results["fossil"]["original at 0.5"]
        self.assertAlmostEqual(first["by_rule"]["three"]["reach"], 0.297, delta=0.0005)
        self.assertAlmostEqual(first["hind_two_thirds"]["back_over_m"], 0.463, delta=0.0005)
        self.assertAlmostEqual(first["volume_m3"]["skin"] / first["volume_m3"]["predicted"], 1.88, delta=0.005)
        self.assertEqual(first["slabs_above_every_animal"], 20)
        self.assertEqual(first["slabs_wider_than_every_animal"], 20)

    def test_the_published_trunk_hull_is_a_plain_convex_hull(self):
        found = self.results["study"]["trunk_hull"]
        self.assertEqual(found, {"points": 3159, "corners": 3155})

    def test_the_study_measured_is_named(self):
        self.assertEqual(len(self.results["study"]["study_sha256"]), 64)
        self.assertEqual(self.results["about"]["ways_round_a_slab"], direction_rule.WAYS)
        self.assertEqual(self.results["about"]["rules"], direction_rule.RULES)


if __name__ == "__main__":
    unittest.main()
