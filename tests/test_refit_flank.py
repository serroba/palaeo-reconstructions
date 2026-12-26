"""Tests for the arithmetic that brings a flank out over the bones of its trunk.

The animals here are made up: ovals of bone inside ovals of skin, whose
answers are known. The last classes check the numbers and pictures the
eleventh refit's review holds.
"""

import hashlib
import importlib.util
import json
import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
if HAVE:
    import numpy as np
    import refit_belly_maths as belly
    import refit_flank_chart as drawing
    import refit_flank_maths as flank
    import refit_motion_chart as chart
    from scipy.spatial import ConvexHull

NEEDS = "needs NumPy and SciPy"
FACTORS = (1.08, 1.04, 1.18)
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "refit-v11"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
SIDES = ("right", "left")
COUNTS = ("pairs", "side_by_side", "apart_at_rest")


def oval(size, at=(0.0, 0.0, 0.0), around=24, rings=12):
    """The points and triangles of an oval solid, its triangles' corners in order as seen from outside."""
    points = [(0.0, 0.0, 1.0)]
    for ring in range(1, rings):
        tilt = math.pi * ring / rings
        points += [(math.sin(tilt) * math.cos(2 * math.pi * at_ / around), math.sin(tilt) * math.sin(2 * math.pi * at_ / around), math.cos(tilt)) for at_ in range(around)]
    points.append((0.0, 0.0, -1.0))
    faces = []
    for at_ in range(around):
        after = (at_ + 1) % around
        faces.append((0, 1 + at_, 1 + after))
        last = 1 + (rings - 2) * around
        faces.append((len(points) - 1, last + after, last + at_))
        for ring in range(rings - 2):
            a, b = 1 + ring * around, 1 + (ring + 1) * around
            faces += [(a + at_, b + at_, b + after), (a + at_, b + after, a + after)]
    return np.array(points) * np.array(size) + np.array(at), np.array(faces, dtype=np.int64)


def hull_edges(points):
    """Each edge of the convex hull of some points, once."""
    return belly.edges_of(ConvexHull(points).simplices.astype(np.int64))


def animal(skin_wide=0.33, aside=0.0, at=(5.0, 0.0, 2.0)):
    """A made-up trunk that runs along Y: bones 60 cm wide, a skin of another width that may stand to one side, and the underside of the skin a limb's."""
    bones, _ = oval((0.3, 1.5, 0.5), at)
    skin, faces = oval((skin_wide, 2.0, 0.6), (at[0] + aside, at[1], at[2]), around=48, rings=24)
    share = np.where(skin[:, 2] < at[2] - 0.35, 0.0, 1.0)
    head = np.array([at[0], at[1] + 3.0, at[2]])
    return {"bones": bones, "edges": hull_edges(bones), "skin": skin, "faces": faces, "share": share, "head": head, "at": np.array(at)}


def fit_of(made, passes=5, ramp=0.3, rounds=12, near=0.002, **how):
    return flank.fitted(made["skin"], made["faces"], made["share"], made["skin"], [made["bones"]], [made["edges"]], made["head"], FACTORS, ramp, passes, 0.5, rounds, near, **how)


@unittest.skipUnless(HAVE, NEEDS)
class SidesTest(unittest.TestCase):
    def test_the_right_is_the_first_direction_and_the_left_the_one_opposite(self):
        self.assertEqual(flank.sides(), (0, belly.WAYS // 2))
        self.assertEqual((flank.RIGHT, flank.LEFT), flank.sides())
        round_ = belly.outward()
        np.testing.assert_allclose(round_[flank.RIGHT], [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(round_[flank.LEFT], [-1.0, 0.0], atol=1e-12)

    def test_a_ring_with_an_odd_number_of_directions_is_refused(self):
        with self.assertRaises(ValueError):
            flank.sides(7)


@unittest.skipUnless(HAVE, NEEDS)
class WidenedTest(unittest.TestCase):
    def setUp(self):
        slabs = 4
        self.cut = belly.Cut(np.ones((slabs, belly.WAYS)), np.ones((slabs, belly.WAYS)), np.array([[0.1, 0.2]] * slabs), np.linspace(0.0, 4.0, slabs + 1))

    def test_a_distance_across_is_multiplied_on_its_own_side_and_nothing_else_moves(self):
        points = np.array([[0.1, 2.0, 0.2], [0.9, 2.0, 0.9], [-0.7, 2.0, -0.3], [0.5, 2.0, 0.0]])
        moves = flank.widened(points, self.cut, np.array([[1.5, 1.25]] * 4), 1.0)
        np.testing.assert_allclose(moves[:, 1:], 0.0, atol=1e-15)
        np.testing.assert_allclose(moves[:, 0], [0.0, 0.4, -0.2, 0.2], atol=1e-12)

    def test_the_widest_point_of_a_side_lands_where_its_number_puts_it(self):
        number = 1.3
        wide = np.array([[0.1 - 0.8, 2.0, 0.5]])
        moved = wide + flank.widened(wide, self.cut, np.array([[1.0, number]] * 4), 1.0)
        self.assertAlmostEqual(0.1 - float(moved[0, 0]), 0.8 * number)

    def test_one_side_is_widened_without_the_other(self):
        points = np.array([[0.6, 2.0, 0.0], [-0.4, 2.0, 0.0]])
        moves = flank.widened(points, self.cut, np.array([[1.0, 2.0]] * 4), 1.0)
        np.testing.assert_allclose(moves[:, 0], [0.0, -0.5], atol=1e-12)

    def test_a_number_is_taken_between_the_slabs_on_either_side(self):
        wider = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
        points = np.array([[0.9, y, 0.0] for y in (0.5, 1.5, 2.0, 2.5, 3.5)])
        np.testing.assert_allclose(flank.widened(points, self.cut, wider, 1.0)[:, 0], [0.0, 0.0, 0.4, 0.8, 0.8], atol=1e-12)

    def test_the_move_eases_to_nothing_beyond_the_hulls_ends(self):
        points = np.array([[0.9, y, 0.0] for y in (-1.5, -0.5, 0.0, 4.0, 4.5, 5.5)])
        np.testing.assert_allclose(flank.widened(points, self.cut, np.full((4, 2), 1.5), 1.0)[:, 0], [0.0, 0.2, 0.4, 0.4, 0.2, 0.0], atol=1e-12)

    def test_numbers_of_one_move_nothing(self):
        points = np.random.default_rng(3).normal(size=(50, 3))
        np.testing.assert_allclose(flank.widened(points, self.cut, np.ones((4, 2)), 1.0), 0.0, atol=1e-15)


@unittest.skipUnless(HAVE, NEEDS)
class FittedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.made = animal()
        cls.fit = fit_of(cls.made)
        cls.about, cls.axes = belly.laid(cls.made["bones"], cls.made["head"])
        cls.to = list(flank.sides())

    def cut_of(self, points):
        made = self.made
        return belly.region(points, made["faces"], made["share"], [made["bones"]], [made["edges"]], made["head"])

    def test_only_sides_whose_skin_is_short_are_asked(self):
        short = self.fit.before.skin[:, self.to] < self.fit.guess[:, self.to]
        np.testing.assert_array_equal(self.fit.asked, short)
        self.assertTrue(self.fit.asked.any() and not self.fit.asked.all())
        np.testing.assert_allclose(self.fit.wider[~self.fit.asked], 1.0)
        self.assertTrue((self.fit.wider >= 1.0).all())
        self.assertGreater(float(np.median(self.fit.wider[self.fit.asked])), 1.03)

    def test_a_skin_that_is_the_same_on_both_sides_is_asked_the_same_on_both(self):
        np.testing.assert_array_equal(self.fit.asked[:, 0], self.fit.asked[:, 1])
        # The oval's triangles on one side are those of the other turned end for end, so the numbers agree to a triangle's bend.
        np.testing.assert_allclose(self.fit.wider[:, 0], self.fit.wider[:, 1], atol=1e-4)
        np.testing.assert_allclose(self.fit.wider[:, 0], self.fit.wider[::-1, 1], atol=1e-9)

    def test_the_widest_points_come_to_where_the_rule_puts_them(self):
        self.assertLess(min(self.fit.left), 0.03)
        self.assertLess(min(self.fit.left), self.fit.left[0])
        middle = len(self.fit.asked) // 2
        np.testing.assert_allclose(flank.beside(self.fit.after)[middle], FACTORS[2], atol=0.02)
        self.assertLess(float(flank.beside(self.fit.before)[middle].max()), 1.12)

    def test_the_round_kept_is_the_one_that_left_least(self):
        after = self.cut_of(self.made["skin"] + self.fit.moves)
        np.testing.assert_allclose(after.skin, self.fit.after.skin, atol=1e-9)
        off = float(np.abs(after.skin[:, self.to][self.fit.asked] / self.fit.guess[:, self.to][self.fit.asked] - 1).max())
        self.assertAlmostEqual(off, min(self.fit.left), places=9)

    def test_nothing_moves_up_down_or_along_the_trunk(self):
        moves = self.fit.moves
        self.assertLess(float(np.abs(moves[:, 1:]).max()), 1e-12)
        self.assertGreater(float(np.abs(moves[:, 0]).max()), 0.01)

    def test_before_evening_every_point_moves_away_from_the_middle(self):
        across = self.made["skin"][:, 0] - self.made["at"][0]
        unevened = fit_of(self.made, passes=0)
        self.assertTrue((unevened.moves[:, 0] * np.sign(across) >= -1e-12).all())
        # Evening carries a little of one side's move over the line through the middle.
        self.assertLess(float((-self.fit.moves[:, 0] * np.sign(across)).max()), 0.1 * float(np.abs(self.fit.moves).max()))

    def test_by_direction_a_point_moves_by_the_share_of_the_sides_in_its_direction(self):
        cut = belly.Cut(np.ones((4, belly.WAYS)), np.ones((4, belly.WAYS)), np.array([[0.1, 0.2]] * 4), np.linspace(0.0, 4.0, 5))
        points = np.array([[0.9, 2.0, 0.2], [0.9, 2.0, 1.0], [0.1, 2.0, 0.9], [-0.7, 2.0, 0.2 - 0.8 * math.sqrt(3)], [0.1, 2.0, 0.2]])
        whole = flank.widened(points, cut, np.full((4, 2), 1.5), 1.0)
        moves = flank.widened(points, cut, np.full((4, 2), 1.5), 1.0, by_direction=True)
        np.testing.assert_allclose(moves[:, 1:], 0.0, atol=1e-15)
        # Straight to a side, at 45 degrees, straight above, 60 degrees below the other side, and at the middle itself.
        np.testing.assert_allclose(moves[:, 0], whole[:, 0] * np.array([1.0, 0.5, 0.0, 0.25, 0.0]), atol=1e-12)
        np.testing.assert_allclose(whole[:, 0], [0.4, 0.4, 0.0, -0.4, 0.0], atol=1e-12)

    def test_by_direction_the_widest_points_still_come_to_the_rule_and_the_underside_moves_less(self):
        tapered = fit_of(self.made, by_direction=True)
        middle = len(tapered.asked) // 2
        np.testing.assert_array_equal(tapered.asked, self.fit.asked)
        np.testing.assert_allclose(flank.beside(tapered.after)[middle], FACTORS[2], atol=0.02)
        low = self.made["skin"][:, 2] < self.made["at"][2] - 0.3
        self.assertLess(float(np.abs(tapered.moves[low]).max()), 0.6 * float(np.abs(self.fit.moves[low]).max()))
        self.assertGreater(float(np.abs(tapered.moves).max()), 0.9 * float(np.abs(self.fit.moves).max()))

    def test_the_back_and_the_belly_are_where_they_were(self):
        np.testing.assert_allclose(self.fit.after.skin[:, [belly.UP, belly.DOWN]], self.fit.before.skin[:, [belly.UP, belly.DOWN]], atol=1e-9)
        np.testing.assert_allclose(self.fit.after.hull, self.fit.before.hull, atol=0)

    def test_a_limbs_skin_moves_only_as_evening_carries(self):
        limb = self.made["share"] < belly.OWN
        self.assertGreater(float(np.abs(self.fit.moves[limb]).max()), 0.0)
        self.assertLess(float(np.abs(self.fit.moves[limb]).max()), 0.75 * float(np.abs(self.fit.moves).max()))
        unevened = fit_of(self.made, passes=0)
        self.assertLess(float(np.abs(unevened.moves[limb]).max()), 1e-12)
        own = (self.made["skin"] - self.about) @ self.axes
        raw = flank.widened(own, unevened.before, unevened.wider, 0.3) * (~limb)[:, None]
        np.testing.assert_allclose(unevened.moves, raw @ self.axes.T, atol=1e-12)

    def test_by_its_share_a_limbs_skin_does_not_move_before_evening(self):
        shared = fit_of(self.made, passes=0, by_share=True)
        np.testing.assert_allclose(shared.moves, fit_of(self.made, passes=0).moves, atol=1e-12)
        half = dict(self.made)
        half["share"] = np.where(self.made["share"] > 0, 0.75, 0.0)
        own = (half["skin"] - self.about) @ self.axes
        halved = fit_of(half, passes=0, by_share=True)
        np.testing.assert_allclose(halved.moves, flank.widened(own, halved.before, halved.wider, 0.3) * half["share"][:, None] @ self.axes.T, atol=1e-12)

    def test_points_in_one_place_move_as_one(self):
        made = dict(self.made)
        # A seam: a second point where one already is, held by a limb.
        twin = int(np.argmax(made["skin"][:, 0]))
        made["skin"] = np.vstack([made["skin"], made["skin"][twin]])
        made["share"] = np.append(made["share"], 0.0)
        fit = fit_of(made)
        np.testing.assert_allclose(fit.moves[-1], fit.moves[twin], atol=1e-12)
        self.assertGreater(float(np.abs(fit.moves[twin]).max()), 0.01)

    def test_skin_that_stays_does_not_move_and_skin_that_half_stays_moves_half_as_far(self):
        made = animal()
        high = made["skin"][:, 2] - made["at"][2]
        stays = np.where(high > 0.3, 1.0, np.where(high > 0.15, 0.5, 0.0))
        fit = fit_of(made, passes=0, stays=stays)
        about, axes = belly.laid(made["bones"], made["head"])
        whole = flank.widened((made["skin"] - about) @ axes, fit.before, fit.wider, 0.3) * (made["share"] >= belly.OWN)[:, None]
        np.testing.assert_allclose(fit.moves @ axes, whole * (1 - stays)[:, None], atol=1e-12)
        self.assertEqual(float(np.abs(fit.moves[stays == 1]).max()), 0.0)
        self.assertGreater(float(np.abs(fit.moves[stays == 0.5]).max()), 0.005)
        # The widest points lie below what stays, so the flank still comes to the rule.
        self.assertLess(min(fit.left), 0.02)

    def test_evening_carries_a_little_of_the_move_into_skin_that_stays(self):
        made = animal()
        stays = np.where(made["skin"][:, 2] - made["at"][2] > 0.3, 1.0, 0.0)
        fit = fit_of(made, stays=stays)
        kept, free = np.abs(fit.moves[stays == 1]).max(), np.abs(fit.moves[stays == 0]).max()
        self.assertGreater(float(kept), 0.0)
        self.assertLess(float(kept), 0.5 * float(free))

    def test_what_stays_must_be_a_share_of_each_point(self):
        made = animal()
        for wrong in (np.zeros(3), np.full(len(made["skin"]), 1.5), np.full(len(made["skin"]), -0.1)):
            with self.assertRaises(ValueError):
                fit_of(made, stays=wrong)

    def test_a_skin_that_is_wide_enough_everywhere_is_refused(self):
        with self.assertRaises(ValueError):
            fit_of(animal(skin_wide=0.45))

    def test_an_animal_that_stands_elsewhere_and_faces_another_way_moves_the_same(self):
        turn = np.array([[math.cos(0.7), -math.sin(0.7), 0.0], [math.sin(0.7), math.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
        shift = np.array([-3.0, 8.0, 0.5])
        made = dict(self.made)
        for what in ("bones", "skin", "head"):
            made[what] = self.made[what] @ turn.T + shift
        made["edges"] = hull_edges(made["bones"])
        fit = flank.fitted(made["skin"], made["faces"], made["share"], self.made["skin"], [made["bones"]], [made["edges"]], made["head"], FACTORS, 0.3, 5, 0.5, 12, 0.002)
        np.testing.assert_allclose(fit.moves, self.fit.moves @ turn.T, atol=1e-7)
        np.testing.assert_allclose(fit.wider, self.fit.wider, atol=1e-7)


@unittest.skipUnless(HAVE, NEEDS)
class OneSideTest(unittest.TestCase):
    """A skin that stands to the right of its bones is wide enough there and short on the left."""

    @classmethod
    def setUpClass(cls):
        cls.made = animal(skin_wide=0.33, aside=0.04)
        cls.fit = fit_of(cls.made)

    def test_only_the_left_is_asked_where_the_trunk_is_widest(self):
        middle = len(self.fit.asked) // 2
        self.assertFalse(bool(self.fit.asked[middle, 0]))
        self.assertTrue(bool(self.fit.asked[middle, 1]))
        self.assertGreater(int(self.fit.asked[:, 1].sum()), int(self.fit.asked[:, 0].sum()))

    def test_the_right_side_of_those_slabs_does_not_move(self):
        only_left = self.fit.asked[:, 1] & ~self.fit.asked[:, 0]
        np.testing.assert_allclose(self.fit.after.skin[only_left, flank.RIGHT], self.fit.before.skin[only_left, flank.RIGHT], atol=1e-4)
        self.assertTrue((self.fit.after.skin[only_left, flank.LEFT] > self.fit.before.skin[only_left, flank.LEFT] + 0.01).all())

    def test_the_left_comes_to_the_rule(self):
        middle = len(self.fit.asked) // 2
        self.assertAlmostEqual(float(flank.beside(self.fit.after)[middle, 1]), FACTORS[2], delta=0.02)
        self.assertGreater(float(flank.beside(self.fit.after)[middle, 0]), FACTORS[2])


@unittest.skipUnless(HAVE, NEEDS)
class BesideTest(unittest.TestCase):
    def test_it_is_the_skins_reach_over_the_hulls_to_each_side(self):
        hull, skin = np.ones((3, belly.WAYS)), np.ones((3, belly.WAYS))
        hull[:, flank.RIGHT], hull[:, flank.LEFT] = [0.5, 0.8, 0.4], [0.5, 1.0, 0.5]
        skin[:, flank.RIGHT], skin[:, flank.LEFT] = [0.6, 0.8, 0.6], [0.5, 1.1, 1.0]
        found = flank.beside(belly.Cut(hull, skin, np.zeros((3, 2)), np.linspace(0.0, 3.0, 4)))
        np.testing.assert_allclose(found, [[1.2, 1.0], [1.0, 1.1], [1.5, 2.0]])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reaches(trunk, factor):
    """The middle the reaches are taken from, and each side's hull, rule and two skins as reaches from it, a row a slab."""
    hull, rule = (np.array([trunk[f"{what}_{side}_m"] for side in SIDES]).T for what in ("hull", "predicted"))
    # The rule's reach is the hull's times the factor, so the two say where the middle is.
    level = (rule[:, 0] - factor * hull[:, 0]) / (1 - factor)
    sign = np.array([1.0, -1.0])
    skins = {key: (np.array([trunk[f"skin_{side}_m"][key] for side in SIDES]).T - level[:, None]) * sign for key in ("again", "flank")}
    return level, (hull - level[:, None]) * sign, (rule - level[:, None]) * sign, skins


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = read(REVIEW / "refit.json")
        cls.tenth = read(REVIEWS / "refit-v10" / "refit.json")
        cls.ninth = read(REVIEWS / "refit-v9" / "refit.json")
        cls.rule = read(ROOT / "docs" / "body-volume" / "direction-v3" / "results.json")
        cls.moving, cls.frames, cls.trunk = cls.told["in_motion"], cls.told["by_frame"], cls.told["trunk"]
        cls.asked = np.array([cls.trunk["asked"][side] for side in SIDES]).T
        cls.level, cls.hull, cls.guess, cls.skins = reaches(cls.trunk, cls.told["source"]["factors"]["sides"])

    def test_they_are_built_on_the_tenth_refit_the_ninth_and_the_rule_as_they_stand(self):
        source = self.told["source"]
        self.assertEqual((self.told["version"], source["built_on"]), ("refit-v11", "refit-v10"))
        for file, checksum in (("numbers_of_that", "numbers_sha256"), ("ninth", "ninth_sha256"), ("rule", "rule_sha256")):
            self.assertEqual(hashlib.sha256((ROOT / source[file]).read_bytes()).hexdigest(), source[checksum], file)
        self.assertEqual(source["numbers_of_that"], "species/tyrannosaurus-rex/reviews/refit-v10/refit.json")
        for what in ("model", "model_sha256", "skeleton", "factors"):
            self.assertEqual(source[what], self.tenth["source"][what], what)
        self.assertEqual(self.told["metres_for_one_file_unit"], self.tenth["metres_for_one_file_unit"])
        self.assertEqual({what: self.told["skin"][what] for what in self.tenth["skin"]}, self.tenth["skin"])

    def test_the_factors_are_the_rule_that_study_chose_and_the_least_animal_is_its_least(self):
        chosen = self.rule["factors_of_the_chosen_rule"]
        self.assertEqual(self.rule["chosen_rule"], "three")
        for way in ("above", "below", "sides"):
            self.assertAlmostEqual(self.told["source"]["factors"][way], chosen["from_all"][way], places=4)
        animals = {name: one["sides"] for name, one in chosen.items() if name != "from_all"}
        self.assertEqual(set(self.told["source"]["sides_by_animal"]), set(animals))
        for name, sides in animals.items():
            self.assertAlmostEqual(self.told["source"]["sides_by_animal"][name], sides, places=4)
        self.assertEqual(self.told["source"]["least_animal"], min(animals, key=lambda name: animals[name]))
        self.assertEqual(self.told["source"]["least_animal"], "alligator")

    def test_the_settings_are_the_ones_the_page_gives(self):
        settings = self.told["settings"]
        self.assertEqual((settings["slabs"], settings["ways_round_a_slab"], settings["own_share_least"]), (20, 48, 0.5))
        self.assertEqual((settings["ramp_m"], settings["evened_passes"], settings["evened_by"]), (1.0, 5, 0.5))
        self.assertEqual((settings["rounds_at_most"], settings["near_enough"], settings["within"]), (12, 0.002, 0.03))
        self.assertEqual((settings["stays_beside_a_limb_within_m"], settings["sides_factor_of"], settings["moved_by"], settings["tapered_by_direction"]), (0.6, "three", "own skin whole", True))
        self.assertEqual((settings["moved_m"], settings["straight_m"]), (0.001, 0.0001))
        self.assertEqual((settings["near_m"], settings["one_frame_in"], settings["trials_one_frame_in"]), (self.ninth["settings"]["near_m"], 1, 8))
        self.assertEqual(settings["shape_key"], "Flank over its bones")

    def test_the_trunk_was_cut_as_the_ninth_refit_saved_its_own(self):
        there = self.ninth["trunk"]
        self.assertLess(self.told["checks"]["cut_as_saved_m"], 6e-5)
        np.testing.assert_allclose(self.trunk["along_m"], there["along_m"], atol=1e-4)
        np.testing.assert_allclose(self.trunk["width_m"]["again"], there["width_m"]["belly"], atol=1e-4)

    def test_the_rules_skin_is_the_hull_times_the_factor_for_the_sides_about_one_middle(self):
        factor = self.told["source"]["factors"]["sides"]
        np.testing.assert_allclose(self.guess, factor * self.hull, atol=5e-4)
        np.testing.assert_allclose(self.trunk["predicted_width_m"], self.guess.sum(axis=1), atol=5e-4)
        np.testing.assert_allclose(self.trunk["hull_width_m"], self.hull.sum(axis=1), atol=5e-4)
        # The middle lies inside the hull in every slab.
        self.assertTrue((self.hull > 0.25).all())

    def test_what_is_said_of_each_side_of_each_slab_is_what_its_distances_say(self):
        trunk = self.trunk
        for key in ("again", "flank"):
            short = np.array([trunk["short_m"][key][side] for side in SIDES]).T
            bone = np.array([trunk["bone_beyond_skin_m"][key][side] for side in SIDES]).T
            beside = np.array([trunk["beside"][key][side] for side in SIDES]).T
            np.testing.assert_allclose(short, self.guess - self.skins[key], atol=5e-4)
            np.testing.assert_allclose(bone, self.hull - self.skins[key], atol=5e-4)
            np.testing.assert_allclose(beside, self.skins[key] / self.hull, atol=2e-3)
            np.testing.assert_allclose(trunk["width_m"][key], self.skins[key].sum(axis=1), atol=5e-4)
        was = np.array([trunk["short_m"]["again"][side] for side in SIDES]).T
        np.testing.assert_array_equal(self.asked, was > 0)
        wider = np.array([trunk["wider"][side] for side in SIDES]).T
        self.assertTrue((wider[~self.asked] == 1).all())
        self.assertTrue((wider[self.asked] >= 1).all())

    def test_how_near_the_fit_came_is_what_the_distances_say(self):
        off = np.abs(self.skins["flank"] / self.guess - 1)[self.asked]
        said = self.trunk["off_where_asked"]
        self.assertAlmostEqual(said["most"], float(off.max()), delta=1e-3)
        self.assertAlmostEqual(said["middle"], float(np.median(off)), delta=1e-3)
        self.assertLess(said["most"], self.told["settings"]["within"])
        rounds = self.trunk["left_after_each_round"]
        self.assertLessEqual(len(rounds), self.told["settings"]["rounds_at_most"])
        # The round kept is the one that left least, and Blender's mix of the keys leaves what the arithmetic left.
        self.assertAlmostEqual(said["most"], min(rounds), delta=1e-4)

    def test_nothing_moved_up_down_or_along_and_the_back_and_belly_reach_as_they_did(self):
        moved = self.told["moved"]
        self.assertLess(moved["straight_most_m"], 1e-5)
        self.assertLess(moved["up_down_reach_changed_m"], 1e-5)
        self.assertLess(moved["points"], moved["of"])
        self.assertEqual(moved["of"], self.told["skin"]["points"])

    def test_blenders_mix_of_the_keys_is_the_skin_the_arithmetic_gives(self):
        self.assertLess(self.told["checks"]["mixed_apart_m"], 1e-4)
        self.assertEqual(self.told["skin"]["shape_keys"], self.ninth["skin"]["shape_keys"] + 1)

    def test_skin_that_did_not_move_at_rest_never_moves(self):
        self.assertLess(self.told["checks"]["still_apart_m"], 1e-4)

    def test_the_tenth_refits_animal_and_the_artists_measure_as_the_tenth_refit_saved_them(self):
        for name in CLIPS:
            for key in ("original", "again"):
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.tenth["by_frame"][name][key][what], (name, key, what))
            self.assertAlmostEqual(
                self.moving[name]["again"]["trunk_bone_outside_m"]["most"], self.tenth["in_motion"][name]["again"]["bones_farthest_surely_outside_m"]["Torso"], places=5
            )
        self.assertEqual(self.told["totals"]["again"], self.tenth["totals"]["again"])
        self.assertEqual(self.told["totals"]["original"], self.tenth["totals"]["original"])

    def test_at_rest_the_tenth_refits_skin_measures_as_the_ninth_refit_saved_its_own(self):
        mine, theirs = self.told["at_rest"]["again"], self.ninth["at_rest"]["belly"]
        for what in ("skin_volume_m3", "crossing", "trunk_farthest_bone"):
            self.assertEqual(mine[what], theirs[what], what)

    def test_every_frame_of_every_clip_was_measured(self):
        for name, count in CLIPS.items():
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            self.assertEqual(self.told["clips"][name]["plays"], self.tenth["turned"][name]["plays"])
            for key in ("original", "again", "flank"):
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(len(self.frames[name][key][what]), count, (name, key, what))
            for key in ("again", "flank"):
                self.assertEqual(len(self.frames[name][key]["trunk_bone_outside_m"]), count)

    def test_what_is_said_of_a_clip_is_what_its_frames_say(self):
        for name in CLIPS:
            for key in ("again", "flank"):
                for what in COUNTS:
                    said, frames = self.moving[name][key]["crossing"][what], self.frames[name][key][what]
                    self.assertAlmostEqual(said["mean"], sum(frames) / len(frames), delta=1e-4 * max(1.0, said["mean"]), msg=(name, key, what))
                    self.assertEqual(said["most"], max(frames), (name, key, what))
                    self.assertEqual(frames[said["at_most"]], max(frames), (name, key, what))
                for what, label in (("pairs", "pairs_by_part_mean"), ("apart_at_rest", "apart_at_rest_by_part_mean"), ("side_by_side", "side_by_side_by_part_mean")):
                    by_part = self.moving[name][key]["crossing"][label]
                    self.assertAlmostEqual(sum(by_part.values()), self.moving[name][key]["crossing"][what]["mean"], delta=0.01, msg=(name, key, what))
                out, frames = self.moving[name][key]["trunk_bone_outside_m"], self.frames[name][key]["trunk_bone_outside_m"]
                self.assertAlmostEqual(out["most"], max(frames), places=6)
                self.assertEqual(frames[out["at_most"]], max(frames))
            mine = self.moving[name]["flank"]
            self.assertAlmostEqual(mine["trunk_farthest_bone"]["outside_m"], mine["trunk_bone_outside_m"]["most"], places=6)
            self.assertEqual(mine["trunk_farthest_bone"]["frame"], mine["trunk_bone_outside_m"]["at_most"])
            self.assertAlmostEqual(mine["bones_farthest_surely_outside_m"]["Torso"], mine["trunk_bone_outside_m"]["most"], places=6)

    def test_the_totals_are_the_frames_added_up(self):
        for key in ("original", "again", "flank"):
            for what in COUNTS:
                self.assertEqual(self.told["totals"][key][what], sum(sum(self.frames[name][key][what]) for name in CLIPS), (key, what))

    def test_the_hulls_corners_outside_the_skin_are_counted_slab_by_slab(self):
        for key in ("again", "flank"):
            rest = self.told["at_rest"][key]
            out = rest["trunk_standing_out"]
            self.assertEqual(out["corners"], sum(one["right"] + one["left"] for one in out["by_slab"].values()))
            self.assertAlmostEqual(out["farthest_m"], rest["trunk_farthest_bone"]["outside_m"], places=6)
            self.assertAlmostEqual(out["farthest_m"], rest["bones"]["Torso"]["farthest_surely_outside_m"], places=6)
            self.assertAlmostEqual(out["corners"] / out["of"], rest["bones"]["Torso"]["outside_share"], delta=1e-3)
            self.assertLessEqual(rest["trunk_farthest_bone"]["slab"], 19)

    def test_the_first_trial_is_what_was_built_and_measures_as_the_built_animal_does(self):
        trials, settings = self.told["trials"], self.told["settings"]
        self.assertEqual(trials["one_frame_in"], 8)
        self.assertEqual({name: len(frames) for name, frames in trials["frames"].items()}, {"01_Idle": 24, "02_Walk": 9, "03_Run": 4, "04_Attack": 12})
        first = trials["tried"][0]
        for what in ("sides_factor_of", "moved_by", "tapered_by_direction", "stays_beside_a_limb_within_m"):
            self.assertEqual(first[what], settings[what], what)
        self.assertAlmostEqual(first["off_most"], self.trunk["off_where_asked"]["most"], delta=1e-4)
        self.assertEqual(first["skin_volume_m3"], self.told["at_rest"]["flank"]["skin_volume_m3"])
        self.assertEqual(first["at_rest"]["pairs"], self.told["at_rest"]["flank"]["crossing"]["pairs"])
        self.assertEqual(first["at_rest"]["trunk_corners_outside"], self.told["at_rest"]["flank"]["trunk_standing_out"]["corners"])
        for key, sampled in (("flank", first["sampled"]), ("again", trials["tenth"])):
            for what in COUNTS:
                self.assertEqual(sampled[what], sum(self.frames[name][key][what][frame] for name, frames in trials["frames"].items() for frame in frames), (key, what))
        self.assertEqual(sum(first["sampled"]["by_part"].values()), first["sampled"]["side_by_side"] + first["sampled"]["apart_at_rest"])

    def test_every_trial_is_fitted_and_no_two_are_alike(self):
        tried = self.told["trials"]["tried"]
        self.assertEqual(len(tried), 8)
        how = [(one["sides_factor_of"], one["moved_by"], one["tapered_by_direction"], one["stays_beside_a_limb_within_m"]) for one in tried]
        self.assertEqual(len(set(how)), len(how))
        for one in tried:
            self.assertAlmostEqual(one["sides_factor"], self.told["source"]["factors"]["sides"] if one["sides_factor_of"] == "three" else self.told["source"]["sides_by_animal"]["alligator"], places=4)
            self.assertLess(one["off_most"], 0.035)
            self.assertGreater(one["skin_volume_m3"], self.told["at_rest"]["again"]["skin_volume_m3"])

    def test_the_charts_are_drawn_from_these_numbers(self):
        self.assertEqual((REVIEW / "flank.svg").read_text(encoding="utf-8"), chart.figure(self.told, **drawing.IN_MOTION))
        self.assertEqual((REVIEW / "trunk.svg").read_text(encoding="utf-8"), drawing.plan(self.told))
        for name in ("flank.svg", "trunk.svg"):
            root = ET.fromstring((REVIEW / name).read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"))
            self.assertTrue(any(child.tag.endswith("title") for child in root))

    def test_the_chart_of_the_trunk_marks_the_bone_that_stood_farthest_out_on_its_own_side(self):
        drawn = drawing.plan(self.told)
        self.assertEqual(drawn.count("<circle"), 1)
        self.assertIn("Bone 6.0 cm outside the tenth's skin here.", drawn)
        self.assertIn("Nowhere more than 2.9 cm outside the eleventh's.", drawn)
        self.assertIn("times 1.19", drawn)


@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review says, read from the numbers it holds."""

    @classmethod
    def setUpClass(cls):
        cls.told = read(REVIEW / "refit.json")
        cls.beside = read(REVIEW / "beside-rule.json")
        cls.before = read(REVIEWS / "refit-v9" / "beside-rule.json")
        cls.rule = read(ROOT / "docs" / "body-volume" / "direction-v3" / "results.json")
        cls.trunk, cls.moving, cls.totals, cls.rest = cls.told["trunk"], cls.told["in_motion"], cls.told["totals"], cls.told["at_rest"]
        cls.asked = np.array([cls.trunk["asked"][side] for side in SIDES]).T
        cls.short = {key: np.array([cls.trunk["short_m"][key][side] for side in SIDES]).T for key in ("again", "flank")}
        cls.wide = {key: np.array([cls.trunk["beside"][key][side] for side in SIDES]).T for key in ("again", "flank")}

    def test_the_fore_half_of_the_trunk_was_narrower_than_the_rule_and_the_hind_half_wider(self):
        self.assertEqual([int(slab) for slab in np.flatnonzero(self.asked[:, 0])], list(range(10, 19)))
        self.assertEqual([int(slab) for slab in np.flatnonzero(self.asked[:, 1])], list(range(12, 19)))
        was = self.short["again"]
        self.assertAlmostEqual(float(was[self.asked].min()), 0.037, places=3)
        self.assertAlmostEqual(float(was[self.asked].max()), 0.102, places=3)
        # Behind them the skin the body's bones hold by half reaches 8 to 27 cm farther than the rule: a thigh's is among it.
        self.assertTrue((was[:10, 0] < -0.08).all() and (was[:10] > -0.28).all())

    def test_the_skin_stood_two_to_twelve_hundredths_beyond_the_hull_where_three_animals_stand_eighteen(self):
        was, now = self.wide["again"][self.asked], self.wide["flank"][self.asked]
        self.assertAlmostEqual(float(was.min()), 1.020, places=3)
        self.assertAlmostEqual(float(was.max()), 1.116, places=3)
        self.assertAlmostEqual(float(np.median(was)), 1.045, delta=0.01)
        self.assertAlmostEqual(float(now.min()), 1.169, places=3)
        self.assertAlmostEqual(float(now.max()), 1.207, places=3)
        self.assertAlmostEqual(self.told["source"]["factors"]["sides"], 1.185, places=3)

    def test_each_side_asked_now_lies_within_a_centimetre_or_so_of_the_rule(self):
        now = self.short["flank"][self.asked]
        self.assertGreater(float(now.min()), -0.0125)
        self.assertLess(float(now.max()), 0.0105)
        self.assertAlmostEqual(self.trunk["off_where_asked"]["most"], 0.0186, places=4)
        self.assertEqual(len(self.trunk["left_after_each_round"]), 12)
        self.assertEqual(int(np.argmin(self.trunk["left_after_each_round"])), 4)

    def test_the_sides_not_asked_are_where_they_were_but_for_the_two_slabs_at_the_ends(self):
        change = np.abs(self.short["flank"] - self.short["again"])
        quiet = ~self.asked
        quiet[[9, 19]] = False
        self.assertLess(float(change[quiet].max()), 1e-4)
        # Evening carries a little into the slab before the first asked, and the easing a few centimetres into the last.
        self.assertLess(float(change[9].max()), 0.001)
        self.assertLess(float(change[19].max()), 0.031)

    def test_a_twenty_first_of_the_skins_points_move_and_none_that_a_limb_holds_alone(self):
        moved = self.told["moved"]
        self.assertEqual((moved["points"], moved["of"]), (1339, 28633))
        self.assertAlmostEqual(moved["most_m"], 0.106, places=3)
        self.assertAlmostEqual(moved["mean_where_moved_m"], 0.026, places=3)
        self.assertEqual(moved["own_share_none"]["points"], 0)
        self.assertEqual(moved["own_share_under_half"]["points"], 16)
        self.assertLess(moved["own_share_under_half"]["most_m"], 0.003)
        stays = moved["beside_a_limb"]
        self.assertEqual((stays["points_of_the_bodys_own"], stays["of_them_staying_in_part"], stays["of_them_staying_by_half_or_more"]), (22940, 2928, 1255))
        self.assertAlmostEqual(stays["mean_staying_where_moved"], 0.286, places=3)

    def test_the_hull_stands_half_as_far_outside_the_skin_in_two_fifths_as_many_corners(self):
        was, now = (self.rest[key]["trunk_standing_out"] for key in ("again", "flank"))
        self.assertEqual((was["corners"], now["corners"], was["of"]), (144, 57, 3159))
        self.assertAlmostEqual(was["farthest_m"], 0.060, places=3)
        self.assertAlmostEqual(now["farthest_m"], 0.029, places=3)
        self.assertEqual(was["by_slab"]["18"], {"right": 0, "left": 111})
        self.assertEqual(now["by_slab"], {"0": {"right": 5, "left": 0}, "10": {"right": 0, "left": 1}, "18": {"right": 0, "left": 51}})
        behind = [was["by_slab"][slab][side] for slab in ("16", "17") for side in SIDES]
        self.assertEqual((sum(behind), "16" in now["by_slab"], "17" in now["by_slab"]), (25, False, False))
        # The corner that stands farthest out is the same one, on the left at the shoulders' end, level with the hull's middle.
        for key in ("again", "flank"):
            far = self.rest[key]["trunk_farthest_bone"]
            self.assertEqual(far["slab"], 18)
            self.assertAlmostEqual(far["across_m"], -0.458, places=3)
            self.assertLess(abs(far["above_the_hulls_middle_m"]), 0.05)

    def test_no_other_regions_bones_are_covered_worse_at_rest(self):
        was, now = (self.rest[key]["bones"] for key in ("again", "flank"))
        for region in was:
            if region != "Torso":
                self.assertAlmostEqual(now[region]["farthest_surely_outside_m"], was[region]["farthest_surely_outside_m"], places=4, msg=region)
        self.assertEqual(now["Humeral"]["outside_share"], was["Humeral"]["outside_share"])

    def test_the_skin_holds_a_sixth_of_a_cubic_metre_more(self):
        was, now = self.rest["again"]["skin_volume_m3"], self.rest["flank"]["skin_volume_m3"]
        self.assertAlmostEqual(was, 9.254, places=3)
        self.assertAlmostEqual(now, 9.420, places=3)
        self.assertAlmostEqual(now - was, 0.166, places=3)
        self.assertAlmostEqual(now / 9.05 - 1, 0.041, places=3)

    def test_at_rest_it_crosses_itself_in_two_more_pairs_and_no_limb_meets_the_body(self):
        was, now = (self.rest[key]["crossing"] for key in ("again", "flank"))
        self.assertEqual((was["pairs"], now["pairs"]), (26, 28))
        self.assertEqual((now["side_by_side"], now["apart_at_rest"]), (0, 0))

    def test_by_the_rule_studys_own_code_the_trunk_is_nearer_the_rule_than_a_living_animal_held_out(self):
        fossil = self.beside["fossil"]
        for count in ("0.5", "0.98"):
            # The tenth refit's trunk at rest is the ninth's, and measures here as the ninth refit's page saved it.
            self.assertEqual(fossil[f"belly at {count}"]["by_rule"], self.before["fossil"][f"belly at {count}"]["by_rule"])
            self.assertEqual(fossil[f"belly at {count}"]["volume_m3"], self.before["fossil"][f"belly at {count}"]["volume_m3"])
        was, now, strict_was, strict = (fossil[name]["by_rule"]["three"] for name in ("belly at 0.5", "flank at 0.5", "belly at 0.98", "flank at 0.98"))
        self.assertAlmostEqual(was["reach"], 0.071, places=3)
        self.assertAlmostEqual(now["reach"], 0.047, places=3)
        self.assertAlmostEqual(strict_was["reach"], 0.071, delta=0.001)
        self.assertAlmostEqual(strict["reach"], 0.049, places=3)
        held = [self.rule["held_out"][name]["three"]["reach"] for name in ("alligator", "caiman", "chicken")]
        self.assertEqual([round(100 * one, 1) for one in held], [7.3, 6.3, 6.6])
        self.assertAlmostEqual(self.rule["mean_error_of_width"]["three"], 0.051, places=3)
        self.assertLess(now["reach"], min(held))
        # Nothing above or below the middle changed.
        for what in ("height", "above", "below", "slide"):
            self.assertAlmostEqual(now[what], was[what], places=6, msg=what)
            self.assertAlmostEqual(strict[what], strict_was[what], places=6, msg=what)

    def test_no_slab_is_left_narrower_than_every_animal_predicts_but_one_by_the_stricter_count(self):
        fossil = self.beside["fossil"]
        narrow = [fossil[name]["slabs_narrower_than_every_animal"] for name in ("belly at 0.5", "flank at 0.5", "belly at 0.98", "flank at 0.98")]
        self.assertEqual(narrow, [7, 0, 10, 1])
        wide = [fossil[name]["slabs_wider_than_every_animal"] for name in ("belly at 0.5", "flank at 0.5", "belly at 0.98", "flank at 0.98")]
        self.assertEqual(wide, [12, 13, 10, 10])

    def test_the_trunks_volume_is_over_the_rules_by_one_count_and_level_with_it_by_the_other(self):
        fossil = self.beside["fossil"]
        loose, strict = fossil["flank at 0.5"]["volume_m3"], fossil["flank at 0.98"]["volume_m3"]
        self.assertAlmostEqual(loose["skin"] / loose["predicted"] - 1, 0.131, places=3)
        self.assertAlmostEqual(strict["skin"] / strict["predicted"] - 1, 0.005, places=3)
        self.assertAlmostEqual(fossil["belly at 0.5"]["volume_m3"]["skin"] / loose["predicted"] - 1, 0.094, places=3)
        self.assertAlmostEqual(fossil["belly at 0.98"]["volume_m3"]["skin"] / strict["predicted"] - 1, -0.033, places=3)
        self.assertTrue(strict["least"] < strict["skin"] < strict["most"])
        self.assertGreater(loose["skin"], loose["most"])
        # By the looser count the rule's width was 17% under the skin's and is 19% under; by the stricter 2% over and 3% under.
        widths = [fossil[name]["by_rule"]["three"]["width"] for name in ("belly at 0.5", "flank at 0.5", "belly at 0.98", "flank at 0.98")]
        np.testing.assert_allclose(widths, [-0.172, -0.190, 0.019, -0.031], atol=0.001)

    def test_idling_and_walking_no_limb_meets_the_body_and_over_all_frames_more_meet_it(self):
        for name in ("01_Idle", "02_Walk"):
            for key in ("again", "flank"):
                self.assertEqual(self.moving[name][key]["crossing"]["apart_at_rest"]["most"], 0)
        self.assertEqual(self.totals["again"], {"pairs": 22904, "side_by_side": 538, "apart_at_rest": 1670})
        self.assertEqual(self.totals["flank"], {"pairs": 23471, "side_by_side": 594, "apart_at_rest": 2047})
        self.assertEqual(self.totals["original"], {"pairs": 31219, "side_by_side": 3807, "apart_at_rest": 2350})
        self.assertAlmostEqual(self.totals["flank"]["apart_at_rest"] / self.totals["again"]["apart_at_rest"] - 1, 0.226, places=3)
        self.assertLess(self.totals["flank"]["apart_at_rest"], self.totals["original"]["apart_at_rest"])

    def test_in_the_attack_the_right_thigh_meets_the_wider_flank_in_72_pairs_at_worst_for_51(self):
        was, now, artists = (self.moving["04_Attack"][key]["crossing"] for key in ("again", "flank", "original"))
        self.assertEqual((was["apart_at_rest"]["most"], now["apart_at_rest"]["most"], artists["apart_at_rest"]["most"]), (51, 72, 82))
        self.assertEqual(now["apart_at_rest"]["at_most"], 56)
        self.assertEqual(list(now["apart_at_rest_by_part_mean"]), ["thigh R × trunk"])
        self.assertEqual((was["pairs"]["most"], now["pairs"]["most"]), (160, 187))
        run_was, run_now = (self.moving["03_Run"][key]["crossing"]["apart_at_rest"]["most"] for key in ("again", "flank"))
        self.assertEqual((run_was, run_now), (19, 18))

    def test_in_motion_the_trunks_hull_stands_three_centimetres_less_far_out_in_every_clip(self):
        most = {name: [round(100 * self.moving[name][key]["trunk_bone_outside_m"]["most"], 1) for key in ("again", "flank")] for name in CLIPS}
        self.assertEqual(most, {"01_Idle": [6.4, 2.9], "02_Walk": [12.4, 9.3], "03_Run": [14.4, 11.3], "04_Attack": [7.6, 3.9]})
        for name in CLIPS:
            far = self.moving[name]["flank"]["trunk_farthest_bone"]
            # Always the same place: the left of the shoulders' end, beside the arm.
            self.assertEqual(far["slab"], 18)
            self.assertLess(far["across_m"], -0.41)
            self.assertLess(abs(far["above_the_hulls_middle_m"]), 0.07)

    def test_the_built_setting_crosses_itself_least_of_those_with_the_rules_factor(self):
        tried = self.told["trials"]["tried"]
        ruled = [one for one in tried if one["sides_factor_of"] == "three"]
        self.assertEqual(len(ruled), 7)
        self.assertEqual(min(ruled, key=lambda one: one["sampled"]["pairs"]), tried[0])
        self.assertEqual([one["sampled"]["pairs"] for one in tried], [2924, 2967, 3219, 3868, 4108, 4800, 3921, 2876])
        self.assertEqual(self.told["trials"]["tenth"], {"pairs": 2845, "side_by_side": 68, "apart_at_rest": 194})

    def test_without_the_skin_that_stays_a_wider_chest_goes_out_through_the_left_arm(self):
        tried = {(one["moved_by"], one["tapered_by_direction"], one["stays_beside_a_limb_within_m"], one["sides_factor_of"]): one for one in self.told["trials"]["tried"]}
        built = tried[("own skin whole", True, 0.6, "three")]
        bare = tried[("own skin whole", False, 0.0, "three")]
        self.assertNotIn("neck × upper arm L", built["sampled"]["by_part"])
        self.assertEqual(bare["sampled"]["by_part"]["neck × upper arm L"], 876)
        self.assertEqual((bare["sampled"]["side_by_side"], built["sampled"]["side_by_side"]), (1339, 78))
        self.assertEqual(tried[("own skin whole", True, 0.0, "three")]["sampled"]["by_part"]["neck × upper arm L"], 429)
        self.assertEqual(tried[("share", True, 0.0, "three")]["sampled"]["side_by_side"], 582)
        # What staying costs: more of the hull's corners left outside.
        self.assertEqual((bare["at_rest"]["trunk_corners_outside"], tried[("own skin whole", True, 0.0, "three")]["at_rest"]["trunk_corners_outside"], built["at_rest"]["trunk_corners_outside"]), (47, 38, 57))

    def test_the_least_animals_factor_leaves_more_bone_outside_and_fewer_meetings(self):
        least = self.told["trials"]["tried"][-1]
        self.assertEqual(least["sides_factor_of"], "least")
        self.assertAlmostEqual(least["sides_factor"], 1.126, places=3)
        self.assertEqual((least["at_rest"]["trunk_corners_outside"], least["sampled"]["apart_at_rest"]), (94, 217))
        self.assertAlmostEqual(least["at_rest"]["trunk_farthest_outside_m"], 0.042, places=3)
        self.assertAlmostEqual(least["skin_volume_m3"], 9.339, places=3)


if __name__ == "__main__":
    unittest.main()
