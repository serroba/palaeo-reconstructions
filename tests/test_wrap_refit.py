"""Bringing a skin towards its bones: the arithmetic and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other and with the second refit's, not that the animal is right.
"""

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = bool(importlib.util.find_spec("numpy"))
if HAVE:
    import numpy as np
    import refit_wrap_maths as wrap

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
LIMBS = ("Thigh", "Shank", "MT", "Humeral", "Forearm")


def box(low, high):
    """A closed box as corners and outward triangles."""
    points = np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])],
        dtype=float,
    )
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [corners for a, b, c, d in sides for corners in ((a, b, c), (a, c, d))]
    return points, np.array(faces, dtype=np.int64)


def squeezed(points, axis, to):
    """The move that takes a box's width along one axis to a share of itself."""
    move = np.zeros_like(points)
    move[:, axis] = (to - 1) * points[:, axis]
    return move


@unittest.skipUnless(HAVE, NEEDS)
class MoveTest(unittest.TestCase):
    def setUp(self):
        self.rest, self.faces = box((-1.0, -2.0, -0.5), (1.0, 2.0, 0.5))

    def test_a_closed_skin_holds_its_volume_whichever_way_it_is_wound(self):
        self.assertAlmostEqual(wrap.enclosed(self.rest, self.faces), 8.0)
        self.assertAlmostEqual(wrap.enclosed(self.rest, self.faces[:, ::-1]), 8.0)
        self.assertAlmostEqual(wrap.enclosed(self.rest + [3.0, -2.0, 5.0], self.faces), 8.0)

    def test_nothing_moves_at_nothing_and_the_whole_move_is_made_at_one(self):
        moves = {"wide": squeezed(self.rest, 0, 0.5), "tall": squeezed(self.rest, 2, 0.5)}
        np.testing.assert_array_equal(wrap.blended(self.rest, moves, {"wide": 0.0, "tall": 0.0}), self.rest)
        whole = wrap.blended(self.rest, moves, {"wide": 1.0, "tall": 1.0})
        np.testing.assert_allclose(whole, self.rest * [0.5, 1.0, 0.5])
        # The skin it is given is left as it was.
        self.assertAlmostEqual(wrap.enclosed(self.rest, self.faces), 8.0)

    def test_a_region_with_no_amount_is_left_alone(self):
        moves = {"wide": squeezed(self.rest, 0, 0.5), "tall": squeezed(self.rest, 2, 0.5)}
        made = wrap.blended(self.rest, moves, {"tall": 0.5})
        np.testing.assert_allclose(made, self.rest * [1.0, 1.0, 0.75])


@unittest.skipUnless(HAVE, NEEDS)
class AmountTest(unittest.TestCase):
    def setUp(self):
        self.rest, self.faces = box((-1.0, -2.0, -0.5), (1.0, 2.0, 0.5))
        # At one the box is a quarter as wide.
        self.move = squeezed(self.rest, 0, 0.25)

    def holds(self, amount):
        return wrap.enclosed(self.rest + amount * self.move, self.faces)

    def test_the_amount_brings_the_volume_to_what_is_wanted(self):
        # Width goes from 1 to a quarter, so volume is 8 (1 - 0.75 amount).
        amount = wrap.reached(self.holds, 5.0)
        self.assertAlmostEqual(amount, 0.5, places=9)
        self.assertAlmostEqual(self.holds(amount), 5.0, places=8)

    def test_a_skin_that_already_holds_less_is_left_as_it_was(self):
        self.assertEqual(wrap.reached(self.holds, 9.0), 0.0)
        self.assertEqual(wrap.reached(self.holds, 8.0), 0.0)

    def test_a_skin_is_not_taken_past_its_bones(self):
        # On the solid the box still holds 2.
        self.assertEqual(wrap.reached(self.holds, 1.0), 1.0)
        self.assertEqual(wrap.reached(self.holds, 2.0), 1.0)

    def test_a_miss_counts_only_where_the_amount_was_free(self):
        self.assertEqual(wrap.missed(7.0, 9.0, 0.0), 0.0)
        self.assertEqual(wrap.missed(2.0, 1.0, 1.0), 0.0)
        self.assertAlmostEqual(wrap.missed(5.5, 5.0, 0.4), 0.1)
        # An amount at its end with the measure on the wrong side is a fault, not a stop.
        self.assertAlmostEqual(wrap.missed(9.9, 9.0, 0.0), 0.1)
        self.assertAlmostEqual(wrap.missed(0.9, 1.0, 1.0), 0.1)


@unittest.skipUnless(HAVE, NEEDS)
class SharedSkinTest(unittest.TestCase):
    """Two regions that move the same skin, as a thigh and a trunk do where they meet."""

    def setUp(self):
        self.rest, self.faces = box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
        self.moves = {"wide": squeezed(self.rest, 0, 0.5), "tall": squeezed(self.rest, 2, 0.5)}
        # Twice the box's width, and what the whole box holds: the second depends on both amounts.
        self.measures = {
            "wide": lambda amounts: self.width(amounts) * 2.0,
            "tall": lambda amounts: wrap.enclosed(wrap.blended(self.rest, self.moves, amounts), self.faces),
        }

    def width(self, amounts):
        made = wrap.blended(self.rest, self.moves, amounts)
        return float(made[:, 0].max() - made[:, 0].min())

    def test_each_region_reaches_its_own_measure_with_the_other_as_it_ends(self):
        wanted = {"wide": 3.0, "tall": 4.5}
        amounts, rounds = wrap.settled(self.measures, wanted)
        # The width goes to 1.5, so the height must go from 2 to 1.5.
        self.assertAlmostEqual(amounts["wide"], 0.5, places=6)
        self.assertAlmostEqual(amounts["tall"], 0.5, places=6)
        self.assertLessEqual(rounds, 3)
        for name, measure in self.measures.items():
            self.assertAlmostEqual(measure(amounts), wanted[name], places=6)

    def test_a_region_that_cannot_reach_its_measure_stops_at_its_bones(self):
        amounts, _rounds = wrap.settled(self.measures, {"wide": 3.0, "tall": 1.0})
        self.assertEqual(amounts["tall"], 1.0)
        self.assertAlmostEqual(self.measures["tall"](amounts), 3.0, places=6)

    def test_amounts_that_never_settle_are_a_fault(self):
        # One wants to be what the other is not and the other to be the same, so each round undoes the last.
        chasing = {
            "a": lambda amounts: 2.0 - amounts["b"] - amounts["a"],
            "b": lambda amounts: 1.0 + amounts["a"] - amounts["b"],
        }
        with self.assertRaises(ValueError):
            wrap.settled(chasing, {"a": 1.0, "b": 1.0}, rounds=5)


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    """What was saved beside the review page agrees with itself and with the second refit."""

    @classmethod
    def setUpClass(cls):
        cls.wrap = json.loads((REVIEWS / "refit-v3" / "refit.json").read_text(encoding="utf-8"))
        cls.second = json.loads((REVIEWS / "refit-v2" / "refit.json").read_text(encoding="utf-8"))

    def test_built_on_the_second_refit_as_it_is_saved(self):
        source = self.wrap["source"]
        saved = ROOT / source["numbers_of_that"]
        self.assertEqual(source["built_on"], self.second["version"])
        self.assertEqual(hashlib.sha256(saved.read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(source["model_sha256"], self.second["source"]["model_sha256"])
        self.assertEqual(source["skeleton"], self.second["source"]["skeleton"])
        self.assertLess(abs(self.wrap["metres_for_one_file_unit"] / self.second["metres_for_one_file_unit"] - 1), 2e-3)

    def test_the_skin_it_starts_from_is_the_second_refits(self):
        self.assertLess(abs(self.wrap["skin_volume_m3"]["before"] / self.second["skin_volume_m3"]["body"] - 1), 1e-3)
        for region in LIMBS:
            before = self.wrap["segments_m3"]["before"][region]
            self.assertLess(abs(before / self.second["segments_m3"]["body"][region] - 1), 2e-3, region)

    def test_it_is_fitted_to_the_second_refits_estimates(self):
        group = self.wrap["fitted_to"]
        self.assertEqual(group, self.second["fitted_to"])
        self.assertEqual(self.wrap["skin_volume_m3"]["estimated"], self.second["estimated_m3"][group]["body"])
        self.assertEqual(self.wrap["segments_m3"]["wanted"], self.second["segments_wanted_m3"])
        for name, found in self.wrap["spine_for_each_estimate"].items():
            self.assertEqual(found["estimated_m3"], self.second["estimated_m3"][name]["body"])

    def test_every_amount_lies_between_nothing_and_the_bones(self):
        self.assertEqual(set(self.wrap["amount"]), {*LIMBS, "Spine"})
        for name, amount in self.wrap["amount"].items():
            self.assertGreaterEqual(amount, 0.0, name)
            self.assertLessEqual(amount, 1.0, name)

    def test_each_fitted_volume_is_what_was_wanted_where_its_amount_was_free(self):
        after, wanted = self.wrap["segments_m3"]["after"], self.wrap["segments_m3"]["wanted"]
        for region in LIMBS:
            if 0.0 < self.wrap["amount"][region] < 1.0:
                self.assertLess(abs(after[region] / wanted[region] - 1), 1e-3, region)
            self.assertLess(self.wrap["missed_by"][region], 1e-3, region)
        skin = self.wrap["skin_volume_m3"]
        if 0.0 < self.wrap["amount"]["Spine"] < 1.0:
            self.assertLess(abs(skin["after"] / skin["estimated"] - 1), 1e-3)
        self.assertLess(self.wrap["missed_by"]["Spine"], 1e-3)

    def test_no_volume_grows_and_none_goes_below_what_its_bones_leave(self):
        segments = self.wrap["segments_m3"]
        for region in LIMBS:
            self.assertLessEqual(segments["after"][region], segments["before"][region] * (1 + 1e-4), region)
            self.assertGreaterEqual(segments["after"][region], segments["on_the_bones"][region] * (1 - 1e-4), region)
        self.assertLess(self.wrap["skin_volume_m3"]["after"], self.wrap["skin_volume_m3"]["before"])

    def test_the_spine_goes_farther_for_a_smaller_estimate(self):
        each = self.wrap["spine_for_each_estimate"]
        order = sorted(each, key=lambda name: each[name]["estimated_m3"])
        amounts = [each[name]["amount"] for name in order]
        self.assertEqual(amounts, sorted(amounts, reverse=True))
        for name, found in each.items():
            if found["amount"] < 1.0:
                self.assertLess(abs(found["skin_m3"] / found["estimated_m3"] - 1), 1e-3, name)
            else:
                # The envelope is reached first, and the skin still holds more.
                self.assertGreaterEqual(found["skin_m3"], found["estimated_m3"] * (1 - 1e-3), name)
        fitted = each[self.wrap["fitted_to"]]
        self.assertAlmostEqual(fitted["amount"], self.wrap["amount"]["Spine"], places=4)

    def test_the_feet_meet_the_ground_as_the_second_refits_do(self):
        self.assertEqual(set(self.wrap["ground"]), {f"{name} · body" for name in self.second["legs"]})
        self.assertGreater(self.wrap["points_stood_on"], 0)
        for clip, found in self.wrap["ground"].items():
            self.assertLess(found["lowest_points_apart_m"], 1e-3, clip)
            self.assertLess(found["planted_foot_left_hanging_m"], 1e-3, clip)

    def test_the_counts_of_what_moved_are_possible(self):
        moved = self.wrap["moved"]
        self.assertLess(moved["points_moved_over_1cm"], moved["points"])
        self.assertGreater(moved["points_moved_over_1cm"], 0)
        # Folds are counted and kept few: under one triangle in a hundred.
        self.assertLess(moved["triangles_turned_over"], moved["triangles"] / 100)
        self.assertGreater(moved["farthest_m"], 0.01)
        # What is left of the spine's move is the share its amount did not take.
        short = 1 - self.wrap["amount"]["Spine"]
        self.assertLessEqual(moved["spine_short_of_its_whole_move_m"], short * moved["farthest_m"] / (1 - short) * 1.01 + 1e-6)

    def test_the_parts_left_alone_cover_their_bones_as_they_did(self):
        before, after = self.wrap["bones"]["before"], self.wrap["bones"]["after"]
        for region in ("Head", "Tail"):
            self.assertEqual(before[region], after[region], region)
        self.assertEqual(set(before), set(after))


if __name__ == "__main__":
    unittest.main()
