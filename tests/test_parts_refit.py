"""Fitting the wrapped adult's neck, tail and hips one by one: the arithmetic and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other and with the second and third refits', not that the animal
is right.
"""

import hashlib
import importlib.util
import json
import math
import sys
import unittest
from itertools import pairwise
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
ALONG = ("Head", "Neck", "Torso", "Tail")
LIMBS = ("Shank", "MT", "Humeral", "Forearm")
FITTED = ("Thigh", *LIMBS, "Neck", "Tail", "Trunk")
SKINS = ("second", "third", "after")


def box(low, high):
    """A closed box as corners and outward triangles."""
    points = np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])],
        dtype=float,
    )
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [corners for a, b, c, d in sides for corners in ((a, b, c), (a, c, d))]
    return points, np.array(faces, dtype=np.int64)


def wedge():
    """A solid with three square corners at the origin and one slanted face: it holds a sixth."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float)
    return points, np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], dtype=np.int64)


def loose(points, faces):
    """The same skin as triangles that share no point: every corner of every triangle is its own."""
    return points[faces].reshape(-1, 3), np.arange(3 * len(faces), dtype=np.int64).reshape(-1, 3)


@unittest.skipUnless(HAVE, NEEDS)
class CutTest(unittest.TestCase):
    def setUp(self):
        self.rest, self.faces = box((-1.0, -2.0, -0.5), (1.0, 2.0, 0.5))

    def test_a_solid_cut_across_holds_what_lies_on_the_low_side(self):
        for cut, wanted in ((0.0, 4.0), (-1.0, 2.0), (1.5, 7.0)):
            self.assertAlmostEqual(wrap.low_side(self.rest, self.faces, cut), wanted, msg=str(cut))
        self.assertAlmostEqual(wrap.low_side(self.rest, self.faces, 0.5, axis=0), 6.0)
        self.assertAlmostEqual(wrap.low_side(self.rest, self.faces, 0.25, axis=2), 6.0)

    def test_a_cut_beyond_either_end_takes_nothing_or_everything(self):
        for cut in (-2.5, -math.inf):
            self.assertEqual(wrap.low_side(self.rest, self.faces, cut), 0.0)
        for cut in (2.5, math.inf):
            self.assertAlmostEqual(wrap.low_side(self.rest, self.faces, cut), 8.0)

    def test_it_does_not_matter_which_way_the_faces_are_wound_or_where_the_solid_stands(self):
        self.assertAlmostEqual(wrap.low_side(self.rest, self.faces[:, ::-1], -1.0), 2.0)
        moved = self.rest + [30.0, 5.0, -7.0]
        self.assertAlmostEqual(wrap.low_side(moved, self.faces, 4.0), 2.0)

    def test_a_cut_through_slanted_faces_is_exact(self):
        points, faces = wedge()
        self.assertAlmostEqual(wrap.enclosed(points, faces), 1 / 6)
        for height in (0.1, 0.25, 0.5, 0.9):
            # What is cut off above the plane is the same solid, smaller.
            wanted = (1 - (1 - height) ** 3) / 6
            for axis, order in ((1, [0, 1, 2]), (0, [1, 0, 2]), (2, [0, 2, 1])):
                turned = points[:, order]
                self.assertAlmostEqual(wrap.low_side(turned, faces, height, axis), wanted, places=12)
                self.assertAlmostEqual(wrap.low_side(turned, faces[:, ::-1], height, axis), wanted, places=12)

    def test_the_stretches_between_cuts_add_up_to_the_whole(self):
        points, faces = wedge()
        cuts = [-math.inf, 0.2, 0.35, 0.8, math.inf]
        parts = [wrap.slab(points, faces, low, high) for low, high in pairwise(cuts)]
        self.assertTrue(all(part > 0 for part in parts))
        self.assertAlmostEqual(sum(parts), wrap.enclosed(points, faces), places=12)
        self.assertAlmostEqual(wrap.slab(self.rest, self.faces, -1.0, 1.5), 5.0)

    def test_some_of_a_skins_faces_are_measured_where_the_cut_closes_them(self):
        # Two boxes as one skin: a body along the cut's axis and a foot that stands behind the cut.
        foot, feet = box((3.0, 1.0, -3.0), (4.0, 1.5, -2.0))
        points = np.vstack([self.rest, foot])
        faces = np.vstack([self.faces, feet + len(self.rest)])
        of_the_foot = np.arange(len(faces)) >= len(self.faces)
        for turned in (faces, faces[:, ::-1]):
            outward = wrap.wound(points, turned)
            self.assertEqual(outward, 1.0 if turned is faces else -1.0)
            # Behind the cut the whole skin holds a quarter of the body and all of the foot.
            self.assertAlmostEqual(wrap.slab(points, turned, 1.0, math.inf), 2.0 + 0.5)
            self.assertAlmostEqual(wrap.slab(points, turned[~of_the_foot], 1.0, math.inf, facing=outward), 2.0)
            self.assertAlmostEqual(wrap.slab(points, turned[of_the_foot], 1.0, math.inf, facing=outward), 0.5)
            # A cut through the foot closes each side of it.
            self.assertAlmostEqual(wrap.slab(points, turned[of_the_foot], 1.25, math.inf, facing=outward), 0.25)

    def test_faces_a_cut_does_not_close_measure_differently_across_two_directions(self):
        outward = wrap.wound(self.rest, self.faces)

        def both(faces):
            one = wrap.slab(self.rest, faces, 1.0, math.inf, facing=outward)
            return one, wrap.slab(self.rest[:, ::-1], faces, 1.0, math.inf, facing=-outward)

        def without(axis, at):
            return self.faces[~(self.rest[self.faces][:, :, axis] == at).all(axis=1)]

        self.assertAlmostEqual(both(self.faces)[0], 2.0)
        self.assertAlmostEqual(both(self.faces)[1], 2.0)
        # The body without its top is open behind the cut: the two measures disagree, which is how a caller can tell.
        one, other = both(without(2, 0.5))
        self.assertAlmostEqual(one, 1.0)
        self.assertAlmostEqual(other, 2.0)
        # An opening that faces straight along the cut's axis is not seen: it looks like the cut itself.
        one, other = both(without(1, 2.0))
        self.assertAlmostEqual(one, other)

    def test_a_skin_that_holds_nothing_gives_nothing(self):
        flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        both_ways = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int64)
        self.assertEqual(wrap.low_side(flat, both_ways, 0.5), 0.0)


@unittest.skipUnless(HAVE, NEEDS)
class HandOverTest(unittest.TestCase):
    """Stretches along a line that give way to one another smoothly."""

    def setUp(self):
        self.along = np.linspace(-4.0, 4.0, 801)
        self.shares = wrap.handed_over(self.along, [-1.0, 2.0], 0.5)

    def test_every_point_is_shared_out_whole(self):
        self.assertEqual(self.shares.shape, (801, 3))
        np.testing.assert_allclose(self.shares.sum(axis=1), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(self.shares.min()), 0.0)
        self.assertLessEqual(float(self.shares.max()), 1.0)

    def test_away_from_a_cut_a_point_is_wholly_one_stretchs(self):
        for at, stretch in ((-4.0, 0), (-1.25, 0), (-0.75, 1), (1.75, 1), (2.25, 2), (4.0, 2)):
            row = self.shares[int(np.argmin(np.abs(self.along - at)))]
            self.assertAlmostEqual(row[stretch], 1.0, msg=str(at))

    def test_at_a_cut_a_point_is_half_of_each(self):
        np.testing.assert_allclose(wrap.handed_over(np.array([-1.0, 2.0]), [-1.0, 2.0], 0.5), [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])

    def test_a_share_eases_in_and_out_and_changes_nowhere_suddenly(self):
        first, last = self.shares[:, 0], self.shares[:, 2]
        self.assertTrue(bool((np.diff(first) <= 1e-12).all()))
        self.assertTrue(bool((np.diff(last) >= -1e-12).all()))
        # Over a ramp half a unit long no step of a hundredth of a unit changes a share by more than three hundredths.
        self.assertLess(float(np.abs(np.diff(self.shares, axis=0)).max()), 0.031)
        # Easing: slowest at each end of the ramp, fastest at the cut.
        ramp = (self.along > -1.25) & (self.along < -0.75)
        change = np.abs(np.diff(first))[ramp[:-1]]
        self.assertLess(change[0], change[len(change) // 2])
        self.assertLess(change[-1], change[len(change) // 2])

    def test_it_is_the_same_from_either_end(self):
        back = wrap.handed_over(-self.along, [-2.0, 1.0], 0.5)
        np.testing.assert_allclose(back[:, ::-1], self.shares, atol=1e-12)

    def test_no_cut_leaves_one_stretch_that_holds_everything(self):
        np.testing.assert_array_equal(wrap.handed_over(self.along, [], 0.5), np.ones((801, 1)))

    def test_cuts_out_of_order_or_closer_than_a_ramp_are_refused(self):
        for cuts, ramp in (([2.0, -1.0], 0.5), ([0.0, 0.4], 0.5), ([0.0], 0.0), ([0.0], -1.0)):
            with self.assertRaises(ValueError):
                wrap.handed_over(self.along, cuts, ramp)


@unittest.skipUnless(HAVE, NEEDS)
class StepsTest(unittest.TestCase):
    def setUp(self):
        self.rest, self.faces = box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    def test_a_move_that_is_the_same_everywhere_has_no_steps(self):
        found = wrap.steps(self.rest, np.full_like(self.rest, 0.25), self.faces)
        # Twelve edges of the box and one across each of its six faces.
        self.assertEqual(len(found), 18)
        self.assertEqual(float(found.max()), 0.0)

    def test_a_step_is_how_much_the_move_changes_along_an_edge(self):
        move = np.zeros_like(self.rest)
        move[0] = [0.0, 0.3, 0.4]
        found = wrap.steps(self.rest, move, self.faces)
        meeting = int(((self.faces == 0).any(axis=1)).sum())
        # A corner where that many triangles meet has one more edge than triangles round an open
        # fan, and as many round a closed one. On a box it is closed.
        self.assertEqual(int((found > 0).sum()), meeting)
        np.testing.assert_allclose(found[found > 0], 0.5)

    def test_points_in_the_same_place_count_as_one(self):
        points, faces = loose(self.rest, self.faces)
        self.assertEqual(len(points), 36)
        move = np.zeros_like(points)
        move[(points == self.rest[0]).all(axis=1)] = [0.0, 0.3, 0.4]
        apart, joined = wrap.steps(points, move, faces), wrap.steps(self.rest, np.where((np.arange(8) == 0)[:, None], [0.0, 0.3, 0.4], 0.0), self.faces)
        np.testing.assert_allclose(np.sort(apart), np.sort(joined))


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    """What was saved beside the review page agrees with itself and with the two refits before it."""

    @classmethod
    def setUpClass(cls):
        cls.parts = json.loads((REVIEWS / "refit-v4" / "refit.json").read_text(encoding="utf-8"))
        cls.third = json.loads((REVIEWS / "refit-v3" / "refit.json").read_text(encoding="utf-8"))
        cls.second = json.loads((REVIEWS / "refit-v2" / "refit.json").read_text(encoding="utf-8"))

    def test_built_on_the_third_refit_as_it_is_saved(self):
        source = self.parts["source"]
        self.assertEqual(source["built_on"], self.third["version"])
        for path, digest in ((source["numbers_of_that"], source["numbers_sha256"]), (source["estimates_from"], source["estimates_sha256"])):
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest, path)
        self.assertEqual(source["model_sha256"], self.third["source"]["model_sha256"])
        self.assertEqual(source["skeleton"], self.third["source"]["skeleton"])
        self.assertEqual(self.parts["metres_for_one_file_unit"], self.third["metres_for_one_file_unit"])
        self.assertEqual(self.parts["envelope_m3"], self.third["envelope_m3"])
        self.assertEqual(self.parts["points_stood_on"], self.third["points_stood_on"])

    def test_the_skins_it_is_set_beside_are_the_two_refits_before_it(self):
        skin = self.parts["skin_volume_m3"]
        self.assertLess(abs(skin["before"] / self.third["skin_volume_m3"]["before"] - 1), 1e-4)
        self.assertLess(abs(skin["third"] / self.third["skin_volume_m3"]["after"] - 1), 1e-4)
        thigh = self.parts["thigh_m3"]["between_its_joints"]
        self.assertLess(abs(thigh["second"] / self.third["segments_m3"]["before"]["Thigh"] - 1), 1e-4)
        self.assertLess(abs(thigh["third"] / self.third["segments_m3"]["after"]["Thigh"] - 1), 1e-4)
        for region in LIMBS:
            self.assertLess(abs(self.parts["segments_m3"]["before"][region] / self.third["segments_m3"]["before"][region] - 1), 1e-4, region)

    def test_it_is_fitted_to_the_second_refits_estimates(self):
        self.assertEqual(self.parts["fitted_to"], self.second["fitted_to"])
        self.assertEqual(set(self.parts["for_each_estimate"]), set(self.second["estimated_m3"]))
        for group, fit in self.parts["for_each_estimate"].items():
            told = self.second["estimated_m3"][group]
            self.assertEqual(set(fit["estimated_m3"]), set(FITTED), group)
            self.assertEqual(fit["estimated_m3"]["Trunk"], told["body"], group)
            for name in FITTED[:-1]:
                self.assertEqual(fit["estimated_m3"][name], told["regions"][name], f"{group} {name}")
        own = self.parts["for_each_estimate"][self.parts["fitted_to"]]
        self.assertEqual(own["amount"], self.parts["amount"])
        self.assertEqual(self.parts["skin_volume_m3"]["estimated"], own["estimated_m3"]["Trunk"])
        asked = self.second["segments_wanted_m3"]
        self.assertLess(abs(self.parts["thigh_m3"]["wanted"] / asked["Thigh"] - 1), 1e-4)
        self.assertEqual(tuple(self.parts["segments_m3"]["wanted"]), LIMBS)
        for region in LIMBS:
            self.assertLess(abs(self.parts["segments_m3"]["wanted"][region] / asked[region] - 1), 1e-4, region)

    def test_the_keys_along_the_spine_follow_the_published_stretches(self):
        settings = self.parts["settings"]
        self.assertEqual(settings["keys_along_the_spine"], {"Neck": "Neck", "Tail": "Tail", "Trunk": "Torso"})
        self.assertTrue(all(name.startswith("DEF-") for name in settings["spine_bones"]))
        # A ramp must leave each stretch somewhere wholly its own.
        cuts = self.parts["cuts_m"]
        self.assertGreater(settings["ramp_m"], 0.0)
        self.assertLess(settings["ramp_m"], cuts["Torso | Tail"] - cuts["Neck | Torso"])
        self.assertLess(settings["ramp_m"] / 2, cuts["Neck | Torso"] - cuts["Head | Neck"])

    def test_every_amount_lies_between_nothing_and_the_bones(self):
        for group, fit in self.parts["for_each_estimate"].items():
            self.assertEqual(tuple(fit["amount"]), FITTED, group)
            for name, amount in fit["amount"].items():
                self.assertGreaterEqual(amount, 0.0, f"{group} {name}")
                self.assertLessEqual(amount, 1.0, f"{group} {name}")

    def test_each_fitted_volume_is_what_was_wanted_where_its_amount_was_free(self):
        for group, fit in self.parts["for_each_estimate"].items():
            for name in FITTED:
                amount, holds, wanted = fit["amount"][name], fit["holds_m3"][name], fit["estimated_m3"][name]
                where = f"{group} {name}"
                self.assertLess(fit["missed_by"][name], 1e-3, where)
                if 0.0 < amount < 1.0:
                    self.assertLess(abs(holds / wanted - 1), 1e-3, where)
                elif amount == 0.0:
                    # Skin is never pushed outward: it already holds no more than was wanted.
                    self.assertLessEqual(holds, wanted * (1 + 1e-3), where)
                else:
                    # The bones are reached first, and the skin still holds more.
                    self.assertGreaterEqual(holds, wanted * (1 - 1e-3), where)
        # At the set the study is left at, every amount was free.
        self.assertTrue(all(0.0 < amount < 1.0 for amount in self.parts["amount"].values()))
        self.assertEqual(self.parts["missed_by"], self.parts["for_each_estimate"][self.parts["fitted_to"]]["missed_by"])

    def test_the_stretches_along_the_body_add_up_to_each_whole_skin(self):
        along, skin = self.parts["along_m3"], self.parts["skin_volume_m3"]
        cuts = list(self.parts["cuts_m"].values())
        self.assertEqual(list(self.parts["cuts_m"]), [f"{a} | {b}" for a, b in pairwise(ALONG)])
        self.assertEqual(cuts, sorted(cuts))
        for label, whole in zip(SKINS, (skin["before"], skin["third"], skin["after"]), strict=True):
            self.assertEqual(tuple(along[label]), ALONG, label)
            self.assertLess(abs(sum(along[label].values()) / whole - 1), 1e-4, label)

    def test_the_neck_and_the_tail_hold_their_own_estimates_and_the_third_refits_did_not(self):
        along = self.parts["along_m3"]
        for region in ("Neck", "Tail"):
            self.assertLess(abs(along["after"][region] / along["estimated"][region] - 1), 1e-3, region)
            self.assertGreater(abs(along["third"][region] / along["estimated"][region] - 1), 0.2, region)
            self.assertEqual(along["estimated"][region], self.second["estimated_m3"][self.parts["fitted_to"]]["regions"][region])
        # The third refit left the tail alone and made the trunk and neck pay for it.
        self.assertGreater(along["third"]["Tail"], along["estimated"]["Tail"])
        self.assertLess(along["third"]["Neck"], along["estimated"]["Neck"])
        self.assertGreater(along["after"]["Torso"], along["third"]["Torso"])

    def test_no_stretch_grows_and_none_goes_below_what_its_bones_leave(self):
        along = self.parts["along_m3"]
        for region in ALONG:
            self.assertLessEqual(along["after"][region], along["second"][region] * (1 + 1e-4), region)
            self.assertGreaterEqual(along["after"][region], along["on_the_bones"][region] * (1 - 1e-4), region)
        segments = self.parts["segments_m3"]
        for region in LIMBS:
            self.assertLessEqual(segments["after"][region], segments["before"][region] * (1 + 1e-4), region)
            self.assertGreaterEqual(segments["after"][region], segments["on_the_bones"][region] * (1 - 1e-4), region)
        skin = self.parts["skin_volume_m3"]
        self.assertLess(skin["after"], skin["before"])

    def test_a_thigh_is_counted_with_its_hip(self):
        thigh = self.parts["thigh_m3"]
        with_hip = thigh["with_its_hip"]
        self.assertLess(abs(with_hip["after"] / thigh["wanted"] - 1), 1e-3)
        self.assertGreater(with_hip["before"], with_hip["after"])
        # With its keys at one a thigh's skin lies on the bones of the hips, and its own bone is what is left of it.
        self.assertLess(abs(with_hip["on_the_bones"] / thigh["hull_outside_the_envelope"] - 1), 1e-3)
        self.assertLess(abs((self.parts["hips_m3"] - self.parts["envelope_m3"]) / 2 / thigh["hull_outside_the_envelope"] - 1), 2e-3)
        # The measure that stops at the hip joint misses what lies beside the pelvis.
        self.assertGreater(with_hip["before"], thigh["between_its_joints"]["second"])
        self.assertLessEqual(thigh["between_its_joints"]["after"], thigh["between_its_joints"]["second"] * (1 + 1e-4))

    def test_the_thighs_stand_off_the_trunk_and_no_farther_than_they_did(self):
        across = self.parts["across_the_hips_m"]
        self.assertEqual(set(across), {"envelope_between_them", "thigh_bones", *SKINS})
        # Skin is only brought in: the thighs are no farther apart than the second refit's, to a millimetre.
        for label in ("third", "after"):
            self.assertLessEqual(across[label], across["second"] + 1e-3, label)
        # The envelope is the bones' and lies inside every skin.
        self.assertGreater(across["envelope_between_them"], 0.3)
        for label in SKINS:
            self.assertGreater(across[label], across["envelope_between_them"], label)
            # No corner of a thigh bone's hull is outside any of these skins, so none is narrower than the bones.
            self.assertGreater(across[label], across["thigh_bones"], label)

    def test_the_move_has_fewer_sharp_steps_than_the_third_refits(self):
        steps = self.parts["steps"]
        self.assertGreater(steps["edges"], self.parts["moved"]["triangles"])
        for found in (steps["third"], steps["after"]):
            self.assertLessEqual(found["over_10cm"], found["over_5cm"])
            self.assertLess(found["over_5cm"], steps["edges"])
        for name in ("largest_m", "over_5cm", "over_10cm"):
            self.assertLess(steps["after"][name], steps["third"][name], name)

    def test_the_feet_meet_the_ground_as_the_third_refits_do(self):
        self.assertEqual(set(self.parts["ground"]), set(self.third["ground"]))
        self.assertGreater(self.parts["points_stood_on"], 0)
        for clip, found in self.parts["ground"].items():
            self.assertLess(found["lowest_points_apart_m"], 1e-3, clip)
            self.assertLess(found["planted_foot_left_hanging_m"], 1e-3, clip)

    def test_the_counts_of_what_moved_are_possible(self):
        moved = self.parts["moved"]
        self.assertEqual(moved["points"], self.third["moved"]["points"])
        self.assertEqual(moved["triangles"], self.third["moved"]["triangles"])
        self.assertLess(0, moved["points_moved_over_1cm"])
        self.assertLess(moved["points_moved_over_1cm"], moved["points"])
        self.assertGreater(moved["farthest_m"], 0.01)
        turned = moved["triangles_turned_over"]
        self.assertEqual(turned["third"], self.third["moved"]["triangles_turned_over"])
        # Folds are counted and kept few: under one triangle in a hundred.
        self.assertLess(turned["after"], moved["triangles"] / 100)

    def test_a_foot_behind_the_last_cut_is_not_counted_as_tail(self):
        limbs = self.parts["limb_skin"]
        self.assertEqual(set(limbs), {"legs", "arms"})
        for limb, found in limbs.items():
            self.assertGreater(found["points"], 0, limb)
            self.assertLessEqual(found["ahead_of_the_trunks_stretch"] + found["behind_it"], found["points"], limb)
        self.assertEqual(limbs["legs"]["ahead_of_the_trunks_stretch"], 0)
        self.assertEqual(limbs["arms"]["behind_it"], 0)
        # At rest one foot stands under the root of the tail. What it holds there is positive,
        # is less than one leg below the knee could hold, and is never more than before the skin moved.
        behind = limbs["legs"]["behind_it_m3"]
        self.assertEqual(tuple(behind), SKINS)
        self.assertGreater(limbs["legs"]["behind_it"], 0)
        below_the_knee = self.second["segments_m3"]["body"]
        for label in SKINS:
            self.assertGreater(behind[label], 0.0, label)
            self.assertLessEqual(behind[label], behind["second"] * (1 + 1e-4), label)
        self.assertLess(behind["second"], below_the_knee["Shank"] + below_the_knee["MT"] + 0.2)
        # The published tail estimate is a tail's, so the stretch set against it leaves that foot out.
        along = self.parts["along_m3"]
        self.assertLess(along["after"]["Tail"] + behind["after"], along["third"]["Tail"])

    def test_the_bones_are_covered_as_reported_for_all_three_skins(self):
        bones = self.parts["bones"]
        self.assertEqual(set(bones), set(SKINS))
        for label in SKINS:
            self.assertEqual(set(bones[label]), set(bones["second"]), label)
        # The same skins against the same hulls as the third refit read them, one copy of the animal on.
        for label, told in (("second", self.third["bones"]["before"]), ("third", self.third["bones"]["after"])):
            for region, found in bones[label].items():
                self.assertLess(abs(found["outside_share"] - told[region]["outside_share"]), 0.02, f"{label} {region}")
                self.assertLess(abs(found["farthest_outside_m"] - told[region]["farthest_outside_m"]), 1e-3, f"{label} {region}")
        # The head is left alone.
        self.assertEqual(bones["after"]["Head"], bones["second"]["Head"])


if __name__ == "__main__":
    unittest.main()
