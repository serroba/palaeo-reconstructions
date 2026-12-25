"""Seating the refitted adult's thighs on its hips: the arithmetic and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other and with the second and fourth refits', not that the
animal is right.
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
ALONG = ("Head", "Neck", "Torso", "Tail")
LIMBS = ("Shank", "MT", "Humeral", "Forearm")
FITTED = ("Thigh", *LIMBS, "Neck", "Tail", "Trunk")
SKINS = ("second", "fourth", "after")
COUNTS = ("largest_m", "over_5cm", "over_10cm")


def sheet(across, along):
    """A flat sheet of squares, each cut into two triangles: points in rows, one unit apart."""
    points = np.array([[x, y, 0.0] for y in range(along) for x in range(across)], dtype=float)
    faces = []
    for y in range(along - 1):
        for x in range(across - 1):
            a = y * across + x
            faces += [(a, a + 1, a + across + 1), (a, a + across + 1, a + across)]
    return points, np.array(faces, dtype=np.int64)


def loose(points, faces):
    """The same skin as triangles that share no point: every corner of every triangle is its own."""
    return points[faces].reshape(-1, 3), np.arange(3 * len(faces), dtype=np.int64).reshape(-1, 3)


def ring(points, edges, at):
    """The points an edge joins to one point."""
    return sorted({int(b if a == at else a) for a, b in edges if at in (a, b)})


@unittest.skipUnless(HAVE, NEEDS)
class WeldedTest(unittest.TestCase):
    def test_a_skin_in_one_piece_keeps_its_points_and_has_each_edge_once(self):
        points, faces = sheet(3, 3)
        place, edges = wrap.welded(points, faces)
        self.assertEqual(len(set(place.tolist())), 9)
        # Twelve sides of squares and one across each of the four squares.
        self.assertEqual(len(edges), 16)
        self.assertEqual(len({tuple(edge) for edge in edges.tolist()}), 16)
        self.assertTrue((edges[:, 0] < edges[:, 1]).all())

    def test_points_in_one_place_are_one_place(self):
        points, faces = sheet(3, 3)
        apart, corners = loose(points, faces)
        self.assertEqual(len(apart), 24)
        place, edges = wrap.welded(apart, corners)
        self.assertEqual(len(set(place.tolist())), 9)
        self.assertEqual(len(edges), 16)
        # Two corners are in one place just where they are at the same point.
        same = (place[:, None] == place[None, :]) == (np.abs(apart[:, None] - apart[None, :]).max(axis=2) == 0)
        self.assertTrue(same.all())

    def test_steps_are_given_in_the_order_of_its_edges(self):
        points, faces = sheet(4, 3)
        move = np.zeros_like(points)
        move[5] = [0.0, 0.0, 0.2]
        place, edges = wrap.welded(points, faces)
        found = wrap.steps(points, move, faces)
        self.assertEqual(len(found), len(edges))
        touching = (edges == place[5]).any(axis=1)
        np.testing.assert_allclose(found[touching], 0.2)
        np.testing.assert_allclose(found[~touching], 0.0)


@unittest.skipUnless(HAVE, NEEDS)
class BesideTest(unittest.TestCase):
    def test_all_of_a_point_goes_at_nothing_and_none_at_the_reach_and_beyond(self):
        found = wrap.beside(np.array([0.0, 0.6, 0.9, 50.0]), 0.6)
        np.testing.assert_allclose(found, [1.0, 0.0, 0.0, 0.0])

    def test_half_goes_half_way(self):
        self.assertAlmostEqual(float(wrap.beside(np.array([0.3]), 0.6)[0]), 0.5)

    def test_it_falls_all_the_way_and_changes_nowhere_suddenly(self):
        far = np.linspace(0.0, 1.0, 2001)
        found = wrap.beside(far, 0.8)
        self.assertTrue((np.diff(found) <= 0).all())
        # It eases in and out: flat at both ends and steepest in the middle, where it falls by 1.5 over one reach.
        slope = -np.diff(found) / np.diff(far)
        self.assertLess(slope[0], 0.01)
        self.assertLess(slope[int(0.8 * 2000) - 1], 0.01)
        self.assertAlmostEqual(float(slope.max()), 1.5 / 0.8, places=3)

    def test_what_goes_and_what_stays_make_the_whole(self):
        far = np.linspace(0.0, 1.0, 101)
        np.testing.assert_allclose(wrap.beside(far, 1.0) + wrap.beside(1.0 - far, 1.0), 1.0)

    def test_it_is_the_ease_of_the_hand_over_along_the_spine(self):
        along = np.linspace(-1.0, 1.0, 201)
        shares = wrap.handed_over(along, [0.0], 0.6)
        np.testing.assert_allclose(wrap.beside(along + 0.3, 0.6), shares[:, 0])

    def test_a_reach_of_no_length_is_refused(self):
        for reach in (0.0, -0.5):
            with self.assertRaises(ValueError):
                wrap.beside(np.array([0.1]), reach)


@unittest.skipUnless(HAVE, NEEDS)
class EvenedTest(unittest.TestCase):
    def setUp(self):
        self.points, self.faces = sheet(5, 5)
        self.free = np.ones(len(self.points), dtype=bool)
        self.move = np.zeros_like(self.points)
        self.move[12] = [0.0, 0.0, 1.0]

    def test_a_move_that_is_the_same_everywhere_stays_as_it_is(self):
        level = np.tile([0.2, -0.1, 0.3], (len(self.points), 1))
        np.testing.assert_allclose(wrap.evened(self.points, level, self.faces, self.free, 7), level, atol=1e-15)

    def test_no_passes_change_nothing(self):
        np.testing.assert_array_equal(wrap.evened(self.points, self.move, self.faces, self.free, 0), self.move)

    def test_one_pass_takes_a_point_part_of_the_way_to_the_mean_of_its_neighbours(self):
        _, edges = wrap.welded(self.points, self.faces)
        round_about = ring(self.points, edges, 12)
        self.assertEqual(len(round_about), 6)
        found = wrap.evened(self.points, self.move, self.faces, self.free, 1, by=0.5)
        # The middle point's neighbours have not moved, so it goes half way back. Each of them goes
        # half way to the mean of its own neighbours, of which the middle point is one.
        self.assertAlmostEqual(float(found[12, 2]), 0.5)
        for at in round_about:
            self.assertAlmostEqual(float(found[at, 2]), 0.5 / len(ring(self.points, edges, at)))
        untouched = [at for at in range(len(self.points)) if at != 12 and at not in round_about]
        np.testing.assert_allclose(found[untouched], 0.0)
        gentler = wrap.evened(self.points, self.move, self.faces, self.free, 1, by=0.25)
        self.assertAlmostEqual(float(gentler[12, 2]), 0.75)

    def test_more_passes_leave_smaller_steps(self):
        largest = [float(wrap.steps(self.points, wrap.evened(self.points, self.move, self.faces, self.free, passes), self.faces).max()) for passes in (0, 1, 3, 9)]
        self.assertEqual(largest, sorted(largest, reverse=True))
        self.assertLess(largest[-1], 0.1 * largest[0])

    def test_a_point_that_is_not_free_keeps_its_move_and_its_neighbours_are_evened_against_it(self):
        free = self.free.copy()
        free[12] = False
        found = wrap.evened(self.points, self.move, self.faces, free, 4)
        np.testing.assert_array_equal(found[12], self.move[12])
        _, edges = wrap.welded(self.points, self.faces)
        for at in ring(self.points, edges, 12):
            self.assertGreater(float(found[at, 2]), 0.0)
        # And where nothing is free, nothing changes.
        np.testing.assert_array_equal(wrap.evened(self.points, self.move, self.faces, ~self.free, 4), self.move)

    def test_it_is_the_skins_shape_that_does_not_matter(self):
        bent = self.points.copy()
        bent[:, 2] = 0.3 * np.sin(bent[:, 0]) + 0.1 * bent[:, 1] ** 2
        np.testing.assert_allclose(wrap.evened(bent, self.move, self.faces, self.free, 5), wrap.evened(self.points, self.move, self.faces, self.free, 5))

    def test_evening_a_sum_of_moves_is_the_sum_of_them_evened(self):
        other = np.zeros_like(self.points)
        other[3] = [0.5, 0.0, 0.0]
        apart = 0.3 * wrap.evened(self.points, self.move, self.faces, self.free, 5) + 0.8 * wrap.evened(self.points, other, self.faces, self.free, 5)
        np.testing.assert_allclose(wrap.evened(self.points, 0.3 * self.move + 0.8 * other, self.faces, self.free, 5), apart, atol=1e-15)

    def test_points_in_one_place_move_as_one(self):
        apart, corners = loose(self.points, self.faces)
        move = np.zeros_like(apart)
        move[(apart == self.points[12]).all(axis=1)] = [0.0, 0.0, 1.0]
        found = wrap.evened(apart, move, corners, np.ones(len(apart), dtype=bool), 3)
        joined = wrap.evened(self.points, self.move, self.faces, self.free, 3)
        for at, point in enumerate(self.points):
            np.testing.assert_allclose(found[(apart == point).all(axis=1)], np.tile(joined[at], (int((apart == point).all(axis=1).sum()), 1)), atol=1e-15)
        # A place is free only where every point in it is.
        partly = np.ones(len(apart), dtype=bool)
        partly[np.flatnonzero((apart == self.points[12]).all(axis=1))[0]] = False
        held = wrap.evened(apart, move, corners, partly, 3)
        np.testing.assert_array_equal(held[(apart == self.points[12]).all(axis=1)], move[(apart == self.points[12]).all(axis=1)])

    def test_passes_and_shares_that_mean_nothing_are_refused(self):
        for passes, by in ((-1, 0.5), (2, -0.1), (2, 1.5)):
            with self.assertRaises(ValueError):
                wrap.evened(self.points, self.move, self.faces, self.free, passes, by=by)


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    """What was saved beside the review page agrees with itself and with the refits before it."""

    @classmethod
    def setUpClass(cls):
        cls.seat = json.loads((REVIEWS / "refit-v5" / "refit.json").read_text(encoding="utf-8"))
        cls.fourth = json.loads((REVIEWS / "refit-v4" / "refit.json").read_text(encoding="utf-8"))
        cls.second = json.loads((REVIEWS / "refit-v2" / "refit.json").read_text(encoding="utf-8"))

    def test_built_on_the_fourth_refit_as_it_is_saved(self):
        source = self.seat["source"]
        self.assertEqual(source["built_on"], self.fourth["version"])
        for path, digest in ((source["numbers_of_that"], source["numbers_sha256"]), (source["estimates_from"], source["estimates_sha256"])):
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest, path)
        for name in ("model_sha256", "skeleton", "factors", "estimates_sha256"):
            self.assertEqual(source[name], self.fourth["source"][name], name)
        for name in ("metres_for_one_file_unit", "envelope_m3", "hips_m3", "cuts_m", "points_stood_on", "fitted_to", "planted_within_m"):
            self.assertEqual(self.seat[name], self.fourth[name], name)

    def test_only_the_skin_beside_a_thigh_and_the_evening_are_new(self):
        ours, theirs = self.seat["settings"], self.fourth["settings"]
        for name, value in theirs.items():
            self.assertEqual(ours[name], value, name)
        self.assertEqual(set(ours) - set(theirs), {"reach_m", "evened", "seam"})
        # The reach is the fourth refit's hand-over along the spine, used again.
        self.assertEqual(ours["reach_m"], theirs["ramp_m"])
        self.assertEqual(self.seat["beside_the_thighs"]["reach_m"], ours["reach_m"])
        evened = ours["evened"]
        self.assertEqual(evened["keys"], ["Thigh", *theirs["keys_along_the_spine"]])
        self.assertEqual((self.seat["evened"]["passes"], self.seat["evened"]["by"]), (evened["passes"], evened["by"]))
        self.assertGreater(evened["passes"], 0)
        self.assertGreater(evened["by"], 0.0)
        self.assertLessEqual(evened["by"], 1.0)
        # Both sides of the thigh, and one key for each stretch of the spine.
        self.assertEqual(self.seat["evened"]["keys"], 2 + len(theirs["keys_along_the_spine"]))
        self.assertTrue(set(ours["seam"]["lower_leg_bones"]).isdisjoint(ours["thigh_bones"]))

    def test_the_skins_it_is_set_beside_are_the_refits_before_it(self):
        skin, told = self.seat["skin_volume_m3"], self.fourth["skin_volume_m3"]
        self.assertLess(abs(skin["before"] / told["before"] - 1), 1e-4)
        self.assertLess(abs(skin["fourth"] / told["after"] - 1), 1e-4)
        self.assertEqual(skin["estimated"], told["estimated"])
        for region in ALONG:
            for label, theirs in (("second", "second"), ("fourth", "after"), ("on_the_bones", "on_the_bones")):
                # With every key at one the skin beside a thigh lies on the hips' solid, not on the envelope within it.
                near = 2e-2 if label == "on_the_bones" else 1e-4
                self.assertLess(abs(self.seat["along_m3"][label][region] / self.fourth["along_m3"][theirs][region] - 1), near, f"{label} {region}")
        thigh, theirs = self.seat["thigh_m3"]["between_its_joints"], self.fourth["thigh_m3"]["between_its_joints"]
        self.assertLess(abs(thigh["second"] / theirs["second"] - 1), 1e-4)
        self.assertLess(abs(thigh["fourth"] / theirs["after"] - 1), 1e-4)
        for name in COUNTS:
            self.assertLess(abs(self.seat["steps"]["fourth"][name] / self.fourth["steps"]["after"][name] - 1), 1e-4, name)
        self.assertEqual(self.seat["steps"]["edges"], self.fourth["steps"]["edges"])
        across, theirs = self.seat["across_the_hips_m"], self.fourth["across_the_hips_m"]
        for ours, name in ((across["thighs"]["second"], "second"), (across["thighs"]["fourth"], "after"), (across["envelope_between_them"], "envelope_between_them"), (across["thigh_bones"], "thigh_bones")):
            self.assertLess(abs(ours / theirs[name] - 1), 1e-4, name)
        self.assertEqual(self.seat["moved"]["triangles_turned_over"]["fourth"], self.fourth["moved"]["triangles_turned_over"]["after"])

    def test_it_is_fitted_to_the_second_refits_estimates_as_the_fourth_is(self):
        self.assertEqual(set(self.seat["for_each_estimate"]), set(self.second["estimated_m3"]))
        for group, fit in self.seat["for_each_estimate"].items():
            self.assertEqual(fit["estimated_m3"], self.fourth["for_each_estimate"][group]["estimated_m3"], group)
        own = self.seat["for_each_estimate"][self.seat["fitted_to"]]
        self.assertEqual(own["amount"], self.seat["amount"])
        self.assertEqual(self.seat["missed_by"], own["missed_by"])
        self.assertEqual(self.seat["thigh_m3"]["wanted"], self.fourth["thigh_m3"]["wanted"])
        self.assertEqual(self.seat["segments_m3"]["wanted"], self.fourth["segments_m3"]["wanted"])

    def test_every_amount_lies_between_nothing_and_the_end_of_its_move(self):
        for group, fit in self.seat["for_each_estimate"].items():
            self.assertEqual(tuple(fit["amount"]), FITTED, group)
            for name, amount in fit["amount"].items():
                self.assertGreaterEqual(amount, 0.0, f"{group} {name}")
                self.assertLessEqual(amount, 1.0, f"{group} {name}")

    def test_each_fitted_volume_is_what_was_wanted_where_its_amount_was_free(self):
        for group, fit in self.seat["for_each_estimate"].items():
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
                    self.assertGreaterEqual(holds, wanted * (1 - 1e-3), where)
        # At the set the study is left at, every amount was free.
        self.assertTrue(all(0.0 < amount < 1.0 for amount in self.seat["amount"].values()))

    def test_every_stretch_of_the_body_holds_what_the_fourth_refits_does(self):
        along, skin = self.seat["along_m3"], self.seat["skin_volume_m3"]
        for label, whole in zip(SKINS, (skin["before"], skin["fourth"], skin["after"]), strict=True):
            self.assertEqual(tuple(along[label]), ALONG, label)
            self.assertLess(abs(sum(along[label].values()) / whole - 1), 1e-4, label)
        # The neck's, the tail's and the whole body's are fitted to the same estimates, so the trunk's
        # stretch follows. The head is not fitted, and no key of either refit reaches it.
        for region in ALONG:
            self.assertLess(abs(along["after"][region] / along["fourth"][region] - 1), 1e-3, region)
        for region in ("Neck", "Tail"):
            self.assertLess(abs(along["after"][region] / along["estimated"][region] - 1), 1e-3, region)

    def test_a_thigh_holds_more_skin_and_so_comes_in_farther(self):
        ours, theirs = self.seat["thigh_m3"], self.fourth["thigh_m3"]
        self.assertEqual(ours["hull_outside_the_envelope"], theirs["hull_outside_the_envelope"])
        with_hip = ours["with_its_hip"]
        self.assertLess(abs(with_hip["after"] / ours["wanted"] - 1), 1e-3)
        # Its keys hold the skin beside it too, so there is more over the hips to count before anything moves.
        self.assertGreater(with_hip["before"], theirs["with_its_hip"]["before"])
        self.assertLess(abs(with_hip["on_the_bones"] / ours["hull_outside_the_envelope"] - 1), 1e-3)
        self.assertGreater(self.seat["amount"]["Thigh"], self.fourth["amount"]["Thigh"])
        # What that costs: between its two joints alone the thigh now holds less than its estimate.
        between = ours["between_its_joints"]
        self.assertLess(between["after"], between["fourth"])
        self.assertLess(between["after"], ours["wanted"])
        self.assertGreater(between["after"], 0.5 * ours["wanted"])

    def test_the_other_limb_segments_hold_their_estimates_as_before(self):
        segments = self.seat["segments_m3"]
        self.assertEqual(tuple(segments["wanted"]), LIMBS)
        for region in LIMBS:
            self.assertLess(abs(segments["before"][region] / self.fourth["segments_m3"]["before"][region] - 1), 1e-4, region)
            self.assertLess(abs(segments["after"][region] / segments["wanted"][region] - 1), 1e-3, region)
            self.assertGreaterEqual(segments["after"][region], segments["on_the_bones"][region] * (1 - 1e-4), region)
        # The arms are nowhere near a thigh: their keys and values are the fourth refit's.
        for region in ("Humeral", "Forearm"):
            self.assertLess(abs(self.seat["amount"][region] - self.fourth["amount"][region]), 1e-4, region)

    def test_the_thighs_are_seated_nearer_the_trunk_beside_them(self):
        across = self.seat["across_the_hips_m"]
        self.assertEqual(set(across), {"envelope_between_them", "thigh_bones", "thighs", "trunk_beside_them"})
        thighs, trunk = across["thighs"], across["trunk_beside_them"]
        self.assertEqual((tuple(thighs), tuple(trunk)), (SKINS, SKINS))
        proud = {label: (thighs[label] - trunk[label]) / 2 for label in SKINS}
        # The artist's thighs stood a little proud of the trunk. The fourth refit's stood far prouder, and these less than half as far.
        self.assertGreater(proud["second"], 0.0)
        self.assertGreater(proud["fourth"], 3 * proud["second"])
        self.assertLess(proud["after"], 0.5 * proud["fourth"])
        self.assertGreater(proud["after"], proud["second"])
        # The thighs came in and the trunk beside them was let out, and neither is wider than the artist's.
        self.assertLess(thighs["after"], thighs["fourth"])
        self.assertGreater(trunk["after"], trunk["fourth"])
        for label in ("fourth", "after"):
            self.assertLessEqual(thighs[label], thighs["second"] + 1e-3, label)
            self.assertLessEqual(trunk[label], trunk["second"] + 1e-3, label)
        # No corner of a thigh bone's hull is outside any of these skins, and the envelope is inside them all.
        for label in SKINS:
            self.assertGreater(thighs[label], across["thigh_bones"], label)
            self.assertGreater(trunk[label], across["envelope_between_them"], label)

    def test_the_move_no_longer_steps_across_the_seam_at_the_hips(self):
        seam, steps = self.seat["seam"], self.seat["steps"]
        self.assertEqual(set(seam), {"edges", "fourth", "after", "after_as_wrapped"})
        self.assertLess(seam["edges"], steps["edges"])
        for label in ("fourth", "after", "after_as_wrapped"):
            self.assertEqual(tuple(seam[label]), COUNTS, label)
            self.assertLessEqual(seam[label]["over_10cm"], seam[label]["over_5cm"])
            self.assertLessEqual(seam[label]["over_5cm"], seam["edges"])
            # The seam's edges are some of the skin's.
            for name in COUNTS:
                self.assertLessEqual(seam[label][name], steps[label][name], f"{label} {name}")
        self.assertGreater(seam["fourth"]["over_10cm"], 0)
        self.assertEqual(seam["after"]["over_10cm"], 0)
        self.assertLess(seam["after"]["largest_m"], 0.5 * seam["fourth"]["largest_m"])
        self.assertLess(seam["after"]["over_5cm"], 0.1 * seam["fourth"]["over_5cm"])

    def test_evening_the_keys_is_what_keeps_the_steps_few(self):
        steps = self.seat["steps"]
        for name in COUNTS:
            self.assertLess(steps["after"][name], steps["fourth"][name], name)
            self.assertLess(steps["after"][name], steps["after_as_wrapped"][name], name)
        # A thigh taken farther shows the jumps of its nearest point more: as Shrinkwrap left the keys,
        # the move would have had more sharp steps than the fourth refit's.
        self.assertGreater(steps["after_as_wrapped"]["over_10cm"], steps["fourth"]["over_10cm"])
        self.assertGreater(steps["after_as_wrapped"]["largest_m"], steps["fourth"]["largest_m"])

    def test_the_counts_of_what_was_shared_and_what_moved_are_possible(self):
        moved, beside, evened = self.seat["moved"], self.seat["beside_the_thighs"], self.seat["evened"]
        self.assertEqual(moved["points"], self.fourth["moved"]["points"])
        self.assertEqual(moved["triangles"], self.fourth["moved"]["triangles"])
        self.assertLess(0, beside["points"])
        self.assertLess(beside["points"], moved["points"])
        self.assertGreater(beside["share_of_the_spines_hold"], 0.0)
        self.assertLess(beside["share_of_the_spines_hold"], 0.5)
        # Evening reaches the thighs' own skin as well as the skin beside them.
        self.assertGreater(evened["points"], beside["points"])
        self.assertLess(evened["points"], moved["points"])
        self.assertLess(0, moved["points_moved_over_1cm"])
        self.assertLess(moved["points_moved_over_1cm"], moved["points"])
        # Folds are counted and kept few: no more than the fourth refit's, and under one triangle in a hundred.
        turned = moved["triangles_turned_over"]
        self.assertLessEqual(turned["after"], turned["fourth"])
        self.assertLess(turned["after"], moved["triangles"] / 100)

    def test_the_feet_meet_the_ground_as_the_fourth_refits_do(self):
        self.assertEqual(set(self.seat["ground"]), set(self.fourth["ground"]))
        for clip, found in self.seat["ground"].items():
            self.assertLess(found["lowest_points_apart_m"], 1e-3, clip)
            self.assertLess(found["planted_foot_left_hanging_m"], 1e-3, clip)
        limbs = self.seat["limb_skin"]
        for limb in ("legs", "arms"):
            for name in ("points", "ahead_of_the_trunks_stretch", "behind_it"):
                self.assertEqual(limbs[limb][name], self.fourth["limb_skin"][limb][name], f"{limb} {name}")
        behind = limbs["legs"]["behind_it_m3"]
        self.assertEqual(tuple(behind), SKINS)
        self.assertLess(abs(behind["fourth"] / self.fourth["limb_skin"]["legs"]["behind_it_m3"]["after"] - 1), 1e-4)

    def test_the_bones_are_covered_as_well_as_the_fourth_refit_covers_them(self):
        bones = self.seat["bones"]
        self.assertEqual(set(bones), set(SKINS))
        for label, told in (("second", self.fourth["bones"]["second"]), ("fourth", self.fourth["bones"]["after"])):
            self.assertEqual(set(bones[label]), set(told), label)
            for region, found in bones[label].items():
                self.assertLess(abs(found["outside_share"] - told[region]["outside_share"]), 0.02, f"{label} {region}")
                self.assertLess(abs(found["farthest_outside_m"] - told[region]["farthest_outside_m"]), 1e-3, f"{label} {region}")
        for region, found in bones["after"].items():
            # No region's bones show more than they did, to two corners in a hundred and a millimetre.
            self.assertLessEqual(found["outside_share"], bones["fourth"][region]["outside_share"] + 0.02, region)
            self.assertLessEqual(found["farthest_outside_m"], bones["fourth"][region]["farthest_outside_m"] + 1e-3, region)
        # A thigh's skin comes in farther and still covers its bone, and the head is left alone.
        self.assertEqual(bones["after"]["Thigh"]["outside_share"], 0.0)
        self.assertEqual(bones["after"]["Head"], bones["second"]["Head"])


if __name__ == "__main__":
    unittest.main()
