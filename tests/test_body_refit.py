"""Fitting a rigged model's widths to a skeleton and replanting its feet: the arithmetic and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other and with the first refit's, not that the animal is right.
"""

import importlib.util
import json
import math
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
    import refit_body_maths as body

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
SIDEWAYS, ALONG, UP = (
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
)


def box(low, high):
    """A closed box as corners and outward triangles."""
    points = np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])],
        dtype=float,
    )
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [corners for a, b, c, d in sides for corners in ((a, b, c), (a, c, d))]
    return points, np.array(faces, dtype=np.int64)


def tube(radius, length, round_=48):
    """The wall of a tube along Y with no ends, as outward triangles."""
    turns = np.linspace(0, 2 * math.pi, round_, endpoint=False)
    ring = np.column_stack([radius * np.cos(turns), np.zeros(round_), radius * np.sin(turns)])
    points = np.vstack([ring, ring + np.array([0.0, length, 0.0])])
    faces = []
    for own in range(round_):
        following = (own + 1) % round_
        faces += [(own, own + round_, following), (following, own + round_, following + round_)]
    return points, np.array(faces, dtype=np.int64)


@unittest.skipUnless(HAVE, NEEDS)
class WidthTest(unittest.TestCase):
    def test_a_shape_is_scaled_three_ways_at_right_angles(self):
        made = body.shaped(np.array(ALONG), np.array(SIDEWAYS), 2.0, 0.5, 3.0)
        np.testing.assert_allclose(np.abs(made), np.diag([0.5, 2.0, 3.0]), atol=1e-12)
        # A side that leans along the direction counts only by what is across it.
        leaning = body.shaped(np.array(ALONG), np.array([1.0, 5.0, 0.0]), 2.0, 0.5, 3.0)
        np.testing.assert_allclose(leaning, made, atol=1e-12)
        np.testing.assert_allclose(
            body.shaped(np.array([1.0, 2.0, 2.0]), np.array(UP), 0.7, 0.7, 0.7), 0.7 * np.eye(3), atol=1e-12
        )
        with self.assertRaises(ValueError):
            body.shaped(np.array(ALONG), np.array([0.0, 4.0, 0.0]), 2.0, 0.5)
        with self.assertRaises(ValueError):
            body.unit(np.zeros(3))

    def test_both_sides_take_the_factor_of_their_mean(self):
        # 0.5 and 0.3 file units at 10 m a unit are 5 m and 3 m. The skeleton has 6 m.
        factor = body.shared([0.5, 0.3], 6.0, 10.0)
        self.assertAlmostEqual(factor, 1.5)
        self.assertAlmostEqual((0.5 + 0.3) / 2 * factor * 10.0, 6.0)
        for wrong in (([], 6.0, 10.0), ([0.5, 0.0], 6.0, 10.0), ([0.5, 0.3], 0.0, 10.0)):
            with self.assertRaises(ValueError):
                body.shared(*wrong)

    def test_two_joints_are_brought_to_a_distance_sideways(self):
        apart = np.array([4.0, 0.0, 3.0])
        factor = body.spaced(3.5, apart)
        self.assertAlmostEqual(float(np.linalg.norm(apart * np.array([factor, 1.0, 1.0]))), 3.5)
        # Level joints simply come to the distance wanted.
        self.assertAlmostEqual(body.spaced(1.0, np.array([-4.0, 0.0, 0.0])), 0.25)
        # They cannot come closer than they are apart the other ways.
        with self.assertRaises(ValueError):
            body.spaced(2.9, apart)

    def test_a_hull_is_widened_to_hold_an_estimate_and_never_narrowed(self):
        self.assertAlmostEqual(body.widened(2.0, 8.0), 2.0)
        self.assertEqual(body.widened(2.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            body.widened(0.0, 1.0)

    def test_a_cut_across_a_surface_says_how_far_out_it_goes(self):
        points, faces = box((-1.0, 0.0, 0.0), (3.0, 4.0, 1.0))
        # The farther of the two sides, wherever the cut is taken.
        self.assertAlmostEqual(body.reach(points, faces, 1.0), 3.0)
        self.assertAlmostEqual(body.reach(points, faces, 3.9), 3.0)
        self.assertEqual(body.reach(points, faces, 9.0), 0.0)
        # A wedge reaches as far as it is wide where it is cut.
        wedge = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 0.0], [-2.0, 4.0, 0.0]])
        self.assertAlmostEqual(body.reach(wedge, np.array([[0, 1, 2]]), 1.0), 0.5)
        # Cut along another axis and measured on another.
        self.assertAlmostEqual(body.reach(points, faces, 0.5, along=2, across=1), 4.0)

    def test_triangles_between_two_joints_are_picked_out(self):
        points, faces = tube(1.0, 4.0)
        long = np.vstack([points, points + np.array([0.0, 4.0, 0.0])])
        both = np.vstack([faces, faces + len(points)])
        kept = body.between(long, both, np.zeros(3), np.array(ALONG), 4.0)
        np.testing.assert_array_equal(kept, np.arange(len(both)) < len(faces))
        self.assertFalse(body.between(long, both, np.array([0.0, 9.0, 0.0]), np.array(ALONG), 4.0).any())

    def test_a_tube_holds_what_lies_between_its_wall_and_its_line(self):
        points, faces = tube(0.5, 3.0, 720)
        held = body.under(points, faces, np.zeros(3), np.array(ALONG))
        self.assertAlmostEqual(held, math.pi * 0.5**2 * 3.0, places=4)
        # Half the wall holds half.
        half = faces[points[faces].mean(axis=1)[:, 0] > 0]
        self.assertAlmostEqual(body.under(points, half, np.zeros(3), np.array(ALONG)), held / 2, places=4)
        # Off its line the whole tube holds the same, and nothing holds nothing.
        self.assertAlmostEqual(body.under(points, faces, np.array([0.2, 7.0, -0.1]), np.array(ALONG)), held, places=4)
        self.assertEqual(body.under(points, faces[:0], np.zeros(3), np.array(ALONG)), 0.0)

    def test_a_tube_made_thicker_holds_more_by_the_square(self):
        points, faces = tube(0.5, 3.0, 720)
        found = body.under(points, faces, np.zeros(3), np.array(ALONG))
        factor = body.girth(found, 4 * found)
        self.assertAlmostEqual(factor, 2.0)
        wider = points * np.array([factor, 1.0, factor])
        self.assertAlmostEqual(body.under(wider, faces, np.zeros(3), np.array(ALONG)), 4 * found, places=4)
        with self.assertRaises(ValueError):
            body.girth(0.0, 1.0)

    def test_bones_are_covered_worse_when_they_stand_farther_out_or_more_of_them_do(self):
        before = [(0.010, 0.04), (0.0, 0.0)]
        self.assertAlmostEqual(body.worse(before, before, 0.005, 0.02), 0.0)
        # Better on one side does not show while the other is the same, and does once both are.
        self.assertAlmostEqual(body.worse([(0.002, 0.01), (0.0, 0.0)], before, 0.005, 0.02), 0.0)
        self.assertAlmostEqual(body.worse([(0.005, 0.02)], [(0.010, 0.04)], 0.005, 0.02), -1.0)
        # Five millimetres farther on one side is all that is let pass.
        self.assertAlmostEqual(body.worse([(0.015, 0.04), (0.0, 0.0)], before, 0.005, 0.02), 1.0)
        # More of the bones outside counts, though none stands farther out.
        self.assertAlmostEqual(body.worse([(0.010, 0.04), (0.0, 0.05)], before, 0.005, 0.02), 2.5)
        # The worse side decides.
        self.assertAlmostEqual(body.worse([(0.030, 0.04), (0.001, 0.0)], before, 0.005, 0.02), 4.0)
        with self.assertRaises(ValueError):
            body.worse(before, before, 0.0, 0.02)
        with self.assertRaises(ValueError):
            body.worse([(0.0, 0.0)], before, 0.005, 0.02)

    def test_a_tube_is_not_thinned_past_what_covers_its_bones(self):
        # A bone 0.6 across in skin 1.0 across stands out once the skin is thinner than 0.6.
        def uncovered(girth):
            return max(0.0, 0.3 - 0.5 * girth)

        self.assertAlmostEqual(body.thinnest(uncovered, 0.2, 1.0, 0.0), 0.6, places=3)
        # An allowance lets it go a little thinner.
        self.assertAlmostEqual(body.thinnest(uncovered, 0.2, 1.0, 0.05), 0.5, places=3)
        # Thick enough already, and never thick enough.
        self.assertEqual(body.thinnest(uncovered, 0.7, 1.0, 0.0), 0.7)
        self.assertEqual(body.thinnest(uncovered, 0.2, 0.5, 0.0), 0.5)
        self.assertEqual(body.thinnest(uncovered, 1.2, 1.0, 0.0), 1.2)

    def test_several_measures_are_fitted_together(self):
        # A width, and the volume of a tube that the width also swells a little.
        def measure(factors):
            return {"wide": 3.0 * factors["wide"], "holds": 2.0 * factors["holds"] ** 2 * (1 + 0.1 * factors["wide"])}

        factors, found = body.fitted(measure, {"wide": 1.5, "holds": 4.2}, {"wide": 1.0, "holds": 2.0}, 30)
        self.assertAlmostEqual(factors["wide"], 0.5)
        self.assertAlmostEqual(found["wide"], 1.5, places=3)
        self.assertAlmostEqual(found["holds"], 4.2, places=3)
        self.assertAlmostEqual(factors["holds"], math.sqrt(2.0), places=3)
        with self.assertRaisesRegex(ValueError, "holds"):
            body.fitted(lambda _: {"wide": 3.0, "holds": 0.0}, {"wide": 1.5, "holds": 4.2}, {"wide": 1.0, "holds": 2.0})


@unittest.skipUnless(HAVE, NEEDS)
class LegTest(unittest.TestCase):
    def test_the_smallest_turn_carries_one_direction_onto_another(self):
        turn = body.swing(np.array([0.0, 0.0, -2.0]), np.array([0.0, 3.0, 0.0]))
        np.testing.assert_allclose(turn @ np.array([0.0, 0.0, -1.0]), ALONG, atol=1e-12)
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(turn)), 1.0)
        # What lies along the axis of the turn stays.
        np.testing.assert_allclose(turn @ np.array(SIDEWAYS), SIDEWAYS, atol=1e-12)
        np.testing.assert_allclose(body.swing(np.array(UP), np.array(UP)), np.eye(3))
        back = body.swing(np.array(UP), -np.array(UP))
        np.testing.assert_allclose(back @ np.array(UP), -np.array(UP), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(back)), 1.0)

    def test_a_leg_is_as_straight_as_its_hip_is_far_from_its_ankle(self):
        self.assertAlmostEqual(body.straightness(np.zeros(3), np.array([0.0, 0.0, -1.8]), 1.0, 1.0), 0.9)
        with self.assertRaises(ValueError):
            body.straightness(np.zeros(3), np.array(UP), 0.0, 1.0)

    def test_a_knee_is_found_between_a_hip_and_an_ankle(self):
        hip, ankle = np.zeros(3), np.array([0.0, 0.0, -8.0])
        knee = body.bent(hip, ankle, 5.0, 5.0, np.array([0.0, -1.0, 0.5]))
        np.testing.assert_allclose(knee, [0.0, -3.0, -4.0], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(knee - hip)), 5.0)
        self.assertAlmostEqual(float(np.linalg.norm(ankle - knee)), 5.0)
        # Unequal segments keep their own lengths.
        knee = body.bent(hip, ankle, 6.0, 4.0, np.array(ALONG))
        self.assertAlmostEqual(float(np.linalg.norm(knee - hip)), 6.0)
        self.assertAlmostEqual(float(np.linalg.norm(ankle - knee)), 4.0)
        self.assertGreater(knee[1], 0)

    def test_a_leg_too_short_is_drawn_straight_towards_its_ankle(self):
        knee = body.bent(np.zeros(3), np.array([0.0, 0.0, -20.0]), 5.0, 4.0, np.array(ALONG))
        np.testing.assert_allclose(knee, [0.0, 0.0, -5.0], atol=1e-9)
        with self.assertRaises(ValueError):
            body.bent(np.zeros(3), np.zeros(3), 5.0, 4.0, np.array(ALONG))
        # A knee has to be told which way to bend.
        with self.assertRaises(ValueError):
            body.bent(np.zeros(3), np.array([0.0, 0.0, -8.0]), 5.0, 5.0, np.array(UP))

    def test_the_hips_are_set_where_each_leg_is_as_straight_as_it_was(self):
        hips = np.array([[0.5, 0.0, 9.0], [-0.5, 0.0, 9.0]])
        ankles = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])
        # Both legs 12 long and wanted 0.8 straight: the hips belong 9.6 up.
        rise = body.level(hips, ankles, [12.0, 12.0], [0.8, 0.8], np.array(UP), 2.0)
        self.assertAlmostEqual(rise, 0.6, places=4)
        # Legs that want different heights meet in the middle.
        rise = body.level(hips, ankles, [12.0, 12.0], [0.8, 0.7], np.array(UP), 2.0)
        self.assertAlmostEqual(rise, 0.0, places=4)

    def test_the_hips_come_down_before_a_leg_is_drawn_too_straight(self):
        hips = np.array([[0.0, 0.0, 9.0], [0.0, 3.0, 9.0]])
        ankles = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
        # One leg is only 10 long and the other wants to be nearly straight at 20.
        rise = body.level(hips, ankles, [10.0, 20.0], [0.9, 0.9], np.array(UP), 5.0)
        self.assertLessEqual((9.0 + rise) / 10.0, body.STRAIGHTEST + 1e-9)
        self.assertGreater((9.0 + rise) / 10.0, body.STRAIGHTEST - 0.01)


class SavedNumbersTest(unittest.TestCase):
    """What was saved beside the review page agrees with itself and with the first refit."""

    @classmethod
    def setUpClass(cls):
        cls.body = json.loads((REVIEWS / "refit-v2" / "refit.json").read_text(encoding="utf-8"))
        cls.first = json.loads((REVIEWS / "refit-v1" / "refit.json").read_text(encoding="utf-8"))
        cls.skeleton = json.loads((REVIEWS / "refit-v1" / "skeleton.json").read_text(encoding="utf-8"))

    def test_the_same_model_and_skeleton_as_the_first_refit(self):
        self.assertEqual(self.body["source"]["model_sha256"], self.first["source"]["model_sha256"])
        self.assertEqual(self.body["source"]["skeleton"], self.skeleton["source"])
        self.assertEqual(self.body["skeleton_m"], self.skeleton["lengths"])
        self.assertEqual(self.body["skeleton_widths_m"], self.skeleton["widths"])
        self.assertEqual(self.body["metres_for_one_file_unit"], self.first["metres_for_one_file_unit"])

    def test_the_two_controls_are_the_first_refits_animals(self):
        for here, there in (("original", "original_m"), ("lengths", "refit_m")):
            for name, value in self.first[there].items():
                if name in self.body["measured_m"][here]:
                    self.assertAlmostEqual(self.body["measured_m"][here][name], value, places=3, msg=name)
        for clip, found in self.first["ground"].items():
            self.assertAlmostEqual(
                self.body["ground"]["lengths"][clip]["planted_foot_left_hanging_m"],
                found["planted_foot_left_hanging_m"],
                places=4,
            )

    def test_the_hips_and_shoulders_are_the_skeletons_distance_apart(self):
        for name, joints in (("hip_apart", "hips"), ("shoulder_apart", "shoulders")):
            found = self.body["measured_m"]["body"][name]
            self.assertLess(abs(found / self.skeleton["widths"][name] - 1), 0.002, name)
            self.assertLess(self.body["closer"][joints], 1.0)

    def test_each_part_is_the_skeletons_length_on_the_two_sides_together(self):
        wanted, found = self.skeleton["lengths"], self.body["measured_m"]["body"]
        sided = sorted({name.partition(".")[0] for name in found if "." in name})
        self.assertEqual(len(sided), 7)
        for part in sided:
            mean = (found[f"{part}.L"] + found[f"{part}.R"]) / 2
            self.assertLess(abs(mean / wanted[part] - 1), 0.005, part)
            # One factor for both sides.
            self.assertEqual(self.body["length_factor"][f"{part}.L"], self.body["length_factor"][f"{part}.R"])
        for part in ("neck", "tail", "trunk"):
            self.assertLess(abs(found[part] / wanted[part] - 1), 0.005, part)

    def test_one_factor_for_both_sides_leaves_the_skin_nearly_as_even_as_the_artists(self):
        sides = self.body["skin_left_over_right"]
        for part in ("foot", "hand"):
            artists = abs(math.log(sides["original"][part]))
            self.assertLess(abs(math.log(sides["body"][part])), artists + 0.03, part)
            # A factor for each side did not.
            self.assertGreater(abs(math.log(sides["lengths"][part])), artists + 0.05, part)

    def test_the_trunk_is_narrowed_and_still_holds_the_solid_round_its_bones(self):
        trunk = self.body["trunk"]
        wider = trunk["solid_wider"][self.body["fitted_to"]]
        self.assertGreaterEqual(wider, 1.0)
        rooms = []
        for bones, solid, outline in zip(
            trunk["bones_half_width_m"], trunk["solid_half_width_m"], trunk["outline_half_width_m"]["body"], strict=True
        ):
            self.assertLess(abs(solid / bones / wider - 1), 0.001)
            rooms.append(outline / solid)
        self.assertEqual(len(trunk["at"]), len(rooms))
        alone = trunk["narrowed_by_its_outline_alone"]
        self.assertLess(alone, 1.0)
        if "trunk" in self.body["held_by_the_bones"]:
            # The bones held it wider than its outline asked, so the solid has room to spare.
            self.assertEqual(trunk["narrowed"], self.body["held_by_the_bones"]["trunk"])
            self.assertGreater(trunk["narrowed"], alone)
            self.assertLessEqual(trunk["narrowed"], 1.0)
            self.assertLess(abs(min(rooms) / (trunk["narrowed"] / alone) - 1), 0.02)
        else:
            self.assertLess(abs(trunk["narrowed"] / alone - 1), 0.001)
            self.assertLess(abs(min(rooms) - 1), 0.003)
        # Only the width was changed.
        measured = self.body["measured_m"]
        self.assertAlmostEqual(measured["body"]["trunk_depth"], measured["lengths"]["trunk_depth"], places=3)
        self.assertLess(measured["body"]["trunk_width"], measured["lengths"]["trunk_width"])

    def test_each_segment_holds_its_estimate_unless_its_bones_hold_it_thicker(self):
        wanted, holds = self.body["segments_wanted_m3"], self.body["segments_m3"]["body"]
        estimated = self.body["estimated_m3"][self.body["fitted_to"]]["regions"]
        hulls, kept = self.body["segments_m3"]["hull"], self.body["held_by_the_bones"]
        self.assertLessEqual(set(kept), {"trunk", *self.body["girth"]})
        for name, girth in self.body["girth"].items():
            by_volume = self.body["girth_by_volume"][name]
            self.assertLess(abs(wanted[name] / estimated[name] - 1), 0.001, name)
            self.assertGreaterEqual(wanted[name], hulls[name] * 0.999, name)
            if name in kept:
                self.assertEqual(girth, kept[name], name)
                self.assertGreater(girth, by_volume, name)
                # Never thicker than it was before anything was narrowed.
                self.assertLessEqual(girth, max(1.0, by_volume) * 1.0001, name)
                self.assertGreater(holds[name], wanted[name], name)
            else:
                self.assertLess(abs(holds[name] / wanted[name] - 1), 0.006, name)

    def test_the_whole_body_is_each_set_of_factors_region_by_region(self):
        paired = ("Humeral", "Forearm", "Hand", "Thigh", "Shank", "MT", "Pes")
        for group, found in self.body["estimated_m3"].items():
            total = sum((2 if name in paired else 1) * volume for name, volume in found["regions"].items())
            self.assertLess(abs(total / found["body"] - 1), 0.001, group)
        volumes = self.body["skin_volume_m3"]
        self.assertLess(volumes["body"], volumes["lengths"])
        self.assertLess(volumes["lengths"], volumes["original"])

    def test_every_planted_foot_is_on_the_ground_in_every_clip(self):
        self.assertEqual(set(self.body["ground"]["body"]), set(self.first["ground"]))
        for clip, found in self.body["ground"]["body"].items():
            self.assertLess(found["planted_foot_left_hanging_m"], 0.001, clip)
            self.assertLess(found["lowest_points_apart_m"], 0.001, clip)
            self.assertGreater(self.body["ground"]["lengths"][clip]["planted_foot_left_hanging_m"], 0.04, clip)
            legs = self.body["legs"][clip]
            self.assertLessEqual(legs["straightest_leg"], 0.9951, clip)
            self.assertLess(legs["feet_lowest_points_from_the_originals_m"], 0.001, clip)
            self.assertLessEqual(legs["pelvis_raised_m"]["least"], legs["pelvis_raised_m"]["most"], clip)

    def test_narrowing_left_no_bones_covered_much_worse(self):
        allowed = self.body["thinning_may_leave_the_bones"]
        covered = self.body["bones_of_fitted_segments"]
        self.assertEqual(set(covered), {"Torso", *self.body["girth"]})
        for name, found in covered.items():
            before, after, asked = found["before_narrowing"], found["as_fitted"], found["narrowed_as_asked"]
            self.assertEqual(set(before), {"middle"} if name == "Torso" else {"L", "R"}, name)
            self.assertEqual(set(after), set(before), name)
            self.assertEqual(set(asked), set(before), name)
            for side, was in before.items():
                # The factors were found one at a time, so together they get a fifth more.
                self.assertLessEqual(
                    after[side]["farthest_outside_m"],
                    was["farthest_outside_m"] + 1.2 * allowed["farther_outside_by_m"] + 1e-6,
                    f"{name} {side}",
                )
                self.assertLessEqual(
                    after[side]["outside_share"],
                    was["outside_share"] + 1.2 * allowed["more_of_them_outside_by"] + 1e-6,
                    f"{name} {side}",
                )
            # What was fitted is what was set on the rig and drawn.
            drawn = max(
                hull["farthest_outside_m"]
                for key, hull in self.body["bones"]["body"]["by_hull"].items()
                if key.split()[0] == name
            )
            fitted = max(side["farthest_outside_m"] for side in after.values())
            self.assertAlmostEqual(drawn, fitted, places=3, msg=name)

    def test_whatever_was_held_back_would_have_left_bones_covered_worse(self):
        allowed = self.body["thinning_may_leave_the_bones"]
        covered = self.body["bones_of_fitted_segments"]
        worse = 0.0
        for found in covered.values():
            for side, was in found["before_narrowing"].items():
                asked = found["narrowed_as_asked"][side]
                worse = max(
                    worse,
                    (asked["farthest_outside_m"] - was["farthest_outside_m"]) / allowed["farther_outside_by_m"],
                    (asked["outside_share"] - was["outside_share"]) / allowed["more_of_them_outside_by"],
                )
        self.assertEqual(bool(self.body["held_by_the_bones"]), worse > 1.0)


if __name__ == "__main__":
    unittest.main()
