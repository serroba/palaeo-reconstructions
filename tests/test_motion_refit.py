"""The refitted adult in motion: the arithmetic, the chart and the saved numbers.

Every shape in the arithmetic tests is made up. The last tests read the
numbers saved beside the review page. They check that those numbers agree
with each other, with the chart drawn from them and with the fifth
refit's, not that the animal is right.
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
    import refit_motion_chart as chart
    import refit_motion_maths as motion
    import refit_wrap_maths as wrap

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
TABLE = {"neck": ("DEF-neck",), "trunk": ("DEF-spine", "DEF-scapula"), "thigh": ("DEF-thigh", "DEF-hip_helper"), "forearm": ("DEF-forearm",)}
PAIRED = ("thigh", "forearm")
ANIMALS = ("original", "body", "parts", "seat")
REFITS = ("body", "parts", "seat")
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}


def box(at=(0.0, 0.0, 0.0), size=1.0, inward=False):
    """A box of twelve triangles with one corner at a place, wound to face outward or inward."""
    points = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float) * size + at
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = np.array([cut for a, b, c, d in sides for cut in ((a, b, c), (a, c, d))], dtype=np.int64)
    return points, (faces[:, ::-1] if inward else faces)


def both(*shapes):
    """Several shapes as one skin."""
    points, faces, count = [], [], 0
    for mine, cut in shapes:
        points.append(mine)
        faces.append(cut + count)
        count += len(mine)
    return np.vstack(points), np.vstack(faces)


def turned(points):
    """Points turned about two axes by angles that line nothing up."""
    a, b = 0.37, 0.81
    about_z = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    return points @ (about_x @ about_z).T


@unittest.skipUnless(HAVE, NEEDS)
class RegionOfTest(unittest.TestCase):
    def test_a_bone_is_named_for_the_part_its_name_starts_as(self):
        self.assertEqual(motion.region_of("DEF-neck.002", TABLE, PAIRED), "neck")
        self.assertEqual(motion.region_of("DEF-hip_helper.R", TABLE, PAIRED), "thigh R")

    def test_a_part_that_comes_in_a_pair_carries_its_side(self):
        self.assertEqual(motion.region_of("DEF-thigh.L", TABLE, PAIRED), "thigh L")
        self.assertEqual(motion.region_of("DEF-forearm.R", TABLE, PAIRED), "forearm R")

    def test_a_part_of_the_middle_has_no_side_though_its_bone_has(self):
        self.assertEqual(motion.region_of("DEF-scapula.L", TABLE, PAIRED), "trunk")

    def test_a_number_at_the_end_of_a_name_is_no_side(self):
        self.assertEqual(motion.region_of("DEF-thigh.001", TABLE, PAIRED), "thigh")

    def test_a_bone_the_table_does_not_know_is_other(self):
        self.assertEqual(motion.region_of("MCH-eye.L", TABLE, PAIRED), "other")


@unittest.skipUnless(HAVE, NEEDS)
class OwnersTest(unittest.TestCase):
    def test_a_triangle_goes_to_the_part_that_holds_its_corners_most(self):
        shares = np.array([[1.0, 0.0], [1.0, 0.0], [0.4, 0.6], [0.0, 1.0], [0.0, 1.0]])
        faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64)
        names, owner = motion.owners(shares, faces, ["neck", "trunk"])
        self.assertEqual(names, ["neck", "trunk"])
        self.assertEqual([names[at] for at in owner], ["neck", "trunk"])

    def test_the_bones_of_one_part_hold_together(self):
        # No bone of the trunk holds as much as the neck's one, but the two of them hold more.
        shares = np.tile([0.4, 0.3, 0.3], (3, 1))
        names, owner = motion.owners(shares, np.array([[0, 1, 2]], dtype=np.int64), ["neck", "trunk", "trunk"])
        self.assertEqual(names[int(owner[0])], "trunk")

    def test_every_bone_must_have_a_part(self):
        with self.assertRaises(ValueError):
            motion.owners(np.ones((3, 2)), np.array([[0, 1, 2]], dtype=np.int64), ["neck"])


@unittest.skipUnless(HAVE, NEEDS)
class PairsTest(unittest.TestCase):
    def test_each_pair_is_kept_once_with_its_lower_triangle_first(self):
        found = motion.ordered([(5, 2), (2, 5), (1, 9), (9, 1), (3, 3), (0, 4)])
        self.assertEqual(found.tolist(), [[0, 4], [1, 9], [2, 5]])

    def test_no_pairs_are_no_pairs(self):
        self.assertEqual(motion.ordered([]).shape, (0, 2))
        self.assertEqual(motion.touched(motion.ordered([])), 0)

    def test_a_triangle_in_two_pairs_is_touched_once(self):
        self.assertEqual(motion.touched(motion.ordered([(0, 1), (0, 2), (5, 6)])), 5)

    def test_a_pair_another_skin_has_is_not_fresh(self):
        mine, theirs = motion.ordered([(0, 1), (2, 3), (4, 5)]), motion.ordered([(3, 2), (7, 8)])
        self.assertEqual(motion.fresh(mine, theirs), 2)
        self.assertEqual(motion.fresh(mine, mine), 0)
        self.assertEqual(motion.fresh(mine, motion.ordered([])), 3)


@unittest.skipUnless(HAVE, NEEDS)
class KindsTest(unittest.TestCase):
    NAMES = ("forearm L", "neck", "thigh L", "thigh R", "trunk")

    def kinds(self, owner, pairs):
        return motion.kinds(motion.ordered(pairs), np.array(owner, dtype=np.int64), self.NAMES)

    def test_a_pair_within_one_part_has_that_parts_name(self):
        self.assertEqual(self.kinds([4, 4], [(0, 1)]), {"trunk": 1})

    def test_a_pair_between_two_parts_has_both_names_in_order(self):
        self.assertEqual(self.kinds([4, 1], [(0, 1)]), {"neck × trunk": 1})
        self.assertEqual(self.kinds([1, 4], [(0, 1)]), {"neck × trunk": 1})

    def test_a_left_limb_and_a_right_are_one_kind(self):
        self.assertEqual(self.kinds([2, 4, 3, 4], [(0, 1), (2, 3)]), {"thigh × trunk": 2})
        self.assertEqual(self.kinds([2, 2, 3, 3], [(0, 1), (2, 3)]), {"thigh": 2})

    def test_a_limb_through_its_fellow_is_told_from_a_limb_through_itself(self):
        self.assertEqual(self.kinds([2, 3, 2, 2], [(0, 1), (2, 3)]), {"thigh": 1, "thigh · left with right": 1})
        self.assertEqual(self.kinds([0, 3], [(0, 1)]), {"forearm × thigh · left with right": 1})
        self.assertEqual(self.kinds([0, 2], [(0, 1)]), {"forearm × thigh": 1})

    def test_the_most_come_first_and_names_settle_a_tie(self):
        found = self.kinds([4, 4, 1, 1, 2, 2, 4, 1], [(0, 1), (2, 3), (4, 5), (6, 7), (0, 7), (1, 7)])
        self.assertEqual(list(found.items()), [("neck × trunk", 3), ("neck", 1), ("thigh", 1), ("trunk", 1)])


@unittest.skipUnless(HAVE, NEEDS)
class OverTest(unittest.TestCase):
    def test_a_clip_is_summed_up_by_its_least_most_and_mean(self):
        found = motion.over([3.0, 9.0, 6.0])
        self.assertEqual(found, {"least": 3.0, "most": 9.0, "mean": 6.0, "at_most": 1})

    def test_the_frame_of_the_most_is_the_first_such(self):
        self.assertEqual(motion.over([1, 7, 7, 2])["at_most"], 1)

    def test_a_clip_with_no_frame_is_refused(self):
        with self.assertRaises(ValueError):
            motion.over([])


@unittest.skipUnless(HAVE, NEEDS)
class OpenedTest(unittest.TestCase):
    def test_points_that_stay_together_have_not_opened(self):
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        self.assertEqual(motion.opened(points, np.array([0, 0, 1], dtype=np.int64)), 0.0)

    def test_two_points_pulled_apart_are_each_half_that_from_their_middle(self):
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [1.0, 2.0, 3.0]])
        self.assertAlmostEqual(motion.opened(points, np.array([0, 0, 1], dtype=np.int64)), 0.25)


@unittest.skipUnless(HAVE, NEEDS)
class LayeredTest(unittest.TestCase):
    STEP = 0.05

    def test_a_box_is_covered_once_whichever_way_the_lines_run(self):
        for along in range(3):
            found = motion.layered(*box(), self.STEP, along)
            self.assertAlmostEqual(found["covered"], 1.0)
            self.assertAlmostEqual(found["whole"], 1.0)
            self.assertEqual((found["again"], found["inside_out"], found["open"]), (0.0, 0.0, 0))
            self.assertEqual(found["lines"], 400)

    def test_it_does_not_matter_which_way_the_faces_are_wound(self):
        self.assertEqual(motion.layered(*box(inward=True), self.STEP), motion.layered(*box(), self.STEP))

    def test_two_boxes_half_way_into_each_other_hold_what_they_share_twice(self):
        for along in range(3):
            found = motion.layered(*both(box(), box((0.5, 0.5, 0.5))), self.STEP, along)
            self.assertAlmostEqual(found["again"], 0.125)
            self.assertAlmostEqual(found["covered"], 1.875)
            self.assertAlmostEqual(found["whole"], 2.0)

    def test_a_box_inside_another_is_held_twice_whole(self):
        found = motion.layered(*both(box(size=2.0), box((0.5, 0.5, 0.5))), self.STEP)
        self.assertAlmostEqual(found["again"], 1.0)
        self.assertAlmostEqual(found["covered"], 8.0)

    def test_three_boxes_one_inside_the_next_count_the_innermost_twice_over(self):
        found = motion.layered(*both(box(size=3.0), box((0.5, 0.5, 0.5), 2.0), box((1.0, 1.0, 1.0))), self.STEP)
        self.assertAlmostEqual(found["covered"], 27.0)
        self.assertAlmostEqual(found["again"], 8.0 + 1.0)

    def test_a_hollow_is_not_covered(self):
        found = motion.layered(*both(box(size=2.0), box((0.5, 0.5, 0.5), inward=True)), self.STEP)
        self.assertAlmostEqual(found["covered"], 7.0)
        self.assertEqual((found["again"], found["inside_out"]), (0.0, 0.0))

    def test_a_shape_turned_inside_out_beside_a_larger_one_is_told(self):
        found = motion.layered(*both(box(size=2.0), box((5.0, 0.0, 0.0), inward=True)), self.STEP)
        self.assertAlmostEqual(found["inside_out"], 1.0)
        self.assertAlmostEqual(found["covered"], 8.0)
        self.assertAlmostEqual(found["whole"], 7.0)

    def test_the_whole_is_what_is_covered_and_covered_again_less_what_is_inside_out(self):
        skin = both(box(size=2.0), box((1.5, 0.5, 0.5)), box((0.5, 0.5, 0.5), 0.5, inward=True), box((4.0, 0.0, 0.0), inward=True))
        found = motion.layered(*skin, self.STEP)
        self.assertAlmostEqual(found["whole"], found["covered"] + found["again"] - found["inside_out"])
        self.assertGreater(min(found["covered"], found["again"], found["inside_out"]), 0.1)

    def test_the_whole_is_what_the_sum_says_a_closed_skin_holds(self):
        # Turned so that no face lies along the lines or square to them.
        points, faces = both(box(), box((0.4, 0.3, 0.2), 1.5))
        points = turned(points)
        for along in range(3):
            found = motion.layered(points, faces, 0.01, along)
            self.assertAlmostEqual(found["whole"] / wrap.enclosed(points, faces), 1.0, places=3)
            self.assertEqual(found["open"], 0)

    def test_turning_a_skin_does_not_change_what_it_holds_twice(self):
        points, faces = both(box(), box((0.5, 0.5, 0.5)))
        found = motion.layered(turned(points), faces, 0.01)
        self.assertAlmostEqual(found["again"], 0.125, places=3)
        self.assertAlmostEqual(found["covered"], 1.875, places=2)

    def test_lines_through_a_hole_in_a_skin_are_counted_and_left_out(self):
        points, faces = box()
        # Without the two triangles of the side the lines leave by.
        found = motion.layered(points, faces[np.arange(len(faces)) // 2 != 1], self.STEP)
        self.assertEqual((found["lines"], found["open"]), (400, 400))
        self.assertEqual((found["covered"], found["whole"]), (0.0, 0.0))

    def test_a_skin_edge_on_to_the_lines_meets_none(self):
        flat = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        found = motion.layered(flat, np.array([[0, 1, 2]], dtype=np.int64), self.STEP, along=1)
        self.assertEqual((found["lines"], found["whole"]), (0, 0.0))

    def test_finer_lines_come_nearer_the_sum(self):
        points, faces = both(box(), box((0.4, 0.3, 0.2), 1.5))
        points, whole = turned(points), wrap.enclosed(turned(points), faces)
        coarse, fine = (abs(motion.layered(points, faces, step)["whole"] - whole) for step in (0.2, 0.01))
        self.assertLess(fine, coarse)

    def test_lines_no_way_apart_are_refused(self):
        with self.assertRaises(ValueError):
            motion.layered(*box(), 0.0)


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    def numbers(self):
        frames = {}
        for name, count in CLIPS.items():
            steps = list(range(count))
            frames[name] = {"frames": steps}
            for key, pairs, litres in (("original", 80, 0.2), ("body", 400, 18.0), ("parts", 290, 3.0), ("seat", 300, 4.0)):
                frames[name][key] = {"pairs": [pairs + step % 7 for step in steps], "twice_m3": [(litres + step % 3) / 1000 for step in steps]}
        return {"by_frame": frames}

    def test_a_scale_runs_in_round_numbers_from_nothing_to_past_the_most(self):
        self.assertEqual(chart.marks(563), [0.0, 200.0, 400.0, 600.0])
        self.assertEqual(chart.marks(18.2), [0.0, 5.0, 10.0, 15.0, 20.0])
        self.assertEqual(chart.marks(100), [0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
        self.assertEqual(chart.marks(0.9), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(chart.marks(0), [0.0, 1.0])
        for most in (0.013, 3.0, 47.0, 999.0, 1000.0, 12345.0):
            scale = chart.marks(most)
            self.assertGreaterEqual(scale[-1], most)
            self.assertLess(scale[-2], most)
            self.assertLessEqual(len(scale), 7)

    def test_names_are_kept_apart_and_within_the_chart(self):
        self.assertEqual(chart.spread([10, 12, 50], 14, 0, 100), [10, 24, 50])
        self.assertEqual(chart.spread([95, 99, 50], 14, 0, 100), [86, 100, 50])
        self.assertEqual(chart.spread([40, 20, 60], 14, 0, 100), [40, 20, 60])

    def test_every_clip_has_a_line_for_each_of_three_animals_in_each_row(self):
        drawn = chart.figure(self.numbers())
        self.assertEqual(drawn.count("<polyline"), 3 * len(CLIPS) * 2)
        for _, legend, short, colour in chart.SERIES:
            self.assertIn(f">{legend}</text>", drawn)
            self.assertEqual(drawn.count(f">{short}</text>"), 2)
            self.assertEqual(drawn.count(f'stroke="{colour}" stroke-width="2" stroke-linejoin'), len(CLIPS) * 2)
        for name, count in CLIPS.items():
            self.assertIn(f"{chart.CLIPS[name]}</tspan>  ·  {count} frames", drawn)

    def test_text_is_never_in_a_series_colour(self):
        drawn = chart.figure(self.numbers())
        for line in drawn.splitlines():
            if line.startswith("<text"):
                self.assertFalse(any(f'fill="{colour}"' in line for *_, colour in chart.SERIES), line)

    def test_it_is_drawn_the_same_each_time_and_has_no_number_that_is_not_one(self):
        drawn = chart.figure(self.numbers())
        self.assertEqual(drawn, chart.figure(self.numbers()))
        self.assertNotIn("nan", drawn)
        self.assertNotIn("inf", drawn)
        self.assertTrue(drawn.startswith("<svg ") and drawn.endswith("</svg>\n"))

    def test_a_line_stays_inside_its_chart(self):
        drawn = chart.figure(self.numbers())
        tops = [chart.TOP + row * (chart.PLOT + chart.BETWEEN) for row in range(len(chart.ROWS))]
        for line in drawn.splitlines():
            if line.startswith("<polyline"):
                heights = [float(point.split(",")[1]) for point in line.split('"')[1].split()]
                self.assertTrue(any(top <= min(heights) and max(heights) <= top + chart.PLOT for top in tops), line[:80])


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-motion-v1" / "motion.json").read_text(encoding="utf-8"))
        cls.fifth = json.loads((REVIEWS / "refit-v5" / "refit.json").read_text(encoding="utf-8"))
        cls.rest, cls.moving, cls.frames = cls.told["at_rest"], cls.told["in_motion"], cls.told["by_frame"]

    def near(self, found, wanted, share=2e-4):
        """Saved numbers are kept to five figures."""
        self.assertAlmostEqual(found, wanted, delta=share * max(abs(wanted), 1e-6))

    def test_it_measures_the_fifth_refits_study_as_that_is_saved(self):
        source = self.told["source"]
        self.assertEqual(source["study_of"], "refit-v5")
        self.assertEqual(source["numbers_sha256"], hashlib.sha256((REVIEWS / "refit-v5" / "refit.json").read_bytes()).hexdigest())
        self.assertEqual(source["model_sha256"], self.fifth["source"]["model_sha256"])
        self.near(self.told["metres_for_one_file_unit"], self.fifth["metres_for_one_file_unit"])
        self.assertEqual(list(self.told["animals"]), list(ANIMALS))

    def test_every_frame_of_every_clip_was_measured_for_every_animal(self):
        self.assertEqual(self.told["settings"]["one_frame_in"], 1)
        self.assertEqual(list(self.frames), list(CLIPS))
        for name, count in CLIPS.items():
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            for key in ANIMALS:
                for what in ("volume_m3", "twice_m3", "pairs"):
                    self.assertEqual(len(self.frames[name][key][what]), count, (name, key, what))
            for key in REFITS:
                self.assertEqual(len(self.frames[name][key]["not_in_original"]), count)

    def test_at_rest_each_refit_holds_what_the_fifth_refits_numbers_say(self):
        for key, theirs in (("body", "before"), ("parts", "fourth"), ("seat", "after")):
            self.near(self.rest[key]["volume_m3"], self.fifth["skin_volume_m3"][theirs], 2e-3)

    def test_at_rest_the_bones_are_covered_as_the_fifth_refits_numbers_say(self):
        for key, theirs in (("body", "second"), ("parts", "fourth"), ("seat", "after")):
            self.assertEqual(sorted(self.rest[key]["bones"]), sorted(self.fifth["bones"][theirs]))
            for region, found in self.rest[key]["bones"].items():
                was = self.fifth["bones"][theirs][region]
                self.assertAlmostEqual(found["outside_share"], was["outside_share"], delta=0.02, msg=(key, region))
                self.assertAlmostEqual(found["farthest_outside_m"], was["farthest_outside_m"], delta=1e-3, msg=(key, region))

    def test_each_clip_is_summed_up_as_its_frames_say(self):
        for name in CLIPS:
            for key in ANIMALS:
                summed, series = self.moving[name][key], self.frames[name][key]
                for found, values in (
                    (summed["volume_m3"], series["volume_m3"]),
                    (summed["twice_m3"], series["twice_m3"]),
                    (summed["crossing"]["pairs"], series["pairs"]),
                    *(((summed["crossing"]["not_in_original"], series["not_in_original"]),) if key in REFITS else ()),
                ):
                    self.near(found["least"], min(values))
                    self.near(found["most"], max(values))
                    self.near(found["mean"], sum(values) / len(values))
                    # A frame as high as the highest, to the five figures the numbers are kept to.
                    self.near(values[found["at_most"]], max(values))

    def test_what_a_skin_holds_in_a_clip_is_given_against_what_it_holds_at_rest(self):
        for name in CLIPS:
            for key in ANIMALS:
                found = self.moving[name][key]["volume_m3"]
                for end in ("least", "most"):
                    self.near(found["of_rest"][end], found[end] / self.rest[key]["volume_m3"])

    def test_the_kinds_of_pair_are_all_the_pairs(self):
        for key in ANIMALS:
            crossing = self.rest[key]["crossing"]
            self.assertEqual(sum(crossing["kinds"].values()), crossing["pairs"])
            self.assertLessEqual(crossing["triangles"], 2 * crossing["pairs"])
            self.assertGreater(crossing["triangles"], 0)
        for name in CLIPS:
            for key in ANIMALS:
                crossing = self.moving[name][key]["crossing"]
                # The most of each kind are not all in one frame, so together they are at least the most pairs in one.
                self.assertGreaterEqual(sum(crossing["kinds_most"].values()), crossing["pairs"]["most"])
                self.near(sum(crossing["kinds_mean"].values()), crossing["pairs"]["mean"], 2e-3)
                self.assertEqual(sorted(crossing["kinds_most"]), sorted(crossing["kinds_mean"]))

    def test_two_more_animals_are_measured_at_rest_and_in_no_clip(self):
        only = self.told["at_rest_only"]
        self.assertEqual(list(only), ["lengths", "wrap"])
        self.assertEqual(list(self.told["animals_at_rest_only"]), list(only))
        self.assertFalse(set(only) & set(self.told["animals"]))
        for key, found in only.items():
            crossing = found["crossing"]
            self.assertEqual(sum(crossing["kinds"].values()), crossing["pairs"], key)
            self.assertLessEqual(crossing["not_in_original"], crossing["pairs"], key)
            self.assertLess(found["twice_m3"], found["volume_m3"], key)
            self.assertNotIn("bones", found)
            for name in CLIPS:
                self.assertNotIn(key, self.moving[name])
                self.assertNotIn(key, self.frames[name])
        # The third refit is fitted to the volume the fourth and fifth are fitted to.
        self.near(only["wrap"]["volume_m3"], self.rest["seat"]["volume_m3"], 2e-3)
        self.near(only["wrap"]["volume_m3"], self.fifth["skin_volume_m3"]["fourth"], 2e-3)

    def test_a_pair_that_is_not_the_artists_is_one_of_the_pairs(self):
        self.assertNotIn("not_in_original", self.rest["original"]["crossing"])
        for key in REFITS:
            self.assertLessEqual(self.rest[key]["crossing"]["not_in_original"], self.rest[key]["crossing"]["pairs"])
            for name in CLIPS:
                series = self.frames[name][key]
                self.assertTrue(all(new <= pairs for new, pairs in zip(series["not_in_original"], series["pairs"], strict=True)), (name, key))

    def test_every_part_named_is_a_part_of_the_table(self):
        parts = set(self.told["settings"]["regions"])
        self.assertTrue(set(self.told["settings"]["paired"]) <= parts)
        for key in ANIMALS:
            for found in (self.rest[key]["crossing"]["kinds"], *(self.moving[name][key]["crossing"]["kinds_most"] for name in CLIPS)):
                for kind in found:
                    named = kind.removesuffix(" · left with right").split(" × ")
                    self.assertTrue(set(named) <= parts, kind)
                    self.assertEqual(named, sorted(named), kind)

    def test_what_a_skin_holds_twice_is_part_of_what_it_holds_and_little_of_it_is_inside_out(self):
        # In litres: the second refit turns 1.3 inside out in the attack, and no other skin a tenth of one.
        for key, most in (("original", 1e-4), ("body", 1.5e-3), ("parts", 1e-4), ("seat", 1e-4)):
            self.assertLess(self.rest[key]["twice_m3"], self.rest[key]["volume_m3"])
            self.assertLess(self.rest[key]["inside_out_m3"], most)
            for name in CLIPS:
                self.assertLess(self.moving[name][key]["inside_out_m3"], most, (name, key))
                self.assertTrue(all(0 <= twice < whole for twice, whole in zip(self.frames[name][key]["twice_m3"], self.frames[name][key]["volume_m3"], strict=True)))
        self.assertAlmostEqual(self.moving["04_Attack"]["body"]["inside_out_m3"], 0.0013, delta=5e-5)

    def test_points_in_one_place_at_rest_stay_together_in_every_frame(self):
        for name in CLIPS:
            for key in ANIMALS:
                self.assertLessEqual(self.moving[name][key]["seams_open_m"], self.told["settings"]["together_m"], (name, key))

    def test_the_bones_are_followed_for_the_refits_and_not_for_the_artists_animal(self):
        for name in CLIPS:
            self.assertNotIn("bones", self.moving[name]["original"])
            for key in REFITS:
                self.assertEqual(sorted(self.moving[name][key]["bones"]), sorted(self.rest[key]["bones"]))
                for region, found in self.moving[name][key]["bones"].items():
                    for what in ("outside_share", "farthest_outside_m"):
                        self.near(found[what]["at_rest"], self.rest[key]["bones"][region][what])
                        self.assertLessEqual(found[what]["mean"], found[what]["most"] + 1e-9, (name, key, region))
                        self.assertIn(found[what]["at_most"], self.frames[name]["frames"])

    def test_the_chart_beside_the_numbers_is_drawn_from_them(self):
        drawn = (REVIEWS / "refit-motion-v1" / "motion.svg").read_text(encoding="utf-8")
        self.assertEqual(drawn, chart.figure(self.told))


class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-motion-v1" / "motion.json").read_text(encoding="utf-8"))
        cls.rest, cls.moving, cls.frames = cls.told["at_rest"], cls.told["in_motion"], cls.told["by_frame"]

    def every(self, key, what):
        return [value for name in CLIPS for value in self.frames[name][key][what]]

    def test_at_rest_the_refits_cross_themselves_where_the_artists_skin_hardly_does(self):
        self.assertEqual([self.rest[key]["crossing"]["pairs"] for key in ANIMALS], [45, 349, 238, 283])
        self.assertEqual([self.rest[key]["crossing"]["not_in_original"] for key in REFITS], [339, 230, 275])
        self.assertEqual(self.rest["seat"]["crossing"]["triangles"], 270)
        self.assertEqual(self.told["skin"]["triangles"], 29356)

    def test_it_came_with_the_narrowing_at_the_arms_and_at_the_thighs(self):
        arms, thighs = "neck × upper arm", "thigh × trunk"
        kinds = {key: self.rest[key]["crossing"]["kinds"] for key in ANIMALS}
        self.assertEqual([kinds[key].get(arms, 0) for key in ANIMALS], [10, 157, 86, 86])
        self.assertEqual([kinds[key].get(thighs, 0) for key in ANIMALS], [0, 88, 65, 90])
        for key in REFITS:
            both = kinds[key][arms] + kinds[key][thighs] + kinds[key]["thigh"]
            self.assertGreater(both, 0.8 * self.rest[key]["crossing"]["pairs"], key)
        # The first refit changed lengths and no widths, and crosses itself as the artist's skin does.
        first, third = self.told["at_rest_only"]["lengths"], self.told["at_rest_only"]["wrap"]
        self.assertEqual(first["crossing"]["pairs"], 48)
        self.assertNotIn(arms, first["crossing"]["kinds"])
        self.assertNotIn(thighs, first["crossing"]["kinds"])
        self.assertLess(first["twice_m3"], 1e-4)
        # The third refit's keys took away a third of the pairs and nine tenths of the space.
        self.assertEqual(third["crossing"]["pairs"], 237)
        self.assertEqual([third["crossing"]["kinds"][kind] for kind in (arms, thighs)], [69, 60])
        self.assertAlmostEqual(1 - third["crossing"]["pairs"] / self.rest["body"]["crossing"]["pairs"], 1 / 3, delta=0.02)
        self.assertAlmostEqual(1 - third["twice_m3"] / self.rest["body"]["twice_m3"], 0.9, delta=0.01)
        for key in ("parts", "seat"):
            self.assertGreaterEqual(self.rest[key]["crossing"]["pairs"], third["crossing"]["pairs"])
            self.assertGreater(self.rest[key]["twice_m3"], third["twice_m3"])

    def test_the_space_held_twice_is_a_small_share_of_what_a_skin_holds(self):
        self.assertAlmostEqual(self.rest["seat"]["twice_m3"], 0.0037, delta=5e-5)
        self.assertLess(self.rest["seat"]["twice_m3"] / self.rest["seat"]["volume_m3"], 5e-4)
        for key, most in (("original", 6e-4), ("body", 5e-3), ("parts", 4e-3), ("seat", 4e-3)):
            shares = [twice / whole for twice, whole in zip(self.every(key, "twice_m3"), self.every(key, "volume_m3"), strict=True)]
            self.assertLess(max(shares), most, key)

    def test_motion_adds_to_it_most_of_all_in_the_attack(self):
        count = sum(CLIPS.values())
        self.assertEqual(count, 389)
        self.assertAlmostEqual(sum(self.every("seat", "pairs")) / count, 284, delta=0.5)
        self.assertAlmostEqual(sum(self.every("original", "pairs")) / count, 80, delta=0.5)
        for key, pairs, litres in (("seat", 463, 31.5), ("original", 191, 7.6)):
            found = self.moving["04_Attack"][key]
            self.assertEqual(found["crossing"]["pairs"]["most"], pairs)
            self.assertAlmostEqual(1000 * found["twice_m3"]["most"], litres, delta=0.05)
            self.assertEqual(max(self.every(key, "pairs")), pairs)
            self.assertEqual(max(self.every(key, "twice_m3")), found["twice_m3"]["most"])
        thighs = {name: self.moving[name]["seat"]["crossing"]["kinds_mean"]["thigh × trunk"] for name in CLIPS}
        self.assertEqual(max(thighs, key=lambda name: thighs[name]), "04_Attack")
        self.assertEqual(min(thighs, key=lambda name: thighs[name]), "02_Walk")
        self.assertEqual(self.moving["04_Attack"]["seat"]["crossing"]["kinds_most"]["thigh × trunk"], 224)

    def test_the_fifth_refit_crosses_itself_a_little_more_than_the_fourth_and_less_than_the_second(self):
        fifth, fourth, second = (self.every(key, "pairs") for key in ("seat", "parts", "body"))
        self.assertEqual(sum(a > b for a, b in zip(fifth, fourth, strict=True)), 370)
        self.assertAlmostEqual(sum(a - b for a, b in zip(fifth, fourth, strict=True)) / len(fifth), 19, delta=0.5)
        self.assertTrue(all(a < b for a, b in zip(fifth, second, strict=True)))
        self.assertAlmostEqual(1000 * sum(self.every("seat", "twice_m3")) / len(fifth), 4.2, delta=0.05)
        self.assertAlmostEqual(1000 * sum(self.every("parts", "twice_m3")) / len(fifth), 3.4, delta=0.05)
        self.assertTrue(all(a < b for a, b in zip(self.every("seat", "twice_m3"), self.every("body", "twice_m3"), strict=True)))

    def test_no_limb_passes_through_its_fellow(self):
        for key in ANIMALS:
            for found in (self.rest[key]["crossing"]["kinds"], *(self.moving[name][key]["crossing"]["kinds_most"] for name in CLIPS)):
                self.assertFalse([kind for kind in found if "left with right" in kind], key)

    def test_what_a_skin_holds_changes_as_the_rig_moves_it(self):
        for key, least, most in (("seat", -3.7, 2.8), ("original", -2.5, 1.5)):
            ends = [self.moving[name][key]["volume_m3"]["of_rest"] for name in CLIPS]
            self.assertAlmostEqual(100 * (min(end["least"] for end in ends) - 1), least, delta=0.05, msg=key)
            self.assertAlmostEqual(100 * (max(end["most"] for end in ends) - 1), most, delta=0.05, msg=key)
        self.assertEqual(min(CLIPS, key=lambda name: self.moving[name]["seat"]["volume_m3"]["least"]), "04_Attack")
        self.assertEqual(max(CLIPS, key=lambda name: self.moving[name]["seat"]["volume_m3"]["most"]), "02_Walk")
        # Standing idle is not the rest pose: the skin never holds what it was fitted to.
        self.assertLess(self.moving["01_Idle"]["seat"]["volume_m3"]["of_rest"]["most"], 0.994)

    def test_the_feet_stay_where_the_second_refit_planted_them(self):
        for name in CLIPS:
            self.assertNotIn("lowest_under_second_m", self.moving[name]["body"])
            for key in ("parts", "seat"):
                found = self.moving[name][key]["lowest_under_second_m"]
                self.assertLess(max(abs(found["least"]), abs(found["most"])), 1e-6, (name, key))

    def test_a_thighs_bones_come_a_little_out_of_the_skin_in_the_attack_and_in_no_other_clip(self):
        self.assertEqual(self.rest["seat"]["bones"]["Thigh"]["farthest_outside_m"], 0.0)
        for name in ("01_Idle", "02_Walk", "03_Run"):
            self.assertEqual(self.moving[name]["seat"]["bones"]["Thigh"]["farthest_outside_m"]["most"], 0.0, name)
        far = {key: self.moving["04_Attack"][key]["bones"]["Thigh"]["farthest_outside_m"]["most"] for key in REFITS}
        self.assertAlmostEqual(far["seat"], 0.042, delta=5e-4)
        self.assertAlmostEqual(far["parts"], 0.012, delta=5e-4)
        self.assertAlmostEqual(far["body"], 0.055, delta=5e-4)
        self.assertLess(self.moving["04_Attack"]["seat"]["bones"]["Thigh"]["outside_share"]["most"], 0.02)

    def test_the_stiff_trunk_hull_leaves_the_tight_skin_when_the_back_bends(self):
        for key, at_rest, most in (("seat", 0.24, 0.46), ("body", 0.21, 0.25)):
            self.assertAlmostEqual(self.rest[key]["bones"]["Torso"]["outside_share"], at_rest, delta=0.005, msg=key)
            found = max(self.moving[name][key]["bones"]["Torso"]["outside_share"]["most"] for name in CLIPS)
            self.assertAlmostEqual(found, most, delta=0.005, msg=key)

    def test_the_arms_and_the_neck_are_covered_in_motion_as_at_rest(self):
        for region in ("Humeral", "Forearm", "Neck"):
            at_rest = self.rest["seat"]["bones"][region]
            for name in CLIPS:
                found = self.moving[name]["seat"]["bones"][region]
                self.assertAlmostEqual(found["outside_share"]["most"], at_rest["outside_share"], delta=0.01, msg=(name, region))
                self.assertAlmostEqual(found["farthest_outside_m"]["most"], at_rest["farthest_outside_m"], delta=5e-4, msg=(name, region))


if __name__ == "__main__":
    unittest.main()
