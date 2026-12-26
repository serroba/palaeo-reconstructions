"""The refitted adult's knees turned a third time, for its wider flank: the saved numbers.

The search is the eighth refit's and its arithmetic is tested there, on
made-up legs. These tests read the numbers saved beside the review page.
They check that those numbers agree with each other, with the chart
drawn from them, and with the eighth, tenth and eleventh refits', not
that the animal is right.
"""

import hashlib
import importlib.util
import itertools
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
    import refit_flank_chart as before
    import refit_knee_maths as knee
    import refit_knees_flank_chart as drawing
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
# The artist's animal, the eleventh refit's, its copy with no knee turned, and the copy with its knees turned a third time.
ANIMALS = ("original", "flank", "unturned", "third")
REVIEW = REVIEWS / "refit-v12"
COUNTS = ("pairs", "side_by_side", "apart_at_rest")


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    def test_the_motion_chart_is_told_three_animals_each_with_a_colour_of_its_own(self):
        series = drawing.IN_MOTION["series"]
        self.assertEqual([key for key, *_ in series], ["original", "flank", "third"])
        self.assertEqual(len({colour for *_, colour in series}), 3)
        # An animal keeps the colour it has in the eleventh refit's chart, and the twelfth takes the tenth's there.
        earlier = {key: colour for key, _, _, colour in before.IN_MOTION["series"]}
        for key, _, _, colour in series[:2]:
            self.assertEqual(colour, earlier[key], key)
        self.assertEqual(series[2][3], earlier["again"])

    def test_every_row_drawn_is_one_the_numbers_have(self):
        self.assertEqual([what for what, *_ in drawing.IN_MOTION["rows"]], ["apart_at_rest", "side_by_side", "pairs"])

    def test_the_eleventh_refit_is_named_by_the_knees_it_plays(self):
        # Two of the three lines are one skin: what tells them apart is whose knees it plays.
        names = {key: name for key, name, *_ in drawing.IN_MOTION["series"]}
        self.assertIn("tenth's knees", names["flank"])
        self.assertIn("a third time", names["third"])


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "refit.json").read_text(encoding="utf-8"))
        cls.eleventh = json.loads((REVIEWS / "refit-v11" / "refit.json").read_text(encoding="utf-8"))
        cls.tenth = json.loads((REVIEWS / "refit-v10" / "refit.json").read_text(encoding="utf-8"))
        cls.eighth = json.loads((REVIEWS / "refit-v8" / "refit.json").read_text(encoding="utf-8"))
        cls.moving, cls.frames, cls.settings = cls.told["in_motion"], cls.told["by_frame"], cls.told["settings"]
        cls.sweep, cls.turned, cls.trials = cls.told["sweep"], cls.told["turned"], cls.told["trials"]

    def planned(self, name, side):
        """What each frame of a clip needs and is given for one knee, worked out again from the saved sweep."""
        angles, cap = self.sweep["angles_deg"], self.settings["cap_deg"]
        needed = [0.0] * CLIPS[name]
        one = self.sweep["clips"][name].get(side)
        if one:
            for frame, allowed, left in zip(one["frames"], one["allowed"], one["left"], strict=True):
                needed[frame] = float(angles[knee.least(left[: cap // self.settings["step_deg"] + 1], allowed)])
        return needed, knee.eased(needed, self.settings["ease_frames"], self.turned[name]["comes_round"])

    def test_they_are_built_on_the_eleventh_refit_as_it_stands(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v12")
        self.assertEqual(source["built_on"], "refit-v11")
        self.assertEqual(source["numbers_of_that"], "species/tyrannosaurus-rex/reviews/refit-v11/refit.json")
        self.assertEqual(hashlib.sha256((ROOT / source["numbers_of_that"]).read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(source["model_sha256"], self.eleventh["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.eleventh["metres_for_one_file_unit"])
        self.assertEqual(self.told["skin"]["triangles"], 29356)

    def test_the_search_is_the_eighth_refits_setting_for_setting(self):
        # And so the tenth's: the three searches differ in the body they are given and the cap their rule then takes.
        self.assertEqual({what: value for what, value in self.tenth["settings"].items() if what != "cap_deg"}, {what: value for what, value in self.settings.items() if what != "cap_deg"})
        mine, theirs = self.settings, self.eighth["settings"]
        self.assertEqual(sorted(mine), sorted(theirs))
        for what in mine:
            if what != "cap_deg":
                self.assertEqual(mine[what], theirs[what], what)
        self.assertEqual(self.sweep["angles_deg"], self.eighth["sweep"]["angles_deg"])
        self.assertIn(mine["cap_deg"], mine["caps_tried_deg"])

    def test_the_numbers_say_of_themselves_what_the_eighth_refits_do_heading_for_heading(self):
        self.assertEqual(sorted(self.told["about"]), sorted(self.eighth["about"]))
        for what in ("units", "method", "settings", "trials"):
            self.assertEqual(self.told["about"][what], self.eighth["about"][what], what)
        for key in ANIMALS:
            self.assertIn(f"{key} is", self.told["about"]["animals"], key)

    def test_the_artists_animal_and_the_eleventh_refits_measure_as_the_eleventh_refit_saved_them(self):
        for name in CLIPS:
            for key in ("original", "flank"):
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.eleventh["by_frame"][name][key][what], (name, key, what))

    def test_the_eleventh_refit_plays_the_tenth_refits_knees(self):
        for name in CLIPS:
            self.assertEqual(self.eleventh["clips"][name]["plays"], self.tenth["turned"][name]["plays"], name)

    def test_at_rest_the_skin_is_the_eleventh_refits_point_for_point(self):
        self.assertLess(self.told["at_rest"]["moved_m"], 1e-9)

    def test_every_frame_of_every_clip_was_measured(self):
        for name, count in CLIPS.items():
            self.assertEqual(self.frames[name]["frames"], list(range(count)))
            self.assertEqual(self.told["clips"][name]["frames_measured"], count)
            self.assertEqual(sorted(set(self.frames[name]) - {"frames"}), sorted(ANIMALS))
            for key in ANIMALS:
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(len(self.frames[name][key][what]), count, (name, key, what))
                for side in "LR":
                    self.assertEqual(len(self.frames[name][key]["leg_apart_at_rest"][side]), count)
                    if key != "original":
                        self.assertEqual(len(self.frames[name][key]["bones_room_m"][side]), count, (name, key, side))
            for side in "LR":
                for what in ("turned_deg", "knee_moved_m"):
                    self.assertEqual(len(self.frames[name]["third"][what][side]), count, (name, what, side))

    def test_what_is_said_of_a_clip_is_what_its_frames_say(self):
        for name in CLIPS:
            for key in ANIMALS:
                for what in COUNTS:
                    series, said = self.frames[name][key][what], self.moving[name][key]["crossing"][what]
                    self.assertEqual((said["least"], said["most"]), (min(series), max(series)), (name, key, what))
                    self.assertAlmostEqual(said["mean"], sum(series) / len(series), delta=1e-3 * max(said["mean"], 1))
                    self.assertEqual(said["at_most"], series.index(max(series)))
                self.assertEqual(self.moving[name][key]["twice_m3"]["most"], max(self.frames[name][key]["twice_m3"]))
                legs = self.frames[name][key]["leg_apart_at_rest"]
                for every, near, far, left, right in zip(*(self.frames[name][key][what] for what in COUNTS), legs["L"], legs["R"], strict=True):
                    # A pair of a limb through the body is one of all the pairs, and a leg's meetings are among the meetings.
                    self.assertLessEqual(near + far, every)
                    self.assertLessEqual(left + right, far)
                if key != "original":
                    for side in "LR":
                        series, said = self.frames[name][key]["bones_room_m"][side], self.moving[name][key]["bones_room_m"][side]
                        self.assertEqual((said["least"], said["at_least"]), (min(series), series.index(min(series))))

    def test_the_totals_are_the_frames_added_up(self):
        self.assertEqual(sorted(self.told["totals"]), sorted(ANIMALS))
        for key, found in self.told["totals"].items():
            for what, total in found.items():
                self.assertEqual(total, sum(sum(self.frames[name][key][what]) for name in CLIPS), (key, what))
        # The eleventh refit's own totals, counted again here.
        self.assertEqual(self.told["totals"]["flank"], self.eleventh["totals"]["flank"])

    def test_with_no_knee_turned_the_copy_is_the_eleventh_refit_where_that_turns_none(self):
        for name in CLIPS:
            if self.eleventh["clips"][name]["plays"] == f"{name} · body":
                for what in (*COUNTS, "twice_m3", "bones_room_m", "leg_apart_at_rest"):
                    self.assertEqual(self.frames[name]["unturned"][what], self.frames[name]["flank"][what], (name, what))

    def test_a_knee_is_tried_in_every_frame_its_leg_meets_the_body_and_in_no_other(self):
        for name in CLIPS:
            for side in "LR":
                mine, theirs = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("unturned", "original"))
                one = self.sweep["clips"][name].get(side, {"frames": [], "allowed": [], "left": []})
                self.assertEqual(one["frames"], [frame for frame, count in enumerate(mine) if count], (name, side))
                self.assertEqual(one["allowed"], [theirs[frame] for frame in one["frames"]])
                for frame, left in zip(one["frames"], one["left"], strict=True):
                    self.assertEqual(len(left), len(self.sweep["angles_deg"]))
                    # Before its knee is turned the leg is the one measured with no knee turned.
                    self.assertEqual(left[0], mine[frame], (name, side, frame))

    def test_each_frame_is_given_what_the_sweep_and_the_easing_say(self):
        for name in CLIPS:
            for side in "LR":
                needed, given = self.planned(name, side)
                saved = self.frames[name]["third"]["turned_deg"][side]
                for frame, (mine, theirs, least) in enumerate(zip(saved, given, needed, strict=True)):
                    self.assertAlmostEqual(mine, theirs, delta=1e-3, msg=(name, side, frame))
                    self.assertGreaterEqual(mine, least - 1e-3)
                    self.assertLessEqual(mine, self.settings["cap_deg"] + 1e-9)

    def test_a_knee_goes_out_just_where_it_is_turned(self):
        for name in CLIPS:
            for side in "LR":
                for angle, went in zip(*(self.frames[name]["third"][what][side] for what in ("turned_deg", "knee_moved_m")), strict=True):
                    self.assertEqual(angle > 0, went > 1e-6, (name, side))
                    # A chord is no longer than its arc: no knee here is a metre from the line between its hip and its ankle.
                    self.assertLess(went, math.radians(angle) + 1e-9)

    def test_a_clip_no_knee_is_turned_in_is_played_and_measured_as_it_was(self):
        for name in CLIPS:
            sides = self.turned[name]["sides"]
            self.assertEqual(self.turned[name]["plays"], f"{name} · knees flank" if sides else f"{name} · body")
            self.assertEqual(sorted(sides), sorted(side for side in "LR" if any(self.frames[name]["third"]["turned_deg"][side])))
            if not sides:
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(self.frames[name]["third"][what], self.frames[name]["unturned"][what], (name, what))
                self.assertLess(self.moving[name]["third"]["from_no_knee_turned_m"]["most"], 1e-9)

    def test_what_is_said_of_a_turned_knee_is_what_its_frames_say(self):
        for name in CLIPS:
            for side, said in self.turned[name]["sides"].items():
                theirs, start, after, had = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("original", "unturned", "third", "flank"))
                given = self.frames[name]["third"]["turned_deg"][side]
                self.assertEqual(said["pairs"], {"artists": sum(theirs), "unturned": sum(start), "after": sum(after), "eleventh": sum(had)})
                self.assertEqual(said["frames_over_the_artists"], sum(a > b for a, b in zip(start, theirs, strict=True)))
                self.assertEqual(said["frames_still_over_the_artists"], sum(a > b for a, b in zip(after, theirs, strict=True)))
                self.assertEqual(said["frames_turned"], sum(angle > 0 for angle in given))
                self.assertAlmostEqual(said["given_deg"]["most"], max(given), delta=1e-4)
                self.assertLessEqual(said["keyed_anew"], said["keys"])

    def test_the_cap_is_the_smallest_from_which_the_next_leaves_less_than_a_tenth_fewer(self):
        caps, tried = self.told["caps"], self.settings["caps_tried_deg"]
        left = [caps[str(cap)]["apart_at_rest"] for cap in tried]
        chosen = tried[-1]
        for cap, here, larger in zip(tried, left, left[1:], strict=False):
            if here - larger < self.settings["gain"] * here:
                chosen = cap
                break
        self.assertEqual(self.settings["cap_deg"], chosen)

    def test_the_trial_at_the_cap_is_what_was_built(self):
        trial = self.trials[f"no knee turned more than {self.settings['cap_deg']}°"]
        built = self.told["totals"]["third"]
        # The trial stands the knees and the built clip plays them from its keys: the same poses but for rounding.
        for what in COUNTS:
            self.assertLessEqual(abs(trial[what] - built[what]), 5 * len(CLIPS), what)
        self.assertAlmostEqual(trial["most_given_deg"], max(max(self.frames[name]["third"]["turned_deg"][side]) for name in CLIPS for side in "LR"), delta=1e-4)

    def test_nothing_but_the_turned_legs_moved(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 1e-3)
        self.assertLess(checks["bend_apart_deg"], 1e-3)
        self.assertLess(checks["foot_skin_apart_m"], 1e-4)
        for name in CLIPS:
            self.assertLess(max(checks["ground"][name].values()), 1e-3, name)

    def test_the_chart_is_drawn_from_these_numbers(self):
        drawn = (REVIEW / "knees.svg").read_text(encoding="utf-8")
        self.assertEqual(chart.figure(self.told, **drawing.IN_MOTION), drawn)




@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "refit.json").read_text(encoding="utf-8"))
        cls.eleventh = json.loads((REVIEWS / "refit-v11" / "refit.json").read_text(encoding="utf-8"))
        cls.tenth = json.loads((REVIEWS / "refit-v10" / "refit.json").read_text(encoding="utf-8"))
        cls.eighth = json.loads((REVIEWS / "refit-v8" / "refit.json").read_text(encoding="utf-8"))
        cls.moving, cls.frames, cls.trials = cls.told["in_motion"], cls.told["by_frame"], cls.told["trials"]
        cls.totals, cls.turned, cls.caps = cls.told["totals"], cls.told["turned"], cls.told["caps"]
        cls.before = cls.tenth["by_frame"]

    def series(self, name, key, what="apart_at_rest"):
        return self.frames[name][key][what]

    def compared(self, name, what="apart_at_rest", than="flank"):
        """In how many frames of a clip this animal has fewer, more and the same as another, and the most it has more by."""
        pairs = list(zip(self.series(name, "third", what), self.series(name, than, what), strict=True))
        return sum(a < b for a, b in pairs), sum(a > b for a, b in pairs), sum(a == b for a, b in pairs), max(a - b for a, b in pairs)

    def test_knees_found_for_the_narrower_flank_do_not_serve_the_wider_one(self):
        self.assertEqual(self.totals["flank"]["apart_at_rest"], 2047)
        eleventh, artists = self.series("04_Attack", "flank"), self.series("04_Attack", "original")
        over = [frame for frame, (a, b) in enumerate(zip(eleventh, artists, strict=True)) if a > b]
        self.assertEqual(over, [30, 32, 34, 35, 36, 37, 38, 39, 40, 71])
        self.assertEqual((max(eleventh), eleventh.index(max(eleventh)), max(artists)), (72, 56, 82))
        # On its own body the tenth refit's worst frame of the attack had 51, and all its frames together 1,670.
        self.assertEqual(max(self.before["04_Attack"]["again"]["apart_at_rest"]), 51)
        self.assertEqual(self.tenth["totals"]["again"]["apart_at_rest"], 1670)

    def test_found_a_third_time_the_cap_is_the_tenths_and_this_time_a_knee_reaches_it(self):
        tried = self.told["settings"]["caps_tried_deg"]
        here = [self.caps[str(cap)]["apart_at_rest"] for cap in tried]
        self.assertEqual(here, [3696, 2226, 1822, 1805, 1789])
        self.assertEqual([self.tenth["caps"][str(cap)]["apart_at_rest"] for cap in tried], [3363, 1898, 1670, 1661, 1649])
        self.assertEqual((self.tenth["settings"]["cap_deg"], self.told["settings"]["cap_deg"]), (24, 24))
        falls = [(a - b) / a for a, b in itertools.pairwise(here)]
        # From 16 degrees to 24 the meetings fall by 18%, well over the tenth the rule asks for: for the tenth refit's body it was 12%.
        self.assertAlmostEqual(falls[1], 0.181, places=3)
        self.assertLess(falls[2], 0.01)
        self.assertEqual([max(self.series(name, "third", "turned_deg")["R"]) for name in ("03_Run", "04_Attack")], [24.0, 24.0])
        self.assertEqual([max(self.before[name]["again"]["turned_deg"]["R"]) for name in ("03_Run", "04_Attack")], [22.0, 22.0])
        # Allowed more, a knee would take it: the most given follows the cap up to 36 degrees.
        self.assertEqual([self.caps[str(cap)]["most_deg"] for cap in tried], [8.0, 16.0, 24.0, 32.0, 36.0])

    def test_the_right_knee_goes_as_far_or_farther_in_every_frame(self):
        for name, frames, was, more, most_more in (("04_Attack", 56, 55, 50, 6.0), ("03_Run", 26, 26, 19, 2.6)):
            now, then = self.series(name, "third", "turned_deg")["R"], self.before[name]["again"]["turned_deg"]["R"]
            self.assertEqual((sum(angle > 0 for angle in now), sum(angle > 0 for angle in then)), (frames, was), name)
            self.assertTrue(all(a >= b - 1e-9 for a, b in zip(now, then, strict=True)), name)
            self.assertEqual(sum(a > b + 1e-6 for a, b in zip(now, then, strict=True)), more, name)
            self.assertAlmostEqual(max(a - b for a, b in zip(now, then, strict=True)), most_more, places=1, msg=name)
        for name, mean, was, goes, went in (("04_Attack", 18.1, 16.4, 0.35, 0.30), ("03_Run", 12.4, 11.3, 0.36, 0.32)):
            one, other = self.turned[name]["sides"]["R"], self.tenth["turned"][name]["sides"]["R"]
            self.assertAlmostEqual(one["mean_deg_where_turned"], mean, places=1, msg=name)
            self.assertAlmostEqual(other["mean_deg_where_turned"], was, places=1, msg=name)
            self.assertAlmostEqual(one["knee_moved_m"]["most"], goes, places=2, msg=name)
            self.assertAlmostEqual(other["knee_moved_m"]["most"], went, places=2, msg=name)
        built, earlier = self.trials["no knee turned more than 24°"], self.tenth["trials"]["no knee turned more than 24°"]
        self.assertAlmostEqual(built["most_change_a_frame_deg"], 3.4, places=1)
        self.assertAlmostEqual(earlier["most_change_a_frame_deg"], 3.1, places=1)

    def test_the_left_knee_is_not_turned_because_its_leg_has_no_meeting_to_steer_by(self):
        for name in CLIPS:
            for key in ("original", "flank", "unturned", "third"):
                self.assertEqual(sum(self.series(name, key, "leg_apart_at_rest")["L"]), 0, (name, key))
            self.assertEqual(max(self.series(name, "third", "turned_deg")["L"]), 0.0, name)
            self.assertNotIn("L", self.turned[name]["sides"], name)
            # Nor did the tenth refit turn it.
            self.assertEqual(max(self.before[name]["again"]["turned_deg"]["L"]), 0.0, name)

    def test_in_the_attack_the_leg_meets_the_body_no_more_than_the_artists_in_any_frame(self):
        mean = {key: self.moving["04_Attack"][key]["crossing"]["apart_at_rest"]["mean"] for key in ANIMALS}
        self.assertEqual({key: round(value, 1) for key, value in mean.items()}, {"original": 24.1, "flank": 20.6, "unturned": 44.4, "third": 18.3})
        sums = {key: sum(self.series("04_Attack", key)) for key in ANIMALS}
        self.assertEqual(sums, {"original": 2315, "flank": 1981, "unturned": 4265, "third": 1758})
        now, eleventh, artists = (self.series("04_Attack", key) for key in ("third", "flank", "original"))
        self.assertEqual((now[56], eleventh[56], max(now), now.index(max(now))), (64, 72, 66, 54))
        self.assertEqual(self.compared("04_Attack"), (29, 8, 59, 4))
        self.assertEqual([frame for frame, (a, b) in enumerate(zip(now, artists, strict=True)) if a > b], [])
        # Where it has more than the eleventh refit's it is by four at most, late in the bite, where the knee is on its way back out.
        more = {frame: a - b for frame, (a, b) in enumerate(zip(now, eleventh, strict=True)) if a > b}
        self.assertEqual(more, {42: 2, 45: 1, 51: 1, 52: 4, 53: 1, 54: 3, 66: 4, 67: 4})
        self.assertEqual([sum(count > 0 for count in one) for one in (now, eleventh, artists)], [42, 44, 43])
        # Every meeting in the attack is the right thigh's with the trunk.
        self.assertEqual(self.moving["04_Attack"]["third"]["crossing"]["apart_at_rest_by_part_mean"], {"thigh R × trunk": 18.312})

    def test_by_size_the_attack_is_the_clearest_gain(self):
        twice = {key: self.moving["04_Attack"][key]["twice_m3"] for key in ANIMALS}
        self.assertEqual({key: round(value["most"] * 1000, 1) for key, value in twice.items()}, {"original": 7.6, "flank": 3.5, "unturned": 34.4, "third": 2.8})
        self.assertEqual((round(twice["third"]["mean"] * 1000, 2), round(twice["flank"]["mean"] * 1000, 2)), (0.38, 0.51))
        now, eleventh = self.series("04_Attack", "third", "twice_m3"), self.series("04_Attack", "flank", "twice_m3")
        # Less by more than five thousandths of a litre in 34 frames, and never more by a hundredth.
        self.assertEqual(sum(a < b - 5e-6 for a, b in zip(now, eleventh, strict=True)), 34)
        self.assertLess(max(a - b for a, b in zip(now, eleventh, strict=True)) * 1000, 0.01)
        self.assertAlmostEqual(min(a - b for a, b in zip(now, eleventh, strict=True)) * 1000, -1.0, places=1)
        summed = {key: sum(sum(self.series(name, key, "twice_m3")) for name in CLIPS) * 1000 for key in ANIMALS}
        self.assertEqual({key: round(value, 1) for key, value in summed.items()}, {"original": 174.8, "flank": 63.7, "unturned": 881.9, "third": 51.4})

    def test_in_the_run_it_is_no_better(self):
        now, eleventh, artists = (self.series("03_Run", key) for key in ("third", "flank", "original"))
        self.assertEqual((sum(eleventh), sum(now), sum(artists), max(eleventh), max(now), max(artists)), (66, 66, 35, 18, 19, 10))
        self.assertEqual(sum(self.series("03_Run", "unturned")), 672)
        self.assertEqual([sum(count > 0 for count in one) for one in (now, eleventh, artists)], [10, 9, 5])
        self.assertEqual({frame: a - b for frame, (a, b) in enumerate(zip(now, eleventh, strict=True)) if a != b}, {9: -5, 10: 1, 11: -1, 13: 1, 14: 2, 15: 2})
        over = {key: [frame for frame, (a, b) in enumerate(zip(self.series("03_Run", key), artists, strict=True)) if a > b] for key in ("flank", "third")}
        self.assertEqual(over, {"flank": [10, 11, 12, 13, 14, 16, 17, 18], "third": [10, 11, 12, 13, 14, 15, 16, 17, 18]})
        self.assertEqual(self.turned["03_Run"]["sides"]["R"]["frames_still_over_the_artists"], 9)
        # Four frames would need more than the cap, and five are given more than they need and meet the body again a few degrees on.
        sweep = self.told["sweep"]
        one = sweep["clips"]["03_Run"]["R"]
        cap = self.told["settings"]["cap_deg"] // self.told["settings"]["step_deg"] + 1
        beyond = [frame for frame, allowed, left in zip(one["frames"], one["allowed"], one["left"], strict=True) if min(left[:cap]) > allowed]
        self.assertEqual(beyond, [10, 11, 12, 13])
        for frame in (14, 15, 16, 17, 18):
            row = one["frames"].index(frame)
            needs = sweep["angles_deg"][knee.least(one["left"][row][:cap], one["allowed"][row])]
            given = self.series("03_Run", "third", "turned_deg")["R"][frame]
            self.assertTrue(6 <= needs <= 14 and 12.0 <= given <= 22.0 and given > needs + 6, (frame, needs, given))
            self.assertEqual(one["left"][row][sweep["angles_deg"].index(needs)], 0, frame)
            self.assertGreater(now[frame], 0, frame)
        pairs = {key: round(self.moving["03_Run"][key]["crossing"]["pairs"]["mean"], 1) for key in ANIMALS}
        self.assertEqual(pairs, {"original": 120.9, "flank": 89.4, "unturned": 106.8, "third": 89.7})
        self.assertEqual({key: round(self.moving["03_Run"][key]["twice_m3"]["most"] * 1000, 1) for key in ("flank", "third")}, {"flank": 0.4, "third": 0.4})
        # A cap of 40 degrees would take the run to 33 and leave the attack where it is.
        by_clip = {cap: self.trials[f"no knee turned more than {cap}°"]["apart_at_rest_by_clip"] for cap in (24, 32, 40)}
        self.assertEqual([(one["03_Run"], one["04_Attack"]) for one in by_clip.values()], [(66, 1756), (49, 1756), (33, 1756)])

    def test_every_pair_counted_it_crosses_itself_a_little_less(self):
        self.assertEqual((self.totals["third"]["pairs"], self.totals["flank"]["pairs"], self.totals["original"]["pairs"]), (23257, 23471, 31219))
        frames = sum(CLIPS.values())
        self.assertEqual([round(self.totals[key]["pairs"] / frames, 1) for key in ("third", "flank", "original")], [59.8, 60.3, 80.3])
        self.assertEqual(self.compared("04_Attack", "pairs")[:2] + self.compared("04_Attack", "pairs")[3:], (33, 13, 10))
        self.assertEqual(self.compared("03_Run", "pairs")[:2] + self.compared("03_Run", "pairs")[3:], (6, 8, 7))
        within = {key: sum(sum(a <= b for a, b in zip(self.series(name, key, "pairs"), self.series(name, "original", "pairs"), strict=True)) for name in CLIPS) for key in ("third", "flank")}
        self.assertEqual(within, {"third": 382, "flank": 376})
        self.assertEqual((self.totals["third"]["side_by_side"], self.totals["flank"]["side_by_side"]), (561, 594))
        self.assertEqual((self.totals["third"]["apart_at_rest"], self.totals["flank"]["apart_at_rest"], self.totals["original"]["apart_at_rest"]), (1824, 2047, 2350))
        # Every pair can be set beside the tenth refit's on its own body. A meeting cannot: the rest skin it is told by has moved.
        self.assertEqual(self.tenth["totals"]["again"], {"pairs": 22904, "side_by_side": 538, "apart_at_rest": 1670})
        # Of the 377 meetings the wider flank added under the tenth refit's knees, the new turn takes back 223.
        self.assertEqual((2047 - 1670, 2047 - 1824), (377, 223))

    def test_the_bones_have_a_little_more_room(self):
        room = {(name, key, side): self.moving[name][key]["bones_room_m"][side] for name in CLIPS for key in ("unturned", "flank", "third") for side in "LR"}
        self.assertEqual([round(room["04_Attack", key, "R"]["least"] * 100, 1) for key in ("unturned", "flank", "third")], [2.1, 19.6, 20.5])
        self.assertEqual([round(room["03_Run", key, "R"]["least"] * 100, 1) for key in ("unturned", "flank", "third")], [13.0, 21.0, 21.4])
        self.assertEqual(sum(value < 0.08 for value in self.series("04_Attack", "unturned", "bones_room_m")["R"]), 20)
        for name in CLIPS:
            # The left knee is not turned by this refit or by the tenth, so its leg's bones are where no turn has them.
            self.assertEqual(room[name, "third", "L"], room[name, "unturned", "L"], name)
            self.assertEqual(room[name, "third", "L"], room[name, "flank", "L"], name)
        self.assertEqual(round(room["03_Run", "third", "L"]["least"] * 100, 1), 7.7)
        self.assertEqual(round(room["04_Attack", "third", "L"]["least"] * 100, 1), 7.6)
        # The bones do not know how wide the flank is: with no knee turned they are the eighth refit's before its turn.
        tightest = self.told["tightest"]
        self.assertEqual((tightest["clip"], tightest["side"]), ("04_Attack", "R"))
        self.assertEqual(tightest["bones_room_m"], self.eighth["tightest"]["bones_room_m"])
        self.assertEqual(tightest["bones_room_m"], self.tenth["tightest"]["bones_room_m"])

    def test_what_it_leaves_alone(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 6e-5)
        self.assertLess(checks["bend_apart_deg"], 9e-5)
        self.assertLess(checks["foot_skin_apart_m"], 8e-6)
        self.assertEqual(self.told["at_rest"]["moved_m"], 0.0)
        for name in ("01_Idle", "02_Walk"):
            for what in COUNTS:
                self.assertEqual(self.series(name, "third", what), self.series(name, "flank", what), (name, what))
            self.assertEqual(self.series(name, "third", "twice_m3"), self.series(name, "flank", "twice_m3"), name)

    def test_the_trunks_bones_stay_as_covered_as_the_eleventh_refit_left_them(self):
        def most(told, key, region):
            return max(told["in_motion"][name][key]["bones_farthest_surely_outside_m"][region] for name in CLIPS)

        torso = [round(self.moving[name]["third"]["bones_farthest_surely_outside_m"]["Torso"] * 100, 1) for name in CLIPS]
        self.assertEqual(torso, [2.9, 9.3, 11.3, 3.9])
        self.assertEqual([round(self.tenth["in_motion"][name]["again"]["bones_farthest_surely_outside_m"]["Torso"] * 100, 1) for name in CLIPS], [6.4, 12.4, 14.4, 7.6])
        for name in CLIPS:
            self.assertEqual(self.moving[name]["third"]["bones_farthest_surely_outside_m"]["Torso"], self.eleventh["in_motion"][name]["flank"]["bones_farthest_surely_outside_m"]["Torso"], name)
        # A turned leg's own bones stand millimetres farther out of its skin, as the tenth refit's did after its turn.
        self.assertEqual([round(most(told, key, "Shank") * 100, 1) for told, key in ((self.eleventh, "flank"), (self.told, "third"))], [5.3, 5.4])
        self.assertEqual([round(most(told, key, "MT") * 100, 1) for told, key in ((self.eleventh, "flank"), (self.told, "third"))], [3.4, 3.7])
        self.assertEqual(most(self.told, "third", "Thigh"), 0.0)
        for region in ("Head", "Neck", "Torso", "Tail", "Humeral", "Forearm", "Hand", "Pes"):
            self.assertEqual(most(self.told, "third", region), most(self.eleventh, "flank", region), region)

    def test_the_attack_still_cannot_be_cleared_this_way(self):
        near, far = self.trials["to none at all, no more than 24°"], self.trials["to none at all, no more than 40°"]
        self.assertEqual((near["apart_at_rest"], round(near["knee_moved_m"] * 100)), (1427, 37))
        self.assertEqual((far["apart_at_rest"], round(far["knee_moved_m"] * 100)), (656, 59))
        rows = [left for sides in self.told["sweep"]["clips"].values() for one in sides.values() for left in one["left"]]
        self.assertEqual((len(rows), sum(min(left) > 0 for left in rows)), (58, 42))

    def test_every_frame_tried_is_the_right_legs_and_all_but_four_come_down_within_the_cap(self):
        def reach(told):
            cap = told["settings"]["cap_deg"] // told["settings"]["step_deg"] + 1
            rows = [(allowed, left) for sides in told["sweep"]["clips"].values() for one in sides.values() for allowed, left in zip(one["allowed"], one["left"], strict=True)]
            within = sum(min(left[:cap]) <= allowed for allowed, left in rows)
            beyond = sum(min(left[:cap]) > allowed >= min(left) for allowed, left in rows)
            return len(rows), within, beyond, len(rows) - within - beyond

        self.assertEqual(reach(self.told), (58, 54, 4, 0))
        self.assertEqual(reach(self.tenth), (57, 55, 2, 0))
        tried = {(name, side): len(one["frames"]) for name, sides in self.told["sweep"]["clips"].items() for side, one in sides.items()}
        self.assertEqual(tried, {("03_Run", "R"): 14, ("04_Attack", "R"): 44})
        # The frame the wider flank adds to the attack's is its thirtieth, where the artist's leg has no meeting.
        self.assertEqual(sorted(set(self.told["sweep"]["clips"]["04_Attack"]["R"]["frames"]) - set(self.tenth["sweep"]["clips"]["04_Attack"]["R"]["frames"])), [30])

    def test_a_frame_is_held_to_what_the_eighth_and_tenth_refits_held_it_to(self):
        for name in CLIPS:
            for earlier in (self.eighth, self.tenth):
                self.assertEqual(self.series(name, "original", "leg_apart_at_rest"), earlier["by_frame"][name]["original"]["leg_apart_at_rest"], name)

    def test_the_rows_of_the_table_of_the_sweep(self):
        rows = {
            ("03_Run", 9): (7, [52, 32, 23, 13, 8, 8, 0, 0, 0], 22, 23.4, 20.9),
            ("03_Run", 11): (9, [72, 56, 42, 41, 18, 15, 11, 10, 4], 24, 24.0, 22.0),
            ("03_Run", 13): (1, [72, 73, 59, 31, 27, 14, 14, 3, 0], 20, 23.1, 21.7),
            ("03_Run", 18): (0, [45, 27, 0, 2, 3, 1, 0, 0, 0], 6, 12.6, 12.0),
            ("04_Attack", 32): (18, [87, 57, 45, 40, 28, 21, 14, 8, 4], 24, 24.0, 20.0),
            ("04_Attack", 54): (81, [111, 103, 102, 94, 71, 52, 42, 27, 20], 16, 17.1, 16.9),
            ("04_Attack", 71): (19, [85, 69, 48, 38, 38, 25, 18, 8, 4], 24, 24.0, 22.0),
        }
        sweep, shown = self.told["sweep"], [0, 4, 8, 12, 16, 20, 24, 32, 40]
        cap = self.told["settings"]["cap_deg"] // self.told["settings"]["step_deg"] + 1
        for (name, frame), (allowed, left, needs, given, was) in rows.items():
            one = sweep["clips"][name]["R"]
            row = one["frames"].index(frame)
            self.assertEqual(one["allowed"][row], allowed, (name, frame))
            self.assertEqual([one["left"][row][sweep["angles_deg"].index(angle)] for angle in shown], left, (name, frame))
            self.assertEqual(sweep["angles_deg"][knee.least(one["left"][row][:cap], allowed)], needs, (name, frame))
            self.assertAlmostEqual(self.series(name, "third", "turned_deg")["R"][frame], given, places=1, msg=(name, frame))
            self.assertAlmostEqual(self.before[name]["again"]["turned_deg"]["R"][frame], was, places=1, msg=(name, frame))

    def test_what_else_was_tried(self):
        built = self.trials["no knee turned more than 24°"]
        self.assertEqual((built["pairs"], built["apart_at_rest"], self.totals["third"]["pairs"], self.totals["third"]["apart_at_rest"]), (23253, 1822, 23257, 1824))
        slow, alone = self.trials["eased over twice as many frames"], self.trials["each frame its own angle"]
        self.assertEqual((slow["apart_at_rest"], slow["frames_turned"], round(slow["most_change_a_frame_deg"], 1)), (1781, 97, 1.8))
        self.assertEqual((alone["apart_at_rest"], alone["frames_turned"], alone["most_change_a_frame_deg"]), (2180, 58, 22.0))
        self.assertEqual(built["frames_turned"], 82)
        # At the eighth refit's cap this body does worse than with the tenth refit's knees, which went to 22 degrees.
        same = self.trials["no knee turned more than 16°"]
        self.assertEqual(same["apart_at_rest"], 2226)
        self.assertGreater(same["apart_at_rest"], self.totals["flank"]["apart_at_rest"])

    def test_the_keys_written_anew(self):
        sides = [self.turned[name]["sides"]["R"] for name in ("03_Run", "04_Attack")]
        self.assertEqual([(one["keyed_anew"], one["keys"]) for one in sides], [(53, 58), (113, 193)])
        self.assertEqual([(one["frames_over_the_artists"], one["frames_still_over_the_artists"]) for one in sides], [(14, 9), (44, 0)])
        self.assertEqual([one["pairs"] for one in sides], [{"artists": 35, "unturned": 672, "after": 66, "eleventh": 66}, {"artists": 2315, "unturned": 4265, "after": 1758, "eleventh": 1981}])
        self.assertAlmostEqual(max(self.moving[name]["third"]["from_no_knee_turned_m"]["most"] for name in CLIPS), 0.514, places=3)


if __name__ == "__main__":
    unittest.main()
