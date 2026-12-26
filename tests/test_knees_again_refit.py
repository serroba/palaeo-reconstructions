"""The refitted adult's knees turned again for its deeper belly: the saved numbers.

The search is the eighth refit's and its arithmetic is tested there, on
made-up legs. These tests read the numbers saved beside the review page.
They check that those numbers agree with each other, with the chart
drawn from them, and with the eighth and ninth refits', not that the
animal is right.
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
    import refit_belly_chart as before
    import refit_knee_maths as knee
    import refit_knees_again_chart as drawing
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
# The artist's animal, the ninth refit's, its copy with no knee turned, and the copy with its knees turned again.
ANIMALS = ("original", "belly", "unturned", "again")
COUNTS = ("pairs", "side_by_side", "apart_at_rest")


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    def test_the_motion_chart_is_told_three_animals_each_with_a_colour_of_its_own(self):
        series = drawing.IN_MOTION["series"]
        self.assertEqual([key for key, *_ in series], ["original", "belly", "again"])
        self.assertEqual(len({colour for *_, colour in series}), 3)
        # An animal keeps the colour it has in the ninth refit's chart, and the tenth takes the eighth's there.
        earlier = {key: colour for key, _, _, colour in before.IN_MOTION["series"]}
        for key, _, _, colour in series[:2]:
            self.assertEqual(colour, earlier[key], key)
        self.assertEqual(series[2][3], earlier["knees"])

    def test_every_row_drawn_is_one_the_numbers_have(self):
        self.assertEqual([what for what, *_ in drawing.IN_MOTION["rows"]], ["apart_at_rest", "side_by_side", "pairs"])

    def test_the_ninth_refit_is_named_by_the_knees_it_plays(self):
        # Two of the three lines are one skin: what tells them apart is whose knees it plays.
        names = {key: name for key, name, *_ in drawing.IN_MOTION["series"]}
        self.assertIn("eighth's knees", names["belly"])
        self.assertIn("turned again", names["again"])


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v10" / "refit.json").read_text(encoding="utf-8"))
        cls.ninth = json.loads((REVIEWS / "refit-v9" / "refit.json").read_text(encoding="utf-8"))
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

    def test_they_are_built_on_the_ninth_refit_as_it_stands(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v10")
        self.assertEqual(source["built_on"], "refit-v9")
        self.assertEqual(source["numbers_of_that"], "species/tyrannosaurus-rex/reviews/refit-v9/refit.json")
        self.assertEqual(hashlib.sha256((ROOT / source["numbers_of_that"]).read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(source["model_sha256"], self.ninth["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.ninth["metres_for_one_file_unit"])
        self.assertEqual(self.told["skin"]["triangles"], 29356)

    def test_the_search_is_the_eighth_refits_setting_for_setting(self):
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

    def test_the_artists_animal_and_the_ninth_refits_measure_as_the_ninth_refit_saved_them(self):
        for name in CLIPS:
            for key in ("original", "belly"):
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(self.frames[name][key][what], self.ninth["by_frame"][name][key][what], (name, key, what))

    def test_the_ninth_refit_plays_the_eighth_refits_knees(self):
        for name in CLIPS:
            self.assertEqual(self.ninth["clips"][name]["plays"], self.eighth["turned"][name]["plays"], name)

    def test_at_rest_the_skin_is_the_ninth_refits_point_for_point(self):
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
                    self.assertEqual(len(self.frames[name]["again"][what][side]), count, (name, what, side))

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
        # The ninth refit's own totals, counted again here.
        self.assertEqual(self.told["totals"]["belly"], self.ninth["totals"]["belly"])

    def test_with_no_knee_turned_the_copy_is_the_ninth_refit_where_that_turns_none(self):
        for name in CLIPS:
            if self.ninth["clips"][name]["plays"] == f"{name} · body":
                for what in (*COUNTS, "twice_m3", "bones_room_m", "leg_apart_at_rest"):
                    self.assertEqual(self.frames[name]["unturned"][what], self.frames[name]["belly"][what], (name, what))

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
                saved = self.frames[name]["again"]["turned_deg"][side]
                for frame, (mine, theirs, least) in enumerate(zip(saved, given, needed, strict=True)):
                    self.assertAlmostEqual(mine, theirs, delta=1e-3, msg=(name, side, frame))
                    self.assertGreaterEqual(mine, least - 1e-3)
                    self.assertLessEqual(mine, self.settings["cap_deg"] + 1e-9)

    def test_a_knee_goes_out_just_where_it_is_turned(self):
        for name in CLIPS:
            for side in "LR":
                for angle, went in zip(*(self.frames[name]["again"][what][side] for what in ("turned_deg", "knee_moved_m")), strict=True):
                    self.assertEqual(angle > 0, went > 1e-6, (name, side))
                    # A chord is no longer than its arc: no knee here is a metre from the line between its hip and its ankle.
                    self.assertLess(went, math.radians(angle) + 1e-9)

    def test_a_clip_no_knee_is_turned_in_is_played_and_measured_as_it_was(self):
        for name in CLIPS:
            sides = self.turned[name]["sides"]
            self.assertEqual(self.turned[name]["plays"], f"{name} · knees again" if sides else f"{name} · body")
            self.assertEqual(sorted(sides), sorted(side for side in "LR" if any(self.frames[name]["again"]["turned_deg"][side])))
            if not sides:
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(self.frames[name]["again"][what], self.frames[name]["unturned"][what], (name, what))
                self.assertLess(self.moving[name]["again"]["from_no_knee_turned_m"]["most"], 1e-9)

    def test_what_is_said_of_a_turned_knee_is_what_its_frames_say(self):
        for name in CLIPS:
            for side, said in self.turned[name]["sides"].items():
                theirs, start, after, had = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("original", "unturned", "again", "belly"))
                given = self.frames[name]["again"]["turned_deg"][side]
                self.assertEqual(said["pairs"], {"artists": sum(theirs), "unturned": sum(start), "after": sum(after), "ninth": sum(had)})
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
        built = self.told["totals"]["again"]
        # The trial stands the knees and the built clip plays them from its keys: the same poses but for rounding.
        for what in COUNTS:
            self.assertLessEqual(abs(trial[what] - built[what]), 5 * len(CLIPS), what)
        self.assertAlmostEqual(trial["most_given_deg"], max(max(self.frames[name]["again"]["turned_deg"][side]) for name in CLIPS for side in "LR"), delta=1e-4)

    def test_nothing_but_the_turned_legs_moved(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 1e-3)
        self.assertLess(checks["bend_apart_deg"], 1e-3)
        self.assertLess(checks["foot_skin_apart_m"], 1e-4)
        for name in CLIPS:
            self.assertLess(max(checks["ground"][name].values()), 1e-3, name)

    def test_the_chart_is_drawn_from_these_numbers(self):
        drawn = (REVIEWS / "refit-v10" / "knees.svg").read_text(encoding="utf-8")
        self.assertEqual(chart.figure(self.told, **drawing.IN_MOTION), drawn)


@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEWS / "refit-v10" / "refit.json").read_text(encoding="utf-8"))
        cls.ninth = json.loads((REVIEWS / "refit-v9" / "refit.json").read_text(encoding="utf-8"))
        cls.eighth = json.loads((REVIEWS / "refit-v8" / "refit.json").read_text(encoding="utf-8"))
        cls.moving, cls.frames, cls.trials = cls.told["in_motion"], cls.told["by_frame"], cls.told["trials"]
        cls.totals, cls.turned, cls.caps = cls.told["totals"], cls.told["turned"], cls.told["caps"]
        cls.before = cls.eighth["by_frame"]

    def series(self, name, key, what="apart_at_rest"):
        return self.frames[name][key][what]

    def compared(self, name, what="apart_at_rest", than="belly"):
        """In how many frames of a clip this animal has fewer, more and the same as another, and the most it has more by."""
        pairs = list(zip(self.series(name, "again", what), self.series(name, than, what), strict=True))
        return sum(a < b for a, b in pairs), sum(a > b for a, b in pairs), sum(a == b for a, b in pairs), max(a - b for a, b in pairs)

    def test_knees_found_for_the_shallower_belly_do_not_serve_the_deeper_one(self):
        self.assertEqual(self.totals["belly"]["apart_at_rest"], 2111)
        ninth, artists = self.series("04_Attack", "belly"), self.series("04_Attack", "original")
        self.assertEqual(sum(a > b for a, b in zip(ninth, artists, strict=True)), 18)
        self.assertEqual((max(ninth), ninth.index(max(ninth)), max(artists)), (87, 54, 82))
        # On its own body the eighth refit's worst frame of the attack had 63.
        self.assertEqual(max(self.before["04_Attack"]["knees"]["apart_at_rest"]), 63)

    def test_found_again_the_cap_is_one_step_larger(self):
        tried = self.told["settings"]["caps_tried_deg"]
        self.assertEqual([self.caps[str(cap)]["apart_at_rest"] for cap in tried], [3363, 1898, 1670, 1661, 1649])
        self.assertEqual([self.eighth["caps"][str(cap)]["apart_at_rest"] for cap in tried], [3214, 1885, 1749, 1737, 1737])
        self.assertEqual((self.eighth["settings"]["cap_deg"], self.told["settings"]["cap_deg"]), (16, 24))
        here = [self.caps[str(cap)]["apart_at_rest"] for cap in tried]
        falls = [(a - b) / a for a, b in itertools.pairwise(here)]
        self.assertAlmostEqual(falls[1], 0.120, places=3)
        self.assertLess(falls[2], 0.01)
        # Taken by two points of a percent: with the tenth set at an eighth the rule would have stopped at 16 degrees.
        self.assertLess(falls[1], 0.125)
        there = [self.eighth["caps"][str(cap)]["apart_at_rest"] for cap in tried]
        self.assertAlmostEqual((there[1] - there[2]) / there[1], 0.072, places=3)
        self.assertEqual(max(max(self.series(name, "again", "turned_deg")["R"]) for name in CLIPS), 22.0)

    def test_the_right_knee_goes_farther_in_every_frame_it_is_turned(self):
        for name, frames, was, most_more in (("04_Attack", 55, 55, 8.0), ("03_Run", 26, 24, 7.4)):
            now, then = self.series(name, "again", "turned_deg")["R"], self.before[name]["knees"]["turned_deg"]["R"]
            self.assertEqual((sum(angle > 0 for angle in now), sum(angle > 0 for angle in then)), (frames, was), name)
            self.assertTrue(all(a >= b - 1e-9 for a, b in zip(now, then, strict=True)), name)
            self.assertEqual(sum(a > b + 1e-9 for a, b in zip(now, then, strict=True)), frames, name)
            self.assertAlmostEqual(max(a - b for a, b in zip(now, then, strict=True)), most_more, places=1, msg=name)
            self.assertEqual((max(now), max(then)), (22.0, 16.0), name)
        for name, mean, was, goes, went in (("04_Attack", 16.4, 12.3, 0.30, 0.24), ("03_Run", 11.3, 8.6, 0.32, 0.23)):
            one, other = self.turned[name]["sides"]["R"], self.eighth["turned"][name]["sides"]["R"]
            self.assertAlmostEqual(one["mean_deg_where_turned"], mean, places=1, msg=name)
            self.assertAlmostEqual(other["mean_deg_where_turned"], was, places=1, msg=name)
            self.assertAlmostEqual(one["knee_moved_m"]["most"], goes, places=2, msg=name)
            self.assertAlmostEqual(other["knee_moved_m"]["most"], went, places=2, msg=name)
        built, earlier = self.trials["no knee turned more than 24°"], self.eighth["trials"]["no knee turned more than 16°"]
        self.assertAlmostEqual(built["most_change_a_frame_deg"], 3.1, places=1)
        self.assertAlmostEqual(earlier["most_change_a_frame_deg"], 2.3, places=1)

    def test_the_left_knee_is_not_turned_because_its_leg_has_no_meeting_to_steer_by(self):
        for name in CLIPS:
            self.assertEqual(sum(self.series(name, "unturned", "leg_apart_at_rest")["L"]), 0, name)
            self.assertEqual(max(self.series(name, "again", "turned_deg")["L"]), 0.0, name)
            self.assertEqual(sum(self.series(name, "again", "leg_apart_at_rest")["L"]), 0, name)
            self.assertNotIn("L", self.turned[name]["sides"], name)
        # On the eighth refit's body the left leg met the body in two frames of the run, and the left knee was turned for them.
        was = self.before["03_Run"]["shared"]["leg_apart_at_rest"]["L"]
        self.assertEqual({frame: count for frame, count in enumerate(was) if count}, {14: 8, 15: 9})
        turned = self.before["03_Run"]["knees"]["turned_deg"]["L"]
        self.assertEqual((sum(angle > 0 for angle in turned), max(turned)), (14, 12.0))
        # Played on the deeper belly that turn makes meetings where no turn makes none.
        ninth = self.series("03_Run", "belly", "leg_apart_at_rest")["L"]
        self.assertEqual({frame: count for frame, count in enumerate(ninth) if count}, {15: 5})

    def test_the_two_skins_with_no_knee_turned_in_the_frames_the_left_leg_was_looked_at(self):
        table = {14: ((159, 6, 43, 8), (169, 2, 64, 0)), 15: ((155, 6, 42, 9), (148, 7, 40, 0))}
        for frame, (seventh, ninth) in table.items():
            was, now = self.before["03_Run"]["shared"], self.frames["03_Run"]["unturned"]
            self.assertEqual((was["pairs"][frame], was["side_by_side"][frame], was["apart_at_rest"][frame], was["leg_apart_at_rest"]["L"][frame]), seventh, frame)
            self.assertEqual((now["pairs"][frame], now["side_by_side"][frame], now["apart_at_rest"][frame], now["leg_apart_at_rest"]["L"][frame]), ninth, frame)
            # The size shows no cost of leaving the left knee: the whole skin holds the same twice to a hundredth of a litre.
            self.assertAlmostEqual(self.series("03_Run", "again", "twice_m3")[frame] * 1000, self.series("03_Run", "belly", "twice_m3")[frame] * 1000, places=2)
        self.assertEqual([round(self.series("03_Run", "again", "twice_m3")[frame] * 1000, 2) for frame in (14, 15)], [0.23, 0.37])
        # The deeper belly takes in more of the legs with no knee turned.
        self.assertAlmostEqual(self.moving["03_Run"]["unturned"]["twice_m3"]["most"] * 1000, 3.0, places=1)
        self.assertAlmostEqual(self.eighth["in_motion"]["03_Run"]["shared"]["twice_m3"]["most"] * 1000, 2.0, places=1)

    def test_in_the_attack_the_legs_meet_the_body_less_than_the_artists_in_all_but_one_frame(self):
        mean = {key: self.moving["04_Attack"][key]["crossing"]["apart_at_rest"]["mean"] for key in ANIMALS}
        self.assertEqual({key: round(value, 1) for key, value in mean.items()}, {"original": 24.1, "belly": 21.1, "unturned": 43.7, "again": 16.8})
        now, ninth, artists = (self.series("04_Attack", key) for key in ("again", "belly", "original"))
        self.assertEqual((now[54], ninth[54], max(now)), (51, 87, 51))
        self.assertEqual(self.compared("04_Attack"), (43, 1, 52, 1))
        self.assertEqual([frame for frame, (a, b) in enumerate(zip(now, artists, strict=True)) if a > b], [30])
        self.assertGreater(self.series("04_Attack", "again", "turned_deg")["R"][30], 0)

    def test_by_size_the_attack_is_the_clearest_gain(self):
        twice = {key: self.moving["04_Attack"][key]["twice_m3"] for key in ANIMALS}
        self.assertEqual({key: round(value["most"] * 1000, 1) for key, value in twice.items()}, {"original": 7.6, "belly": 2.8, "unturned": 27.1, "again": 2.0})
        self.assertEqual((round(twice["again"]["mean"] * 1000, 2), round(twice["belly"]["mean"] * 1000, 2)), (0.26, 0.58))
        now, ninth = self.series("04_Attack", "again", "twice_m3"), self.series("04_Attack", "belly", "twice_m3")
        # Less by more than five thousandths of a litre in 42 frames, and never more by one thousandth.
        self.assertEqual(sum(a < b - 5e-6 for a, b in zip(now, ninth, strict=True)), 42)
        self.assertLess(max(a - b for a, b in zip(now, ninth, strict=True)) * 1000, 0.001)
        self.assertAlmostEqual(min(a - b for a, b in zip(now, ninth, strict=True)) * 1000, -1.7, places=1)
        summed = {key: sum(sum(self.series(name, key, "twice_m3")) for name in CLIPS) * 1000 for key in ANIMALS}
        self.assertEqual({key: round(value, 1) for key, value in summed.items()}, {"original": 174.8, "belly": 69.8, "unturned": 661.9, "again": 38.7})

    def test_in_the_run_it_is_better_by_some_counts_and_worse_by_others(self):
        now, ninth, artists = (self.series("03_Run", key) for key in ("again", "belly", "original"))
        self.assertEqual((sum(ninth), sum(now), max(ninth), max(now)), (83, 59, 23, 19))
        self.assertEqual([sum(count > 0 for count in one) for one in (now, ninth, artists)], [10, 6, 5])
        for frame in (14, 16, 17, 18):
            self.assertEqual((now[frame], ninth[frame]), (2, 0), frame)
        # Those frames are given more than they need, and the leg meets the body again a few degrees on.
        sweep = self.told["sweep"]
        one = sweep["clips"]["03_Run"]["R"]
        cap = self.told["settings"]["cap_deg"] // self.told["settings"]["step_deg"] + 1
        for frame in (14, 16, 17, 18):
            row = one["frames"].index(frame)
            needs = sweep["angles_deg"][knee.least(one["left"][row][:cap], one["allowed"][row])]
            given = self.series("03_Run", "again", "turned_deg")["R"][frame]
            self.assertTrue(6 <= needs <= 10 and 12.0 <= given <= 20.0, (frame, needs, given))
            self.assertEqual(one["left"][row][sweep["angles_deg"].index(needs)], 0, frame)
        pairs = {key: round(self.moving["03_Run"][key]["crossing"]["pairs"]["mean"], 1) for key in ANIMALS}
        self.assertEqual(pairs, {"original": 120.9, "belly": 87.7, "unturned": 102.7, "again": 88.7})
        self.assertEqual({key: round(self.moving["03_Run"][key]["twice_m3"]["most"] * 1000, 1) for key in ("belly", "again")}, {"belly": 0.4, "again": 0.4})
        self.assertEqual(self.turned["03_Run"]["sides"]["R"]["frames_still_over_the_artists"], 7)
        over = [(a, b) for a, b in zip(now, artists, strict=True) if a > b]
        self.assertEqual((sum(b > 0 for _, b in over), sum(b == 0 and a == 2 for a, b in over)), (2, 5))

    def test_every_pair_counted_it_crosses_itself_a_little_less(self):
        self.assertEqual((self.totals["again"]["pairs"], self.totals["belly"]["pairs"], self.totals["original"]["pairs"]), (22904, 23179, 31219))
        frames = sum(CLIPS.values())
        self.assertEqual([round(self.totals[key]["pairs"] / frames, 1) for key in ("again", "belly", "original")], [58.9, 59.6, 80.3])
        self.assertEqual(self.compared("04_Attack", "pairs")[:2] + self.compared("04_Attack", "pairs")[3:], (36, 12, 6))
        self.assertEqual(self.compared("03_Run", "pairs")[:2] + self.compared("03_Run", "pairs")[3:], (8, 14, 16))
        within = {key: sum(sum(a <= b for a, b in zip(self.series(name, key, "pairs"), self.series(name, "original", "pairs"), strict=True)) for name in CLIPS) for key in ("again", "belly")}
        self.assertEqual(within, {"again": 383, "belly": 381})
        self.assertEqual((self.totals["again"]["side_by_side"], self.totals["belly"]["side_by_side"]), (538, 610))
        # Every pair can be set beside the eighth refit's on its own body. A meeting cannot: the rest skin it is told by has moved.
        self.assertEqual(self.eighth["totals"]["knees"], {"pairs": 23334, "side_by_side": 492, "apart_at_rest": 1885})
        self.assertEqual((self.totals["again"]["apart_at_rest"], self.totals["original"]["apart_at_rest"]), (1670, 2350))

    def test_the_bones_have_a_little_more_room(self):
        room = {(name, key, side): self.moving[name][key]["bones_room_m"][side] for name in CLIPS for key in ("unturned", "belly", "again") for side in "LR"}
        self.assertEqual([round(room["04_Attack", key, "R"]["least"] * 100, 1) for key in ("unturned", "belly", "again")], [2.1, 17.4, 19.6])
        self.assertEqual([round(room["03_Run", key, "R"]["least"] * 100, 1) for key in ("unturned", "belly", "again")], [13.0, 20.7, 21.0])
        self.assertEqual(sum(value < 0.08 for value in self.series("04_Attack", "unturned", "bones_room_m")["R"]), 20)
        for name in CLIPS:
            # The left knee is not turned, so its leg's bones are where no turn has them, and as near the trunk's as the eighth refit's turn left them.
            self.assertEqual(room[name, "again", "L"], room[name, "unturned", "L"], name)
            self.assertEqual((room[name, "again", "L"]["least"], room[name, "again", "L"]["at_least"]), (room[name, "belly", "L"]["least"], room[name, "belly", "L"]["at_least"]), name)
        self.assertEqual(round(room["03_Run", "again", "L"]["least"] * 100, 1), 7.7)
        self.assertEqual([round(room["03_Run", key, "L"]["mean"] * 100, 1) for key in ("again", "belly")], [18.2, 21.0])
        # The bones do not know how deep the belly is: with no knee turned they are the eighth refit's before its turn.
        tightest = self.told["tightest"]
        self.assertEqual((tightest["clip"], tightest["side"]), ("04_Attack", "R"))
        self.assertEqual(tightest["bones_room_m"], self.eighth["tightest"]["bones_room_m"])

    def test_what_it_leaves_alone(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 5e-5)
        self.assertLess(checks["bend_apart_deg"], 7e-5)
        self.assertLess(checks["foot_skin_apart_m"], 7e-6)
        self.assertEqual(self.told["at_rest"]["moved_m"], 0.0)
        for name in ("01_Idle", "02_Walk"):
            for what in COUNTS:
                self.assertEqual(self.series(name, "again", what), self.series(name, "belly", what), (name, what))

    def test_the_bones_are_covered_as_the_ninth_refit_covers_them_to_within_millimetres(self):
        def most(told, key, region):
            return max(told["in_motion"][name][key]["bones_farthest_surely_outside_m"][region] for name in CLIPS)

        self.assertEqual([round(most(told, key, "Shank") * 100, 1) for told, key in ((self.ninth, "belly"), (self.told, "again"))], [5.0, 5.3])
        self.assertEqual([round(most(told, key, "MT") * 100, 1) for told, key in ((self.ninth, "belly"), (self.told, "again"))], [3.1, 3.4])
        self.assertEqual(most(self.told, "again", "Thigh"), 0.0)
        self.assertAlmostEqual(self.moving["03_Run"]["again"]["bones_farthest_surely_outside_m"]["Torso"], 0.144, places=3)
        for region in ("Head", "Neck", "Torso", "Tail", "Humeral", "Forearm", "Hand", "Pes"):
            self.assertEqual(most(self.told, "again", region), most(self.ninth, "belly", region), region)

    def test_the_attack_still_cannot_be_cleared_this_way(self):
        near, far = self.trials["to none at all, no more than 24°"], self.trials["to none at all, no more than 40°"]
        self.assertEqual((near["apart_at_rest"], round(near["knee_moved_m"] * 100)), (1154, 37))
        self.assertEqual((far["apart_at_rest"], round(far["knee_moved_m"] * 100)), (540, 59))
        rows = [left for sides in self.told["sweep"]["clips"].values() for one in sides.values() for left in one["left"]]
        self.assertEqual((len(rows), sum(min(left) > 0 for left in rows)), (57, 41))

    def test_every_frame_tried_is_the_right_legs_and_all_but_two_come_down_within_the_cap(self):
        def reach(told):
            cap = told["settings"]["cap_deg"] // told["settings"]["step_deg"] + 1
            rows = [(allowed, left) for sides in told["sweep"]["clips"].values() for one in sides.values() for allowed, left in zip(one["allowed"], one["left"], strict=True)]
            within = sum(min(left[:cap]) <= allowed for allowed, left in rows)
            beyond = sum(min(left[:cap]) > allowed >= min(left) for allowed, left in rows)
            return len(rows), within, beyond, len(rows) - within - beyond

        self.assertEqual(reach(self.told), (57, 55, 2, 0))
        self.assertEqual(reach(self.eighth), (57, 49, 7, 1))
        tried = {(name, side): len(one["frames"]) for name, sides in self.told["sweep"]["clips"].items() for side, one in sides.items()}
        self.assertEqual(tried, {("03_Run", "R"): 14, ("04_Attack", "R"): 43})

    def test_a_frame_is_held_to_what_the_eighth_refit_held_it_to(self):
        for name in CLIPS:
            self.assertEqual(self.series(name, "original", "leg_apart_at_rest"), self.before[name]["original"]["leg_apart_at_rest"], name)

    def test_the_rows_of_the_table_of_the_sweep(self):
        rows = {
            ("03_Run", 9): (7, [27, 25, 17, 12, 10, 3, 0, 0, 0], 18, 20.9, 14.0),
            ("03_Run", 13): (1, [74, 70, 40, 28, 20, 16, 16, 3, 0], 20, 21.7, 15.4),
            ("03_Run", 18): (0, [41, 19, 0, 2, 3, 1, 0, 0, 0], 6, 12.0, 10.0),
            ("04_Attack", 54): (81, [114, 100, 94, 96, 48, 47, 41, 17, 16], 16, 16.9, 14.0),
            ("04_Attack", 68): (71, [102, 95, 92, 58, 45, 43, 35, 16, 17], 12, 19.7, 14.6),
        }
        sweep, shown = self.told["sweep"], [0, 4, 8, 12, 16, 20, 24, 32, 40]
        cap = self.told["settings"]["cap_deg"] // self.told["settings"]["step_deg"] + 1
        for (name, frame), (allowed, left, needs, given, was) in rows.items():
            one = sweep["clips"][name]["R"]
            row = one["frames"].index(frame)
            self.assertEqual(one["allowed"][row], allowed, (name, frame))
            self.assertEqual([one["left"][row][sweep["angles_deg"].index(angle)] for angle in shown], left, (name, frame))
            self.assertEqual(sweep["angles_deg"][knee.least(one["left"][row][:cap], allowed)], needs, (name, frame))
            self.assertAlmostEqual(self.series(name, "again", "turned_deg")["R"][frame], given, places=1, msg=(name, frame))
            self.assertAlmostEqual(self.before[name]["knees"]["turned_deg"]["R"][frame], was, places=1, msg=(name, frame))

    def test_what_else_was_tried(self):
        built = self.trials["no knee turned more than 24°"]
        self.assertEqual((built["pairs"], built["apart_at_rest"], self.totals["again"]["pairs"], self.totals["again"]["apart_at_rest"]), (22912, 1670, 22904, 1670))
        slow, alone = self.trials["eased over twice as many frames"], self.trials["each frame its own angle"]
        self.assertEqual((slow["apart_at_rest"], slow["frames_turned"], round(slow["most_change_a_frame_deg"], 1)), (1583, 96, 1.7))
        self.assertEqual((alone["apart_at_rest"], alone["frames_turned"], alone["most_change_a_frame_deg"]), (1985, 57, 22.0))
        self.assertEqual(built["frames_turned"], 81)
        # At the eighth refit's cap this body would still do better than with the eighth refit's knees, a knee about as far out.
        same = self.trials["no knee turned more than 16°"]
        self.assertLess(same["apart_at_rest"], self.totals["belly"]["apart_at_rest"])
        self.assertAlmostEqual(same["knee_moved_m"], self.eighth["trials"]["no knee turned more than 16°"]["knee_moved_m"], delta=0.01)

    def test_the_keys_written_anew(self):
        sides = [self.turned[name]["sides"]["R"] for name in ("03_Run", "04_Attack")]
        self.assertEqual([(one["keyed_anew"], one["keys"]) for one in sides], [(53, 58), (111, 193)])
        self.assertEqual([(one["frames_over_the_artists"], one["frames_still_over_the_artists"]) for one in sides], [(14, 7), (43, 1)])
        self.assertEqual([one["pairs"] for one in sides], [{"artists": 35, "unturned": 567, "after": 59, "ninth": 78}, {"artists": 2315, "unturned": 4199, "after": 1611, "ninth": 2028}])
        self.assertAlmostEqual(max(self.moving[name]["again"]["from_no_knee_turned_m"]["most"] for name in CLIPS), 0.459, places=3)


if __name__ == "__main__":
    unittest.main()
