"""The refitted adult's knees turned with its thighs held to the artist's reach: the saved numbers.

The search is the eighth refit's and its arithmetic is tested there, on
made-up legs, the limit's with it. These tests read the numbers saved
beside the review page. They check that those numbers agree with each
other, with the two charts drawn from them, with the twelfth refit's and
with what the knee-turn study measured of the same animals, not that the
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
    import numpy as np
    import refit_knee_maths as knee
    import refit_knees_flank_chart as before
    import refit_knees_held_chart as drawing
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
# The artist's animal, the twelfth refit's, its copy with no knee turned, and the copy with its knees turned and its thighs held.
ANIMALS = ("original", "third", "unturned", "held")
REVIEW = REVIEWS / "refit-v13"
COUNTS = ("pairs", "side_by_side", "apart_at_rest")
# What a job that holds its thighs says of its settings beyond what every job says.
HELD = ("held_to", "held_to_deg", "held_to_at", "hold_slack_deg", "holds_tried_deg", "cap_before_deg")
UNHELD = "no thigh held, no knee turned more than 24°"
BY_CLIP = "held in each clip to the artist's most in that clip"


def read(folder, name="refit.json"):
    return json.loads((REVIEWS / folder / name).read_text(encoding="utf-8"))


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    def test_both_charts_are_told_three_animals_each_with_a_colour_of_its_own(self):
        for told in (drawing.IN_MOTION, drawing.HELD):
            series = told["series"]
            self.assertEqual([key for key, *_ in series], ["original", "third", "held"])
            self.assertEqual(len({colour for *_, colour in series}), 3)
        # An animal keeps the colour it has in the twelfth refit's chart, and the thirteenth takes the eleventh's there.
        earlier = {key: colour for key, _, _, colour in before.IN_MOTION["series"]}
        mine = {key: colour for key, _, _, colour in drawing.SERIES}
        self.assertEqual((mine["original"], mine["third"], mine["held"]), (earlier["original"], earlier["third"], earlier["flank"]))

    def test_every_row_drawn_is_one_the_numbers_have(self):
        self.assertEqual([what for what, *_ in drawing.IN_MOTION["rows"]], ["apart_at_rest", "side_by_side", "pairs"])
        self.assertEqual([what for what, *_ in drawing.HELD["rows"]], ["thigh_out_deg", "leg_apart_at_rest"])

    def test_two_of_the_three_lines_are_one_skin_and_are_named_by_what_tells_them_apart(self):
        names = {key: name for key, name, *_ in drawing.SERIES}
        self.assertIn("a third time", names["third"])
        self.assertIn("held", names["held"])

    def test_the_second_chart_is_given_the_right_legs_numbers(self):
        made = {"by_frame": {"A clip": {"frames": [0, 1]} | {key: {"thigh_out_deg": {"L": [9.0, 9.5], "R": [1.0, 2.0]}, "leg_apart_at_rest": {"L": [7, 7], "R": [0, 3]}, "pairs": [5, 6]} for key in ("original", "third", "held", "unturned")}}}
        shaped = drawing.shaped(made)["by_frame"]["A clip"]
        self.assertEqual(sorted(shaped), ["frames", "held", "original", "third"])
        self.assertEqual(shaped["held"], {"thigh_out_deg": [1.0, 2.0], "leg_apart_at_rest": [0, 3]})
        self.assertEqual(shaped["frames"], [0, 1])
        # What it is given is a copy: the numbers are not written over.
        shaped["held"]["thigh_out_deg"][0] = 99.0
        self.assertEqual(made["by_frame"]["A clip"]["held"]["thigh_out_deg"]["R"][0], 1.0)

    def test_a_number_less_than_nothing_is_refused_and_not_drawn_as_its_size(self):
        made = {"by_frame": {"A clip": {"frames": [0]} | {key: {"thigh_out_deg": {"L": [1.0], "R": [-0.5]}, "leg_apart_at_rest": {"L": [0], "R": [0]}} for key in ("original", "third", "held")}}}
        with self.assertRaises(ValueError):
            drawing.shaped(made)


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told, cls.twelfth, cls.eighth = read("refit-v13"), read("refit-v12"), read("refit-v8")
        cls.turn = read("knee-turn-v1", "turn.json")
        cls.moving, cls.frames, cls.settings = cls.told["in_motion"], cls.told["by_frame"], cls.told["settings"]
        cls.sweep, cls.turned, cls.trials = cls.told["sweep"], cls.told["turned"], cls.told["trials"]
        cls.limit = cls.settings["held_to_deg"]

    def planned(self, name, side):
        """What each frame of a clip needs and is given for one knee, worked out again from the saved sweep and what the limit leaves."""
        angles, cap, step = self.sweep["angles_deg"], self.settings["cap_deg"], self.settings["step_deg"]
        room = self.frames[name]["held"]["turn_left_by_the_hold_deg"][side]
        needed = [0.0] * CLIPS[name]
        one = self.sweep["clips"][name].get(side)
        if one:
            for frame, allowed, left in zip(one["frames"], one["allowed"], one["left"], strict=True):
                needed[frame] = float(angles[knee.least(left[: int(min(cap, room[frame]) // step) + 1], allowed)])
        return needed, np.minimum(knee.eased(needed, self.settings["ease_frames"], self.turned[name]["comes_round"]), room)

    def test_they_are_built_on_the_twelfth_refit_as_it_stands(self):
        source = self.told["source"]
        self.assertEqual(self.told["version"], "refit-v13")
        self.assertEqual(source["built_on"], "refit-v12")
        self.assertEqual(source["numbers_of_that"], "species/tyrannosaurus-rex/reviews/refit-v12/refit.json")
        self.assertEqual(hashlib.sha256((ROOT / source["numbers_of_that"]).read_bytes()).hexdigest(), source["numbers_sha256"])
        self.assertEqual(source["model_sha256"], self.twelfth["source"]["model_sha256"])
        self.assertEqual(self.told["metres_for_one_file_unit"], self.twelfth["metres_for_one_file_unit"])
        self.assertEqual(self.told["skin"], self.twelfth["skin"])

    def test_the_search_is_the_eighth_refits_setting_for_setting_and_holds_its_thighs_besides(self):
        mine, theirs = self.settings, self.eighth["settings"]
        self.assertEqual(sorted(mine), sorted([*theirs, *HELD]))
        for what in theirs:
            if what != "cap_deg":
                self.assertEqual(mine[what], theirs[what], what)
        self.assertEqual(self.sweep["angles_deg"], self.eighth["sweep"]["angles_deg"])
        self.assertIn(mine["cap_deg"], mine["caps_tried_deg"])
        self.assertEqual((mine["held_to"], mine["cap_before_deg"]), ("original", self.twelfth["settings"]["cap_deg"]))
        # No earlier search says anything of a hold: it had none.
        for other in (self.eighth, read("refit-v10"), self.twelfth):
            self.assertFalse(set(HELD) & set(other["settings"]), other["version"])
            self.assertNotIn("thigh_out_deg", other["by_frame"]["03_Run"]["original"])

    def test_the_numbers_say_of_themselves_what_the_eighth_refits_do_heading_for_heading(self):
        self.assertEqual(sorted(self.told["about"]), sorted(self.eighth["about"]))
        self.assertEqual(self.told["about"]["units"], self.eighth["about"]["units"])
        for what in ("method", "settings", "trials"):
            # What every search says, and then what a held one adds.
            self.assertTrue(self.told["about"][what].startswith(self.eighth["about"][what]), what)
            self.assertIn("held_to_deg", self.told["about"][what], what)
        for key in ANIMALS:
            self.assertIn(f"{key} is", self.told["about"]["animals"], key)
        for what in ("thigh_out_past_the_hold_deg", "thigh_out_past_the_hold_at_quarter_frames_deg"):
            self.assertIn(what, self.told["about"]["checks"])
        for what in ("thigh_out_deg", "frames_held", "frames_needing_more_than_the_hold_leaves", "given_were_no_thigh_held_deg"):
            self.assertIn(what, self.told["about"]["turned"])

    def test_the_artists_animal_and_the_twelfth_refits_measure_as_the_twelfth_refit_saved_them(self):
        for name in CLIPS:
            for key in ("original", "third"):
                for what in (*COUNTS, "twice_m3", "leg_apart_at_rest"):
                    self.assertEqual(self.frames[name][key][what], self.twelfth["by_frame"][name][key][what], (name, key, what))
            self.assertEqual(self.frames[name]["third"]["bones_room_m"], self.twelfth["by_frame"][name]["third"]["bones_room_m"], name)

    def test_the_copy_with_no_knee_turned_is_the_twelfth_refits_copy_with_none(self):
        # Both searches start from one animal: the eleventh refit's skin playing the second refit's clips.
        for name in CLIPS:
            for what in (*COUNTS, "twice_m3", "leg_apart_at_rest", "bones_room_m"):
                self.assertEqual(self.frames[name]["unturned"][what], self.twelfth["by_frame"][name]["unturned"][what], (name, what))
        self.assertEqual(self.sweep, self.twelfth["sweep"])
        self.assertEqual(self.told["tightest"], self.twelfth["tightest"])

    def test_the_twelfth_refit_plays_its_own_knees(self):
        for name in CLIPS:
            sides = self.twelfth["turned"][name]["sides"]
            self.assertEqual(self.twelfth["turned"][name]["plays"], f"{name} · knees flank" if sides else f"{name} · body")

    def test_at_rest_the_skin_is_the_twelfth_refits_point_for_point(self):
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
                    self.assertEqual(len(self.frames[name][key]["thigh_out_deg"][side]), count, (name, key, side))
                    if key != "original":
                        self.assertEqual(len(self.frames[name][key]["bones_room_m"][side]), count, (name, key, side))
            for side in "LR":
                for what in ("turned_deg", "knee_moved_m", "turn_left_by_the_hold_deg"):
                    self.assertEqual(len(self.frames[name]["held"][what][side]), count, (name, what, side))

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
        # The twelfth refit's own totals, counted again here.
        for key in ("original", "third", "unturned"):
            self.assertEqual(self.told["totals"][key], self.twelfth["totals"][key], key)

    def test_the_limit_is_the_most_the_artists_animal_holds_a_thigh_out_in_any_frame(self):
        most, where = max((value, (name, side, frame)) for name in CLIPS for side in "LR" for frame, value in enumerate(self.frames[name]["original"]["thigh_out_deg"][side]))
        self.assertEqual(self.limit, most)
        at = self.settings["held_to_at"]
        self.assertEqual((at["clip"], at["side"], at["frame"]), where)
        self.assertGreater(self.settings["hold_slack_deg"], 0)
        self.assertLessEqual(self.settings["hold_slack_deg"], 1e-3)

    def test_how_far_a_thigh_stands_out_is_what_the_knee_turn_study_measured(self):
        # That study read the same three stances off the same study by its own arithmetic: shared there is a refit with no knee turned.
        for name in CLIPS:
            for mine, theirs in (("original", "original"), ("third", "third"), ("unturned", "shared")):
                for side in "LR":
                    here, there = self.frames[name][mine]["thigh_out_deg"][side], self.turn["by_frame"][name][theirs]["abduction_deg"][side]
                    for frame, (a, b) in enumerate(zip(here, there, strict=True)):
                        self.assertAlmostEqual(a, b, delta=2e-3, msg=(name, mine, side, frame))

    def test_a_knee_is_tried_in_every_frame_its_leg_meets_the_body_and_in_no_other(self):
        for name in CLIPS:
            for side in "LR":
                mine, theirs = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("unturned", "original"))
                one = self.sweep["clips"][name].get(side, {"frames": [], "allowed": [], "left": []})
                self.assertEqual(one["frames"], [frame for frame, count in enumerate(mine) if count], (name, side))
                self.assertEqual(one["allowed"], [theirs[frame] for frame in one["frames"]])
                for frame, left in zip(one["frames"], one["left"], strict=True):
                    self.assertEqual(len(left), len(self.sweep["angles_deg"]))
                    self.assertEqual(left[0], mine[frame], (name, side, frame))

    def test_each_frame_is_given_what_the_sweep_the_limit_and_the_easing_say(self):
        for name in CLIPS:
            for side in "LR":
                needed, given = self.planned(name, side)
                saved, room = self.frames[name]["held"]["turned_deg"][side], self.frames[name]["held"]["turn_left_by_the_hold_deg"][side]
                for frame, (mine, theirs, least, left) in enumerate(zip(saved, given, needed, room, strict=True)):
                    self.assertAlmostEqual(mine, theirs, delta=1e-3, msg=(name, side, frame))
                    self.assertGreaterEqual(mine, least - 1e-3)
                    self.assertLessEqual(mine, self.settings["cap_deg"] + 1e-9)
                    self.assertLessEqual(mine, left + 1e-3, (name, side, frame))

    def test_what_the_limit_leaves_a_frame_is_all_of_a_turn_some_of_it_or_none(self):
        farthest = self.settings["farthest_tried_deg"]
        for name in CLIPS:
            for side in "LR":
                room, out = self.frames[name]["held"]["turn_left_by_the_hold_deg"][side], self.frames[name]["unturned"]["thigh_out_deg"][side]
                for frame, (left, stands) in enumerate(zip(room, out, strict=True)):
                    self.assertTrue(0 <= left <= farthest, (name, side, frame))
                    if stands > self.limit:
                        # A thigh already past the limit may not be turned at all.
                        self.assertEqual(left, 0.0, (name, side, frame))

    def test_no_turned_knee_leaves_its_thigh_past_the_limit(self):
        slack = self.settings["hold_slack_deg"]
        for name in CLIPS:
            for side in "LR":
                held, unturned, given = (self.frames[name][key][what][side] for key, what in (("held", "thigh_out_deg"), ("unturned", "thigh_out_deg"), ("held", "turned_deg")))
                for frame, (after, start, angle) in enumerate(zip(held, unturned, given, strict=True)):
                    if angle > 0:
                        self.assertLessEqual(after, self.limit + slack + 1e-3, (name, side, frame))
                        # Outward is outward: the turn takes the thigh farther from the body, never nearer.
                        self.assertGreater(after, start, (name, side, frame))
                    else:
                        self.assertAlmostEqual(after, start, delta=2e-3, msg=(name, side, frame))
        checks = self.told["checks"]
        self.assertLessEqual(checks["thigh_out_past_the_hold_deg"], slack)
        self.assertLessEqual(checks["thigh_out_past_the_hold_at_quarter_frames_deg"], slack)

    def test_a_knee_goes_out_just_where_it_is_turned(self):
        for name in CLIPS:
            for side in "LR":
                for angle, went in zip(*(self.frames[name]["held"][what][side] for what in ("turned_deg", "knee_moved_m")), strict=True):
                    self.assertEqual(angle > 0, went > 1e-6, (name, side))
                    # A chord is no longer than its arc: no knee here is a metre from the line between its hip and its ankle.
                    self.assertLess(went, math.radians(angle) + 1e-9)

    def test_a_clip_no_knee_is_turned_in_is_played_and_measured_as_it_was(self):
        for name in CLIPS:
            sides = self.turned[name]["sides"]
            self.assertEqual(self.turned[name]["plays"], f"{name} · knees held" if sides else f"{name} · body")
            self.assertEqual(sorted(sides), sorted(side for side in "LR" if any(self.frames[name]["held"]["turned_deg"][side])))
            if not sides:
                for what in (*COUNTS, "twice_m3"):
                    self.assertEqual(self.frames[name]["held"][what], self.frames[name]["unturned"][what], (name, what))
                self.assertLess(self.moving[name]["held"]["from_no_knee_turned_m"]["most"], 1e-9)

    def test_what_is_said_of_a_turned_knee_is_what_its_frames_say(self):
        for name, count in CLIPS.items():
            for side, said in self.turned[name]["sides"].items():
                theirs, start, after, had = (self.frames[name][key]["leg_apart_at_rest"][side] for key in ("original", "unturned", "held", "third"))
                given, room = self.frames[name]["held"]["turned_deg"][side], self.frames[name]["held"]["turn_left_by_the_hold_deg"][side]
                self.assertEqual(said["pairs"], {"artists": sum(theirs), "unturned": sum(start), "after": sum(after), "twelfth": sum(had)})
                self.assertEqual(said["frames_over_the_artists"], sum(a > b for a, b in zip(start, theirs, strict=True)))
                self.assertEqual(said["frames_still_over_the_artists"], sum(a > b for a, b in zip(after, theirs, strict=True)))
                self.assertEqual(said["frames_turned"], sum(angle > 0 for angle in given))
                self.assertAlmostEqual(said["given_deg"]["most"], max(given), delta=1e-4)
                self.assertLessEqual(said["keyed_anew"], said["keys"])
                for who, key in (("artists", "original"), ("unturned", "unturned"), ("after", "held"), ("twelfth", "third")):
                    series, found = self.frames[name][key]["thigh_out_deg"][side], said["thigh_out_deg"][who]
                    self.assertEqual((found["least"], found["most"], found["at_most"]), (min(series), max(series), series.index(max(series))), (name, side, who))
                # A frame is held where its knee is turned as far as the limit leaves it. Saved numbers are rounded, so a frame on the edge may fall either way.
                surely = sum(angle > 0 and angle >= left + 1e-3 for angle, left in zip(given, room, strict=True))
                maybe = sum(angle > 0 and angle >= left - 1e-3 for angle, left in zip(given, room, strict=True))
                self.assertTrue(surely <= said["frames_held"] <= maybe, (name, side))
                self.assertLessEqual(said["frames_needing_more_than_the_hold_leaves"], count)

    def test_were_no_thigh_held_the_frames_would_be_given_what_the_twelfth_refit_gave_them(self):
        for name in CLIPS:
            for side, said in self.turned[name]["sides"].items():
                theirs = self.twelfth["by_frame"][name]["third"]["turned_deg"][side]
                self.assertAlmostEqual(said["given_were_no_thigh_held_deg"]["most"], max(theirs), delta=1e-3, msg=(name, side))
                self.assertAlmostEqual(said["given_were_no_thigh_held_deg"]["mean"], sum(theirs) / len(theirs), delta=1e-3, msg=(name, side))
                for mine, free in zip(self.frames[name]["held"]["turned_deg"][side], theirs, strict=True):
                    # Held, no frame is given more than it was given free.
                    self.assertLessEqual(mine, free + 1e-3, (name, side))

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
        built = self.told["totals"]["held"]
        # The trial stands the knees and the built clip plays them from its keys: the same poses but for rounding.
        for what in COUNTS:
            self.assertLessEqual(abs(trial[what] - built[what]), 5 * len(CLIPS), what)
        self.assertAlmostEqual(trial["most_given_deg"], max(max(self.frames[name]["held"]["turned_deg"][side]) for name in CLIPS for side in "LR"), delta=1e-4)
        self.assertEqual(trial["held_to_deg"], self.limit)

    def test_with_no_thigh_held_the_search_is_the_twelfth_refits_again(self):
        here, there = self.trials[UNHELD], self.twelfth["caps"]["24"]
        for what in (*COUNTS, "frames_turned", "knee_moved_m", "bones_room_m"):
            self.assertEqual(here[what], there[what], what)
        self.assertEqual(here["most_given_deg"], there["most_deg"])
        self.assertIsNone(here["held_to_deg"])

    def test_no_trial_that_holds_a_thigh_lets_one_past_its_limit(self):
        tried = {f"held to {limit}°": float(limit) for limit in self.settings["holds_tried_deg"]}
        self.assertLessEqual(set(tried) | {UNHELD, BY_CLIP}, set(self.trials))
        for label, limit in tried.items():
            self.assertEqual(self.trials[label]["held_to_deg"], limit, label)
            self.assertLessEqual(self.trials[label]["most_out_deg"], limit + 1e-3, label)
            self.assertEqual(self.trials[label]["cap_deg"], self.settings["cap_deg"], label)
        by_clip = self.trials[BY_CLIP]["held_to_deg"]
        for name in CLIPS:
            self.assertEqual(by_clip[name], max(max(self.frames[name]["original"]["thigh_out_deg"][side]) for side in "LR"), name)
        for label, trial in self.trials.items():
            if trial["held_to_deg"] is not None and not isinstance(trial["held_to_deg"], dict):
                self.assertLessEqual(trial["most_out_deg"], trial["held_to_deg"] + 1e-3, label)

    def test_nothing_but_the_turned_legs_moved(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 1e-3)
        self.assertLess(checks["bend_apart_deg"], 1e-3)
        self.assertLess(checks["foot_skin_apart_m"], 1e-4)
        for name in CLIPS:
            self.assertLess(max(checks["ground"][name].values()), 1e-3, name)

    def test_the_charts_are_drawn_from_these_numbers(self):
        self.assertEqual(chart.figure(self.told, **drawing.IN_MOTION), (REVIEW / "knees.svg").read_text(encoding="utf-8"))
        self.assertEqual(chart.figure(drawing.shaped(self.told), **drawing.HELD), (REVIEW / "held.svg").read_text(encoding="utf-8"))



@unittest.skipUnless(HAVE, NEEDS)
class WhatWasFoundTest(unittest.TestCase):
    """What the review page says of the saved numbers."""

    @classmethod
    def setUpClass(cls):
        cls.told, cls.twelfth = read("refit-v13"), read("refit-v12")
        cls.moving, cls.frames, cls.trials = cls.told["in_motion"], cls.told["by_frame"], cls.told["trials"]
        cls.totals, cls.turned, cls.caps, cls.settings = cls.told["totals"], cls.told["turned"], cls.told["caps"], cls.told["settings"]
        cls.before = cls.twelfth["by_frame"]
        cls.limit = cls.settings["held_to_deg"]

    def series(self, name, key, what="apart_at_rest"):
        return self.frames[name][key][what]

    def right(self, name, key, what):
        return self.frames[name][key][what]["R"]

    def given(self, name):
        """What each frame's right knee is turned by, here and in the twelfth refit."""
        return self.right(name, "held", "turned_deg"), self.before[name]["third"]["turned_deg"]["R"]

    def compared(self, name, what="apart_at_rest"):
        """In how many frames of a clip this animal has fewer, more and the same as the twelfth refit's, and the most it has more by."""
        pairs = list(zip(self.series(name, "held", what), self.series(name, "third", what), strict=True))
        return sum(a < b for a, b in pairs), sum(a > b for a, b in pairs), sum(a == b for a, b in pairs), max(a - b for a, b in pairs)

    def test_the_limit_is_the_artists_right_thigh_in_one_frame_of_the_run(self):
        self.assertEqual((self.settings["held_to"], self.limit), ("original", 29.809))
        self.assertEqual(self.settings["held_to_at"], {"clip": "03_Run", "side": "R", "frame": 8})
        most = {name: {side: max(self.frames[name]["original"]["thigh_out_deg"][side]) for side in "LR"} for name in CLIPS}
        # In every clip it is the right thigh that the artist's animal holds farthest out.
        self.assertTrue(all(one["R"] > one["L"] for one in most.values()))
        self.assertEqual([round(one["R"], 1) for one in most.values()], [15.3, 27.6, 29.8, 23.8])
        # With no knee turned the refit's right thigh stands less far out at its most than the artist's in every clip, and farthest in the same frame.
        unturned = {name: max(self.right(name, "unturned", "thigh_out_deg")) for name in CLIPS}
        self.assertEqual([round(value, 1) for value in unturned.values()], [14.7, 24.0, 25.6, 20.2])
        self.assertTrue(all(unturned[name] < most[name]["R"] for name in CLIPS))
        self.assertEqual(self.right("03_Run", "unturned", "thigh_out_deg").index(unturned["03_Run"]), 8)

    def test_what_the_twelfth_refit_asked_of_the_thigh_and_what_this_one_does(self):
        reach = {key: [round(max(self.right(name, key, "thigh_out_deg")), 1) for name in ("03_Run", "04_Attack")] for key in ("third", "held")}
        self.assertEqual(reach, {"third": [40.5, 33.0], "held": [29.8, 29.4]})
        self.assertLess(self.told["checks"]["thigh_out_past_the_hold_deg"], 1e-5)
        self.assertLess(self.told["checks"]["thigh_out_past_the_hold_at_quarter_frames_deg"], 1e-5)
        # Through the frames the limit leaves least, the thigh itself stays within two degrees of it.
        self.assertEqual([round(value, 1) for value in self.right("03_Run", "held", "thigh_out_deg")[7:12]], [29.1, 29.8, 29.1, 28.7, 28.1])

    def test_held_the_search_takes_the_cap_it_took_before(self):
        tried = self.settings["caps_tried_deg"]
        here = [self.caps[str(cap)]["apart_at_rest"] for cap in tried]
        self.assertEqual(here, [3693, 2286, 1936, 1940, 1933])
        self.assertEqual([self.twelfth["caps"][str(cap)]["apart_at_rest"] for cap in tried], [3696, 2226, 1822, 1805, 1789])
        self.assertEqual((self.settings["cap_deg"], self.twelfth["settings"]["cap_deg"], self.settings["cap_before_deg"]), (24, 24, 24))
        self.assertAlmostEqual((here[1] - here[2]) / here[1], 0.153, places=3)
        self.assertLess(abs(here[2] - here[4]) / here[2], 0.01)
        # Allowed 40 degrees, no held knee takes more than 34, and none is carried farther than at 24.
        self.assertEqual([self.caps[str(cap)]["most_deg"] for cap in tried], [8.0, 16.0, 24.0, 32.0, 34.0])
        self.assertEqual([self.twelfth["caps"][str(cap)]["most_deg"] for cap in tried], [8.0, 16.0, 24.0, 32.0, 36.0])
        self.assertEqual([round(self.caps[str(cap)]["knee_moved_m"] * 100, 1) for cap in (24, 32, 40)], [32.7, 32.7, 32.7])
        self.assertEqual(round(self.twelfth["caps"]["40"]["knee_moved_m"] * 100, 1), 51.1)

    def test_most_of_what_the_twelfth_refit_gained_is_kept(self):
        apart = {key: self.totals[key]["apart_at_rest"] for key in ANIMALS}
        self.assertEqual(apart, {"original": 2350, "third": 1824, "unturned": 4937, "held": 1938})
        self.assertEqual(apart["held"] - apart["third"], 114)
        self.assertAlmostEqual((apart["unturned"] - apart["held"]) / (apart["unturned"] - apart["third"]), 0.963, places=3)
        by_clip = {name: (sum(self.series(name, "held")), sum(self.series(name, "third"))) for name in CLIPS}
        self.assertEqual(by_clip, {"01_Idle": (0, 0), "02_Walk": (0, 0), "03_Run": (139, 66), "04_Attack": (1799, 1758)})

    def test_in_the_run_the_limit_leaves_least_as_the_leg_begins_to_meet_the_body(self):
        room, (now, then) = self.right("03_Run", "held", "turn_left_by_the_hold_deg"), self.given("03_Run")
        self.assertEqual([round(value, 1) for value in self.right("03_Run", "unturned", "thigh_out_deg")[7:11]], [24.4, 25.6, 24.5, 22.8])
        self.assertEqual([round(value, 1) for value in room[7:11]], [6.5, 6.0, 6.8, 9.4])
        self.assertEqual([round(value, 1) for value in then[7:11]], [18.3, 21.7, 23.4, 23.7])
        self.assertEqual(room.index(min(room)), 8)
        # With no knee turned the leg meets the body in frames 8 to 21.
        self.assertEqual([frame for frame, count in enumerate(self.right("03_Run", "unturned", "leg_apart_at_rest")) if count], list(range(8, 22)))
        one, other = self.turned["03_Run"]["sides"]["R"], self.twelfth["turned"]["03_Run"]["sides"]["R"]
        self.assertEqual((one["frames_turned"], other["frames_turned"], one["given_deg"]["most"], other["given_deg"]["most"]), (25, 26, 20.0, 24.0))
        self.assertEqual((round(one["mean_deg_where_turned"], 1), round(other["mean_deg_where_turned"], 1)), (8.4, 12.4))
        less = {frame: b - a for frame, (a, b) in enumerate(zip(now, then, strict=True)) if a < b - 1e-6}
        self.assertEqual(list(less), list(range(2, 19)))
        self.assertAlmostEqual(max(less.values()), 16.6, places=1)
        self.assertEqual(max(less, key=less.__getitem__), 9)
        self.assertFalse(any(a > b + 1e-6 for a, b in zip(now, then, strict=True)))
        # In five frames it is turned as far as the limit leaves it.
        self.assertEqual([frame for frame, (angle, left) in enumerate(zip(now, room, strict=True)) if angle and angle >= left - 1e-3], [7, 8, 9, 10, 11])
        self.assertEqual((one["frames_held"], one["frames_needing_more_than_the_hold_leaves"]), (5, 5))
        self.assertEqual((round(one["knee_moved_m"]["most"] * 100, 1), round(other["knee_moved_m"]["most"] * 100, 1)), (20.2, 36.1))

    def test_the_run_pays_for_the_limit(self):
        now, twelfth, artists, unturned = (self.series("03_Run", key) for key in ("held", "third", "original", "unturned"))
        self.assertEqual((sum(now), sum(twelfth), sum(artists), sum(unturned)), (139, 66, 35, 672))
        legs = {key: self.right("03_Run", key, "leg_apart_at_rest")[8:12] for key in ("held", "third", "original")}
        self.assertEqual(legs, {"held": [4, 21, 37, 39], "third": [0, 1, 10, 11], "original": [0, 7, 8, 9]})
        self.assertEqual((max(now), now.index(max(now)), max(twelfth), twelfth.index(max(twelfth))), (39, 11, 19, 13))
        self.assertEqual(self.compared("03_Run"), (4, 5, 20, 28))
        self.assertEqual({frame: a - b for frame, (a, b) in enumerate(zip(now, twelfth, strict=True)) if a != b}, {8: 4, 9: 20, 10: 27, 11: 28, 12: 5, 13: -5, 14: -2, 15: -2, 16: -2})
        over = {key: [frame for frame, (a, b) in enumerate(zip(self.right("03_Run", key, "leg_apart_at_rest"), self.right("03_Run", "original", "leg_apart_at_rest"), strict=True)) if a > b] for key in ("held", "third")}
        self.assertEqual(over, {"held": [8, 9, 10, 11, 12, 13, 14, 17, 18], "third": [10, 11, 12, 13, 14, 15, 16, 17, 18]})
        # At the frame the limit is taken from, the artist's own thigh is as far out and its leg meets nothing.
        self.assertEqual((round(self.right("03_Run", "original", "thigh_out_deg")[8], 1), self.right("03_Run", "original", "leg_apart_at_rest")[8]), (29.8, 0))
        # Turned six degrees there, the leg meets the body in more pairs than turned not at all: the sweep found as much.
        swept = self.told["sweep"]["clips"]["03_Run"]["R"]
        self.assertEqual(swept["left"][swept["frames"].index(8)][:7], [2, 3, 2, 4, 2, 1, 0])

    def test_the_attack_pays_little(self):
        now, twelfth, artists, unturned = (self.series("04_Attack", key) for key in ("held", "third", "original", "unturned"))
        self.assertEqual((sum(now), sum(twelfth), sum(artists), sum(unturned)), (1799, 1758, 2315, 4265))
        self.assertEqual(self.compared("04_Attack"), (0, 9, 87, 8))
        self.assertEqual([frame for frame, (a, b) in enumerate(zip(now, twelfth, strict=True)) if a > b], list(range(30, 39)))
        self.assertEqual((max(now), now.index(max(now)), max(artists)), (66, 54, 82))
        one, other = self.turned["04_Attack"]["sides"]["R"], self.twelfth["turned"]["04_Attack"]["sides"]["R"]
        self.assertEqual((one["frames_turned"], other["frames_turned"], one["given_deg"]["most"], other["given_deg"]["most"]), (56, 56, 24.0, 24.0))
        self.assertEqual((round(one["mean_deg_where_turned"], 1), round(other["mean_deg_where_turned"], 1)), (17.3, 18.1))
        given, then = self.given("04_Attack")
        less = {frame: b - a for frame, (a, b) in enumerate(zip(given, then, strict=True)) if a < b - 1e-6}
        self.assertEqual(list(less), [*range(24, 39), 73])
        self.assertAlmostEqual(max(less.values()), 5.9, places=1)
        self.assertFalse(any(a > b + 1e-6 for a, b in zip(given, then, strict=True)))
        legs = {key: self.right("04_Attack", key, "leg_apart_at_rest") for key in ("held", "third", "original")}
        self.assertEqual({frame: (a, b) for frame, (a, b) in enumerate(zip(legs["held"], legs["original"], strict=True)) if a > b}, {30: (2, 0), 32: (21, 18)})
        self.assertFalse(any(a > b for a, b in zip(legs["third"], legs["original"], strict=True)))
        self.assertEqual((one["frames_still_over_the_artists"], other["frames_still_over_the_artists"], one["frames_held"]), (2, 0, 3))
        self.assertEqual((round(one["knee_moved_m"]["most"] * 100, 1), round(other["knee_moved_m"]["most"] * 100, 1)), (32.7, 35.4))

    def test_every_pair_counted_it_crosses_itself_a_little_more(self):
        self.assertEqual((self.totals["held"]["pairs"], self.totals["third"]["pairs"], self.totals["original"]["pairs"]), (23370, 23257, 31219))
        frames = sum(CLIPS.values())
        self.assertEqual([round(self.totals[key]["pairs"] / frames, 1) for key in ("held", "third", "original")], [60.1, 59.8, 80.3])
        self.assertEqual((self.totals["held"]["side_by_side"], self.totals["third"]["side_by_side"]), (585, 561))
        summed = {key: sum(sum(self.series(name, key, "twice_m3")) for name in CLIPS) * 1000 for key in ANIMALS}
        self.assertEqual({key: round(value, 1) for key, value in summed.items()}, {"original": 174.8, "third": 51.4, "unturned": 881.9, "held": 51.8})
        within = {key: sum(sum(a <= b for a, b in zip(self.series(name, key, "pairs"), self.series(name, "original", "pairs"), strict=True)) for name in CLIPS) for key in ("held", "third")}
        self.assertEqual(within, {"held": 382, "third": 382})

    def test_short_of_the_artists_reach_a_degree_buys_much_and_past_it_little(self):
        holds = self.settings["holds_tried_deg"]
        self.assertEqual(holds, [26, 28, 30, 32, 34, 36, 38, 40])
        left = [self.trials[f"held to {limit}°"]["apart_at_rest"] for limit in holds]
        self.assertEqual(left, [2287, 2012, 1932, 1868, 1838, 1830, 1828, 1823])
        self.assertEqual((left[0] - left[1], left[1] - left[2], left[4] - left[7]), (275, 80, 15))
        self.assertEqual(self.trials[UNHELD]["apart_at_rest"], 1822)
        run = [self.trials[f"held to {limit}°"]["apart_at_rest_by_clip"]["03_Run"] for limit in holds]
        attack = [self.trials[f"held to {limit}°"]["apart_at_rest_by_clip"]["04_Attack"] for limit in holds]
        self.assertEqual((run, attack), ([182, 161, 136, 92, 82, 74, 72, 67], [2105, 1851, 1796, 1776, 1756, 1756, 1756, 1756]))
        # Each trial's thighs reach the limit it was given and stop there.
        self.assertEqual([round(self.trials[f"held to {limit}°"]["most_out_deg"], 2) for limit in holds], [float(limit) for limit in holds])

    def test_held_clip_by_clip_the_attack_has_more_meetings_and_still_fewer_than_the_artists(self):
        by_clip, built = self.trials[BY_CLIP], self.trials["no knee turned more than 24°"]
        self.assertEqual({name: round(value, 1) for name, value in by_clip["held_to_deg"].items()}, {"01_Idle": 15.3, "02_Walk": 27.6, "03_Run": 29.8, "04_Attack": 23.8})
        self.assertEqual((by_clip["apart_at_rest"], by_clip["apart_at_rest_by_clip"]["04_Attack"], by_clip["apart_at_rest_by_clip"]["03_Run"]), (2341, 2202, 139))
        self.assertEqual((built["apart_at_rest_by_clip"]["04_Attack"], built["apart_at_rest_by_clip"]["03_Run"]), (1797, 139))
        self.assertEqual(by_clip["apart_at_rest_by_clip"]["04_Attack"] - built["apart_at_rest_by_clip"]["04_Attack"], 405)
        self.assertLess(by_clip["apart_at_rest_by_clip"]["04_Attack"], sum(self.series("04_Attack", "original")))
        self.assertEqual(by_clip["most_given_deg"], 20.0)

    def test_the_knee_moves_less_evenly(self):
        built, free = self.trials["no knee turned more than 24°"], self.trials[UNHELD]
        self.assertEqual((round(built["most_change_a_frame_deg"], 1), round(free["most_change_a_frame_deg"], 1)), (6.2, 3.4))
        given, _ = self.given("03_Run")
        self.assertEqual((round(given[11], 1), round(given[12], 1)), (13.8, 20.0))
        steps = [abs(b - a) for a, b in itertools.pairwise(given)]
        self.assertEqual(steps.index(max(steps)), 11)

    def test_the_bones_keep_their_room(self):
        room = {(name, key, side): self.frames[name][key]["bones_room_m"][side] for name in ("03_Run", "04_Attack") for key in ("unturned", "third", "held") for side in "LR"}
        least = {where: round(min(values) * 100, 1) for where, values in room.items()}
        mean = {where: round(sum(values) / len(values) * 100, 1) for where, values in room.items()}
        self.assertEqual([least["03_Run", key, "R"] for key in ("unturned", "third", "held")], [13.0, 21.4, 21.4])
        self.assertEqual([least["04_Attack", key, "R"] for key in ("unturned", "third", "held")], [2.1, 20.5, 20.5])
        self.assertEqual([mean["03_Run", key, "R"] for key in ("third", "held")], [31.2, 27.6])
        self.assertEqual([mean["04_Attack", key, "R"] for key in ("third", "held")], [29.5, 29.0])
        for name in ("03_Run", "04_Attack"):
            self.assertEqual(room[name, "held", "L"], room[name, "unturned", "L"], name)
        self.assertEqual((least["03_Run", "held", "L"], least["04_Attack", "held", "L"]), (7.7, 7.6))

    def test_with_no_thigh_held_the_search_leaves_what_the_twelfth_refits_left(self):
        free, twelfth = self.trials[UNHELD], self.twelfth["caps"]["24"]
        self.assertEqual((free["apart_at_rest"], free["side_by_side"], free["pairs"], free["frames_turned"]), (1822, 562, 23253, 82))
        for what in ("apart_at_rest", "side_by_side", "pairs", "frames_turned"):
            self.assertEqual(free[what], twelfth[what], what)
        self.assertIsNone(free["held_to_deg"])
        self.assertEqual(round(free["most_out_deg"], 1), 40.5)

    def test_what_else_was_tried(self):
        left = {label: self.trials[label]["apart_at_rest"] for label in ("each frame its own angle", "eased over twice as many frames", "to none at all, no more than 24°", "to none at all, no more than 40°")}
        self.assertEqual(list(left.values()), [2277, 1910, 1531, 1109])
        self.assertEqual([self.twelfth["trials"][label]["apart_at_rest"] for label in list(left)[2:]], [1427, 656])
        built = self.trials["no knee turned more than 24°"]
        self.assertEqual((built["apart_at_rest"], built["apart_at_rest"] - left["eased over twice as many frames"]), (1936, 26))
        self.assertEqual((self.trials["eased over twice as many frames"]["frames_turned"], built["frames_turned"]), (97, 81))

    def test_what_it_leaves_alone(self):
        checks = self.told["checks"]
        self.assertLess(checks["bones_apart_m"], 5e-5)
        self.assertLess(checks["bend_apart_deg"], 5e-5)
        self.assertLess(checks["foot_skin_apart_m"], 1e-5)
        for name in ("01_Idle", "02_Walk"):
            self.assertEqual(self.turned[name]["sides"], {}, name)
        for name in CLIPS:
            self.assertNotIn("L", self.turned[name]["sides"], name)
            self.assertEqual(max(self.frames[name]["held"]["turned_deg"]["L"]), 0.0, name)
        # The trunk's hull stands as far out of the skin as it did in the twelfth refit.
        torso = {name: self.moving[name]["held"]["bones_farthest_surely_outside_m"]["Torso"] for name in CLIPS}
        self.assertEqual(torso, {name: self.twelfth["in_motion"][name]["third"]["bones_farthest_surely_outside_m"]["Torso"] for name in CLIPS})
        self.assertEqual([round(value * 100, 1) for value in torso.values()], [2.9, 9.3, 11.3, 3.9])
        keyed = [self.turned[name]["sides"]["R"]["keyed_anew"] for name in ("03_Run", "04_Attack")]
        self.assertEqual((keyed, sum(keyed)), ([51, 113], 164))

    def test_the_pictures_are_of_the_frames_where_holding_the_thigh_costs_most(self):
        dearest = {}
        for name in ("03_Run", "04_Attack"):
            more = [a - b for a, b in zip(self.series(name, "held"), self.series(name, "third"), strict=True)]
            dearest[name] = more.index(max(more))
        self.assertEqual(dearest, {"03_Run": 11, "04_Attack": 34})
        given = {name: [round(one[dearest[name]], 1) for one in self.given(name)] for name in dearest}
        self.assertEqual(given, {"03_Run": [13.8, 24.0], "04_Attack": [20.9, 23.4]})
        for clip in ("run", "attack"):
            for view in ("held-behind", "held-crossing-right"):
                self.assertTrue((REVIEW / f"{clip}-{view}.webp").is_file(), (clip, view))


if __name__ == "__main__":
    unittest.main()
