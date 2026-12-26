"""The knee searches' animals counted again by the length each crossing pair shares: the saved numbers.

The arithmetic of the count is tested on made-up triangles in
`test_crossing_maths.py`. These tests read the numbers saved beside the
review page. They check that those numbers agree with each other, with
the chart drawn from them and with what the eighth, tenth and twelfth
refits saved, not that the animal is right.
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
    import crossing_maths as depth
    import crossing_recount_chart as drawing
    import refit_knees_flank_chart as twelfth
    import refit_motion_chart as chart

NEEDS = "needs NumPy"
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "crossing-recount-v1"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
SIDES = ("L", "R")
WHATS = ("pairs", "side_by_side", "apart_at_rest")
# Of the two counts by the lengths, every pair and the meetings are saved frame by frame, and the rest added up.
BY_FRAME = ("pairs", "apart_at_rest")
KEPT = ["apart_at_rest", "apart_at_rest_by_the_lengths", "apart_at_rest_with_a_floor", "leg_apart_at_rest", "pairs", "pairs_by_the_lengths", "pairs_with_a_floor", "side_by_side"]
# Each count, and what its numbers are called after frame by frame.
COUNTS = {"by_blenders_search": "", "by_the_lengths": "_by_the_lengths", "by_the_lengths_with_a_floor": "_with_a_floor"}
# Where each refit saved its own count of each skin.
SAVED = {
    "original": (("refit-v8", "original"), ("refit-v10", "original"), ("refit-v12", "original")),
    "shared": (("refit-v8", "shared"),),
    "knees": (("refit-v8", "knees"),),
    "belly_unturned": (("refit-v10", "unturned"),),
    "belly": (("refit-v10", "belly"),),
    "again": (("refit-v10", "again"),),
    "flank_unturned": (("refit-v12", "unturned"),),
    "flank": (("refit-v12", "flank"),),
    "third": (("refit-v12", "third"),),
}
# Each search: its refit, and the animal it copied, that animal's skin with no knee turned, and the animal it made.
SEARCHES = {
    "eighth": ("refit-v8", "shared", "shared", "knees"),
    "tenth": ("refit-v10", "belly", "belly_unturned", "again"),
    "twelfth": ("refit-v12", "flank", "flank_unturned", "third"),
}


@unittest.skipUnless(HAVE, NEEDS)
class ChartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "recount.json").read_text(encoding="utf-8"))

    def test_the_chart_draws_the_twelfth_refits_three_animals_in_the_colours_they_have_there(self):
        self.assertEqual(drawing.DRAWN["series"], twelfth.IN_MOTION["series"])
        self.assertEqual([key for key, *_ in drawing.DRAWN["series"]], ["original", "flank", "third"])

    def test_every_row_drawn_is_one_the_numbers_have_for_every_animal_drawn(self):
        rows = [what for what, *_ in drawing.DRAWN["rows"]]
        self.assertEqual(rows, ["apart_at_rest", "apart_at_rest_with_a_floor", "pairs_with_a_floor"])
        for clip, many in CLIPS.items():
            for key, *_ in drawing.DRAWN["series"]:
                for what in rows:
                    self.assertEqual(len(self.told["by_frame"][clip][key][what]), many, (clip, key, what))

    def test_the_saved_chart_is_what_the_numbers_draw(self):
        self.assertEqual((REVIEW / "recount.svg").read_text(encoding="utf-8"), chart.figure(self.told, **drawing.DRAWN))


@unittest.skipUnless(HAVE, NEEDS)
class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "recount.json").read_text(encoding="utf-8"))
        cls.refits = {version: json.loads((REVIEWS / version / "refit.json").read_text(encoding="utf-8")) for version in ("refit-v8", "refit-v10", "refit-v12")}
        cls.frames, cls.skins, cls.searches = cls.told["by_frame"], cls.told["skins"], cls.told["searches"]

    def summed(self, key, what, count, clips=CLIPS):
        return sum(sum(self.frames[clip][key][f"{what}{COUNTS[count]}"]) for clip in clips)

    def test_nine_skins_are_counted_in_every_frame_the_refits_counted(self):
        self.assertEqual(self.told["version"], "crossing-recount-v1")
        self.assertEqual(self.told["frames"], sum(CLIPS.values()))
        self.assertEqual(sorted(self.skins), sorted(SAVED))
        for clip, many in CLIPS.items():
            self.assertEqual(self.frames[clip]["frames"], self.refits["refit-v12"]["by_frame"][clip]["frames"])
            self.assertEqual(len(self.frames[clip]["frames"]), many)
            self.assertEqual(sorted(self.frames[clip]), sorted(["frames", *SAVED]))
            for key in SAVED:
                mine = self.frames[clip][key]
                self.assertEqual(sorted(mine), KEPT, (clip, key))
                for what in KEPT:
                    if what != "leg_apart_at_rest":
                        self.assertEqual(len(mine[what]), many, (clip, key, what))
                self.assertEqual(sorted(mine["leg_apart_at_rest"]), list(SIDES))
                self.assertEqual([len(mine["leg_apart_at_rest"][side]) for side in SIDES], [many, many])

    def test_the_refits_numbers_read_are_the_ones_beside_their_pages(self):
        for version in self.refits:
            self.assertEqual(self.told["refits_numbers_sha256"][version], hashlib.sha256((REVIEWS / version / "refit.json").read_bytes()).hexdigest(), version)

    def test_blenders_search_gives_what_each_refit_saved_frame_by_frame(self):
        for key, refs in SAVED.items():
            self.assertEqual(self.skins[key]["saved_by"], [f"{version} · {theirs}" for version, theirs in refs])
            for version, theirs in refs:
                self.assertEqual(self.skins[key]["frames_in_which_blenders_search_gives_the_refits_own_count"][version], self.told["frames"], (key, version))
                for clip in CLIPS:
                    was, mine = self.refits[version]["by_frame"][clip][theirs], self.frames[clip][key]
                    with self.subTest(skin=key, refit=version, clip=clip):
                        for what in WHATS:
                            self.assertEqual(mine[what], was[what], what)
                        self.assertEqual(mine["leg_apart_at_rest"], was["leg_apart_at_rest"])

    def test_each_skin_plays_the_clips_its_refit_says(self):
        for name, (version, copied, unturned, made) in SEARCHES.items():
            turned = {clip: self.refits[version]["turned"][clip]["plays"] for clip in CLIPS}
            self.assertEqual(self.skins[made]["plays"], turned, name)
            self.assertEqual(self.skins[unturned]["plays"], {clip: f"{clip} · body" for clip in CLIPS}, name)
            # Idle and the walk have no knee turned in any refit.
            for key in (copied, made):
                self.assertEqual({clip: self.skins[key]["plays"][clip] for clip in ("01_Idle", "02_Walk")}, {clip: f"{clip} · body" for clip in ("01_Idle", "02_Walk")}, key)
        self.assertEqual(self.skins["original"]["plays"], {clip: clip for clip in CLIPS})
        # A refit that only reshaped the skin plays the knees of the search before it.
        self.assertEqual(self.skins["belly"]["plays"], self.skins["knees"]["plays"])
        self.assertEqual(self.skins["flank"]["plays"], self.skins["again"]["plays"])

    def test_nearly_every_pair_blenders_search_has_the_lengths_name(self):
        lone = {key: self.skins[key]["pairs_blenders_search_has_that_the_lengths_do_not_name"] for key in SAVED}
        # Over all the frames of all nine skins the search has two pairs that the lengths do not name, both in the artist's animal.
        self.assertEqual(sum(lone.values()), lone["original"])
        self.assertLess(lone["original"], 5)
        # Each is told of: two triangles on one corner that share no length by the arithmetic, and no leg meeting the body.
        for key in SAVED:
            those = self.skins[key]["those_pairs"]
            self.assertEqual(len(those), lone[key], key)
            for one in those:
                self.assertIn(one["frame"], self.frames[one["clip"]]["frames"])
                self.assertEqual((one["corners_in_common"], one["shares_m"], one["in_one_plane"], one["a_meeting"]), (1, 0.0, False, False))
                self.assertLess(one["triangles"][0], one["triangles"][1])
        for key in SAVED:
            for clip in CLIPS:
                mine = self.frames[clip][key]
                for what in BY_FRAME:
                    with self.subTest(skin=key, clip=clip, what=what):
                        self.assertTrue(all(a <= b for a, b in zip(mine[what], mine[f"{what}_by_the_lengths"], strict=True)))
                        self.assertTrue(all(a <= b for a, b in zip(mine[f"{what}_with_a_floor"], mine[f"{what}_by_the_lengths"], strict=True)))

    def test_a_meeting_is_the_same_pair_by_blenders_search_and_by_the_lengths(self):
        for key in SAVED:
            self.assertEqual(self.skins[key]["meetings_only_blenders_search_has"], 0, key)
            self.assertEqual(self.skins[key]["meetings_only_the_lengths_have"], 0, key)

    def test_a_meeting_is_counted_alike_by_blenders_search_and_by_the_lengths(self):
        # Two triangles with a corner in common lie no way apart at rest, so a pair on a corner is never a meeting, and with no corner
        # in common Blender's search has every pair but grazes.
        for key in SAVED:
            for clip in CLIPS:
                mine = self.frames[clip][key]
                with self.subTest(skin=key, clip=clip):
                    self.assertEqual(mine["apart_at_rest_by_the_lengths"], mine["apart_at_rest"])
            told = self.skins[key]["over_all_frames"]
            self.assertEqual(told["by_the_lengths"]["meetings_by_leg"], told["by_blenders_search"]["meetings_by_leg"], key)
            # A floor of a tenth of a millimetre leaves out a few grazes and no more.
            search, floored = self.summed(key, "apart_at_rest", "by_blenders_search"), self.summed(key, "apart_at_rest", "by_the_lengths_with_a_floor")
            self.assertLessEqual(floored, search, key)
            self.assertGreater(floored, 0.97 * search, key)

    def test_every_pair_counted_a_skin_crosses_itself_about_a_fifth_more_by_the_lengths(self):
        for key in SAVED:
            search, lengths, floored = (self.summed(key, "pairs", count) for count in COUNTS)
            with self.subTest(skin=key):
                self.assertGreater(lengths, 1.1 * search)
                self.assertLess(lengths, 1.35 * search)
                self.assertGreater(floored, search)

    def test_a_legs_meetings_are_among_the_meetings(self):
        for key in SAVED:
            for clip in CLIPS:
                mine = self.frames[clip][key]
                legs = mine["leg_apart_at_rest"]
                self.assertTrue(all(left + right <= every for left, right, every in zip(legs["L"], legs["R"], mine["apart_at_rest"], strict=True)), (key, clip))
            for count in COUNTS:
                told = self.skins[key]["over_all_frames"][count]
                self.assertLessEqual(sum(told["meetings_by_leg"].values()), told["meetings"], (key, count))

    def test_what_is_added_up_is_the_sum_of_the_frames(self):
        for key in SAVED:
            # Skin beside skin and each leg's meetings by the two counts by the lengths are saved clip by clip, under the searches a skin is in.
            whose = [(name, who) for name, one in self.searches.items() for who, skin in one["animals"].items() if skin == key]
            by_clip = [{count: {(name, who): self.searches[name]["by_clip"][clip][count][who] for name, who in whose} for count in COUNTS} for clip in CLIPS]
            for count in COUNTS:
                told = self.skins[key]["over_all_frames"][count]
                with self.subTest(skin=key, count=count):
                    self.assertEqual(told["pairs"], self.summed(key, "pairs", count))
                    self.assertEqual(told["meetings"], self.summed(key, "apart_at_rest", count))
                    self.assertEqual(sum(found[count][who]["side_by_side"] for found in by_clip for who in whose), len(whose) * told["side_by_side"])
                    self.assertEqual(sum(sum(found[count][who]["meetings_by_leg"].values()) for found in by_clip for who in whose), len(whose) * sum(told["meetings_by_leg"].values()))
            search = self.skins[key]["over_all_frames"]["by_blenders_search"]
            self.assertEqual(search["side_by_side"], self.summed(key, "side_by_side", "by_blenders_search"))
            self.assertEqual(search["meetings_by_leg"], {side: sum(sum(self.frames[clip][key]["leg_apart_at_rest"][side]) for clip in CLIPS) for side in SIDES})

    def test_each_search_is_told_of_its_own_four_animals(self):
        self.assertEqual(sorted(self.searches), sorted(SEARCHES))
        for name, (version, copied, unturned, made) in SEARCHES.items():
            one = self.searches[name]
            self.assertEqual(one["refit"], version)
            self.assertEqual(one["animals"], {"the_artists": "original", "no_knee_turned": unturned, "copied": copied, "made": made})
            for count in COUNTS:
                for who, key in one["animals"].items():
                    with self.subTest(search=name, count=count, animal=who):
                        self.assertEqual(one["over_all_frames"][count][who], self.skins[key]["over_all_frames"][count])
                        self.assertEqual(sum(one["by_clip"][clip][count][who]["meetings"] for clip in CLIPS), one["over_all_frames"][count][who]["meetings"])
                        for clip in CLIPS:
                            told = one["by_clip"][clip][count][who]
                            meetings = self.frames[clip][key][f"apart_at_rest{COUNTS[count]}"]
                            self.assertEqual((told["meetings"], told["most_meetings_in_a_frame"], told["frames_with_a_meeting"]), (sum(meetings), max(meetings), sum(1 for value in meetings if value)))
                            self.assertEqual(told["at_most"], self.frames[clip]["frames"][meetings.index(max(meetings))])

    def test_the_animal_a_search_made_is_set_beside_the_others_as_the_frames_say(self):
        for name, (_, copied, _, made) in SEARCHES.items():
            for clip in CLIPS:
                for count, ending in COUNTS.items():
                    told = self.searches[name]["the_animal_made_beside"][clip][count]
                    for what, theirs, heading in (("apart_at_rest", "original", "the_artists_in_meetings"), ("apart_at_rest", copied, "the_one_copied_in_meetings"), ("pairs", "original", "the_artists_in_pairs"), ("pairs", copied, "the_one_copied_in_pairs")):
                        again = depth.set_beside(self.frames[clip][made][f"{what}{ending}"], self.frames[clip][theirs][f"{what}{ending}"])
                        again["at_most_of_mine"] = self.frames[clip]["frames"][again["at_most_of_mine"]]
                        self.assertEqual(told[heading], {key: int(value) for key, value in again.items()}, (name, clip, count, heading))

    def test_each_searchs_gain_holds_by_every_count(self):
        for name, one in self.searches.items():
            for count in COUNTS:
                told = {who: found["meetings"] for who, found in one["over_all_frames"][count].items()}
                with self.subTest(search=name, count=count):
                    # Fewer meetings than with no knee turned, than the animal it copied where that had knees turned already, and than the artist's.
                    self.assertLess(told["made"], 0.45 * told["no_knee_turned"])
                    self.assertLess(told["made"], told["the_artists"])
                    self.assertLessEqual(told["made"], told["copied"])
                    if name != "eighth":
                        self.assertLess(told["made"], 0.92 * told["copied"])

    def test_in_the_attack_the_twelfth_refits_leg_meets_the_body_no_more_than_the_artists_in_any_frame(self):
        for count in COUNTS:
            told = self.searches["twelfth"]["the_animal_made_beside"]["04_Attack"][count]["the_artists_in_meetings"]
            self.assertEqual(told["frames_with_more"], 0, count)
        # And the eleventh refit's, with the tenth's knees on the wider flank, had more in ten frames by Blender's search.
        ending = COUNTS["by_blenders_search"]
        more = depth.set_beside(self.frames["04_Attack"]["flank"][f"apart_at_rest{ending}"], self.frames["04_Attack"]["original"][f"apart_at_rest{ending}"])["frames_with_more"]
        self.assertEqual(more, 10)

    def test_by_their_meetings_the_animals_stand_in_the_same_order_by_every_count(self):
        orders = []
        for count in COUNTS:
            totals = {key: self.summed(key, "apart_at_rest", count) for key in SAVED}
            orders.append(sorted(totals, key=lambda key: (totals[key], key)))
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(orders[0], orders[2])

    def test_every_pair_counted_two_animals_change_places(self):
        totals = {count: {key: self.summed(key, "pairs", count) for key in SAVED} for count in COUNTS}
        orders = {count: sorted(found, key=lambda key: (found[key], key)) for count, found in totals.items()}
        # The eighth refit's animal has fewer pairs than the eleventh's by Blender's search and more by the lengths.
        self.assertLess(totals["by_blenders_search"]["knees"], totals["by_blenders_search"]["flank"])
        self.assertGreater(totals["by_the_lengths"]["knees"], totals["by_the_lengths"]["flank"])
        self.assertGreater(totals["by_the_lengths_with_a_floor"]["knees"], totals["by_the_lengths_with_a_floor"]["flank"])
        # No other two do.
        without = {count: [key for key in order if key not in ("knees", "flank")] for count, order in orders.items()}
        self.assertEqual(without["by_blenders_search"], without["by_the_lengths"])
        self.assertEqual(without["by_blenders_search"], without["by_the_lengths_with_a_floor"])
        self.assertEqual(orders["by_the_lengths"], orders["by_the_lengths_with_a_floor"])
        # Each search's animal still has fewer pairs than the animal it copied and than the artist's.
        for _, copied, _, made in SEARCHES.values():
            for count in COUNTS:
                self.assertLess(totals[count][made], totals[count][copied], (made, count))
                self.assertLess(totals[count][made], totals[count]["original"], (made, count))


if __name__ == "__main__":
    unittest.main()
