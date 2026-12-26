"""How an exported animal is keyed: the chart's arithmetic and the saved numbers.

The thinning itself is `tools/gltf_keys.py` and is tested on made-up
clips in `test_gltf_keys.py`. These tests draw a made-up table of files,
and then read the numbers `tools/export_keys.py` saved beside the review
page. They check that those numbers agree with each other, with the
chart drawn from them and with the second export's, not that the animal
is right.
"""

import hashlib
import itertools
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_keys_chart as drawing

REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "export-keys-v1"
CLIPS = {"01_Idle": (8.0, 192), "02_Walk": (3.0, 72), "03_Run": (1.2, 29), "04_Attack": (4.0, 96)}
KINDS = ("keys", "between", "frames", "fine", "off")
RATES = ("30", "60", "120", "240")
LENGTHS = ("0.003", "0.01", "0.03", "0.1", "0.3", "1")
WAYS = ("farthest", "pass")


def file(kilobytes, farthest):
    return {"bytes_by_use": {"animation": kilobytes * 1000}, "farthest_mm_at_any_moment": farthest}


MADE_UP = {
    "rates": {"30": file(400, 20.0), "120": file(1600, 0.08)},
    "thinned": {"farthest": {"0.01": file(300, 0.25), "1": file(130, 25.0)}, "pass": {"0.01": file(250, 5.0), "1": file(80, 500.0)}},
    "kept": {"way": "farthest", "tolerance_mm_at_one_metre": 0.01},
}


class ChartTest(unittest.TestCase):
    def test_a_logarithmic_scale_puts_its_ends_at_its_ends_and_a_tenfold_step_evenly(self):
        self.assertAlmostEqual(drawing.place(1.0, (1.0, 1000.0), 10.0, 310.0), 10.0)
        self.assertAlmostEqual(drawing.place(1000.0, (1.0, 1000.0), 10.0, 310.0), 310.0)
        self.assertAlmostEqual(drawing.place(10.0, (1.0, 1000.0), 10.0, 310.0), 110.0)
        self.assertAlmostEqual(drawing.place(100.0, (1.0, 1000.0), 10.0, 310.0), 210.0)

    def test_a_scale_that_falls_on_the_page_as_its_values_rise_is_placed_too(self):
        self.assertAlmostEqual(drawing.place(10.0, (1.0, 100.0), 400.0, 100.0), 250.0)

    def test_nothing_has_no_place_on_a_logarithmic_scale(self):
        for value, ends in ((0.0, (1.0, 10.0)), (1.0, (0.0, 10.0)), (1.0, (10.0, 10.0))):
            with self.assertRaises(ValueError):
                drawing.place(value, ends, 0.0, 1.0)

    def test_a_file_is_a_point_of_its_keys_kilobytes_and_its_farthest_millimetres(self):
        self.assertEqual(drawing.points(MADE_UP, "rates"), [("30", 400.0, 20.0), ("120", 1600.0, 0.08)])
        self.assertEqual(drawing.points(MADE_UP, "pass"), [("0.01", 250.0, 5.0), ("1", 80.0, 500.0)])

    def test_the_marks_of_both_scales_lie_inside_them(self):
        for marks, ends in ((drawing.ACROSS_MARKS, drawing.ACROSS), (drawing.UP_MARKS, drawing.UP)):
            self.assertTrue(all(ends[0] <= mark <= ends[1] for mark in marks))

    def test_three_kinds_of_file_each_have_a_colour_of_their_own(self):
        self.assertEqual([key for key, *_ in drawing.SERIES], ["rates", "farthest", "pass"])
        self.assertEqual(len({colour for *_, colour in drawing.SERIES}), 3)

    def test_every_file_is_drawn_once_and_the_kept_one_is_ringed(self):
        drawn = drawing.figure(MADE_UP)
        self.assertTrue(drawn.startswith("<svg ") and drawn.endswith("</svg>\n"))
        self.assertIn(f"<title>{drawing.TITLE}</title>", drawn)
        # A point for each of the six files and one beside each of the three names above the chart.
        self.assertEqual(drawn.count('r="4.5"'), 6 + 3)
        self.assertEqual(drawn.count('r="9"'), 1)
        self.assertIn("kept: 0.01 mm", drawn)
        self.assertEqual(drawn.count("<polyline"), 3)

    def test_a_file_that_strays_beyond_the_scale_is_drawn_at_its_end(self):
        beyond = {**MADE_UP, "rates": {"30": file(400, 5000.0), "120": file(1600, 0.001)}}
        drawn = drawing.figure(beyond)
        top, bottom = drawing.TOP, drawing.TOP + drawing.PLOT
        self.assertIn(f'cy="{top:.1f}"', drawn)
        self.assertIn(f'cy="{bottom:.1f}"', drawn)


class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((REVIEW / "keys.json").read_text())
        cls.second = json.loads((REVIEWS / "refit-export-v2" / "export.json").read_text())
        cls.thirty = cls.saved["rates"]["30"]
        cls.farthest = cls.saved["thinned"]["farthest"]
        cls.one_pass = cls.saved["thinned"]["pass"]

    def test_the_study_is_the_tenth_refits_and_its_numbers_are_the_ones_in_the_repository(self):
        study = self.saved["study"]
        self.assertEqual(study["file"], "build/tyrannosaurus-rex/refit-v10/adult-knees-again.blend")
        self.assertEqual(study["numbers"], "species/tyrannosaurus-rex/reviews/refit-v10/refit.json")
        self.assertEqual(study["numbers_sha256"], hashlib.sha256((ROOT / study["numbers"]).read_bytes()).hexdigest())
        for name in ("animal", "plays", "metres_for_one_file_unit", "numbers_sha256"):
            self.assertEqual(study[name], self.second["study"][name])
        self.assertEqual(study["skin_points"], self.second["study"]["points"]["Tirannosaurus_Rex_v3"])

    def test_the_file_of_thirty_keys_is_the_second_exports_and_strays_as_it_found(self):
        export = self.saved["export"]
        self.assertTrue(export["thirty_keys_is_the_second_exports_file"])
        self.assertEqual(export["thirty_keys_sha256"], self.second["file"]["sha256"])
        self.assertEqual(export["threads"], 1)
        self.assertEqual(self.thirty["bytes"], self.second["file"]["bytes"])
        for clip, row in self.second["played_by_the_specification"].items():
            for kind in ("keys", "between", "frames"):
                with self.subTest(clip=clip, kind=kind):
                    self.assertAlmostEqual(self.thirty["by_clip"][clip][kind]["skin_farthest_mm"], row[kind]["skin_farthest_mm"], places=4)

    def test_every_clip_is_compared_at_its_keys_between_them_and_at_moments_no_rate_keys(self):
        moments = self.saved["compared"]["moments"]
        self.assertEqual(set(moments), set(CLIPS))
        for clip, (seconds, frames) in CLIPS.items():
            with self.subTest(clip=clip):
                self.assertEqual(set(moments[clip]), set(KINDS))
                self.assertEqual(moments[clip]["keys"], round(seconds * 30) + 1)
                self.assertEqual(moments[clip]["between"], round(seconds * 30))
                self.assertEqual(moments[clip]["frames"], frames)
                self.assertEqual(moments[clip]["fine"], round(seconds * 120) + 1)
                self.assertEqual(moments[clip]["off"], round(seconds * 120))
        # Three tenths of the way from one 120th of a second to the next is a key at none of the rates written.
        self.assertEqual(self.saved["compared"]["off_at"], 0.3)
        for rate in RATES:
            self.assertNotEqual((0.3 / 120 * int(rate)) % 1, 0)

    def test_four_rates_and_six_tolerances_two_ways_are_sixteen_files(self):
        self.assertEqual(tuple(self.saved["rates"]), RATES)
        self.assertEqual(self.saved["thinned"]["from_keys_a_second"], 120)
        for way in WAYS:
            self.assertEqual(tuple(self.saved["thinned"][way]), LENGTHS)

    def test_a_file_grows_with_its_rate_and_only_by_its_keys(self):
        rows = [self.saved["rates"][rate] for rate in RATES]
        for slower, faster in itertools.pairwise(rows):
            self.assertLess(slower["keys"], faster["keys"])
            self.assertLess(slower["bytes_by_use"]["animation"], faster["bytes_by_use"]["animation"])
            # Everything but the keys is the same bytes, to within what a longer list of them costs the file's own text.
            self.assertLess(abs((faster["bytes"] - slower["bytes"]) - (faster["bytes_by_use"]["animation"] - slower["bytes_by_use"]["animation"])), 2000)

    def test_thirty_keys_a_second_stray_between_keys_and_one_hundred_and_twenty_do_not(self):
        self.assertLess(self.thirty["farthest_mm"]["keys"], 0.1)
        self.assertGreater(self.thirty["farthest_mm"]["off"], 10)
        self.assertEqual(self.thirty["farthest_in"], "03_Run")
        for rate in ("120", "240"):
            self.assertLess(self.saved["rates"][rate]["farthest_mm_at_any_moment"], 0.1)
        self.assertGreater(self.saved["rates"]["120"]["bytes"] - self.thirty["bytes"], 1_000_000)

    def test_farthest_first_leaves_no_key_out_that_is_beyond_its_tolerance(self):
        for length, row in self.farthest.items():
            with self.subTest(length=length):
                left = row["farthest_key_left_out"]
                self.assertEqual(row["tolerance_mm_at_one_metre"], float(length))
                self.assertLessEqual(left["rotation_mm_at_one_metre"], float(length) * (1 + 1e-6))
                self.assertLessEqual(left["translation_mm"], float(length) * (1 + 1e-6))
                self.assertLessEqual(left["scale_mm_in_a_metre"], float(length) * (1 + 1e-6))

    def test_one_pass_leaves_keys_out_that_are_many_times_beyond_its_tolerance(self):
        for length, row in self.one_pass.items():
            with self.subTest(length=length):
                self.assertGreater(row["farthest_key_left_out"]["rotation_mm_at_one_metre"], 10 * float(length))

    def test_a_wider_tolerance_keeps_fewer_keys_and_strays_farther(self):
        for way in WAYS:
            rows = list(self.saved["thinned"][way].values())
            for finer, wider in itertools.pairwise(rows):
                with self.subTest(way=way, wider=wider["tolerance_mm_at_one_metre"]):
                    self.assertGreater(finer["keys"], wider["keys"])
                    self.assertGreater(finer["bytes"], wider["bytes"])
                    self.assertLess(finer["farthest_mm_at_any_moment"], wider["farthest_mm_at_any_moment"])

    def test_no_thinned_file_holds_a_key_the_whole_file_does_not(self):
        whole = self.saved["rates"]["120"]["keys"]
        for way in WAYS:
            for length, row in self.saved["thinned"][way].items():
                with self.subTest(way=way, length=length):
                    counts = row["keys_by_clip"]
                    self.assertEqual(set(counts), set(CLIPS))
                    self.assertLess(row["keys"], whole)
                    self.assertTrue(all(0 < clip["kept"] <= clip["keys"] for clip in counts.values()))
                    self.assertEqual(sum(clip["keys"] for clip in counts.values()), whole)
                    self.assertEqual(sum(clip["kept"] for clip in counts.values()), row["keys"])

    def test_at_one_tolerance_one_pass_keeps_fewer_keys_and_strays_farther(self):
        for length in LENGTHS:
            with self.subTest(length=length):
                self.assertLess(self.one_pass[length]["keys"], self.farthest[length]["keys"])
                self.assertGreater(self.one_pass[length]["farthest_mm_at_any_moment"], 2 * self.farthest[length]["farthest_mm_at_any_moment"])

    def test_the_kept_file_is_the_finest_farthest_first_file_no_larger_than_thirty_keys(self):
        kept = self.saved["kept"]
        self.assertEqual((kept["way"], f"{kept['tolerance_mm_at_one_metre']:g}"), ("farthest", "0.01"))
        row = self.farthest["0.01"]
        self.assertLess(row["bytes"], self.thirty["bytes"])
        self.assertGreater(self.farthest["0.003"]["bytes"], self.thirty["bytes"])
        # The kept file is that file with what it says of itself changed, which is text of another length.
        self.assertLess(abs(kept["bytes"] - row["bytes"]), 400)
        self.assertLess(kept["bytes"], self.thirty["bytes"])

    def test_the_kept_file_is_nearer_the_study_than_thirty_keys_at_every_kind_of_moment_but_the_keys(self):
        row = self.farthest["0.01"]
        self.assertLess(row["farthest_mm_at_any_moment"], 0.3)
        for kind in ("between", "frames", "fine", "off"):
            self.assertLess(row["farthest_mm"][kind], self.thirty["farthest_mm"][kind] / 40)
        self.assertGreater(row["farthest_mm"]["keys"], self.thirty["farthest_mm"]["keys"])

    def test_the_kept_file_says_what_it_is_and_keeps_its_four_clips(self):
        kept = self.saved["kept"]
        self.assertEqual(kept["says_it_is"], "export-keys-v1")
        self.assertIn("A measured study, not a corrected Tyrannosaurus.", kept["changes"])
        self.assertIn("Keyed where the motion needs a key", kept["changes"])
        # It is the tenth refit's animal and says everything the second export's file says of it.
        self.assertIn("belly brought down over the bones of the trunk", kept["changes"])
        self.assertEqual(list(kept["clips"]), list(CLIPS))
        for name, told in self.second["file"]["clips"].items():
            with self.subTest(clip=name):
                clip = kept["clips"][name]
                self.assertEqual((clip["seconds"], clip["joint_channels"], clip["weight_channels"]), (told["seconds"], told["joint_channels"], told["weight_channels"]))
                # The most keys any one value keeps is no more than the whole clip at 120 a second.
                self.assertLessEqual(clip["keys"], round(told["seconds"] * 120) + 1)

    def test_blenders_importer_draws_the_kept_file_as_the_player_does(self):
        for clip, row in self.saved["kept"]["reopened_in_blender"].items():
            with self.subTest(clip=clip):
                self.assertLess(row["farthest_mm"], 0.3)

    def test_the_chart_is_the_saved_numbers_drawn_again(self):
        self.assertEqual(drawing.figure(self.saved), (REVIEW / "keys.svg").read_text())

    def test_the_pictures_the_page_shows_are_there(self):
        page = (REVIEW / "README.md").read_text()
        for name in ("run-off.webp", "run-off-close.webp", "attack-off.webp", "attack-off-close.webp", "keys.svg"):
            with self.subTest(name=name):
                self.assertTrue((REVIEW / name).is_file())
                self.assertIn(f"]({name})", page)


if __name__ == "__main__":
    unittest.main()
