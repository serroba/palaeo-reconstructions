"""The numbers saved by `tools/crossing_depth.py`, read again.

The study asks which of a skin's crossing pairs a file and its study
disagree on. These tests need neither Blender nor the study: they read
`depth.json` and the third export's `export.json` beside it and check
that what the page says of them is what they hold, and that the numbers
agree among themselves. Whether a second run gives the same numbers is
`just crossing-depth --verify`.
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
REVIEW = REVIEWS / "crossing-depth-v1"
CLIPS = ("01_Idle", "02_Walk", "03_Run", "04_Attack")
SORTS = ("nothing", "under 0.001", "0.001 to 0.01", "0.01 to 0.1", "0.1 to 1", "1 to 3.16", "3.16 to 10", "10 to 30", "over 30")
ROW = ("pairs", "pairs_of_the_study", "only_here", "only_in_the_study", "frames_with_the_same_pairs", "frames_with_the_same_count")
FLOORS = ("0", "0.001", "0.01", "0.1", "1")


class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.told = json.loads((REVIEW / "depth.json").read_text(encoding="utf-8"))
        cls.export = json.loads((REVIEWS / "refit-export-v3" / "export.json").read_text(encoding="utf-8"))
        cls.study = cls.told["the_study_where_the_export_counts_it"]
        cls.file = cls.told["the_file"]
        cls.thirty = cls.told["the_thirty_key_file"]
        cls.stand = cls.told["the_study_on_its_stand"]
        cls.jostled = cls.told["the_study_jostled_mm"]
        cls.alone = cls.told["two_triangles_alone"]
        cls.beside = {"the file": cls.file, "the thirty-key file": cls.thirty, "the stand": cls.stand, **{f"jostled {length}": one for length, one in cls.jostled.items()}}

    def test_the_animal_and_the_file_are_the_third_exports(self):
        self.assertEqual(self.told["study"], self.export["study"]["file"])
        self.assertEqual(self.told["study_numbers_sha256"], self.export["study"]["numbers_sha256"])
        self.assertEqual(self.told["file_sha256"], self.export["file"]["sha256"])
        self.assertEqual(self.told["frames"], 389)
        self.assertEqual(self.told["blender"].split()[0], "5.2.3")

    def test_the_rule_read_is_the_motion_checks(self):
        self.assertAlmostEqual(self.told["rule"]["sharing_one_corner_floor_mm"], 3.1623, places=4)
        self.assertEqual(self.told["rule"]["sharing_two_corners"], "never a pair")

    def test_the_tree_counts_the_file_and_the_study_as_the_third_export_did(self):
        saved, thirty = self.export["crossings"]["all"], self.export["with_thirty_keys_a_second"]["crossings"]["all"]
        self.assertEqual((self.file["pairs"], self.file["pairs_of_the_study"]), (saved["pairs"], saved["pairs_of_the_study_in_the_same_place"]))
        self.assertEqual((self.file["only_here"], self.file["only_in_the_study"]), (saved["pairs_only_in_the_file"], saved["pairs_only_in_the_study"]))
        self.assertEqual((self.file["frames_with_the_same_pairs"], self.file["frames_with_the_same_count"]), (saved["frames_with_the_same_pairs"], saved["frames_with_the_same_count"]))
        self.assertEqual((self.thirty["pairs"], self.thirty["only_here"], self.thirty["only_in_the_study"]), (thirty["pairs"], thirty["pairs_only_in_the_file"], thirty["pairs_only_in_the_study"]))
        self.assertEqual(self.study["pairs"], saved["pairs_of_the_study_in_the_same_place"])
        self.assertEqual(self.stand["pairs_the_refit_saved"], saved["pairs_the_study_saved"])

    def test_every_pair_of_the_study_shares_one_corner_or_none(self):
        self.assertEqual(self.study["sharing_none"]["pairs"] + self.study["sharing_one"]["pairs"], self.study["pairs"])
        for kind in ("sharing_none", "sharing_one"):
            with self.subTest(kind=kind):
                self.assertEqual(sum(self.study[kind]["by_length_mm"].values()), self.study[kind]["pairs"])
                self.assertEqual(tuple(self.study[kind]["by_length_mm"]), SORTS)

    def test_every_pair_the_tree_has_is_a_pair_by_the_lengths(self):
        self.assertEqual(self.study["in_one_plane"], 0)
        self.assertEqual(self.study["sharing_one"]["a_pair_by_the_length_too"], self.study["sharing_one"]["pairs"])
        self.assertEqual(self.study["sharing_none"]["a_pair_by_the_length_too"], self.study["sharing_none"]["pairs"])
        self.assertEqual(self.study["sharing_one"]["read_one_by_one"]["the_tree_has_that_the_lengths_do_not"], 0)
        self.assertEqual(self.study["sharing_none"]["searched_with_no_tree"]["the_tree_has_that_the_lengths_do_not"], 0)
        # A pair on a corner is one only above the floor, so the tree has none shorter.
        on_a_corner = self.study["sharing_one"]["by_length_mm"]
        self.assertEqual(sum(on_a_corner[sort] for sort in SORTS[:6]), 0)

    def test_with_no_corner_in_common_the_tree_has_all_but_grazes(self):
        searched = self.study["sharing_none"]["searched_with_no_tree"]
        self.assertEqual(searched["of_them_the_tree_has"], self.study["sharing_none"]["pairs"])
        missed = searched["pairs_by_the_lengths"] - searched["of_them_the_tree_has"]
        self.assertEqual(sum(searched["by_length_mm_of_those_the_tree_has_not"].values()), missed)
        self.assertLess(missed, 0.002 * searched["pairs_by_the_lengths"])
        self.assertEqual(searched["by_length_mm_of_those_the_tree_has_not"]["under 0.001"], missed)
        self.assertLess(searched["longest_mm_the_tree_has_not"], 0.001)

    def test_on_a_corner_the_tree_has_under_two_thirds(self):
        read = self.study["sharing_one"]["read_one_by_one"]
        self.assertEqual(read["of_them_the_tree_has"], self.study["sharing_one"]["pairs"])
        self.assertAlmostEqual(read["share_the_tree_has"], read["of_them_the_tree_has"] / read["pairs_by_the_lengths"], places=4)
        self.assertGreater(read["share_the_tree_has"], 0.5)
        self.assertLess(read["share_the_tree_has"], 0.667)
        self.assertEqual(sum(read["by_length_mm"].values()), read["pairs_by_the_lengths"])
        self.assertEqual(sum(read["by_length_mm_of_those_the_tree_has"].values()) + sum(read["by_length_mm_of_those_the_tree_has_not"].values()), read["pairs_by_the_lengths"])
        # Those it has not are no shorter than those it has.
        self.assertGreater(read["length_mm_half_under_of_those_the_tree_has_not"], 0.8 * read["length_mm_half_under_of_those_the_tree_has"])
        self.assertEqual(self.study["by_the_lengths"], read["pairs_by_the_lengths"] + self.study["sharing_none"]["searched_with_no_tree"]["pairs_by_the_lengths"])

    def test_the_clips_add_up_to_the_whole(self):
        clips = self.study["by_clip"]
        self.assertEqual(tuple(clips), CLIPS)
        self.assertEqual(sum(clip["frames"] for clip in clips.values()), 389)
        self.assertEqual(sum(clip["pairs_the_tree_has"] for clip in clips.values()), self.study["pairs"])
        self.assertEqual(sum(clip["pairs_by_the_lengths"] for clip in clips.values()), self.study["by_the_lengths"])
        self.assertEqual(sum(clip["on_a_corner_by_the_lengths"] for clip in clips.values()), self.study["sharing_one"]["read_one_by_one"]["pairs_by_the_lengths"])
        self.assertEqual(sum(clip["of_them_the_tree_has"] for clip in clips.values()), self.study["sharing_one"]["pairs"])
        for name, one in self.beside.items():
            for count in ("by_the_tree", "by_the_lengths"):
                whole = one if count == "by_the_tree" else one["by_the_lengths_with_a_floor_mm"]["0"]
                for key in ROW:
                    with self.subTest(skin=name, count=count, key=key):
                        self.assertEqual(sum(clip[count][key] for clip in one["by_clip"].values()), whole[key])

    def test_in_every_clip_the_tree_has_under_two_thirds_of_the_pairs_on_a_corner(self):
        for name, clip in self.study["by_clip"].items():
            with self.subTest(clip=name):
                self.assertLess(clip["of_them_the_tree_has"], 0.667 * clip["on_a_corner_by_the_lengths"])
                self.assertGreater(clip["of_them_the_tree_has"], 0.5 * clip["on_a_corner_by_the_lengths"])
                self.assertGreater(clip["pairs_by_the_lengths"], clip["pairs_the_tree_has"])

    def test_alone_the_two_triangles_are_answered_as_in_the_whole_skin(self):
        read = self.study["sharing_one"]["read_one_by_one"]
        self.assertEqual(self.alone["pairs"], read["pairs_by_the_lengths"])
        self.assertEqual(self.alone["the_whole_skins_tree_has"], read["of_them_the_tree_has"])
        self.assertEqual(self.alone["both_trees_answer_alike"], self.alone["pairs"])
        self.assertEqual(self.alone["a_tree_of_the_two_has"], read["of_them_the_tree_has"])

    def test_no_pair_on_a_corner_is_a_pair_however_it_is_listed(self):
        self.assertEqual(self.alone["had_in_every_listing"], 0)
        self.assertLess(self.alone["had_in_no_listing"], 0.001 * self.alone["pairs"])
        self.assertEqual(self.alone["had_in_some_and_not_others"], self.alone["pairs"] - self.alone["had_in_no_listing"])
        many = self.alone["pairs_by_how_many_of_18_listings_have_them"]
        self.assertEqual(sum(many.values()), self.alone["pairs"])
        # Either triangle first gives the same answer, so a pair is had in an even number of the eighteen. Second in neither list is eight of them.
        self.assertTrue(all(int(listings) % 2 == 0 for listings in many))
        self.assertGreater(sum(count for listings, count in many.items() if int(listings) >= 8), 0.995 * self.alone["pairs"])
        self.assertNotIn("18", many)

    def test_the_search_answers_as_the_arithmetic_foretells(self):
        told = self.alone["foretold"]
        joins, others = told["of_pairs_lying_side_along_side"], told["of_the_other_pairs"]
        self.assertEqual(told["listings"], 18 * self.alone["pairs"])
        self.assertGreater(told["the_tree_answers_as_foretold"], 0.995 * told["listings"])
        # It is never the search that has a pair the arithmetic gives up.
        self.assertEqual(told["none_foretold_and_the_tree_has_one"], 0)
        self.assertEqual(told["a_pair_foretold_and_the_tree_has_none"], told["listings"] - told["the_tree_answers_as_foretold"])
        # Every listing not as foretold is of a pair that lies side along side.
        self.assertEqual(others["the_tree_answers_as_foretold"], others["listings"])
        self.assertEqual(joins["pairs"] + others["pairs"], self.alone["pairs"])
        self.assertEqual(joins["listings"] + others["listings"], told["listings"])
        self.assertEqual(joins["listings"], 18 * joins["pairs"])
        self.assertEqual(joins["the_tree_answers_as_foretold"] + others["the_tree_answers_as_foretold"], told["the_tree_answers_as_foretold"])
        self.assertGreater(told["the_whole_skins_tree_answers_as_foretold"], 0.99 * self.alone["pairs"])
        self.assertGreater(told["a_metre_along_the_tree_of_the_two_answers_as_foretold"], 0.99 * self.alone["pairs"])

    def test_the_pairs_nearest_to_not_being_pairs_lie_side_along_side(self):
        read = self.study["sharing_one"]["read_one_by_one"]
        near, beside = read["with_a_far_corner_under_a_thousandth_of_a_millimetre_off_the_other_plane"], read["lying_side_along_side"]
        off = read["by_how_near_a_far_corner_stands_to_the_other_plane_mm"]
        self.assertEqual(tuple(off), SORTS)
        self.assertEqual(sum(off.values()), read["pairs_by_the_lengths"])
        for sort in SORTS:
            with self.subTest(sort=sort):
                self.assertEqual(read["of_those_the_tree_has"][sort] + read["of_those_the_tree_has_not"][sort], off[sort])
                self.assertLessEqual(beside["by_how_near_a_far_corner_stands_to_the_other_plane_mm"][sort], off[sort])
        self.assertEqual(near["pairs"], off["nothing"] + off["under 0.001"])
        self.assertGreater(near["of_them_lying_side_along_side"], 0.95 * near["pairs"])
        self.assertEqual(near["pairs_farther_off_that_lie_side_along_side"], 0)
        self.assertEqual(beside["pairs"], near["of_them_lying_side_along_side"] + near["pairs_farther_off_that_lie_side_along_side"])
        self.assertEqual(sum(beside["by_how_near_a_far_corner_stands_to_the_other_plane_mm"].values()), beside["pairs"])
        self.assertEqual(self.alone["foretold"]["of_pairs_lying_side_along_side"]["pairs"], beside["pairs"])
        # Between a thousandth and a hundredth of a millimetre there is next to nothing: the joins stand apart from the crossings.
        self.assertLess(off["0.001 to 0.01"], 0.05 * min(near["pairs"], off["0.01 to 0.1"]))
        joins = self.told["of_them_lying_side_along_side"]
        self.assertLessEqual(joins["fewest_in_a_frame"], joins["most_in_a_frame"])
        self.assertLess(joins["most_in_a_frame"], 0.01 * self.told["triangles_with_just_one_corner_in_common"])

    def test_with_a_floor_a_skin_has_the_studys_pairs_in_nearly_every_frame(self):
        self.assertEqual(self.study["by_the_lengths_with_a_floor_mm"]["0"], self.study["by_the_lengths"])
        counts = [self.study["by_the_lengths_with_a_floor_mm"][floor] for floor in FLOORS]
        self.assertEqual(counts, sorted(counts, reverse=True))
        for floor in FLOORS:
            with self.subTest(floor=floor):
                self.assertEqual(sum(clip["pairs_by_the_lengths_with_a_floor_mm"][floor] for clip in self.study["by_clip"].values()), self.study["by_the_lengths_with_a_floor_mm"][floor])
        for name, one in self.beside.items():
            rows = one["by_the_lengths_with_a_floor_mm"]
            with self.subTest(skin=name):
                self.assertEqual(tuple(rows), FLOORS)
                for floor in FLOORS:
                    self.assertEqual(rows[floor]["pairs_of_the_study"], self.study["by_the_lengths_with_a_floor_mm"][floor])
        for name in ("the file", "the stand"):
            rows = self.beside[name]["by_the_lengths_with_a_floor_mm"]
            with self.subTest(skin=name):
                self.assertLess(rows["0.1"]["only_here"] + rows["0.1"]["only_in_the_study"], 0.1 * (rows["0"]["only_here"] + rows["0"]["only_in_the_study"]))
                self.assertGreater(rows["0.1"]["frames_with_the_same_pairs"], 0.9 * self.told["frames"])
                self.assertGreater(rows["0.001"]["frames_with_the_same_pairs"], rows["0"]["frames_with_the_same_pairs"])

    def test_where_the_corner_in_common_stands_settles_the_answer(self):
        table = self.alone["by_where_the_corner_in_common_stands"]
        had, asked = table["had"], table["asked"]
        # Each of eighteen listings puts the corner in one of nine cells, each cell twice.
        self.assertTrue(all(cell == 2 * self.alone["pairs"] for row in asked for cell in row))
        # Second in both lists: never. Second in neither: all but a handful. Second in one: under half.
        self.assertEqual(had[1][1], 0)
        for lead, follow in ((0, 0), (0, 2), (2, 0), (2, 2)):
            with self.subTest(lead=lead, follow=follow):
                self.assertGreater(had[lead][follow], 0.99 * asked[lead][follow])
        for lead, follow in ((0, 1), (1, 0), (1, 2), (2, 1)):
            with self.subTest(lead=lead, follow=follow):
                self.assertGreater(had[lead][follow], 0.3 * asked[lead][follow])
                self.assertLess(had[lead][follow], 0.5 * asked[lead][follow])
        # Which triangle comes first does not matter.
        self.assertEqual((had[0][1], had[1][2], had[0][2]), (had[1][0], had[2][1], had[2][0]))
        self.assertEqual(sum(many * count for many, count in ((int(many), count) for many, count in self.alone["pairs_by_how_many_of_18_listings_have_them"].items())), sum(cell for row in had for cell in row))

    def test_a_metre_along_some_answers_change(self):
        self.assertLess(self.alone["the_tree_of_the_two_answers_alike_a_metre_along"], 0.9 * self.alone["pairs"])
        self.assertGreater(self.alone["the_tree_of_the_two_answers_alike_a_metre_along"], 0.7 * self.alone["pairs"])

    def test_the_pairs_that_differ_by_the_tree_are_pairs_on_a_corner_that_both_skins_have(self):
        for name, one in self.beside.items():
            differing = one["that_differ"]
            with self.subTest(skin=name):
                self.assertEqual(differing["pairs"], one["only_here"] + one["only_in_the_study"])
                self.assertEqual(differing["sharing_one"]["pairs"] + differing["sharing_none"]["pairs"], differing["pairs"])
                says = differing["sharing_one"]["by_what_the_lengths_say"]
                self.assertEqual(sum(says.values()), differing["sharing_one"]["pairs"])
                # A pair the search has is one by the lengths in the skin it has it in, but for a handful at the floor itself.
                self.assertLessEqual(says["it is a pair in neither"] + says["it is a pair in the other only"], 0.002 * differing["sharing_one"]["pairs"])
                self.assertEqual(one["in_both"], one["pairs"] - one["only_here"])
        for name in ("the file", "the thirty-key file", "the stand", "jostled 0.001", "jostled 0.01"):
            differing = self.beside[name]["that_differ"]
            with self.subTest(skin=name):
                self.assertGreater(differing["sharing_one"]["pairs"], 0.8 * differing["pairs"])
                # The farther a skin is jostled, the more of what differs is a pair it has made or unmade.
                least = 0.7 if name.startswith("jostled") else 0.85
                self.assertGreater(differing["sharing_one"]["by_what_the_lengths_say"]["it is a pair in both"], least * differing["sharing_one"]["pairs"])
                # With no corner in common, what differs is a graze.
                self.assertLess(differing["sharing_none"]["length_mm_half_under_where_it_is_a_pair"], 0.01)

    def test_counted_by_the_lengths_fewer_pairs_differ(self):
        for name in ("the file", "the thirty-key file", "the stand", "jostled 0.001", "jostled 0.01"):
            one = self.beside[name]
            read = one["by_the_lengths_with_a_floor_mm"]["0"]
            with self.subTest(skin=name):
                self.assertLess(read["only_here"] + read["only_in_the_study"], 0.5 * (one["only_here"] + one["only_in_the_study"]))
                self.assertGreater(read["frames_with_the_same_pairs"], one["frames_with_the_same_pairs"])
                self.assertEqual(one["frames_with_the_same_pairs"], 0)
                self.assertGreater(read["pairs"], one["pairs"])
                self.assertEqual(read["pairs_of_the_study"], self.study["by_the_lengths"])

    def test_what_still_differs_by_the_lengths_adds_up(self):
        for name, one in self.beside.items():
            still, read = one["by_the_lengths_that_differ"], one["by_the_lengths_with_a_floor_mm"]["0"]
            with self.subTest(skin=name):
                self.assertEqual(still["pairs"], read["only_here"] + read["only_in_the_study"])
                self.assertEqual(still["sharing_none"]["pairs"] + still["sharing_one"]["pairs"], still["pairs"])
                self.assertEqual(sum(still["sharing_one"]["by_length_mm_where_it_is_a_pair"].values()), still["sharing_one"]["pairs"])
                self.assertEqual(sum(still["sharing_none"]["by_length_mm_where_it_is_a_pair"].values()), still["sharing_none"]["pairs"])
                self.assertEqual(sum(still["sharing_one"]["by_how_near_a_far_corner_stands_to_the_other_plane_mm"].values()), still["sharing_one"]["pairs"])
                self.assertLessEqual(still["sharing_one"]["lying_side_along_side"], still["sharing_one"]["pairs"])
        # Between the file and the study, a pair on a corner that only one has shares centimetres there and next to nothing in the other, with a far corner a hair off a plane.
        on_a_corner = self.file["by_the_lengths_that_differ"]["sharing_one"]
        self.assertEqual(sum(on_a_corner["by_length_mm_where_it_is_a_pair"][sort] for sort in SORTS[:7]), 0)
        self.assertGreater(on_a_corner["sharing_nothing_where_it_is_not"], 0.95 * on_a_corner["pairs"])
        self.assertLess(on_a_corner["a_far_corner_stands_off_mm_half_under"], 0.001)

    def test_each_skin_is_as_far_from_the_study_as_it_was_made_to_be(self):
        # The file is the third export's: a quarter of a millimetre at most. A skin jostled by a length is within a few of it.
        self.assertLess(self.file["farthest_from_the_study_mm"], 0.25)
        self.assertLess(self.stand["farthest_from_the_study_mm"], 0.01)
        for length, one in self.jostled.items():
            with self.subTest(length=length):
                self.assertGreater(one["farthest_from_the_study_mm"], 3 * float(length))
                self.assertLess(one["farthest_from_the_study_mm"], 12 * float(length))
                self.assertEqual(one["frames"], 389)

    def test_a_thousandth_of_a_millimetre_moves_the_trees_count(self):
        least = self.jostled["0.001"]
        self.assertLess(least["farthest_from_the_study_mm"], 0.012)
        self.assertGreater(least["only_here"] + least["only_in_the_study"], 0.05 * least["pairs"])
        self.assertEqual(least["frames_with_the_same_pairs"], 0)

    def test_the_stand_gives_the_refits_saved_count_in_few_frames(self):
        self.assertLess(self.stand["frames_with_the_count_the_refit_saved"], self.told["frames"])
        self.assertEqual(self.stand["frames"], self.told["frames"])

    def test_the_map_is_of_a_frame_measured_and_the_page_shows_it(self):
        mapped = self.told["mapped"]
        self.assertEqual((mapped["clip"], mapped["frame"]), ("04_Attack", 30))
        self.assertLess(mapped["of_them_the_tree_has"], mapped["pairs_on_a_corner_by_the_lengths"])
        self.assertGreater(mapped["of_them_the_tree_has"], 0)
        self.assertTrue((REVIEW / "where-the-tree-misses.webp").is_file())
        page = (REVIEW / "README.md").read_text(encoding="utf-8")
        self.assertIn("(where-the-tree-misses.webp)", page)
        self.assertIn("(depth.json)", page)


if __name__ == "__main__":
    unittest.main()
