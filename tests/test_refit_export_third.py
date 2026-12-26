"""The twelfth refit's animal exported to glTF with its keys thinned: what the saved numbers say.

The third export is the same tool told to write another refit and to
key the file where its motion needs a key. These tests read the numbers
saved beside its review page and set them beside the twelfth refit's,
the second export's, the study of how such a file is keyed and the
catalogue's record of the reference. They check that the numbers agree
with each other, not that the animal is right. The thinning itself is
tested in `test_gltf_keys.py`, and what a run is told in
`test_export_job.py`.
"""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECIES = ROOT / "species" / "tyrannosaurus-rex"
REVIEWS = SPECIES / "reviews"
REVIEW = REVIEWS / "refit-export-v3"
TWELFTH = REVIEWS / "refit-v12" / "refit.json"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
PARTS = ("Tirannosaurus_Rex_v3", "TRex_Tongue", "Eye.L", "Eye.R", "Cornea.L", "Cornea.R")
KINDS = ("keys", "between", "frames", "fine", "off")


def farthest(played, kind):
    return max(played[clip][kind]["skin_farthest_mm"] for clip in CLIPS)


class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((REVIEW / "export.json").read_text())
        cls.second = json.loads((REVIEWS / "refit-export-v2" / "export.json").read_text())
        cls.keys = json.loads((REVIEWS / "export-keys-v1" / "keys.json").read_text())
        cls.twelfth = json.loads(TWELFTH.read_text())
        cls.manifest = json.loads((SPECIES / "manifest.json").read_text())
        cls.reference = cls.manifest["reference"]
        cls.model = cls.saved["played_by_the_specification"]
        cls.thirty = cls.saved["with_thirty_keys_a_second"]
        cls.every = cls.saved["with_every_key_on_a_frame"]

    def test_the_study_is_the_twelfth_refits_and_its_numbers_are_the_ones_in_the_repository(self):
        study = self.saved["study"]
        self.assertEqual(self.saved["version"], "refit-export-v3")
        self.assertEqual(study["numbers"], "species/tyrannosaurus-rex/reviews/refit-v12/refit.json")
        self.assertEqual(study["numbers_sha256"], hashlib.sha256(TWELFTH.read_bytes()).hexdigest())
        self.assertEqual(study["animal"], "Knees turned a third time for the wider flank")
        self.assertEqual(study["plays"], {clip: self.twelfth["turned"][clip]["plays"] for clip in CLIPS})
        self.assertEqual({clip: name.split(" · ")[1] for clip, name in study["plays"].items()}, {"01_Idle": "body", "02_Walk": "body", "03_Run": "knees flank", "04_Attack": "knees flank"})
        self.assertAlmostEqual(study["metres_for_one_file_unit"], self.twelfth["metres_for_one_file_unit"], places=3)

    def test_the_file_keeps_what_the_site_asks_of_a_new_export(self):
        file = self.saved["file"]
        self.assertLessEqual(file["bytes"], self.reference["budget_bytes"])
        self.assertEqual(file["reference_bytes"], 6_047_200)
        self.assertEqual(file["extensions_used"], ["EXT_texture_webp"])
        self.assertLessEqual(set(file["extensions_required"]), {"EXT_texture_webp"})
        self.assertEqual(file["scene_roots"], file["reference_scene_roots"])
        self.assertEqual((file["joints"], file["triangles"]), (self.reference["joints"], self.reference["triangles"]))
        self.assertEqual(file["asset"]["copyright"], self.manifest["provenance"]["credit"])
        self.assertEqual(file["materials_stated_differently"], [])
        self.assertEqual(file["textures"], self.second["file"]["textures"])

    def test_the_file_says_what_was_changed_how_it_is_keyed_and_which_candidate_it_is(self):
        extras, before = self.saved["file"]["asset"]["extras"], self.second["file"]["asset"]["extras"]
        self.assertEqual(extras["candidate"], "refit-export-v3")
        self.assertIn("A measured study, not a corrected Tyrannosaurus.", extras["changes"])
        for said in ("flanks brought out over the bones of the trunk", "Keyed where the motion needs a key, not so many times a second."):
            self.assertIn(said, extras["changes"])
            self.assertNotIn(said, before["changes"])
        self.assertIn("right knee turned out in the run and the attack", extras["changes"])
        self.assertEqual((extras["license"], extras["source"]), (before["license"], before["source"]))

    def test_the_file_is_smaller_than_the_reference_and_than_the_same_animal_with_thirty_keys_a_second(self):
        file = self.saved["file"]
        self.assertEqual((file["bytes"], self.thirty["bytes"], self.every["bytes"]), (6_027_084, 6_095_724, 7_259_928))
        self.assertEqual(file["reference_bytes"] - file["bytes"], 20_116)
        self.assertEqual(self.thirty["bytes"] - file["bytes"], 68_640)
        # Only the keys differ between the three files of this animal.
        for use in ("textures", "geometry", "morph_targets"):
            self.assertEqual(file["bytes_by_use"][use], self.thirty["bytes_by_use"][use])
            self.assertEqual(file["bytes_by_use"][use], self.every["bytes_by_use"][use])
        self.assertEqual([found["bytes_by_use"]["animation"] for found in (file, self.thirty, self.every)], [317_164, 405_100, 1_569_052])
        # The reference's keys take what thirty keys a second take here, and the model's take 87 kB less.
        self.assertLess(abs(file["reference_bytes_by_use"]["animation"] - self.thirty["bytes_by_use"]["animation"]), 1_000)
        self.assertEqual(file["reference_bytes_by_use"]["animation"] - file["bytes_by_use"]["animation"], 87_168)

    def test_the_thirty_key_file_of_this_animal_is_the_second_exports_but_for_its_words_and_its_keys_values(self):
        before = self.second["file"]
        self.assertEqual(self.thirty["bytes_by_use"], before["bytes_by_use"])
        self.assertEqual(self.thirty["clips"], before["clips"])
        self.assertEqual(self.thirty["keys"], self.keys["rates"]["30"]["keys"])
        longer = len(self.saved["file"]["asset"]["extras"]["changes"].encode()) - len(before["asset"]["extras"]["changes"].encode())
        # A GLB pads its text to a multiple of four bytes, so the file grows by the words rounded to that.
        self.assertLess(abs((self.thirty["bytes"] - before["bytes"]) - longer), 4)

    def test_the_keys_were_thinned_farthest_first_to_a_hundredth_of_a_millimetre(self):
        keyed = self.saved["export"]["keyed"]
        self.assertEqual((keyed["from_keys_a_second"], keyed["tolerance_mm_at_one_metre"]), (120, 0.01))
        self.assertIn("farthest key first", keyed["procedure"])
        self.assertEqual((keyed["keys_before"], keyed["keys_kept"]), (self.every["keys"], self.saved["file"]["keys"]))
        self.assertEqual((keyed["keys_before"], keyed["keys_kept"], self.thirty["keys"]), (99_563, 17_938, 26_231))
        self.assertEqual(sum(clip["keys"] for clip in keyed["keys_by_clip"].values()), keyed["keys_before"])
        self.assertEqual(sum(clip["kept"] for clip in keyed["keys_by_clip"].values()), keyed["keys_kept"])
        self.assertEqual((keyed["values_thinned"], keyed["values_left_as_they_are"]), (229, 779))
        for kind, length in keyed["farthest_key_left_out"].items():
            with self.subTest(kind=kind):
                self.assertLessEqual(length, keyed["tolerance_mm_at_one_metre"])
        self.assertGreater(keyed["farthest_key_left_out"]["rotation_mm_at_one_metre"], 0.0099)

    def test_it_keeps_all_but_five_of_the_keys_the_tenth_refits_animal_kept(self):
        # The two animals differ in the flanks and in how far the right knee is turned in the run and the attack.
        tenth = self.keys["thinned"]["farthest"]["0.01"]
        keyed = self.saved["export"]["keyed"]
        self.assertEqual(tenth["keys"] - keyed["keys_kept"], 5)
        for clip in ("01_Idle", "02_Walk"):
            self.assertEqual(keyed["keys_by_clip"][clip], tenth["keys_by_clip"][clip])
        for clip in ("03_Run", "04_Attack"):
            self.assertNotEqual(keyed["keys_by_clip"][clip]["kept"], tenth["keys_by_clip"][clip]["kept"])
            self.assertEqual(keyed["keys_by_clip"][clip]["keys"], tenth["keys_by_clip"][clip]["keys"])

    def test_the_clips_keep_their_names_and_lengths_and_no_value_has_more_keys_than_a_frame_each(self):
        file = self.saved["file"]
        self.assertEqual(list(file["clips"]), list(CLIPS))
        for clip, found in file["clips"].items():
            with self.subTest(clip=clip):
                seconds = self.reference["clips_seconds"][clip]
                self.assertAlmostEqual(found["seconds"], seconds, places=3)
                self.assertEqual((found["joint_channels"], found["weight_channels"]), (252, 0))
                self.assertLess(found["keys"], round(seconds * 120) + 1)
                self.assertGreater(found["keys"], file["reference_clips"][clip]["keys"] // 2)
        self.assertEqual(file["keys_blended"], ["LINEAR", "STEP"])
        self.assertEqual(file["bytes_by_use"]["morph_targets"], 0)

    def test_sixteen_shape_keys_are_written_into_the_skin_the_flank_last(self):
        mixed, before = self.saved["export"]["shape_keys_written_into_the_skin"], self.second["export"]["shape_keys_written_into_the_skin"]
        self.assertEqual(len(mixed), 16)
        self.assertEqual(mixed[:15], before)
        self.assertEqual(mixed[15], "Flank over its bones at 1")

    def test_no_weight_is_lost_and_every_point_of_the_study_is_drawn(self):
        study = self.saved["study"]
        self.assertEqual((study["skin_points_on_more_than_four_joints"], study["most_joints_on_a_skin_point"], study["largest_share_of_weight_beyond_four_joints"]), (0, 4, 0.0))
        for part in PARTS:
            with self.subTest(part=part):
                found = self.saved["points_matched"][part]
                self.assertEqual(found["not_drawn"], 0)
                self.assertEqual(found["of_the_study_drawn_by_their_own"] + found["drawn_by_a_twin_that_rests_and_moves_with_them"], found["in_the_study"])
                self.assertEqual(found["in_the_file"], self.saved["file"]["points"][part])
        self.assertEqual(self.saved["points_matched"], self.second["points_matched"])

    def test_it_was_compared_at_every_kind_of_moment_the_keys_study_compared(self):
        compared = self.saved["compared"]
        self.assertEqual((compared["keys_a_second"], compared["between_keys_at"], compared["finer_keys_a_second"], compared["between_finer_keys_at"]), (30, 0.25, 120, 0.3))
        for clip in CLIPS:
            with self.subTest(clip=clip):
                self.assertEqual({kind: self.model[clip][kind]["moments"] for kind in KINDS}, self.keys["compared"]["moments"][clip])
        self.assertEqual(sum(self.model[clip][kind]["moments"] for clip in CLIPS for kind in ("fine", "off")), 3_892)

    def test_the_file_is_within_a_quarter_of_a_millimetre_of_the_study_at_every_moment_compared(self):
        for clip in CLIPS:
            for kind in KINDS:
                with self.subTest(clip=clip, kind=kind):
                    self.assertLess(self.model[clip][kind]["skin_farthest_mm"], 0.25)
                    self.assertLess(self.model[clip][kind]["skin_mean_mm"], 0.02)
        self.assertEqual([round(max(self.model[clip][kind]["skin_farthest_mm"] for kind in KINDS), 2) for clip in CLIPS], [0.24, 0.10, 0.08, 0.25])
        scale = self.saved["study"]["metres_for_one_file_unit"]
        others = max(value for clip in CLIPS for kind in KINDS for part, value in self.model[clip][kind]["farthest_units_by_part"].items() if part != PARTS[0])
        # The tongue, the eyes and the corneas ride on fewer joints than the skin of the trunk.
        self.assertLess(others * scale * 1000, 0.25)

    def test_with_thirty_keys_a_second_the_same_animal_strays_as_the_tenth_refits_did_and_farther_in_the_attack(self):
        played = self.thirty["played_by_the_specification"]
        self.assertLess(farthest(played, "keys"), 0.1)
        self.assertEqual([round(max(played[clip][kind]["skin_farthest_mm"] for kind in KINDS), 1) for clip in CLIPS], [0.0, 6.2, 20.7, 12.2])
        tenth = self.keys["rates"]["30"]["by_clip"]
        for clip, near in (("01_Idle", 0.01), ("02_Walk", 0.01), ("03_Run", 0.05)):
            self.assertAlmostEqual(played[clip]["fine"]["skin_farthest_mm"], tenth[clip]["fine"]["skin_farthest_mm"], delta=near)
        # The right knee is turned farther for the wider flank, and a new moment of the attack is the worst.
        self.assertGreater(played["04_Attack"]["fine"]["skin_farthest_mm"], tenth["04_Attack"]["fine"]["skin_farthest_mm"] + 2)
        self.assertEqual(played["04_Attack"]["fine"]["skin_farthest_at_seconds"], 1.25)
        self.assertAlmostEqual(tenth["04_Attack"]["fine"]["skin_farthest_at_seconds"], 3.0417, places=3)

    def test_the_file_is_nearer_than_thirty_keys_wherever_they_stray_and_a_little_farther_where_they_do_not(self):
        played = self.thirty["played_by_the_specification"]
        for clip, least in (("02_Walk", 25), ("03_Run", 100), ("04_Attack", 35)):
            for kind in ("between", "frames", "fine", "off"):
                with self.subTest(clip=clip, kind=kind):
                    self.assertGreater(played[clip][kind]["skin_farthest_mm"], least * self.model[clip][kind]["skin_farthest_mm"])
        for kind in KINDS:
            self.assertGreater(self.model["01_Idle"][kind]["skin_farthest_mm"], played["01_Idle"][kind]["skin_farthest_mm"])
        self.assertGreater(farthest(self.model, "keys"), farthest(played, "keys"))

    def test_with_every_key_on_a_frame_the_file_never_strays_and_is_a_fifth_larger(self):
        played = self.every["played_by_the_specification"]
        for kind in KINDS:
            self.assertLess(farthest(played, kind), 0.1)
        self.assertEqual(self.every["keys_a_second"], 120)
        self.assertGreater(self.every["bytes"] - self.saved["file"]["bytes"], 1_200_000)
        self.assertEqual(self.every["bytes"], self.saved["export"]["keyed"]["bytes_as_exported_with_every_key"] + (self.thirty["bytes"] - self.saved["export"]["bytes_as_exported"]))

    def test_blenders_importer_draws_the_file_as_the_player_does(self):
        for clip in CLIPS:
            with self.subTest(clip=clip):
                again = self.saved["reopened_in_blender"][clip]
                self.assertEqual(again["moments"], self.model[clip]["keys"]["moments"])
                self.assertAlmostEqual(again["farthest_mm"], self.model[clip]["keys"]["skin_farthest_mm"], delta=0.005)

    def test_the_crossings_the_study_saved_are_the_twelfth_refits(self):
        for found in (self.saved["crossings"], self.thirty["crossings"]):
            self.assertEqual(found["all"]["pairs_the_study_saved"], self.twelfth["totals"]["third"]["pairs"])
            self.assertEqual(found["all"]["frames"], 389)
            for clip, frames in CLIPS.items():
                with self.subTest(clip=clip):
                    self.assertEqual(found[clip]["frames"], frames)
                    self.assertEqual(found[clip]["pairs_the_study_saved"], sum(self.twelfth["by_frame"][clip]["third"]["pairs"]))
                    self.assertEqual(found[clip]["pairs"] - found[clip]["pairs_only_in_the_file"], found[clip]["pairs_of_the_study_in_the_same_place"] - found[clip]["pairs_only_in_the_study"])

    def test_keying_by_need_does_not_make_the_files_crossings_the_studys(self):
        mine, theirs = self.saved["crossings"]["all"], self.thirty["crossings"]["all"]
        self.assertEqual((mine["pairs"], theirs["pairs"], mine["pairs_of_the_study_in_the_same_place"], mine["pairs_the_study_saved"]), (23_618, 23_598, 23_558, 23_257))
        self.assertEqual(mine["pairs_of_the_study_in_the_same_place"], theirs["pairs_of_the_study_in_the_same_place"])
        # Not one frame of either file has just the study's pairs, though the model is within a quarter of a millimetre in all of them.
        self.assertEqual((mine["frames_with_the_same_pairs"], theirs["frames_with_the_same_pairs"]), (0, 0))
        self.assertEqual((mine["frames_with_the_same_count"], theirs["frames_with_the_same_count"]), (63, 54))
        self.assertEqual((mine["pairs_only_in_the_file"] + mine["pairs_only_in_the_study"], theirs["pairs_only_in_the_file"] + theirs["pairs_only_in_the_study"]), (2_846, 2_968))
        # Either file's count is within a third of a hundredth of the study's, and the study's own count moves more with where it stands.
        for found in (mine, theirs):
            self.assertLess(abs(found["pairs"] - found["pairs_of_the_study_in_the_same_place"]) / found["pairs_of_the_study_in_the_same_place"], 0.003)
        self.assertEqual(mine["pairs_of_the_study_in_the_same_place"] - mine["pairs_the_study_saved"], 301)

    def test_the_files_normals_are_the_studys_and_the_eyes_are_the_references(self):
        normals = self.saved["normals"]
        self.assertLess(normals["from_the_study's_own_degrees"]["max"], 0.01)
        self.assertEqual(normals["normals_with_none_of_the_study's"], 0)
        for found in normals["parts_no_refit_reshaped_against_the_reference"].values():
            self.assertGreater(found["points_in_the_reference's_place"], 2000)
            self.assertEqual(found["most_degrees"], 0.0)
        self.assertEqual(normals["places_on_the_texture"], normals["reference_places_on_the_texture"])

    def test_the_wider_flank_is_lit_all_but_as_the_second_exports_skin_is(self):
        mine, was = self.saved["normals"]["off_its_own_surface_degrees"], self.second["normals"]["off_its_own_surface_degrees"]
        self.assertEqual([round(found["mean"], 1) for found in (mine, was)], [6.4, 6.4])
        self.assertLess(abs(mine["mean"] - was["mean"]), 0.05)

    def test_at_the_start_of_its_idle_it_stands_just_where_the_second_export_does(self):
        # The flanks are neither the lowest nor the widest of the animal, and no knee is turned in the idle.
        self.assertEqual(self.saved["stands"], self.second["stands"])
        mine, theirs = self.saved["stands"]["exported"], self.saved["stands"]["reference"]
        self.assertLess(abs(mine["lowest_point_units"]), 1e-4)
        self.assertGreater(mine["length_units"], theirs["length_units"])

    def test_the_pictures_the_page_shows_are_there_and_the_page_shows_them(self):
        page = (REVIEW / "README.md").read_text()
        for name in ("site-whole", "site-head", "site-attack", "site-run", "plain-whole"):
            with self.subTest(name=name):
                data = (REVIEW / f"{name}.webp").read_bytes()
                self.assertEqual((data[:4], data[8:12]), (b"RIFF", b"WEBP"))
                self.assertIn(f"]({name}.webp)", page)


class WrittenAgainTest(unittest.TestCase):
    """What the repeated runs saved, and that the page may say it."""

    @classmethod
    def setUpClass(cls):
        cls.again = json.loads((REVIEW / "again.json").read_text())
        cls.saved = json.loads((REVIEW / "export.json").read_text())

    def test_the_sample_is_twenty_five_runs_of_each_kind_beside_the_model_the_numbers_name(self):
        self.assertEqual((self.again["runs_of_each_kind"], self.again["threads_of_this_machine"]), (25, 10))
        self.assertEqual((self.again["model"]["sha256"], self.again["model"]["bytes"]), (self.saved["file"]["sha256"], self.saved["file"]["bytes"]))
        self.assertEqual((self.again["blender"], self.again["exporter"]), (self.saved["export"]["blender"], self.saved["export"]["exporter"]))
        self.assertEqual(self.saved["export"]["threads"], 1)

    def test_on_one_thread_every_run_wrote_the_model_thinning_and_all(self):
        one = self.again["one_thread"]
        self.assertEqual((one["files"], one["different_files"], one["as_the_first"]), (26, 1, 26))
        self.assertEqual((one["what_differs"], one["different_numbers_that_differ_in_any"], one["largest_difference"]), ([], 0, 0.0))

    def test_on_all_threads_no_run_wrote_it_and_each_parted_only_in_a_tangents_last_decimal(self):
        many = self.again["all_threads"]
        self.assertEqual((many["files"], many["different_files"], many["as_the_first"] - 1), (26, 11, 0))
        self.assertEqual(many["what_differs"], ["TANGENT"])
        self.assertEqual(many["stating_other_things_or_of_another_length"], 0)
        self.assertEqual(many["numbers_that_differ_from_the_first"], {"fewest": 1, "middle": 1.0, "most": 4})
        self.assertEqual(many["different_numbers_that_differ_in_any"], 5)
        self.assertAlmostEqual(many["largest_difference"], 1e-4, places=6)


if __name__ == "__main__":
    unittest.main()
