"""The refitted adult exported to glTF: what the saved numbers say, and that the page may say it.

These tests read the numbers saved beside the review page. They check
that those numbers agree with each other, with the eighth refit's and
with the catalogue's record of the reference, not that the animal is
right. The arithmetic that made them is tested in `test_gltf_play.py`.
"""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECIES = ROOT / "species" / "tyrannosaurus-rex"
REVIEW = SPECIES / "reviews" / "refit-export-v1"
EIGHTH = SPECIES / "reviews" / "refit-v8" / "refit.json"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
PARTS = ("Tirannosaurus_Rex_v3", "TRex_Tongue", "Eye.L", "Eye.R", "Cornea.L", "Cornea.R")
SKIN = PARTS[0]


class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((REVIEW / "export.json").read_text())
        cls.eighth = json.loads(EIGHTH.read_text())
        cls.reference = json.loads((SPECIES / "manifest.json").read_text())["reference"]

    def test_the_study_is_the_eighth_refits_and_its_numbers_are_the_ones_in_the_repository(self):
        study = self.saved["study"]
        self.assertEqual(study["numbers_sha256"], hashlib.sha256(EIGHTH.read_bytes()).hexdigest())
        self.assertEqual(study["plays"], {clip: self.eighth["turned"][clip]["plays"] for clip in CLIPS})
        self.assertAlmostEqual(study["metres_for_one_file_unit"], self.eighth["metres_for_one_file_unit"], places=3)

    def test_the_file_keeps_what_the_site_asks_of_a_new_export(self):
        file = self.saved["file"]
        self.assertLessEqual(file["bytes"], self.reference["budget_bytes"])
        self.assertEqual(file["reference_bytes"], 6_047_200)
        self.assertEqual(file["extensions_used"], ["EXT_texture_webp"])
        self.assertLessEqual(set(file["extensions_required"]), {"EXT_texture_webp"})
        self.assertEqual(file["scene_roots"], file["reference_scene_roots"])
        self.assertEqual((file["joints"], file["triangles"]), (self.reference["joints"], self.reference["triangles"]))
        self.assertEqual(file["triangles"], file["reference_triangles"])
        self.assertEqual(file["asset"]["copyright"], json.loads((SPECIES / "manifest.json").read_text())["provenance"]["credit"])
        self.assertIn("not a corrected Tyrannosaurus", file["asset"]["extras"]["changes"])

    def test_the_clips_are_keyed_as_the_references_are(self):
        file = self.saved["file"]
        self.assertEqual(set(file["clips"]), set(CLIPS))
        for clip, found in file["clips"].items():
            with self.subTest(clip=clip):
                self.assertAlmostEqual(found["seconds"], self.reference["clips_seconds"][clip], places=3)
                self.assertEqual((found["keys"], found["joint_channels"], found["weight_channels"]), (file["reference_clips"][clip]["keys"], 252, 0))
        self.assertEqual(file["bytes_by_use"]["morph_targets"], 0)

    def test_every_material_and_texture_is_stated_as_the_reference_states_it(self):
        file = self.saved["file"]
        self.assertEqual(file["materials_stated_differently"], [])
        self.assertEqual(len(file["materials_stated_as_the_reference_states_them"]), 5)
        self.assertEqual(sum(len(slots) for slots in file["textures"].values()), 12)

    def test_the_file_is_about_as_large_as_the_reference(self):
        file = self.saved["file"]
        self.assertLess(abs(file["bytes"] - file["reference_bytes"]) / file["reference_bytes"], 0.01)
        self.assertLess(abs(file["bytes_by_use"]["animation"] - file["reference_bytes_by_use"]["animation"]), 1000)

    def test_no_weight_is_lost_to_the_four_joints_a_viewer_must_carry(self):
        study = self.saved["study"]
        self.assertEqual(study["skin_points_on_more_than_four_joints"], 0)
        self.assertEqual(study["most_joints_on_a_skin_point"], 4)
        self.assertEqual(study["largest_share_of_weight_beyond_four_joints"], 0.0)

    def test_fourteen_shape_keys_are_written_into_the_skin(self):
        self.assertEqual(len(self.saved["export"]["shape_keys_written_into_the_skin"]), 14)

    def test_every_point_of_the_study_is_drawn_by_the_file(self):
        for part in PARTS:
            with self.subTest(part=part):
                found = self.saved["points_matched"][part]
                self.assertEqual(found["not_drawn"], 0)
                self.assertEqual(found["of_the_study_drawn_by_their_own"] + found["drawn_by_a_twin_that_rests_and_moves_with_them"], found["in_the_study"])
                self.assertEqual(found["in_the_file"], self.saved["file"]["points"][part])
                self.assertEqual(found["in_the_study"], self.saved["study"]["points"][part])

    def test_at_every_key_the_played_file_is_within_a_tenth_of_a_millimetre(self):
        for clip in CLIPS:
            with self.subTest(clip=clip):
                keys = self.saved["played_by_the_specification"][clip]["keys"]
                self.assertEqual(keys["moments"], round(self.reference["clips_seconds"][clip] * 30) + 1)
                self.assertLess(keys["skin_farthest_mm"], 0.1)
                self.assertLess(max(keys["farthest_units_by_part"].values()), 1e-5)
                self.assertLess(self.saved["reopened_in_blender"][clip]["farthest_mm"], 0.1)
        self.assertEqual(sum(self.saved["played_by_the_specification"][clip]["keys"]["moments"] for clip in CLIPS), 490)

    def test_between_keys_the_run_strays_farthest_and_the_idle_not_at_all(self):
        played = self.saved["played_by_the_specification"]
        for kind in ("between", "frames"):
            with self.subTest(kind=kind):
                self.assertLess(played["01_Idle"][kind]["skin_farthest_mm"], 0.05)
                self.assertEqual(max(CLIPS, key=lambda clip: played[clip][kind]["skin_farthest_mm"]), "03_Run")
        self.assertLess(played["03_Run"]["frames"]["skin_farthest_mm"], 25)
        self.assertGreater(played["03_Run"]["frames"]["skin_farthest_mm"], 20)
        self.assertLess(played["03_Run"]["frames"]["skin_mean_mm"], 1)
        for clip, frames in CLIPS.items():
            self.assertEqual(played[clip]["frames"]["moments"], frames)

    def test_the_keys_between_the_thirtieths_are_twenty_seven_curves_in_every_clip(self):
        between = self.saved["export"]["keys_between_the_thirtieths_of_a_second"]
        for clip, frames in CLIPS.items():
            with self.subTest(clip=clip):
                # A curve keyed on each of the study's frames has three keys in four off the thirtieths. The run's last frame is its twenty-eighth.
                self.assertEqual(between[clip], 27 * 3 * (frames - frames % 4) // 4)

    def test_with_every_key_on_a_frame_the_file_never_strays_and_is_a_fifth_larger(self):
        fine = self.saved["with_every_key_on_a_frame"]
        self.assertEqual(fine["keys_a_second"], 120)
        for clip in CLIPS:
            for kind in ("keys", "between", "frames"):
                with self.subTest(clip=clip, kind=kind):
                    self.assertLess(fine["played_by_the_specification"][clip][kind]["skin_farthest_mm"], 0.1)
        more = fine["bytes"] - self.saved["file"]["bytes"]
        self.assertGreater(more, 1_100_000)
        self.assertLess(more, 1_200_000)
        self.assertLessEqual(fine["bytes"], self.reference["budget_bytes"])
        self.assertEqual(fine["bytes_by_use"]["geometry"], self.saved["file"]["bytes_by_use"]["geometry"])

    def test_the_files_normals_are_the_studys_and_the_eyes_are_the_references(self):
        normals = self.saved["normals"]
        self.assertLess(normals["from_the_study's_own_degrees"]["max"], 0.01)
        self.assertEqual(normals["normals_with_none_of_the_study's"], 0)
        for found in normals["parts_no_refit_reshaped_against_the_reference"].values():
            self.assertGreater(found["points_in_the_reference's_place"], 2000)
            self.assertEqual(found["most_degrees"], 0.0)

    def test_the_reshaped_skin_is_lit_a_little_less_truly_than_the_artists(self):
        normals = self.saved["normals"]
        mine, theirs = normals["off_its_own_surface_degrees"], normals["reference_off_its_own_surface_degrees"]
        self.assertGreater(mine["mean"], theirs["mean"])
        self.assertLess(mine["mean"] - theirs["mean"], 2)
        self.assertGreater(mine["share_over_20_degrees"], theirs["share_over_20_degrees"])
        self.assertLess(mine["share_over_20_degrees"], 0.05)
        turned = normals["turned_from_the_artists_degrees"]
        self.assertEqual(normals["normals_with_no_artists_normal"], 0)
        self.assertLess(turned["half_under"], 0.01)
        self.assertGreater(turned["share_over_5_degrees"], 0.3)
        self.assertEqual(normals["places_on_the_texture"], normals["reference_places_on_the_texture"])

    def test_the_crossings_the_study_saved_are_the_eighth_refits(self):
        crossings = self.saved["crossings"]
        self.assertEqual(crossings["all"]["pairs_the_study_saved"], self.eighth["totals"]["knees"]["pairs"])
        self.assertEqual(crossings["all"]["frames"], 389)
        for clip, frames in CLIPS.items():
            with self.subTest(clip=clip):
                self.assertEqual(crossings[clip]["frames"], frames)
                self.assertEqual(crossings[clip]["pairs_the_study_saved"], sum(self.eighth["by_frame"][clip]["knees"]["pairs"]))
                self.assertEqual(crossings[clip]["pairs"] - crossings[clip]["pairs_only_in_the_file"], crossings[clip]["pairs_of_the_study_in_the_same_place"] - crossings[clip]["pairs_only_in_the_study"])

    def test_the_count_moves_more_with_where_the_study_stands_than_with_the_export(self):
        found = self.saved["crossings"]["all"]
        by_the_export = abs(found["pairs"] - found["pairs_of_the_study_in_the_same_place"])
        by_the_place = abs(found["pairs_of_the_study_in_the_same_place"] - found["pairs_the_study_saved"])
        self.assertLess(by_the_export, by_the_place)
        self.assertLess(by_the_export / found["pairs_of_the_study_in_the_same_place"], 0.005)
        self.assertLess(by_the_place / found["pairs_the_study_saved"], 0.015)
        self.assertEqual(found["frames_with_the_same_pairs"], 0)

    def test_the_animal_stands_on_the_ground_and_not_where_the_reference_does(self):
        mine, theirs = self.saved["stands"]["exported"], self.saved["stands"]["reference"]
        self.assertLess(abs(mine["lowest_point_units"]), 1e-4)
        self.assertLess(abs(theirs["lowest_point_units"]), 1e-4)
        self.assertGreater(mine["length_units"], theirs["length_units"])
        self.assertLess(mine["length_units"] / theirs["length_units"], 1.05)
        # The snout is the far end along Z. The refitted animal's is some way behind the reference's, and its head joint lower and farther back.
        self.assertGreater(theirs["box_max"][2] - mine["box_max"][2], 0.06)
        apart = sum((a - b) ** 2 for a, b in zip(mine["head_joint"], theirs["head_joint"], strict=True)) ** 0.5
        self.assertGreater(apart, 0.02)
        self.assertLess(apart, 0.03)

    def test_the_pictures_the_page_shows_are_there(self):
        for name in ("site-whole", "site-head", "site-attack", "site-run", "plain-whole"):
            with self.subTest(name=name):
                data = (REVIEW / f"{name}.webp").read_bytes()
                self.assertEqual((data[:4], data[8:12]), (b"RIFF", b"WEBP"))


if __name__ == "__main__":
    unittest.main()
