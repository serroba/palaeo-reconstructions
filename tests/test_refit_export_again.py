"""The tenth refit's animal exported to glTF: what the saved numbers say, and that the page may say it.

The second export is the first export's tool told to write another
refit. These tests read the numbers saved beside its review page and
set them beside the tenth refit's, the first export's and the
catalogue's record of the reference. They check that the numbers agree
with each other, not that the animal is right. The arithmetic that made
them is tested in `test_gltf_play.py`, and what a run is told in
`test_export_job.py`.
"""

import hashlib
import itertools
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECIES = ROOT / "species" / "tyrannosaurus-rex"
REVIEW = SPECIES / "reviews" / "refit-export-v2"
FIRST = SPECIES / "reviews" / "refit-export-v1"
TENTH = SPECIES / "reviews" / "refit-v10" / "refit.json"
CLIPS = {"01_Idle": 192, "02_Walk": 72, "03_Run": 29, "04_Attack": 96}
PARTS = ("Tirannosaurus_Rex_v3", "TRex_Tongue", "Eye.L", "Eye.R", "Cornea.L", "Cornea.R")
SKIN = PARTS[0]
KINDS = ("keys", "between", "frames")


class SavedNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((REVIEW / "export.json").read_text())
        cls.first = json.loads((FIRST / "export.json").read_text())
        cls.tenth = json.loads(TENTH.read_text())
        cls.manifest = json.loads((SPECIES / "manifest.json").read_text())
        cls.reference = cls.manifest["reference"]

    def test_the_study_is_the_tenth_refits_and_its_numbers_are_the_ones_in_the_repository(self):
        study = self.saved["study"]
        self.assertEqual(self.saved["version"], "refit-export-v2")
        self.assertEqual(study["numbers"], "species/tyrannosaurus-rex/reviews/refit-v10/refit.json")
        self.assertEqual(study["numbers_sha256"], hashlib.sha256(TENTH.read_bytes()).hexdigest())
        self.assertEqual(study["animal"], "Knees turned again for the deeper belly")
        self.assertEqual(study["plays"], {clip: self.tenth["turned"][clip]["plays"] for clip in CLIPS})
        self.assertEqual({clip: name.split(" · ")[1] for clip, name in study["plays"].items()}, {"01_Idle": "body", "02_Walk": "body", "03_Run": "knees again", "04_Attack": "knees again"})
        self.assertAlmostEqual(study["metres_for_one_file_unit"], self.tenth["metres_for_one_file_unit"], places=3)

    def test_the_file_keeps_what_the_site_asks_of_a_new_export(self):
        file = self.saved["file"]
        self.assertLessEqual(file["bytes"], self.reference["budget_bytes"])
        self.assertEqual(file["reference_bytes"], 6_047_200)
        self.assertEqual(file["extensions_used"], ["EXT_texture_webp"])
        self.assertLessEqual(set(file["extensions_required"]), {"EXT_texture_webp"})
        self.assertEqual(file["scene_roots"], file["reference_scene_roots"])
        self.assertEqual((file["joints"], file["triangles"]), (self.reference["joints"], self.reference["triangles"]))
        self.assertEqual(file["triangles"], file["reference_triangles"])
        self.assertEqual(file["asset"]["copyright"], self.manifest["provenance"]["credit"])

    def test_the_file_says_what_was_changed_and_which_candidate_it_is(self):
        extras = self.saved["file"]["asset"]["extras"]
        self.assertEqual(extras["candidate"], "refit-export-v2")
        self.assertIn("not a corrected Tyrannosaurus", extras["changes"])
        for said in ("belly brought down over the bones of the trunk", "right knee turned out in the run and the attack"):
            self.assertIn(said, extras["changes"])
            self.assertNotIn(said, self.first["file"]["asset"]["extras"]["changes"])
        self.assertEqual(extras["license"], self.first["file"]["asset"]["extras"]["license"])
        self.assertEqual(extras["source"], self.first["file"]["asset"]["extras"]["source"])

    def test_it_is_the_first_exports_size_but_for_the_words_on_what_was_changed(self):
        file, first = self.saved["file"], self.first["file"]
        self.assertEqual((file["bytes"], first["bytes"]), (6_095_640, 6_095_588))
        self.assertEqual(file["bytes_by_use"], first["bytes_by_use"])
        longer = len(file["asset"]["extras"]["changes"].encode()) - len(first["asset"]["extras"]["changes"].encode())
        # A GLB pads its text to a multiple of four bytes, so the file grows by the words rounded to that.
        self.assertLess(abs((file["bytes"] - first["bytes"]) - longer), 4)
        self.assertEqual(file["points"], first["points"])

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
        self.assertEqual(file["textures"], self.first["file"]["textures"])

    def test_both_exports_were_written_on_one_thread_by_the_same_blender_and_exporter(self):
        for told in (self.saved, self.first):
            self.assertEqual((told["export"]["threads"], told["export"]["blender"], told["export"]["exporter"]), (1, "5.2.3 LTS", "Khronos glTF Blender I/O v5.2.41"))
        self.assertEqual(self.saved["file"]["asset"]["generator"], self.saved["export"]["exporter"])

    def test_the_first_exports_file_on_one_thread_is_the_file_its_page_first_saved(self):
        # The hash the first export was committed with, before any run was made on one thread.
        self.assertEqual(self.first["file"]["sha256"], "62f38adbf6ed07e0e2afaf6f1612a01c447a803e532d108c4d33d1ca47041622")
        self.assertNotEqual(self.saved["file"]["sha256"], self.first["file"]["sha256"])

    def test_no_weight_is_lost_to_the_four_joints_a_viewer_must_carry(self):
        study = self.saved["study"]
        self.assertEqual(study["skin_points_on_more_than_four_joints"], 0)
        self.assertEqual(study["most_joints_on_a_skin_point"], 4)
        self.assertEqual(study["largest_share_of_weight_beyond_four_joints"], 0.0)

    def test_fifteen_shape_keys_are_written_into_the_skin_the_belly_last(self):
        mixed, before = self.saved["export"]["shape_keys_written_into_the_skin"], self.first["export"]["shape_keys_written_into_the_skin"]
        self.assertEqual(len(mixed), 15)
        self.assertEqual(mixed[:14], before)
        self.assertEqual(mixed[14], "Belly over its bones at 1")

    def test_every_point_of_the_study_is_drawn_by_the_file(self):
        for part in PARTS:
            with self.subTest(part=part):
                found = self.saved["points_matched"][part]
                self.assertEqual(found["not_drawn"], 0)
                self.assertEqual(found["of_the_study_drawn_by_their_own"] + found["drawn_by_a_twin_that_rests_and_moves_with_them"], found["in_the_study"])
                self.assertEqual(found["in_the_file"], self.saved["file"]["points"][part])
                self.assertEqual(found["in_the_study"], self.saved["study"]["points"][part])
        self.assertEqual(self.saved["points_matched"], self.first["points_matched"])

    def test_at_every_key_the_played_file_is_within_a_tenth_of_a_millimetre(self):
        played = self.saved["played_by_the_specification"]
        for clip in CLIPS:
            with self.subTest(clip=clip):
                keys = played[clip]["keys"]
                self.assertEqual(keys["moments"], round(self.reference["clips_seconds"][clip] * 30) + 1)
                self.assertLess(keys["skin_farthest_mm"], 0.1)
                self.assertLess(keys["skin_mean_mm"], 0.002)
                self.assertLess(max(keys["farthest_units_by_part"].values()), 1e-5)
                self.assertLess(self.saved["reopened_in_blender"][clip]["farthest_mm"], 0.1)
        self.assertEqual(sum(played[clip]["keys"]["moments"] for clip in CLIPS), 490)
        self.assertEqual(round(max(played[clip]["keys"]["skin_farthest_mm"] for clip in CLIPS), 3), 0.081)
        scale = self.saved["study"]["metres_for_one_file_unit"]
        others = max(value for clip in CLIPS for part, value in played[clip]["keys"]["farthest_units_by_part"].items() if part != SKIN)
        self.assertLess(others * scale * 1000, 0.006)

    def test_between_keys_the_run_strays_farthest_and_the_idle_not_at_all(self):
        played = self.saved["played_by_the_specification"]
        for kind in ("between", "frames"):
            with self.subTest(kind=kind):
                self.assertLess(played["01_Idle"][kind]["skin_farthest_mm"], 0.05)
                self.assertEqual(max(CLIPS, key=lambda clip: played[clip][kind]["skin_farthest_mm"]), "03_Run")
        self.assertEqual([round(played[clip]["frames"]["skin_farthest_mm"], 1) for clip in CLIPS], [0.0, 6.2, 20.7, 9.7])
        self.assertLess(played["03_Run"]["frames"]["skin_mean_mm"], 1)
        for clip, frames in CLIPS.items():
            self.assertEqual(played[clip]["frames"]["moments"], frames)

    def test_the_attack_strays_twice_as_far_as_the_first_exports_at_the_frame_the_knee_starts_back(self):
        now, then = (told["played_by_the_specification"] for told in (self.saved, self.first))
        self.assertEqual([round(told["04_Attack"]["frames"]["skin_farthest_mm"], 1) for told in (now, then)], [9.7, 4.6])
        self.assertEqual([round(told["03_Run"]["frames"]["skin_farthest_mm"], 1) for told in (now, then)], [20.7, 22.4])
        # The moment is one of the study's own frames, a twenty-fourth of a second each, and a quarter of the way past a key of the file.
        seconds = now["04_Attack"]["frames"]["skin_farthest_at_seconds"]
        self.assertAlmostEqual(seconds * 24, 73, places=2)
        self.assertAlmostEqual(seconds * 30, 91.25, places=2)
        self.assertEqual(now["04_Attack"]["between"]["skin_farthest_at_seconds"], seconds)
        # Until that frame the right knee is held at its most, and from it the knee turns back faster than anywhere else in the clip.
        turned = self.tenth["by_frame"]["04_Attack"]["again"]["turned_deg"]["R"]
        steps = [abs(after - before) for before, after in itertools.pairwise(turned)]
        self.assertEqual((turned[73], max(turned)), (22.0, 22.0))
        self.assertEqual(steps.index(max(steps)), 73)
        self.assertEqual(round(max(steps), 1), 3.1)
        eighth = json.loads((SPECIES / "reviews" / "refit-v8" / "refit.json").read_text())
        before = eighth["by_frame"]["04_Attack"]["knees"]["turned_deg"]["R"]
        slower = [abs(after - earlier) for earlier, after in itertools.pairwise(before)]
        self.assertEqual((round(max(slower), 1), max(before)), (2.3, 16.0))
        # The first export's attack was farthest off where the eighth refit's knee moved fastest.
        self.assertAlmostEqual(then["04_Attack"]["frames"]["skin_farthest_at_seconds"] * 24, slower.index(max(slower)) + 1, places=2)
        # The walk, whose knees no refit turned, strays as it did.
        self.assertAlmostEqual(now["02_Walk"]["frames"]["skin_farthest_mm"], then["02_Walk"]["frames"]["skin_farthest_mm"], places=2)
        self.assertLess(now["04_Attack"]["frames"]["skin_mean_mm"], 0.035)

    def test_the_keys_between_the_thirtieths_are_twenty_seven_curves_in_every_clip(self):
        between = self.saved["export"]["keys_between_the_thirtieths_of_a_second"]
        for clip, frames in CLIPS.items():
            with self.subTest(clip=clip):
                self.assertEqual(between[clip], 27 * 3 * (frames - frames % 4) // 4)
        self.assertEqual(between, self.first["export"]["keys_between_the_thirtieths_of_a_second"])

    def test_with_every_key_on_a_frame_the_file_never_strays_and_is_a_fifth_larger(self):
        fine = self.saved["with_every_key_on_a_frame"]
        self.assertEqual(fine["keys_a_second"], 120)
        for clip in CLIPS:
            for kind in KINDS:
                with self.subTest(clip=clip, kind=kind):
                    self.assertLess(fine["played_by_the_specification"][clip][kind]["skin_farthest_mm"], 0.1)
        more = fine["bytes"] - self.saved["file"]["bytes"]
        self.assertEqual(more, 1_164_204)
        self.assertLessEqual(fine["bytes"], self.reference["budget_bytes"])
        self.assertEqual(fine["bytes_by_use"]["geometry"], self.saved["file"]["bytes_by_use"]["geometry"])

    def test_the_files_normals_are_the_studys_and_the_eyes_are_the_references(self):
        normals = self.saved["normals"]
        self.assertLess(normals["from_the_study's_own_degrees"]["max"], 0.01)
        self.assertEqual(normals["normals_with_none_of_the_study's"], 0)
        for found in normals["parts_no_refit_reshaped_against_the_reference"].values():
            self.assertGreater(found["points_in_the_reference's_place"], 2000)
            self.assertEqual(found["most_degrees"], 0.0)

    def test_the_deeper_belly_is_lit_all_but_as_the_first_exports_skin_is(self):
        normals, before = self.saved["normals"], self.first["normals"]
        mine, theirs, was = normals["off_its_own_surface_degrees"], normals["reference_off_its_own_surface_degrees"], before["off_its_own_surface_degrees"]
        self.assertEqual([round(found["mean"], 1) for found in (mine, was, theirs)], [6.4, 6.4, 5.0])
        self.assertEqual([round(found["share_over_20_degrees"] * 100, 1) for found in (mine, was, theirs)], [4.4, 4.4, 2.5])
        self.assertGreater(mine["mean"], was["mean"])
        self.assertLess(mine["mean"] - was["mean"], 0.05)
        turned, turned_before = normals["turned_from_the_artists_degrees"], before["turned_from_the_artists_degrees"]
        self.assertEqual([round(found["share_over_5_degrees"] * 100) for found in (turned, turned_before)], [35, 34])
        self.assertEqual(normals["normals_with_no_artists_normal"], 0)
        self.assertEqual(normals["places_on_the_texture"], normals["reference_places_on_the_texture"])

    def test_the_crossings_the_study_saved_are_the_tenth_refits(self):
        crossings = self.saved["crossings"]
        self.assertEqual(crossings["all"]["pairs_the_study_saved"], self.tenth["totals"]["again"]["pairs"])
        self.assertEqual(crossings["all"]["frames"], 389)
        for clip, frames in CLIPS.items():
            with self.subTest(clip=clip):
                self.assertEqual(crossings[clip]["frames"], frames)
                self.assertEqual(crossings[clip]["pairs_the_study_saved"], sum(self.tenth["by_frame"][clip]["again"]["pairs"]))
                self.assertEqual(crossings[clip]["pairs"] - crossings[clip]["pairs_only_in_the_file"], crossings[clip]["pairs_of_the_study_in_the_same_place"] - crossings[clip]["pairs_only_in_the_study"])

    def test_the_count_moves_more_with_where_the_study_stands_than_with_the_export(self):
        found = self.saved["crossings"]["all"]
        self.assertEqual((found["pairs"], found["pairs_of_the_study_in_the_same_place"], found["pairs_the_study_saved"]), (23271, 23119, 22904))
        by_the_export = abs(found["pairs"] - found["pairs_of_the_study_in_the_same_place"])
        by_the_place = abs(found["pairs_of_the_study_in_the_same_place"] - found["pairs_the_study_saved"])
        self.assertEqual((by_the_export, by_the_place), (152, 215))
        self.assertLess(by_the_export / found["pairs_of_the_study_in_the_same_place"], 0.007)
        self.assertLess(by_the_place / found["pairs_the_study_saved"], 0.01)
        self.assertEqual(found["frames_with_the_same_pairs"], 0)
        # The file crosses itself a little less than the first export's, as the tenth refit's study does beside the eighth's.
        self.assertLess(found["pairs"], self.first["crossings"]["all"]["pairs"])

    def test_at_the_start_of_its_idle_it_stands_just_where_the_first_export_does(self):
        # The belly is neither the lowest nor the widest of the animal, and no knee is turned in the idle.
        self.assertEqual(self.saved["stands"], self.first["stands"])
        mine, theirs = self.saved["stands"]["exported"], self.saved["stands"]["reference"]
        self.assertLess(abs(mine["lowest_point_units"]), 1e-4)
        self.assertGreater(mine["length_units"], theirs["length_units"])

    def test_the_pictures_the_page_shows_are_there(self):
        for name in ("site-whole", "site-head", "site-attack", "site-run", "plain-whole"):
            with self.subTest(name=name):
                data = (REVIEW / f"{name}.webp").read_bytes()
                self.assertEqual((data[:4], data[8:12]), (b"RIFF", b"WEBP"))


class WrittenAgainTest(unittest.TestCase):
    """What the repeated runs saved, and that the pages may say it."""

    @classmethod
    def setUpClass(cls):
        cls.tenth = json.loads((REVIEW / "again.json").read_text())
        cls.eighth = json.loads((FIRST / "again.json").read_text())
        cls.exports = {"tenth": json.loads((REVIEW / "export.json").read_text()), "eighth": json.loads((FIRST / "export.json").read_text())}

    def test_each_sample_is_twenty_five_runs_of_each_kind_beside_the_model_the_numbers_name(self):
        for name, told in (("tenth", self.tenth), ("eighth", self.eighth)):
            with self.subTest(name=name):
                self.assertEqual((told["runs_of_each_kind"], told["threads_of_this_machine"]), (25, 10))
                self.assertEqual(told["model"]["sha256"], self.exports[name]["file"]["sha256"])
                self.assertEqual(told["model"]["bytes"], self.exports[name]["file"]["bytes"])
                self.assertEqual((told["blender"], told["exporter"]), (self.exports[name]["export"]["blender"], self.exports[name]["export"]["exporter"]))
                # 34,083 tangent vectors of four numbers each: one for every point the file holds.
                self.assertEqual(told["model"]["numbers_of_tangents"], 4 * sum(self.exports[name]["file"]["points"].values()))
                self.assertEqual(told["model"]["numbers_of_tangents"], 136_332)

    def test_on_one_thread_every_run_wrote_the_model(self):
        for name, told in (("tenth", self.tenth), ("eighth", self.eighth)):
            with self.subTest(name=name):
                one = told["one_thread"]
                self.assertEqual((one["files"], one["different_files"], one["as_the_first"]), (26, 1, 26))
                self.assertEqual((one["what_differs"], one["different_numbers_that_differ_in_any"], one["largest_difference"]), ([], 0, 0.0))

    def test_on_all_threads_most_runs_of_the_tenth_and_some_of_the_eighth_wrote_another_file(self):
        tenth, eighth = self.tenth["all_threads"], self.eighth["all_threads"]
        self.assertEqual((tenth["files"], tenth["as_the_first"] - 1, tenth["different_files"]), (26, 5, 7))
        self.assertEqual((eighth["files"], eighth["as_the_first"] - 1, eighth["different_files"]), (26, 16, 6))
        self.assertEqual(tenth["numbers_that_differ_from_the_first"], {"fewest": 0, "middle": 1.0, "most": 3})
        self.assertEqual(eighth["numbers_that_differ_from_the_first"], {"fewest": 0, "middle": 0.0, "most": 2})

    def test_they_part_from_it_only_in_tangents_and_by_the_last_decimal_a_tangent_is_written_to(self):
        for name, told in (("tenth", self.tenth), ("eighth", self.eighth)):
            with self.subTest(name=name):
                many = told["all_threads"]
                self.assertEqual(many["what_differs"], ["TANGENT"])
                self.assertEqual(many["stating_other_things_or_of_another_length"], 0)
                self.assertEqual(many["different_numbers_that_differ_in_any"], 4)
                self.assertAlmostEqual(many["largest_difference"], 1e-4, places=6)


if __name__ == "__main__":
    unittest.main()
