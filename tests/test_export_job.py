"""What an export of a refitted animal is told: a sound job, and numbers that serve it.

The jobs here are made up. `export_refit.py` holds the real ones and
needs Blender to be read, so its self-test asks whether they are sound.
The last tests ask the same of the refits' own saved numbers.
"""

import dataclasses
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_export_job as jobs

REVIEWS = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CLIPS = ("01_Idle", "02_Walk", "03_Run", "04_Attack")
FIRST = jobs.Job(
    version="export-a", review=Path("reviews/export-a"), build=Path("build/export-a"),
    study=Path("build/refit-a/animal.blend"), numbers=Path("reviews/refit-a/refit.json"),
    group="The first animal", key="first", of="the first refit", built_by="just first",
    changes=f"Reshaped. {jobs.SAYS} Textures resized.", movie="first.mp4",
)  # fmt: skip
SECOND = dataclasses.replace(
    FIRST, version="export-b", review=Path("reviews/export-b"), build=Path("build/export-b"),
    study=Path("build/refit-b/animal.blend"), numbers=Path("reviews/refit-b/refit.json"),
    group="The second animal", key="second", of="the second refit", built_by="just second", movie="second.mp4",
)  # fmt: skip


def told(key="first", frames=(0, 1, 2), pairs=(4, 0, 3)):
    """Made-up numbers of a refit that measured one animal in three frames of each clip."""
    return {
        "metres_for_one_file_unit": 10.8,
        "turned": {clip: {"plays": f"{clip} · turned"} for clip in CLIPS},
        "by_frame": {clip: {"frames": list(frames), key: {"pairs": list(pairs)}} for clip in CLIPS},
        "totals": {key: {"pairs": sum(pairs) * len(CLIPS)}},
    }


class SoundTest(unittest.TestCase):
    def test_a_job_that_names_everything_is_sound(self):
        self.assertEqual(jobs.unsound(FIRST), "")
        self.assertEqual(jobs.unsound(SECOND, [FIRST]), "")
        self.assertEqual(jobs.unsound(FIRST, [SECOND]), "")

    def test_a_job_is_not_changed_by_being_asked(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            FIRST.key = "other"  # type: ignore[misc]

    def test_every_name_must_be_given(self):
        for name in ("version", "group", "key", "of", "built_by", "changes", "movie"):
            with self.subTest(name=name):
                why = jobs.unsound(dataclasses.replace(FIRST, **{name: " "}))
                self.assertIn(f"gives no {name.replace('_', ' ')}", why)

    def test_the_numbers_and_the_model_go_in_folders_of_the_exports_own_name(self):
        for part in ("review", "build"):
            with self.subTest(part=part):
                why = jobs.unsound(dataclasses.replace(FIRST, **{part: Path("elsewhere/export-z")}))
                self.assertIn("a folder of another name", why)

    def test_a_study_numbers_and_a_film_must_be_of_their_kinds(self):
        for change in ({"study": Path("build/refit-a/animal.glb")}, {"numbers": Path("reviews/refit-a/refit.txt")}, {"movie": "first.mov"}):
            with self.subTest(change=change):
                self.assertIn("of the wrong kind", jobs.unsound(dataclasses.replace(FIRST, **change)))

    def test_a_file_must_say_it_is_a_study(self):
        why = jobs.unsound(dataclasses.replace(FIRST, changes="Reshaped. Textures resized."))
        self.assertIn("does not say it is a study", why)
        self.assertIn("not a corrected Tyrannosaurus", jobs.SAYS)

    def test_a_job_names_the_recipe_that_builds_its_study(self):
        self.assertIn("names no recipe", jobs.unsound(dataclasses.replace(FIRST, built_by="run the tool")))

    def test_a_job_that_gives_no_tolerance_writes_thirty_keys_a_second(self):
        self.assertIsNone(FIRST.tolerance_mm)

    def test_a_job_may_give_its_keys_a_tolerance(self):
        for length in (0.003, 0.01, 1.0):
            with self.subTest(length=length):
                self.assertEqual(jobs.unsound(dataclasses.replace(FIRST, tolerance_mm=length)), "")

    def test_a_tolerance_is_a_length_of_no_more_than_a_millimetre(self):
        # A millimetre at each joint was 25 mm on the skin of the animal the tolerances were tried on.
        for length in (0.0, -0.01, 1.5, float("nan")):
            with self.subTest(length=length):
                self.assertIn("gives its keys a tolerance", jobs.unsound(dataclasses.replace(FIRST, tolerance_mm=length)))

    def test_two_jobs_may_not_write_one_animal_even_if_they_key_it_differently(self):
        other = dataclasses.replace(SECOND, study=FIRST.study, key=FIRST.key, tolerance_mm=0.01)
        self.assertIn("would write the animal", jobs.unsound(other, [FIRST]))


class OthersTest(unittest.TestCase):
    def test_two_jobs_may_not_share_a_name_and_its_folders(self):
        same = dataclasses.replace(SECOND, version="export-a", review=FIRST.review, build=FIRST.build)
        self.assertIn("would write over what the job for export-a made", jobs.unsound(same, [FIRST]))

    def test_a_job_that_borrows_one_folder_of_anothers_is_stopped_by_its_name(self):
        for part in ("review", "build"):
            with self.subTest(part=part):
                clash = dataclasses.replace(SECOND, **{part: getattr(FIRST, part)})
                self.assertIn("a folder of another name", jobs.unsound(clash, [FIRST]))

    def test_two_jobs_may_not_write_the_same_animal(self):
        twin = dataclasses.replace(SECOND, study=FIRST.study, key=FIRST.key)
        self.assertIn("would write the animal the job for export-a writes", jobs.unsound(twin, [FIRST]))

    def test_two_jobs_may_write_two_animals_of_one_study(self):
        other = dataclasses.replace(SECOND, study=FIRST.study)
        self.assertEqual(jobs.unsound(other, [FIRST]), "")


class LackingTest(unittest.TestCase):
    def test_numbers_that_hold_everything_lack_nothing(self):
        self.assertEqual(jobs.lacking(told(), "first", CLIPS), "")

    def test_the_scale_must_be_a_number(self):
        for scale in (None, "10.8"):
            saved = told() | {"metres_for_one_file_unit": scale}
            self.assertIn("how many metres", jobs.lacking(saved, "first", CLIPS))

    def test_every_clip_must_say_what_it_is_played_as(self):
        saved = told()
        saved["turned"]["03_Run"] = {}
        self.assertEqual(jobs.lacking(saved, "first", CLIPS), "the clip 03_Run is played as")
        del saved["turned"]
        self.assertEqual(jobs.lacking(saved, "first", CLIPS), "the clip 01_Idle is played as")

    def test_every_clip_must_give_its_frames_and_a_count_for_each(self):
        saved = told()
        saved["by_frame"]["02_Walk"]["frames"] = []
        self.assertEqual(jobs.lacking(saved, "first", CLIPS), "the frames of 02_Walk it measured")
        saved = told()
        saved["by_frame"]["04_Attack"]["first"]["pairs"] = [4, 0]
        self.assertIn("in each frame of 04_Attack", jobs.lacking(saved, "first", CLIPS))

    def test_an_animal_the_numbers_do_not_name_is_lacking(self):
        self.assertIn("the crossing pairs of 'other'", jobs.lacking(told(), "other", CLIPS))

    def test_the_frames_must_add_up_to_the_total(self):
        saved = told()
        saved["totals"]["first"]["pairs"] += 1
        self.assertIn("a total for 'first' that its frames add up to", jobs.lacking(saved, "first", CLIPS))
        del saved["totals"]
        self.assertIn("a total for 'first'", jobs.lacking(saved, "first", CLIPS))


class RefitsTest(unittest.TestCase):
    """The refits' own saved numbers, asked what an export would ask of them."""

    def saved(self, version):
        return json.loads((REVIEWS / version / "refit.json").read_text(encoding="utf-8"))

    def test_the_eighth_the_tenth_and_the_twelfth_refits_numbers_serve_an_export_of_their_last_animals(self):
        for version, key in (("refit-v8", "knees"), ("refit-v10", "again"), ("refit-v12", "third")):
            with self.subTest(version=version):
                self.assertEqual(jobs.lacking(self.saved(version), key, CLIPS), "")

    def test_the_ninth_refits_numbers_do_not_and_say_why(self):
        # The ninth refit turned no knee and keeps the clips its animal plays under another heading, so a run stops on its numbers.
        self.assertEqual(jobs.lacking(self.saved("refit-v9"), "belly", CLIPS), "the clip 01_Idle is played as")

    def test_the_clips_a_run_would_play_are_the_last_animals(self):
        tenth = self.saved("refit-v10")
        self.assertEqual({clip: tenth["turned"][clip]["plays"] for clip in CLIPS}, {"01_Idle": "01_Idle · body", "02_Walk": "02_Walk · body", "03_Run": "03_Run · knees again", "04_Attack": "04_Attack · knees again"})

    def test_the_twelfth_refits_animal_plays_knees_of_its_own_in_the_run_and_the_attack(self):
        twelfth, tenth = self.saved("refit-v12"), self.saved("refit-v10")
        plays = {clip: twelfth["turned"][clip]["plays"] for clip in CLIPS}
        for clip in ("01_Idle", "02_Walk"):
            self.assertEqual(plays[clip], tenth["turned"][clip]["plays"])
        for clip in ("03_Run", "04_Attack"):
            self.assertNotEqual(plays[clip], tenth["turned"][clip]["plays"])
            self.assertTrue(plays[clip].startswith(clip))


class ThreadsTest(unittest.TestCase):
    START = ("blender", "-b", "--factory-startup", "--disable-autoexec")

    def test_the_number_after_either_spelling_is_read(self):
        self.assertEqual(jobs.threads([*self.START, "--threads", "1", "--python", "tool.py", "--", "--verify"]), 1)
        self.assertEqual(jobs.threads([*self.START, "-t", "4", "--python", "tool.py"]), 4)

    def test_a_line_that_names_none_leaves_blender_to_choose(self):
        self.assertEqual(jobs.threads([*self.START, "--python", "tool.py", "--", "--film"]), 0)
        self.assertEqual(jobs.threads([]), 0)

    def test_what_follows_the_bare_dashes_is_the_scripts_and_is_not_read(self):
        self.assertEqual(jobs.threads([*self.START, "--python", "tool.py", "--", "--threads", "1"]), 0)
        self.assertEqual(jobs.threads([*self.START, "-t", "1", "--python", "tool.py", "--", "-t", "8"]), 1)

    def test_a_flag_with_no_number_after_it_names_none(self):
        self.assertEqual(jobs.threads([*self.START, "--threads"]), 0)
        self.assertEqual(jobs.threads([*self.START, "-t", "--python", "tool.py"]), 0)


if __name__ == "__main__":
    unittest.main()
