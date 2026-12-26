"""What a run of the knee search starts from and what it calls what it makes: the job.

Every job here is made up. The tests check that a job which names
everything a run asks it for is let through, and that each thing a run
would trip over is caught and named before any study is opened.
"""

import dataclasses
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_knee_job as jobs

HEADINGS = ("units", "animals", "method")
# A first job: the animal copied plays clips in which no knee is turned.
FIRST = jobs.Job(
    version="made-up-1",
    review=Path("reviews/one"),
    build=Path("build/one"),
    study=Path("build/nought/study.blend"),
    numbers=Path("reviews/nought/numbers.json"),
    before="plain",
    after="turned",
    titles={"original": "As it was made", "plain": "Plain", "turned": "Knees turned"},
    bones={"plain": "Hulls · plain", "turned": "Hulls · turned"},
    ending="turned",
    saved_as="one.blend",
    chart="one.svg",
    drawn={},
    movie="one.mp4",
    note=("'{title}' turns no knee more than {most}°.", "It plays {plays}."),
    earlier="the made-up refit",
    built_on="made-up-0",
    built_by="just made-up",
)
# A second: the animal copied plays the first job's clips, so the copy is measured with no knee turned as well.
SECOND = dataclasses.replace(
    FIRST,
    version="made-up-2",
    review=Path("reviews/two"),
    build=Path("build/two"),
    study=Path("build/one/one.blend"),
    numbers=Path("reviews/one/numbers.json"),
    before="deeper",
    after="again",
    titles={"original": "As it was made", "plain": "Plain", "deeper": "Belly deeper", "again": "Knees turned again"},
    bones={"deeper": "Hulls · deeper", "again": "Hulls · again"},
    ending="turned again",
    saved_as="two.blend",
    plays="clips",
    start="unturned",
    had="first",
    was="unturned",
    apart="from_no_knee_turned_m",
    measured_on="Plain",
    yardstick="Plain",
    about=dict.fromkeys(HEADINGS, "said anew"),
)


def said(job, others=()):
    return jobs.unsound(job, HEADINGS, 16, others)


class SoundTest(unittest.TestCase):
    def test_a_job_that_names_everything_is_let_through(self):
        self.assertEqual(said(FIRST), "")
        self.assertEqual(said(SECOND, (FIRST,)), "")

    def test_a_job_cannot_be_changed_once_it_is_made(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            FIRST.after = "another"  # type: ignore[misc]

    def test_a_job_that_says_nothing_more_takes_the_first_refits_names(self):
        # The numbers the eighth refit saved are read by these names, so they are not to drift.
        self.assertEqual((FIRST.was, FIRST.apart), ("seventh", "from_the_seventh_m"))
        self.assertEqual((FIRST.plays, FIRST.start, FIRST.had, FIRST.measured_on, FIRST.yardstick, FIRST.about), ("", "", "", "", "", {}))


class AnimalsTest(unittest.TestCase):
    def test_the_copy_is_not_the_animal_copied(self):
        self.assertIn("apart", said(dataclasses.replace(FIRST, after="plain")))

    def test_neither_is_the_artists(self):
        self.assertIn("apart", said(dataclasses.replace(FIRST, before="original")))

    def test_the_copy_with_no_knee_turned_has_a_name_of_its_own(self):
        for taken in ("deeper", "again", "original"):
            self.assertIn("apart", said(dataclasses.replace(SECOND, start=taken)), taken)

    def test_every_animal_has_a_title(self):
        for missing in ("original", "plain", "turned"):
            titles = {key: title for key, title in FIRST.titles.items() if key != missing}
            self.assertIn("no title", said(dataclasses.replace(FIRST, titles=titles)), missing)

    def test_both_animals_drawn_have_hulls(self):
        for missing in ("plain", "turned"):
            bones = {key: name for key, name in FIRST.bones.items() if key != missing}
            self.assertIn("no hulls", said(dataclasses.replace(FIRST, bones=bones)), missing)

    def test_no_two_animals_share_a_title_or_their_hulls(self):
        self.assertIn("one title", said(dataclasses.replace(FIRST, titles=FIRST.titles | {"turned": "Plain"})))
        self.assertIn("one set of hulls", said(dataclasses.replace(FIRST, bones=dict.fromkeys(FIRST.bones, "Hulls"))))

    def test_the_stand_an_animal_is_measured_on_is_one_the_job_can_find(self):
        self.assertIn("stand", said(dataclasses.replace(SECOND, measured_on="Nowhere")))
        self.assertEqual(said(dataclasses.replace(SECOND, measured_on="")), "")

    def test_the_skin_the_artists_pairs_are_told_apart_in_is_another_animals_the_job_can_find(self):
        self.assertIn("no title for", said(dataclasses.replace(SECOND, yardstick="Nowhere")))
        # The animal copied need not be named: with no name given, its skin is the one.
        for own in ("Belly deeper", "Knees turned again"):
            self.assertIn("need not name", said(dataclasses.replace(SECOND, yardstick=own)), own)
        self.assertEqual(said(dataclasses.replace(SECOND, yardstick="")), "")


class AlreadyTurnedTest(unittest.TestCase):
    def test_what_the_animal_copied_plays_is_said_in_full_or_not_at_all(self):
        for half in ({"plays": ""}, {"start": ""}, {"had": ""}, {"plays": "", "start": ""}):
            self.assertIn("only in part", said(dataclasses.replace(SECOND, **half)), half)
        whole = dataclasses.replace(SECOND, plays="", start="", had="")
        self.assertEqual(said(whole), "")

    def test_no_two_legs_go_by_one_name(self):
        self.assertIn("one name", said(dataclasses.replace(SECOND, had="unturned")))
        for taken in jobs.TAKEN:
            self.assertIn("one name", said(dataclasses.replace(SECOND, was=taken)), taken)
            self.assertIn("one name", said(dataclasses.replace(SECOND, had=taken)), taken)

    def test_the_leg_the_search_starts_from_has_a_name(self):
        self.assertIn("by none", said(dataclasses.replace(FIRST, was="")))
        self.assertIn("by none", said(dataclasses.replace(FIRST, apart="")))


class HeldTest(unittest.TestCase):
    def test_a_job_holds_no_thigh_unless_it_says_so(self):
        self.assertEqual((FIRST.hold, SECOND.hold), ("", ""))

    def test_a_job_may_hold_its_thighs_to_the_artists_animal(self):
        self.assertEqual(said(dataclasses.replace(SECOND, hold=jobs.ARTISTS)), "")
        self.assertEqual(said(dataclasses.replace(FIRST, hold="original")), "")

    def test_and_to_no_other(self):
        for other in ("plain", "deeper", "again", "unturned", "someone"):
            self.assertIn("other than the artist's", said(dataclasses.replace(SECOND, hold=other)), other)


class NoteTest(unittest.TestCase):
    def test_the_note_names_its_animal_its_cap_and_its_clips(self):
        for line in ("It turns no knee more than {most}° and plays {plays}.", "'{title}' plays {plays}.", "'{title}' turns no knee more than {most}°."):
            self.assertIn("leaves out", said(dataclasses.replace(FIRST, note=(line,))), line)

    def test_a_note_that_asks_for_anything_else_is_refused(self):
        for line in ("'{title}' turns no knee more than {most}° in {clip}. It plays {plays}.", "'{title}' {most}° {plays} {", "'{title}' {most}° {plays} {0}"):
            self.assertIn("asks for more", said(dataclasses.replace(FIRST, note=(line,))), line)

    def test_the_cap_is_whichever_the_run_takes(self):
        self.assertEqual(jobs.unsound(FIRST, HEADINGS, 24), "")


class AboutTest(unittest.TestCase):
    def test_a_job_that_says_nothing_of_its_numbers_takes_what_the_first_says(self):
        self.assertEqual(said(dataclasses.replace(SECOND, about={})), "")

    def test_a_job_that_says_anything_says_it_under_every_heading(self):
        short = {heading: text for heading, text in SECOND.about.items() if heading != "method"}
        self.assertIn("['method']", said(dataclasses.replace(SECOND, about=short)))

    def test_and_under_no_heading_of_its_own(self):
        self.assertIn("['weather']", said(dataclasses.replace(SECOND, about=SECOND.about | {"weather": "fine"})))


class FilesTest(unittest.TestCase):
    def test_a_job_names_a_clip_a_chart_a_film_and_a_study(self):
        for wrong in ({"ending": ""}, {"chart": "one.png"}, {"movie": "one.gif"}, {"saved_as": "one.glb"}):
            self.assertIn("wrong kind", said(dataclasses.replace(FIRST, **wrong)), wrong)

    def test_a_job_leaves_what_another_made_alone(self):
        for same in ({"review": FIRST.review}, {"build": FIRST.build, "saved_as": FIRST.saved_as}, {"ending": FIRST.ending}, {"titles": SECOND.titles | {"again": FIRST.titles["turned"]}}):
            self.assertIn("made-up-1", said(dataclasses.replace(SECOND, **same), (FIRST,)), same)

    def test_two_studies_may_share_a_folder_under_two_names(self):
        self.assertEqual(said(dataclasses.replace(SECOND, build=FIRST.build), (FIRST,)), "")

    def test_with_no_other_job_named_nothing_is_in_its_way(self):
        self.assertEqual(said(dataclasses.replace(SECOND, review=FIRST.review, ending=FIRST.ending)), "")


if __name__ == "__main__":
    unittest.main()
