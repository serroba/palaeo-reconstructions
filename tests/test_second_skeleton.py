"""Another skeleton passed down the refit chain: the plan and the record.

The chain itself is thirteen Blender tools and is not run here. These
tests check that the plan is one a run can follow: every tool is on
disk, every flag a step is given is one its tool takes, every file a
step reads is one an earlier step leaves under the name its own tool
gives it, and the command for a step is that tool's `just` recipe with
only the folders changed. They check how a step's output is cut down,
how the record counts and how two records are compared.
"""

import contextlib
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import second_skeleton as chain

HULLS = Path("/somewhere/Theropods.zip")
ARCHIVE = Path("/somewhere/scripts.zip")
BUILD = Path("/somewhere/build")
BY_KEY = {step.key: step for step in chain.PLAN}
# Tools that take their flags from another tool's parser.
PARSER_OF = {
    "tools/rex_knees_again.py": "tools/rex_knees.py",
    "tools/rex_knees_flank.py": "tools/rex_knees.py",
    "tools/rex_knees_held.py": "tools/rex_knees.py",
}


def command(key: str, views: bool = False) -> list[str]:
    return chain.command(BY_KEY[key], "Gorgosaurus", HULLS, ARCHIVE, BUILD, "python", "blender", views)


def flags_of(tool: str) -> set[str]:
    """The flags a tool's own parser names."""
    source = (ROOT / PARSER_OF.get(tool, tool)).read_text(encoding="utf-8")
    return set(re.findall(r"add_argument\(\s*\"(--[a-z-]+)\"", source))


class PlanTest(unittest.TestCase):
    def test_the_plan_is_the_two_readers_the_thirteen_refits_and_the_motion_check(self) -> None:
        self.assertEqual(len(chain.PLAN), 16)
        self.assertEqual([step.key for step in chain.PLAN][:3], ["estimate", "lengths", "refit"])
        self.assertEqual(sum(step.title.split(" refit")[0].endswith(("th", "st", "nd", "rd")) for step in chain.PLAN), 13)
        self.assertEqual(sum(step.runs == "python" for step in chain.PLAN), 2)

    def test_every_tool_is_on_disk(self) -> None:
        for step in chain.PLAN:
            with self.subTest(step=step.key):
                self.assertTrue((ROOT / step.tool).is_file(), step.tool)

    def test_every_flag_a_step_is_given_is_one_its_tool_takes(self) -> None:
        for step in chain.PLAN:
            if step.runs != "blender":
                continue
            taken = flags_of(step.tool)
            given = {flag for flag, _, _ in step.reads} | {"--out", "--build", "--no-views"} | set(step.flags)
            with self.subTest(step=step.key):
                self.assertFalse(given - taken, f"{step.tool} takes no {sorted(given - taken)}")

    def test_the_two_readers_take_the_flags_they_are_given(self) -> None:
        self.assertLessEqual({"--animal", "--out"}, flags_of("tools/bodyvolume/fossil.py"))
        self.assertLessEqual({"--animal", "--out", "--build"}, flags_of("tools/bodyvolume/lengths.py"))

    def test_every_study_a_step_leaves_is_the_name_its_own_tool_saves(self) -> None:
        for step in chain.PLAN:
            if not step.leaves.endswith(".blend"):
                continue
            with self.subTest(step=step.key):
                self.assertIn(f'"{step.leaves}"', (ROOT / step.tool).read_text(encoding="utf-8"))

    def test_every_step_reads_the_study_the_step_before_it_in_the_chain_left(self) -> None:
        # Each refit of the Tyrannosaurus opens the study the one before it built.
        # The motion check and the sixth refit both open the fifth's.
        before = {"wrap": "body", "parts": "wrap", "seat": "parts", "motion": "seat", "folds": "seat", "weights": "folds", "knees": "weights"}
        before |= {"belly": "knees", "knees_again": "belly", "flank": "knees_again", "knees_flank": "flank", "knees_held": "knees_flank"}
        for key, earlier in before.items():
            study = {flag: (by, name) for flag, by, name in BY_KEY[key].reads}["--study"]
            with self.subTest(step=key):
                self.assertEqual(study, (earlier, BY_KEY[earlier].leaves))

    def test_a_step_that_borrows_says_what_and_one_borrows_a_measurement_of_the_tyrannosaurus(self) -> None:
        self.assertEqual([step.key for step in chain.PLAN if step.borrows], ["body", "belly", "flank"])
        for step in chain.PLAN:
            if step.borrows:
                self.assertIn("belongs to no one fossil", step.borrows)
        # The ninth refit's borrowed file also measures one saved study of the control, and the tool will take no other study.
        self.assertEqual([step.key for step in chain.PLAN if "one saved study of the Tyrannosaurus" in step.borrows], ["belly"])
        ninth = (chain.ROOT / BY_KEY["belly"].tool).read_text(encoding="utf-8")
        self.assertIn('RULE = ROOT / "docs" / "body-volume" / "direction-v3" / "results.json"', ninth)
        self.assertIn('    there = ruled["fossil"][MEASURED_THERE]\n', ninth)
        self.assertIn('    if ruled["study"]["study_sha256"] != study_sha256:\n        fail(f"{args.rule} measured another study than {args.study.name}")\n', ninth)
        # The eleventh reads the same file for its rule alone.
        eleventh = (chain.ROOT / BY_KEY["flank"].tool).read_text(encoding="utf-8")
        self.assertIn("RULE = ninth.RULE", eleventh)
        self.assertNotIn('ruled["fossil"]', eleventh)
        self.assertNotIn('ruled["study"]', eleventh)
        # Neither is given the flag that names the file, so each reads the saved one.
        for key in ("belly", "flank"):
            self.assertNotIn("--rule", chain.command(BY_KEY[key], "Gorgosaurus", Path("/h"), Path("/a"), Path("/b"), "python", "blender"))

    def test_the_plan_as_written_is_one_a_run_can_follow(self) -> None:
        self.assertIs(chain.checked(), chain.PLAN)

    def test_a_plan_that_reads_what_no_earlier_step_left_is_refused(self) -> None:
        late = (chain.PLAN[2], *chain.PLAN[:2])
        with self.assertRaisesRegex(ValueError, "does not come before it"):
            chain.checked(late)
        wrong = replace(BY_KEY["wrap"], reads=(("--study", "body", "adult-wrap.blend"),))
        with self.assertRaisesRegex(ValueError, "leaves no such file"):
            chain.checked((*chain.PLAN[:4], wrong))
        with self.assertRaisesRegex(ValueError, "two steps are called"):
            chain.checked((chain.PLAN[0], chain.PLAN[0]))
        with self.assertRaisesRegex(ValueError, "neither Python nor Blender"):
            chain.checked((replace(chain.PLAN[0], runs="shell"),))


class CommandTest(unittest.TestCase):
    def test_the_estimate_is_the_body_fossil_recipe_for_this_animal(self) -> None:
        self.assertEqual(command("estimate"), ["python", "-I", "tools/bodyvolume/fossil.py", str(HULLS), str(ARCHIVE), "--animal", "Gorgosaurus", "--out", str(BUILD / "estimate")])

    def test_the_lengths_are_read_as_the_first_refits_recipe_reads_them(self) -> None:
        made = command("lengths")
        self.assertEqual(made[:6], ["python", "-I", "tools/bodyvolume/lengths.py", str(HULLS), "--animal", "Gorgosaurus"])
        self.assertEqual(made[made.index("--build") + 1], str(BUILD / "lengths"))
        self.assertEqual(made[made.index("--out") + 1], str(BUILD / "lengths" / "skeleton.json"))

    def test_a_blender_step_is_run_headless_as_the_recipes_run_it(self) -> None:
        recipe = (ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn(" ".join(chain.HEADLESS), recipe)
        made = command("refit")
        self.assertEqual(made[: len(chain.HEADLESS) + 3], ["blender", *chain.HEADLESS, "tools/rex_refit.py", "--"])

    def test_a_step_reads_what_earlier_steps_left_for_this_animal_and_writes_in_its_own_folder(self) -> None:
        made = command("folds")
        given = dict(zip(made[made.index("--") + 1 :: 2], made[made.index("--") + 2 :: 2], strict=False))
        self.assertEqual(given["--study"], str(BUILD / "seat" / "adult-seat.blend"))
        self.assertEqual(given["--numbers"], str(BUILD / "seat" / "refit.json"))
        self.assertEqual(given["--estimates"], str(BUILD / "body" / "refit.json"))
        self.assertEqual(given["--motion"], str(BUILD / "motion" / "motion.json"))
        self.assertEqual(given["--out"], str(BUILD / "folds"))
        self.assertEqual(given["--build"], str(BUILD / "folds"))

    def test_no_command_names_a_folder_of_the_tyrannosaurus(self) -> None:
        for step in chain.PLAN:
            with self.subTest(step=step.key):
                self.assertFalse([part for part in command(step.key) if "tyrannosaurus" in part.lower()])

    def test_pictures_are_drawn_only_when_asked_for(self) -> None:
        self.assertEqual(command("wrap")[-1], "--no-views")
        self.assertNotIn("--no-views", command("wrap", views=True))
        self.assertNotIn("--no-views", command("estimate"))

    def test_no_step_is_given_a_setting(self) -> None:
        # Only file flags, the folders and the switch that draws no pictures.
        for step in chain.PLAN:
            if step.runs != "blender":
                continue
            made = command(step.key)
            flags = {part for part in made[made.index("--") + 1 :] if part.startswith("--")}
            with self.subTest(step=step.key):
                self.assertEqual(flags, {flag for flag, _, _ in step.reads} | {"--out", "--build", "--no-views"})
                self.assertEqual(step.flags, ())


class RecordTest(unittest.TestCase):
    def test_what_a_tool_said_is_its_own_last_lines_without_blenders_chatter_or_this_machines_folders(self) -> None:
        output = "\n".join(
            [
                "Blender 5.2.3 LTS",
                '00:00.971  blend            | Read blend: "/x/adult.blend"',
                "",
                f"refit: study saved as {chain.ROOT}/build/x/adult-refit.blend and reopened",
                "Error: Python script failed, check the message in the system console",
            ]
        )
        self.assertEqual(chain.said(output), ["refit: study saved as build/x/adult-refit.blend and reopened"])
        self.assertEqual(chain.said("\n".join(f"line {at}" for at in range(40)), kept=3), ["line 37", "line 38", "line 39"])

    def test_the_record_counts_what_ran_and_what_passed_and_names_where_it_stopped(self) -> None:
        steps = [
            {"step": "estimate", "ran": True, "passed": True},
            {"step": "lengths", "ran": True, "passed": True},
            {"step": "refit", "ran": True, "passed": False},
            {"step": "body", "ran": False, "passed": False},
        ]
        whole = chain.table("Gorgosaurus", steps)
        self.assertEqual((whole["steps_run"], whole["steps_passed"], whole["stopped_at"]), (3, 2, "refit"))
        self.assertEqual(whole["steps_in_the_chain"], len(chain.PLAN))
        self.assertIsNone(chain.table("Gorgosaurus", steps[:2])["stopped_at"])

    def test_two_records_are_compared_without_how_long_a_step_took(self) -> None:
        one = {"steps": [{"step": "refit", "passed": True, "seconds": 16, "numbers": {"metres_for_one_file_unit": 9.456}}]}
        slower = {"steps": [{"step": "refit", "passed": True, "seconds": 40, "numbers": {"metres_for_one_file_unit": 9.456}}]}
        self.assertEqual(chain.differing(one, slower), [])
        failed = {"steps": [{"step": "refit", "passed": False, "seconds": 16, "numbers": {"metres_for_one_file_unit": 9.456}}]}
        self.assertEqual(chain.differing(one, failed), ["steps.0.passed: True for False"])
        other = {"steps": [{"step": "refit", "passed": True, "seconds": 16, "numbers": {"metres_for_one_file_unit": 9.5}}]}
        self.assertEqual(len(chain.differing(one, other)), 1)
        # No number is let off for being close: both tables come from the same code.
        nearly = {"steps": [{"step": "refit", "passed": True, "seconds": 16, "numbers": {"metres_for_one_file_unit": 9.4560001}}]}
        self.assertEqual(chain.differing(one, nearly), ["steps.0.numbers.metres_for_one_file_unit: 9.456 for 9.4560001"])
        self.assertEqual(chain.differing({"a": 0.0}, {"a": 1e-12}), ["a: 0.0 for 1e-12"])
        self.assertEqual(chain.differing({"a": 1}, {"a": 1.0}), [])
        self.assertEqual(chain.differing({"a": True}, {"a": 1}), ["a: True for 1"])
        self.assertEqual(chain.entries(one), 3)
        self.assertEqual(chain.entries({"a": [1, 2, {"b": "x", "seconds": 4}], "source": {"estimate": "p", "model": "q"}}, apart=("seconds", "source.estimate")), 4)
        self.assertEqual(chain.differing({"steps": []}, one), ["steps: 0 for 1"])
        self.assertEqual(chain.differing({"a": 1}, {"b": 1}), ["a: in one and not the other", "b: in one and not the other"])

    def test_printing_the_plan_runs_nothing_and_gives_one_command_a_step(self) -> None:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(chain.main([str(HULLS), str(ARCHIVE), "--plan", "--build", str(BUILD)]), 0)
        lines = printed.getvalue().splitlines()
        self.assertEqual(len(lines), len(chain.PLAN))
        self.assertTrue(all("Gorgosaurus" in line for line in lines[:2]))
        self.assertTrue(all(str(BUILD / "gorgosaurus") in line for line in lines))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            chain.main([str(HULLS), str(ARCHIVE), "--plan", "--animal", "Allosaurus", "--animal", "Acrocanthosaurus (sailbacked)"])
        lines = printed.getvalue().splitlines()
        self.assertEqual(len(lines), 2 * len(chain.PLAN))
        self.assertIn(str(chain.BUILDS / "acrocanthosaurus-sailbacked" / "estimate"), lines[len(chain.PLAN)])

    def test_an_animals_name_makes_a_plain_folder_name(self) -> None:
        self.assertEqual(chain.slug("Gorgosaurus"), "gorgosaurus")
        self.assertEqual(chain.slug("Acrocanthosaurus (humpbacked)"), "acrocanthosaurus-humpbacked")
        self.assertNotEqual(chain.slug("Acrocanthosaurus (humpbacked)"), chain.slug("Acrocanthosaurus (sailbacked)"))

    def test_the_animals_of_an_archive_are_its_obj_files(self) -> None:
        with tempfile.TemporaryDirectory() as made:
            path = Path(made) / "hulls.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("Theropods/Gorgosaurus.obj", "")
                archive.writestr("Theropods/Allosaurus.OBJ", "")
                archive.writestr("Theropods/readme.txt", "")
            self.assertEqual(chain.animals_in(path), ["Allosaurus", "Gorgosaurus"])

    def test_the_control_is_compared_with_what_each_review_saved_and_every_step_has_such_a_table(self) -> None:
        for step in chain.PLAN:
            with self.subTest(step=step.key):
                self.assertTrue((ROOT / step.saved).is_file(), step.saved)
        with tempfile.TemporaryDirectory() as made:
            build, root = Path(made) / "build", Path(made) / "root"
            step = BY_KEY["refit"]
            (root / step.saved).parent.mkdir(parents=True)
            (build / step.key).mkdir(parents=True)
            (root / step.saved).write_text('{"metres_for_one_file_unit": 10.8, "source": {"numbers_of_that": "a/x.json", "numbers_sha256": "aa", "model_sha256": "mm"}}', encoding="utf-8")
            left = build / step.key / "refit.json"
            left.write_text('{"metres_for_one_file_unit": 10.8, "source": {"numbers_of_that": "b/x.json", "numbers_sha256": "bb", "model_sha256": "mm"}}', encoding="utf-8")
            found = chain.as_saved(step, build, root)
            self.assertEqual((found["same"], found["entries_compared"], found["places_that_differ"]), (True, 2, 0))
            # A number that differs is a difference, and so is another model: only where earlier tables lay is left out.
            left.write_text('{"metres_for_one_file_unit": 10.9, "source": {"numbers_of_that": "b/x.json", "numbers_sha256": "bb", "model_sha256": "mm"}}', encoding="utf-8")
            found = chain.as_saved(step, build, root)
            self.assertEqual((found["same"], found["places_that_differ"]), (False, 1))
            left.write_text('{"metres_for_one_file_unit": 10.8, "source": {"numbers_of_that": "b/x.json", "numbers_sha256": "bb", "model_sha256": "other"}}', encoding="utf-8")
            self.assertEqual(chain.as_saved(step, build, root)["differs_in"], ["source.model_sha256: 'other' for 'mm'"])
            # A checksum of an earlier table is left out only under `source`.
            left.write_text('{"metres_for_one_file_unit": 10.8, "numbers_sha256": "zz", "source": {"numbers_of_that": "b/x.json", "numbers_sha256": "bb", "model_sha256": "mm"}}', encoding="utf-8")
            self.assertFalse(chain.as_saved(step, build, root)["same"])
            self.assertFalse(chain.as_saved(BY_KEY["wrap"], build, root)["same"])

    def test_the_saved_estimate_also_compared_the_licensed_model_and_only_that_is_not_made_again(self) -> None:
        self.assertEqual({step.key: step.not_made for step in chain.PLAN if step.not_made}, {"estimate": ("model",)})
        self.assertEqual(chain.differing({"a": 1}, {"a": 1, "model": {"x": 2}}, apart=("model",)), [])
        self.assertEqual(chain.differing({"a": 1, "source": {"model": "p"}}, {"a": 1, "source": {"model": "q"}}, apart=("source.estimate",)), ["source.model: 'p' for 'q'"])

    def test_verify_stops_where_no_earlier_run_is_found(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no earlier run"):
            chain.main([str(HULLS), str(ARCHIVE), "--verify", "--build", "/nowhere/at/all", "--out", "/nowhere/at/all"])


# A stand-in for a step: it leaves the table its step would leave and then, where it is told to, fails as a tool does whose last check does not hold.
STAND_IN = """
import json, sys
folder, leaves, key, fails = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
print("Blender 5.2.3 LTS")
name = leaves if leaves.endswith(".json") else "refit.json"
json.dump({"metres_for_one_file_unit": 9.5, "step": key}, open(folder + "/" + name, "w"))
if key == fails:
    print(key + ": the made-up check does not hold")
    sys.exit(1)
print(key + ": done")
"""


class RunTest(unittest.TestCase):
    """The driver's own loop, with a stand-in for every tool."""

    def setUp(self) -> None:
        self.made = tempfile.TemporaryDirectory()
        self.addCleanup(self.made.cleanup)
        self.root = Path(self.made.name)
        self.hulls = self.root / "hulls.zip"
        with zipfile.ZipFile(self.hulls, "w") as archive:
            archive.writestr("Theropods/Made-up.obj", "")
        self.fails = "body"
        kept = chain.command

        def stand_in(step: chain.Step, animal: str, hulls: Path, archive: Path, build: Path, python: str, blender: str, views: bool = False) -> list[str]:
            (build / step.key).mkdir(parents=True, exist_ok=True)
            return [sys.executable, "-c", STAND_IN, str(build / step.key), step.leaves, step.key, self.fails]

        chain.command = stand_in  # type: ignore[assignment]
        self.addCleanup(setattr, chain, "command", kept)

    def go(self, *flags: str) -> str:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            chain.main([str(self.hulls), "scripts.zip", "--animal", "Made-up", "--build", str(self.root / "build"), "--out", str(self.root / "out"), *flags])
        return printed.getvalue()

    def table(self) -> dict:
        return json.loads((self.root / "out" / "made-up.json").read_text(encoding="utf-8"))

    def test_the_chain_stops_at_the_first_step_that_fails_and_runs_nothing_after_it(self) -> None:
        said = self.go()
        whole = self.table()
        self.assertEqual((whole["steps_run"], whole["steps_passed"], whole["stopped_at"]), (4, 3, "body"))
        self.assertEqual([one["ran"] for one in whole["steps"]], [True] * 4 + [False] * 12)
        self.assertEqual(whole["steps"][3]["said"], ["body: the made-up check does not hold"])
        self.assertEqual(whole["steps"][3]["exit"], 1)
        self.assertEqual(whole["steps"][2]["numbers"], {"metres_for_one_file_unit": 9.5})
        self.assertEqual(whole["steps"][3]["numbers"], {})
        self.assertIn("Made-up · 3 of 16 steps passed · stopped at body", said)
        self.assertEqual(whole["source"], {"hulls": "hulls.zip", "hulls_sha256": hashlib.sha256(self.hulls.read_bytes()).hexdigest()})
        self.assertFalse(whole["control"])
        self.assertNotIn("steps_as_saved", whole)
        # The same record lies under build/, and everything the step printed beside what it wrote.
        self.assertEqual((self.root / "build" / "made-up" / "record.json").read_text(encoding="utf-8"), (self.root / "out" / "made-up.json").read_text(encoding="utf-8"))
        self.assertIn("Blender 5.2.3 LTS", (self.root / "build" / "made-up" / "body" / "run.log").read_text(encoding="utf-8"))

    def test_a_chain_with_no_fault_passes_every_step_and_one_told_to_stop_stops_there(self) -> None:
        self.fails = "none"
        self.go()
        whole = self.table()
        self.assertEqual((whole["steps_passed"], whole["stopped_at"], whole["asked_to_stop_after"]), (16, None, None))
        self.go("--until", "refit")
        whole = self.table()
        self.assertEqual((whole["steps_run"], whole["steps_passed"], whole["stopped_at"], whole["asked_to_stop_after"]), (3, 3, None, "refit"))

    def test_a_run_can_start_part_way_from_what_an_earlier_run_left_and_not_past_a_step_that_failed(self) -> None:
        self.go()
        self.fails = "seat"
        self.go("--from", "body")
        whole = self.table()
        self.assertEqual((whole["steps_run"], whole["steps_passed"], whole["stopped_at"]), (7, 6, "seat"))
        with self.assertRaisesRegex(SystemExit, "no earlier run passed seat"):
            self.go("--from", "folds")

    def test_verify_compares_what_the_run_left_with_the_saved_table_and_runs_nothing(self) -> None:
        self.go()
        self.fails = "estimate"
        self.assertIn("agrees with made-up.json", self.go("--verify"))
        saved = self.root / "out" / "made-up.json"
        whole = self.table()
        whole["steps"][3]["said"] = ["body: something else"]
        saved.write_text(json.dumps(whole), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "differs from the saved table: steps.3.said.0"):
            self.go("--verify")
        whole = json.loads((self.root / "build" / "made-up" / "record.json").read_text(encoding="utf-8"))
        whole["steps"][0]["seconds"] += 100
        saved.write_text(json.dumps(whole), encoding="utf-8")
        self.assertIn("agrees", self.go("--verify"))

    def test_a_recount_reads_again_what_each_step_left_and_runs_nothing(self) -> None:
        self.go()
        before = self.table()
        self.fails = "estimate"
        log = self.root / "build" / "made-up" / "body" / "run.log"
        log.write_text("Blender 5.2.3 LTS\nbody: read again\n", encoding="utf-8")
        (self.root / "build" / "made-up" / "refit" / "refit.json").write_text('{"metres_for_one_file_unit": 7.25}', encoding="utf-8")
        self.go("--recount")
        after = self.table()
        self.assertEqual(after["steps"][3]["said"], ["body: read again"])
        self.assertEqual(after["steps"][2]["numbers"], {"metres_for_one_file_unit": 7.25})
        self.assertEqual([(one["ran"], one["passed"], one.get("seconds")) for one in after["steps"]], [(one["ran"], one["passed"], one.get("seconds")) for one in before["steps"]])
        self.assertEqual((after["steps_passed"], after["stopped_at"]), (3, "body"))

    def test_a_recount_gives_every_step_the_plans_words_as_they_stand_whether_or_not_it_ran(self) -> None:
        self.go()
        record = self.root / "build" / "made-up" / "record.json"
        whole = json.loads(record.read_text(encoding="utf-8"))
        # A record kept from before the plan's words for two steps were changed: one that ran and one that did not.
        for at in (1, 11):
            whole["steps"][at].update({"borrows": "as it was once said", "title": "an older title"})
        record.write_text(json.dumps(whole), encoding="utf-8")
        self.go("--recount")
        after = self.table()
        self.assertEqual([(one["title"], one["tool"], one["borrows"]) for one in after["steps"]], [(step.title, step.tool, step.borrows) for step in chain.PLAN])
        self.assertEqual([one["ran"] for one in after["steps"]], [True] * 4 + [False] * 12)

    def test_an_animal_may_be_asked_for_by_its_files_name(self) -> None:
        with zipfile.ZipFile(self.hulls, "w") as archive:
            archive.writestr("Theropods/Made-up (tall).obj", "")
            archive.writestr("Theropods/Other.obj", "")
        self.assertEqual(chain.named(["made-up-tall", "Other", "Made-up (tall)", "unknown"], self.hulls), ["Made-up (tall)", "Other", "Made-up (tall)", "unknown"])
        self.assertEqual(chain.named(["made-up-tall"], self.root / "no-such.zip"), ["made-up-tall"])
        said = self.go_for("made-up-tall")
        self.assertIn("Made-up (tall) · 3 of 16 steps passed", said)
        whole = json.loads((self.root / "out" / "made-up-tall.json").read_text(encoding="utf-8"))
        self.assertEqual(whole["animal"], "Made-up (tall)")
        self.assertEqual(chain.recorded("made-up-tall", self.root / "build"), "Made-up (tall)")
        self.assertEqual(chain.recorded("never-run", self.root / "build"), "never-run")

    def go_for(self, animal: str) -> str:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            chain.main([str(self.hulls), "scripts.zip", "--animal", animal, "--build", str(self.root / "build"), "--out", str(self.root / "out")])
        return printed.getvalue()

    def test_a_step_is_run_as_its_own_process_and_how_it_ended_is_kept(self) -> None:
        step, log = chain.PLAN[0], self.root / "logs" / "run.log"
        ended = chain.run(step, [sys.executable, "-c", "print('estimate: 4.6 m3')"], log)
        self.assertEqual((ended["passed"], ended["exit"], ended["said"]), (True, 0, ["estimate: 4.6 m3"]))
        ended = chain.run(step, [sys.executable, "-c", "import sys; print('estimate: no'); sys.exit(3)"], log)
        self.assertEqual((ended["passed"], ended["exit"], ended["said"]), (False, 3, ["estimate: no"]))
        self.assertEqual(log.read_text(encoding="utf-8"), "estimate: no\n")
        ended = chain.run(step, [sys.executable, "-c", "import time; print('estimate: slow', flush=True); time.sleep(20)"], log, patience=1)
        self.assertEqual((ended["passed"], ended["exit"]), (False, -1))
        self.assertEqual(ended["said"][-1], "estimate: stopped after 1 seconds")


if __name__ == "__main__":
    unittest.main()
