"""The saved tables of the other-skeletons study, and every figure its page states.

Nothing is run here: the chain needs Blender, the hulls and the licensed
model's studies. These tests read the tables saved beside the review
page and check that they hang together, that the limits the page quotes
are the ones in the tools' own source, and that each figure, each row
and each of a tool's words on the page is what a table holds.
"""

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import second_skeleton as chain

REVIEW = ROOT / "docs" / "second-skeleton" / "v1"
REX = ROOT / "species" / "tyrannosaurus-rex" / "reviews"
CONTROL = "Tyrannosaurus"
OTHERS = (
    "Acrocanthosaurus (humpbacked)",
    "Acrocanthosaurus (sailbacked)",
    "Allosaurus",
    "Anzu",
    "Archaeopteryx",
    "Coelophysis",
    "Dilophosaurus",
    "Gorgosaurus",
    "Microraptor",
    "Nothronychus",
    "Sinraptor",
    "Staurikosaurus",
    "Struthiomimus",
    "Suchomimus",
    "Velociraptor",
    "Yixianornis",
)
# The animals whose second refit gets as far as setting the trunk's hull on the fitted rig.
REACH = (CONTROL, "Acrocanthosaurus (humpbacked)", "Dilophosaurus", "Allosaurus", "Sinraptor", "Gorgosaurus")
# The animals the first refit refits and measures again, in order of how far it stretches the neck's bones: six it passes, five it stops.
NECKS = ("Gorgosaurus", CONTROL, "Sinraptor", "Acrocanthosaurus (humpbacked)", "Dilophosaurus", "Allosaurus", "Suchomimus", "Staurikosaurus", "Coelophysis", "Struthiomimus", "Nothronychus")
BONE = {"DEF-neck.01": "the first", "DEF-neck.02": "the second"}
STOPS_IN = {"estimate": "the estimate", "lengths": "the reader of lengths", "refit": "the first refit", "body": "the second refit", "belly": "the ninth refit"}
OWN_WORDS = re.compile(r"^(?:body|refit|rex_belly|ValueError): ")
# What the ninth refit says of the control's eighth refit, and the checksum of the study the by-direction numbers measured.
REFUSED = "docs/body-volume/direction-v3/results.json measured another study than adult-knees.blend"
RULE = ROOT / "docs" / "body-volume" / "direction-v3" / "results.json"
# How many of the chain's steps the control passed, each as saved.
AS_SAVED = 11
SHA = "6f9b606b7fa0a29cf510748528067bafe5aef5e8ddce9e7b832651502e46302a"
# Each reason a chain stops, by what the tool's last line says.
REASONS = {
    "no region": re.compile(r"no region is known for the part 'NeckSail'"),
    "no tail": re.compile(r"^KeyError: 'Tail'$"),
    "scaled": re.compile(r"the (\S+) would be scaled ([\d.]+) times"),
    "neck": re.compile(r"the neck is \+([\d.]+)% off the skeleton's after the refit"),
    "turned": re.compile(r"in 03_Run a bone outside the legs is turned ([\d.e-]+) from the original's"),
    "hull": re.compile(r"the Torso's bones stand ([\d.]+) m out as fitted and ([\d.]+) m as set on the rig"),
}


def table(animal: str) -> dict[str, Any]:
    return json.loads((REVIEW / f"{chain.slug(animal)}.json").read_text(encoding="utf-8"))


def why(animal: str) -> dict[str, Any]:
    return json.loads((REVIEW / f"why-{chain.slug(animal)}.json").read_text(encoding="utf-8"))


def last_words(whole: dict[str, Any]) -> str:
    """What the last step run said last."""
    return [one for one in whole["steps"] if one["ran"]][-1]["said"][-1]


def reason(whole: dict[str, Any]) -> str:
    return next(name for name, words in REASONS.items() if words.search(last_words(whole)))


def whole_length(whole: dict[str, Any]) -> str:
    lengths = whole["steps"][1].get("numbers", {}).get("lengths")
    return f"{lengths['whole']:.2f} m" if lengths else "not read"


def stops_row(whole: dict[str, Any]) -> str:
    """An animal's row of the page's first table."""
    said = OWN_WORDS.sub("", last_words(whole))
    name = f"{whole['animal']}, the control" if whole["control"] else whole["animal"]
    return f"| {name} | {whole_length(whole)} | {whole['steps_passed']} | {STOPS_IN[whole['stopped_at']]} | `{said}` |"


def hull_row(found: dict[str, Any]) -> str:
    """An animal's row of the page's table of the trunk's hull."""
    shoulders, out = found["shoulders"], found["farthest_outside_m"]
    closer = f"{shoulders['closer']:.2f}" + (" times as far apart" if found["animal"] == CONTROL else "")
    mm = [shoulders["before"]["off_the_mid_plane_m"], shoulders["middle_moved_m"], found["trunk_hull"]["farthest_corner_moved_m"], out["as_fitted"], out["as_set_on_the_rig"], out["apart"]]
    off, moved, corner, fitted, as_set, apart = (f"{abs(value) * 1000:.1f} mm" for value in mm)
    ends = "passes" if out["apart"] <= out["allowed"] else "stops"
    return f"| {found['animal']} | {found['metres_for_one_file_unit']:.2f} m | {off} | {closer} | {moved} | {corner} | {fitted} | {as_set} | {apart} | {ends} |"


def neck(animal: str) -> dict[str, Any]:
    return json.loads((REVIEW / f"neck-{chain.slug(animal)}.json").read_text(encoding="utf-8"))


def neck_row(found: dict[str, Any]) -> str:
    """An animal's row of the page's table of the neck."""
    read, after = found["neck"], found["shoulder_nearest"]["after"]
    along = read["shoulder_along_the_neck_units"]
    ends = "passes" if abs(read["miss"]) <= read["allowed"] else "stops"
    return (
        f"| {found['animal']} | {read['asked_m']:.3f} m | {read['factor']:.3f} | {along['before']:.5f} | {along['after']:.5f} | {BONE[after['from_the_joint_of']]} |"
        f" {read['shift_m'] * 1000:+.1f} mm | {read['miss']:+.2%} | {ends} |"
    )


def control_row(step: chain.Step, one: dict[str, Any]) -> str:
    """How a step's row of the control's table ends: the tool, whether it passed, whether its table is as saved, how many entries were compared, and the saved table."""
    saved = Path(step.saved)
    link = "../../../" + saved.as_posix() if saved.parts[0] == "species" else "../../" + saved.relative_to("docs").as_posix()
    if not one["ran"]:
        ended = "not run | | "
    elif not one["passed"]:
        ended = "no | | "
    else:
        ended = f"yes | {'yes' if one['as_saved']['same'] else 'no'} | {one['as_saved']['entries_compared']:,}"
    return f"| `{step.tool.removeprefix('tools/')}` | {ended} | [{name_of(saved)}]({link}) |"


def name_of(saved: Path) -> str:
    return "the body study" if saved.parts[0] == "docs" else saved.parent.name


def page() -> str:
    return (REVIEW / "README.md").read_text(encoding="utf-8")


class TablesTest(unittest.TestCase):
    """Each animal's record of its chain."""

    def test_there_is_a_table_for_each_of_the_seventeen_animals_and_no_other(self) -> None:
        found = sorted(path.name for path in REVIEW.glob("*.json") if not path.name.startswith(("why-", "neck-")))
        self.assertEqual(found, sorted(f"{chain.slug(animal)}.json" for animal in (*OTHERS, CONTROL)))
        for animal in (*OTHERS, CONTROL):
            whole = table(animal)
            self.assertEqual((whole["animal"], whole["version"], whole["control"]), (animal, chain.VERSION, animal == CONTROL))
            self.assertEqual(whole["source"], {"hulls": "Theropods.zip", "hulls_sha256": SHA})
            self.assertIsNone(whole["asked_to_stop_after"])

    def test_every_table_lists_the_plan_and_counts_what_it_lists(self) -> None:
        for animal in (*OTHERS, CONTROL):
            whole = table(animal)
            steps = whole["steps"]
            self.assertEqual([one["step"] for one in steps], list(chain.KEYS))
            self.assertEqual([(one["title"], one["tool"], one["borrows"]) for one in steps], [(step.title, step.tool, step.borrows) for step in chain.PLAN])
            ran = [one for one in steps if one["ran"]]
            self.assertEqual(steps[: len(ran)], ran, "a step ran after one that did not")
            self.assertEqual((whole["steps_in_the_chain"], whole["steps_run"], whole["steps_passed"]), (16, len(ran), sum(one["passed"] for one in ran)))
            # Only the last step run may have failed, and that is where the chain stopped.
            self.assertTrue(all(one["passed"] for one in ran[:-1]))
            self.assertEqual(whole["stopped_at"], None if ran[-1]["passed"] else ran[-1]["step"])
            for one in ran:
                self.assertEqual(one["passed"], one["exit"] == 0)
                self.assertTrue(one["said"], f"{animal}: {one['step']} said nothing")
                if not one["passed"]:
                    self.assertEqual(one["numbers"], {})
            for one in steps[len(ran) :]:
                self.assertEqual((one["ran"], one["passed"]), (False, False))
                self.assertNotIn("said", one)

    def test_each_first_refit_that_passed_kept_its_scale_and_each_reader_its_lengths(self) -> None:
        for animal in (*OTHERS, CONTROL):
            steps = table(animal)["steps"]
            if steps[1]["passed"]:
                lengths = steps[1]["numbers"]["lengths"]
                self.assertEqual(len(lengths), 14)
                self.assertTrue(all(value > 0 for value in lengths.values()))
            if steps[2]["passed"]:
                self.assertGreater(steps[2]["numbers"]["metres_for_one_file_unit"], 0)

    def test_no_other_animal_passes_the_fourth_step(self) -> None:
        passed = {animal: table(animal)["steps_passed"] for animal in OTHERS}
        self.assertEqual(max(passed.values()), 3)
        self.assertEqual(sorted(animal for animal, count in passed.items() if count == 3), ["Acrocanthosaurus (humpbacked)", "Allosaurus", "Dilophosaurus", "Gorgosaurus", "Sinraptor"])
        stopped = [table(animal)["stopped_at"] for animal in OTHERS]
        self.assertEqual({step: stopped.count(step) for step in sorted(set(stopped))}, {"body": 5, "estimate": 1, "lengths": 1, "refit": 9})
        # How many of the sixteen each of the first four steps ran to its end on.
        self.assertEqual([sum(table(animal)["steps"][at]["passed"] for animal in OTHERS) for at in range(4)], [15, 14, 5, 0])

    def test_every_stop_is_one_of_six_reasons(self) -> None:
        told = {animal: reason(table(animal)) for animal in OTHERS}
        counts = {name: sorted(animal for animal, why_ in told.items() if why_ == name) for name in REASONS}
        self.assertEqual(counts["no region"], ["Acrocanthosaurus (sailbacked)"])
        self.assertEqual(counts["no tail"], ["Yixianornis"])
        self.assertEqual(counts["scaled"], ["Anzu", "Archaeopteryx", "Microraptor", "Velociraptor"])
        self.assertEqual(counts["neck"], ["Coelophysis", "Nothronychus", "Staurikosaurus", "Struthiomimus", "Suchomimus"])
        self.assertEqual(counts["turned"], ["Acrocanthosaurus (humpbacked)", "Dilophosaurus"])
        self.assertEqual(counts["hull"], ["Allosaurus", "Gorgosaurus", "Sinraptor"])
        # A reason belongs to one step.
        at = {name: {table(animal)["stopped_at"] for animal in animals} for name, animals in counts.items()}
        self.assertEqual(at, {"no region": {"estimate"}, "no tail": {"lengths"}, "scaled": {"refit"}, "neck": {"refit"}, "turned": {"body"}, "hull": {"body"}})

    def test_the_control_passes_eleven_steps_and_leaves_each_table_as_saved(self) -> None:
        whole = table(CONTROL)
        self.assertEqual((whole["steps_run"], whole["steps_passed"], whole["stopped_at"], whole["steps_as_saved"]), (AS_SAVED + 1, AS_SAVED, "belly", AS_SAVED))
        self.assertEqual([step.key for step in chain.PLAN[:AS_SAVED]][-1], "knees")
        for step, one in zip(chain.PLAN[:AS_SAVED], whole["steps"], strict=False):
            found = one["as_saved"]
            self.assertEqual((found["same"], found["places_that_differ"], found["differs_in"]), (True, 0, []), step.key)
            self.assertEqual(found["compared_with"], step.saved)
            self.assertTrue((ROOT / step.saved).is_file(), step.saved)
            self.assertGreater(found["entries_compared"], 0)
            # What is not compared is where earlier tables lay and, for the estimate, what the saved run made beside.
            self.assertEqual(found["left_out"], [*chain.PLACES, *step.not_made])
        for one in whole["steps"][AS_SAVED:]:
            self.assertNotIn("as_saved", one)
        self.assertNotIn("steps_as_saved", table("Gorgosaurus"))

    def test_the_control_stops_where_the_ninth_refit_is_given_a_study_built_again(self) -> None:
        stopped = table(CONTROL)["steps"][AS_SAVED]
        self.assertEqual((stopped["step"], stopped["tool"], stopped["ran"], stopped["passed"], stopped["exit"]), ("belly", "tools/rex_belly.py", True, False, 1))
        self.assertEqual(stopped["said"][-1], f"rex_belly: {REFUSED}")
        self.assertLess(stopped["seconds"], 3)
        self.assertIn("one saved study of the Tyrannosaurus", stopped["borrows"])
        # The numbers it would not take another study for are a measurement of the eighth refit's study, by name and by checksum.
        ruled = json.loads(RULE.read_text(encoding="utf-8"))
        self.assertEqual(ruled["study"]["study"], "adult-knees.blend")
        self.assertEqual(chain.PLAN[AS_SAVED - 1].leaves, "adult-knees.blend")
        self.assertTrue(ruled["study"]["study_sha256"].startswith("f1f99c1a"))
        self.assertIn("knees at 0.5", ruled["fossil"])
        # The eighth refit the control built has the saved table, entry for entry.
        eighth = table(CONTROL)["steps"][AS_SAVED - 1]["as_saved"]
        self.assertEqual((eighth["same"], eighth["entries_compared"]), (True, 12661))
        # The tools that make those numbers are not steps of the chain, and the ninth has a flag for the numbers.
        tools = {step.tool for step in chain.PLAN}
        for name in ("tools/rex_skins.py", "tools/bodyvolume/direction_rule.py"):
            self.assertTrue((ROOT / name).is_file())
            self.assertNotIn(name, tools)
        self.assertIn('parser.add_argument("--rule", type=Path, default=RULE,', (ROOT / "tools" / "rex_belly.py").read_text(encoding="utf-8"))
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        self.assertRegex(recipes, r"body-direction-rule ALLIGATOR CAIMAN CHICKEN \*FLAGS:\n    \{\{ PYTHON \}\} -I tools/bodyvolume/direction_rule\.py --scan alligator=.* --out docs/body-volume/direction-v3 ")

    def test_the_limits_the_page_quotes_are_the_tools_own(self) -> None:
        maths = (ROOT / "tools" / "refit_maths.py").read_text(encoding="utf-8")
        first = (ROOT / "tools" / "rex_refit.py").read_text(encoding="utf-8")
        second = (ROOT / "tools" / "rex_body.py").read_text(encoding="utf-8")
        probe = (ROOT / "tools" / "second_skeleton_why.py").read_text(encoding="utf-8")
        self.assertIn("\nLEAST, MOST = 0.25, 4.0\n", maths)
        self.assertIn("\nCLOSE = 0.005\n", first)
        self.assertIn("\nSAME = 1e-5\n", first)
        self.assertIn("if turned > base.SAME:", second)
        self.assertEqual(second.count("if abs(far * scale - drawn) > 1e-3:"), 1)
        self.assertIn("\nALLOWED = 1e-3\n", probe)
        # The neck's factor is solved as the probe solves it again: the path is the bones stretched less a part taken as kept.
        self.assertIn('    found["neck"] = chain(\n        skeleton["neck"], scale, -model["neck_before"], model["neck_bones"]\n    )\n', maths)
        self.assertIn("    return (skeleton / scale - kept) / scaled\n", maths)
        self.assertIn('factor = maths.chain(wanted["neck"], scale, -was["neck_before"], was["neck_bones"])', probe)
        self.assertIn('    found["neck"] = found["neck_bones"] - found["neck_before"]\n', first)
        self.assertIn('        "neck_before": float(at_shoulder - at[NECK[0]]),\n', first)
        # Each of a tool's messages the reasons are read from is still that tool's.
        self.assertIn('raise ValueError(f"the {name} would be scaled {factor:.3g} times")', maths)
        self.assertIn("off the skeleton's after the refit", first)
        self.assertIn("a bone outside the legs is turned {turned:.1e} from the original's", second)
        self.assertIn("no region is known for the part {name!r}", (ROOT / "tools" / "bodyvolume" / "skeleton.py").read_text(encoding="utf-8"))

    def test_the_last_tool_alone_opens_a_saved_table_of_the_control_whatever_it_is_given(self) -> None:
        # Every other saved file a tool names is only what a flag falls back on. This one is read as it is.
        held = (ROOT / "tools" / "rex_knees_held.py").read_text(encoding="utf-8")
        self.assertEqual(held.count("json.loads(JOB.numbers.read_text("), 1)
        self.assertIn('numbers=twelfth.REVIEW / "refit.json",', held)
        self.assertEqual(chain.PLAN[-1].tool, "tools/rex_knees_held.py")
        for step in chain.PLAN[2:-1]:
            source = (ROOT / step.tool).read_text(encoding="utf-8")
            self.assertNotIn("JOB.numbers.read_text(", source, step.tool)
            self.assertNotRegex(source, r'REVIEW / "\w+\.json"\)\.read_text\(', step.tool)


class WhyTest(unittest.TestCase):
    """What the second refit was watched doing on the six animals that reach its check of the trunk's hull."""

    def test_there_is_a_reading_for_each_animal_that_reaches_the_check_and_no_other(self) -> None:
        self.assertEqual(sorted(path.name for path in REVIEW.glob("why-*.json")), sorted(f"why-{chain.slug(animal)}.json" for animal in REACH))
        reach = [animal for animal in (*OTHERS, CONTROL) if table(animal)["steps_passed"] >= 3]
        self.assertEqual(sorted(reach), sorted(REACH))
        for animal in REACH:
            self.assertEqual((why(animal)["animal"], why(animal)["version"]), (animal, chain.VERSION))

    def test_each_reading_ends_as_the_animals_chain_did(self) -> None:
        for animal in REACH:
            found, whole = why(animal), table(animal)
            ended = found["second_refit"]
            self.assertEqual(ended["passed"], whole["steps"][3]["passed"])
            if animal == CONTROL:
                self.assertEqual((ended["passed"], ended["stopped_with"], ended["stopped_by_this_check"]), (True, None, False))
                continue
            self.assertEqual(ended["stopped_with"], last_words(whole))
            self.assertEqual(ended["stopped_by_this_check"], reason(whole) == "hull")
            # The refit saves its scale to five figures and the reading to six.
            self.assertAlmostEqual(found["metres_for_one_file_unit"] / whole["steps"][2]["numbers"]["metres_for_one_file_unit"], 1.0, delta=6e-5)

    def test_the_two_distances_are_the_ones_the_second_refit_gives_and_the_check_ends_as_they_say(self) -> None:
        for animal in REACH:
            found = why(animal)
            out = found["farthest_outside_m"]
            self.assertEqual(out["allowed"], 0.001)
            # Each is saved to six figures, so the two may differ by a micron.
            self.assertAlmostEqual(out["apart"], abs(out["as_fitted"] - out["as_set_on_the_rig"]), delta=1.1e-6)
            self.assertEqual(found["second_refit"]["stopped_by_this_check"], out["apart"] > out["allowed"], animal)
            told = REASONS["hull"].search(found["second_refit"]["stopped_with"] or "")
            if told:
                self.assertEqual((float(told[1]), float(told[2])), (round(out["as_fitted"], 4), round(out["as_set_on_the_rig"], 4)))

    def test_the_shoulders_middle_lies_a_thousandth_of_a_file_unit_off_the_plane_and_moves_as_foretold(self) -> None:
        for animal in REACH:
            found = why(animal)
            hips, shoulders, unit = found["hips"], found["shoulders"], found["metres_for_one_file_unit"]
            self.assertAlmostEqual(abs(shoulders["before"]["off_the_mid_plane_m"]) / unit, 0.001, delta=1e-6)
            self.assertAlmostEqual(shoulders["closer"], shoulders["after"]["apart_sideways_m"] / shoulders["before"]["apart_sideways_m"], delta=2e-6)
            self.assertAlmostEqual(shoulders["foretold_m"], abs(shoulders["before"]["off_the_mid_plane_m"]) * (1 - shoulders["closer"]), delta=2e-8)
            # "To within a thousandth of a millimetre."
            self.assertAlmostEqual(shoulders["middle_moved_m"], shoulders["foretold_m"], delta=1e-6)
            self.assertAlmostEqual(abs(shoulders["after"]["off_the_mid_plane_m"]), abs(shoulders["before"]["off_the_mid_plane_m"]) * shoulders["closer"], delta=1e-6)
            # The hips mirror each other: their middle is on the plane, within a tenth of a micron, and stays.
            for value in (hips["before"]["off_the_mid_plane_m"], hips["after"]["off_the_mid_plane_m"], hips["middle_moved_m"]):
                self.assertLess(abs(value), 1e-7)
            # A hull laid from the hip to a shoulder that moved has turned about the hip, and its far corners moved at least as far.
            hull = found["trunk_hull"]
            self.assertGreaterEqual(hull["farthest_corner_moved_m"], shoulders["middle_moved_m"])
            self.assertGreater(hull["line_turned_deg"], 0.1)
            self.assertGreaterEqual(hull["hulls"], 1)

    def test_the_reading_of_the_control_is_the_second_refits_own_saved_one(self) -> None:
        found = why(CONTROL)
        saved = json.loads((REX / "refit-v2" / "refit.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(found["shoulders"]["closer"], saved["closer"]["shoulders"], delta=5e-6)
        self.assertAlmostEqual(found["hips"]["closer"], saved["closer"]["hips"], delta=5e-5)
        self.assertAlmostEqual(found["metres_for_one_file_unit"], saved["metres_for_one_file_unit"], delta=6e-4)
        # The shoulders are brought as far apart as the skeleton's, joint to joint, which is a little more than sideways alone since they do not mirror each other.
        self.assertAlmostEqual(found["shoulders"]["after"]["apart_m"], saved["skeleton_widths_m"]["shoulder_apart"], delta=5e-4)
        self.assertLess(found["shoulders"]["after"]["apart_sideways_m"], found["shoulders"]["after"]["apart_m"])


class NeckTest(unittest.TestCase):
    """What the first refit was watched doing to the neck on the eleven animals it refits and measures again."""

    def test_there_is_a_reading_for_each_animal_the_first_refit_measures_again_and_no_other(self) -> None:
        self.assertEqual(sorted(path.name for path in REVIEW.glob("neck-*.json")), sorted(f"neck-{chain.slug(animal)}.json" for animal in NECKS))
        reached = [animal for animal in (*OTHERS, CONTROL) if table(animal)["steps"][2]["ran"] and (table(animal)["steps"][2]["passed"] or reason(table(animal)) == "neck")]
        self.assertEqual(sorted(reached), sorted(NECKS))
        factors = [neck(animal)["neck"]["factor"] for animal in NECKS]
        self.assertEqual(factors, sorted(factors))
        for animal in NECKS:
            self.assertEqual((neck(animal)["animal"], neck(animal)["version"]), (animal, chain.VERSION))

    def test_each_reading_ends_as_the_animals_chain_did(self) -> None:
        for animal in NECKS:
            found, whole = neck(animal), table(animal)
            ended, read = found["first_refit"], found["neck"]
            self.assertEqual(ended["passed"], whole["steps"][2]["passed"], animal)
            self.assertEqual(read["allowed"], 0.005)
            self.assertEqual(ended["stopped_by_this_check"], abs(read["miss"]) > read["allowed"])
            self.assertEqual(read["asked_m"], whole["steps"][1]["numbers"]["lengths"]["neck"])
            if ended["passed"]:
                self.assertIsNone(ended["stopped_with"])
                # The refit saves its scale to five figures and the reading to six.
                self.assertAlmostEqual(found["metres_for_one_file_unit"] / whole["steps"][2]["numbers"]["metres_for_one_file_unit"], 1.0, delta=6e-5)
                continue
            self.assertEqual(ended["stopped_with"], last_words(whole))
            told = REASONS["neck"].search(ended["stopped_with"])
            assert told is not None
            self.assertEqual(f"{read['miss'] * 100:.2f}", told[1])

    def test_the_bones_are_as_long_as_solved_and_the_neck_is_off_by_what_the_shoulders_place_moved(self) -> None:
        for animal in NECKS:
            found = neck(animal)
            read, unit = found["neck"], found["metres_for_one_file_unit"]
            bones, along = read["bones_units"], read["shoulder_along_the_neck_units"]
            self.assertAlmostEqual(read["asked_units"], read["asked_m"] / unit, delta=2e-6)
            # The solve: the bones stretched, less the part behind the shoulder as it lay, is the neck asked for.
            self.assertAlmostEqual(read["factor"] * bones["before"] - along["before"], read["asked_units"], delta=2e-6)
            self.assertAlmostEqual(bones["after"], read["factor"] * bones["before"], delta=2e-6)
            # Each place is saved to six figures, so their difference is good to a tenth of a millionth.
            self.assertAlmostEqual(read["shift_units"], along["before"] - along["after"], delta=1e-7)
            self.assertAlmostEqual(read["shift_m"], read["shift_units"] * unit, delta=2e-7)
            self.assertAlmostEqual(read["miss"], read["shift_units"] / read["asked_units"], delta=2e-5)
            self.assertAlmostEqual(read["read_m"], read["asked_m"] * (1 + read["miss"]), delta=2e-5)

    def test_the_artists_animal_is_one_and_the_place_jumps_to_the_first_neck_bone_in_the_five_that_stop(self) -> None:
        readings = {animal: neck(animal) for animal in NECKS}
        # Before any refit the animal is the artist's, whichever skeleton it is to be fitted to.
        before = {(found["neck"]["bones_units"]["before"], found["neck"]["shoulder_along_the_neck_units"]["before"], json.dumps(found["shoulder_nearest"]["before"])) for found in readings.values()}
        self.assertEqual(len(before), 1)
        self.assertEqual((readings[CONTROL]["shoulder_nearest"]["before"]["from_the_joint_of"], readings[CONTROL]["shoulder_nearest"]["before"]["to_the_joint_of"]), ("DEF-neck.02", "DEF-neck.03"))
        stops = [animal for animal, found in readings.items() if found["first_refit"]["stopped_by_this_check"]]
        self.assertEqual(stops, list(NECKS[6:]))
        for animal, found in readings.items():
            after = found["shoulder_nearest"]["after"]
            self.assertEqual((after["from_the_joint_of"], after["to_the_joint_of"]), ("DEF-neck.01", "DEF-neck.02") if animal in stops else ("DEF-neck.02", "DEF-neck.03"), animal)
            # The place is on its stretch, and the stretch that is a neck bone is that bone stretched.
            self.assertTrue(0 <= after["along_units"] <= after["long_units"])
        # One place for all five: the foot of the shoulder's perpendicular on a bone whose joint and direction no factor changes.
        places = {found["neck"]["shoulder_along_the_neck_units"]["after"] for animal, found in readings.items() if animal in stops}
        shifts = {f"{found['neck']['shift_units']:.7f}" for animal, found in readings.items() if animal in stops}
        self.assertEqual((f"{places.pop():.5f}", shifts), ("0.03435", {"0.0061001"}))
        self.assertEqual(len(places), 0)
        for animal, found in readings.items():
            if animal not in stops:
                self.assertLess(abs(found["neck"]["shift_units"]), 2e-5)
                self.assertLess(abs(found["neck"]["miss"]), 2e-4)
        # The first neck bone is shorter on the artist's animal than the foot lies along it, so the foot is past its end there.
        first_bone = {round(readings[animal]["shoulder_nearest"]["after"]["long_units"] / readings[animal]["neck"]["factor"], 5) for animal in stops}
        self.assertEqual(len(first_bone), 1)
        self.assertLess(first_bone.pop(), 0.03435)


class StatedTest(unittest.TestCase):
    """Every figure the page states is one a saved table holds."""

    def setUp(self) -> None:
        self.page = page()
        self.others = {animal: table(animal) for animal in OTHERS}
        self.readings = {animal: why(animal) for animal in REACH}

    def said(self, *sentences: str) -> None:
        for sentence in sentences:
            self.assertIn(sentence, self.page)

    def test_the_title_and_the_result(self) -> None:
        self.said(
            "the refit chain stops within its first four steps on all sixteen, for six reasons",
            "None of the sixteen gets past the fourth of the chain's sixteen steps. Five pass the first refit and stop in the second. Nine stop in the first refit."
            " One stops where its lengths are read and one where its body is estimated.",
            "passes eleven steps and after each comes out with every number its review saved. At the twelfth it stops as well",
            "The estimate ran on 15 of the 16 animals, the lengths on 14, the first refit on 5 and the second refit on none. The twelve steps after it were never reached.",
            "The chain is two readers and fourteen Blender tools",
            "seventeen published skeletons",
        )
        self.assertEqual((len(OTHERS), len(chain.PLAN), len(REASONS)), (16, 16, 6))
        self.assertEqual([step.tool.startswith("tools/bodyvolume/") for step in chain.PLAN], [True, True] + [False] * 14)
        self.assertEqual(max(whole["steps_passed"] for whole in self.others.values()), 3)

    def test_the_table_of_where_each_animal_stops(self) -> None:
        rows = [stops_row(table(CONTROL)), *(stops_row(whole) for whole in self.others.values())]
        for row in rows:
            self.assertIn(row + "\n", self.page)
        # Sorted by how far each got, and the table holds no other row.
        listed = re.search(r"\| Animal \| Snout to tail tip \|.*?\n\| --- .*?\n((?:\|.*\n)+)", self.page)
        assert listed is not None
        shown = listed[1].splitlines()
        self.assertEqual(sorted(shown), sorted(rows))
        passed = [int(row.split(" | ")[2]) for row in shown]
        self.assertEqual(passed, sorted(passed, reverse=True))

    def test_the_table_of_the_six_reasons(self) -> None:
        counts = {name: sum(reason(whole) == name for whole in self.others.values()) for name in REASONS}
        self.assertEqual(counts, {"no region": 1, "no tail": 1, "scaled": 4, "neck": 5, "turned": 2, "hull": 3})
        self.said(
            "| A part the estimate has no region for | the estimate | 1 |",
            "| No tail hull | the reader of lengths | 1 |",
            "| A segment scaled more than four times | the first refit | 4 |",
            "| The neck more than 0.5% from the skeleton's after the refit | the first refit | 5 |",
            "| A bone outside the legs turned by more than 1e-05 | the second refit | 2 |",
            "| The trunk's hull more than 1 mm from where the fit held it, by its farthest corner | the second refit | 3 |",
        )

    def test_the_segments_beyond_the_first_refits_limit(self) -> None:
        told = {animal: REASONS["scaled"].search(last_words(whole)) for animal, whole in self.others.items()}
        scaled = {animal: (found[1], float(found[2])) for animal, found in told.items() if found}
        self.assertEqual(scaled, {"Anzu": ("hand.L", 7.26), "Velociraptor": ("hand.L", 6.29), "Microraptor": ("hand.L", 5.59), "Archaeopteryx": ("upper_arm.L", 4.2)})
        self.assertTrue(all(times > 4.0 for _, times in scaled.values()))
        self.said(
            "more than four times as long or less than a quarter as long",
            "Anzu's hand would be scaled 7.26 times, Velociraptor's 6.29, Microraptor's 5.59 and Archaeopteryx's upper arm 4.2.",
        )

    def test_the_necks_that_miss(self) -> None:
        told = {animal: REASONS["neck"].search(last_words(whole)) for animal, whole in self.others.items()}
        missed = {animal: float(found[1]) for animal, found in told.items() if found}
        self.assertEqual(missed, {"Suchomimus": 4.02, "Staurikosaurus": 3.45, "Coelophysis": 3.35, "Struthiomimus": 2.97, "Nothronychus": 2.50})
        self.said(
            "**Five necks come out 2.5% to 4.0% long, all by one fixed length.**",
            "more than 0.5% from the skeleton's",
            "On Suchomimus the neck is 4.02% long, on Staurikosaurus 3.45%, on Coelophysis 3.35%, on Struthiomimus 2.97% and on Nothronychus 2.50%.",
        )
        readings = {animal: neck(animal) for animal in NECKS}
        stops = [animal for animal in NECKS if readings[animal]["first_refit"]["stopped_by_this_check"]]
        self.assertEqual(sorted(stops), sorted(missed))
        along = readings[CONTROL]["neck"]["shoulder_along_the_neck_units"]
        after = readings["Suchomimus"]["neck"]["shoulder_along_the_neck_units"]["after"]
        self.assertEqual((f"{along['before']:.5f}", f"{after:.5f}", f"{along['before'] - after:.4f}"), ("0.04045", "0.03435", "0.0061"))
        factors = {animal: readings[animal]["neck"]["factor"] for animal in NECKS}
        self.assertEqual((f"{min(factors[a] for a in stops):.2f}", f"{max(factors[a] for a in stops):.2f}"), ("1.20", "1.78"))
        passes = [animal for animal in NECKS if animal not in stops]
        self.assertEqual((len(passes), f"{min(factors[a] for a in passes):.2f}", f"{max(factors[a] for a in passes):.2f}"), (6, "0.89", "1.09"))
        metres = [readings[animal]["neck"]["shift_m"] * 100 for animal in stops]
        self.assertEqual((f"{min(metres):.1f}", f"{max(metres):.1f}"), ("1.0", "6.9"))
        # How far the shoulders' middle is from the bone it is nearest: the second on the artist's animal, the first in the five that stop.
        second = {readings[animal]["shoulder_nearest"]["before"]["shoulder_off_the_line_units"] for animal in NECKS}
        first = {readings[animal]["shoulder_nearest"]["after"]["shoulder_off_the_line_units"] for animal in stops}
        self.assertEqual(([f"{value:.4f}" for value in second], [f"{value:.4f}" for value in first]), (["0.0664"], ["0.0668"]))
        # Among those that pass, the more the bones are stretched the farther the second bone lies, and never as far as the first.
        away = [readings[animal]["shoulder_nearest"]["after"]["shoulder_off_the_line_units"] for animal in passes]
        self.assertEqual(away, sorted(away))
        self.assertLess(away[-1], first.copy().pop())
        self.assertEqual(f"{readings[CONTROL]['neck']['miss']:.2%}", "0.02%")
        self.said("The Tyrannosaurus has both. Its neck is 0.02% off for the first.")
        self.assertEqual(f"{max(abs(readings[a]['neck']['shift_units']) for a in passes):.5f}", "0.00002")
        self.said(
            "On the artist's animal that place lies 0.04045 file units along the neck's bones, on the second of them.",
            "In the five that stop the bones are stretched 1.20 to 1.78 times, and the place is on the first neck bone, 0.03435 file units along, in all five alike.",
            "so the neck reads long by the 0.0061 file units between the two places: 1.0 cm to 6.9 cm in these animals' own metres",
            "The six that pass are stretched 0.89 to 1.09 times. There the place stays on the second bone and moves by 0.00002 file units at most, and that is the whole of the 0.02% by which the Tyrannosaurus's own neck is off.",
            "it is 0.0664 file units from the second on the artist's animal, and 0.0668 from the first in the five that stop",
            "somewhere between 1.09 and 1.20 times the first becomes the nearer",
        )
        # The longest of the five necks misses least, since one fixed length is a smaller share of it.
        self.assertEqual(max(stops, key=lambda animal: readings[animal]["neck"]["asked_units"]), "Nothronychus")
        self.assertEqual(min(missed, key=lambda animal: missed[animal]), "Nothronychus")

    def test_what_the_picture_shows(self) -> None:
        asked = self.others["Gorgosaurus"]["steps"][1]["numbers"]["lengths"]
        artists = json.loads((REX / "refit-v1" / "refit.json").read_text(encoding="utf-8"))["original_m"]

        def times(part: str, side: str = "") -> str:
            """How many times as long for the trunk the skeleton's part is as the artist's."""
            mine = sum(artists[f"{one}{side}"] for one in part.split("+")) / artists["trunk"]
            return f"{sum(asked[one] for one in part.split('+')) / asked['trunk'] / mine:.2f}"

        both = {part: [times(part, side) for side in (".L", ".R")] for part in ("shank", "metatarsus", "thigh+shank+metatarsus", "forearm", "hand")}
        self.assertEqual(both, {"shank": ["1.09", "1.10"], "metatarsus": ["0.77", "0.76"], "thigh+shank+metatarsus": ["0.95", "0.96"], "forearm": ["0.50", "0.58"], "hand": ["1.48", "1.60"]})
        self.assertEqual(times("tail"), "1.08")
        self.said(
            "the skeleton asks for shanks 1.09 and 1.10 times as long and metatarsi 0.77 and 0.76 times, so legs 0.95 and 0.96 times as long from hip to ankle, a tail 1.08 times as long, forearms 0.50 and 0.58 times and hands 1.48 and 1.60 times",
            "It is a test of the tool and not a reconstruction of Gorgosaurus.",
        )

    def test_the_table_of_the_neck(self) -> None:
        rows = [neck_row(neck(animal)) for animal in NECKS]
        for row in rows:
            self.assertIn(row + "\n", self.page)
        listed = re.search(r"\| Animal \| Neck asked for \|.*?\n\| --- .*?\n((?:\|.*\n)+)", self.page)
        assert listed is not None
        self.assertEqual(listed[1].splitlines(), rows)
        self.assertEqual([row.rsplit(" | ", 1)[1] for row in rows], ["passes |"] * 6 + ["stops |"] * 5)

    def test_the_bones_turned_by_a_hundred_thousandth(self) -> None:
        told = {animal: REASONS["turned"].search(last_words(whole)) for animal, whole in self.others.items()}
        self.assertEqual({animal: found[1] for animal, found in told.items() if found}, {"Acrocanthosaurus (humpbacked)": "1.0e-05", "Dilophosaurus": "1.1e-05"})
        self.said("It allows a difference of 1e-05 in any entry of a bone's axes. In the run clip the humpbacked Acrocanthosaurus differs by 1.0e-05 and Dilophosaurus by 1.1e-05.")

    def test_the_table_of_the_trunks_hull(self) -> None:
        rows = [hull_row(found) for found in self.readings.values()]
        for row in rows:
            self.assertIn(row + "\n", self.page)
        listed = re.search(r"\| Animal \| One file unit \|.*?\n\| --- .*?\n((?:\|.*\n)+)", self.page)
        assert listed is not None
        self.assertEqual(listed[1].splitlines(), rows)
        # Those that pass come first.
        self.assertEqual([row.rsplit(" | ", 1)[1] for row in rows], ["passes |"] * 3 + ["stops |"] * 3)

    def test_what_the_page_says_of_the_trunks_hull(self) -> None:
        readings = self.readings
        mm = {animal: found["farthest_outside_m"]["apart"] * 1000 for animal, found in readings.items()}
        self.assertEqual({animal: f"{value:.1f}" for animal, value in mm.items() if value > 1}, {"Gorgosaurus": "3.6", "Sinraptor": "2.6", "Allosaurus": "1.2"})
        self.said("On Gorgosaurus the two differ by 3.6 mm, on Sinraptor by 2.6 mm and on Allosaurus by 1.2 mm.", "which must agree within 1 mm")
        control = readings[CONTROL]
        self.assertEqual(f"{abs(control['shoulders']['before']['off_the_mid_plane_m']) * 1000:.1f}", "10.8")
        self.said("one thousandth of a file unit to one side of the rig's own mid-plane, which is 10.8 mm at the Tyrannosaurus's size")

        def spread(of: Any, places: int) -> tuple[str, str]:
            values = [of(found) for found in readings.values()]
            return f"{min(values):.{places}f}", f"{max(values):.{places}f}"

        self.assertEqual(spread(lambda found: found["shoulders"]["closer"], 2), ("0.41", "0.55"))
        self.assertEqual(spread(lambda found: found["shoulders"]["middle_moved_m"] * 1000, 1), ("2.8", "6.1"))
        self.assertEqual(spread(lambda found: found["trunk_hull"]["line_turned_deg"], 2), ("0.12", "0.16"))
        self.assertEqual(spread(lambda found: found["trunk_hull"]["farthest_corner_moved_m"] * 1000, 1), ("3.0", "7.8"))
        self.said(
            "brings the shoulders to between 0.41 and 0.55 times as far apart, about the mid-plane, so their middle moves towards the plane by 2.8 mm to 6.1 mm",
            "by 0.12° to 0.16°, and its corners move by up to 3.0 mm to 7.8 mm",
            "In all six animals that reach this check the middle moved by what that arithmetic foretells, to within a thousandth of a millimetre.",
        )
        corner = {animal: f"{found['trunk_hull']['farthest_corner_moved_m'] * 1000:.1f}" for animal, found in readings.items()}
        out = control["farthest_outside_m"]
        self.assertEqual((corner[CONTROL], corner["Gorgosaurus"], corner["Acrocanthosaurus (humpbacked)"]), ("6.3", "5.8", "7.8"))
        self.assertEqual((f"{out['as_fitted'] * 1000:.1f}", f"{out['as_set_on_the_rig'] * 1000:.1f}", f"{mm[CONTROL]:.1f}"), ("127.8", "127.6", "0.2"))
        self.assertEqual(f"{mm['Dilophosaurus']:.1f}", "0.8")
        self.assertEqual(f"{mm['Acrocanthosaurus (humpbacked)']:.1f}", "0.2")
        self.said(
            "Its hull moves 6.3 mm, more than Gorgosaurus's 5.8 mm.",
            "that distance is 127.8 mm as fitted and 127.6 mm as set: 0.2 mm apart",
            "The humpbacked Acrocanthosaurus passes the same way with a hull moved 7.8 mm, and Dilophosaurus with 0.8 mm of the 1 mm used.",
            "it passed because the one distance the check compares changed by 0.2 mm",
        )
        # Beside the widest the trunk's bones are to one side, in the second refit's own saved numbers.
        widest = max(json.loads((REX / "refit-v2" / "refit.json").read_text(encoding="utf-8"))["trunk"]["bones_half_width_m"])
        self.assertEqual(f"{widest:.2f}", "0.67")
        self.assertLess(float(corner[CONTROL]) / 1000 / widest, 0.01)
        self.said("That is under one per cent of the 0.67 m the trunk's bones are wide to one side at their widest.")

    def test_the_table_of_the_control(self) -> None:
        whole = table(CONTROL)
        rows = [control_row(step, one) for step, one in zip(chain.PLAN, whole["steps"], strict=True)]
        for row in rows:
            self.assertRegex(self.page, r"\n\| [^|\n]+ " + re.escape(row) + r"\n")
        listed = re.search(r"\| Step \| Tool \| Passes \| As saved \| Entries compared \| The saved table \|\n\| --- .*?\n((?:\|.*\n)+)", self.page)
        assert listed is not None
        self.assertEqual([line.split(" | ", 1)[1] for line in listed[1].splitlines()], [row[2:] for row in rows])
        self.assertEqual((self.page.count("| yes | yes |"), self.page.count("| no | |"), self.page.count("| not run | |")), (AS_SAVED, 1, 4))
        compared = sum(one["as_saved"]["entries_compared"] for one in whole["steps"][:AS_SAVED])
        self.assertEqual(f"{compared:,}", "36,113")
        self.assertEqual(len(chain.PLACES), 10)
        self.said(
            "so those ten entries are not compared",
            "Every other entry of the eleven tables is compared, 36,113 in all, and each must be the same as written: no number is let off for being close.",
            "36,113 numbers, words and truths, each the same as written, with no number let off for being close",
            "Eleven steps pass and the twelfth stops the run, so the last four were not run.",
        )
        # What the two runs took, as the page rounds it.
        others = sum(one["seconds"] for whole_ in self.others.values() for one in whole_["steps"] if one["ran"])
        self.assertLess(abs(others / 60 - 4), 1.5)
        hours = sum(one["seconds"] for one in whole["steps"] if one["ran"]) / 3600
        self.assertLess(abs(hours - 1), 0.1)
        self.said("The sixteen others take about four minutes together. The Tyrannosaurus takes about an hour to reach its stop.")

    def test_what_the_page_says_of_the_controls_stop(self) -> None:
        self.said(
            f"| Tyrannosaurus, the control | 11.52 m | 11 | the ninth refit | `{REFUSED}` |",
            "**The Tyrannosaurus itself stops at the twelfth step, and the chain is a step short.**",
            "The control's eighth refit has every one of the saved table's 12,661 entries, and its file is not the file that was measured",
            "stops in about a second",
            "The measurement is made by `rex_skins.py`, which reads the skins out of a study, and `bodyvolume/direction_rule.py`, which learns the rule from the scans of three living animals and sets the study beside it. Neither is among the sixteen, and this study did not run them.",
            f"The ninth refit stops with `{REFUSED}`. That file records the checksum of the study it measured, `f1f99c1a…`.",
            "a table the same as the saved one in all 12,661 entries compared",
            "The control ran seven of the twelve a second time. The last five, from the ninth refit on, have only their first run.",
            "The ninth refit has a flag for the by-direction numbers.",
            "No animal reached it, the control included.",
            "What stops the control is a seventh thing and is not the animal's",
        )
        # Seven of the twelve steps after the second refit ran again, and five did not.
        whole = table(CONTROL)
        self.assertEqual((sum(one["passed"] for one in whole["steps"][4:]), sum(not one["passed"] for one in whole["steps"][4:])), (7, 5))
        self.assertEqual([step.key for step in chain.PLAN].index("belly"), 11)

    def test_the_source_and_the_pictures(self) -> None:
        self.said(f"SHA-256 `{SHA[:8]}…{SHA[-6:]}`", "5,784,142 bytes")
        for name in ("gorgosaurus-side.webp", "gorgosaurus-side-bones.webp"):
            self.assertTrue((REVIEW / name).is_file())
            self.assertIn(f"]({name})", self.page)
        for name in re.findall(r"\]\(((?:why-|neck-)?[a-z-]+\.json)\)", self.page):
            self.assertTrue((REVIEW / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
