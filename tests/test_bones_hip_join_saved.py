"""The saved table of the published legs' hip bones laid on the scanned hip, and what the page says of it.

No deposit is read and nothing is laid on anything: the table is held to
itself, to the first study's table, and to the page that tells of it.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_hip_join as tool
from bones import bend, fit
from bones.straight import angle

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v10"


def read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return found


MAIN = read("docs/bones/v10/join.json")
FIRST = read("docs/bones/v1/bones.json")
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
RIGHT, LEFT, BOTH, PLAN = MAIN["right"], MAIN["left"], MAIN["both"], MAIN["plan"]
SIDES = {"right": RIGHT, "left": LEFT}
TRIED = len(PLAN["shifts"]["along"]) * len(PLAN["shifts"]["up"]) * len(PLAN["shifts"]["across"]) * len(PLAN["rolls"])
# The works the page names, each as the page names it, and the number it is linked by.
WORKS = {
    "Besl and McKay (1992)": "10.1109/34.121791",
    "Umeyama (1991)": "10.1109/34.88573",
    "Chetverikov, Stepanov and Krsek (2005)": "10.1016/j.imavis.2004.05.007",
    "Jacobson, Kavan and Sorkine-Hornung (2013)": "10.1145/2461912.2461916",
    "Hutchinson, Delp, Anderson and Blemker (2017)": "10.6084/m9.figshare.4982492.v1",
    "van Bijlert, van Soest and Schulp (2021)": "10.6084/m9.figshare.14387081.v1",
}


def turn(told: list[float]) -> np.ndarray:
    """A turn told as its axis as long as its angle, as a matrix."""
    return bend.about(np.array(told), float(np.linalg.norm(told)))


def signed(value: float, places: int = 3) -> str:
    """A number as the page writes it, with a true minus sign."""
    return f"{value:.{places}f}".replace("-", "−")


def place(at: list[float]) -> str:
    return "(" + ", ".join(signed(value) for value in at) + ")"


class TableTest(unittest.TestCase):
    def test_it_is_made_from_the_first_studys_bones_and_says_how(self) -> None:
        self.assertEqual((MAIN["version"], MAIN["about"]), ("bones-v10", tool.ABOUT))
        self.assertEqual(MAIN["source"]["bones"], "docs/bones/v1/bones.json")
        for name in ("leg", "tail"):
            for key in ("what", "doi", "paper", "file", "sha256", "licence"):
                self.assertEqual(MAIN["source"][name][key], FIRST["sources"][name][key], (name, key))
        self.assertEqual(MAIN["source"]["tail"]["other_specimen"], FIRST["sources"]["tail"]["other_specimen"])
        self.assertEqual(MAIN["source"]["leg"]["licence"]["figshare"], "none stated")

    def test_the_plan_is_the_tools_own(self) -> None:
        plan = tool.Plan()
        self.assertEqual((PLAN["points"], PLAN["keep"], PLAN["steps"], PLAN["same"]), (plan.points, plan.keep, plan.steps, plan.same))
        self.assertEqual(PLAN["shifts"], {"along": list(plan.along), "up": list(plan.up), "across": list(plan.across)})
        self.assertEqual(PLAN["rolls"], list(plan.rolls))
        self.assertEqual(PLAN["hip_points"], MAIN["hip"]["corners"] + plan.dense)
        self.assertEqual(TRIED, 135)

    def test_the_hip_and_the_ilia_are_the_first_studys(self) -> None:
        self.assertEqual(MAIN["hip"]["corners"], FIRST["tail"]["hip_part"]["corners"])
        self.assertEqual(BOTH["hip_centres_apart"]["scanned_hip_wide"], FIRST["tail"]["hip_part"]["width"])
        self.assertEqual(BOTH["hip_centres_apart"]["model"], FIRST["leg"]["across"]["hips_apart"])
        files = FIRST["leg"]["bone_files"]
        for name, side in tool.SIDES.items():
            self.assertEqual(SIDES[name]["bone"], side.ilium)
            self.assertEqual(SIDES[name]["femur"]["corners"], files[side.femur.removeprefix("leg.")]["corners"])
            self.assertIn(side.ilium.removeprefix("leg."), files)
        self.assertAlmostEqual(float(np.linalg.norm(np.subtract(RIGHT["centre"]["model"], LEFT["centre"]["model"]))), BOTH["hip_centres_apart"]["model"], places=9)

    def test_a_point_of_the_hips_own_surface_is_nearer_its_points_than_either_ilium(self) -> None:
        own = MAIN["hip"]["own_surface_median_cm"]
        self.assertGreater(own, 0.0)
        for told in SIDES.values():
            self.assertGreater(told["left_between"]["median_cm"], 3 * own)

    def test_every_starting_is_counted_and_the_endings_are_in_order(self) -> None:
        for name, told in SIDES.items():
            starts, rows = told["starts"], told["endings"]
            self.assertEqual((told["points"], starts["tried"]), (PLAN["points"], TRIED), name)
            self.assertLessEqual(starts["settled"], starts["tried"])
            self.assertEqual(starts["agree"], rows[0]["count"])
            self.assertLessEqual(sum(row["count"] for row in rows), starts["settled"])
            self.assertEqual(rows[0]["centre_from_closest_cm"], 0.0)
            self.assertEqual([row["counted_rms_cm"] for row in rows], sorted(row["counted_rms_cm"] for row in rows))
            for row in rows[1:]:
                self.assertGreater(row["centre_from_closest_cm"], 100 * PLAN["same"])
            self.assertLessEqual(starts["steps"][0], starts["steps"][1])
            self.assertLess(starts["steps"][1], PLAN["steps"])

    def test_what_is_left_between_is_told_in_order(self) -> None:
        for told in SIDES.values():
            left = told["left_between"]
            self.assertEqual(left["counted_rms_cm"], told["endings"][0]["counted_rms_cm"])
            self.assertLess(left["median_cm"], left["nine_in_ten_cm"])
            self.assertLess(left["nine_in_ten_cm"], left["most_cm"])

    def test_each_centre_is_carried_by_its_iliums_placing(self) -> None:
        for name, told in SIDES.items():
            placing = told["placing"]
            self.assertAlmostEqual(placing["turned"], float(np.linalg.norm(placing["turn"])), delta=0.002)
            carried = turn(placing["turn"]) @ np.array(told["centre"]["model"]) + np.array(placing["shift"])
            np.testing.assert_allclose(carried, told["centre"]["carried"], atol=0.002, err_msg=name)
            self.assertFalse(told["centre"]["inside"])
            self.assertEqual(told["femur"]["inside"], 0)

    def test_what_is_said_of_the_two_sides_together_is_what_each_side_holds(self) -> None:
        right, left = np.array(RIGHT["centre"]["carried"]), np.array(LEFT["centre"]["carried"])
        differ = BOTH["sides_differ"]
        self.assertAlmostEqual(BOTH["hip_centres_apart"]["carried"], float(np.linalg.norm(right - left)), delta=0.0005)
        self.assertAlmostEqual(differ["along_cm"], 100 * (left[0] - right[0]), delta=0.02)
        self.assertAlmostEqual(differ["up_cm"], 100 * (left[1] - right[1]), delta=0.02)
        self.assertAlmostEqual(differ["from_the_middle_cm"]["right"] + differ["from_the_middle_cm"]["left"], 100 * (right[2] - left[2]), delta=0.02)
        turns = {name: turn(told["placing"]["turn"]) for name, told in SIDES.items()}
        self.assertAlmostEqual(differ["turn_between"], angle(turns["left"].T @ turns["right"]), delta=0.02)
        alike = BOTH["turned_alike"]
        np.testing.assert_allclose(fit.about(fit.halfway(turns["right"], turns["left"])), alike["turn"], atol=0.01)
        self.assertAlmostEqual(alike["turned"], float(np.linalg.norm(alike["turn"])), delta=0.002)

    def test_the_legs_are_farther_apart_hung_than_in_the_model_and_farthest_carried_whole(self) -> None:
        for told in (BOTH["feet_apart"], BOTH["femora_least_apart_cm"]):
            self.assertLess(told["model"], told["turned_alike"])
            self.assertLess(told["turned_alike"], told["carried_whole"])
        self.assertLess(BOTH["hip_centres_apart"]["model"], BOTH["hip_centres_apart"]["carried"])
        self.assertLess(BOTH["hip_centres_apart"]["carried"], BOTH["hip_centres_apart"]["scanned_hip_wide"])

    def test_the_fits_started_again_all_settled_and_say_what_was_changed(self) -> None:
        for told in SIDES.values():
            runs = told["moved_when"]
            self.assertEqual(sorted(runs), ["all_counted", "fewer_counted", "other_points", "size_free"])
            self.assertTrue(all(run["settled"] for run in runs.values()))
            self.assertEqual(runs["fewer_counted"]["share"], tool.Plan().fewer)
            self.assertLess(runs["fewer_counted"]["counted_rms_cm"], told["left_between"]["counted_rms_cm"])
            self.assertGreater(runs["all_counted"]["counted_rms_cm"], told["left_between"]["counted_rms_cm"])
            self.assertLess(runs["size_free"]["size"], 1.0)

    def test_the_models_left_ilium_is_its_right_mirrored_and_its_left_centre_is_not(self) -> None:
        sides = BOTH["model_sides"]
        self.assertLess(sides["left_ilium_from_right_mirrored_mm"], 0.001)
        self.assertGreater(sides["left_centre_from_right_mirrored_cm"], 1.0)


class PageTest(unittest.TestCase):
    def said(self, sentence: str, times: int = 1) -> None:
        self.assertEqual(PAGE.count(sentence), times, sentence)

    def test_the_title_states_the_tables_figures(self) -> None:
        title = PAGE.splitlines()[0]
        apart = BOTH["hip_centres_apart"]
        self.assertTrue(title.startswith("# Bones V10 · "))
        self.assertIn(f"end {RIGHT['left_between']['median_cm']:.2f} cm and {LEFT['left_between']['median_cm']:.2f} cm from it at the median", title)
        self.assertIn(f"land {apart['carried']:.3f} m apart where the model has them {apart['model']:.3f} m apart", title)

    def test_the_page_is_dated_and_says_what_it_is(self) -> None:
        self.assertEqual(PAGE.splitlines()[2], "28 December 2026 · Two published deposits, of two animals · Bones laid on one another by a rule, nothing reshaped, nothing published · Specialist review pending")
        self.said("- NumPy and SciPy, and Blender 5.2.3 LTS for the pictures.")

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_table_holds(self) -> None:
        r, left, apart, differ = RIGHT, LEFT, BOTH["hip_centres_apart"], BOTH["sides_differ"]
        between = {name: told["left_between"] for name, told in SIDES.items()}
        second = r["endings"][1]
        along, up = differ["along_cm"], differ["up_cm"]
        middle = differ["from_the_middle_cm"]
        self.said(f"Half of the right ilium's points end within {between['right']['median_cm']:.2f} cm of the scanned hip and nine in ten within {between['right']['nine_in_ten_cm']:.2f} cm. For the left ilium it is {between['left']['median_cm']:.2f} cm and {between['left']['nine_in_ten_cm']:.2f} cm.")
        self.said(f"land {apart['carried']:.3f} m apart, {middle['right']:.1f} cm to the right of the scanned hip's middle and {middle['left']:.1f} cm to its left")
        self.said(f"The leg model's two hip joint centres are {apart['model']:.3f} m apart and its femora pass through each other.")
        self.said(f"with the distance between the hip joint centres marked on both: {apart['carried']:.2f} m and {apart['model']:.2f} m](joined.webp)")
        self.said(f"The left centre lands {along:.1f} cm further forward than the right one and {up:.1f} cm higher.")
        self.said(f"On the right, {r['starts']['agree']} of the {TRIED} startings end at the closest placing and {second['count']} end at another, {second['centre_from_closest_cm']:.1f} cm away")
        self.said(f"no better known than those {along:.1f} cm")
        self.said(f"{PLAN['points']:,} points are spread over the ilium")
        self.said(f"its {MAIN['hip']['corners']:,} corners and {PLAN['hip_points'] - MAIN['hip']['corners']:,} points spread over its surface")
        self.said(f"lies {MAIN['hip']['own_surface_median_cm']:.2f} cm from the nearest of them at the median")
        self.said(f"started from {TRIED} placings")
        self.assertEqual(r["starts"]["settled"] + left["starts"]["settled"], 2 * TRIED)
        self.said(f"Every one of the {2 * TRIED} startings settled.")
        self.said(f"no corner is more than {BOTH['model_sides']['left_ilium_from_right_mirrored_mm']:.4f} mm off")
        self.said(f"the right hip centre lands at {place(r['centre']['carried'])} m and the left one at {place(left['centre']['carried'])} m")
        self.said(f"They are {apart['carried']:.3f} m apart. The scanned hip part is {apart['scanned_hip_wide']:.3f} m wide.")
        self.said(
            f"The right one is {r['centre']['to_scanned_hip_cm']:.1f} cm from the nearest point of the scanned hip and the left one {left['centre']['to_scanned_hip_cm']:.1f} cm."
            f" In the model each is {r['centre']['to_own_ilium_cm']:.1f} cm and {left['centre']['to_own_ilium_cm']:.1f} cm from its own ilium."
        )
        self.assertEqual(r["femur"]["corners"], left["femur"]["corners"])
        self.said(
            f"None of the {r['femur']['corners']:,} corners of either lies inside the scanned hip. The right femur comes within {r['femur']['to_scanned_hip_cm']:.1f} cm of it"
            f" and the left within {left['femur']['to_scanned_hip_cm']:.1f} cm, where in the model each comes within {r['femur']['to_own_ilium_cm']:.1f} cm"
            f" and {left['femur']['to_own_ilium_cm']:.1f} cm of its own ilium."
        )
        self.said(f"The left centre is {along:.1f} cm further forward than the right one, {up:.1f} cm higher and {middle['left'] - middle['right']:.1f} cm further from the middle.")
        self.said(f"its left hip centre is {BOTH['model_sides']['left_centre_from_right_mirrored_cm']:.1f} cm from where its right one would be")
        next_left = left["endings"][1]["counted_rms_cm"]
        self.assertGreater(next_left, 2 * left["endings"][0]["counted_rms_cm"])
        self.said(f"On the left, {left['starts']['agree']} of the {TRIED} startings end at the closest placing, and the next ending is more than twice as far from the scanned hip, {next_left:.1f} cm for the points counted.")
        self.said(
            f"On the right only {r['starts']['agree']} end at the closest placing, where {r['endings'][0]['counted_rms_cm']:.2f} cm is left for the points counted."
            f" {second['count']} end at a second placing where {second['counted_rms_cm']:.2f} cm is left, which carries the hip centre {second['centre_from_closest_cm']:.1f} cm from the first."
        )
        self.said(f"Left free, the size comes to {r['moved_when']['size_free']['size']:.2f} on the right and {left['moved_when']['size_free']['size']:.2f} on the left.")
        self.said(f"The ilia are turned {differ['turn_between']:.0f}° from each other")
        self.said(f"the two feet would stand {BOTH['feet_apart']['carried_whole']:.2f} m apart where the model has them {BOTH['feet_apart']['model']:.3f} m apart")
        self.said(f"which is {BOTH['turned_alike']['turned']:.1f}°, and each is then shifted")
        self.said(f"The feet are then {BOTH['feet_apart']['turned_alike']:.2f} m apart, and the two femora, which pass through each other in the model, are {BOTH['femora_least_apart_cm']['turned_alike']:.1f} cm apart at the nearest.")
        self.assertLess(BOTH["femora_least_apart_cm"]["model"], 0.5)
        self.said(f"the farthest points are {between['right']['most_cm']:.0f} cm and {between['left']['most_cm']:.0f} cm off")
        self.said(f"With all the points counted the centres move {r['moved_when']['all_counted']['centre_moves_cm']:.1f} cm and {left['moved_when']['all_counted']['centre_moves_cm']:.1f} cm.")
        self.said(f"**The two sides disagree by {along:.1f} cm along the body**, and on the right two placings {second['centre_from_closest_cm']:.1f} cm apart are almost equally close.")
        self.said("counted as the same when they carry the hip joint centre to within 1 cm of each other")
        self.assertEqual(PLAN["same"], 0.01)
        self.said("shifted by −20, −10, 0, 10 and 20 cm along the body, by −10, 0 and 10 cm up and by −10, 0 and 10 cm across, and rolled by −20°, 0° and 20° about the length of the body")
        self.assertEqual((PLAN["shifts"], PLAN["rolls"]), ({"along": [-0.2, -0.1, 0.0, 0.1, 0.2], "up": [-0.1, 0.0, 0.1], "across": [-0.1, 0.0, 0.1]}, [-20.0, 0.0, 20.0]))
        self.said("Only the closest eight tenths of the points are counted at each step")
        self.assertEqual(PLAN["keep"], 0.8)

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        between = {name: told["left_between"] for name, told in SIDES.items()}
        rows = [
            f"| Turned, from the frame the first study placed the model in | {RIGHT['placing']['turned']:.1f}° | {LEFT['placing']['turned']:.1f}° |",
            f"| The eight tenths counted, root mean square | {between['right']['counted_rms_cm']:.2f} cm | {between['left']['counted_rms_cm']:.2f} cm |",
            f"| All the points, at the median | {between['right']['median_cm']:.2f} cm | {between['left']['median_cm']:.2f} cm |",
            f"| Nine in ten within | {between['right']['nine_in_ten_cm']:.2f} cm | {between['left']['nine_in_ten_cm']:.2f} cm |",
            f"| The farthest point | {between['right']['most_cm']:.0f} cm | {between['left']['most_cm']:.0f} cm |",
            f"| Startings that end at the closest placing, of {TRIED} | {RIGHT['starts']['agree']} | {LEFT['starts']['agree']} |",
        ]
        for label, key in (
            ("Six tenths of the points counted", "fewer_counted"),
            ("All of the points counted", "all_counted"),
            ("Other points spread over the ilium", "other_points"),
            ("The size left free", "size_free"),
        ):
            rows.append(f"| {label} | {RIGHT['moved_when'][key]['centre_moves_cm']:.1f} cm | {LEFT['moved_when'][key]['centre_moves_cm']:.1f} cm |")
        for one in rows:
            self.said(one)
        self.assertEqual(sum(1 for line in PAGE.splitlines() if line.startswith("| ") and not line.startswith(("| ---", "| |", "| Changed"))), len(rows))

    def test_each_work_is_named_by_its_authors_and_year_and_linked_by_its_own_number(self) -> None:
        for name, number in WORKS.items():
            self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", PAGE, name)
        self.assertEqual(sorted(set(re.findall(r"https://doi\.org/([^)\s]+)", PAGE))), sorted(WORKS.values()))
        for name, number in (("Hutchinson", MAIN["source"]["leg"]["doi"]), ("van Bijlert", MAIN["source"]["tail"]["doi"])):
            self.assertEqual(next(value for key, value in WORKS.items() if key.startswith(name)), number)
        self.said("None of the four was read for this study.")
        self.said("how the model's authors placed its hip joint centres was not read either")

    def test_the_page_says_whose_bones_these_are_and_on_what_terms(self) -> None:
        self.said("the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.")
        self.said("the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and its figshare record.")
        self.said("- **Two animals.** The legs are of MOR 555 and the hip and tail of RGM.792000, with elements of BHI 3033 that the mesh does not mark.")
        self.said("- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.")
        for specimen in ("MOR 555", "RGM.792000", "BHI 3033"):
            self.assertIn(specimen, FIRST["sources"]["leg"]["what"] + FIRST["sources"]["tail"]["what"] + FIRST["sources"]["tail"]["other_specimen"])
        licence = MAIN["source"]["leg"]["licence"]
        self.assertEqual((licence["datacite"], licence["figshare"], licence["readme"]), ("CC-BY-4.0", "none stated", "none stated"))
        self.assertEqual((MAIN["source"]["tail"]["licence"]["datacite"], MAIN["source"]["tail"]["licence"]["figshare"]), ("CC-BY-4.0", "CC BY 4.0"))

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for sentence in (
            "These are the bones of two animals. A hip joint centre of one, carried to the hip of the other, is a place on that hip and not its joint.",
            "That is the lean of the model's ilia and no way a leg was held.",
            "The legs hang as the model has them with every coordinate at zero, which is no stance.",
            "These are no measures of the bones.",
            "- **Nothing checks a centre against a socket.**",
            "- **Close is not the same.**",
            "- **Found by a rule, and nobody who knows these bones has looked.**",
            "- **Not reviewed by a specialist.**",
            "The scan holds no pubis and no ischium, and the model's are left out.",
        ):
            self.said(sentence)

    def test_the_pictures_the_page_shows_are_saved_beside_it_and_the_film_stays_out(self) -> None:
        shown = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["laid.webp", "joined.webp"])
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), ["README.md", "join.json", "joined.webp", "laid.webp"])
        self.said("A film of the joined bones turning once around is drawn under `build/` and is not in the repository.")
        self.assertIn("The film stays under `build/`, outside the repository.", next(line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v10/README.md" in line))

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target in re.findall(r"\]\(([^)]+)\)", PAGE):
            if not target.startswith("https://"):
                self.assertTrue((FOLDER / target).exists(), target)

    def test_the_commands_the_page_gives_are_recipes(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn("\nbones-hip-join *FLAGS:\n    {{ PYTHON }} -I tools/bones_hip_join.py {{ FLAGS }}\n", recipes)
        self.assertIn("\nbones-hip-join-view *FLAGS:\n    {{ HEADLESS }} tools/bones_hip_join_view.py -- {{ FLAGS }}\n", recipes)
        commands = re.findall(r"```bash\n(.+?)\n```", PAGE, flags=re.DOTALL)
        self.assertEqual(commands, ["just bones-hip-join --build build/bones/v10", "just bones-hip-join-view --publish docs/bones/v10 --film"])
        for name in re.findall(r"`just ([a-z-]+)", PAGE):
            self.assertRegex(recipes, rf"(?m)^{name}[ :]")
        self.said("`just bones-hip-join --verify` writes nothing and fails unless the table is the saved one.")
        self.said(f'`just bones "path/to/{MAIN["source"]["leg"]["file"]}" path/to/{MAIN["source"]["tail"]["file"]} --build build/bones/v1`')

    def test_the_tools_are_checked_and_covered_and_the_picture_tool_uses_the_tools_names(self) -> None:
        checked = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones/fit.py", "tools/bones_hip_join.py"):
            self.assertIn(name, checked)
        notes = (ROOT / "REUSE.toml").read_text(encoding="utf-8")
        self.assertIn('path = ["docs/bones/v10/*.json", "docs/bones/v10/*.webp"]', notes)
        drawn = (ROOT / "tools" / "bones_hip_join_view.py").read_text(encoding="utf-8")
        self.assertIn(f'MAIN = "{tool.MAIN}"', drawn)
        self.assertIn(f'HIP = "{tool.HIP}"', drawn)
        self.assertIn('CENTRES = {"right": "' + tool.SIDES["right"].centre + '", "left": "' + tool.SIDES["left"].centre + '"}', drawn)

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        apart, along = BOTH["hip_centres_apart"], BOTH["sides_differ"]["along_cm"]
        medians = f"{RIGHT['left_between']['median_cm']:.2f} cm and {LEFT['left_between']['median_cm']:.2f} cm"
        second = RIGHT["endings"][1]
        readme = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v10/README.md" in line)
        for figure in (f"end {medians} from it at the median", f"land {apart['carried']:.3f} m apart where the model has them {apart['model']:.3f} m apart", f"disagree by {along:.1f} cm along the body", f"two placings {second['centre_from_closest_cm']:.1f} cm apart"):
            self.assertIn(figure, readme)
        roadmap = next(line for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v10/README.md" in line)
        for figure in (
            f"are {apart['model']:.3f} m apart",
            f"from {TRIED} startings a side",
            f"within {RIGHT['left_between']['median_cm']:.2f} cm of the scanned hip and nine in ten within {RIGHT['left_between']['nine_in_ten_cm']:.2f} cm",
            f"it is {LEFT['left_between']['median_cm']:.2f} cm and {LEFT['left_between']['nine_in_ten_cm']:.2f} cm",
            f"land {apart['carried']:.3f} m apart",
            f"lands {along:.1f} cm further forward",
            f"{RIGHT['starts']['agree']} startings end at the closest placing and {second['count']} at another {second['centre_from_closest_cm']:.1f} cm away",
            f"the feet would stand {BOTH['feet_apart']['carried_whole']:.2f} m apart",
        ):
            self.assertIn(figure, roadmap)


if __name__ == "__main__":
    unittest.main()
