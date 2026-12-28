"""The saved table of the published leg walked with its hips set apart, and what the page says of it.

No deposit is read and nothing is walked: the table is held to itself, to
the tables of the studies before it, and to the page that tells of it.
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

import bones_hip_walk as tool
import bones_step
from bones import hips, stand
from bones.table import differing

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v11"


def read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return found


MAIN = read("docs/bones/v11/walk.json")
DRAWN = read("docs/bones/v11/drawn.json")
FIRST = read("docs/bones/v1/bones.json")
STOOD = read("docs/bones/v3/stand.json")
WEIGHED = read("docs/bones/v4/balance.json")
WALKED = read("docs/bones/v5/step.json")
JOINED = read("docs/bones/v10/join.json")
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
HIPS, CASES, SERIES, TRACKWAY, RIDING = MAIN["hips"], MAIN["cases"], MAIN["track"]["series"], MAIN["trackway"], MAIN["riding"]
RIGHT, LEFT = "ground", "ground2"
FRAMES = WALKED["film"]["frames"]
# Every walk the table tells of: the four models' own, and each wide model set to each track.
WALKS = {**{name: case["film"] | {"reader": case["reader"]} for name, case in CASES.items()}, **{f"{name}.{at}": one for name, told in SERIES.items() for at, one in enumerate(told["walks"])}}
# The works the page names, each as the page names it, and the number it is linked by.
WORKS = {
    "McCrea, Buckley, Farlow, Lockley, Currie, Matthews and Pemberton (2014)": "10.1371/journal.pone.0103613",
    "Hutchinson, Delp, Anderson and Blemker (2017)": "10.6084/m9.figshare.4982492.v1",
    "van Bijlert, van Soest and Schulp (2021)": "10.6084/m9.figshare.14387081.v1",
}
CORRECTION = "10.1371/journal.pone.0117606"
# How each of the four models is named in the page's first table.
NAMED = {
    "file": "As published",
    "wide": "Hips at the scanned width",
    "file_midline": "As published, mass centre on the midline",
    "wide_midline": "Hips at the scanned width, mass centre on the midline",
}


def signed(value: float, places: int = 3) -> str:
    """A number as the page writes it, with a true minus sign."""
    return f"{value:.{places}f}".replace("-", "−")


def feet(case: dict[str, Any]) -> float:
    """How far apart a model's two feet's lines are."""
    return abs(case["feet"]["lines_z"][RIGHT] - case["feet"]["lines_z"][LEFT])


def knee(told: dict[str, Any], side: str = "") -> tuple[float, float]:
    """The least and the most a knee is bent in through a walk, in degrees."""
    most, least = told["joints"][f"knee_varus{side}"]["used"]
    return abs(least), abs(most)


class TableTest(unittest.TestCase):
    def test_it_is_made_from_the_studies_before_it_and_says_how(self) -> None:
        self.assertEqual((MAIN["version"], MAIN["about"]), ("bones-v11", tool.ABOUT))
        self.assertEqual(sorted(MAIN["source"]["leg"]), ["bytes", "doi", "file", "licence", "paper", "sha256", "what"])
        for key, value in MAIN["source"]["leg"].items():
            self.assertEqual(value, FIRST["sources"]["leg"][key], key)
        self.assertEqual(MAIN["source"]["tail"], JOINED["source"]["tail"])
        self.assertEqual(MAIN["source"]["tables"], {"stood": STOOD["version"], "walked": WALKED["version"], "joined": JOINED["version"]})
        for table in (STOOD, WALKED):
            self.assertEqual(table["source"]["sha256"], MAIN["source"]["leg"]["sha256"])
        self.assertEqual(JOINED["source"]["leg"]["sha256"], MAIN["source"]["leg"]["sha256"])
        self.assertEqual((MAIN["solver"], MAIN["height"]), (WALKED["solver"], WALKED["height"]))
        self.assertEqual(list(MAIN), ["about", "version", "source", "solver", "height", "hips", "cases", "control", "track", "trackway", "riding", "film"])

    def test_the_hips_are_the_files_and_the_joining_studys(self) -> None:
        between = JOINED["both"]["hip_centres_apart"]
        self.assertEqual((HIPS["joints"], HIPS["hang_from"]), (list(tool.HIPS), "pelvis"))
        self.assertAlmostEqual(HIPS["file_m"], between["model"], places=9)
        self.assertEqual(HIPS["scanned_m"], between["carried"])
        self.assertAlmostEqual(HIPS["each_out_m"], (HIPS["scanned_m"] - HIPS["file_m"]) / 2, places=6)
        pelvis = WEIGHED["weight"]["segments"]["pelvis"]
        self.assertEqual((HIPS["mass_kg"], HIPS["mass_centre"]["file"]), (pelvis["mass_kg"], pelvis["centre"][2]))
        self.assertEqual(HIPS["mass_centre"]["midline"], HIPS["midway"])
        # The right hip is to the right of the place midway and the left one as far to its left.
        centres = [JOINED[side]["centre"]["model"][2] for side in ("right", "left")]
        self.assertAlmostEqual(centres[0] - centres[1], HIPS["file_m"], places=9)

    def test_the_four_models_are_every_pairing_and_each_is_the_walking_study_whole(self) -> None:
        self.assertEqual(list(CASES), [case.name for case in tool.CASES])
        self.assertEqual(list(CASES), list(NAMED))
        for case in tool.CASES:
            told = CASES[case.name]
            with self.subTest(case=case.name):
                self.assertEqual(list(told), ["hips_m", "mass_centre", "carried_m", *tool.KEPT])
                self.assertEqual(told["hips_m"], HIPS["scanned_m"] if case.wide else HIPS["file_m"])
                self.assertEqual(told["mass_centre"], "midline" if case.midline else "file")
                self.assertAlmostEqual(told["carried_m"], told["film"]["pelvis_right_m"][1] - told["film"]["pelvis_right_m"][0], places=6)
                self.assertEqual(told["weight"]["total_kg"], WEIGHED["weight"]["total_kg"])
                # Each foot's line is as far inside its hip as the file sets it.
                self.assertAlmostEqual(told["hips_m"] - feet(told), HIPS["file_m"] - feet(CASES["file"]), places=6)
                self.assertEqual((told["film"]["frames"], told["film"]["chosen"]), (FRAMES, FRAMES))
                self.assertEqual((told["film"]["both_down"], told["film"]["one_down"]), (WALKED["film"]["both_down"], WALKED["film"]["one_down"]))
                self.assertEqual(told["walk"]["step_m"], WALKED["walk"]["step_m"])
                self.assertEqual({drop: one["step_m"] for drop, one in told["longest"].items()}, {drop: one["step_m"] for drop, one in WALKED["longest"].items()})

    def test_the_model_untouched_is_the_walking_studys_own_walk(self) -> None:
        self.assertEqual(MAIN["control"], {"case": "file", "keys": list(tool.KEPT), "within": tool.AGREES, "differs": None})
        own = {key: CASES["file"][key] for key in tool.KEPT}
        self.assertIsNone(differing(tool.quiet(own), tool.quiet({key: WALKED[key] for key in tool.KEPT}), within=tool.AGREES))
        self.assertEqual(tool.AGREES, bones_step.AGREES)
        # And the comparison is not an empty one: the wide model's table is not that study's.
        self.assertIsNotNone(differing(tool.quiet({key: CASES["wide"][key] for key in tool.KEPT}), tool.quiet({key: WALKED[key] for key in tool.KEPT}), within=tool.AGREES))

    def test_the_weight_at_rest_moves_with_the_hips_and_with_the_mass_centre(self) -> None:
        rest = {name: case["weight"]["at_rest"] for name, case in CASES.items()}
        self.assertEqual(rest["file"], WEIGHED["at_rest"]["weight"])
        share = HIPS["mass_kg"] / CASES["file"]["weight"]["total_kg"]
        moved = HIPS["mass_centre"]["midline"] - HIPS["mass_centre"]["file"]
        for hip in ("file", "wide"):
            # Forward and up nothing changes, and across the weight goes by the pelvis's share of how far its mass centre was moved.
            np.testing.assert_allclose(rest[f"{hip}_midline"][:2], rest[hip][:2], atol=1e-6)
            self.assertAlmostEqual(rest[f"{hip}_midline"][2] - rest[hip][2], share * moved, places=6)
        # The right foot is the one the model is read from, so setting the hips apart moves everything but the right leg to the left.
        self.assertAlmostEqual(rest["wide"][2] - rest["file"][2], -HIPS["each_out_m"], delta=1e-3)

    def test_both_wide_models_are_set_to_every_track(self) -> None:
        self.assertEqual(list(SERIES), list(tool.SERIES))
        self.assertEqual(MAIN["track"]["step_m"], WALKED["walk"]["step_m"])
        for name, told in SERIES.items():
            rests = feet(CASES[name])
            with self.subTest(series=name):
                self.assertIsNone(told["first_differs"])
                np.testing.assert_allclose([one["track_m"] for one in told["walks"]], [rests, *tool.TRACKS], atol=1e-6)
                for one in told["walks"]:
                    self.assertAlmostEqual(one["set_in_m"], (rests - one["track_m"]) / 2, places=6)
                    self.assertEqual((one["asked"], one["found"], one["gave_out"], one["frames"], one["chosen"]), (FRAMES, FRAMES, None, FRAMES, FRAMES))
                    np.testing.assert_allclose(one["hips_held_m"], (HIPS["scanned_m"], HIPS["scanned_m"]), atol=1e-6)
                    self.assertAlmostEqual(one["carried_m"], one["pelvis_right_m"][1] - one["pelvis_right_m"][0], places=6)
                    self.assertEqual(set(one["joints"]), set(CASES[name]["joints"]))
                first = told["walks"][0]
                own = {key: item for key, item in CASES[name]["film"].items() if key != "fps"}
                self.assertIsNone(differing(tool.quiet({key: first[key] for key in own}), tool.quiet(own), within=tool.AGREES))
                self.assertEqual(tool.quiet(first["joints"]), tool.quiet(CASES[name]["joints"]))
                carried = [one["carried_m"] for one in told["walks"]]
                self.assertEqual(carried, sorted(carried, reverse=True))
                self.assertLess(carried[-1], 0.01)

    def test_every_walk_keeps_its_weight_over_its_feet_and_is_where_it_was_asked_for(self) -> None:
        self.assertEqual(len(WALKS), len(CASES) + len(SERIES) * (1 + len(tool.TRACKS)))
        for name, told in WALKS.items():
            with self.subTest(walk=name):
                self.assertIsNone(tool.unsound(name, told, told["reader"]))
                self.assertEqual(told["reader"]["poses"], FRAMES)

    def test_a_leg_reaches_in_at_the_knee_and_not_at_the_hip(self) -> None:
        joints = CASES["file"]["joints"]
        for side in ("", "_L"):
            self.assertEqual(joints[f"hip_abduction{side}"]["range"], [0.0, 45.0])
            self.assertEqual(joints[f"knee_varus{side}"]["range"], [-30.0, 0.0])
        for name, told in SERIES.items():
            last = told["walks"][-1]
            with self.subTest(series=name):
                for side in ("", "_L"):
                    turned = last["joints"][f"hip_abduction{side}"]
                    self.assertEqual((turned["used"], turned["at_an_end"]), ([0.0, 0.0], FRAMES))
                    self.assertGreater(knee(last, side)[0], 0.5)
                # Set further in, a hip is at its inward end for more of the walk.
                for side in ("", "_L"):
                    ends = [one["joints"][f"hip_abduction{side}"]["at_an_end"] for one in told["walks"]]
                    self.assertEqual(ends, sorted(ends))

    def test_the_trackway_is_the_tools_arithmetic_on_what_was_read(self) -> None:
        self.assertEqual(TRACKWAY["read"], tool.TRACKWAY)
        here = {name: feet(CASES[name]) for name in ("file", "wide")}
        self.assertIsNone(differing(TRACKWAY, tool.paced(tool.TRACKWAY, MAIN["height"]["hip_height_m"], here), within=1e-6))
        self.assertEqual(TRACKWAY["read"]["doi"], WORKS[TRACKWAY["read"]["work"]])
        nearer, further = TRACKWAY["lines_apart_if_stride_rounded_m"]
        self.assertLess(nearer, TRACKWAY["lines_apart_m"])
        self.assertLess(TRACKWAY["lines_apart_m"], further)

    def test_the_scanned_bones_ride_where_the_joining_study_carried_the_hips(self) -> None:
        turn = hips.turning(np.array(RIDING["turn"]))
        self.assertEqual(RIDING["turn"], JOINED["both"]["turned_alike"]["turn"])
        carried = {side: np.array(JOINED[side]["centre"]["carried"]) for side in ("right", "left")}
        np.testing.assert_allclose(RIDING["scan_point"], (carried["right"] + carried["left"]) / 2, atol=1e-6)
        np.testing.assert_allclose(RIDING["pelvis_point"], (0.0, 0.0, HIPS["midway"]), atol=1e-9)
        np.testing.assert_allclose(RIDING["scan_to_pelvis"], hips.riding(turn, np.array(RIDING["scan_point"]), np.array(RIDING["pelvis_point"])), atol=1e-6)
        apart = RIDING["carried_apart_m"]
        np.testing.assert_allclose((apart["along"], apart["up"], apart["across"]), np.abs(turn.T @ (carried["right"] - carried["left"])), atol=1e-6)
        self.assertAlmostEqual(apart["whole"], HIPS["scanned_m"], places=4)
        self.assertAlmostEqual(float(np.linalg.norm([apart["along"], apart["up"], apart["across"]])), apart["whole"], places=6)
        # Set straight across, each joint is as far from its carried centre as the other: half of what the two centres differ by along and up.
        off = RIDING["joint_from_carried_cm"]
        self.assertAlmostEqual(off["right"], off["left"], places=4)
        self.assertAlmostEqual(off["right"], 100 * float(np.linalg.norm([apart["along"], apart["up"], apart["across"] - HIPS["scanned_m"]])) / 2, places=3)

    def test_the_walks_drawn_are_walks_the_table_tells_of(self) -> None:
        names = ["file", *(f"{name}.{at}" for name, told in SERIES.items() for at, _ in enumerate(told["walks"]))]
        self.assertEqual(MAIN["film"], {"fps": WALKED["film"]["fps"], "walks": names, "segments": 13, "bones": 16})
        last = len(tool.TRACKS)
        self.assertEqual(DRAWN["walks"], ["file", "wide.0", "wide_midline.0", f"wide_midline.{last}"])
        self.assertEqual((DRAWN["from_the_side"], DRAWN["version"], DRAWN["frames"]), (f"wide_midline.{last}", MAIN["version"], FRAMES))
        for name in DRAWN["walks"]:
            self.assertIn(name, names)
        # The pictures show the left foot midway through its first swing, the weight over the right foot.
        moves = CASES["file"]["walk"]["moves"]
        self.assertEqual(DRAWN["pictures_show_frame"], 1 + moves[0]["frames"] + moves[1]["frames"] // 2)
        self.assertEqual((moves[1]["lifts"], moves[1]["over"][RIGHT]), (LEFT, 1.0))
        opened = DRAWN["reopened"]
        self.assertLess(opened["worst_m"], opened["stops_above_m"])
        self.assertEqual(opened["at_frames"], sorted({1, DRAWN["pictures_show_frame"], 1 + FRAMES // 2, FRAMES}))
        self.assertTrue(DRAWN["blender"].startswith("5.2.3"))


class PageTest(unittest.TestCase):
    def said(self, sentence: str, times: int = 1) -> None:
        self.assertEqual(PAGE.count(sentence), times, sentence)

    def setUp(self) -> None:
        self.file, self.wide, self.scanned = CASES["file"], CASES["wide"], HIPS["scanned_m"]
        self.midline = SERIES["wide_midline"]["walks"]
        self.step = WALKED["walk"]["step_m"]

    def test_the_title_states_the_tables_figures(self) -> None:
        self.assertEqual(
            PAGE.splitlines()[0],
            f"# Bones V11 · With its hips {self.scanned:.3f} m apart, as the scanned hip puts them, the published leg takes the same steps with its weight over its feet,"
            f" and its pelvis is carried {self.wide['carried_m']:.3f} m from side to side where it was carried {self.file['carried_m']:.3f} m;"
            f" with both feet set on one line it is carried {self.midline[-1]['carried_m']:.3f} m",
        )

    def test_the_page_is_dated_and_says_what_it_is(self) -> None:
        self.assertEqual(PAGE.splitlines()[2], "28 December 2026 · Two published deposits, of two animals · Poses found by a rule, nothing measured from an animal, nothing published · Specialist review pending")
        self.said(f"- NumPy and SciPy {MAIN['solver']['scipy']}, Blender {DRAWN['blender'].split()[0]} LTS for the pictures, and ffmpeg for the film.")

    def test_the_question_and_the_result_state_the_tables_figures(self) -> None:
        self.said(f"with the hips {HIPS['file_m']:.3f} m apart. [Bones V10](../v10/README.md) laid the model's hip bones on the scanned hip and found its two hip joint centres {self.scanned:.3f} m apart there.")
        self.said(f"Each hip joint was moved {100 * HIPS['each_out_m']:.1f} cm out from the place midway between the two, and nothing else of the joint file was changed.")
        longest = [one["step_m"] for one in self.wide["longest"].values()]
        self.assertEqual(len(longest), 4)
        self.said(
            f"finds a walk of the same {FRAMES} frames in steps of {self.step:.2f} m, and the same longest step at each of its four heights:"
            f" {longest[0]:.2f} m, {longest[1]:.2f} m, {longest[2]:.2f} m and {longest[3]:.2f} m."
        )
        self.said(
            f"The feet's lines are {feet(self.wide):.3f} m apart where they were {feet(self.file):.3f} m apart,"
            f" and the pelvis is carried {self.wide['carried_m']:.3f} m from side to side where it was carried {self.file['carried_m']:.3f} m."
        )
        tracks = " m, ".join(f"{one['track_m']:.2f}" for one in self.midline[1:-1])
        carried = " m, ".join(f"{one['carried_m']:.3f}" for one in self.midline[1:-1])
        self.said(
            f"until the feet's lines are {tracks} m and {self.midline[-1]['track_m']:.2f} m apart, a walk was found at every one, all {FRAMES} frames of it,"
            f" and the pelvis is carried {carried} m and {self.midline[-1]['carried_m']:.3f} m."
        )
        bent = [*knee(self.midline[-1]), *knee(self.midline[-1], "_L")]
        self.said(
            f"With both feet on one line each knee is bent in by between {min(bent):.1f}° and {max(bent):.1f}° through the whole walk,"
            f" and both hips are at the inward end of their range in all {FRAMES} frames."
        )

    def test_the_trackway_is_told_as_the_table_has_it(self) -> None:
        read, apart = TRACKWAY["read"], TRACKWAY["lines_apart_m"]
        low, high = TRACKWAY["lines_apart_if_stride_rounded_m"]
        share, straight, here = TRACKWAY["of_hip_height"], TRACKWAY["of_hip_height_straight"], TRACKWAY["here"]["of_hip_height"]
        paces = f"{read['pace_cm'][0]:.0f} cm and {read['pace_cm'][1]:.0f} cm"
        self.said(
            f"Two paces of {paces} and a stride of {read['stride_cm']:.0f} cm put the middle footprint {100 * apart:.0f} cm from the line through the other two,"
            f" or anywhere from {100 * low:.0f} cm to {100 * high:.0f} cm if the stride is no better known than the centimetre it is given to."
        )
        self.said(
            f"That is {share:.3f} of the hip height the paper estimates for the trackmaker with its knee and ankle bent, and {straight:.3f} of the one it estimates"
            f" with the leg straight. The model's feet are {here['file']:.3f} of its own hip height apart"
            f" as the file sets them, and {here['wide']:.3f} with the hips at the scanned width and the feet left under them."
        )
        # About twice by the one hip height and two and a half times by the other, and the same walk nearest the trackway by either.
        self.assertAlmostEqual(here["wide"] / share, 2.0, delta=0.1)
        self.assertAlmostEqual(here["wide"] / straight, 2.5, delta=0.1)
        height = TRACKWAY["here"]["hip_height_m"]
        nearest = min(self.midline, key=lambda one: abs(one["track_m"] / height - share))
        for by in (share, straight):
            self.assertGreater(min(abs(one["track_m"] / height - by) for one in self.midline if one is not nearest), 2 * abs(nearest["track_m"] / height - by))
        self.said(
            f"feet {feet(self.wide):.3f} m apart are about twice as far apart as the trackmaker's by the first of those hip heights and about two and a half times by the second,"
            f" and of the walks here the one with the feet {nearest['track_m']:.2f} m apart is the nearest to it by either."
        )
        self.said(
            f"The paper's first table gives the two paces between them as {paces} and the stride from the first to the third as {read['stride_cm']:.0f} cm,"
            f" and the mean width of a footprint as {read['footprint_wide_cm']:.1f} cm. Its text gives the trackmaker two hip heights: {read['hip_height_straight_m']:.2f} m with the leg straight,"
            f" found from the length of a footprint, and {read['hip_height_m']:.2f} m with the knee and ankle bent."
        )
        self.said(f"which is how far the middle footprint lies from the line through the other two: {100 * apart:.1f} cm.")
        self.said(f"Half a centimetre longer it gives {100 * low:.1f} cm, and half a centimetre shorter {100 * high:.1f} cm.")
        printed = read["pace_angulation_printed_deg"]
        self.said(f"comes to {TRACKWAY['angulation_deg']:.1f}° by the same three lengths. The table prints {printed:.0f}° for it.")
        self.assertGreater(read["footprint_wide_cm"] / 2, 100 * apart / 2)
        self.said(f"footprints {read['footprint_wide_cm']:.1f} cm wide on lines {100 * apart:.0f} cm apart do overlap its middle. So the lengths are taken here and the {printed:.0f}° is not.")
        self.said(
            f"As a share of hip height the trackway's lines are {share:.3f} apart by the bent-leg estimate and {straight:.3f} by the straight-leg one."
            f" The model stands {height:.3f} m at the hip at the height it is walked at, with its knees bent, so the bent-leg estimate is the one held against it here, which is this study's choice."
            f" The model's feet's lines are {here['file']:.3f} of its hip height apart as the file sets them and {here['wide']:.3f} with the hips at the scanned width and the feet under them."
        )
        self.assertEqual(height, MAIN["height"]["hip_height_m"])
        self.assertLess(read["hip_height_m"], height)
        self.assertLess(read["hip_height_m"], read["hip_height_straight_m"])
        self.assertAlmostEqual(straight, TRACKWAY["lines_apart_m"] / read["hip_height_straight_m"], places=6)
        # The model is walked lower than the file rests it, which is with its knees bent.
        self.assertGreater(MAIN["height"]["drop_m"], 0.2)
        self.said(f"{read['work']} describe trackways they attribute to tyrannosaurids.")
        self.said("The paper's diagnosis says the footprints are in line, with that angle near 180°, and that they overlap the middle of the trackway.")
        self.said("The correction published for the paper in 2015 concerns one reference and not the table.")
        self.said(
            f"- **The trackway is another animal's.** A tyrannosaurid with an estimated hip height of {read['hip_height_m']:.2f} m with its leg bent"
            f" and {read['hip_height_straight_m']:.2f} m with it straight, where the model's is {height:.3f} m as it walks here."
        )
        self.said(f"The trackway's footprints are {read['footprint_wide_cm']:.1f} cm wide.")

    def test_how_the_hips_were_set_apart_is_told_as_the_table_has_it(self) -> None:
        apart = RIDING["carried_apart_m"]
        self.said(f"those two places are {HIPS['file_m']:.3f} m apart across the animal.")
        self.said(f"{self.scanned:.3f} m is how far apart [Bones V10](../v10/README.md) found the two centres, whole.")
        self.said(f"here {100 * HIPS['each_out_m']:.1f} cm, so that they are {self.scanned:.3f} m apart.")
        self.said(f"turned to the model's directions, {apart['across']:.3f} m of the {apart['whole']:.3f} m is across the animal, {apart['along']:.3f} m along it and {apart['up']:.3f} m up.")
        self.said(f"so each lies {RIDING['joint_from_carried_cm']['right']:.1f} cm from where its ilium carried its centre.")
        inside = 100 * (HIPS["file_m"] - feet(self.file)) / 2
        self.said(f"The file rests each foot's line {inside:.1f} cm inside its hip, so with the hips {self.scanned:.3f} m apart the feet's lines are {feet(self.wide):.3f} m apart.")
        self.said(f"by the turn [Bones V10](../v10/README.md) turned both legs alike by, {JOINED['both']['turned_alike']['turned']:.1f}°,")
        self.assertAlmostEqual(float(np.linalg.norm(RIDING["turn"])), JOINED["both"]["turned_alike"]["turned"], places=2)
        self.said(f"and the two centres differ by {JOINED['both']['sides_differ']['along_cm']:.1f} cm along the body as that page measures it.")

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        rows = []
        for name, label in NAMED.items():
            case = CASES[name]
            low, high = case["film"]["pelvis_right_m"]
            rows.append(f"| {label} | {case['hips_m']:.3f} | {feet(case):.3f} | {signed(low)} and {signed(high)} | {case['carried_m']:.3f} | {knee(case)[1]:.1f}° | {knee(case, '_L')[1]:.1f}° |")
        for one in self.midline:
            right, left = knee(one), knee(one, "_L")
            ends = [one["joints"][f"hip_abduction{side}"]["at_an_end"] for side in ("", "_L")]
            rows.append(
                f"| {one['track_m']:.3f} | {100 * one['set_in_m']:.1f} | {one['carried_m']:.3f} | {right[0]:.1f}° and {right[1]:.1f}° | {left[0]:.1f}° and {left[1]:.1f}° | {ends[0]} | {ends[1]} |"
            )
        for one in SERIES["wide"]["walks"]:
            low, high = one["pelvis_right_m"]
            right = knee(one)
            rows.append(f"| {one['track_m']:.3f} | {one['carried_m']:.3f} | {signed(low)} and {signed(high)} | {right[0]:.1f}° and {right[1]:.1f}° | {knee(one, '_L')[1]:.1f}° |")
        for row in rows:
            self.said(row)
        self.assertEqual(len(rows), 14)
        self.assertEqual(sum(1 for line in PAGE.splitlines() if line.startswith("| ") and not line.startswith(("| ---", "| Model", "| Feet's lines"))), len(rows))

    def test_what_the_page_says_of_the_four_models_is_what_the_table_holds(self) -> None:
        film = self.file["film"]
        self.said(f"In all four the walk has {FRAMES} frames, {film['both_down']} with both feet down and {film['one_down']} with one, in steps of {self.step:.2f} m")
        self.said(f"and a little more: {self.wide['carried_m'] - self.file['carried_m']:.3f} m further, where the feet's lines are {feet(self.wide) - feet(self.file):.3f} m further apart.")
        left = HIPS["midway"] - HIPS["mass_centre"]["file"]
        self.said(f"{HIPS['mass_kg']:,.0f} kg of the model's {self.file['weight']['total_kg']:,.0f} kg, {left:.3f} m to the left of the place midway between the hips.")
        self.said(f"- **The mass centre on the midline is this study's change.** The file's own puts it {left:.3f} m to the left.")
        self.assertGreater(film["pelvis_right_m"][0], 0.0)
        self.said("That is why the published model's pelvis is never to the left of where it rests")
        self.said(f"bent in by up to {knee(self.wide)[1]:.1f}° where the left one is bent in by {knee(self.wide, '_L')[1]:.1f}°.")
        for name in ("file_midline", "wide_midline"):
            lines = CASES[name]["feet"]["lines_z"]
            off = CASES[name]["weight"]["at_rest"][2] - (lines[RIGHT] + lines[LEFT]) / 2
            self.said(f"the weight at rest still falls {100 * off:.1f} cm to the right of the place midway between the feet.")
        thighs = [WEIGHED["weight"]["segments"][name]["centre"][2] for name in ("femur", "femur_L")]
        self.assertEqual(thighs[0], thighs[1])
        self.said(f"{100 * thighs[0]:.1f} cm to the right in each thigh's own frame")
        for name in ("tibiotarsus", "meta"):
            both = [WEIGHED["weight"]["segments"][f"{name}{side}"]["centre"][2] for side in ("", "_L")]
            self.assertEqual(both[0], -both[1])
            self.assertNotEqual(both[0], 0.0)
        # Two thighs, each so far to one side, move the weight of the whole by their share of the mass.
        thigh_kg = WEIGHED["weight"]["segments"]["femur"]["mass_kg"]
        lines = CASES["file_midline"]["feet"]["lines_z"]
        self.assertAlmostEqual(CASES["file_midline"]["weight"]["at_rest"][2] - (lines[RIGHT] + lines[LEFT]) / 2, 2 * thigh_kg * thighs[0] / self.file["weight"]["total_kg"], places=4)

    def test_what_the_page_says_of_the_tracks_is_what_the_table_holds(self) -> None:
        self.said(f"the same step of {self.step:.2f} m, the same moves and the same {FRAMES} frames.")
        set_to = [one for told in SERIES.values() for one in told["walks"]]
        self.said(f"All {len(set_to)} walks were found, each through all {FRAMES} frames. In every one the two hip joints stay {self.scanned:.3f} m apart at every frame")
        more = [100 * (one["carried_m"] - one["track_m"]) for one in self.midline]
        self.said(f"by between {min(more):.1f} cm and {max(more):.1f} cm with the mass centre on the midline.")
        self.said(f"and {self.midline[-1]['carried_m']:.3f} m is all the pelvis moves across.")
        joints = self.file["joints"]
        self.said(f"The file lets each hip swing its leg out to the side by up to {joints['hip_abduction']['range'][1]:.0f}° and in not at all.")
        every = [*CASES.values(), *set_to]
        turned = max(abs(turn) for one in every for side in ("", "_L") for turn in one["joints"][f"hip_rotation{side}"]["used"])
        self.assertEqual(len(every), len(WALKS))
        self.said(f"The file also lets each thigh turn about its own length by up to {joints['hip_rotation']['range'][1]:.0f}° either way, and the most any walk here turns one by is {turned:.1f}°.")
        self.assertEqual(joints["hip_rotation"]["range"], [-30.0, 30.0])
        self.said("They are where this file's ranges and the walking study's way of choosing a pose send the lean, and a hip allowed to swing in could take it instead.")
        self.said(f"which the file lets bend in by up to {-joints['knee_varus']['range'][0]:.0f}°, and by a roll at the toe.")
        for one in set_to[1:]:
            self.assertGreater(max(abs(turn) for side in ("", "_L") for turn in one["joints"][f"toe_roll{side}"]["used"]), 1.0)
        lopsided = SERIES["wide"]["walks"][-1]
        low, high = lopsided["pelvis_right_m"]
        self.assertGreater(knee(lopsided)[0], 10.0)
        self.said(f"the pelvis stays between {low:.3f} m and {high:.3f} m to the right of where it rests and the right knee is bent in by more than 10° throughout.")
        bent = [*knee(self.midline[-1]), *knee(self.midline[-1], "_L")]
        self.said(f"Whether a knee of this animal could bend in by {min(bent):.0f}° to {max(bent):.0f}°, or a hip could swing in instead, is not known here.")
        self.assertEqual(self.midline[-1]["track_m"], 0.0)
        self.said(f"Feet's lines {self.midline[-1]['track_m']:.2f} m apart are two lines in one place, which no two feet can be.")

    def test_what_the_page_says_of_its_checks_is_what_the_tools_do(self) -> None:
        self.said(f"The tool holds {len(tool.KEPT)} parts of its table against that study's saved table, numbers to within one part in ten thousand, and writes nothing unless they agree.")
        self.assertEqual((tool.AGREES, len(tool.NOISE)), (1e-4, 4))
        self.said("four measures of how exactly a pose was reached, is left out of that.")
        self.said(f"The tool writes nothing if any frame of any of the {len(WALKS)} walks has its weight more than a hundredth of a millimetre from where it was told to fall")
        self.assertEqual((bones_step.ON, stand.HELD), (1e-5, 1e-6))
        self.assertLess(max(told["off_target_m"] for told in WALKS.values()), 1e-6)
        self.said("In all of them the most is under a micrometre.")
        self.assertLess(max(max(told["reader"]["worst_pelvis_m"], told["reader"]["worst_planted_m"]) for told in WALKS.values()), 1e-6)
        self.said("and both come out within a micrometre of where they were asked for.")
        self.said(f"The distance between the two hip joints was measured in every pose of every walk set to a track: {self.scanned:.3f} m, least and most.")
        opened = DRAWN["reopened"]
        frames = [str(frame) for frame in opened["at_frames"]]
        self.said(f"holds {opened['segments']} handles at frames {', '.join(frames[:-1])} and {frames[-1]} against those matrices before it draws anything.")
        self.assertLess(opened["worst_m"], 1e-6)
        self.assertEqual(opened["stops_above_m"], 1e-4)
        self.said("The most any is off is under a micrometre, and the tool stops above a tenth of a millimetre.")
        # Five walks are drawn in the film's scene, and eight of the model's segments have a bone to draw.
        self.assertEqual(opened["segments"], (len(DRAWN["walks"]) + 1) * 8)
        self.said(f"The first walks the {len(WALKS)} walks, four at a time, which took a little over three minutes here, and writes the table here and the poses under `build/`.")
        self.assertEqual(tool.JOBS, 4)

    def test_each_work_is_named_by_its_authors_and_year_and_linked_by_its_own_number(self) -> None:
        for name, number in WORKS.items():
            self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", PAGE, name)
        self.assertEqual(sorted(set(re.findall(r"https://doi\.org/([^)\s]+)", PAGE))), sorted([*WORKS.values(), CORRECTION]))
        for name, number in (("Hutchinson", MAIN["source"]["leg"]["doi"]), ("van Bijlert", MAIN["source"]["tail"]["doi"])):
            self.assertEqual(next(value for key, value in WORKS.items() if key.startswith(name)), number)
        self.said("It was read for this study in passages and not whole: its abstract, its diagnosis of the footprints, its account of Trackway A, its first table and its estimate of hip height.")
        self.said(f"- The correction to it, [doi:{CORRECTION}](https://doi.org/{CORRECTION}), was read whole.")
        self.said("No published way of giving a jointed model the hip width of another specimen was read, and none of setting a model's feet to a trackway. Both are this study's own rule.")
        self.said("- No other work on trackways was read.")
        credit = next(line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v11/README.md" in line)
        name, number = next(iter(WORKS.items()))
        self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", credit)
        for part in (
            "Seven figures are taken from the first table and the text of",
            "two paces, a stride, the pace angulation the table prints, the mean width of a footprint and two estimates of hip height.",
            "whose paper was read in passages",
            "is this project's arithmetic on them and no figure of the paper",
            "The film stays under `build/`, outside the repository.",
        ):
            self.assertIn(part, credit)

    def test_the_page_says_whose_bones_these_are_and_on_what_terms(self) -> None:
        self.said("the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.")
        self.said("the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and its figshare record.")
        self.said("- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.")
        self.said("- The trackway paper, for seven figures of its table and text. Its licence statement places it in the public domain. Nothing else of it is used.")
        self.assertEqual(sum(len(value) if isinstance(value, list) else 1 for key, value in tool.TRACKWAY.items() if key.endswith(("_cm", "_m", "_deg"))), 7)
        licence = MAIN["source"]["leg"]["licence"]
        self.assertEqual((licence["datacite"], licence["figshare"], licence["readme"]), ("CC-BY-4.0", "none stated", "none stated"))
        self.assertEqual((MAIN["source"]["tail"]["licence"]["datacite"], MAIN["source"]["tail"]["licence"]["figshare"]), ("CC-BY-4.0", "CC BY 4.0"))
        self.said("Nothing was downloaded or installed for this study. The paper and its correction were read on Europe PMC.")

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for sentence in (
            "Every frame is a pose the model would stay up in if it stopped there. None is how an animal walks.",
            "Nothing here says that the narrow walks are ones the bones allow: a foot here is a line with no width, a lifted foot is carried straight forward past the leg that stands, and nothing checks that one bone clears another.",
            "by this study's own arithmetic and not its authors'.",
            "So the knees in these tables are not a finding about a knee.",
            "Where the file's authors took those ranges from was not read.",
            "This is a change to what the file says, made to show what the file's choice does.",
            "This compares one animal with another.",
            "The trackmaker was not this animal, the paper's bent-leg estimate puts its hip lower than the model's is here, how wide its hips were is not known, and three footprints are one stride.",
            "How the two came to differ is not known here.",
            "Nothing here weighs the tail, moves it or lets it touch anything, and the mass the walk is judged by is the file's own.",
            "- **Statics only.**",
            "- **The hip width is a place on another animal's hip.**",
            "the legs are of MOR 555 and the hip of RGM.792000, with elements of BHI 3033 that the mesh does not mark, nothing checks a centre against a socket,",
            "- **Only the two joints were moved.**",
            "- **A foot is a line.**",
            "- **Nothing keeps a bone from passing through another.**",
            "- **One trackway paper, read in passages.**",
            "- **Not joined to the adult.** The adult's rig of 84 bones is untouched.",
            "- **Found by a rule, and nobody who knows these bones has looked.**",
            "- **Not reviewed by a specialist.**",
        ):
            self.said(sentence)

    def test_the_pictures_the_page_shows_are_saved_beside_it_and_the_film_stays_out(self) -> None:
        shown = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["walks.webp", "tracks.webp"])
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), ["README.md", "drawn.json", "tracks.webp", "walk.json", "walks.webp"])
        four = [CASES["file"], CASES["wide"], CASES["wide_midline"], self.midline[-1]]
        self.said(
            f"as published with the hips {HIPS['file_m']:.2f} m apart, with the hips {self.scanned:.2f} m apart, with the mass centre on the midline as well, and with both feet on one line as well."
            f" Over each a bar for how far the pelvis is carried: {', '.join(f'{one['carried_m']:.2f} m' for one in four[:-1])} and {four[-1]['carried_m']:.2f} m](walks.webp)"
        )
        tracks = [f"{one['track_m']:.2f} m" for one in self.midline]
        carried = [f"{one['carried_m']:.2f} m" for one in self.midline]
        self.said(
            f"the hips {self.scanned:.2f} m apart and the mass centre on the midline, with the feet's lines {', '.join(tracks[:-1])} and {tracks[-1]} apart."
            f" Over each a bar for how far the pelvis is carried, {', '.join(carried[:-1])} and {carried[-1]},"
        )
        self.said("A film of the four walks side by side, with the last of them from the side under the scanned hip and tail, is drawn under `build/` and is not in the repository.")
        self.said("The deposit holds no bone for the left foot's toes, only plain boxes, so the left toes are not drawn, as in the studies before.")

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target in re.findall(r"\]\(([^)]+)\)", PAGE):
            if not target.startswith(("https://", "#")):
                self.assertTrue((FOLDER / target).exists(), target)
        self.assertIn("\n## What was used\n", PAGE)

    def test_the_commands_the_page_gives_are_recipes(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn("\nbones-hip-walk LEG *FLAGS:\n    {{ PYTHON }} -I tools/bones_hip_walk.py --leg {{ quote(LEG) }} {{ FLAGS }}\n", recipes)
        self.assertIn("\nbones-hip-walk-view *FLAGS:\n    {{ HEADLESS }} tools/bones_hip_walk_view.py -- {{ FLAGS }}\n", recipes)
        commands = re.findall(r"```bash\n(.+?)\n```", PAGE, flags=re.DOTALL)
        self.assertEqual(commands, [f'just bones-hip-walk "path/to/{MAIN["source"]["leg"]["file"]}"', "just bones-hip-walk-view --publish docs/bones/v11 --film"])
        for name in re.findall(r"`just ([a-z-]+)", PAGE):
            self.assertRegex(recipes, rf"(?m)^{name}[ :]")
        self.said("With `--verify` after the archive's name it writes nothing and fails unless the table is the saved one.")
        self.said(f'`just bones "path/to/{MAIN["source"]["leg"]["file"]}" path/to/{MAIN["source"]["tail"]["file"]} --build build/bones/v1`')

    def test_the_tools_are_checked_and_covered_and_the_picture_tool_reads_what_the_tool_writes(self) -> None:
        checked = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones/hips.py", "tools/bones/trackway.py", "tools/bones_hip_walk.py"):
            self.assertIn(name, checked)
        notes = (ROOT / "REUSE.toml").read_text(encoding="utf-8")
        self.assertIn('path = ["docs/bones/v11/*.json", "docs/bones/v11/*.webp"]', notes)
        drawn = (ROOT / "tools" / "bones_hip_walk_view.py").read_text(encoding="utf-8")
        root = Path(tool.__file__).resolve().parents[1]
        self.assertIn('TABLE = ROOT / "docs" / "bones" / "v11" / "walk.json"', drawn)
        self.assertIn('POSES = ROOT / "build" / "bones" / "v11" / "film.npz"', drawn)
        self.assertEqual((tool.OUT, tool.FILM), (root / "docs" / "bones" / "v11" / "walk.json", root / "build" / "bones" / "v11" / "film.npz"))
        for name in ("file", "wide.0", "wide_midline.0", "wide_midline.{last}"):
            self.assertIn(f'("{name}", ', drawn)
        # The picture tool is given to Blender, which has no SciPy, so it may read no module that reads one.
        for line in drawn.splitlines():
            if line.startswith(("import ", "from ")):
                self.assertNotRegex(line, r"scipy|bones_hip_walk\b|bones_step|bones_balance|bones_stand|bones\.fit|bones\.stand")

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        bent = [*knee(self.midline[-1]), *knee(self.midline[-1], "_L")]
        knees = f"between {min(bent):.1f}° and {max(bent):.1f}°"
        carried = f"carried {self.wide['carried_m']:.3f} m from side to side where it was carried {self.file['carried_m']:.3f} m"
        apart, share, here = TRACKWAY["lines_apart_m"], TRACKWAY["of_hip_height"], TRACKWAY["here"]["of_hip_height"]
        readme = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v11/README.md" in line)
        for figure in (
            f"With its hips {self.scanned:.3f} m apart",
            f"the same steps of {self.step:.2f} m",
            carried,
            f"the pelvis is carried {self.midline[-1]['carried_m']:.3f} m",
            knees,
            f"has its feet's lines {100 * apart:.0f} cm apart",
        ):
            self.assertIn(figure, readme)
        roadmap = next(line for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v11/README.md" in line)
        set_to = [one for told in SERIES.values() for one in told["walks"]]
        tracks = " m, ".join(f"{one['track_m']:.2f}" for one in self.midline[1:-1])
        over = " m, ".join(f"{one['carried_m']:.3f}" for one in self.midline[1:-1])
        for figure in (
            f"with the hips {HIPS['file_m']:.3f} m apart",
            f"hip joint centres {self.scanned:.3f} m apart",
            f"moved {100 * HIPS['each_out_m']:.1f} cm out",
            f"{FRAMES} frames in steps of {self.step:.2f} m",
            f"The feet's lines are {feet(self.wide):.3f} m apart where they were {feet(self.file):.3f} m apart",
            carried,
            f"{HIPS['midway'] - HIPS['mass_centre']['file']:.3f} m to the left of the place midway between the hips",
            f"until the feet's lines are {tracks} m and {self.midline[-1]['track_m']:.2f} m apart, all {len(set_to)} walks set to a track are found",
            f"the pelvis is carried {over} m and {self.midline[-1]['carried_m']:.3f} m",
            f"by {knees} with both feet on one line",
            f"its feet's lines are {100 * apart:.0f} cm apart, {share:.3f} of the hip height the paper estimates with the leg bent and {TRACKWAY['of_hip_height_straight']:.3f} of the one it estimates with the leg straight",
            f"the model's are {here['file']:.3f} of its own as the file sets them and {here['wide']:.3f} with the hips at the scanned width",
        ):
            self.assertIn(figure, roadmap)


if __name__ == "__main__":
    unittest.main()
