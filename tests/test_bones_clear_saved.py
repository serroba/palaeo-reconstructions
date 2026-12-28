"""The saved table of whether the published legs' bones clear each other, and what the page says of it.

No deposit is read and nothing is measured: the table is held to itself, to
the tables of the studies before it, and to the page that tells of it.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_clear as tool
from bones import clear

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v12"


def read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return found


MAIN = read("docs/bones/v12/clear.json")
DRAWN = read("docs/bones/v12/drawn.json")
FIRST = read("docs/bones/v1/bones.json")
WALKED = read("docs/bones/v11/walk.json")
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
WALKS, REST, BONES = MAIN["walks"], MAIN["rest"], MAIN["bones"]
FRAMES = 319
PUBIS = "pubis3"
# The walks made with the hips at the scanned width, and the two of them with the feet under the hips.
WIDE = {name: one for name, one in WALKS.items() if name != "file"}
UNDER = {name: one for name, one in WIDE.items() if name.endswith(".0")}
# How each model is named in the page's tables, and the four walks the film shows.
NAMED = {"file": "As published", "wide": "Hips at the scanned width", "wide_midline": "Hips at the scanned width, mass centre on the midline"}
FILMED = ["file", "wide_midline.0", "wide_midline.2", "wide_midline.4"]
# The works the page names, each as the page names it, and the number it is linked by.
WORKS = {
    "Demuth, Rayfield and Hutchinson (2020)": "10.1038/s41598-020-70175-y",
    "Lowes, Jannel, Griffin, Prescott and Falkingham (2026)": "10.1111/joa.70179",
    "Manafzadeh and Padian (2018)": "10.1098/rspb.2018.0727",
    "Bishop, Clemente, Weems, Graham, Lamas, Hutchinson, Rubenson, Wilson, Hocknull, Barrett and Lloyd (2017)": "10.1098/rsif.2017.0276",
    "Hutchinson, Delp, Anderson and Blemker (2017)": "10.6084/m9.figshare.4982492.v1",
}


def signed(value: float, places: int = 3) -> str:
    """A number as the page writes it, with a true minus sign."""
    return f"{value:.{places}f}".replace("-", "−")


def lifted(one: dict[str, Any]) -> list[dict[str, Any]]:
    """The stretches of a walk with one foot off the ground."""
    return [stretch for stretch in one["stretches"] if stretch["down"] != "both"]


def standing(one: dict[str, Any]) -> float:
    """The least sideways gap while the model stands with its feet side by side, at the start and the end of a walk."""
    return float(min(one["stretches"][0]["least_beside_m"], one["stretches"][-1]["least_beside_m"]))


def passing(one: dict[str, Any]) -> float:
    """The least sideways gap while a lifted foot is carried a whole step past the leg that stands."""
    return float(min(stretch["least_beside_m"] for stretch in lifted(one)[1:-1]))


def through(one: dict[str, Any], pair: str) -> int:
    """In how many frames of a walk a leg part passes through a bone of the pelvis."""
    listed = one["pelvis"]["pairs"]
    return int(listed[pair]["through_frames"]) if pair in listed else 0


class TableTest(unittest.TestCase):
    def test_it_is_made_from_the_studies_before_it_and_says_how(self) -> None:
        self.assertEqual((MAIN["version"], MAIN["about"]), ("bones-v12", tool.ABOUT))
        self.assertEqual(list(MAIN), ["about", "version", "source", "measure", "bones", "pairs", "groups", "pelvis_pairs", "rest", "walks"])
        self.assertEqual(sorted(MAIN["source"]["leg"]), ["bytes", "doi", "file", "licence", "paper", "sha256", "what"])
        for key, value in MAIN["source"]["leg"].items():
            self.assertEqual(value, FIRST["sources"]["leg"][key], key)
        self.assertEqual(WALKED["source"]["leg"]["sha256"], MAIN["source"]["leg"]["sha256"])
        self.assertEqual(MAIN["source"]["tables"], {"found": FIRST["version"], "walked": WALKED["version"]})
        poses = MAIN["source"]["poses"]
        self.assertEqual((poses["from"], poses["walks"]), ("build/bones/v11/film.npz", len(WALKS)))
        self.assertRegex(poses["sha256_of_matrices"], r"^[0-9a-f]{64}$")
        self.assertEqual(MAIN["measure"], {"square_m": clear.CELL, "points_within_m": clear.FINE * clear.CELL, "sideways": "z", "floor_m": clear.FLOOR})
        self.assertEqual((clear.CELL, clear.FINE, clear.FLOOR), (0.02, 0.5, 1e-6))

    def test_the_walks_are_the_hip_walk_studys_eleven(self) -> None:
        self.assertEqual(list(WALKS), WALKED["film"]["walks"])
        self.assertEqual(len(WALKS), 11)
        for name, one in WALKS.items():
            with self.subTest(walk=name):
                said = tool.told_of(WALKED, name)
                self.assertEqual((one["hips_m"], one["mass_centre"]), (said["hips_m"], said["mass_centre"]))
                self.assertAlmostEqual(one["feet_lines_m"], said["feet_lines_m"], places=6)
                self.assertEqual(one["frames"], FRAMES)
                self.assertEqual(one["feet_down"], {"both": 155, "one": 164})
                self.assertEqual(list(one), ["hips_m", "mass_centre", "feet_lines_m", "frames", "feet_down", "clear_frames", "legs", "grazes", "by_floor_m", "stretches", "groups", "pairs", "pelvis"])
        self.assertEqual((WALKS["file"]["hips_m"], WALKS["file"]["mass_centre"]), (FIRST["leg"]["across"]["hips_apart"], "file"))
        self.assertEqual({one["hips_m"] for one in WIDE.values()}, {WALKED["hips"]["scanned_m"]})
        self.assertEqual([round(one["feet_lines_m"], 2) for name, one in WIDE.items() if name.startswith("wide_midline")], [0.34, 0.25, 0.16, 0.08, 0.0])

    def test_every_pair_of_a_right_part_and_a_left_is_measured_and_every_part_against_the_pelvis(self) -> None:
        self.assertEqual(MAIN["pairs"], [f"{right}/{left}" for right, left in tool.pairs()])
        self.assertEqual(len(MAIN["pairs"]), 16)
        self.assertEqual(sum(len(members) for members in MAIN["groups"].values()), 16)
        self.assertEqual({name: len(members) for name, members in MAIN["groups"].items()}, {"thighs": 1, "thigh_and_below": 6, "below_the_knee": 9})
        hips = [name for name, told in BONES.items() if told.get("of") == "pelvis"]
        self.assertEqual(hips, ["ilium_R3", "ilium_L3", PUBIS, "ischium_R3", "ischium_L3"])
        self.assertEqual(MAIN["pelvis_pairs"], [f"{part}/{bone}" for part, bone in tool.hung(hips)])
        self.assertEqual(len(MAIN["pelvis_pairs"]), 40)
        for one in (REST, *WALKS.values()):
            self.assertEqual(list(one["pairs"]), MAIN["pairs"])
            self.assertEqual(list(one["pelvis"]["bones"]), hips)
            self.assertLessEqual(set(one["pelvis"]["pairs"]), set(MAIN["pelvis_pairs"]))

    def test_the_bones_are_the_deposits_and_the_left_toe_is_a_mirror_image(self) -> None:
        self.assertEqual(list(BONES)[:8], [name for pair in zip(*tool.LEGS, strict=True) for name in pair])
        self.assertEqual(len(BONES), 13)
        for right, left in zip(*tool.LEGS, strict=True):
            mine, theirs = BONES[right], BONES[left]
            self.assertEqual((mine["corners"], mine["triangles"], mine["open_edges"]), (theirs["corners"], theirs["triangles"], theirs["open_edges"]))
            # The left leg's bones are the right one's mirrored, by the deposit or by this study, so each reaches as far the other way.
            self.assertAlmostEqual(mine["sideways_m"][0], -theirs["sideways_m"][1], places=5)
            self.assertAlmostEqual(mine["sideways_m"][1], -theirs["sideways_m"][0], places=5)
        self.assertEqual((BONES["pes_L"]["files"], BONES["pes_L"]["mirrored_from"]), ([], "pes"))
        self.assertEqual([name for name, told in BONES.items() if "mirrored_from" in told], ["pes_L"])
        self.assertEqual(BONES["tibiotarsus"]["files"], ["tibia4.asc", "fibula4.asc"])
        for told in BONES.values():
            self.assertAlmostEqual(told["sideways_m"][1] - told["sideways_m"][0], told["wide_m"], places=6)
            self.assertGreater(told["holds_m3"], 0.0)
        files = FIRST["leg"]["bone_files"]
        for told in BONES.values():
            for name in told["files"]:
                self.assertEqual(files[name]["kind"], "bone", name)

    def test_the_thigh_reaches_past_the_middle_as_far_as_the_first_study_found(self) -> None:
        across = FIRST["leg"]["across"]
        past = -BONES["femur"]["sideways_m"][0]
        self.assertAlmostEqual(past, across["right_femur_past_the_middle"], places=4)
        # At rest each pair overlaps by twice what one of the two reaches past the place midway between the hips, to within a square of the side view.
        for pair, part in (("femur/femur_L", "femur"), ("tibiotarsus/tibiotarsus_L", "tibiotarsus"), ("meta/meta_L", "meta"), ("pes/pes_L", "pes")):
            self.assertAlmostEqual(-REST["pairs"][pair]["least_beside_m"], -2 * BONES[part]["sideways_m"][0], delta=0.002)
        # With the hips set apart and the legs hung straight down, the thighs would be as far apart as the hips were moved less that overlap.
        straight = WALKED["hips"]["scanned_m"] - WALKED["hips"]["file_m"] - 2 * past
        self.assertAlmostEqual(straight, 0.079, places=3)
        for one in WIDE.values():
            self.assertGreater(one["groups"]["thighs"]["least_beside_m"], straight - 0.001)
            self.assertLess(one["groups"]["thighs"]["least_beside_m"], straight + 0.01)

    def test_each_walks_counts_agree_with_each_other(self) -> None:
        for name, one in (("rest", REST), *WALKS.items()):
            with self.subTest(walk=name):
                frames, legs, pelvis = one["frames"], one["legs"], one["pelvis"]
                self.assertEqual(legs["through_frames"] + legs["clear_frames"], frames)
                self.assertLessEqual(one["clear_frames"], min(legs["clear_frames"], frames - pelvis["through_frames"]))
                self.assertGreaterEqual(one["clear_frames"], frames - legs["through_frames"] - pelvis["through_frames"])
                cut = one["stretches"]
                self.assertEqual(cut[0]["from"], 1)
                self.assertEqual(cut[-1]["to"], frames)
                for before, after in itertools.pairwise(cut):
                    self.assertEqual(after["from"], before["to"] + 1)
                    self.assertNotEqual(after["down"], before["down"])
                self.assertEqual(sum(stretch["through_frames"] for stretch in cut), legs["through_frames"])
                self.assertEqual(sum(stretch["pelvis_through_frames"] for stretch in cut), pelvis["through_frames"])
                self.assertEqual(sum(stretch["to"] - stretch["from"] + 1 for stretch in cut if stretch["down"] == "both"), one["feet_down"]["both"])
                groups = one["groups"]
                self.assertLessEqual(max(group["through_frames"] for group in groups.values()), legs["through_frames"])
                self.assertGreaterEqual(sum(group["through_frames"] for group in groups.values()), legs["through_frames"])
                for group, members in MAIN["groups"].items():
                    told = groups[group]
                    self.assertEqual(told["pairs"], len(members))
                    self.assertGreaterEqual(told["through_frames"], max(one["pairs"][pair]["through_frames"] for pair in members))
                    # Wherever the bones of a group cross, they are also seen to overlap sideways.
                    self.assertGreaterEqual(told["overlap_frames"], told["through_frames"])
                    seen = [one["pairs"][pair]["least_beside_m"] for pair in members if one["pairs"][pair]["least_beside_m"] is not None]
                    self.assertEqual(told["least_beside_m"], min(seen) if seen else None)
                    if seen:
                        self.assertEqual(one["pairs"][told["least_beside_pair"]]["least_beside_m"], told["least_beside_m"])
                    self.assertEqual(told["least_apart_m"], min(one["pairs"][pair]["least_apart_m"] for pair in members))
                    self.assertEqual(told["through_frames"] == 0, told["longest_cut_m"] == 0.0)
                gaps = [stretch["least_beside_m"] for stretch in cut if stretch["least_beside_m"] is not None]
                self.assertEqual(min(gaps), min(group["least_beside_m"] for group in groups.values() if group["least_beside_m"] is not None))

    def test_no_count_of_frames_hangs_on_the_floor(self) -> None:
        floors = [f"{floor:g}" for floor in tool.FLOORS]
        self.assertEqual(floors, ["0", "1e-06", "1e-05", "0.0001", "0.001"])
        self.assertEqual(tool.FLOORS[1], clear.FLOOR)
        for name, one in (("rest", REST), *WALKS.items()):
            with self.subTest(walk=name):
                self.assertEqual(list(one["by_floor_m"]), floors)
                self.assertEqual(list(one["grazes"]), ["frames", "most_in_a_frame", "pairs_of_bones_only_grazing", "frames_only_grazing"])
                # With each of the five floors the frames are those counted with this study's.
                for told in one["by_floor_m"].values():
                    self.assertEqual(told, {"legs_through_frames": one["legs"]["through_frames"], "pelvis_through_frames": one["pelvis"]["through_frames"]})
                self.assertEqual((one["grazes"]["pairs_of_bones_only_grazing"], one["grazes"]["frames_only_grazing"]), (0, 0))
                self.assertLessEqual(one["grazes"]["frames"], one["frames"])
                self.assertEqual(one["grazes"]["frames"] == 0, one["grazes"]["most_in_a_frame"] == 0)
                # Two triangles only graze where two bones cross, so in no frame in which none does.
                self.assertLessEqual(one["grazes"]["frames"], one["frames"] - one["clear_frames"])
        self.assertEqual(REST["grazes"]["frames"], 1)

    def test_a_leg_passes_through_no_bone_of_the_pelvis_but_the_pubis(self) -> None:
        for name, one in (("rest", REST), *WALKS.items()):
            with self.subTest(walk=name):
                pelvis = one["pelvis"]
                self.assertEqual([bone for bone, told in pelvis["bones"].items() if told["through_frames"]], [PUBIS])
                self.assertEqual(pelvis["bones"][PUBIS]["through_frames"], pelvis["through_frames"])
                self.assertLessEqual({pair.split("/")[1] for pair in pelvis["pairs"]}, {PUBIS})
                self.assertLessEqual(set(pelvis["pairs"]), {f"{part}/{PUBIS}" for part in ("femur", "tibiotarsus", "femur_L", "tibiotarsus_L")})
                for pair, told in pelvis["pairs"].items():
                    self.assertGreater(told["through_frames"], 0, pair)
                    low, high = told["cut_below_hip_m"]
                    self.assertLess(low, high)
                for group, parts in (("thighs", ("femur", "femur_L")), ("below_the_knee", ("tibiotarsus", "tibiotarsus_L"))):
                    told = pelvis["groups"][group]
                    self.assertEqual(told["by_leg"], {"right": through(one, f"{parts[0]}/{PUBIS}"), "left": through(one, f"{parts[1]}/{PUBIS}")})
                    cut = [pelvis["pairs"][f"{part}/{PUBIS}"]["cut_below_hip_m"] for part in parts if f"{part}/{PUBIS}" in pelvis["pairs"]]
                    self.assertEqual(told["cut_below_hip_m"], [min(low for low, _ in cut), max(high for _, high in cut)] if cut else None)
                    self.assertGreaterEqual(told["through_frames"], max(told["by_leg"].values()))
                    self.assertLessEqual(told["through_frames"], pelvis["through_frames"])
                spared = pelvis["nearest_that_never_crosses"]
                self.assertNotIn(spared["pair"], pelvis["pairs"])
                self.assertGreater(spared["least_apart_m"], 0.0)
        # The published model's legs both pass through the pubis, and at the scanned width the left thigh never does.
        self.assertEqual(sorted(WALKS["file"]["pelvis"]["pairs"]), sorted(f"{part}/{PUBIS}" for part in ("femur", "tibiotarsus", "femur_L", "tibiotarsus_L")))
        for one in WIDE.values():
            self.assertEqual(through(one, f"femur_L/{PUBIS}"), 0)
            self.assertEqual(one["pelvis"]["nearest_that_never_crosses"]["pair"], f"femur_L/{PUBIS}")
            self.assertGreater(through(one, f"femur/{PUBIS}"), 150)

    def test_the_pose_the_file_sets_is_one_frame_with_its_legs_through_each_other(self) -> None:
        self.assertEqual((REST["frames"], REST["clear_frames"], REST["legs"]), (1, 0, {"through_frames": 1, "clear_frames": 0}))
        self.assertEqual(REST["feet_down"], {"both": 1, "one": 0})
        self.assertNotIn("hips_m", REST)
        crossing = [pair for pair, told in REST["pairs"].items() if told["through_frames"]]
        self.assertEqual(crossing, ["femur/femur_L", "tibiotarsus/tibiotarsus_L", "meta/meta_L", "pes/pes_L"])
        self.assertEqual(REST["groups"]["thigh_and_below"]["through_frames"], 0)
        self.assertEqual(REST["pelvis"]["through_frames"], 1)
        self.assertEqual(len(REST["pelvis"]["pairs"]), 4)

    def test_the_legs_clear_each_other_only_with_the_feet_under_hips_at_the_scanned_width(self) -> None:
        self.assertEqual([name for name, one in WALKS.items() if one["legs"]["through_frames"] == 0], list(UNDER))
        for one in UNDER.values():
            self.assertEqual(one["legs"], {"through_frames": 0, "clear_frames": FRAMES})
            self.assertGreater(min(group["least_beside_m"] for group in one["groups"].values()), 0.0)
            self.assertEqual(one["clear_frames"], FRAMES - one["pelvis"]["through_frames"])
        # Only the published model's thighs pass through each other, and the narrower the track the more the bones below the knee overlap.
        self.assertEqual([name for name, one in WALKS.items() if one["groups"]["thighs"]["through_frames"]], ["file"])
        self.assertEqual([name for name, one in WALKS.items() if one["groups"]["thigh_and_below"]["through_frames"]], ["file"])
        for model in ("wide", "wide_midline"):
            series = [one for name, one in WIDE.items() if name.split(".")[0] == model]
            self.assertEqual(len(series), 5)
            for wider, narrower in itertools.pairwise(series):
                self.assertGreater(wider["feet_lines_m"], narrower["feet_lines_m"])
                self.assertGreater(standing(wider), standing(narrower))
                self.assertGreater(passing(wider), passing(narrower))
                self.assertLessEqual(wider["groups"]["below_the_knee"]["through_frames"], narrower["groups"]["below_the_knee"]["through_frames"])
        for one in WALKS.values():
            self.assertEqual(one["groups"]["below_the_knee"]["least_beside_pair"], "meta/meta_L")
            self.assertLess(standing(one), passing(one))
            # With one foot a step ahead of the other and both down, nothing of one leg is through the other.
            for stretch in one["stretches"][2:-2]:
                if stretch["down"] == "both":
                    self.assertEqual(stretch["through_frames"], 0)

    def test_what_the_picture_tool_found_is_of_this_table(self) -> None:
        opened = DRAWN["reopened"]
        self.assertEqual((DRAWN["version"], DRAWN["walks"], DRAWN["frames"]), (MAIN["version"], FILMED, FRAMES))
        middle = lifted(WALKS[FILMED[-1]])[1:-1]
        self.assertEqual(DRAWN["pictures_show_frames"], {"standing": 1, "passing": min(middle, key=lambda stretch: stretch["least_beside_m"])["least_beside_frame"]})
        self.assertEqual((opened["differ"], opened["off_colour"]), ([], []))
        self.assertLess(opened["worst_m"], 1e-6)
        self.assertEqual(opened["stops_above_m"], 1e-4)
        # Four walks at four frames and eight stills at one, each with nine handles, thirteen bones and every pair that was measured.
        staged = len(FILMED) + 2 * len(FILMED)
        self.assertEqual((opened["segments"], opened["bones"]), (staged * 9, staged * len(BONES)))
        self.assertEqual(opened["pairs_asked"], (len(FILMED) * len(opened["at_frames"]) + 2 * len(FILMED)) * (len(MAIN["pairs"]) + len(MAIN["pelvis_pairs"])))
        self.assertEqual(opened["at_frames"], sorted({1, DRAWN["pictures_show_frames"]["passing"], FRAMES // 2 + 1, FRAMES}))
        # Blender's search has more pairs of triangles than the measures count as crossing, and fewer than they find sharing any length at all.
        self.assertGreater(opened["pairs_overlapping_by_blender"], opened["pairs_crossing_by_the_measures"])
        self.assertLess(opened["pairs_overlapping_by_blender"], opened["pairs_crossing_by_the_measures"] + opened["pairs_grazing_by_the_measures"])
        self.assertEqual((opened["pairs_of_bones_only_grazing"], opened["of_them_blender_finds_crossing"]), (0, 0))


class PageTest(unittest.TestCase):
    def said(self, sentence: str, times: int = 1) -> None:
        self.assertEqual(PAGE.count(sentence), times, sentence)

    def setUp(self) -> None:
        self.file, self.line = WALKS["file"], WALKS["wide_midline.4"]
        self.file_hips, self.scanned = WALKS["file"]["hips_m"], WALKED["hips"]["scanned_m"]
        self.pubis = [min(one["pelvis"]["through_frames"] for one in WIDE.values()), max(one["pelvis"]["through_frames"] for one in WIDE.values())]
        self.rest = {pair.split("/")[0]: told for pair, told in REST["pairs"].items() if told["through_frames"]}
        self.thighs_apart = min(one["groups"]["thighs"]["least_beside_m"] for one in WIDE.values())
        self.near = sorted(1000 * one["pelvis"]["nearest_that_never_crosses"]["least_apart_m"] for one in WIDE.values())

    def test_the_title_states_the_tables_figures(self) -> None:
        self.assertEqual(
            PAGE.splitlines()[0],
            f"# Bones V12 · As its joint file sets them the published legs pass through each other in {self.file['legs']['through_frames']} of a walk's {FRAMES} frames"
            f" and through the pubis in all {self.file['pelvis']['through_frames']}; with the hips at the scanned width no bone of one leg passes through a bone of the other"
            f" until the feet are set in, and with both feet on one line a lifted foot's leg overlaps the leg that stands by {-passing(self.line):.2f} m",
        )
        self.assertEqual(self.file["pelvis"]["through_frames"], FRAMES)

    def test_the_page_is_dated_and_says_what_it_is(self) -> None:
        self.assertEqual(PAGE.splitlines()[2], "28 December 2026 · One published deposit · Poses found by a rule and measured for crossings, nothing measured from an animal, nothing published · Specialist review pending")
        self.said(f"- NumPy and SciPy 1.18.1, Blender {DRAWN['blender'].split()[0]} LTS for the pictures, and ffmpeg for the film.")
        self.assertEqual(WALKED["solver"]["scipy"], "1.18.1")

    def test_the_question_and_the_result_state_the_tables_figures(self) -> None:
        self.said("found eleven walks of the published leg: one as its joint file has it, and ten with its hips at the scanned width")
        self.assertEqual((len(WALKS), len(WIDE)), (11, 10))
        thigh, shank, meta = self.rest["femur"], self.rest["tibiotarsus"], self.rest["meta"]
        self.said(
            f"its hips {self.file_hips:.3f} m apart, the two thighs cut through each other along {thigh['longest_cut_m']:.2f} m of their surfaces and overlap by {-thigh['least_beside_m']:.3f} m sideways,"
            f" the two shanks overlap by {-shank['least_beside_m']:.3f} m and the two metatarsi by {-meta['least_beside_m']:.3f} m."
        )
        self.said(
            f"a bone of one leg passes through a bone of the other in {self.file['legs']['through_frames']} of the {FRAMES} frames,"
            f" a bone of a leg passes through the pubis in all {self.file['pelvis']['through_frames']}, and in no frame does neither happen."
        )
        self.assertEqual(self.file["clear_frames"], 0)
        self.said(f"With the hips {self.scanned:.3f} m apart and the feet under them, no bone of one leg passes through a bone of the other in any frame, in either of the two walks made that way.")
        self.assertEqual(len(UNDER), 2)
        self.said(f"The thighs are never nearer than {self.thighs_apart:.3f} m sideways.")
        gaps = {signed(standing(one)) for one in UNDER.values()}
        self.assertEqual(len(gaps), 1)
        self.said(f"standing side by side the two metatarsi are {gaps.pop()} m apart sideways, and a lifted foot passes the leg that stands {min(passing(one) for one in UNDER.values()):.3f} m clear at the least.")
        quarter = sorted(one["legs"]["through_frames"] for one in WIDE.values() if round(one["feet_lines_m"], 2) == 0.25)
        on_line = {one["legs"]["through_frames"] for one in WIDE.values() if one["feet_lines_m"] == 0.0}
        self.assertEqual(len(on_line), 1)
        self.said(f"in {quarter[0]} and {quarter[1]} frames with the feet's lines 0.25 m apart, and in {on_line.pop()} with both feet on one line.")
        sixteen = {f"{-passing(one):.2f}" for one in WIDE.values() if round(one["feet_lines_m"], 2) == 0.16}
        self.assertEqual(len(sixteen), 1)
        line = sorted(f"{-passing(one):.2f}" for one in WIDE.values() if one["feet_lines_m"] == 0.0)
        trackway = WALKED["trackway"]["lines_apart_m"]
        self.said(
            f"With the feet's lines 0.16 m apart, a little wider than the {100 * trackway:.0f} cm of the one trackway read, the passing leg's bones overlap the standing leg's by {sixteen.pop()} m sideways."
            f" With both feet on one line they overlap by {line[0]} m and {line[1]} m."
        )
        self.assertLess(trackway, 0.16)
        self.said("So the narrow walks are not walks these bones could make as that study moves them.")

    def test_what_the_result_says_of_the_pelvis_is_what_the_table_holds(self) -> None:
        self.said(f"In every walk a leg passes through the file's pubis, in {self.pubis[0]} to {self.pubis[1]} of the {FRAMES} frames at the scanned width.")
        thigh = [one["pelvis"]["groups"]["thighs"]["cut_below_hip_m"] for one in WIDE.values()]
        shank = [one["pelvis"]["groups"]["below_the_knee"]["cut_below_hip_m"] for one in WIDE.values()]
        high, low = min(low for low, _ in thigh), max(high for _, high in thigh)
        first, last = min(low for low, _ in shank), max(high for _, high in shank)
        self.said(
            f"on the thigh they lie between {high:.2f} m and {low:.2f} m below the centre of the hip joint and on the shank from {first:.2f} m below it, against the lower end of the pubis,"
            " and no part of a leg passes through an ilium or an ischium in any frame of any walk."
        )
        reach = BONES[PUBIS]["sideways_m"]
        self.said(f"The file's pubis is {BONES[PUBIS]['wide_m']:.3f} m wide.")
        self.said(
            f"It reaches {reach[1]:.3f} m to the right of the place midway between the hips and {-reach[0]:.3f} m to the left, and at the scanned width the two thighs leave {self.thighs_apart:.3f} m between them."
        )
        left = [name for name, one in WIDE.items() if through(one, f"tibiotarsus_L/{PUBIS}")]
        self.assertEqual(len(left), 4)
        self.said(f"the left thigh never does, and comes within {self.near[0]:.0f} mm to {self.near[-1]:.0f} mm of it, and the left shank does in four of the ten walks.")
        self.said(f"In these walks the pelvis's bones are where the file has them for hips {self.file_hips:.3f} m apart")
        self.said(
            f"In the published model the right thigh's cuts begin {self.file['pelvis']['pairs'][f'femur/{PUBIS}']['cut_below_hip_m'][0]:.2f} m below the hip joint's centre, on the shaft."
            f" With the hips at the scanned width the highest is {high:.2f} m below it and the lowest {low:.2f} m, and the shank's lie between {first:.2f} m and {last:.2f} m below it"
        )

        def nearest(walks: list[dict[str, Any]]) -> float:
            return float(min(told["least_apart_m"] for one in walks for bone, told in one["pelvis"]["bones"].items() if bone != PUBIS))

        self.said(f"The nearest any part of a leg comes to an ilium or an ischium is {nearest([self.file]):.3f} m in the published model's walk and {nearest(list(WIDE.values())):.3f} m in the others.")
        self.said(f"It reaches {reach[1]:.3f} m to the right of that place and {-reach[0]:.3f} m to the left, which is why the right leg meets it and the left one, at the scanned width, just misses.")

    def test_what_is_measured_is_told_as_the_table_has_it(self) -> None:
        self.said(f"The {len(BONES)} surfaces have {sum(told['triangles'] for told in BONES.values()):,} triangles between them.")
        self.said(f"for each of the {len(MAIN['pairs'])} such pairs.")
        self.said(f"Each part of each leg is also held against each bone of the pelvis, {len(MAIN['pelvis_pairs'])} pairs, for the first two.")
        measure = MAIN["measure"]
        self.said(f"The two are looked at from the side on squares {100 * measure['square_m']:.0f} cm wide, by points laid over every triangle no more than {100 * measure['points_within_m']:.0f} cm apart.")
        self.said("The deposit holds one toe of three for the right foot and none for the left, so the left toe here is the right one's mirror image, which is this study's own.")
        self.assertEqual(measure["floor_m"], 1e-6)
        self.said("Two triangles are counted as crossing where the line they share is longer than a micrometre, and where it is shorter they only graze.")
        self.said("and the length found for such a pair is what rounding leaves, some 1e-17 m. Counted, those would make the number of pairs hang on the machine that counts.")
        self.said(f"Another {REST['grazes']['most_in_a_frame']} pairs of triangles of the two legs only graze in that pose and are not in those counts.")
        self.said(
            "- **A floor of a micrometre.** Two triangles that share a shorter line are not counted as crossing. The frames counted are the same with no floor and with floors up to 1 mm."
            f" The numbers of pairs of triangles are not, and those at rest would be {REST['grazes']['most_in_a_frame']} more with none."
        )
        self.said("The pelvis has five bones: two ilia, two ischia and one pubis.")
        self.said(
            f"- **Squares of {100 * measure['square_m']:.0f} cm.** The sideways gap is the least over the squares two bones share from the side,"
            f" by points no more than {100 * measure['points_within_m']:.0f} cm apart. Other squares were not tried."
        )
        sides = {name: BONES[name]["longest_side_m"] for name in ("femur", "tibiotarsus")}
        self.said(f"which is up to {sides['femur']:.3f} m on a thigh and {sides['tibiotarsus']:.3f} m on a shank.")
        self.said(f"and {sum(1 for told in BONES.values() if told['open_edges'])} of the {len(BONES)} surfaces are not closed.")

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        rows = []
        for (label, part), comma in zip((("Thigh and thigh", "femur"), ("Shank and shank", "tibiotarsus"), ("Metatarsus and metatarsus", "meta"), ("Toe and toe", "pes")), (False, True, False, False), strict=True):
            told = self.rest[part]
            count = f"{told['most_crossing']:,}" if comma else str(told["most_crossing"])
            rows.append(f"| {label} | {count} | {told['longest_cut_m']:.2f} | {-told['least_beside_m']:.3f} |")
        for name, one in WALKS.items():
            groups = one["groups"]
            rows.append(
                f"| {NAMED[name.split('.')[0]]} | {one['feet_lines_m']:.3f} | {one['legs']['through_frames']} | {groups['thighs']['through_frames']} | {groups['below_the_knee']['through_frames']}"
                f" | {signed(standing(one))} | {signed(passing(one))} | {one['pelvis']['through_frames']} | {one['clear_frames']} |"
            )
        down = {"both": "both", "right": "the right", "left": "the left"}
        for at in range(9):
            shown = [WALKS[name]["stretches"][at] for name in FILMED]
            self.assertEqual(len({(stretch["from"], stretch["to"], stretch["down"]) for stretch in shown}), 1)
            cells = " | ".join(f"{stretch['through_frames']} of {stretch['to'] - stretch['from'] + 1}, {signed(stretch['least_beside_m'])}" for stretch in shown)
            rows.append(f"| {shown[0]['from']} to {shown[0]['to']} | {down[shown[0]['down']]} | {cells} |")
        for name, one in WALKS.items():
            spared = one["pelvis"]["nearest_that_never_crosses"]
            near = f"{1000 * spared['least_apart_m']:.0f}" if spared["pair"] == f"femur_L/{PUBIS}" else "through it"
            parts = " | ".join(str(through(one, f"{part}/{PUBIS}")) for part in ("femur", "tibiotarsus", "femur_L", "tibiotarsus_L"))
            rows.append(f"| {NAMED[name.split('.')[0]]} | {one['feet_lines_m']:.3f} | {parts} | {one['pelvis']['through_frames']} | {near} |")
        for row in rows:
            self.said(row)
        self.assertEqual(len(rows), 4 + 11 + 9 + 11)
        self.assertEqual(sum(1 for line in PAGE.splitlines() if line.startswith("| ") and not line.startswith(("| ---", "| Model", "| Pair", "| Frames"))), len(rows))
        self.assertEqual(all(len(one["stretches"]) == 9 for one in WALKS.values()), True)

    def test_what_the_page_says_of_the_walks_is_what_the_table_holds(self) -> None:
        self.said(f"Every walk has {FRAMES} frames, {self.file['feet_down']['both']} with both feet down and {self.file['feet_down']['one']} with one.")
        groups = self.file["groups"]
        self.said(f"Only the published model's thighs pass through each other, in {groups['thighs']['through_frames']} frames, and in {groups['thigh_and_below']['through_frames']} a shank passes through the other leg's thigh.")
        self.assertEqual(sum(self.file["pairs"][pair]["through_frames"] > 0 for pair in ("tibiotarsus/femur_L", "femur/tibiotarsus_L")), 2)
        self.said(f"no thigh touches anything of the other leg in any of the ten walks: the two are never nearer than {self.thighs_apart:.3f} m sideways.")
        past = {part: -BONES[part]["sideways_m"][0] for part in ("meta", "tibiotarsus", "femur")}
        self.said(f"it reaches {past['meta']:.3f} m past the place midway between the hips, where the shank reaches {past['tibiotarsus']:.3f} m and the thigh {past['femur']:.3f} m")
        under = next(iter(UNDER.values()))
        self.said(f"Side by side they fit on lines {under['feet_lines_m']:.3f} m apart with {standing(under):.3f} m to spare, and on no narrower track tried.")
        self.said(f"each thigh reaches {past['femur']:.3f} m past the place midway between the hips, so the two overlap by twice that.")
        self.said(f"found the same {100 * FIRST['leg']['across']['right_femur_past_the_middle']:.1f} cm, and wrote that the model's femora pass through each other")
        self.said("where the lines are 0.25 m apart or less the bones of its leg go through the standing leg's on the way.")
        for one in WIDE.values():
            crossing = sum(stretch["through_frames"] for stretch in lifted(one)[1:-1])
            self.assertEqual(crossing > 0, one["feet_lines_m"] < 0.3)
        lines = [f"{WALKS[name]['feet_lines_m']:.3f} m" for name in FILMED[1:]]
        self.said(f"The last three are the walks with the mass centre on the midline, the feet's lines {lines[0]}, {lines[1]} and {lines[2]} apart.")
        self.said("Each thigh and each shank also passes through the pubis, and no part passes through an ilium or an ischium.")
        self.said("Every walk's frames were also counted with four other floors: none, 0.01 mm, 0.1 mm and 1 mm.")
        self.assertEqual([1000 * floor for floor in tool.FLOORS if floor != clear.FLOOR], [0.0, 0.01, 0.1, 1.0])
        self.said(
            f"With each of the five, every one of the {len(WALKS)} walks has the same number of frames in which a bone of one leg passes through a bone of the other,"
            " and the same number in which a bone of a leg passes through the pubis. In no frame of any walk do two bones only graze and nowhere cross. So no count of frames on this page hangs on the floor."
        )
        grazed = sorted(one["grazes"]["frames"] for one in WALKS.values())
        most = sorted(one["grazes"]["most_in_a_frame"] for one in WALKS.values())
        on_line = sorted(one["grazes"]["most_in_a_frame"] for one in WALKS.values() if one["feet_lines_m"] == 0.0)
        self.assertEqual(most[-2:], on_line)
        self.said(
            f"Pairs that only graze are found in {grazed[0]} to {grazed[-1]} of a walk's {FRAMES} frames. There are never more than {most[-3]} of them in a frame,"
            f" but for the two walks with both feet on one line, which have up to {on_line[0]} and {on_line[1]}."
        )
        self.said("- **Other floors.** As above: five floors from none to 1 mm give every walk the same frames.")
        self.said(f"the model stands straight-legged, its hips {self.file_hips:.3f} m apart. Taken as a walk of one frame:")
        self.said(f"In how many of a walk's {FRAMES} frames each part passes through the pubis. No other pair of a leg part and a pelvis bone crosses in any frame.")
        self.said(f"comes out as the {100 * FIRST['leg']['across']['right_femur_past_the_middle']:.1f} cm [Bones V1](../v1/README.md) has, and the tests hold the two tables to each other.")
        self.said(f"The trackway [Bones V11](../v11/README.md) read has footprints {WALKED['trackway']['read']['footprint_wide_cm']} cm wide.")
        self.said(f"as the one on lines {under['feet_lines_m']:.3f} m apart is by {standing(under):.3f} m, would not be clear with them as these walks pose the legs.")

    def test_what_the_page_says_of_its_checks_is_what_the_tools_do(self) -> None:
        opened = DRAWN["reopened"]
        frames = [str(frame) for frame in opened["at_frames"]]
        self.said(f"It holds {opened['segments']} handles against those matrices, at frames {', '.join(frames[:-1])} and {frames[-1]} of the film's four walks and at the two frames of the second picture")
        self.said("the most any is off is under a micrometre, and the tool stops above a tenth of a millimetre.")
        self.said(f"It holds {opened['bones']} bones against the colour the measures give them.")
        self.said(f"And for each of the {opened['pairs_asked']:,} pairs of bones measured there,")
        self.said("They agree on every pair.")
        self.said(
            f"The two do not count the same pairs of triangles over those frames: {opened['pairs_crossing_by_the_measures']:,} by the measures,"
            f" with {opened['pairs_grazing_by_the_measures']:,} more that only graze, and {opened['pairs_overlapping_by_blender']:,} by Blender's search."
            " So that search has some of the pairs the floor leaves out and not others."
        )
        self.said("found it to have every pair of triangles with no corner in common but grazes.")
        self.assertIn("With no corner in common it has every pair but grazes.", (ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "crossing-depth-v1" / "README.md").read_text(encoding="utf-8"))
        self.said("Where it draws that line was not looked into here, and the tool holds the two to each other bone by bone and not by count. No pair of bones in those frames only grazes.")
        self.said(f"The first measures the {len(WALKS)} walks, eight at a time, which took about four minutes here, and writes the table here and every frame's measures under `build/`.")
        self.said("a part moved after it was set, a bone left its own colour, a bone made too small to pass through anything, and a bone made so large that it passes through one it should clear.")
        self.said("opens the saved scene again, and then spoils it four ways to see each noticed")
        drawn = (ROOT / "tools" / "bones_clear_view.py").read_text(encoding="utf-8")
        for spoiled in ('"a part moved after it was set"', '"a bone left its own colour"', '"a bone made too small to pass through anything"', '"a bone made so large that it passes through one it should clear"'):
            self.assertIn(spoiled, drawn)

    def test_each_work_is_named_by_its_authors_and_year_and_linked_by_its_own_number(self) -> None:
        for name, number in WORKS.items():
            self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", PAGE, name)
        self.assertEqual(sorted(set(re.findall(r"https://doi\.org/([^)\s]+)", PAGE))), sorted(WORKS.values()))
        self.assertEqual(WORKS["Hutchinson, Delp, Anderson and Blemker (2017)"], MAIN["source"]["leg"]["doi"])
        self.said("credit it to Manafzadeh and Padian (2018), and find its answers sensitive to the resolution of the meshes.")
        self.said("It reports that in quail hips ligaments ruled out nearly 95% of the poses the bones alone allowed, which is why a pose that is clear here is not thereby a possible one.")
        self.said("It reports that in trackways of Late Triassic theropods the step narrows as the stride lengthens. No figure of it is used.")
        test = "Möller (1997), *A fast triangle-triangle intersection test*, Journal of Graphics Tools 2(2), 25–30"
        self.said(f"{test}, as [`crossing_maths.py`](../../../tools/crossing_maths.py) already has it.")
        for other in ("CREDITS.md", "species/tyrannosaurus-rex/reviews/crossing-depth-v1/README.md"):
            self.assertIn(test, (ROOT / other).read_text(encoding="utf-8"), other)
        scan = "the scan of van Bijlert, van Soest and Schulp (2021)"
        self.said(f"took it from {scan}. No bone of that scan is measured or drawn here.")
        self.assertIn("van Bijlert, van Soest and Schulp (2021)", (ROOT / "docs" / "bones" / "v10" / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(re.findall(r"(?m)^(\d+)\. \*\*", PAGE), ["1", "2", "3"])
        self.said("It was read for this study in passages and not whole.")
        self.said("It was read in passages.")
        self.said("only its abstract was read.", 2)
        self.said("That paper was not read, as the [crossing depth study](../../../species/tyrannosaurus-rex/reviews/crossing-depth-v1/README.md) says.")
        self.said("- The sideways gap is this study's own measure. No published measure of how far two bones overlap was read.")
        self.said("which counted with floors of 0.001 mm, 0.01 mm, 0.1 mm and 1 mm. Which of them to take is this study's choice.")
        self.assertIn("with no floor and with floors of 0.001, 0.01, 0.1 and 1 mm", (ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "crossing-depth-v1" / "README.md").read_text(encoding="utf-8"))
        self.said("- No work on how a walking theropod carries one leg past the other was read.")
        credit = next(line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v12/README.md" in line)
        for name, number in list(WORKS.items())[:4]:
            self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", credit)
        for part in (
            "adapt the same leg model of Hutchinson, Delp, Anderson and Blemker (2017), credited as above and on the same terms",
            "the leg deposit's DOI record gives CC BY 4.0 and its figshare record states no licence",
            "mirroring the right foot's toe for the left foot",
            "whose papers were read in passages",
            "were read by their abstracts only",
            "the interval test of Möller (1997), credited above, whose paper was not read",
            "No code, figure or data of any of them is used or copied.",
            "no bone of that scan is measured or drawn here",
            "The film stays under `build/`, outside the repository.",
        ):
            self.assertIn(part, credit)

    def test_the_page_says_whose_bones_these_are_and_on_what_terms(self) -> None:
        self.said("the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.")
        self.said("- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.")
        licence = MAIN["source"]["leg"]["licence"]
        self.assertEqual((licence["datacite"], licence["figshare"], licence["readme"]), ("CC-BY-4.0", "none stated", "none stated"))
        self.said("Nothing was downloaded or installed for this study. The four works were read on Europe PMC and their records on Crossref.")
        self.said("No bone of that scan is measured or drawn here.")
        notes = (ROOT / "REUSE.toml").read_text(encoding="utf-8")
        at = notes.index('path = ["docs/bones/v12/*.json", "docs/bones/v12/*.webp"]')
        block = notes[at : notes.index("\n\n", at)]
        self.assertIn("2017 John Hutchinson, Scott Delp, F. Clay Anderson and Silvia S. Blemker", block)
        self.assertNotIn("van Bijlert", block)
        self.assertIn('SPDX-License-Identifier = "CC-BY-4.0"', block)

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for sentence in (
            "Every frame is a pose that would stay up if it stopped. None is how an animal walks. That no bone passes through another in a pose does not make it a pose the animal could take.",
            "The overlap says how far one leg would have to go round the other, and nothing here finds a way round.",
            "The pelvis is a second finding, and a weaker one.",
            "The scanned hip, whose width the hips were given, was not measured.",
            "A sideways gap is a measure of an overlap and not a pose. No leg is moved sideways as it is.",
            "Nothing read here says the model was made to hold two legs clear of each other.",
            "It starts and ends with the feet side by side, and on one line that puts both feet in one place, which no walk has to do.",
            "What this does not say is that the scanned animal's knees would not clear its pubis.",
            "The pubis measured here is the published model's, where the published model has it.",
            "Both start from the bones as that study placed them, so this checks the carrying and not the placing.",
            "- **Statics only.**",
            "- **These walks and no others.**",
            "That a bone passes through another here says these walks cannot be made, and not that a track that narrow cannot be walked.",
            "- **A sideways gap is not a pose.**",
            "- **Bones clear is not legs clear.**",
            "- **Clear is not possible.**",
            "- **The pelvis's bones are the file's, where the file has them.**",
            "- **The hip width is a place on another animal's hip**",
            "- **Triangles and corners.**",
            "A bone lying wholly inside another, with no triangle crossing, would not be noticed",
            "- **Two counts that differ.**",
            "- **Works read in passages or by their abstracts**, as above.",
            "- **Not joined to the adult.** The adult's rig of 84 bones is untouched.",
            "- **Found by a rule, and nobody who knows these bones has looked.**",
            "- **Not reviewed by a specialist.**",
        ):
            self.said(sentence)

    def test_the_pictures_the_page_shows_are_saved_beside_it_and_the_film_stays_out(self) -> None:
        shown = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["clear.webp", "poses.webp"])
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), ["README.md", "clear.json", "clear.webp", "drawn.json", "poses.webp"])
        passing_frame = DRAWN["pictures_show_frames"]["passing"]
        legs = [WALKS[name]["legs"]["through_frames"] for name in FILMED]
        pelvis = [WALKS[name]["pelvis"]["through_frames"] for name in FILMED]
        self.said(f"Four walks of the published legs seen from in front at frame {passing_frame} of {FRAMES}, as a lifted left foot passes the right leg")
        self.said(
            f"Under each how many of its {FRAMES} frames have a bone through the other leg, {', '.join(str(count) for count in legs[:-1])} and {legs[-1]},"
            f" and through the pelvis, {', '.join(str(count) for count in pelvis[:-1])} and {pelvis[-1]}](clear.webp)"
        )
        self.said(f"The same four walks at two frames, standing before the first step and at frame {passing_frame} as a lifted foot passes.")
        # At that frame the left foot is the one off the ground.
        stretch = next(stretch for stretch in self.line["stretches"] if stretch["from"] <= passing_frame <= stretch["to"])
        self.assertEqual(stretch["down"], "right")
        self.said("A film of the four walks side by side, with the strips and a line that moves along them, is drawn under `build/` and is not in the repository.")
        drawn = (ROOT / "tools" / "bones_clear_view.py").read_text(encoding="utf-8")
        for name in FILMED:
            self.assertIn(f'("{name}", ', drawn)

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target in re.findall(r"\]\(([^)]+)\)", PAGE):
            if not target.startswith(("https://", "#")):
                self.assertTrue((FOLDER / target).exists(), target)
        self.assertIn("\n## What was used\n", PAGE)

    def test_the_commands_the_page_gives_are_recipes(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn("\nbones-clear *FLAGS:\n    {{ PYTHON }} -I tools/bones_clear.py {{ FLAGS }}\n", recipes)
        self.assertIn("\nbones-clear-view *FLAGS:\n    {{ HEADLESS }} tools/bones_clear_view.py -- {{ FLAGS }}\n", recipes)
        self.assertIn("\nbones-clear-check:\n    {{ HEADLESS }} tools/bones_clear_view.py -- --self-test\n", recipes)
        commands = re.findall(r"```bash\n(.+?)\n```", PAGE, flags=re.DOTALL)
        self.assertEqual(commands, ["just bones-clear --jobs 8", "just bones-clear-view --publish docs/bones/v12 --film"])
        for name in re.findall(r"`just ([a-z-]+)", PAGE):
            self.assertRegex(recipes, rf"(?m)^{name}[ :]")
        self.said("With `--verify` it writes nothing and fails unless the table is the saved one.")
        self.said(f'`just bones "path/to/{MAIN["source"]["leg"]["file"]}" path/to/rsos201441_si_008.zip --build build/bones/v1`')
        self.said(f'`just bones-hip-walk "path/to/{MAIN["source"]["leg"]["file"]}"`')
        steps = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn('run: just BLENDER="$HOME/blender/blender" bones-clear-check\n', steps)

    def test_the_tools_are_checked_and_the_picture_tool_reads_what_the_tool_writes(self) -> None:
        checked = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones/clear.py", "tools/bones_clear.py"):
            self.assertIn(name, checked)
        drawn = (ROOT / "tools" / "bones_clear_view.py").read_text(encoding="utf-8")
        root = Path(tool.__file__).resolve().parents[1]
        self.assertIn('TABLE = ROOT / "docs" / "bones" / "v12" / "clear.json"', drawn)
        self.assertIn('SERIES = ROOT / "build" / "bones" / "v12" / "clear.npz"', drawn)
        self.assertIn('POSES = ROOT / "build" / "bones" / "v11" / "film.npz"', drawn)
        self.assertEqual((tool.OUT, tool.SERIES, tool.FILM), (root / "docs" / "bones" / "v12" / "clear.json", root / "build" / "bones" / "v12" / "clear.npz", root / "build" / "bones" / "v11" / "film.npz"))
        # The picture tool is given to Blender, which has no SciPy, so it may read no module that reads one when it is loaded.
        for line in drawn.splitlines():
            if line.startswith(("import ", "from ")):
                self.assertNotRegex(line, r"scipy|bones_clear\b|bones_hip_walk|bones_step|bones\.fit|bones\.stand")
        loaded = (ROOT / "tools" / "bones" / "clear.py").read_text(encoding="utf-8")
        self.assertEqual([line for line in loaded.splitlines() if line.startswith(("import ", "from ")) and "scipy" in line], [])
        self.assertRegex(loaded, r"\nif TYPE_CHECKING:\n(?:    #[^\n]*\n)*    from scipy\.spatial import cKDTree\n")

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        thigh, shank, meta = self.rest["femur"], self.rest["tibiotarsus"], self.rest["meta"]
        under = next(iter(UNDER.values()))
        below = [one["groups"]["below_the_knee"]["through_frames"] for one in WIDE.values() if one["feet_lines_m"] < 0.3]
        line = sorted(f"{-passing(one):.2f}" for one in WIDE.values() if one["feet_lines_m"] == 0.0)
        readme = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v12/README.md" in line)
        for figure in (
            f"pass through each other in {self.file['legs']['through_frames']} of a walk's {FRAMES} frames and through the pubis in all {self.file['pelvis']['through_frames']}",
            f"With the hips {self.scanned:.3f} m apart and the feet under them no bone of one leg passes through a bone of the other in any frame",
            f"with {standing(under):.3f} m to spare between the metatarsi",
            f"a lifted foot's leg overlaps the leg that stands by {-passing(self.line):.2f} m",
            f"in {self.pubis[0]} to {self.pubis[1]} frames",
        ):
            self.assertIn(figure, readme)
        roadmap = next(line for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v12/README.md" in line)
        for figure in (
            f"{len(BONES)} surfaces with the pelvis's five bones",
            f"with the hips {self.file_hips:.3f} m apart",
            f"the thighs overlap by {-thigh['least_beside_m']:.3f} m sideways, the shanks by {-shank['least_beside_m']:.3f} m and the metatarsi by {-meta['least_beside_m']:.3f} m",
            f"in {self.file['legs']['through_frames']} of {FRAMES} frames and a bone of a leg through the pubis in all {self.file['pelvis']['through_frames']}",
            f"With the hips {self.scanned:.3f} m apart and the feet under them",
            f"the thighs are never nearer than {self.thighs_apart:.3f} m sideways, the metatarsi stand {standing(under):.3f} m apart, and a lifted foot passes {min(passing(one) for one in UNDER.values()):.3f} m clear at the least",
            f"in {min(below)} to {max(below)} frames",
            f"overlap the standing leg's by {line[0]} m and {line[1]} m",
            f"in {self.pubis[0]} to {self.pubis[1]} frames of the walks at the scanned width",
            f"for hips {self.file_hips:.3f} m apart",
            f"on all {DRAWN['reopened']['pairs_asked']:,} pairs of bones it was asked about",
            "Two triangles count as crossing where the line they share is longer than a micrometre, and every count of frames here is the same with no floor and with floors up to 1 mm.",
        ):
            self.assertIn(figure, roadmap)
        self.assertEqual(len(below), 8)


if __name__ == "__main__":
    unittest.main()
