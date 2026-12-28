"""The saved table of where the sockets put the hip joints, and what the page says of it.

No deposit is read and nothing is measured: the table is held to itself, to
the tables of the studies before it, and to the page that tells of it.
"""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_socket as tool
from bones import fit, socket

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v13"


def read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return found


MAIN = read("docs/bones/v13/socket.json")
DRAWN = read("docs/bones/v13/drawn.json")
FIRST = read("docs/bones/v1/bones.json")
JOIN = read("docs/bones/v10/join.json")
PAGE = (FOLDER / "README.md").read_text(encoding="utf-8")
PLAN, MODEL, SCAN, BOTH = MAIN["plan"], MAIN["model"], MAIN["scan"], MAIN["both"]
SIDES = ("right", "left")
WAYS = ["-along", "+along", "-up", "+up", "-across", "+across"]
# The works the page names, each as the page names it, and the number it is linked by.
WORKS = {
    "Gatesy, Manafzadeh, Bishop, Turner, Kambic, Cuff and Hutchinson (2022)": "10.1111/joa.13635",
    "Bishop, Cuff and Hutchinson (2021)": "10.1017/pab.2020.46",
    "Tsai, Middleton, Hutchinson and Holliday (2020)": "10.1111/evo.14017",
    "González (2010)": "10.1007/s11004-009-9257-x",
    "Hutchinson, Delp, Anderson and Blemker (2017)": "10.6084/m9.figshare.4982492.v1",
    "van Bijlert, van Soest and Schulp (2021)": "10.6084/m9.figshare.14387081.v1",
}


def far(one: Any, other: Any) -> float:
    return math.dist(one, other)


def signed(value: float, places: int = 2) -> str:
    """A number as the page writes it, with a true minus sign."""
    return f"{value:.{places}f}".replace("-", "−")


def rows(side: str, kind: str) -> list[dict[str, Any]]:
    return [row for row in SCAN[side]["tried"] if row["kind"] == kind]


def span(values: Any, places: int, unit: str) -> str:
    """The least and the most of some figures, as the page writes a range."""
    listed = list(values)
    return f"{min(listed):.{places}f} {unit} to {max(listed):.{places}f} {unit}"


class TableTest(unittest.TestCase):
    def test_it_is_made_from_the_studies_before_it_and_says_how(self) -> None:
        self.assertEqual((MAIN["version"], MAIN["about"]), ("bones-v13", tool.ABOUT))
        self.assertEqual((tool.VERSION, tool.AGREES), (MAIN["version"], 1e-5))
        self.assertEqual(list(MAIN), ["about", "version", "source", "plan", "model", "scan", "both"])
        self.assertEqual(list(MAIN["source"]), ["leg", "tail", "tables", "laid"])
        for which in ("leg", "tail"):
            self.assertEqual(sorted(MAIN["source"][which]), ["bytes", "doi", "file", "licence", "paper", "sha256", "what"])
            for key, value in MAIN["source"][which].items():
                self.assertEqual(value, FIRST["sources"][which][key], key)
            self.assertEqual(JOIN["source"][which]["sha256"], MAIN["source"][which]["sha256"])
        self.assertEqual(MAIN["source"]["tables"], {"found": FIRST["version"], "join": JOIN["version"]})
        self.assertEqual(MAIN["source"]["laid"], "build/bones/v10/joined.npz")
        for part in ("model", "scan"):
            self.assertEqual(list(MAIN[part]), list(SIDES))

    def test_the_plan_is_the_one_the_tools_hold(self) -> None:
        self.assertEqual(
            (PLAN["directions"], PLAN["reach_m"], PLAN["share"], PLAN["near_m"], PLAN["still_m"], PLAN["wedges"]),
            (socket.DIRECTIONS, socket.REACH, socket.KEEP, socket.NEAR, socket.STILL, socket.WEDGES),
        )
        self.assertEqual((socket.DIRECTIONS, socket.REACH, socket.KEEP, socket.NEAR, socket.STILL, socket.WEDGES, socket.AFTER), (6000, 0.30, 0.8, 0.02, 1e-3, 8, 10))
        self.assertEqual(socket.KEEP, fit.KEEP)
        self.assertEqual(PLAN["spread"], {"each_model_bone": tool.SPREAD, "scanned_hip": tool.HIP_SPREAD})
        self.assertEqual(PLAN["tried"], {"shares": list(tool.KEEPS), "nears_m": list(tool.NEARS), "reaches_m": list(tool.REACHES), "shift_m": tool.SHIFT})
        self.assertEqual((tool.KEEPS, tool.NEARS, tool.REACHES, tool.SHIFT), ((0.6, 0.7, 0.8, 0.9, 1.0), (0.01, 0.02, 0.03), (0.25, 0.30, 0.35), 0.03))
        mirrored = PLAN["mirrored"]
        self.assertEqual((mirrored["outside_m"], mirrored["shares"]), (list(tool.OUTSIDE), list(tool.MIRROR_KEEPS)))
        self.assertEqual((mirrored["margin_m"], mirrored["points"], mirrored["onto_spread"], mirrored["steps"], mirrored["same_m"]), (tool.MARGIN, tool.MIRRORED, tool.MIRROR_SPREAD, tool.STEPS, tool.ONE_ENDING))
        self.assertEqual(mirrored["starts"], {"along": list(tool.STARTS_ALONG), "up": list(tool.STARTS_UP)})
        self.assertEqual(mirrored["drawn_row"], tool.MAIN_ROW)
        self.assertEqual((tool.OUTSIDE, tool.MIRROR_KEEPS), ((0.0, 0.08, 0.12), (0.6, 0.8)))

    def test_each_models_sphere_is_told_whole(self) -> None:
        for side in SIDES:
            told = MODEL[side]
            with self.subTest(side=side):
                self.assertTrue(told["settled"])
                self.assertEqual(told["seen_within_reach"], told["points"])
                self.assertEqual(sum(told["seen_of"].values()), told["points"])
                self.assertEqual(sum(told["counted_of"].values()), told["counted"])
                self.assertEqual(told["counted"], fit.kept(told["points"], socket.KEEP))
                self.assertAlmostEqual(told["covered"], told["counted"] / socket.DIRECTIONS, places=6)
                for k, axis in enumerate(tool.AXES):
                    self.assertAlmostEqual(told["from_file_cm"][axis], 100 * (told["centre"][k] - told["file_centre"][k]), places=3)
                self.assertAlmostEqual(told["from_file_cm"]["length"], 100 * far(told["centre"], told["file_centre"]), places=3)
                self.assertLess(told["off_cm"]["median"], told["off_cm"]["most"])
                # What was counted of a bone lies no further from the sphere than what was left out of it.
                for part in tool.PARTS:
                    if told["counted_of"][part]:
                        self.assertLess(told["nearest_cm_of"][part], told["off_cm"]["most"])
                self.assertEqual((told["counted_of"]["pubis"] == 0), (told["nearest_cm_of"]["pubis"] > told["off_cm"]["most"]))
                self.assertAlmostEqual(told["ilium_alone"]["from_whole_cm"]["length"], 100 * far(told["ilium_alone"]["centre"], told["centre"]), places=3)
                asked = told["as_the_scan_is_asked"]
                self.assertAlmostEqual(asked["from_whole_cm"]["length"], 100 * far(asked["centre"], told["centre"]), places=3)
                self.assertEqual(list(asked["shifted_cm"]), WAYS)
                for way in WAYS:
                    self.assertAlmostEqual(asked["follows"][way], asked["shifted_cm"][way] / (100 * tool.SHIFT), places=4)

    def test_each_model_was_asked_other_ways_and_the_untrimmed_way_fails(self) -> None:
        for side in SIDES:
            told = MODEL[side]
            with self.subTest(side=side):
                self.assertEqual([(row["share"], row["reach_m"]) for row in told["tried"]], [(keep, socket.REACH) for keep in tool.WALL_KEEPS] + [(socket.KEEP, reach) for reach in tool.REACHES])
                self.assertEqual(told["settled_of_tried"], [len(told["tried"]), len(told["tried"])])
                self.assertTrue(all(row["settled"] and not row["lost"] for row in told["tried"]))
                self.assertAlmostEqual(told["farthest_cm"], max(100 * far(row["centre"], told["centre"]) for row in told["tried"]), places=3)
                # The search with the share and reach used is among those tried, and ends where the one used ended.
                for row in told["tried"]:
                    if (row["share"], row["reach_m"]) == (socket.KEEP, socket.REACH):
                        self.assertLess(far(row["centre"], told["centre"]), 1e-9)
                self.assertEqual(told["every_point_counted"]["share"], 1.0)
        right, left = (MODEL[side]["every_point_counted"] for side in SIDES)
        self.assertEqual((right["lost"], right["settled"], right["centre"]), (True, False, None))
        self.assertEqual((left["lost"], left["settled"]), (False, True))
        self.assertGreater(left["from_used_cm"], 10.0)
        self.assertGreater(left["radius_m"], 1.5 * MODEL["left"]["radius_m"])

    def test_each_roofs_sphere_is_told_whole(self) -> None:
        for side in SIDES:
            told, roof = SCAN[side], SCAN[side]["roof"]
            with self.subTest(side=side):
                self.assertTrue(roof["settled"])
                self.assertEqual(roof["counted"], fit.kept(roof["points"], socket.KEEP))
                self.assertEqual(roof["carried_part_points"], MODEL[side]["counted_of"]["ilium"])
                # That study's table is written to four figures, and the tool stops if a centre is further from it than this.
                self.assertLess(far(told["carried"]["file_centre"], JOIN[side]["centre"]["carried"]), tool.SAME)
                for key, start in (("from_carried_file_cm", "file_centre"), ("from_carried_socket_cm", "socket_centre")):
                    for k, axis in enumerate(tool.AXES):
                        self.assertAlmostEqual(told[key][axis], 100 * (roof["centre"][k] - told["carried"][start][k]), places=3)
                    self.assertAlmostEqual(told[key]["length"], 100 * far(roof["centre"], told["carried"][start]), places=3)
                # The model's own socket's centre was carried as far from the file's centre as the model has it.
                self.assertAlmostEqual(far(told["carried"]["socket_centre"], told["carried"]["file_centre"]), MODEL[side]["from_file_cm"]["length"] / 100, places=5)
                self.assertLess(roof["covered"], MODEL[side]["covered"])

    def test_each_roof_was_asked_every_other_way(self) -> None:
        kinds = [("share", keep) for keep in tool.KEEPS] + [("near", near) for near in tool.NEARS] + [("shifted", way) for way in WAYS] + [("without", k) for k in range(socket.WEDGES)]
        for side in SIDES:
            told, centre = SCAN[side], SCAN[side]["roof"]["centre"]
            with self.subTest(side=side):
                self.assertEqual([(row["kind"], row["what"]) for row in told["tried"]], kinds)
                self.assertTrue(all(row["settled"] for row in told["tried"]))
                for row in told["tried"]:
                    self.assertAlmostEqual(row["from_used_cm"], 100 * far(row["centre"], centre), places=3)
                self.assertEqual(list(told["farthest_cm"]), ["share", "near", "shifted", "without"])
                for kind, most in told["farthest_cm"].items():
                    self.assertAlmostEqual(most, max(row["from_used_cm"] for row in rows(side, kind)), places=6)
                for kind, what in (("share", socket.KEEP), ("near", socket.NEAR)):
                    self.assertEqual(next(row["from_used_cm"] for row in rows(side, kind) if row["what"] == what), 0.0)
                for k, axis in enumerate(tool.AXES):
                    low, high = told["reach_cm"][axis]
                    self.assertAlmostEqual(low, 100 * min(row["centre"][k] - centre[k] for row in told["tried"]), places=3)
                    self.assertAlmostEqual(high, 100 * max(row["centre"][k] - centre[k] for row in told["tried"]), places=3)
                for row in rows(side, "shifted"):
                    self.assertAlmostEqual(told["follows"][row["what"]], row["from_used_cm"] / (100 * tool.SHIFT), places=4)

    def test_what_the_two_sides_say_together_follows_from_their_centres(self) -> None:
        apart = BOTH["apart_m"]
        right, left = (SCAN[side]["roof"]["centre"] for side in SIDES)
        self.assertAlmostEqual(apart["model_file"], far(MODEL["right"]["file_centre"], MODEL["left"]["file_centre"]), places=5)
        self.assertAlmostEqual(apart["model_sockets"], far(MODEL["right"]["centre"], MODEL["left"]["centre"]), places=5)
        self.assertAlmostEqual(apart["scan_roofs"], far(right, left), places=5)
        self.assertAlmostEqual(apart["carried_file"], far(SCAN["right"]["carried"]["file_centre"], SCAN["left"]["carried"]["file_centre"]), places=5)
        self.assertAlmostEqual(apart["carried_sockets"], far(SCAN["right"]["carried"]["socket_centre"], SCAN["left"]["carried"]["socket_centre"]), places=5)
        self.assertAlmostEqual(apart["carried_file"], JOIN["both"]["hip_centres_apart"]["carried"], places=4)
        self.assertAlmostEqual(apart["model_file"], JOIN["both"]["hip_centres_apart"]["model"], places=6)
        self.assertAlmostEqual(BOTH["left_ahead_cm"], 100 * (left[0] - right[0]), places=3)
        self.assertAlmostEqual(BOTH["left_higher_cm"], 100 * (left[1] - right[1]), places=3)
        self.assertAlmostEqual(BOTH["across_m"], right[2] - left[2], places=5)
        self.assertAlmostEqual(BOTH["midway_from_middle_cm"], 100 * ((right[2] + left[2]) / 2 - BOTH["long_axis"]["middle_across_m"]), places=3)
        line = BOTH["long_axis"]["direction"]
        self.assertAlmostEqual(math.hypot(*line), 1.0, places=5)
        self.assertGreater(line[0], 0.99)
        for name, pair in (("scan_roofs", (right, left)), ("carried_file", tuple(SCAN[side]["carried"]["file_centre"] for side in SIDES)), ("carried_sockets", tuple(SCAN[side]["carried"]["socket_centre"] for side in SIDES))):
            step = [a - b for a, b in zip(*pair, strict=True)]
            along = abs(sum(a * b for a, b in zip(step, line, strict=True))) / math.hypot(*step)
            self.assertAlmostEqual(BOTH["off_square_deg"][name], math.degrees(math.asin(along)), places=2)
        # The widest and the narrowest over everything tried, each side's in turn and both sides' together.
        widths = [far(row["centre"], left) for row in SCAN["right"]["tried"]] + [far(right, row["centre"]) for row in SCAN["left"]["tried"]]
        widths += [far(mine["centre"], yours["centre"]) for mine, yours in zip(SCAN["right"]["tried"], SCAN["left"]["tried"], strict=True) if mine["kind"] != "without"]
        self.assertAlmostEqual(apart["scan_roofs_tried"][0], min(widths), places=5)
        self.assertAlmostEqual(apart["scan_roofs_tried"][1], max(widths), places=5)

    def test_the_mirror_test_was_made_six_ways_and_every_starting_settled(self) -> None:
        listed = BOTH["mirrored"]
        self.assertEqual([(row["outside_m"], row["share"]) for row in listed], [(outside, keep) for outside in tool.OUTSIDE for keep in tool.MIRROR_KEEPS])
        starts = len(tool.STARTS_ALONG) * len(tool.STARTS_UP)
        carried = [SCAN[side]["carried"]["file_centre"] for side in SIDES]
        roofs = [SCAN[side]["roof"]["centre"] for side in SIDES]
        for row in listed:
            with self.subTest(outside=row["outside_m"], share=row["share"]):
                self.assertEqual((row["points"], row["startings"], row["settled"]), (tool.MIRRORED, starts, starts))
                self.assertEqual(sum(count for count, _ in row["endings"]), starts)
                # The endings are listed closest first, and the first is the one taken.
                left_over = [left for _, left in row["endings"]]
                self.assertEqual(left_over, sorted(left_over))
                self.assertLess(row["apart_cm"]["median"], row["apart_cm"]["nine_in_ten"])
                for name, (right, left) in (("carried_file", carried), ("scan_roofs", roofs)):
                    told = row[name]
                    plain = [right[0], right[1], 2 * BOTH["long_axis"]["middle_across_m"] - right[2]]
                    for k, axis in enumerate(tool.AXES):
                        self.assertAlmostEqual(told["image_ahead_cm"][axis], 100 * (told["image"][k] - plain[k]), places=3)
                        self.assertAlmostEqual(told["left_from_image_cm"][axis], 100 * (left[k] - told["image"][k]), places=3)
                    self.assertAlmostEqual(told["apart_by_image_m"]["right_and_its_image"], far(right, told["image"]), places=5)
                    # What the image is forward of the plain one and what the left centre is forward of the image make up how far the left centre is forward of the right.
                    self.assertAlmostEqual(told["image_ahead_cm"]["along"] + told["left_from_image_cm"]["along"], 100 * (left[0] - right[0]), places=3)
        self.assertEqual(list(BOTH["mirrored_reach"]), ["carried_file", "scan_roofs"])
        for name, reach in BOTH["mirrored_reach"].items():
            self.assertEqual(reach, tool.reach_of(listed, name))
        self.assertEqual([len(row["endings"]) for row in listed], [1, 1, 2, 1, 2, 1])

    def test_no_width_found_is_near_the_joint_files(self) -> None:
        apart = BOTH["apart_m"]
        found = [apart["carried_file"], apart["carried_sockets"], apart["scan_roofs"], *apart["scan_roofs_tried"]]
        for reach in BOTH["mirrored_reach"].values():
            found += reach["apart_by_image_m"]
        self.assertGreater(min(found), apart["model_file"] + 0.09)
        self.assertLess(max(found) - min(found), 0.13)
        self.assertLess(apart["scan_roofs_tried"][0], apart["carried_file"])
        self.assertGreater(apart["scan_roofs_tried"][1], apart["carried_file"])

    def test_what_the_picture_tool_found_is_of_this_table(self) -> None:
        self.assertEqual(list(DRAWN), ["about", "version", "blender", "faults", "marks", "roof_faces", "model_points"])
        self.assertEqual((DRAWN["version"], DRAWN["faults"]), (MAIN["version"], 0))
        # From each side one roof's centre, its circle and the centre carried there, and from the front both sides'; the right centre's image wherever the left side shows;
        # on each view of the model the file's centre, the sphere's and its circle; and in the film two centres a side.
        self.assertEqual(DRAWN["marks"], (3 + 3 + 6) + 2 + 2 * 3 + 2 * 2)
        self.assertEqual(DRAWN["model_points"], {side: MODEL[side]["counted_of"] for side in SIDES})
        for side in SIDES:
            self.assertGreater(DRAWN["roof_faces"][side], 100)
        self.assertEqual(list(DRAWN["roof_faces"]), list(SIDES))


class PageTest(unittest.TestCase):
    def said(self, sentence: str, times: int = 1) -> None:
        self.assertEqual(PAGE.count(sentence), times, sentence)

    def setUp(self) -> None:
        self.apart = BOTH["apart_m"]
        self.off = {side: SCAN[side]["from_carried_file_cm"] for side in SIDES}
        self.carried = BOTH["mirrored_reach"]["carried_file"]
        self.roofs = BOTH["mirrored_reach"]["scan_roofs"]
        self.out = [-row["carried_file"]["left_from_image_cm"]["across"] for row in BOTH["mirrored"]]
        self.moved = {side: [row["from_used_cm"] for row in rows(side, "shifted")] for side in SIDES}
        self.model_moved = {side: list(MODEL[side]["as_the_scan_is_asked"]["shifted_cm"].values()) for side in SIDES}

    def test_the_title_states_the_tables_figures(self) -> None:
        low, high = self.apart["scan_roofs_tried"]
        self.assertEqual(
            PAGE.splitlines()[0],
            f"# Bones V13 · Spheres fitted to the roofs of the scanned hip's two sockets put its hip joints {self.apart['scan_roofs']:.2f} m apart,"
            f" between {low:.2f} m and {high:.2f} m over what was tried, where the hip join study carried them {self.apart['carried_file']:.3f} m apart"
            f" and the joint file has them {self.apart['model_file']:.3f} m apart;"
            f" the right roof's centre lies {self.off['right']['length']:.1f} cm from the centre carried there and the left's {self.off['left']['length']:.1f} cm",
        )

    def test_the_page_is_dated_and_says_what_it_is(self) -> None:
        self.assertEqual(PAGE.splitlines()[2], "29 December 2026 · Two published deposits, of two animals · Spheres fitted to sockets by a rule, nothing reshaped, nothing published · Specialist review pending")
        self.said(f"- NumPy, SciPy 1.18.1 and trimesh 5.2.6, Blender {DRAWN['blender'].split()[0]} LTS for the pictures, and ffmpeg for the film.")
        pinned = (ROOT / "tools" / "gator" / "requirements.txt").read_text(encoding="utf-8")
        for pin in ("scipy==1.18.1", "trimesh==5.2.6"):
            self.assertIn(pin, pinned)

    def test_the_question_and_the_result_state_the_tables_figures(self) -> None:
        low, high = self.apart["scan_roofs_tried"]
        self.said(f"They landed {self.apart['carried_file']:.3f} m apart, where the model's joint file has them {self.apart['model_file']:.3f} m apart, and the two studies after it walked the legs at that width.")
        self.said("That page says of the centres that nothing checks one against a socket.")
        self.assertIn("- **Nothing checks a centre against a socket.**", (ROOT / "docs" / "bones" / "v10" / "README.md").read_text(encoding="utf-8"))
        self.said(
            f"A sphere fitted to the right roof has its centre {self.off['right']['length']:.1f} cm from the centre carried there."
            f" A sphere fitted to the left roof has its centre {self.off['left']['length']:.1f} cm from the centre carried there,"
            f" {self.off['left']['across']:.1f} cm of that across the body and towards the middle."
            f" The two spheres' centres are {self.apart['scan_roofs']:.3f} m apart. Over every other way of asking that was tried they are between {low:.3f} m and {high:.3f} m apart."
        )
        # Across is towards the animal's right, so on the left side more of it is nearer the middle.
        self.assertGreater(self.off["left"]["across"], 0.0)
        self.assertGreater(SCAN["right"]["roof"]["centre"][2], SCAN["left"]["roof"]["centre"][2])
        every, model = self.moved["right"] + self.moved["left"], self.model_moved["right"] + self.model_moved["left"]
        self.said(
            f"With the carried part moved 3 cm, the sphere's centre moves between {min(every):.1f} cm and {max(every):.1f} cm."
            f" The same test on the model's own ilium, where the answer is known, moves the centre between {min(model):.1f} cm and {max(model):.1f} cm."
        )
        self.assertEqual(tool.SHIFT, 0.03)
        self.said(f"puts the right carried centre's image {span(self.carried['left_from_image_cm'], 1, 'cm')} from the left carried centre.")
        ahead = JOIN["both"]["sides_differ"]["along_cm"]
        self.said(
            f"That page found the left centre {ahead:.1f} cm further forward than the right one. Of that, the scan's own two sides account for {span(self.carried['image_ahead_cm'], 1, 'cm')}."
            f" The other {span(self.carried['left_ahead_of_image_cm'], 1, 'cm')} is not in the scan:"
        )
        self.assertIn(f"The left centre lands {ahead:.1f} cm further forward than the right one", (ROOT / "docs" / "bones" / "v10" / "README.md").read_text(encoding="utf-8"))
        self.said(f"The left carried centre is also {span(self.out, 1, 'cm')} further out than the right one's image, which is the way the left roof's sphere differs from it too.")
        right = [row["carried_file"]["apart_by_image_m"]["right_and_its_image"] for row in BOTH["mirrored"]]
        left = [row["carried_file"]["apart_by_image_m"]["left_and_its_image"] for row in BOTH["mirrored"]]
        self.said(f"By that test the right centre and its image are {span(right, 2, 'm')} apart and the left centre and its image {span(left, 2, 'm')}.")

    def test_what_the_result_says_of_the_width_is_what_the_table_holds(self) -> None:
        every = [*self.apart["scan_roofs_tried"], self.apart["scan_roofs"], self.apart["carried_file"], self.apart["carried_sockets"], *self.carried["apart_by_image_m"], *self.roofs["apart_by_image_m"]]
        self.said(f"Every width found lies between {min(every):.2f} m and {max(every):.2f} m, and none is near the joint file's {self.apart['model_file']:.3f} m.")
        self.said(f"Nothing here shows {self.apart['carried_file']:.3f} m to be wrong, and nothing confirms it closer than about 4 cm.")
        free = [row[name]["apart_by_image_m"]["right_and_its_image"] for row in BOTH["mirrored"] for name in ("carried_file", "scan_roofs")]
        self.said(f"The measures that do not rest on the left placing put the width between {min(free):.2f} m and {max(free):.2f} m.")
        self.said(f"The measures that do not rest on the left placing, the right centre with its image and the right roof with its image, give {span(free, 2, 'm')}.")
        # About 4 cm: what the left roof's centre lies from the carried one, and half of what the widths found span.
        self.assertAlmostEqual(self.off["left"]["length"], 4.0, delta=1.0)
        self.assertGreater(100 * (max(every) - min(every)) / 2, 4.0)
        own = [MODEL[side]["from_file_cm"] for side in SIDES]
        self.said(f"The joint file's right hip centre lies {own[0]['length']:.1f} cm from the centre of the sphere fitted to its own socket's wall, and the left {own[1]['length']:.1f} cm, each behind it.")
        for one in own:
            self.assertGreater(one["along"], 0.7 * one["length"])

    def test_what_is_measured_is_told_as_the_plan_has_it(self) -> None:
        self.said(f"looks out in {PLAN['directions']:,} directions spread evenly. In each direction it takes the nearest point of the ilium, pubis or ischium within {PLAN['reach_m']:.2f} m.")
        self.said("A sphere is fitted to those points, the fifth of them that lie furthest from it are left out, and it is fitted again until the same points are left out twice.")
        self.assertAlmostEqual(1 - PLAN["share"], 1 / 5)
        self.said("and so on until the centre moves less than a millimetre.")
        self.assertEqual(PLAN["still_m"], 0.001)
        self.said(f"the scan's points within {100 * PLAN['near_m']:.0f} cm of it are taken, and a sphere is fitted to those the same way.")
        self.said("In a first trial, which is not in the table, the two centres found that way came out between 0.23 m and 0.31 m apart depending on how it was asked.")
        self.said("Lengths along the body are forward, up is up, and across is towards the animal's right.")
        self.assertEqual(tool.AXES, ("along", "up", "across"))

    def test_every_row_of_the_models_table_is_what_the_table_holds(self) -> None:
        right, left = (MODEL[side] for side in SIDES)
        for name, form in (
            ("Points seen within 0.30 m", lambda told: f"{told['points']:,}"),
            ("Points counted", lambda told: f"{told['counted']:,}"),
            ("of the ilium", lambda told: f"{told['counted_of']['ilium']:,}"),
            ("of the ischium", lambda told: f"{told['counted_of']['ischium']:,}"),
            ("of the pubis", lambda told: f"{told['counted_of']['pubis']:,}"),
            ("Share of all directions the counted wall fills", lambda told: f"{told['covered']:.2f}"),
            ("Sphere's radius", lambda told: f"{told['radius_m']:.3f} m"),
            ("Counted points from the sphere, median", lambda told: f"{told['off_cm']['median']:.2f} cm"),
            ("Counted points from the sphere, at most", lambda told: f"{told['off_cm']['most']:.2f} cm"),
            ("Sphere's centre from the file's centre", lambda told: f"{told['from_file_cm']['length']:.2f} cm"),
            ("forward", lambda told: f"{signed(told['from_file_cm']['along'])} cm"),
            ("up", lambda told: f"{signed(told['from_file_cm']['up'])} cm"),
            ("across", lambda told: f"{signed(told['from_file_cm']['across'])} cm"),
        ):
            self.assertIn(f"\n| {name} | {form(right)} | {form(left)} |\n", PAGE, name)
        self.said(f"Each search settles in {right['turns']} turns.")
        self.assertEqual(left["turns"], right["turns"])
        self.said(f"Once settled the centre still strays by {right['strays_cm']:.2f} cm on the right and {left['strays_cm']:.2f} cm on the left over ten more turns")
        self.said(f"The two sphere centres are {self.apart['model_sockets']:.3f} m apart, and the file's two centres {self.apart['model_file']:.3f} m.")
        self.said(f"the centre furthest from the one used is {right['farthest_cm']:.2f} cm away on the right and {left['farthest_cm']:.2f} cm on the left.")
        self.said("With shares of 0.6, 0.7 and 0.9 and reaches of 0.25 m and 0.35 m every search settles")
        self.said(f"as trimesh's own routine fits one, has its centre {right['squares_cm']:.2f} cm and {left['squares_cm']:.2f} cm away.")
        self.said(f"The ilium's points alone give a centre {right['ilium_alone']['from_whole_cm']['length']:.2f} cm and {left['ilium_alone']['from_whole_cm']['length']:.2f} cm away.")
        every = left["every_point_counted"]
        self.said(f"On the right the place runs off until it sees no wall. On the left it settles {every['from_used_cm']:.1f} cm away on a sphere of radius {every['radius_m']:.3f} m.")
        nearest = [MODEL[side]["nearest_cm_of"]["pubis"] for side in SIDES]
        self.said(
            f"The pubis gives no counted point on either side. The file's centre sees {right['seen_of']['pubis']} points of it on the right and {left['seen_of']['pubis']} on the left,"
            f" and the nearest of them to the sphere is {min(nearest):.1f} cm from it. It is one mesh for both sides in the deposit."
        )
        self.assertEqual(f"{min(nearest):.1f}", f"{max(nearest):.1f}")
        self.assertEqual(tool.SIDES["right"].bones()[1], tool.SIDES["left"].bones()[1])

    def test_every_row_of_the_scans_table_is_what_the_table_holds(self) -> None:
        right, left = (SCAN[side] for side in SIDES)
        for name, form in (
            ("Scan points within 2 cm of the carried part", lambda told: f"{told['roof']['points']:,}"),
            ("Points counted", lambda told: f"{told['roof']['counted']:,}"),
            ("Share of all directions the counted roof fills", lambda told: f"{told['roof']['covered']:.2f}"),
            ("Sphere's radius", lambda told: f"{told['roof']['radius_m']:.3f} m"),
            ("Counted points from the sphere, median", lambda told: f"{told['roof']['off_cm']['median']:.2f} cm"),
            ("Sphere's centre from the carried file centre", lambda told: f"{told['from_carried_file_cm']['length']:.2f} cm"),
            ("forward", lambda told: f"{signed(told['from_carried_file_cm']['along'])} cm"),
            ("up", lambda told: f"{signed(told['from_carried_file_cm']['up'])} cm"),
            ("across", lambda told: f"{signed(told['from_carried_file_cm']['across'])} cm"),
            ("Sphere's centre from the carried socket centre", lambda told: f"{told['from_carried_socket_cm']['length']:.2f} cm"),
        ):
            self.assertIn(f"\n| {name} | {form(right)} | {form(left)} |\n", PAGE, name)
        for told in (right, left):
            self.assertLess(told["from_carried_socket_cm"]["length"], told["from_carried_file_cm"]["length"])
        self.said("On each side the roof's centre is nearer to it than to the file's centre")
        self.said(
            f"The right roof's centre is {right['from_carried_file_cm']['across']:.1f} cm further out than the centre carried there."
            f" The left roof's centre is {left['from_carried_file_cm']['across']:.1f} cm nearer the middle than the centre carried there."
        )
        self.assertGreater(right["from_carried_file_cm"]["across"], 0.0)
        self.said(
            f"The right roof fills {right['roof']['covered']:.2f} of all directions and the left {left['roof']['covered']:.2f},"
            f" where the model's whole walls fill {MODEL['right']['covered']:.2f} and {MODEL['left']['covered']:.2f}."
        )
        self.said(
            f"The two roof centres are {self.apart['scan_roofs']:.3f} m apart: {BOTH['across_m']:.3f} m across the body, with the left one {BOTH['left_ahead_cm']:.1f} cm further forward"
            f" and {BOTH['left_higher_cm']:.1f} cm higher. The place midway between them is {BOTH['midway_from_middle_cm']:.1f} cm to the right of the middle of the scan."
            f" The line between them is {BOTH['off_square_deg']['scan_roofs']:.1f}° from square to the long axis of the scan's own vertebrae,"
            f" where the line between the carried centres is {BOTH['off_square_deg']['carried_file']:.1f}°."
        )
        self.assertGreater(BOTH["midway_from_middle_cm"], 0.0)

    def test_how_well_a_roof_fixes_a_centre_is_told_as_the_table_has_it(self) -> None:
        right, left = (SCAN[side]["farthest_cm"] for side in SIDES)
        for name, kind in (
            ("Share of points counted: 0.6, 0.7, 0.9 or all", "share"),
            ("Points within 1 cm or 3 cm of the carried part", "near"),
            ("An eighth of the roof left out, each in turn", "without"),
            ("The carried part moved 3 cm, each of six ways", "shifted"),
        ):
            self.assertIn(f"\n| {name} | {right[kind]:.2f} cm | {left[kind]:.2f} cm |\n", PAGE, name)
        self.assertEqual(PLAN["wedges"], 8)
        radii = {side: [row["radius_m"] for row in SCAN[side]["tried"]] for side in SIDES}
        low, high = self.apart["scan_roofs_tried"]
        self.said(
            f"Over all of it the sphere's radius runs from {min(radii['right']):.3f} m to {max(radii['right']):.3f} m on the right and from {min(radii['left']):.3f} m to {max(radii['left']):.3f} m on the left,"
            f" and the distance between the two centres from {low:.3f} m to {high:.3f} m."
        )
        self.said(f"Moved 3 cm, the right centre follows by {span(self.moved['right'], 1, 'cm')} and the left by {span(self.moved['left'], 1, 'cm')}. That is most of the way the part was moved, or further")
        for side in SIDES:
            self.assertGreater(min(SCAN[side]["follows"].values()), 0.75)
        self.said(f"moves the centre by {span(self.model_moved['right'], 1, 'cm')} on the right and {span(self.model_moved['left'], 1, 'cm')} on the left.")
        self.said("There the centre holds when the part is moved outward, moves about half as far as the part when it is moved up or down, and follows it when it is moved inward or along the body.")
        for side, outward, inward in (("right", "+across", "-across"), ("left", "-across", "+across")):
            follows = MODEL[side]["as_the_scan_is_asked"]["follows"]
            self.assertLess(follows[outward], 0.25)
            for way in ("-up", "+up"):
                self.assertAlmostEqual(follows[way], 0.5, delta=0.1)
            for way in (inward, "-along", "+along"):
                self.assertGreater(follows[way], 0.85)
        self.said(
            f"The right roof's centre lies {self.off['right']['length']:.1f} cm from the carried centre and the left's {self.off['left']['length']:.1f} cm,"
            " and on each side the tests move the centre that far or further."
            f" What the left roof adds is a direction: {self.off['left']['across']:.1f} cm of its {self.off['left']['length']:.1f} cm is across the body."
        )
        for side in SIDES:
            self.assertGreater(max(SCAN[side]["farthest_cm"].values()), self.off[side]["length"])
            self.assertGreaterEqual(round(max(SCAN[side]["farthest_cm"][kind] for kind in ("share", "near", "without")), 1), round(self.off[side]["length"], 1) - 0.1)

    def test_what_the_page_says_of_the_two_sides_is_what_the_table_holds(self) -> None:
        listed = BOTH["mirrored"]
        starts = listed[0]["startings"]
        self.said(f"with a side beginning at the middle, 0.08 m from it and 0.12 m from it, and with shares of 0.6 and 0.8 of the points counted, each from {starts} startings. All {len(listed) * starts} settle.")
        self.assertEqual(sum(row["settled"] for row in listed), len(listed) * starts)
        two = [[count for count, _ in row["endings"]] for row in listed if len(row["endings"]) == 2]
        self.said(f"With the share at 0.8 all {starts} startings end at one placing each time.")
        self.said("With the share at 0.6 and the side beginning away from the middle they end at two,")
        self.assertEqual((tool.MIRROR_KEEPS, tool.OUTSIDE), ((0.6, 0.8), (0.0, 0.08, 0.12)))
        self.said(f"they end at two, {two[0][0]} and {two[0][1]} in one case and {two[1][0]} and {two[1][1]} in the other, and the closer is taken.")
        for row in listed:
            self.assertEqual(len(row["endings"]) == 2, row["share"] == 0.6 and row["outside_m"] > 0.0)
        self.said(
            f"Half of the counted points end within {span((row['apart_cm']['median'] for row in listed), 1, 'cm')} of the left side"
            f" and nine in ten within {span((row['apart_cm']['nine_in_ten'] for row in listed), 1, 'cm')}."
        )

        def of(name: str, which: str) -> list[float]:
            return [row[name]["apart_by_image_m"][which] for row in listed]

        for name, figures in (
            ("The right carried centre's image lands forward of its plain mirror image by", span(self.carried["image_ahead_cm"], 1, "cm")),
            ("The left carried centre is forward of that image by", span(self.carried["left_ahead_of_image_cm"], 1, "cm")),
            ("The left carried centre is from that image, in all", span(self.carried["left_from_image_cm"], 1, "cm")),
            ("The right carried centre and its image are apart", span(of("carried_file", "right_and_its_image"), 3, "m")),
            ("The left carried centre and its image on the right side are apart", span(of("carried_file", "left_and_its_image"), 3, "m")),
            ("The right roof's centre and its image are apart", span(of("scan_roofs", "right_and_its_image"), 3, "m")),
            ("The left roof's centre and its image on the right side are apart", span(of("scan_roofs", "left_and_its_image"), 3, "m")),
        ):
            self.assertIn(f"\n| {name} | {figures} |\n", PAGE, name)
        differ = JOIN["both"]["sides_differ"]
        self.said(f"The first two rows add up to the {differ['along_cm']:.1f} cm by which [Bones V10](../v10/README.md) found the left centre forward of the right.")
        self.said(f"The scan's left side does sit forward of its right, by {span(self.carried['image_ahead_cm'], 1, 'cm')} at the socket.")
        self.said("The right ilium can be laid 3.1 cm away with almost as close a fit.")
        self.assertIn("3.1 cm away by where the hip centre goes, that is almost as close", (ROOT / "docs" / "bones" / "v10" / "README.md").read_text(encoding="utf-8"))
        own = JOIN["both"]["model_sides"]
        self.said(f"And the model's left centre lies {own['left_centre_from_right_mirrored_cm']:.1f} cm from where its right centre's mirror image would be against the two ilia, which are mirror images of each other.")
        self.assertLess(own["left_ilium_from_right_mirrored_mm"], 0.001)
        self.said("This study does not say how much is which.")
        self.said(
            f"The left carried centre is also {span(self.out, 1, 'cm')} further out than the right one's image. [Bones V10](../v10/README.md) had the same from the plain middle of the scan,"
            f" with the right centre {differ['from_the_middle_cm']['right']:.1f} cm from it and the left {differ['from_the_middle_cm']['left']:.1f} cm."
            f" That agrees with the left roof, whose sphere puts its centre {self.off['left']['across']:.1f} cm nearer the middle than the carried centre."
        )
        self.assertGreater(min(self.out), 0.0)
        self.said("The roof and the mirror are not the same test: one uses the left placing and the other does not.")

    def test_every_row_of_the_table_of_widths_is_what_the_table_holds(self) -> None:
        low, high = self.apart["scan_roofs_tried"]
        for name, figure in (
            ("The joint file", f"{self.apart['model_file']:.3f} m"),
            ("Spheres fitted to the model's own sockets", f"{self.apart['model_sockets']:.3f} m"),
            ("The file's centres carried to the scan, [Bones V10](../v10/README.md)", f"{self.apart['carried_file']:.3f} m"),
            ("The model's sphere centres carried the same way", f"{self.apart['carried_sockets']:.3f} m"),
            ("Spheres fitted to the scan's roofs", f"{self.apart['scan_roofs']:.3f} m"),
            ("The same, over everything tried", f"{low:.3f} m to {high:.3f} m"),
            ("A carried centre and its image by the scan's own symmetry", span(self.carried["apart_by_image_m"], 3, "m")),
            ("A roof centre and its image", span(self.roofs["apart_by_image_m"], 3, "m")),
        ):
            self.assertIn(f"\n| {name} | {figure} |\n", PAGE, name)
        self.said(f"Nothing puts the scanned hip's joints anywhere near {self.apart['model_file']:.3f} m apart. The width carried, {self.apart['carried_file']:.3f} m, is inside what was found and towards its upper end.")
        every = [low, high, *self.carried["apart_by_image_m"], *self.roofs["apart_by_image_m"]]
        self.assertGreater(self.apart["carried_file"], (min(every) + max(every)) / 2)
        self.assertLess(self.apart["carried_file"], max(every))
        self.said(f"found that with the hips {self.apart['carried_file']:.3f} m apart and the feet under them the two metatarsi stand 0.004 m apart sideways.")
        self.assertIn("the two metatarsi are 0.004 m apart sideways", (ROOT / "docs" / "bones" / "v12" / "README.md").read_text(encoding="utf-8"))
        self.said("A width known no closer than about 4 cm cannot hold a clearance of 0.004 m. That finding stands for a hip 0.378 m wide and says nothing firm of this one.")

    def test_what_the_page_says_of_its_checks_is_what_the_tools_do(self) -> None:
        faces = DRAWN["roof_faces"]
        self.said(f"that each of {DRAWN['marks']} marks stands where the table has it")
        self.said(f"that the faces coloured on each roof are as many as were counted, {faces['right']:,} on the right and {faces['left']:,} on the left,")
        self.said("It found no fault.")
        self.assertEqual(DRAWN["faults"], 0)
        self.said("A film of eight seconds turns the scanned hip once round with both circles and their centres on it. It is written under `build/` and is not in the repository.")
        drawn = (ROOT / "tools" / "bones_socket_view.py").read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--seconds", type=float, default=8.0', drawn)
        self.said("and spoils it eleven ways to see each noticed.")
        for spoiled in (
            '"a roof\'s centre moved"',
            '"a circle made wider"',
            '"two roofs in each other\'s colour"',
            '"a counted face missing"',
            '"a bone moved under its marks"',
            '"a face gone from the bone"',
            '"a model\'s centre moved"',
            '"a model\'s circle made wider"',
            '"a counted point of the model not marked"',
            '"a centre tried not marked"',
            '"a centre moved in the film"',
        ):
            self.assertIn(spoiled, drawn)
        self.said("and unless the centre it carries lands within half a millimetre of the one that study's table gives.")
        self.assertEqual(tool.SAME, 5e-4)
        squares = [MAIN[part][side]["squares_cm"] for part in ("model", "scan") for side in SIDES]
        self.said(f"A sphere fitted by distances and one fitted by their squares differ by {span(squares, 2, 'cm')} in their centres, on the model and on the scan.")
        self.said("A made-up socket in two halves gives its centre back from a place put 2 cm off it.")
        self.said("is found to be so, to within a quarter of a centimetre, by the same mirror test.")
        self.said("and `just bones-socket --verify` runs the study again and fails unless it finds the table saved.")
        self.said("The first asks the sockets and the roofs, which took about two and a half minutes here, and writes the table here and the points counted under `build/`.")

    def test_each_work_is_named_by_its_authors_and_year_and_linked_by_its_own_number(self) -> None:
        for name, number in WORKS.items():
            self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", PAGE, name)
        self.assertEqual(sorted(set(re.findall(r"https://doi\.org/([^)\s]+)", PAGE))), sorted(WORKS.values()))
        self.assertEqual(WORKS["Hutchinson, Delp, Anderson and Blemker (2017)"], MAIN["source"]["leg"]["doi"])
        self.assertEqual(WORKS["van Bijlert, van Soest and Schulp (2021)"], MAIN["source"]["tail"]["doi"])
        self.said('They pick the patch\'s polygons by hand and call that "a subjective step in the process". It was read for this study in passages and not whole.')
        self.said("Nothing of theirs is used but the idea: the rule that picks the wall here is this study's own, and so is every test of it.")
        self.said("Of that work only the abstract was read, and no script or figure of it is used.")
        self.said("only its abstract was read. It reports that the very largest saurischians have bony hip joints that do not fit each other")
        self.said("of which only the record was found. The paper was not read.")
        self.said("No work on measuring a bone's two sides against each other was read.")
        self.said("- How the leg model's authors placed its hip joint centres was not read.")
        self.assertEqual(re.findall(r"(?m)^(\d+)\. \*\*", PAGE), ["1", "2", "3"])
        loaded = (ROOT / "tools" / "bones" / "socket.py").read_text(encoding="utf-8")
        for said in ("Gatesy and others (2022) was read in passages.", "González (2010)"):
            self.assertIn(said, loaded)
        credit = next(line for line in (ROOT / "CREDITS.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v13/README.md" in line)
        for name, number in list(WORKS.items())[:4]:
            self.assertIn(f"{name}, [doi:{number}](https://doi.org/{number})", credit)
        for part in (
            "adapt the leg model of Hutchinson, Delp, Anderson and Blemker (2017) and the scan of van Bijlert, van Soest and Schulp (2021), each credited as above and on the same terms",
            "the leg deposit's DOI record gives CC BY 4.0 and its figshare record states no licence",
            "whose paper was read in passages; the rule that picks the wall is this study's own",
            "were read by their abstracts only",
            "only the record was found",
            "No code, figure or data of any of them is used or copied.",
            "The bones are of two animals and no endorsement by any of these authors is implied.",
            "The film stays under `build/`, outside the repository.",
        ):
            self.assertIn(part, credit)

    def test_the_page_says_whose_bones_these_are_and_on_what_terms(self) -> None:
        self.said("the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.")
        self.said("the hip of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and its figshare record.")
        self.said("- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.")
        licence = MAIN["source"]["leg"]["licence"]
        self.assertEqual((licence["datacite"], licence["figshare"], licence["readme"]), ("CC-BY-4.0", "none stated", "none stated"))
        other = MAIN["source"]["tail"]["licence"]
        self.assertEqual((other["datacite"], other["figshare"]), ("CC-BY-4.0", "CC BY 4.0"))
        self.said("Nothing was downloaded or installed for this study. The works were read on Europe PMC and their records on Crossref.")
        self.said("No archive and no bone from one is in the repository.")
        notes = (ROOT / "REUSE.toml").read_text(encoding="utf-8")
        at = notes.index('path = ["docs/bones/v13/*.json", "docs/bones/v13/*.webp"]')
        block = notes[at : notes.index("\n\n", at)]
        self.assertIn("2017 John Hutchinson, Scott Delp, F. Clay Anderson and Silvia S. Blemker", block)
        self.assertIn("2021 Pasha A. van Bijlert, A. J. 'Knoek' van Soest and Anne S. Schulp", block)
        self.assertIn('SPDX-License-Identifier = "CC-BY-4.0"', block)

    def test_the_page_says_what_its_figures_are_not(self) -> None:
        for sentence in (
            "Neither carried centre is shown to be misplaced, and a roof cannot say where a centre is closer than a few centimetres.",
            "A roof alone does not fix a centre closer than a few centimetres.",
            "so the answer leans on the placing it is meant to check.",
            "These are the bones of two animals, a sphere fitted to bone leaves out the cartilage that lined the socket, and which points count as a socket's wall is decided by this study's rule and not by someone who knows these bones.",
            "There the wall is picked out by hand. Here nobody picks, so a rule does.",
            "so the sphere corrects nothing: its centre goes where the part goes.",
            "So neither roof shows its carried centre to be wrong.",
            "The right roof is the weaker measure.",
            "- **Two animals.**",
            "- **A roof and no more.**",
            "- **The answer leans on the placing it checks.**",
            "Only the mirror test is free of the left placing, and it rests on the right one.",
            "- **Bone, not joint.** There is no cartilage here.",
            "- **A socket that is no sphere.**",
            "Nothing here says a sphere is the right shape to fit.",
            "- **The rule's choices.**",
            "- **The middle of the scan is a choice.**",
            "- **The scan's own shape.**",
            "Nothing here says which.",
            "- **No femur.**",
            "- **What rests on 0.378 m.**",
            "Their figures stand for that width and were not run again at another.",
            "- **Works read in passages or by their abstracts**, as above, and how the model's authors placed their centres was not read.",
            "- **Not joined to the adult.** The adult's rig of 84 bones is untouched.",
            "- **Found by a rule, and nobody who knows these bones has looked.**",
            "- **Not reviewed by a specialist.**",
        ):
            self.said(sentence)
        self.said("With no points left out the rule fails.", 2)
        self.said(f"It fills {SCAN['right']['roof']['covered']:.2f} of all directions on the right and {SCAN['left']['roof']['covered']:.2f} on the left.")
        medians = [MAIN[part][side][key]["off_cm"]["median"] if key else MAIN[part][side]["off_cm"]["median"] for part, key in (("model", ""), ("scan", "roof")) for side in SIDES]
        most = [MODEL[side]["off_cm"]["most"] for side in SIDES] + [SCAN[side]["roof"]["off_cm"]["most"] for side in SIDES]
        self.said(f"The counted points lie {max(medians):.1f} cm from their spheres at the median and up to {max(most):.1f} cm.")
        self.assertEqual(f"{min(medians):.1f}", f"{max(medians):.1f}")
        self.said(f"{PLAN['directions']:,} directions, a reach of {PLAN['reach_m']:.2f} m, a share of {PLAN['share']}, a distance of {100 * PLAN['near_m']:.0f} cm, and a place that stays when it moves less than a millimetre are this study's.")

    def test_the_pictures_the_page_shows_are_saved_beside_it_and_the_film_stays_out(self) -> None:
        shown = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", PAGE)
        self.assertEqual(shown, ["socket.webp", "model.webp"])
        self.assertEqual(sorted(path.name for path in FOLDER.iterdir()), ["README.md", "drawn.json", "model.webp", "socket.json", "socket.webp"])
        for name in shown:
            self.assertEqual((FOLDER / name).read_bytes()[8:12], b"WEBP")
        self.said("From the front both circles are seen at once, the left one nearer the middle than its dark dot.")
        self.said("with a circle for the sphere fitted to them, a small coloured dot at its centre and a dark dot close beside it for the centre the file gives.](model.webp)")
        self.said("The repository holds the numbers and the two pictures.")

    def test_what_the_page_says_of_the_made_up_hip_is_what_its_test_makes(self) -> None:
        tests = (ROOT / "tests" / "test_bones_socket.py").read_text(encoding="utf-8")
        self.assertIn("\nMOVED = np.array([0.03, 0.01, 0.0])\n", tests)
        self.assertIn('self.assertLess(made_["left_from_image_cm"]["length"], 0.25)', tests)
        self.said(
            "- **Against a made-up hip.** A hip whose left side is its right side's mirror image moved 3 cm forward and 1 cm up is found to be so,"
            " to within a quarter of a centimetre, by the same mirror test."
        )
        self.said(f"so a part carried {100 * tool.SHIFT:.0f} cm wrong brings other points and another sphere.")
        self.said("- **Two animals.** The legs and their joint centres are of MOR 555 and the hip of RGM.792000, with elements of BHI 3033 that the mesh does not mark.")

    def test_the_tests_the_page_counts_are_the_tests_there_are(self) -> None:
        tests = ROOT / "tests"
        own = (tests / "test_bones_socket.py").read_text(encoding="utf-8")
        saved = len(re.findall(r"\n    def test_", (tests / "test_bones_socket_saved.py").read_text(encoding="utf-8")))
        groups = {name: len(re.findall(r"\n    def test_", body)) for name, body in re.findall(r"\nclass (\w+)\(unittest\.TestCase\):(.*?)(?=\nclass |\Z)", own, flags=re.DOTALL)}
        self.assertEqual(list(groups), ["Directions", "Seen", "Spheres", "Walls", "Parts", "Told", "Model", "Placed", "Scan", "Sides", "Mirrored", "Study", "Main"])
        self.said(f"tests, {sum(groups.values()) + saved} of them new.")
        self.said(f"{sum(groups[name] for name in ('Directions', 'Seen', 'Spheres', 'Walls'))} are arithmetic on made-up sockets:")
        self.said(f"{groups['Parts']} take the points under a part, cut a part into wedges and mirror points.")
        self.said(f"{sum(groups[name] for name in ('Told', 'Model', 'Placed', 'Scan', 'Sides'))} run the tool's steps on a made-up model and a made-up hip whose spheres are known:")
        self.said(f"{groups['Mirrored']} lay a mirrored side on the other. {groups['Study']} run the whole study on the made-up animal and {groups['Main']} run the tool as it is called:")
        self.said(f"{saved} read the saved tables and assert them against the tables of the studies before")
        self.said("It spoils eleven scenes now where it spoiled seven, and notices all 17.")

    def test_every_link_of_the_page_leads_somewhere(self) -> None:
        for target in re.findall(r"\]\(([^)]+)\)", PAGE):
            if not target.startswith(("https://", "#")):
                self.assertTrue((FOLDER / target).exists(), target)
        # A study named in a link is the study the link leads to.
        named = re.findall(r"\[Bones V(\d+)[^\]]*\]\(\.\./v(\d+)/README\.md\)", PAGE)
        self.assertGreater(len(named), 10)
        for said, led in named:
            self.assertEqual(said, led)
        self.assertEqual(len(named), PAGE.count("[Bones V"))
        self.assertIn("\n## The technique and where it comes from\n", PAGE)
        self.said("[The technique](#the-technique-and-where-it-comes-from)")

    def test_the_commands_the_page_gives_are_recipes(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn("\nbones-socket *FLAGS:\n    {{ PYTHON }} -I tools/bones_socket.py {{ FLAGS }}\n", recipes)
        self.assertIn("\nbones-socket-view *FLAGS:\n    {{ HEADLESS }} tools/bones_socket_view.py -- {{ FLAGS }}\n", recipes)
        self.assertIn("\nbones-socket-check:\n    {{ HEADLESS }} tools/bones_socket_view.py -- --self-test\n", recipes)
        commands = re.findall(r"```bash\n(.+?)\n```", PAGE, flags=re.DOTALL)
        self.assertEqual(commands, ["just bones-socket", "just bones-socket-view --publish docs/bones/v13 --film"])
        for name in re.findall(r"`just ([a-z-]+)", PAGE):
            self.assertRegex(recipes, rf"(?m)^{name}[ :]")
        self.said("With `--verify` it writes nothing and fails unless the table is the saved one.")
        self.said(f'`just bones "path/to/{MAIN["source"]["leg"]["file"]}" path/to/{MAIN["source"]["tail"]["file"]} --build build/bones/v1`')
        self.said("and the ilia laid by `just bones-hip-join`, as [Bones V10](../v10/README.md) gives it.")
        steps = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn('run: just BLENDER="$HOME/blender/blender" bones-socket-check\n', steps)

    def test_the_tools_are_checked_and_the_picture_tool_reads_what_the_tool_writes(self) -> None:
        checked = (ROOT / "mypy.ini").read_text(encoding="utf-8")
        for name in ("tools/bones/socket.py", "tools/bones_socket.py"):
            self.assertIn(name, checked)
        drawn = (ROOT / "tools" / "bones_socket_view.py").read_text(encoding="utf-8")
        root = Path(tool.__file__).resolve().parents[1]
        self.assertIn('SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"', drawn)
        self.assertIn('KEPT = ROOT / "build" / "bones" / "v13" / "socket.npz"', drawn)
        self.assertIn('TABLES = ROOT / "docs" / "bones" / "v13"', drawn)
        self.assertEqual((tool.OUT, tool.KEPT, tool.SHAPES), (root / "docs" / "bones" / "v13" / "socket.json", root / "build" / "bones" / "v13" / "socket.npz", root / "build" / "bones" / "v1" / "bones.npz"))
        self.assertEqual(tool.JOINED, root / "build" / "bones" / "v10" / "joined.npz")
        # The picture tool is given to Blender, which has no SciPy, so it may read no module that reads one when it is loaded.
        for line in drawn.splitlines():
            if line.startswith(("import ", "from ")):
                self.assertNotRegex(line, r"scipy|trimesh|bones_socket\b|bones\.socket|bones\.fit|bones_hip_join\b")

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        low, high = self.apart["scan_roofs_tried"]
        readme = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v13/README.md" in line)
        for figure in (
            f"put its hip joints {self.apart['scan_roofs']:.2f} m apart, and between {low:.2f} m and {high:.2f} m over what was tried",
            f"where the centres carried there are {self.apart['carried_file']:.3f} m apart and the joint file's {self.apart['model_file']:.3f} m",
            f"The right roof's centre lies {self.off['right']['length']:.1f} cm from the centre carried there and the left's {self.off['left']['length']:.1f} cm, {self.off['left']['across']:.1f} cm of it towards the middle.",
            f"finds the two carried centres {span(self.carried['left_from_image_cm'], 1, 'cm')} out of step with the scan's own two sides.",
            f"Nothing shows {self.apart['carried_file']:.3f} m to be wrong and nothing confirms it closer than about 4 cm",
        ):
            self.assertIn(figure, readme)
        roadmap = next(line for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines() if "docs/bones/v13/README.md" in line)
        every, model = self.moved["right"] + self.moved["left"], self.model_moved["right"] + self.model_moved["left"]
        widths = [low, high, self.apart["scan_roofs"], self.apart["carried_file"], self.apart["carried_sockets"], *self.carried["apart_by_image_m"], *self.roofs["apart_by_image_m"]]
        for figure in (
            "**Whether the carried hip joint centres sit in the scanned hip's own sockets, 29 December 2026**",
            f"where they land {self.apart['carried_file']:.3f} m apart",
            f"the nearest point in each of {PLAN['directions']:,} directions is taken",
            f"the joint file's centres lie {MODEL['right']['from_file_cm']['length']:.1f} cm and {MODEL['left']['from_file_cm']['length']:.1f} cm from the centres of the spheres fitted to their sockets",
            f"the scan's points within {100 * PLAN['near_m']:.0f} cm of the model's own roof as it was carried",
            f"The right roof's centre lies {self.off['right']['length']:.1f} cm from the centre carried there and the left's {self.off['left']['length']:.1f} cm, {self.off['left']['across']:.1f} cm of that towards the middle",
            f"and the two are {self.apart['scan_roofs']:.3f} m apart, between {low:.3f} m and {high:.3f} m over every other share, distance, shift of the part and wedge left out that was tried",
            f"With the carried part moved 3 cm the centre follows by {min(every):.1f} cm to {max(every):.1f} cm",
            f"the same test moves the centre {min(model):.1f} cm to {max(model):.1f} cm",
            f"puts the right carried centre's image {span(self.carried['left_from_image_cm'], 1, 'cm')} from the left carried centre",
            f"of the {JOIN['both']['sides_differ']['along_cm']:.1f} cm by which the left centre lay forward of the right, the scan's own two sides account for {span(self.carried['image_ahead_cm'], 1, 'cm')}",
            f"Every width found lies between {min(widths):.2f} m and {max(widths):.2f} m and none near the joint file's {self.apart['model_file']:.3f} m",
            f"nothing shows {self.apart['carried_file']:.3f} m to be wrong and nothing confirms it closer than about 4 cm, which is more than the 0.004 m",
        ):
            self.assertIn(figure, roadmap)
        before = (ROOT / "docs" / "bones" / "v10" / "README.md").read_text(encoding="utf-8")
        self.assertIn("[Bones V13](../v13/README.md) has since fitted spheres to the roofs of the scanned hip's sockets and set the carried centres against them.", before)
        self.said("[Bones V10](../v10/README.md)'s page gained one sentence that points here from the limit this study takes up. No tool of a study before was changed.")


if __name__ == "__main__":
    unittest.main()
