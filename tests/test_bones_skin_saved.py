"""The saved table of the adult's skin on the published leg bones, and what the pages say of it.

No deposit and no study is read and nothing is hung: the table is held to
itself, to the tables of the studies it reads, and to the pages that tell
of it.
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

import bones_skin as tool

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v16"
# How closely a number written with six figures agrees with one worked out again from others written so.
CLOSE = 2e-5
SEGMENTS = [f"{part}.{side}" for side in tool.SIDES for part in tool.PARTS]


def read(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return found


def said(page: str) -> str:
    """A page as one run of words, with its marks of emphasis off."""
    return re.sub(r"\s+", " ", page.replace("**", ""))


def cm(value: float) -> str:
    return f"{100 * value:.1f} cm"


def percent(shares: list[float]) -> str:
    return f"{100 * shares[0]:.1f}% to {100 * shares[1]:.1f}%"


class Saved(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table, cls.drawn = read(FOLDER / "skin.json"), read(FOLDER / "drawn.json")
        cls.whole = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.page = said(cls.whole)
        cls.walked = read(ROOT / "docs" / "bones" / "v11" / "walk.json")
        cls.cleared = read(ROOT / "docs" / "bones" / "v12" / "clear.json")
        cls.scanned, cls.aside = cls.table["cases"]["as_scanned"], cls.table["cases"]["set_out"]

    def rows(self, start: str) -> list[list[str]]:
        """The cells of the page's table whose first line starts so, without its head."""
        lines = self.whole.split("\n")
        first = next(k for k, line in enumerate(lines) if line.startswith(f"| {start}"))
        out = []
        for line in lines[first + 2 :]:
            if not line.startswith("|"):
                break
            out.append([cell.strip() for cell in line.strip("|").split("|")])
        return out

    def test_it_was_written_from_the_tables_it_names(self) -> None:
        table = self.table
        self.assertEqual(list(table), ["about", "version", "source", "adult", "laid", "joints", "hips", "feet_wide", "cases", "apart", "artist", "slide"])
        self.assertEqual((table["version"], table["about"]), (tool.VERSION, tool.ABOUT))
        source = table["source"]
        self.assertEqual(source["tables"], {"walked": self.walked["version"], "cleared": self.cleared["version"]})
        self.assertEqual(source["leg"], {key: self.cleared["source"]["leg"][key] for key in source["leg"]})
        self.assertLessEqual({"doi", "file", "bytes", "sha256", "licence"}, set(source["leg"]))
        self.assertEqual((source["poses"]["walk"], source["poses"]["sha256_of_matrices"]), (tool.WALK, self.cleared["source"]["poses"]["sha256_of_matrices"]))
        self.assertEqual(tool.WALK.rpartition(".")[0], tool.CASE)
        self.assertEqual(source["adult"]["study"], "refit-v13")
        self.assertRegex(source["adult"]["sha256"], "^[0-9a-f]{64}$")

    def test_its_numbers_are_written_with_six_figures(self) -> None:
        text = (FOLDER / "skin.json").read_text(encoding="utf-8")
        text = text[text.index('"adult": {"points"') :]
        figures = [len(number.replace(".", "").lstrip("0")) for number in re.findall(r"\d+\.\d+", text)]
        self.assertGreater(len(figures), 100)
        self.assertEqual((max(figures), tool.WRITTEN), (6, 6))

    def test_the_bones_were_laid_on_the_published_ones(self) -> None:
        table = self.table
        self.assertEqual(list(table["laid"]), SEGMENTS)
        for row in table["laid"].values():
            self.assertAlmostEqual(row["stretch"], row["bones_m"] / row["rig_m"], delta=CLOSE)
        for side in tool.SIDES:
            joints = table["joints"][side]
            self.assertEqual(list(joints), ["hip", "knee", "ankle", "toe_base"])
            for row in joints.values():
                self.assertAlmostEqual(row["apart_m"], float(np.linalg.norm(np.subtract(row["rule"], row["centre"]))), delta=CLOSE)
            # The lengths laid are those between the places the rule gives.
            places = [joints[name]["rule"] for name in ("hip", "knee", "ankle", "toe_base")]
            for part, start, end in zip(tool.PARTS, places, places[1:], strict=False):
                self.assertAlmostEqual(table["laid"][f"{part}.{side}"]["bones_m"], float(np.linalg.norm(np.subtract(start, end))), delta=CLOSE)
        hips = table["hips"]
        self.assertAlmostEqual(hips["bones_m"], table["joints"]["R"]["hip"]["rule"][2] - table["joints"]["L"]["hip"]["rule"][2], delta=CLOSE)
        self.assertAlmostEqual(hips["each_leg_out_m"], (hips["rig_m"] - hips["bones_m"]) / 2, delta=CLOSE)
        self.assertAlmostEqual(hips["joint_centres_m"], self.walked["cases"][tool.CASE]["hips_m"], delta=CLOSE)

    def test_the_cases_agree_with_themselves_and_each_other(self) -> None:
        self.assertEqual((self.scanned["set_out_m"], self.aside["set_out_m"]), (0.0, self.table["hips"]["each_leg_out_m"]))
        for case in (self.scanned, self.aside):
            self.assertEqual(list(case["outside"]), [*SEGMENTS, "hips"])
            for row in case["outside"].values():
                least, most = row["share"]
                self.assertTrue(0.0 <= least <= most <= 1.0)
                # A bone never outside has no farthest place, and one that is has a frame and a place.
                self.assertEqual([row["farthest_m"] == 0.0] * 2, [row["frame"] is None, row["at"] is None])
                self.assertEqual(row["farthest_m"] == 0.0, most == 0.0)
            through = case["through"]
            self.assertTrue(max(through[name] for name in tool.GROUPS) <= through["any"] <= through["frames"])
            for side in tool.SIDES:
                sole = case["sole"][side]
                self.assertTrue(0.0 < sole["thick_m"][0] <= sole["thick_m"][1])
                self.assertLess(sole["skin_m"][1], sole["bones_m"][0])
            self.assertLessEqual(case["volume_m3"][0], case["volume_m3"][1])
        # Setting the legs out moves no bone in its own skin but the hips', and no foot up or down.
        for name in SEGMENTS:
            self.assertAlmostEqual(self.scanned["outside"][name]["farthest_m"], self.aside["outside"][name]["farthest_m"], delta=CLOSE)
        self.assertEqual(self.scanned["sole"], self.aside["sole"])
        self.assertEqual(self.scanned["through"]["frames"], self.table["apart"]["clear"]["frames"])

    def test_the_legs_clear_as_they_are_set_out(self) -> None:
        apart = self.table["apart"]
        self.assertEqual(apart["columns"], ["each_leg_out_m", "any", *tool.GROUPS])
        rows = np.asarray(apart["rows"])
        np.testing.assert_allclose(rows[:, 0], tool.SET_OUT)
        self.assertEqual(apart["of_frames"], len(range(0, self.scanned["through"]["frames"], tool.EVERY)))
        self.assertTrue((np.diff(rows[:, 1]) <= 0).all())
        self.assertTrue((rows[:, 2:].max(axis=1) <= rows[:, 1]).all() and (rows[:, 1] <= apart["of_frames"]).all())
        first = rows[rows[:, 1] == 0][0]
        self.assertEqual(apart["clear"], {"each_leg_out_m": first[0], "frames": 319, "any": 0, "thighs": 0, "shanks": 0, "feet": 0})
        for clip in self.table["artist"].values():
            self.assertEqual([clip["through"][name] for name in ("any", *tool.GROUPS)], [0] * 4)

    def test_what_the_picture_tool_found_is_what_the_table_holds(self) -> None:
        drawn = self.drawn
        self.assertEqual((drawn["version"], drawn["walk"], drawn["frames"]), (tool.VERSION, tool.WALK, self.scanned["through"]["frames"]))
        reopened = drawn["reopened"]
        self.assertLess(max(reopened["skin_m"], reopened["bones_m"]), reopened["stops_above_m"])
        self.assertIn(f"every corner of {reopened['skins']} skins and {reopened['bones']} bones, {reopened['corners_asked']:,} in all, at four frames", self.page)
        self.assertEqual(len(reopened["at_frames"]), 4)
        self.assertIn(f"Blender {drawn['blender']} moves the skin itself. An armature of {len(tool.CARRIERS)} bones carries it", self.page)
        self.assertLessEqual(reopened["skin_m"], 1.05e-5)
        for name in drawn["pictures_show_frames"]:
            self.assertTrue((FOLDER / f"{name}.webp").is_file())
            self.assertEqual(self.whole.count(f"]({name}.webp)"), 1)

    def test_the_pages_tables_are_the_table(self) -> None:
        laid = self.table["laid"]
        wanted = []
        for name, part in zip(("Thigh", "Shank", "Metatarsus", "Third toe, base to tip"), tool.PARTS, strict=True):
            right, left = laid[f"{part}.R"], laid[f"{part}.L"]
            self.assertEqual(right["bones_m"], left["bones_m"])
            wanted.append([name, f"{right['rig_m']:.3f} m, {left['rig_m']:.3f} m", f"{right['bones_m']:.3f} m", f"{right['stretch']:.2f}, {left['stretch']:.2f}"])
        self.assertEqual(self.rows("Bone | In the rig"), wanted)
        outside = self.scanned["outside"]
        self.assertEqual([outside[f"thigh.{side}"]["share"] for side in tool.SIDES], [[0.0, 0.0]] * 2)
        wanted = [["Thigh, right and left", "none", "none"]]
        for name, part in zip(("Shank", "Metatarsus", "Third toe"), tool.PARTS[1:], strict=True):
            for side, word in zip(tool.SIDES, ("right", "left"), strict=True):
                row = outside[f"{part}.{side}"]
                wanted.append([f"{name}, {word}", percent(row["share"]), cm(row["farthest_m"])])
        wanted.append(["Hip bones", percent(outside["hips"]["share"]), cm(outside["hips"]["farthest_m"])])
        self.assertEqual([row[:3] for row in self.rows("Bone | Outside")], wanted)
        clear, frames = self.table["apart"]["clear"], self.scanned["through"]["frames"]
        found = self.rows("Each leg farther out by")
        self.assertIn(f"passes through the other's, of {frames} |", self.whole)
        for row, start, through in zip(found, ("nothing", f"{self.aside['set_out_m']:.2f} m", f"{clear['each_leg_out_m']:.2f} m"), (self.scanned["through"], self.aside["through"], clear), strict=True):
            self.assertTrue(row[0].startswith(start), row[0])
            self.assertEqual(row[1:], [str(through[name]) for name in ("any", *tool.GROUPS)])

    def test_where_the_page_says_the_bones_come_out_they_do(self) -> None:
        for side, away in zip(tool.SIDES, (1.0, -1.0), strict=True):
            joints, outside = self.table["joints"][side], self.scanned["outside"]
            ankle = np.asarray(joints["ankle"]["centre"])
            shank, foot, toes = (np.asarray(outside[f"{part}.{side}"]["at"]) for part in tool.PARTS[1:])
            # Outer side, just above and just below the ankle.
            self.assertGreater((shank[2] - ankle[2]) * away, 0.05)
            self.assertGreater((foot[2] - ankle[2]) * away, 0.05)
            self.assertTrue(0.0 < shank[1] - ankle[1] < 0.25 and 0.0 < ankle[1] - foot[1] < 0.25)
            # Underneath: within 2 cm of the lowest the toe bones reach.
            self.assertLess(toes[1] - self.scanned["sole"][side]["bones_m"][0], 0.02)
        pubis = self.scanned["outside"]["hips"]["at"]
        hips = [self.table["joints"][side]["hip"]["centre"] for side in tool.SIDES]
        self.assertTrue(hips[1][2] < pubis[2] < hips[0][2] and pubis[0] > hips[0][0] and pubis[1] < hips[0][1] - 1.0)

    def test_what_the_page_says_is_what_the_table_holds(self) -> None:
        table, scanned, aside = self.table, self.scanned, self.aside
        outside, hips, clear = scanned["outside"], table["hips"], table["apart"]["clear"]
        frames, counts = scanned["through"]["frames"], {round(row[0], 2): row[1] for row in table["apart"]["rows"]}
        ankle = [outside[f"{part}.{side}"] for part in ("shin", "metatarsus") for side in tool.SIDES]
        shares = [share for row in ankle for share in row["share"]]
        wide = {side: table["feet_wide"][side]["skin_m"] for side in tool.SIDES}
        slide = {part: max(table["slide"][f"{part}.{side}"]["slides_m"][1] for side in tool.SIDES) for part in tool.PARTS}
        soles = {side: scanned["sole"][side]["thick_m"] for side in tool.SIDES}
        apart = table["joints"]["R"]
        clips = table["artist"]
        bases = [base for clip in clips.values() for base in clip["toe_bases_apart_m"]]
        stretched = max(abs(table["laid"][f"{part}.{side}"]["stretch"] - 1) for part in tool.PARTS[:3] for side in tool.SIDES)
        self.assertLessEqual(stretched, 0.0505)
        for words in (
            f"by up to {100 * outside['hips']['farthest_m']:.0f} cm; with the hips",
            f"passes through the other's in all {scanned['through']['any']} frames, and each leg has to be {clear['each_leg_out_m']:.2f} m farther out",
            f"stretched or shortened by {100 * stretched:.0f}% at most",
            f"Between {100 * min(shares):.0f}% and {100 * max(shares):.0f}% of each shank and metatarsus lies outside, by {cm(max(row['farthest_m'] for row in ankle))} at most",
            f"The pubis comes {cm(outside['hips']['farthest_m'])} out between the legs",
            f"at every one of the {frames} frames",
            f"made for hips {hips['rig_m']:.2f} m apart, and by the same rule the published thigh bones hang {hips['bones_m']:.2f} m apart",
            f"Set out by the difference, {hips['each_leg_out_m']:.2f} m for each leg, the thighs and shanks clear and the feet still meet in {aside['through']['feet']} frames",
            f"once each leg is {clear['each_leg_out_m']:.2f} m out",
            f"On the right, with each leg {hips['each_leg_out_m']:.2f} m farther out, only the inner toes overlap",
            f"With each leg {hips['each_leg_out_m']:.2f} m farther out the legs stand clear and the inner toes overlap. With each leg {clear['each_leg_out_m']:.2f} m farther out the toes stand just clear",
            f"thinned to one in every cube {100 * tool.THIN:.0f} cm wide",
            f"Every sixth frame was asked at each {100 * (tool.SET_OUT[1] - tool.SET_OUT[0]):.0f} cm",
            f"A ground under the bones is {-scanned['sole']['R']['bones_m'][0]:.2f} m lower",
            "From 0.15 m only the feet meet",
            f"Its feet are {wide['R'][1] - wide['R'][0]:.2f} m and {wide['L'][1] - wide['L'][0]:.2f} m across",
            f"through the {frames} frames of the walk Bones V11 made with the hips {hips['joint_centres_m']:.3f} m apart",
            f"the hip lies {cm(apart['hip']['apart_m'])} from the model's joint centre, the knee {cm(apart['knee']['apart_m'])} and the ankle {cm(apart['ankle']['apart_m'])}",
            f"The right third toe needs {100 * (table['laid']['toes.R']['stretch'] - 1):.0f}%",
            f"they are {100 * aside['outside']['toes.R']['share'][0]:.1f}% and {100 * aside['outside']['toes.L']['share'][0]:.1f}% at the least",
            f"falls from {counts[0.0]} of {table['apart']['of_frames']} frames to {counts[0.1]} at 0.10 m, {counts[0.2]} at 0.20 m and {counts[0.3]} at 0.30 m, and is nothing from {clear['each_leg_out_m']:.2f} m on",
            f"no frame of {clips['idle']['through']['frames']} and {clips['walk']['through']['frames']} has one leg's skin through the other's",
            f"{min(bases):.2f} m to {max(bases):.2f} m apart",
            f"The skin reaches {-wide['R'][0]:.2f} m and {wide['R'][1]:.2f} m to the left and right of the base of the right foot's third toe, and {-wide['L'][0]:.2f} m and {wide['L'][1]:.2f} m of the left's",
            f"the thigh's would be up to {cm(slide['thigh'])} from where it is here, the shank's {cm(slide['shin'])} and the foot's {cm(slide['toes'])}",
            f"lies {cm(soles['R'][0])} to {cm(soles['R'][1])} under the lowest of its bones on the right and {cm(soles['L'][0])} to {cm(soles['L'][1])} on the left",
            f"the undersides of the toe bones lie {-scanned['sole']['R']['bones_m'][0]:.2f} m below it",
            f"holds {table['adult']['volume_m3']:.2f} m³ at rest and between {scanned['volume_m3'][0]:.2f} m³ and {scanned['volume_m3'][1]:.2f} m³ over the walk",
        ):
            self.assertIn(words, self.page)
        self.assertEqual((slide["toes"], tool.EVERY), (slide["metatarsus"], 6))
        self.assertGreater(slide["toes"], max(row["farthest_m"] for row in outside.values()))
        # From 0.15 m only the feet meet.
        for out, _, thighs, shanks, _ in table["apart"]["rows"]:
            self.assertEqual(thighs + shanks == 0, out > 0.149, out)

    def test_what_it_says_of_the_earlier_walk_is_so(self) -> None:
        walk = self.walked["cases"][tool.CASE]
        self.assertIn(f"The published walk has them {-walk['feet']['lines_z']['ground2']:.2f} m apart", self.page)
        self.assertIn("the footprints of the one trackway read for Bones V11 are 0.52 m", self.page)
        self.assertIn("the mean width of a footprint as 51.9 cm", (ROOT / "docs" / "bones" / "v11" / "README.md").read_text(encoding="utf-8"))
        self.assertIn("the two metatarsi are 0.004 m apart sideways", (ROOT / "docs" / "bones" / "v12" / "README.md").read_text(encoding="utf-8"))
        self.assertIn("only 0.4 cm apart sideways", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        outside, wide = self.scanned["outside"], {side: self.table["feet_wide"][side]["skin_m"] for side in tool.SIDES}
        frames, clear = self.scanned["through"]["any"], self.table["apart"]["clear"]["each_leg_out_m"]
        front, road = (said((ROOT / name).read_text(encoding="utf-8")) for name in ("README.md", "ROADMAP.md"))
        shank = max(outside[f"shin.{side}"]["farthest_m"] for side in tool.SIDES)
        shares = [share for part in ("shin", "metatarsus") for side in tool.SIDES for share in outside[f"{part}.{side}"]["share"]]
        below = -self.scanned["sole"]["R"]["bones_m"][0]
        for page, words in (
            (front, f"comes out at the ankle, by {cm(shank)} at most, and the pubis by {cm(outside['hips']['farthest_m'])}"),
            (front, f"in all {frames} frames, in {self.aside['through']['any']} with the hips as wide as the skin was fitted for, and in none once each leg is {clear:.2f} m farther out"),
            (road, f"lies outside at the ankle, by {cm(shank)} at most, and the low front end of the pubis comes {cm(outside['hips']['farthest_m'])} out between the legs"),
            (road, f"in all {frames} frames. Set out by the {self.aside['set_out_m']:.2f} m a leg"),
            (road, f"in {self.aside['through']['feet']} frames, and with each leg {clear:.2f} m farther out nothing does"),
            (road, f"The adult's feet are {wide['R'][1] - wide['R'][0]:.2f} m and {wide['L'][1] - wide['L'][0]:.2f} m across"),
            (road, f"Between {100 * min(shares):.0f}% and {100 * max(shares):.0f}% of each shank and metatarsus lies outside"),
            (road, f"the joint file's ground {below:.2f} m above the undersides of its toe bones"),
            (road, f"would slide up to {cm(max(row['slides_m'][1] for row in self.table['slide'].values()))} off the bones"),
        ):
            self.assertIn(words, page)
        for page in (front, road):
            self.assertIn("](docs/bones/v16/README.md)", page)
        lower = f"{below:.2f} m below"
        for version, words in (("v5", "finds which of them it does not cover"), ("v12", f"passing through the other's in all {frames} frames"), ("v14", lower), ("v15", lower)):
            earlier = said((ROOT / "docs" / "bones" / version / "README.md").read_text(encoding="utf-8"))
            self.assertEqual(earlier.count("[Bones V16](../v16/README.md), added on 29 December 2026,"), 1, version)
            self.assertIn(words, earlier)
            self.assertIn(f"](../{version}/README.md)", self.whole)

    def test_the_recipes_the_page_names_exist(self) -> None:
        recipes = (ROOT / "justfile").read_text(encoding="utf-8")
        named = set(re.findall(r"just ([a-z][a-z-]+)", self.whole)) - {"clear", "above", "below", "test"}
        self.assertLessEqual({"bones-skin-read", "bones-skin", "bones-skin-view", "bones-skin-check"}, named)
        for name in named:
            self.assertRegex(recipes, rf"(?m)^{name}[ :]")
        self.assertIn("bones-skin-check", (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
