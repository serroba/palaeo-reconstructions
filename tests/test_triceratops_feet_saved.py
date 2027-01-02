"""What Triceratops V3's page, the README, the roadmap and the credits say, held to the saved tables of V2 and V3."""

from __future__ import annotations

import json
import re
import sys
import unittest
from itertools import pairwise
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import triceratops as first
import triceratops_feet as tool
import triceratops_legs as legs

FOLDER = ROOT / "docs" / "triceratops" / "v3"


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    old: dict[str, Any]
    words: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table, cls.old = json.loads(flat(FOLDER / "triceratops.json")), json.loads(flat(legs.OUT))
        cls.page = flat(FOLDER / "README.md")
        cls.words = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", cls.page)}

    def rows(self) -> dict[str, list[str]]:
        return {cells[0]: cells[1:] for cells in ([cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| "))}

    def test_the_result(self) -> None:
        was, now = self.table["arm"]["round"]
        old, new = self.table["feet"]["hind"]
        self.assertIn(f"An upper arm was {was:.0f} cm round in the middle and is now {now:.0f} cm. Both together hold {self.table['parts']['upper arm']:.0f} litres where V2's held {self.old['parts']['upper arm']:.0f}. The hind foot is {new[0]:.0f} cm long and {new[1]:.0f} cm wide near the ground, where V2's was {old[0]:.0f} by {old[1]:.0f}, and all four of its toes stand on the ground.", self.page)

    def test_why_the_arm_looked_like_a_ball(self) -> None:
        arm = self.table["arm"]
        cut, whole = arm["alligator"]["cut"], arm["alligator"]["whole"]
        rest, used, wanted = arm["opened"]
        self.assertGreater(rest, used + 10.0)
        self.assertEqual((f"{used:.0f}", f"{wanted:.0f}"), ("100", "100"))
        self.assertIn("when its elbow is open by 100°, as the Triceratops' is", self.page)
        self.assertTrue(all(a > b for a, b in pairwise(whole)))
        self.assertIn(f"from {whole[0]:.1f} times as much as its bones' outline at the shoulder to {whole[-1]:.1f} times at the elbow. Cut as it was published, it swells again to {max(cut[2:]):.1f} times on the way down.", self.page)
        self.assertLess(min(cut[1:4]), max(cut[2:]) - 0.5)

    def test_how_full_the_arm_is(self) -> None:
        arm, rows = self.table["arm"], self.rows()
        one, bone = arm["others"], arm["bone"]
        for said, which in ((f"Nothing but the hide, {first.HIDE:g} cm thick", "hide"), ("As the fossil, if its arm lies edge on", "edge on"), ("By the rule for mammals", "mammals"), ("As the slimmest crocodilian", "least crocodilian"), ("As the middle crocodilian, V2", "crocodilians")):
            self.assertEqual(rows[said], [f"{one[which]:.2f}"])
        self.assertEqual(rows["**As the fossil, with its crest seen from the side, taken here**"], [f"**{one['fossil']:.2f}**"])
        self.assertIn(f"Half of its corners are within {bone['off']:.1f} cm of the scan. The bone is {bone['crest']:.1f} cm wide at its thinnest when its crest is seen from the side, as in the fossil, and {bone['least']:.1f} cm seen the thinnest way.", self.page)
        # It is as far round as a leg that would be 4.5 times as wide as its bone once squashed flat.
        self.assertLess(abs(arm["round"][1] - 2.0 * tool.TIMES * bone["crest"]), 0.5)
        self.assertIn(f"it is {tool.TIMES:g} times as wide as the bone is at its thinnest", self.page)
        for which in ("edge on", "mammals"):
            self.assertLess(one[which] - one["hide"], 0.06)
        hide, here, most = self.table["flesh"][tool.ARM][1:4]
        for have, want in ((hide, one["hide"]), (here, one["fossil"]), (most, one["crocodilians"])):
            self.assertLess(abs(have - want), 0.005)
        self.assertIn(f"Of the {self.table['parts']['upper arm']:.0f} litres, {arm['filled']:.0f} are this filling.", self.page)

    def test_the_arm_is_no_ball_any_more(self) -> None:
        was, now, bone = self.table["arm"]["every"]
        self.assertTrue(all(new < old for old, new in zip(was, now, strict=True)))
        # V3 is deepest where its bone's outline is, or next to it, and V2 was deepest lower down.
        self.assertLessEqual(abs(now.index(max(now)) - bone.index(max(bone))), 1)
        self.assertLess(was.index(max(was)), bone.index(max(bone)))
        self.assertIn(f"V2 swells to {max(was):.0f} cm below the middle, V3 is deepest near the middle at {max(now):.0f} cm, and the bone's outline is {max(bone):.0f} cm there.", self.words["amount.webp"])

    def test_how_the_feet_stand(self) -> None:
        digits = self.table["feet"]["digits"]
        for slope, now, was in digits.values():
            self.assertLessEqual(now, was)
            self.assertLessEqual(slope, tool.SLOPES[1])
        for name in ("toe2", "toe3", "toe4", "finger2", "finger3"):
            self.assertLess(abs(digits[name][1] - tool.HORN), 0.01)
        slope, now, was = digits["toe1"]
        self.assertIn(f"They end {now:.0f} cm above it even at the steepest slope allowed, {slope:.0f}°.", self.page)
        self.assertEqual(self.rows()["Inner hind toe's bones above the ground"], [f"{was:.0f} cm", f"{now:.0f} cm"])
        before, after = self.table["feet"]["behind"]
        self.assertIn(f"It ends {after:.0f} cm behind the joint of the ankle, where V2's ended {before:.0f} cm behind.", self.page)
        self.assertIn(f"The last {tool.HOOF:g} of each is a blunt hoof.", self.page)
        self.assertIn(f"The whole foot is {tool.RATIO:g} times as long as it is wide", self.page)
        long, wide = self.table["feet"]["hind"][1]
        self.assertLess(abs(long / wide - tool.RATIO), 0.04)
        apart = [b - a for a, b in pairwise(tool.TOES)]
        self.assertTrue(all(10.0 <= one <= 19.0 for one in apart))
        self.assertIn("The toes point 10° to 19° apart", self.page)
        self.assertLess(long, 64.0)
        self.assertIn(f"It is {long:.0f} cm long, and they are 64 to 75 cm.", self.page)

    def test_what_else_changed(self) -> None:
        now, was, rows = self.table, self.old, self.rows()
        self.assertEqual(now["pose"], was["pose"])
        self.assertEqual(now["skull"], was["skull"])
        self.assertEqual({part for part in now["flesh"] if now["flesh"][part] != was["flesh"][part]}, {tool.ARM})
        for part in ("tail", "head", "thigh", "shank"):
            self.assertLess(abs(now["parts"][part] / was["parts"][part] - 1.0), 0.002)
        for part in ("trunk", "neck"):
            self.assertLess(abs(now["parts"][part] / was["parts"][part] - 1.0), 0.005)
        self.assertEqual(now["v2"], json.loads(json.dumps(tool.compared(was))))
        both = (was, now)
        self.assertEqual(rows["Whole animal"], [f"{one['skin']['litres']:,.0f} litres" for one in both])
        self.assertEqual(rows["Weight"], [f"{one['balance']['tonnes']:.1f} tonnes" for one in both])
        self.assertEqual(rows["On the hands"], [f"{100 * one['balance']['told'][1]:.1f}%" for one in both])
        self.assertEqual(rows["Both upper arms"], [f"{one['parts']['upper arm']:.0f} litres" for one in both])
        self.assertEqual(rows["Both forearms, with the elbows"], [f"{one['parts']['forearm']:.0f} litres" for one in both])
        self.assertEqual(rows["Share of the surface that is guessed"], [f"{100 * one['skin']['kinds']['guessed']:.0f}%" for one in both])
        for said, which in (("Hind foot near the ground", "hind"), ("Front foot near the ground", "fore")):
            self.assertEqual(rows[said], [f"{long:.0f} by {wide:.0f} cm" for long, wide in now["feet"][which]])

    def test_what_it_admits(self) -> None:
        for said in ("**How full the arm is rests on one fossil, seen one way.**", "**The hooves, the pads and the filling behind the elbow are guessed.**", "That mixed up two things.", "made by other, smaller horned dinosaurs", "**The hind foot is still smaller than the tracks.**", "which is no claim about their colour", "Found by a search and not read beyond its summary", "No specialist has reviewed this."):
            self.assertIn(said, self.page)

    def test_the_pictures(self) -> None:
        self.assertEqual(list(self.words), ["both.webp", "amount.webp", "arms.webp", "feet.webp"])
        for name, words in self.words.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        one = self.table["arm"]["others"]
        self.assertIn(f"{one['hide']:.2f} times its bone's outline with nothing but the hide, {one['edge on']:.2f} if the fossil lies edge on, {one['mammals']:.2f} by a rule for mammals, {one['fossil']:.2f} as the fossil lies, which is V3, {one['least crocodilian']:.2f} as the slimmest crocodilian and {one['crocodilians']:.2f} as the middle one, which is V2.", self.words["amount.webp"])

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_triceratops_feet.py", "test_triceratops_feet_saved.py"))
        self.assertIn(f"**The sums** have {sums} tests on a made-up animal of boxes, and {pages} more hold this page", self.page)

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/triceratops/v3/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        arm, (old, new) = self.table["arm"], self.table["feet"]["hind"]
        one = arm["others"]
        self.assertIn(f"are {arm['round'][1]:.0f} cm round where they were {arm['round'][0]:.0f}.", lines["README.md"])
        self.assertIn(f"The hind foot is {new[0]:.0f} cm long, and the footprints are 64 to 75 cm.", lines["README.md"])
        self.assertIn(f"measured for it on the Smithsonian's scan, {arm['bone']['crest']:.1f} cm. That gives {one['fossil']:.2f} times the bone's outline, out of a range from {one['hide']:.2f} with nothing but the hide to {one['crocodilians']:.2f} as in crocodilians, and {one['edge on']:.2f} if the fossil's arm lies edge on.", lines["ROADMAP.md"])
        self.assertIn(f"The hind foot grew from {old[0]:.0f} cm to {new[0]:.0f} cm", lines["ROADMAP.md"])
        self.assertIn(f"holds {self.table['skin']['litres']:,.0f} litres, {self.table['balance']['tonnes']:.1f} tonnes, with {100 * self.table['balance']['told'][1]:.1f}% on its hands", lines["ROADMAP.md"])
        self.assertIn(f"{100 * self.table['skin']['kinds']['guessed']:.0f}% of the surface in all", lines["ROADMAP.md"])

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/triceratops/v3/README.md" in one)
        source = self.table["source"]
        for which in ("fossil", "tracks", "foot"):
            doi = source[which]["doi"]
            for page in (self.page, credits):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), {source[which]['licence']}", page)
        for which in ("outlines", "skull", "base", "mammals"):
            self.assertIn(f"https://doi.org/{source[which]['doi']}", self.page)
        self.assertIn(source["hand"]["url"], self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
