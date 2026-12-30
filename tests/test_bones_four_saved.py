"""What Bones V37's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v37"


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def share(value: float) -> str:
    return f"{100 * value:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "four.json"))
        cls.page = flat(FOLDER / "README.md")

    def test_the_result(self) -> None:
        told, walk = self.table["share"], self.table["walk"]
        self.assertEqual(len(told["animals"]), 7)
        self.assertIn(f"The middle one of seven living alligators makes {share(told['middle'])} of the body's way over a planted hand", self.page)
        self.assertIn(f"X-ray films of other alligators gave {share(self.table['xray']['share'])}.", self.page)
        self.assertIn(f"that is {walk['slide']:.0f} mm in a stride of {walk['stride']['taken']:.0f} mm. With its shoulders still, the hand slips {walk['slips']['still']:.0f} mm.", self.page)
        self.assertLess(walk["slips"]["sliding"], 1e-6)
        every = told["windows"].values()
        self.assertEqual(len(every), 6)
        self.assertIn(f"Over six choices it is {share(min(every))} to {share(max(every))}.", self.page)
        self.assertTrue(min(every) < self.table["xray"]["share"] < max(every))
        self.assertIn(f"the hip strays {self.table['foot']['strays']:.2f} of the leg's length from an even pace. The shoulder is left {told['slide']:.2f} of the front leg's length to go.", self.page)

    def test_the_parts_of_the_time_down(self) -> None:
        for said, part in (("First 95%, used here", "0-19"), ("All of it", "0-20"), ("First 90%", "0-18"), ("From 5% to 95%", "1-19"), ("From 10% to 90%", "2-18"), ("From 10% to 80%", "2-16")):
            self.assertIn(f"| {said} | {share(self.table['share']['windows'][part])} |", self.page)
        self.assertEqual(self.table["share"]["windows"]["0-19"], self.table["share"]["middle"])
        self.assertIn(f"The first run used all of the time down and gave {share(self.table['share']['windows']['0-20'])}.", self.page)

    def test_the_films(self) -> None:
        films = self.table["source"]["xray"]
        self.assertIn(f"give {share(films['backbone'])} to the backbone's turning, {share(films['breastbone'])} to the breastbone's and {share(films['coracoid'])} to the coracoid's sliding", self.page)
        self.assertAlmostEqual(self.table["xray"]["share"], films["shoulder"] + films["elbow"])
        self.assertAlmostEqual(self.table["xray"]["carried"], films["backbone"] + films["breastbone"] + films["coracoid"])

    def test_the_pictures_words(self) -> None:
        dots, spans = self.table["share"]["animals"].values(), self.table["share"]["spans"].values()
        self.assertIn(f"The dots lie between {share(min(dots))} and {share(max(dots))}, around a line at {share(self.table['xray']['share'])}", self.page)
        self.assertIn(f"The bars reach from {share(min(one[0] for one in spans))} to {share(max(one[1] for one in spans))}.", self.page)
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["walk.webp", "share.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())

    def test_what_the_base_has(self) -> None:
        stride, foot = self.table["stride"], self.table["foot"]
        self.assertIn(f"| {stride['front']['stride']:.2f} of the front leg's length, {stride['hind']['stride']:.2f} of the back leg's |", self.page)
        self.assertIn(f"| {share(stride['front']['down'])} of the stride for a front foot, {share(stride['hind']['down'])} for a back one |", self.page)
        self.assertIn(f"the hip {foot['high']:.2f} of the leg over the base of the toes, that base {foot['out']:.2f} out to the side", self.page)
        self.assertEqual((len(foot["tip"]), len(foot["swivel"])), (21, 21))
        self.assertIn(f"from {foot['swivel'][0]:.0f}° at landing to {foot['swivel'][-1]:.0f}° when it leaves", self.page)
        self.assertEqual((foot["swivel"][0], foot["swivel"][-1]), (min(foot["swivel"]), max(foot["swivel"])))

    def test_the_walk(self) -> None:
        walk = self.table["walk"]
        self.assertIn(f"{walk['stride']['by_front']:.0f} mm by the scan's front leg and {walk['stride']['by_back']:.0f} mm by its back leg", self.page)
        self.assertAlmostEqual(walk["stride"]["taken"], 0.5 * (walk["stride"]["by_front"] + walk["stride"]["by_back"]), delta=0.1)
        self.assertIn(f"would slide {walk['slide_by']['front']:.0f} mm or {walk['slide_by']['hind']:.0f} mm.", self.page)
        self.assertIn(f"On the scanned animal the arm makes {share(walk['share'])}, not {share(self.table['share']['middle'])}.", self.page)
        self.assertIn(f"The front leg uses at most {walk['longest']['front']:.2f} of its length and the back leg {walk['longest']['back']:.2f}.", self.page)
        self.assertLess(max(walk["longest"].values()), 1.0)
        self.assertLess(walk["under"], 0.05)
        self.assertGreater(walk["belly"], 0.0)
        self.assertIn(f"none turns more than {walk['turns']:.0f}°", self.page)

    def test_the_two_front_pages(self) -> None:
        told, walk = self.table["share"], self.table["walk"]
        every = told["windows"].values()
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v37/README.md" in one)
            for said in (f"make {share(told['middle'])} of the body's way over a planted hand", f"{share(min(every))} to {share(max(every))} by where a step is taken to", f"gave {share(self.table['xray']['share'])}", f"{walk['slide']:.0f} mm here"):
                self.assertIn(said, line)
        self.assertIn(f"{walk['slide']:.0f} mm here, in a stride of {walk['stride']['taken']:.0f}.", flat(ROOT / "ROADMAP.md"))

    def test_it_says_what_it_is_not(self) -> None:
        self.assertIn("No specialist has reviewed this.", self.page)
        self.assertEqual(sorted(self.table["source"]), ["alligator", "angles", "scan", "sizes", "xray"])
        for source in self.table["source"].values():
            # A figshare record is named with its version in one place and without in another.
            self.assertIn(re.sub(r"\.v\d+$", "", source.get("doi") or source["record"].removeprefix("https://doi.org/")), self.page)


if __name__ == "__main__":
    unittest.main()
