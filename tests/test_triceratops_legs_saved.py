"""What Triceratops V2's page, the README, the roadmap and the credits say, held to the saved tables of V1 and V2."""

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
import triceratops_legs as tool

FOLDER = ROOT / "docs" / "triceratops" / "v2"


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    old: dict[str, Any]
    words: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table, cls.old = json.loads(flat(FOLDER / "triceratops.json")), json.loads(flat(first.OUT))
        cls.page = flat(FOLDER / "README.md")
        cls.words = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", cls.page)}

    def hind(self) -> tuple[float, float, float, float]:
        """The hind leg of V1 at its deepest and narrowest, and V2's, over the foot."""
        up = self.table["slices"]["up"]
        old, new = ([at for high, at in zip(up, one, strict=True) if high > 20.0] for one in self.table["slices"]["hind"])
        return max(old), min(old), max(new), min(new)

    def rows(self) -> dict[str, list[str]]:
        return {cells[0]: cells[1:] for cells in ([cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| "))}

    def test_the_result(self) -> None:
        bulge, ankle, knee, least = self.hind()
        now, was = self.table["parts"], self.old["parts"]
        self.assertIn(f"V1's calf was {bulge:.0f} cm from front to back where it bulged, over an ankle of {ankle:.0f} cm. Now the leg is {knee:.0f} cm under the knee and narrows to {least:.0f} cm, with no step. Both lower hind legs together hold {now['shank']:.0f} litres where V1's held {was['shank']:.0f}, and both forearms {now['forearm']:.0f} where they held {was['forearm']:.0f}.", self.page)

    def test_there_is_no_step_left(self) -> None:
        up = self.table["slices"]["up"]
        old, new = self.table["slices"]["hind"]
        self.assertEqual(old.index(max(old)), up.index(70.0))
        # Over the ankle the leg only widens, and by less than 6 cm for every 6 cm up.
        over = [at for high, at in zip(up, new, strict=True) if high >= 40.0]
        self.assertTrue(all(-0.5 < b - a < 6.0 for a, b in pairwise(over)))
        self.assertGreater(max(b - a for a, b in pairwise(old)), 10.0)
        # The ankle itself is as thick as it was.
        self.assertLess(abs(new[up.index(28.0)] - old[up.index(28.0)]), 0.5)

    def test_why_it_bulged(self) -> None:
        legs = self.table["legs"]
        rest, used, wanted = legs["opened"]["knee"]
        cut, whole = legs["alligator"]["cut"], legs["alligator"]["whole"]
        self.assertIn(f"with its knee folded to {rest:.0f}°", self.page)
        self.assertIn(f"holds {cut[0]:.1f} times as much as its bones' outline at the knee, and {max(cut):.1f} times as much near the ankle", self.page)
        self.assertIn(f"when its knee is open by {used:.0f}°. The Triceratops' is open by {wanted:.0f}°. Told so, the lower leg is much the same all the way down: {min(whole[1:]):.1f} to {max(whole):.1f} times its outline below the knee, and {whole[0]:.1f} at the knee itself.", self.page)
        self.assertGreaterEqual(cut.index(max(cut)), 5)

    def test_how_full_it_is(self) -> None:
        one, rows = self.table["legs"]["others"]["shank"], self.rows()
        for said, which in (("By the rule for mammals, which is less than its bones under the hide", "mammals"), (f"Nothing but the hide, {tool.first.HIDE:g} cm thick", "hide"), ("As deep for its length as the fossil", "fossil"), ("As the middle crocodilian, V1", "crocodilians")):
            self.assertEqual(rows[said], [f"{one[which]:.1f}" if which == "mammals" else f"{one[which]:.2f}"])
        *_, count = birds = self.table["legs"]["birds"]
        self.assertEqual(rows[f"**As the middle one of {count:.0f} living birds, taken here**"], [f"**{one['birds']:.2f}**"])
        self.assertIn(f"Half of those birds are between {birds[1]:.1f} and {birds[3]:.1f}.", self.page)
        self.assertIn(f"a range that runs from {one['mammals']:.1f} to {one['crocodilians']:.1f} times the bones' outline", self.page)
        self.assertLess(one["mammals"], one["hide"])
        self.assertEqual(sorted(one.values())[2], one["birds"])
        for part, used in (("shank", "birds"), ("forearm", "mammals")):
            was, now = self.table["legs"]["amount"][part]
            self.assertLess(abs(now - self.table["legs"]["others"][part][used]), 0.005)
            self.assertLess(abs(was - self.table["legs"]["others"][part]["crocodilians"]), 0.005)

    def test_the_front_leg(self) -> None:
        one = self.table["legs"]["others"]["forearm"]
        self.assertIn(f"what the rule for mammals says, {one['mammals']:.2f} times its outline, where V1 had {one['crocodilians']:.2f}. That is hardly more than its bones under the hide, {one['hide']:.2f}.", self.page)
        arm = self.table["fossil"]["forearm"]
        self.assertTrue(all(there < here for there, here in zip(arm["long"], arm["v2"], strict=True)))
        trial = self.old["trial"]
        self.assertIn(f"made the forearm {100 * (trial['forearm']['holds'] - 1.0):.0f}% too full", self.page)
        self.assertIn(f"which was {100 * (trial['upper arm']['holds'] - 1.0):.0f}% too full on the caiman", self.page)

    def test_what_else_changed(self) -> None:
        now, was, rows = self.table, self.old, self.rows()
        for part in ("trunk", "neck", "tail", "head"):
            self.assertEqual(now["parts"][part], was["parts"][part])
        self.assertEqual(now["pose"], was["pose"])
        self.assertEqual(now["v1"], json.loads(json.dumps(tool.compared(was))))
        bulge, ankle, knee, least = self.hind()
        fore = [min(one) for one in self.table["slices"]["fore"]]
        both = (was, now)
        self.assertEqual(rows["Whole animal"], [f"{one['skin']['litres']:,.0f} litres" for one in both])
        self.assertEqual(rows["Weight"], [f"{one['balance']['tonnes']:.1f} tonnes" for one in both])
        self.assertEqual(rows["On the hands"], [f"{100 * one['balance']['told'][1]:.1f}%" for one in both])
        self.assertEqual(rows["Hind leg at its narrowest over the foot"], [f"{ankle:.0f} cm", f"{least:.0f} cm"])
        self.assertEqual(rows["Hind leg at its deepest below the thigh"], [f"{bulge:.0f} cm", f"{knee:.0f} cm"])
        self.assertEqual(rows["Front leg at its narrowest"], [f"{one:.0f} cm" for one in fore])

    def test_what_is_wrong_with_it(self) -> None:
        one = self.table["fossil"]["shank"]
        self.assertEqual(one["up"][-1], 0.4)
        self.assertIn(f"At two fifths of the way up the shin it is {one['v2'][-1]:.0f} cm deep, where the fossil's would be {one['long'][-1]:.0f} cm if it were as long.", self.page)
        self.assertIn(f"They are {self.table['slices']['hind'][1][0]:.0f} cm long, and the tracks are 64 to 75 cm.", self.page)
        for said in ("**How full the calf should be is still open.**", "That was wrong.", "No paper was found that rebuilds the calf muscles", "Found by a search and not read", "was read off by eye", "No specialist has reviewed this."):
            self.assertIn(said, self.page)

    def test_the_pictures(self) -> None:
        self.assertEqual(list(self.words), ["both.webp", "why.webp", "legs.webp"])
        for name, words in self.words.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        cut, whole = self.table["legs"]["alligator"]["cut"], self.table["legs"]["alligator"]["whole"]
        one = self.table["fossil"]["shank"]
        old, new = one["every"]
        self.assertIn(f"it grows from {cut[0]:.1f} at the knee to {max(cut):.1f} near the ankle, and whole with the knee open it stays between {min(whole):.1f} and {max(whole):.1f}.", self.words["why.webp"])
        self.assertIn(f"V1 swells to {max(old):.0f} cm low down, while V2 narrows from {max(new):.0f} cm to {new[0]:.0f} cm.", self.words["why.webp"])
        self.assertIn(f"is deeper than V2, {one['long'][-1]:.0f} cm against {one['v2'][-1]:.0f} cm at two fifths", self.words["why.webp"])

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_triceratops_legs.py", "test_triceratops_legs_saved.py"))
        self.assertIn(f"**The sums** have {sums} tests on made-up legs of boxes, and {pages} more hold this page", self.page)

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/triceratops/v2/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        bulge, _, knee, least = self.hind()
        legs, parts = self.table["legs"], self.table["parts"]
        for line in lines.values():
            self.assertIn(f"from {knee:.0f} cm", line)
            self.assertIn(f"{least:.0f} cm", line)
            self.assertIn(f"swelled to {bulge:.0f} cm", line)
        self.assertIn(f"Its lower hind legs hold {parts['shank']:.0f} litres where they held {self.old['parts']['shank']:.0f}.", lines["README.md"])
        rest, used, _ = legs["opened"]["knee"]
        self.assertIn(f"knee folded to {rest:.0f}°", lines["ROADMAP.md"])
        self.assertIn(f"with the knee open by {used:.0f}°", lines["ROADMAP.md"])
        one = legs["others"]["shank"]
        self.assertIn(f"the middle one of {legs['birds'][-1]:.0f} birds, {one['birds']:.2f} times its bones' outline, out of a range from {one['mammals']:.1f} by a rule for mammals to {one['crocodilians']:.2f} as in crocodilians", lines["ROADMAP.md"])
        self.assertIn(f"holds {self.table['skin']['litres']:,.0f} litres, {self.table['balance']['tonnes']:.1f} tonnes, with {100 * self.table['balance']['told'][1]:.1f}% on its hands", lines["ROADMAP.md"])

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/triceratops/v2/README.md" in one)
        source = self.table["source"]
        for which in ("fossil", "mammals"):
            doi = source[which]["doi"]
            for page in (self.page, credits):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), {source[which]['licence']}", page)
        for which in ("outlines", "skull", "base"):
            self.assertIn(f"https://doi.org/{source[which]['doi']}", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
