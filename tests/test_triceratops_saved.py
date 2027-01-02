"""What Triceratops V1's page, the README, the roadmap and the credits say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import triceratops as tool

FOLDER = ROOT / "docs" / "triceratops" / "v1"
ROWS = {"Trunk": "trunk", "Neck": "neck", "Tail": "tail", "Upper arm": "upper arm", "Forearm": "forearm", "Thigh": "thigh", "Shank": "shank"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def part(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    skin: dict[str, Any]
    trial: dict[str, Any]
    words: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "triceratops.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.skin, cls.trial = cls.table["skin"], cls.table["trial"]
        cls.words = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", cls.page)}

    def full(self, which: str) -> str:
        return f"{abs(100 * (self.trial[which]['holds'] - 1.0)):.0f}%"

    def test_the_result(self) -> None:
        one, kinds = self.skin, self.skin["kinds"]
        self.assertIn(f"It is {one['long'] / 100:.1f} m long and {one['hip'] / 100:.1f} m high at the hip, and holds {one['litres']:,.0f} litres. An alligator's flesh over the published outlines of its bones makes {part(kinds['carried'])} of its surface, a scanned skull {part(kinds['scan'])}, the outlines of its hands and feet {part(kinds['outline'])}, and {part(kinds['guessed'])} is guessed. On a caiman, whose skin is known, the same way of laying flesh comes out {self.full('all')} too full.", self.page)
        self.assertEqual(tuple(kinds), tool.KINDS)
        self.assertAlmostEqual(sum(kinds.values()), 1.0, places=3)
        self.assertGreater(self.trial["all"]["holds"], 1.0)

    def test_where_its_surface_comes_from(self) -> None:
        kinds = self.skin["kinds"]
        for said, kind in (("The alligator's flesh over the published outlines", "carried"), ("The scanned skull", "scan"), ("The outlines of its hands and feet", "outline"), ("Guessed", "guessed")):
            self.assertIn(f"- **{said}, {part(kinds[kind])}.**", self.page)
        words = self.words["kinds.webp"]
        self.assertIn(f"are the alligator's flesh, {part(kinds['carried'])}. The head is the scanned skull, {part(kinds['scan'])}. The lower hands and feet are outlines, {part(kinds['outline'])}. Guessed, {part(kinds['guessed'])}, are", words)
        self.assertIn(f"with {part(self.table['balance']['told'][1])} on the hands", words)
        hide, thin, digit, palm = self.table["chosen"]["skin"]
        self.assertEqual(hide, tool.HIDE)
        self.assertIn(f"Under an even skin of {thin:.0f} cm. That is a choice.", self.page)
        self.assertIn(f"Under an even skin of {digit:.0f} cm over the fingers and toes and {palm:.0f} cm over the palm and the foot.", self.page)

    def test_the_pictures(self) -> None:
        self.assertEqual(list(self.words), ["triceratops.webp", "kinds.webp", "trial.webp"])
        for name, words in self.words.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())

    def test_the_skull_fits(self) -> None:
        middle, most, size = self.table["skull"]
        self.assertIn(f"Half of the corners of the head's outlines are within {middle:.1f} cm of the scanned skull, and nine in ten within {most:.1f} cm, with the scan at {size:.2f} of its own size.", self.page)

    def test_the_flesh(self) -> None:
        rows = {cells[0]: cells[1:] for cells in ([cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| ")) if cells[0] in ROWS}
        self.assertEqual(list(rows), list(ROWS))
        for name, which in ROWS.items():
            own, least, middle, most, times, _, _, thick, _ = self.table["flesh"][which]
            first = name == "Trunk"
            # The neck's most is 10.85 in the table, which a computer holds as a little less.
            self.assertEqual(rows[name], [f"{own:.1f}{' times its outline' if first else ''}", f"{middle:.1f} ({least:.1f} to {most + 1e-6:.1f})", f"{times:.2f}{' times as thick' if first else ''}", f"{thick:.1f} cm{' thick' if first else ''}"])
        self.assertEqual(set(ROWS.values()), set(self.table["flesh"]))

    def test_how_it_stands(self) -> None:
        chosen, pose = self.table["chosen"], self.table["pose"]
        low, out, elbow = chosen["arm"]
        self.assertIn(f"The upper arm is 24 to 43° below level, the elbow turns out by 25 to 32° and is open by 87 to 114°. Here they are {low:g}°, {out:g}° and {elbow:g}°. The forearm then leans {pose['lean']:.0f}° ahead.", self.page)
        self.assertEqual(low, (24 + 43) / 2)
        self.assertLess(abs(out - (25 + 32) / 2), 1.0)
        self.assertLess(abs(elbow - (87 + 114) / 2), 1.0)
        self.assertIn(f"If they were straight, the hands would hang {pose['short']:.0f} cm above the ground. So the thigh leans ahead by {pose['thigh']:.0f}° and the knee is open by {pose['knee']:.0f}°, and all four feet share the ground. That the shank leans back {chosen['leans']['shank']:g} times as far", self.page)

    def test_what_it_holds(self) -> None:
        balance, litres = self.table["balance"], self.skin["litres"]
        (least, heavy), (most, light) = balance["range"]["least"], balance["range"]["most"]
        self.assertIn(f"It holds {litres:,.0f} litres. By what the outlines' authors took each part to weigh, that is {balance['tonnes']:.1f} tonnes, with {part(balance['told'][1])} of it on the hands.", self.page)
        self.assertIn(f"it would be {least:,.0f} litres with {part(heavy)} on the hands, and with the fullest {most:,.0f} litres with {part(light)}.", self.page)
        self.assertGreater(min(heavy, light, balance["told"][1]), 0.5)
        self.assertIn(f"The scanned alligator holds 4.3 litres, so this is about {100 * round(litres / 430):,} times as much.", self.page)
        self.assertLess(abs(sum(self.table["parts"].values()) / litres - 1.0), 0.03)

    def test_the_trial(self) -> None:
        one = self.trial
        self.assertIn(f"- The whole body comes out {self.full('all')} too full, and {100 * (one['all']['plain'] - 1.0):.0f}% with as much flesh as the alligator has.", self.page)
        self.assertIn(f"- The trunk is {self.full('trunk')} too full. Half of its skin is within {10 * one['trunk']['off'][0]:.1f} mm of its own, where its outline is {10 * one['trunk']['wide']:.0f} mm from its middle.", self.page)
        self.assertIn(f"The forearm is {self.full('forearm')} too full, the shank {self.full('shank')} and the upper arm {self.full('upper arm')}, and the thigh is {self.full('thigh')} too thin.", self.page)
        self.assertLess(one["thigh"]["holds"], 1.0)
        self.assertIn(f"- The neck is {self.full('neck')} too full. The caiman lay with its neck bent, and the outline round a bent neck is larger than the bones in it: here {one['neck']['bent']:.2f} times what it would be with the neck straight. So a good part of the {self.full('neck')} may be the bend.", self.page)
        self.assertEqual(max(tool.TRIED, key=lambda name: one[name]["holds"]), "forearm")
        better = [name for name in tool.TRIED if one[name]["off"][0] < 0.95 * one[name]["level"]]
        self.assertEqual(better, ["trunk", "forearm", "thigh", "shank"])
        self.assertIn("The alligator's shape helps at the trunk, the forearm, the thigh and the shank. At the neck and the upper arm, flesh laid on equally thick all over comes as near.", self.page)
        said = ", ".join(f"{name} {one[name]['holds']:.2f}" for name in tool.TRIED)
        self.assertIn(f"{said[0].upper()}{said[1:]} and the whole body {one['all']['holds']:.2f}. With as much flesh as the alligator has, the whole body is {one['all']['plain']:.2f}.", self.words["trial.webp"])

    def test_how_it_was_made(self) -> None:
        (middle, most), (_, out), (share, far) = self.skin["moved"], self.skin["let"], self.table["out"]
        self.assertIn(f"That moved the skin by {middle:.1f} cm at the middle corner and {most:.1f} cm at most. Where an outline then came through, the skin was let out over it, by up to {out:.1f} cm. Of the corners of the outlines {share:.1f}% are still outside the skin, by {far:.1f} cm at most.", self.page)

    def test_what_it_says_of_itself(self) -> None:
        for said in ("**It is not what a Triceratops looked like.**", "There is no living Triceratops, so nothing here can be held to the animal.", "**That skeleton is not one animal.**", "was not read.", "Only the abstract was read.", "seen in a search and not read", "**There are no scales.**", "No specialist has reviewed this."):
            self.assertIn(said, self.page)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_triceratops.py", "test_triceratops_saved.py"))
        self.assertIn(f"**The sums** have {sums} tests on a made-up animal of boxes, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|NOTICED|UNSEEN", self.page))

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/triceratops/v1/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        kinds, balance = self.skin["kinds"], self.table["balance"]
        for line in lines.values():
            self.assertIn(f"{self.skin['long'] / 100:.1f} m long", line)
            self.assertIn(f"holds {self.skin['litres']:,.0f} litres", line)
            self.assertIn(f"{self.full('all')} too full", line)
            self.assertIn("It has no scales", line)
        self.assertIn(f"An alligator's flesh covers {part(kinds['carried'])} of it, the skull {part(kinds['scan'])}, the outlines of its hands and feet {part(kinds['outline'])}, and {part(kinds['guessed'])} is guessed.", lines["README.md"])
        self.assertIn(f"with {part(balance['told'][1])} of its weight on its hands", lines["README.md"])
        self.assertIn(f"up to {self.full('forearm')} too full at the forearm", lines["README.md"])
        self.assertIn(f"{part(kinds['carried'])} the alligator's flesh, {part(kinds['scan'])} the scanned skull, {part(kinds['outline'])} the outlines of its hands and feet, and {part(kinds['guessed'])} guessed.", lines["ROADMAP.md"])
        self.assertIn(f"half of the corners of the head's outlines are within {self.table['skull'][0]:.1f} cm of the scanned skull", lines["ROADMAP.md"])
        self.assertIn(f"with the trunk {self.full('trunk')} and the forearm {self.full('forearm')}", lines["ROADMAP.md"])
        self.assertIn(f"it comes to {balance['tonnes']:.1f} tonnes, with {part(balance['told'][1])} on its hands", lines["ROADMAP.md"])

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/triceratops/v1/README.md" in one)
        source = self.table["source"]
        for page in (self.page, credits):
            for which, licence in (("outlines", "CC BY 4.0"), ("skull", "CC0"), ("base", "CC BY 4.0")):
                doi = source[which]["doi"]
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), {licence}", page)
        for which in ("outlines", "skull"):
            self.assertIn(f"`{source[which]['file']}`", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
