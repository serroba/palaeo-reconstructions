"""What Bones V51's page, the pages that link to it, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_microraptor as tool
import bones_velociraptor as draft

FOLDER = ROOT / "docs" / "bones" / "v51"
ROWS = {"Neck": "neck", "Trunk": "trunk", "Upper arm": "upper arm", "Forearm": "forearm", "Hand, to the knuckles": "hand", "Thigh": "thigh", "Shank": "shank", "Foot, to the toes": "foot"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def part(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    skin: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "microraptor.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.skin = cls.table["skin"]

    def at(self, what: str, place: float) -> tuple[str, str]:
        """How wide a fossil and the draft are at one place."""
        wide, own = next((wide, own) for where, wide, own in self.table["fossils"][what] if where == place)
        return part(wide), part(own)

    def test_the_result(self) -> None:
        one, kinds = self.skin, self.skin["kinds"]
        self.assertIn(f"The animal stands {one['hip'] / 10:.0f} cm high at the hip, is {one['long'] / 10:.0f} cm long and holds {one['litres']:.2f} litres. The chicken's skin covers {part(kinds['carried'])} of it, {part(kinds['outline'])} is the outlines themselves under an even skin, and {part(kinds['guessed'])} is guessed.", self.page)
        self.assertEqual(sum(int(part(kinds[kind])[:-1]) for kind in draft.KINDS), 100)

    def test_the_shin(self) -> None:
        (relative, own), (itself, _) = self.at("shin.anchiornis", 0.5), self.at("shin.microraptor", 0.5)
        self.assertIn(f"Halfway down it is {own} as wide as it is long, where *Anchiornis* has {relative}.", self.page)
        self.assertEqual(sorted(self.at("shin.anchiornis", 0.8)), ["8%", "9%"])
        self.assertIn("Four fifths of the way down both have 8 or 9%.", self.page)
        relative, near = self.at("shin.anchiornis", 0.25)
        self.assertIn(f"Nearer the knee the draft is the thinner, at {near} where the fossil has {relative}.", self.page)
        low, thin = self.at("shin.microraptor", 0.75)
        self.assertIn(f"Three quarters of the way down it is {low} as wide as it is long, where the draft has {thin}.", self.page)
        self.assertIn(f"the draft's shin is {own} as wide as it is long, where *Anchiornis* has {self.at('shin.anchiornis', 0.5)[0]} and *Microraptor* itself {itself}.", flat(ROOT / "ROADMAP.md"))
        # "Like" is within four hundredths of the shin's length all the way, give or take, and "nearly twice" is that.
        self.assertLess(max(abs(wide - own) for _, wide, own in self.table["fossils"]["shin.anchiornis"]), 0.045)
        self.assertTrue(all(1.7 < wide / own < 2.0 for where, wide, own in self.table["fossils"]["shin.microraptor"] if where >= 0.75))

    def test_the_tail(self) -> None:
        relative, own = self.at("tail.anchiornis", 1.92)
        outline = next(deep for place, deep in self.table["fossils"]["outline"] if place == 1.92)
        self.assertIn(f"Two shins behind the hip it is {own} as deep as the shin is long, where *Anchiornis* has {relative}. The outline of the tail bones is {part(outline)} there", self.page)
        for (_, wide, own_), (_, deep) in zip(self.table["fossils"]["tail.anchiornis"], self.table["fossils"]["outline"], strict=True):
            self.assertLess(wide, deep)
            self.assertLess(deep, own_)

    def test_the_pictures(self) -> None:
        words = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(words), ["microraptor.webp", "fossils.webp", "kinds.webp"])
        for name, one in words.items():
            self.assertGreater(len(one), 150)
            self.assertTrue((FOLDER / name).is_file())
        some = self.table["fossils"]
        own, relative, itself, tail, thin = ([part(one[n]) for one in some[name]] for name, n in (("shin.anchiornis", 2), ("shin.anchiornis", 1), ("shin.microraptor", 1), ("tail.anchiornis", 2), ("tail.anchiornis", 1)))
        self.assertIn(f"The draft falls from {own[0]} of its length a quarter of the way down to {own[5]} near the ankle, and the orange dots of Anchiornis fall with it from {relative[0]} to {relative[-1]}.", words["fossils.webp"])
        self.assertEqual((min(itself), max(itself)), ("16%", "18%"))
        self.assertIn("The grey dots of Microraptor stay at 16 to 18% all the way.", words["fossils.webp"])
        self.assertIn(f"The draft falls from {tail[0]} near the hip to {tail[4]} and stays at 11 to 13%.", words["fossils.webp"])
        self.assertEqual((min(tail[4:]), max(tail[4:])), ("11%", "13%"))
        self.assertIn(f"The dots of Anchiornis lie below both and fall from {thin[0]} to {thin[-1]}.", words["fossils.webp"])

    def test_the_sizes(self) -> None:
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| ") and not line.startswith(("| Bone", "| ---"))]
        self.assertEqual(rows, [[name, *(f"{one:.2f}" for one in self.table["laid"][bone])] for name, bone in ROWS.items()])
        self.assertEqual(set(ROWS.values()), set(self.table["laid"]))

    def test_whether_it_stands_and_what_it_holds(self) -> None:
        behind = -self.table["tails"]["whole"] * (self.skin["tip"] - self.skin["base"])
        self.assertIn(f"its middle is over its toes, {part(self.skin['under'])} of the way along the longest. With half of a crocodilian's tail muscle it would be {part(self.table['tails']['half'])} of the way along. With all of it, it would be {behind:.0f} mm behind where the toe begins.", self.page)
        low, middle, _ = self.table["rule"]["all"]
        self.assertIn(f"it would hold {middle:.2f} litres, and by the leaner quarter {low:.2f}.", self.page)
        self.assertLess(self.skin["litres"], low)

    def test_the_neck(self) -> None:
        neck = self.table["neck"]
        self.assertIn(f"Its flesh is then {neck['straight']:.1f} times its bones' hull, and the middle one of the authors' birds has {neck['birds'][1]:.1f}. With the neck bent it was {neck['bent']:.1f}. That makes this neck {neck['wider']:.2f} times as wide.", self.page)
        self.assertAlmostEqual(neck["straight"] / neck["bent"], neck["wider"] ** 2, places=2)
        self.assertLess(neck["bent"], neck["birds"][0])
        self.assertIn(f"the Velociraptor's neck should be {neck['wider']:.2f} times as wide", flat(ROOT / "ROADMAP.md"))

    def test_how_it_was_made(self) -> None:
        (middle, most), (_, out), chosen, flesh = self.skin["moved"], self.skin["let"], self.table["chosen"], self.table["flesh"]
        self.assertIn(f"Taking the edges off moved the skin by {middle:.1f} mm at the middle corner and {most:.1f} mm at most. The skin was let out by up to {out:.1f} mm where an outline came through.", self.page)
        self.assertEqual(self.table["out"][0], 0.0)
        self.assertLess(self.table["out"][1], 0.0)
        self.assertIn(f"under an even skin of {chosen['over']:.1f} mm.", self.page)
        self.assertIn(f"The skin within {tool.PLAN.flat:.0f} mm of it was drawn flat.", self.page)
        self.assertIsNone(chosen["tail"])
        self.assertEqual({name: chosen[name] for name in draft.chose(tool.PLAN)}, json.loads(json.dumps(draft.chose(tool.PLAN))))
        self.assertIn(f"They have {flesh['Hand'][0]:.1f} and {flesh['Pes'][0]:.1f} times the room of their outlines, where the middle one of the birds has {flesh['Hand'][1]:.1f} and {flesh['Pes'][1]:.1f}.", self.page)

    def test_the_grid(self) -> None:
        """The drawing tool runs only in Blender, so its settings are read as text."""
        grid = re.search(r"^GRID = .*cell=([\d.]+), closed=([\d.]+),", flat(ROOT / "tools" / "bones_microraptor_view.py"), re.MULTILINE)
        assert grid is not None
        self.assertIn(f"on a grid of {float(grid[1]):.1f} mm, and gaps of up to {2.0 * float(grid[2]):.0f} mm between them were closed.", self.page)

    def test_what_it_says_of_itself(self) -> None:
        for said in ("**It is not what a Microraptor looked like.**", "**The first toe is missing.**", "**Two fossils are not a measure.**", "**It does not move.**", "Another team took 0.68 kg", "read only in the parts that bear on this", "No specialist has reviewed this."):
            self.assertIn(said, self.page)
        self.assertNotIn("I", self.table["chosen"]["toes"])

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_microraptor.py", "test_bones_microraptor_saved.py"))
        self.assertIn(f"have {sums} tests on made-up shapes whose answer is known, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN", self.page))

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v51/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        kinds, (relative, own) = self.skin["kinds"], self.at("shin.anchiornis", 0.5)
        for line in lines.values():
            self.assertIn(f"{self.skin['litres']:.2f} litres", line)
            self.assertIn("feathers", line)
        self.assertIn(f"The chicken's skin covers {part(kinds['carried'])} of it, {part(kinds['outline'])} is the outlines themselves and {part(kinds['guessed'])} is guessed. Halfway down, its shin is {own} as wide as it is long, where a fossil relative, *Anchiornis*, has {relative}.", lines["README.md"])
        self.assertIn(f"It is {self.skin['long'] / 10:.0f} cm long and {self.skin['hip'] / 10:.0f} cm high at the hip and holds {self.skin['litres']:.2f} litres, where the birds' middle one would give {self.table['rule']['all'][1]:.2f}. Its middle is {part(self.skin['under'])} of the way along its longest toe. {part(kinds['carried'])} of its surface is the chicken's, {part(kinds['outline'])} outlines and {part(kinds['guessed'])} guessed.", lines["ROADMAP.md"])

    def test_the_pages_that_link_to_it(self) -> None:
        self.assertIn("[Bones V51: a Microraptor, and why the neck here is too thin](../v51/README.md)", flat(ROOT / "docs" / "bones" / "v50" / "README.md"))
        self.assertIn("[Bones V51](../bones/v51/README.md) does the same for a Microraptor", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/bones/v51/README.md" in one)
        source = self.table["source"]
        for page in (self.page, credits):
            for doi in (f"{source['outlines']['doi']}.v2", source["anchiornis"]["doi"], source["microraptor"]["doi"], "10.1038/s41467-023-37317-y"):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), CC BY 4.0", page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source"))]))
        for what, some in tool.FOSSILS.items():
            for whose, read in some.items():
                self.assertEqual([(place, wide) for place, wide, _ in self.table["fossils"][f"{what}.{whose}"]], read)


if __name__ == "__main__":
    unittest.main()
