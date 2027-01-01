"""What Bones V49's page, the pages that link to it, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_tinamou as tool

FOLDER = ROOT / "docs" / "bones" / "v49"
LIMBS = tuple(tool.LIMBS)
ROWS = {"Head": "head", "Neck": "neck", "Trunk": "trunk", "– its back": "back", "– its sides": "sides", "– its underside": "underside", "Tail": "tail", "Upper arm": "upper arm", "Forearm": "forearm", "Hand": "hand", "Thigh": "thigh", "Shank": "shank", "Foot": "foot", "All of these": "all"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def part(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    own: dict[str, Any]
    plain: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "tinamou.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.own, cls.plain = cls.table["ways"]["own"], cls.table["ways"]["size"]

    def most(self) -> str:
        """How far off the worst part of the limbs is."""
        return f"{max(self.own[one]['off'][0] for one in LIMBS):.1f} mm"

    def together(self, *parts: str) -> str:
        """How much of the tinamou's room some parts hold together."""
        rooms = [self.table["rooms"][one] for one in parts]
        return part(sum(one[1] * one[3] for one in rooms) / sum(one[1] for one in rooms))

    def test_the_result(self) -> None:
        middle, most = self.own["all"]["off"]
        self.assertIn(f"Half of the tinamou's skin is within {middle:.1f} mm of the chicken's skin laid on its bones, and nine tenths within {most:.1f} mm. One size for the whole bird gives {self.plain['all']['off'][0]:.1f} mm.", self.page)
        self.assertIn(f"The back is {self.own['back']['off'][0]:.1f} mm off, and no part of the legs and the wings more than {self.most()}.", self.page)
        under = self.own["underside"]
        self.assertAlmostEqual(under["off"][0], -under["side"], places=3)
        self.assertIn(f"The tinamou's breast and belly stand {under['off'][0]:.1f} mm further out, and the carried trunk holds {part(self.table['rooms']['trunk'][3])} of what its own does.", self.page)

    def test_how_lean_the_chicken_is(self) -> None:
        over, rooms = self.table["over"]["trunk"], self.table["rooms"]["trunk"]
        words = {5: "fifth", 16: "sixteenth"}
        self.assertIn(f"The authors list {over[7]} birds. At the trunk the chicken's skin takes {over[0]:.2f} times the room of the hull of its bones, which is the {words[over[5]]} lowest, and the tinamou's {over[1]:.2f} times, the {words[over[6]]}.", self.page)
        self.assertIn(f"the carried trunk would hold {part(rooms[3] * over[1] / over[0])} and not {part(rooms[3])}.", self.page)
        caiman = json.loads(flat(ROOT / "docs" / "bones" / "v40" / "tailor.json"))["ways"]["own"]
        self.assertLess(abs(caiman["trunk"]["room"] - 1.0), 0.05)
        self.assertGreater(min(caiman[one]["room"] for one in ("forearm", "thigh", "shank", "foot")), 1.3)

    def test_the_table(self) -> None:
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| ") and not line.startswith("| |")]
        self.assertEqual([row[0] for row in rows], list(ROWS))
        for name, *cells in rows:
            one = ROWS[name]
            self.assertEqual(cells[:2], [f"{way[one]['off'][0]:.1f} mm" for way in (self.plain, self.own)], name)
            self.assertEqual(cells[2:4], [part(share) for share in self.table["rooms"][one][2:]] if one in self.table["rooms"] else ["–", "–"], name)
            over = self.table["over"].get(one)
            self.assertEqual(cells[4:], [f"{over[2]:.1f} to {over[4]:.1f}", f"{over[0]:.1f}", f"{over[1]:.1f}"] if over else ["–"] * 3, name)

    def test_part_by_part(self) -> None:
        rooms, sides = self.table["rooms"], [self.own[one]["side"] for one in ("upper arm", "forearm", "hand")]
        self.assertIn(f"The thigh comes out at {part(rooms['thigh'][3])} and the shank at {part(rooms['shank'][3])}, though each is about 1 mm off. Together they hold {self.together('thigh', 'shank')}.", self.page)
        for one in ("thigh", "shank"):
            self.assertLess(abs(self.own[one]["off"][0] - 1.0), 0.3)
        self.assertIn(f"Their three parts together hold {self.together('upper arm', 'forearm', 'hand')}. The skin there is {min(sides):.1f} to {max(sides):.1f} mm too far out", self.page)
        self.assertLess(self.plain["underside"]["off"][0], self.own["underside"]["off"][0])
        self.assertIn(f"One tenth of the neck's places are more than {self.own['neck']['off'][1]:.1f} mm off", self.page)
        out = self.table["out"]
        self.assertIn(f"Of the corners of the tinamou's bones {out['own']:.1f}% are outside the carried skin, where {out['size']:.1f}% are by one size. Of its own joined skin {out['other']:.1f}% are.", self.page)

    def test_how_it_was_made(self) -> None:
        put, fit = self.table["put"], self.table["fit"]
        self.assertLess(max(put["hull"].values()), 0.03)
        self.assertIn("They lie within 0.03 mm of them.", self.page)
        necks = [one for name, one in put["cut"].items() if name.startswith("neck")]
        self.assertEqual(len(necks), 7)
        self.assertIn(f"with the thigh, {put['cut']['trunk'][0]} of them, and the neck's seven pieces one after another, {min(one[0] for one in necks)} to {max(one[0] for one in necks)} of them. The best place next to each of these shares {min(one[1] for one in put['cut'].values())} to {max(one[1] for one in put['cut'].values())}.", self.page)
        self.assertIn(f"They end {put['gap']:.2f} mm apart.", self.page)
        ends = [far for one in (*tool.WHOLE, *LIMBS) for far in fit[one]["off"]]
        self.assertIn(f"They end {min(ends):.1f} to {max(ends):.1f} mm from the tinamou's, by the middle corner.", self.page)
        neck = fit["neck"]
        self.assertIn(f"The chicken's is {neck['lengths'][0]:.0f} mm long, along a line through its bones, and the tinamou's {neck['lengths'][1]:.0f} mm.", self.page)
        self.assertIn(f"is made {neck['wide']:.2f} times as wide. The tinamou's skull is also rolled by {abs(neck['roll']):.0f}° against its neck", self.page)
        self.assertIn(f"asked after at {self.table['asked']:,} places, {tool.ASKED:.0f} mm apart.", self.page)

    def test_how_it_was_checked(self) -> None:
        self.assertLess(max(most for _, most in self.table["copy"].values()), 0.08)
        self.assertIn("At the turns this study uses every bone ends within 0.08 mm.", self.page)
        rolled, wide = (self.table["tried"][name] for name in ("the neck's roll left out", "the neck as wide as it is long"))
        self.assertIn(f"With the neck's roll left out the whole is {rolled['all']['off'][0]:.1f} mm off and the neck {rolled['neck']['off'][0]:.1f} mm. With the neck made as wide as it is long they are {wide['all']['off'][0]:.1f} mm and {wide['neck']['off'][0]:.1f} mm.", self.page)
        self.assertIn("No specialist has reviewed this.", self.page)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_cuts.py", "test_bones_tinamou.py"), ("test_bones_tinamou_saved.py",)))
        self.assertIn(f"**The sums** have {sums} tests on made-up birds and made-up pieces whose places are known, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN", self.page))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["tinamou.webp", "where.webp", "slices.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())

        def both(one: str) -> tuple[str, str]:
            return f"{self.plain[one]['off'][0]:.1f}", f"{self.own[one]['off'][0]:.1f}"

        self.assertIn("back {} and {} mm, sides {} and {}, underside {} and {}, thigh {} and {}, foot {} and {}.".format(*(one for name in ("back", "sides", "underside", "thigh", "foot") for one in both(name))), found["slices.webp"])

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v49/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        for line in lines.values():
            self.assertIn(f"one size for the whole bird gives {self.plain['all']['off'][0]:.1f} mm", line)
            self.assertIn(f"The back is {self.own['back']['off'][0]:.1f} mm off and no part of the legs and the wings more than {self.most()}. The breast and belly come out {self.own['underside']['off'][0]:.1f} mm too thin", line)
            self.assertIn("the fifth lowest", line)
        self.assertIn(f"is {self.own['all']['off'][0]:.1f} mm from the tinamou's own by the middle place", lines["README.md"])
        self.assertIn(f"Half of the tinamou's skin is within {self.own['all']['off'][0]:.1f} mm of it", lines["ROADMAP.md"])
        self.assertIn(f"it holds {part(self.table['rooms']['all'][3])} of the tinamou's room.", lines["ROADMAP.md"])
        self.assertIn(f"ends {self.table['put']['gap']:.2f} mm from the piece put back from the skull.", lines["ROADMAP.md"])

    def test_the_pages_that_link_to_it(self) -> None:
        for study, said in (("v40", "*Note, 2 January 2027: [Bones V49](../v49/README.md) asks the same of the bird base, with a chicken's skin on a tinamou's bones.*"), ("v48", "[Bones V49: this bird's skin on another bird's bones](../v49/README.md)")):
            self.assertIn(said, flat(ROOT / "docs" / "bones" / study / "README.md"))
        self.assertIn("[Bones V49](../bones/v49/README.md) lays its skin on a tinamou's bones: the back and the limbs come out right and the breast too thin, so how full the breast is has to be chosen.", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/bones/v49/README.md" in one)
        for page in (self.page, credits):
            for doi in (self.table["source"]["other"]["doi"], "10.1038/s41598-017-16297-2"):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), CC BY 4.0", page)
            self.assertIn(f"*{self.table['source']['other']['animal']}*", page)
        self.assertEqual((self.table["version"], self.table["source"]), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", "supposed", *(name for name in self.table if name not in ("about", "version", "source", "drawn"))]))


if __name__ == "__main__":
    unittest.main()
