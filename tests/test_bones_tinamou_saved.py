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
from bones import breast

FOLDER = ROOT / "docs" / "bones" / "v49"
LIMBS = tuple(tool.LIMBS)
ROWS = {"Head": "head", "Neck": "neck", "Trunk": "trunk", "– its back": "back", "– its sides": "sides", "– its underside": "underside", "– the front of that": "front", "Tail": "tail", "Upper arm": "upper arm", "Forearm": "forearm", "Hand": "hand", "Thigh": "thigh", "Shank": "shank", "Foot": "foot", "All of these": "all"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def part(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    full: dict[str, Any]
    own: dict[str, Any]
    plain: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "tinamou.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.plain, cls.own, cls.full = (cls.table["ways"][way] for way in tool.WAYS)

    def most(self) -> str:
        """How far off the worst part of the limbs is."""
        return f"{max(self.full[one]['off'][0] for one in LIMBS):.1f} mm"

    def together(self, *parts: str) -> str:
        """How much of the tinamou's room some parts hold together."""
        rooms = [self.table["rooms"][one] for one in parts]
        return part(sum(one[1] * one[3] for one in rooms) / sum(one[1] for one in rooms))

    def test_the_result(self) -> None:
        middle, most = self.full["all"]["off"]
        self.assertIn(f"With the breast filled, half of the tinamou's skin is within {middle:.1f} mm of the chicken's skin laid on its bones, and nine tenths within {most:.1f} mm. One size for the whole bird gives {self.plain['all']['off'][0]:.1f} mm.", self.page)
        self.assertIn(f"The back is {self.full['back']['off'][0]:.1f} mm off, and no part of the legs and the wings more than {self.most()}.", self.page)
        self.assertIn(f"The breast and belly are {self.full['underside']['off'][0]:.1f} mm off, where they were {self.own['underside']['off'][0]:.1f} mm too thin before the filling.", self.page)
        self.assertIn(f"The front of the breast is still not right: it is {self.full['front']['off'][0]:.1f} mm too thin, and was {self.own['front']['off'][0]:.1f}.", self.page)
        # What is called too thin is, and not only off.
        for one in (self.own["underside"], self.own["front"], self.full["front"]):
            self.assertAlmostEqual(one["off"][0], -one["side"], places=3)

    def test_how_lean_the_chicken_is(self) -> None:
        over, rooms, fill = (self.table[one] for one in ("over", "rooms", "fill"))
        words, trunk = {5: "fifth", 16: "sixteenth"}, over["trunk"]
        self.assertIn(f"The authors list {trunk[7]} birds. At the trunk the chicken's skin takes {trunk[0]:.2f} times the room of the hull of its bones, which is the {words[trunk[5]]} lowest, and the tinamou's {trunk[1]:.2f} times, the {words[trunk[6]]}.", self.page)
        self.assertEqual([fill["chicken"], fill["tinamou"]], trunk[:2])
        self.assertIn(f"the chicken's trunk holds {part(rooms['trunk'][3])} of what the tinamou's own does.", self.page)
        self.assertIn(f"Here it was set to {fill['others']:.2f}, the middle one of the other birds, in which the tinamou has no say. The trunk then holds {part(rooms['trunk'][4])}.", self.page)
        self.assertIn(f"The quarter of birds with the leanest trunks are under {fill['quarters'][0]:.2f} and the quarter with the fullest over {fill['quarters'][1]:.2f}", self.page)
        self.assertIn(f"until the trunk took {fill['times']:.2f} times its room. Where most is added the flesh is {fill['thick']:.1f} times as thick.", self.page)
        self.assertIn(f"goes up by more than {breast.BACK:.0f}°, all of it where it goes down by more than {-breast.UNDER:.0f}°", self.page)
        caiman = json.loads(flat(ROOT / "docs" / "bones" / "v40" / "tailor.json"))["ways"]["own"]
        self.assertLess(abs(caiman["trunk"]["room"] - 1.0), 0.05)
        self.assertGreater(min(caiman[one]["room"] for one in ("forearm", "thigh", "shank", "foot")), 1.3)

    def test_what_was_chosen_for_the_breast(self) -> None:
        tried = self.table["tried"]
        alike, round_, down, under = (tried[name] for name in ("filled as the tinamou is", "filled all round", "all of it from the side line down", "none of it above the side line"))
        self.assertIn(f"the whole is {round_['all']['off'][0]:.1f} mm off, the back {round_['back']['off'][0]:.1f} mm and the underside {round_['underside']['off'][0]:.1f} mm.", self.page)
        self.assertIn(f"the underside is {down['underside']['off'][0]:.1f} mm off, and with none above that line {under['underside']['off'][0]:.1f} mm. Filled only as far as the tinamou itself is, the underside is {alike['underside']['off'][0]:.1f} mm off and the whole {alike['all']['off'][0]:.1f} mm.", self.page)
        self.assertIn("**Where the filling goes was chosen with the answer in sight.**", self.page)

    def test_the_table(self) -> None:
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| ") and not line.startswith("| |")]
        self.assertEqual([row[0] for row in rows], list(ROWS))
        for name, *cells in rows:
            one = ROWS[name]
            self.assertEqual(cells[:3], [f"{way[one]['off'][0]:.1f} mm" for way in (self.plain, self.own, self.full)], name)
            self.assertEqual(cells[3:6], [part(share) for share in self.table["rooms"][one][2:]] if one in self.table["rooms"] else ["–"] * 3, name)
            over = self.table["over"].get(one)
            self.assertEqual(cells[6:], [f"{over[2]:.1f} to {over[4]:.1f}", f"{over[0]:.1f}", f"{over[1]:.1f}"] if over else ["–"] * 3, name)

    def test_part_by_part(self) -> None:
        rooms, sides = self.table["rooms"], [self.own[one]["side"] for one in ("upper arm", "forearm", "hand")]
        self.assertIn(f"The thigh comes out at {part(rooms['thigh'][3])} and the shank at {part(rooms['shank'][3])}, though each is about 1 mm off. Together they hold {self.together('thigh', 'shank')}.", self.page)
        for one in ("thigh", "shank"):
            self.assertLess(abs(self.own[one]["off"][0] - 1.0), 0.3)
        self.assertIn(f"Their three parts together hold {self.together('upper arm', 'forearm', 'hand')}. The skin there is {min(sides):.1f} to {max(sides):.1f} mm too far out", self.page)
        self.assertIn(f"One tenth of the neck's places are more than {self.full['neck']['off'][1]:.1f} mm off", self.page)
        out = self.table["out"]
        self.assertIn(f"Of the corners of the tinamou's bones {out['full']:.1f}% are outside the filled skin, and {out['own']:.1f}% before the filling, where {out['size']:.1f}% are by one size. Of its own joined skin {out['other']:.1f}% are.", self.page)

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
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_cuts.py", "test_bones_breast.py", "test_bones_tinamou.py"), ("test_bones_tinamou_saved.py",)))
        self.assertIn(f"**The sums** have {sums} tests on made-up birds and made-up pieces whose places are known, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN", self.page))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["tinamou.webp", "where.webp", "slices.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())

        def each(one: str) -> str:
            return "{:.1f}, {:.1f} and {:.1f}".format(*(way[one]["off"][0] for way in (self.plain, self.own, self.full)))

        self.assertIn(", ".join(f"{one} {each(one)}" for one in ("back", "sides", "underside", "thigh", "foot")) + ".", found["slices.webp"])

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v49/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        before, after, front = (way[one]["off"][0] for way, one in ((self.own, "underside"), (self.full, "underside"), (self.full, "front")))
        for line in lines.values():
            self.assertIn(f"one size for the whole bird gives {self.plain['all']['off'][0]:.1f} mm", line)
            self.assertIn(f"The back is {self.full['back']['off'][0]:.1f} mm off and no part of the legs and the wings more than {self.most()}.", line)
            self.assertIn("the fifth lowest", line)
            self.assertIn(f"he front of the breast is still {front:.1f} mm too thin", line)
        self.assertIn(f"is {self.full['all']['off'][0]:.1f} mm from the tinamou's own by the middle place", lines["README.md"])
        self.assertIn(f"The breast and belly are {after:.1f} mm off, from {before:.1f} mm too thin", lines["README.md"])
        self.assertIn(f"The breast and belly came out {before:.1f} mm too thin.", lines["ROADMAP.md"])
        self.assertIn(f"it brings the breast and belly to {after:.1f} mm", lines["ROADMAP.md"])
        self.assertIn(f"Half of the tinamou's skin is then within {self.full['all']['off'][0]:.1f} mm of the carried one", lines["ROADMAP.md"])
        self.assertIn(f"it holds {part(self.table['rooms']['all'][4])} of the tinamou's room.", lines["ROADMAP.md"])
        self.assertIn(f"ends {self.table['put']['gap']:.2f} mm from the piece put back from the skull.", lines["ROADMAP.md"])

    def test_the_pages_that_link_to_it(self) -> None:
        for study, said in (("v40", "*Note, 2 January 2027: [Bones V49](../v49/README.md) asks the same of the bird base, with a chicken's skin on a tinamou's bones.*"), ("v48", "[Bones V49: this bird's skin on another bird's bones](../v49/README.md)")):
            self.assertIn(said, flat(ROOT / "docs" / "bones" / study / "README.md"))
        self.assertIn("[Bones V49](../bones/v49/README.md) lays its skin on a tinamou's bones: the back and the limbs come out right and the breast too thin, so it gives the base one number for how full the breast is.", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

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
