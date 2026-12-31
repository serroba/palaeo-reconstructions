"""What Bones V40's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_tailor as tool
from bones import tailor

FOLDER = ROOT / "docs" / "bones" / "v40"
BODY = ("neck", "trunk", "tail")
LIMBS = ("upper arm", "forearm", "thigh", "shank", "foot")


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def share(value: float) -> str:
    return f"{100 * value:.0f}%"


def tenth(value: float) -> str:
    """To one place. The table keeps four figures, so a value that ends in a five there was a little more or less, and here it was more."""
    return f"{value + 1e-9:.1f}"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    own: dict[str, Any]
    plain: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "tailor.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.own, cls.plain = cls.table["ways"]["own"], cls.table["ways"]["size"]

    def over(self, part: str) -> int:
        """How many hundredths too full a part comes out by its own bones."""
        return round(100 * self.own[part]["room"]) - 100

    def test_the_result(self) -> None:
        trunk, plain = self.own["trunk"], self.plain["trunk"]
        self.assertIn(f"Its trunk then takes {share(trunk['room'])} of the room the caiman's own does and lies {trunk['off'][0]:.1f} mm from its skin.", self.page)
        self.assertIn(f"One size for the whole animal gives {share(plain['room'])} and {plain['off'][0]:.1f} mm.", self.page)
        rest = [self.over(part) for part in (*BODY, *LIMBS) if part not in ("trunk", "upper arm")]
        self.assertIn(f"The upper arm comes to {share(self.own['upper arm']['room'])}. The neck, the tail and every other part of the limbs come out {min(rest)}% to {max(rest)}% too full.", self.page)
        rooms = self.table["rooms"]["upper arm"]
        self.assertIn(f"By the hulls of the bones alone it would be {100 * rooms[2] / rooms[1] - 100:.0f}% too full", self.page)

    def test_the_seven(self) -> None:
        kin = self.table["kin"]
        self.assertEqual({one["of"] for one in kin.values()}, {7})
        self.assertEqual([part for part, one in kin.items() if one["places"][1] == 1], ["neck", "forearm", "foot"])
        self.assertEqual([part for part, one in kin.items() if one["places"][0] == 6], ["neck", "upper arm", "forearm", "thigh", "shank"])
        self.assertIn("The authors list seven crocodilians. For its bones this caiman is the leanest of the seven at the neck, the forearm and the foot. The alligator is the second fullest at the neck, the upper arm, the forearm, the thigh and the shank.", self.page)
        spread = {part: one["all"][2] / one["all"][0] for part, one in kin.items()}
        self.assertEqual(min(spread, key=lambda part: spread[part]), "trunk")
        self.assertLess(spread["trunk"], 1.35)
        low, middle, high = kin["trunk"]["all"]
        self.assertIn(f"where they run from {100 - 100 * low / middle:.0f}% below the middle one to {100 * high / middle - 100:.0f}% above it", self.page)
        self.assertGreater(min(one for part, one in spread.items() if part != "trunk"), 1.6)

    def test_part_by_part(self) -> None:
        rows = 0
        for part in (*BODY, *LIMBS, "all"):
            one, two = self.plain[part], self.own[part]
            kin = self.table["kin"].get(part)
            last = [f"{tenth(kin['all'][0])} to {tenth(kin['all'][2])}", *map(tenth, kin["two"])] if kin else ["–"] * 3
            cells = [share(one["room"]), share(two["room"]), f"{one['off'][0]:.1f} mm", f"{two['off'][0]:.1f} mm", *last]
            self.assertIn(f"| {'All of these' if part == 'all' else part.capitalize()} | {' | '.join(cells)} |", self.page)
            rows += 1
        self.assertEqual(self.page.count("\n| "), rows + 1)

    def test_where_one_size_does_better(self) -> None:
        better = [part for part in (*BODY, *LIMBS) if abs(self.plain[part]["room"] - 1) < abs(self.own[part]["room"] - 1) and self.plain[part]["off"][0] < self.own[part]["off"][0]]
        self.assertEqual(better, ["neck", "tail", "thigh", "shank", "foot"])
        self.assertIn("**At the neck, the tail, the thigh, the shank and the foot one size does better.**", self.page)
        size = self.table["size"]
        for part in better[2:]:
            self.assertLess(size, min(self.table["fit"][part]["long"], self.table["fit"][part]["wide"]))
        for part in ("neck", "tail"):
            self.assertLess(size, sum(self.table["fit"][part]["side"]) / 2 + 0.09)

    def test_the_leanness_without_carrying(self) -> None:
        thigh, (mine, theirs, _) = self.table["fit"]["thigh"], self.table["rooms"]["thigh"]
        self.assertIn(f"The caiman's thigh bone is {thigh['long']:.2f} times as long as the alligator's and {thigh['wide']:.2f} times as wide. That would give its thigh {share(thigh['long'] * thigh['wide'] ** 2)} of the room of the alligator's. It has {share(theirs / mine)}.", self.page)
        one, two = self.table["over"]["tail"]
        said = f"{one:.1f} times the room of the hulls"
        self.assertIn(f"the alligator's skin takes {said} and the caiman's {two:.1f} times", self.page)
        self.assertIn(said, flat(ROOT / "docs" / "body-volume" / "direction-v2" / "README.md"))
        self.assertIn(f"and the caiman's {two:.1f} times, so the two differ more", flat(ROOT / "docs" / "body-volume" / "direction-v2" / "README.md"))

    def test_the_hulls(self) -> None:
        rooms = self.table["rooms"]
        self.assertIn(f"It gives {share(rooms['all'][2] / rooms['all'][1])} for all of these parts together and {share(rooms['trunk'][2] / rooms['trunk'][1])} for the trunk.", self.page)
        worst = max(abs(ratio / listed - 1) for part in LIMBS for ratio, listed in zip(self.table["over"][part], self.table["kin"][part]["two"], strict=True))
        self.assertLess(worst, 0.02)
        self.assertGreater(worst, 0.01)
        self.assertIn("It is within 2% of what the authors list for both animals.", self.page)

    def test_how_the_bones_lie(self) -> None:
        fit, count = self.table["fit"], self.table["count"]
        holds = [fit[part]["holds"] for part in LIMBS]
        self.assertIn(f"and their hulls hold {share(min(holds))} to {share(max(holds))} of what the caiman's do.", self.page)
        for parts, said in ((LIMBS, "The limb bones lie {} to {} mm from the caiman's,"), (BODY, "The backbones lie {} to {} mm from each other.")):
            off = [one for part in parts for one in fit[part]["off"]]
            self.assertIn(said.format(f"{min(off):.1f}", f"{max(off):.1f}"), self.page)
        self.assertIn(f"counted by the tips of their spines, {count['both']} in both", self.page)
        self.assertEqual(count["more"], 3)
        self.assertIn("The alligator has three more at the end of its tail.", self.page)
        (one, two), (three, four) = count["joints"]["shoulder"], count["joints"]["hip"]
        self.assertIn(f"The shoulder lies beside vertebra {one:.1f} in one and {two:.1f} in the other, and the hip beside {three:.1f} and {four:.1f}, which were not used to count.", self.page)

    def test_what_else_was_tried(self) -> None:
        ways, tried = self.table["ways"], self.table["tried"].values()
        self.assertIn(f"They give {share(ways['long']['all']['room'])} and {share(ways['girth']['all']['room'])} over all, and the trunk {share(ways['long']['trunk']['room'])} and {share(ways['girth']['trunk']['room'])}.", self.page)
        room, off = [one["room"] for one in tried], [one["off"][0] for one in tried]
        self.assertEqual((len(room), self.table["chosen"]["evened"]), (4, 5))
        self.assertEqual({share(one) for one in room}, {"119%"})
        self.assertIn(f"gives 119% over all each time and {min(off):.1f} to {max(off):.1f} mm.", self.page)
        self.assertIn(f"asked after at {self.table['asked']:,} places, {self.table['chosen']['asked']:.0f} mm apart", self.page)

    def test_the_end_of_the_tail(self) -> None:
        tip = self.table["tip"]
        self.assertIn(f"Behind the {tip['behind']:.0f}th vertebra the caiman's bones reach only {tip['reach'][0]:.1f} to {tip['reach'][1]:.1f} mm from their middle in the scan. The skin carried there takes {share(tip['room'])} of the room it should.", self.page)

    def test_the_pictures_words(self) -> None:
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["tailor.webp", "slices.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        for said in (f"the {part} {share(self.plain[part]['room'])} {by}and {share(self.own[part]['room'])}" for part, by in (("trunk", "by one size "), ("neck", ""), ("tail", ""))):
            self.assertIn(said, found[1][0])

    def test_the_two_front_pages(self) -> None:
        kin = self.table["kin"]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v40/README.md" in one)
            for said in (share(self.own["trunk"]["room"]), f"where one size for the whole animal gives {share(self.plain['trunk']['room'])}", f"The neck and the tail come out {self.over('neck')}% and {self.over('tail')}% too full"):
                self.assertIn(said, line)
        self.assertIn(f"the foot {self.over('foot')}%", flat(ROOT / "ROADMAP.md"))
        self.assertIn(f"skin takes {tenth(kin['trunk']['all'][0])} to {tenth(kin['trunk']['all'][2])} times the room of the bones' hull at the trunk, and {tenth(kin['neck']['all'][0])} to {tenth(kin['neck']['all'][2])} times at the neck", flat(ROOT / "ROADMAP.md"))
        self.assertIn("this caiman is the leanest at the neck, the forearm and the foot", flat(ROOT / "README.md"))
        for name in ("docs/bones/v39/README.md", "docs/handoffs/alligator-v7.md"):
            self.assertIn("v40/README.md", flat(ROOT / name))

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_tailor.py", "test_bones_tailor_saved.py"))
        self.assertIn(f"have {sums} tests on made-up shapes whose answers are known, and {pages} more hold", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|AFTER", self.page))

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        self.assertEqual(sorted(source), ["base", "nearest", "other", "shrinks", "volumes"])
        for one in source.values():
            self.assertIn(f"https://doi.org/{one['doi']}", self.page)
        self.assertEqual(self.table["version"], tool.VERSION)
        self.assertEqual(self.table["source"], tool.SOURCES)
        self.assertEqual(self.table["chosen"], {"evened": tailor.EVEN, "keep": tailor.KEEP, "asked": tool.ASKED})
        self.assertEqual(self.table["tip"]["behind"], tool.TIP)
        self.assertIn("No specialist has reviewed this.", self.page)


if __name__ == "__main__":
    unittest.main()
