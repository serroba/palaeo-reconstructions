"""What Bones V41's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_lean as tool
from bones import lean

FOLDER = ROOT / "docs" / "bones" / "v41"
CALLED = {"Osteolaemus_tetraspis": "a dwarf crocodile", "Melanosuchus_niger": "a black caiman", "Alligator_mississippiensis": "the alligator"}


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
    skins: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "lean.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.skins = cls.table["skins"]

    def two(self, name: str) -> tuple[str, str]:
        """How much room a skin takes over all, and how far off it is."""
        return share(self.skins[name]["all"]["room"]), f"{self.skins[name]['all']['off'][0]:.1f} mm"

    def test_the_result(self) -> None:
        kinds = self.table["kinds"]
        one, bird = kinds["crocodilian"], kinds["bird"]
        self.assertIn(f"from the other crocodilians alone is off by {share(one['plain'][0])}, by the middle error. With one number read from the rest of its body it is off by {share(one['told'][0])}.", self.page)
        self.assertIn(f"In birds the same number does not help: {share(bird['plain'][0])} without it and {share(bird['told'][0])} with it.", self.page)
        self.assertGreater(bird["told"][0], bird["plain"][0])
        (room, off), (lean_room, lean_off), (full_room, full_off), (base, far) = (self.two(name) for name in ("middle", "lean", "full", "base"))
        self.assertIn(f"takes {room} of the caiman's own room and lies {off} from its skin. At the leanest of them it takes {lean_room} and lies {lean_off} from it, and at the fullest {full_room} and {full_off}. Bones V40 had {base} and {far}.", self.page)

    def test_where_it_does_not_reach(self) -> None:
        self.assertEqual(self.table["inside"], ["neck", "tail", "upper arm", "thigh"])
        self.assertEqual(self.table["inside"], [part for part in tool.PARTS if self.skins["lean"][part]["room"] <= 1.0 <= self.skins["full"][part]["room"]])
        self.assertIn("The caiman's own neck, tail, upper arm and thigh lie between the leanest and the fullest. Its forearm, shank and foot are leaner than the leanest setting makes them, the foot by half.", self.page)
        for part in ("forearm", "shank", "foot"):
            self.assertGreater(self.skins["lean"][part]["room"], 1.05)
        self.assertAlmostEqual(1.0 / self.skins["lean"]["foot"]["room"], 0.5, delta=0.02)

    def test_part_by_part(self) -> None:
        rows = 0
        for part in (*tool.PARTS, "all"):
            every = [self.skins[name][part] for name in ("base", *tool.SETTINGS)]
            cells = [*(share(one["room"]) for one in every), *(f"{tenth(one['off'][0])} mm" for one in every)]
            self.assertIn(f"| {'All of these' if part == 'all' else part.capitalize()} | {' | '.join(cells)} |", self.page)
            rows += 1
        self.assertEqual(self.page.count("\n| "), rows + 1)

    def test_against_the_table_before(self) -> None:
        before = json.loads(flat(ROOT / "docs" / "bones" / "v40" / "tailor.json"))["ways"]["own"]
        base = self.skins["base"]
        self.assertIn(f"That changed its neck from {share(before['neck']['room'])} to {share(base['neck']['room'])} and nothing else here by more than a hundredth.", self.page)
        for part in (*tool.PARTS, "all"):
            if part != "neck":
                self.assertLess(abs(base[part]["room"] - before[part]["room"]), 0.01, part)

    def test_the_number(self) -> None:
        dial = self.table["dial"]
        numbers = dial["animals"]
        self.assertEqual(len(numbers), 6)
        least, most = min(numbers, key=numbers.get), max(numbers, key=numbers.get)
        self.assertEqual((self.skins["lean"]["number"], self.skins["full"]["number"]), (numbers[least], numbers[most]))
        self.assertIn(f"The leanest of the six is {CALLED[least]}, at {share(math.exp(numbers[least]))} of the middle, and the fullest {CALLED[most]}, at {share(math.exp(numbers[most]))}. The alligator is at {share(math.exp(numbers[tool.BASE]))}.", self.page)
        six, caiman = dial["six"], dial["caiman"]
        self.assertIn(f"With it a part is guessed to {share(six['told'][0])}, and to {share(six['trunk too'][0])} if the trunk follows too, against {share(six['plain'][0])} with no number.", self.page)
        self.assertIn(f"Its parts are guessed to {share(caiman['told'][0])} with its number and {share(caiman['plain'][0])} without. It is at {share(math.exp(dial['own']))} of the middle, leaner than any of the six.", self.page)
        self.assertLess(dial["own"], numbers[least])
        self.assertIn(f"have a rank correlation of {dial['bigger']:.2f} over the six", self.page)

    def test_by_chance(self) -> None:
        kinds, wing = self.table["kinds"], self.table["wing"]
        self.assertEqual({name: one["animals"] for name, one in kinds.items()}, {"bird": 33, "crocodilian": 7, "lepidosaur": 10})
        one = kinds["crocodilian"]
        self.assertIn(f"rank correlation is {one['agreement']:.2f}, and {one['without'][0]:.2f} to {one['without'][1]:.2f} with any one animal left out. Dealing each part's values out again gave as much in none of 10,000 tries.", self.page)
        self.assertEqual(tool.DEALS, 10_000)
        self.assertAlmostEqual(one["chance"] * (1 + tool.DEALS), 1.0, places=2)
        self.assertIn(f"**In 33 birds they hardly do**, at {kinds['bird']['agreement']:.2f}. The upper arm, the forearm and the hand go together, at {wing['wing']:.2f}, and the rest do not, at {wing['rest']:.2f}.", self.page)
        self.assertIn(f"agreed as well as the crocodilians in {10_000 * self.table['as_well']:.0f} of 10,000 draws.", self.page)
        lizard = kinds["lepidosaur"]
        self.assertIn(f"it is between the two, at {lizard['agreement']:.2f}, and the number gains almost nothing.", self.page)
        self.assertLess(abs(lizard["plain"][0] - lizard["told"][0]), 0.015)

    def test_how_the_skin_is_drawn_in(self) -> None:
        squeezed, told = self.table["squeezed"], self.skins[tool.TOLD]
        self.assertIn(f"it leaves {100 * squeezed['out']:.1f}% of the corners of the bones outside the skin and lies {squeezed['all']['off'][0]:.1f} mm off. This way leaves {100 * told['out']:.1f}% and lies {told['all']['off'][0]:.1f} mm off. The caiman's own skin leaves {100 * self.table['caiman']:.1f}%.", self.page)
        for one in (squeezed, told):
            self.assertAlmostEqual(one["all"]["room"], 1.0, delta=0.002)

    def test_the_throat(self) -> None:
        throat = self.table["throat"]
        self.assertIn(f"At its steepest the throat dropped {throat['Bones V40']:.1f} mm in one, where the alligator's own drops {throat['alligator']:.1f}.", self.page)
        self.assertIn(f"and drops {self.skins['full']['steep']:.1f} mm in one at the fullest setting and less at the others.", self.page)
        self.assertEqual(max(("base", *tool.ROW), key=lambda name: self.skins[name]["steep"]), "full")
        self.assertEqual(tool.EASE, 3.5)
        self.assertIn("The skin now goes over along three and a half vertebrae", self.page)
        self.assertIn("[Bones V41](../v41/README.md) found it and evens it out.", flat(ROOT / "docs" / "bones" / "v40" / "README.md"))

    def test_what_it_does_not_show(self) -> None:
        own, told = self.skins[tool.OWN], self.skins[tool.TOLD]
        self.assertIn(f"It gives {share(own['all']['room'])} of the room and lies {own['all']['off'][0]:.1f} mm off. The neck and the tail come out too thin by it, at {share(own['neck']['room'])} and {share(own['tail']['room'])}, and the forearm and the foot still too full.", self.page)
        self.assertGreater(min(own["forearm"]["room"], own["foot"]["room"]), 1.1)
        self.assertGreater(own["all"]["off"][0], self.skins["lean"]["all"]["off"][0])
        self.assertIn(f"the skin still lies {told['all']['off'][0]:.1f} mm off, and {told['tail']['off'][0]:.1f} mm at the tail.", self.page)
        self.assertEqual(max(tool.PARTS, key=lambda part: told[part]["off"][0]), "tail")

    def test_the_large_misses(self) -> None:
        one, caiman = self.table["kinds"]["crocodilian"], self.table["dial"]["caiman"]
        self.assertIn(f"are guessed to within {share(one['plain'][1])} with no number and {share(one['told'][1])} with one. For the caiman it is {share(caiman['plain'][1])} and {share(caiman['told'][1])}.", self.page)

    def test_what_else_was_tried(self) -> None:
        tried = self.table["tried"]
        self.assertEqual(tool.EVENED, (1, 5))
        self.assertEqual({f"{tried[f'evened {times}']['off'][0]:.1f}" for times in tool.EVENED}, {"3.2"})
        self.assertIn("evened out once or five times and not three, and each part told, the skin lies 3.2 mm off each time.", self.page)
        trunk = tried["lean, trunk too"]
        self.assertIn(f"the leanest setting takes {share(trunk['room'])} of the room and lies {trunk['off'][0]:.1f} mm off.", self.page)

    def test_the_pictures_words(self) -> None:
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["lean.webp", "dial.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        for part in ("neck", "tail", "foot"):
            self.assertIn(f"the {part} {share(self.skins['lean'][part]['room'])} to {share(self.skins['full'][part]['room'])}", found[1][0])
        self.assertEqual({share(self.skins[name]["trunk"]["room"]) for name in tool.SETTINGS}, {"103%"})
        self.assertIn("the trunk 103% at all three", found[1][0])
        kinds = self.table["kinds"]
        self.assertIn("crocodilians {} and with the number {}, lizards and the tuatara {} and {}, birds {} and {}.".format(*(share(kinds[name][way][0]) for name in ("crocodilian", "lepidosaur", "bird") for way in ("plain", "told"))), found[1][0])

    def test_the_two_front_pages(self) -> None:
        one = self.table["kinds"]["crocodilian"]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v41/README.md" in one)
            self.assertIn(f"from {share(one['plain'][0])} to {share(one['told'][0])}", line)
            self.assertIn(f"own room at the leanest of {'the six' if name == 'ROADMAP.md' else 'six others'}, {self.two('middle')[0]} at their middle and {self.two('full')[0]} at the fullest", line)
            self.assertIn(f"takes {self.two('lean')[0]} of ", line)
        self.assertIn("v41/README.md", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_lean.py", "test_bones_lean_saved.py"))
        self.assertIn(f"have {sums} tests on made-up tables, shapes and animals whose answers are known, and {pages} more hold", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|AFTER", self.page))

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        self.assertEqual(sorted(source), ["base", "other", "volumes"])
        for one in source.values():
            self.assertIn(f"https://doi.org/{one['doi']}", self.page)
        self.assertEqual((self.table["version"], self.table["source"]), (tool.VERSION, tool.SOURCES))
        self.assertEqual(self.table["chosen"], {"still": tool.STILL, "grid": lean.GRID, "near": lean.NEAR, "times": lean.TIMES, "over": tool.OVER, "ease": tool.EASE})
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source", "chosen")), "supposed"]))
        self.assertIn("No specialist has reviewed this.", self.page)


if __name__ == "__main__":
    unittest.main()
