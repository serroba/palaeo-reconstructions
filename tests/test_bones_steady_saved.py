"""What Bones V47's page, the page it corrects, the README and the roadmap say, held to the saved tables."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_steady as tool

FOLDER = ROOT / "docs" / "bones" / "v47"
WORDS = {8: "eighth", 10: "ten"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def saved(study: str, name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(flat(ROOT / "docs" / "bones" / study / name))
    return out


def part(share: float, digits: int = 0) -> str:
    return f"{100 * share:.{digits}f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = saved("v47", "steady.json")
        cls.page = flat(FOLDER / "README.md")

    def heights(self) -> tuple[str, str, str]:
        """How high the eye is held here, in the photographs and in the film, as the pages say it."""
        beside = self.table["beside"]
        seen, film = beside["photographs"]["high"], beside["film"]["high"]
        return f"{self.table['place']['eye']['high']:.2f}", f"{seen[0]:.2f} to {seen[-1]:.2f}", f"{film[0]:.2f} and {film[1]:.2f}"

    def thin(self) -> str:
        return part(min(low for low, _ in self.table["skin"]["neck"]))

    def test_the_result(self) -> None:
        still, place, film = self.table["still"], self.table["place"]["eye"], self.table["beside"]["film"]
        self.assertLess(still["here"], 1e-6)
        self.assertIn(f"its eye moves neither ahead nor up. With the stiff neck it went {still['stiff']:.0f} mm in that time.", self.page)
        self.assertIn(f"No joint of the neck uses more than {part(max(self.table['used']))} of what a turkey's has to give. The neck keeps at least {self.thin()} of its thickness at every joint", self.page)
        here, photographs, filmed = self.heights()
        self.assertIn(f"Its eye is {here} times as high as its back. Nine photographed chickens hold theirs at {photographs} times, and the filmed one at {filmed}. It is held {place['foot']:.2f} of the back's height ahead of the standing foot, where the filmed one's is {film['foot'][0]:.2f} and {film['foot'][1]:.2f} ahead.", self.page)
        # It is where the page says it is beside the others.
        self.assertTrue(self.table["beside"]["photographs"]["high"][0] < place["high"] < self.table["beside"]["photographs"]["high"][-1])
        self.assertGreater(place["high"], max(film["high"]))
        self.assertLess(place["foot"], min(film["foot"]))
        self.assertEqual(len(self.table["beside"]["photographs"]["high"]), 9)

    def test_the_body(self) -> None:
        trunk = self.table["trunk"]
        self.assertIn(f"the chicken's back then sloped up by {trunk['before']:.0f}°.", self.page)
        self.assertLess(abs(trunk["here"]), 0.05)
        # Nothing of the steps is changed.
        before = saved("v43", "chicken.json")
        self.assertAlmostEqual(self.table["walk"]["stride"], before["stride"]["millimetres"], places=1)
        self.assertEqual(self.table["ground"], before["ground"])

    def test_how_it_was_done(self) -> None:
        film, neck = self.table["film"], self.table["neck"]
        self.assertIn(f"was followed through {len(tool.SEEN)} pictures, with three thrusts in them. A smooth course laid on each thrust is {part(film['off'], 1)} of a step off the eye. It starts more sharply than it ends. The head rests wholly for {part(film['share'])} of a step, and each thrust begins {part(-film['begins'])} of a step before the next foot comes down.", self.page)
        self.assertEqual(len(film["steps"]), 3)
        self.assertLess(film["sharp"], 1.0)
        self.assertIn(f"come again every {self.table['bone']['long']:.0f} mm in the scan, and the neck is {neck['long']:.0f} mm long, which makes {WORDS[neck['lengths']]}. It is cut in {WORDS[neck['lengths']]} lengths with a joint before each. The scan has no bone in the {WORDS[neck['bare'][0]]}.", self.page)
        self.assertEqual(len(neck["bare"]), 1)
        self.assertIn(f"wrung by {neck['wrung']:.0f}°.", self.page)
        # The beak points as far below level as the filmed one.
        self.assertAlmostEqual(self.table["chosen"]["tilt"], tool.beak() - tool.beak(skull=False), places=2)

    def test_what_agrees(self) -> None:
        film, beside, skin = self.table["film"], self.table["beside"], self.table["skin"]
        self.assertIn(f"this one's eye is still for {part(beside['here'])} of a step and the filmed one's for {part(film['seen'])}. A tinamou at this speed would hold its head for {part(beside['seen'])}.", self.page)
        self.assertIn(f"The head swings over the body by {self.table['place']['swing']:.2f} of a step.** The filmed one's does by {film['swing'][0]:.2f} and {film['swing'][1]:.2f}.", self.page)
        others = [one["high"] for one in self.table["otherwise"].values()]
        self.assertEqual(list(self.table["otherwise"]), ["9", "11", "12"])
        self.assertIn(f"With nine, eleven or twelve the eye is held at {min(others):.2f} to {max(others):.2f} times", self.page)
        self.assertIn(f"the joints would be {part(self.table['tipped']['effort'] / self.table['place']['effort'] - 1.0)} further from their middles.", self.page)
        room, before = skin["walk"]["room"], saved("v43", "chicken.json")["skin"]["ways"]["strung"]
        self.assertIn(f"The body keeps {part(room[0], 1)} to {part(room[1], 1)} of its volume, where it kept {part(before['room'][0], 1)} to {part(before['room'][1], 1)}.", self.page)
        self.assertIn("The joints of the legs are as thick as they were to within 5%.", self.page)
        for name, (low, high) in skin["girth"].items():
            self.assertLessEqual(max(abs(low - before["girth"][name][0]), abs(high - before["girth"][name][1])), 0.05)

    def test_what_it_does_not_show(self) -> None:
        self.assertIn(f"bent down on the first length of the neck by up to {-self.table['skull'][0]:.0f}°.", self.page)
        self.assertIn(f"It goes from side to side with the body, by {self.table['still']['aside'][0]:.0f} mm in each hold.", self.page)
        twice, before = self.table["skin"]["walk"]["twice"][1], saved("v43", "chicken.json")["skin"]["ways"]["strung"]["twice"][1]
        self.assertIn(f"the skin there runs through itself by up to {twice:.1f} ml of 960, where it did by {before:.1f}.", self.page)
        self.assertIn("No specialist has reviewed this.", self.page)

    def test_the_page_it_corrects(self) -> None:
        line = next(one for one in flat(ROOT / "docs" / "bones" / "v43" / "README.md").splitlines() if "v47/README.md" in one)
        self.assertIn(f"*Note, 1 January 2027: [Bones V47](../v47/README.md) bends the neck and holds the head still between its thrusts. It also found the body here tipped up too far: its tilt is the tinamou's, and the back slopes up by {self.table['trunk']['before']:.0f}° where a filmed chicken's is level.*", line)
        self.assertIn("[Bones V47](../bones/v47/README.md) levels its back, bends its neck and holds its head still as a filmed chicken does, and is the bird's rig to build on.", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["steady.webp", "proof.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        here, photographs, filmed = self.heights()
        self.assertIn(f"Nine photographed chickens from {photographs}, one filmed chicken at {filmed}, this one at {here}, and this one tipped up as before at {self.table['tipped']['eye']['high']:.2f}.", found["proof.webp"])

    def test_the_front_pages(self) -> None:
        here, photographs, _ = self.heights()
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v47/README.md" in one)
            self.assertIn(f"where with {'a' if name == 'README.md' else 'the'} stiff neck it went {self.table['still']['stiff']:.0f} mm.", line)
            self.assertIn(f"at least {self.thin()} of its thickness", line)
            self.assertIn(f"{here} times as high as the back", line)
            self.assertIn(f"inside the {photographs} of nine photographed chickens", line)
            self.assertIn(f"{self.table['trunk']['before']:.0f}°", line)
            self.assertIn(f"{WORDS[self.table['neck']['lengths']]} ", line)
        self.assertIn(f"through {len(tool.SEEN)} pictures", line)
        self.assertIn(f"no joint uses more than {part(max(self.table['used']))} of that.", line)
        self.assertIn("higher and further back than the filmed one's.", line)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_steady.py", "test_bones_steady_tool.py"), ("test_bones_steady_saved.py",)))
        self.assertIn(f"**The sums** have {sums} tests, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN|NOTICED", self.page))

    def test_what_it_was_made_from(self) -> None:
        source, credits = self.table["source"], flat(ROOT / "CREDITS.md")
        for name in ("film", "neck", "beside"):
            self.assertIn(f"[doi:{source[name]['doi']}](https://doi.org/{source[name]['doi']})", self.page)
        for name in ("film", "neck"):
            self.assertIn(source[name]["doi"], credits)
            self.assertIn(source[name]["licence"], self.page)
        for page in (self.page, credits):
            self.assertIn(source["photographs"]["from"], page)
        self.assertEqual(len(source["photographs"]["named"]), len(tool.PHOTOGRAPHS))
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", "supposed", *(name for name in self.table if name not in ("about", "version", "source", "chosen"))]))


if __name__ == "__main__":
    unittest.main()
