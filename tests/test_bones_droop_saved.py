"""What Bones V46's page, the pages it corrects, the README and the roadmap say, held to the saved tables."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_droop as tool

FOLDER = ROOT / "docs" / "bones" / "v46"
WORDS = {3: "three", 9: "nine", 12: "twelve"}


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
    used: dict[str, Any]
    above: dict[str, Any]
    level: dict[str, Any]
    stiff: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = saved("v46", "droop.json")
        cls.page = flat(FOLDER / "README.md")
        cls.used, cls.above, cls.level, cls.stiff = (cls.table[name] for name in ("used", "above", "level", "stiffness"))

    def bend(self) -> float:
        return max(abs(one) for one in self.used["bends"])

    def test_the_result(self) -> None:
        used, seen = self.used, self.used["seen"]
        self.assertIn(f"The tail sags from the hips and lies on the ground from {part(used['touch'])} of the way to its tip.", self.page)
        self.assertIn(f"Its underside is {used['off']:.1f}% of the way from the hip to the tip off the photographed one, where the level tail was {self.level['off']:.0f}% off.", self.page)
        self.assertIn(f"no joint bends more than {self.bend():.1f}°, and the track it leaves winds {self.above['mark'][0]:.0f} mm to each side.", self.page)
        self.assertIn(f"Here the tail puts {part(used['load'], 1)} of the animal's weight on the ground. A study of walking alligators is quoted for about {part(used['published load'])}. It could not be read here, and the difference is not explained.", self.page)
        self.assertIn(f"touch the ground a little sooner, at {part(seen['alligator'])} and {part(seen['crocodile'])} of the way.", self.page)
        self.assertIn(f"The steepest length slopes {used['slope']:.0f}°.", self.page)
        self.assertTrue(seen["first"][0] < used["touch"] < seen["first"][1])

    def test_how_it_was_let_down(self) -> None:
        tail, photo, above = self.table["tail"], self.table["source"]["photo"], self.above
        self.assertIn(f"{WORDS[len(self.used['bends'])]} stiff lengths, each with the weight of its own slices of flesh. It comes to {part(tail['share'], 1)} of the animal. Others weighed {part(tail['published'][0])} to {part(tail['published'][1])}.", self.page)
        self.assertTrue(tail["published"][0] < tail["share"] < tail["published"][1])
        self.assertIn(f"It was read at {len(photo['under'])} places. An error of {photo['give']:.0f} dots in the reading is {self.level['read']:.1f}% of the way, twice what the two tails differ by.", self.page)
        self.assertAlmostEqual(self.level["read"] / self.used["off"], 2.0, delta=0.1)
        self.assertIn(f"the {WORDS[above['held']]} lengths that are held up bend evenly from the hips to the trail. The last {WORDS[len(self.used['bends']) - above['held']]} follow", self.page)
        self.assertIn(f"Their mark winds {above['mark'][0]:.1f} mm to each side and the tip {above['mark'][1]:.1f} mm. No joint bends more than {above['joint']:.1f}° to one side.", self.page)

    def test_what_agrees(self) -> None:
        level, laws, skin = self.level, self.table["laws"], self.table["skin"]
        self.assertIn(f"is {level['rigid']:.1f}% off, ten times as far.", self.page)
        self.assertAlmostEqual(level["rigid"] / self.used["off"], 10.0, delta=0.5)
        self.assertIn(f"By the square of the depth the tail is {laws['sheet']['off']:.1f}% off as well, and with all the joints alike {laws['same']['off']:.1f}%.", self.page)
        touch, load = ([one[name] for one in laws.values()] for name in ("touch", "load"))
        self.assertIn(f"They touch at {part(min(touch))} to {part(max(touch))} of the way and bear {part(min(load), 1)} to {part(max(load), 1)} of the weight.", self.page)
        self.assertIn(f"winds {self.above['mark'][0]:.1f} mm to each side, between back feet {saved('v45', 'wave.json')['tail']['apart']:.0f} mm apart.", self.page)
        now, before = skin["dragged"], skin["level"]
        self.assertIn(f"The body keeps {part(now['room'][0])} to {part(now['room'][1])} of its volume and the tail at least {part(now['round'][0])} of its thickness at all {WORDS[now['joints']]} joints. Its lowest corner is {now['sunk']:.2f} mm in the ground.", self.page)
        self.assertIn(f"At most {part(max(now['out']), 2)} of the corners of all the bones come out of the skin, as before.", self.page)
        self.assertAlmostEqual(max(now["out"]), max(before["out"]), delta=1e-4)
        self.assertIn(f"up to {part(now['worst']['tail.12'], 1)} of its bones' corners outside the skin, where it had {part(before['worst']['tail.12'], 1)}.", self.page)

    def test_what_does_not(self) -> None:
        used, stiff = self.used, self.stiff
        self.assertIn(f"Others quote about {part(used['published load'])} of the weight on the tail from it.", self.page)
        self.assertIn(f"it would put {part(used['unheld'][0])} to {part(used['unheld'][1])} on the ground. So 12% would mean a tail that the hips hardly carry. The same tail half as stiff bears {part(stiff['half']['load'], 1)}.", self.page)
        self.assertIn(f"{part(stiff['rubbed 0.5']['load'], 1)} is on the tail, and {part(stiff['rubbed 1']['load'], 1)} if as hard.", self.page)
        # No way of letting it down that was tried bears half of what is quoted.
        self.assertLess(max(one["load"] for one in [*stiff.values(), *self.table["laws"].values()]), 0.5 * used["published load"])
        self.assertEqual(self.table["source"]["load"]["read"], "at second hand")

    def test_what_it_does_not_show(self) -> None:
        twice, above = self.stiff["twice"], self.above
        self.assertIn(f"Twice as stiff, it would touch at {part(twice['touch'])} of the way and bear {part(twice['load'], 1)}.", self.page)
        self.assertIn(f"the mark would wind {above['sooner'][0]:.1f} mm and the tip {above['sooner'][1]:.1f} mm.", self.page)
        self.assertIn("No specialist has reviewed this.", self.page)

    def test_the_pages_it_corrects(self) -> None:
        notes = {}
        for study in ("v44", "v45"):
            notes[study] = next(one for one in flat(ROOT / "docs" / "bones" / study / "README.md").splitlines() if "v46/README.md" in one)
            self.assertIn("*Note, 1 January 2027: ", notes[study])
        self.assertIn(f"It touches the ground {part(self.used['touch'])} of the way from the hip to its tip, and its middle sways {max(self.above['sway']):.0f} mm each way and not {self.above['before']:.0f}.*", notes["v45"])
        self.assertAlmostEqual(self.above["before"], saved("v45", "wave.json")["tail"]["used"]["most"], delta=0.02)
        self.assertIn("lets the tail sag to the ground by its own weight", notes["v44"])
        self.assertIn("[Bones V46](../bones/v46/README.md) lets the tail down to the ground, and is the rig to build on", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["droop.webp", "proof.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        seen, half, twice, used = self.used["seen"], self.stiff["half"], self.stiff["twice"], self.used
        said = found["proof.webp"]
        self.assertIn(f"on a road at {part(sum(seen['first']) / 2)} of the way from the hip to the tip, one on grass at {part(seen['alligator'])}, a crocodile on sand at {part(seen['crocodile'])}.", said)
        self.assertIn(f"This one at {part(used['touch'])}, half as stiff at {part(half['touch'])} and twice as stiff at {part(twice['touch'])}, with {100 * used['load']:.1f}, {100 * half['load']:.1f} and {100 * twice['load']:.1f}% of the animal's weight on it.", said)

    def test_the_front_pages(self) -> None:
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v46/README.md" in one)
            self.assertIn(f"on the ground from {part(self.used['touch'])} of the way from the hip to its tip, {self.used['off']:.1f}% of the way off the tail of a", line)
            self.assertIn(f"where the level one was {self.level['off']:.0f}% off", line)
            self.assertIn(f"It puts {part(self.used['load'], 1)} of the", line)
            self.assertIn(f"others quote about {part(self.used['published load'])}", line)
            self.assertIn("not explained", line)
        self.assertIn(f"one let down stiff {self.level['rigid']:.1f}%.", line)
        self.assertIn(f"touch at {part(self.used['seen']['alligator'])} and {part(self.used['seen']['crocodile'])}.", line)
        self.assertIn(f"its track winds {self.above['mark'][0]:.1f} mm to each side and no joint bends more than {self.bend():.1f}°.", line)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_droop.py", "test_bones_droop_tool.py"), ("test_bones_droop_saved.py",)))
        self.assertIn(f"**The sums** have {sums} tests, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN|NOTICED", self.page))

    def test_what_it_was_made_from(self) -> None:
        source, credits = self.table["source"], flat(ROOT / "CREDITS.md")
        for one in (source["photo"], *source["others"].values()):
            self.assertIn(one["page"], self.page)
            self.assertIn(one["page"], credits)
            self.assertIn(one["rights"], self.page)
        for doi in [*source["share"]["doi"], source["load"]["doi"], *source["marks"]["doi"]]:
            self.assertIn(f"[doi:{doi}](https://doi.org/{doi})", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", "supposed", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
