"""What Bones V48's page, the pages it corrects, the README and the roadmap say, held to the saved tables."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_wing as tool

FOLDER = ROOT / "docs" / "bones" / "v48"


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
        cls.table = saved("v48", "wing.json")
        cls.page = flat(FOLDER / "README.md")

    def beside(self, name: str) -> tuple[float, float, float]:
        """How steep one of the wing's lengths is here and in the two skeletons."""
        one, other = (each[name] for each in self.table["beside"]["mounts"].values())
        return self.table["beside"]["here"][name], one, other

    def closed(self) -> str:
        (elbow, wrist), (shut, bent) = self.table["lay"]["open"], self.table["found"]["open"]
        return f"from {elbow:.0f}° to {shut:.0f}° and {{}}the wrist from {wrist:.0f}° to {bent:.0f}°"

    def girth(self) -> str:
        return part(min(low for low, _ in self.table["skin"]["now"]["girth"].values()))

    def test_the_result(self) -> None:
        was, now = self.table["wide"]
        self.assertIn(f"The elbow closes {self.closed().format('')}. Over its wings the chicken is {now / 10:.0f} cm wide, where it was {was / 10:.0f}. The skin round the wing's joints keeps at least {self.girth()} of its girth.", self.page)
        self.assertIn(f"The wing shows what the photograph does to within {self.table['found']['off']:.1f} mm.", self.page)
        self.assertEqual(len(self.table["found"]["each"]) + len(self.table["found"]["lies"]), 8)
        self.assertIn("seven numbers were fitted to eight.", self.page)

    def test_the_two_skeletons(self) -> None:
        words = {"upper arm": "Over the line of the back the upper arm rises by {:.0f}°, and theirs by {:.0f}° and {:.0f}°.", "forearm": "The forearm comes down ahead by {:.0f}°, and theirs by {:.0f}° and {:.0f}°.", "hand": "The hand goes down behind by {:.0f}°, and theirs by {:.0f}° and {:.0f}°."}
        for name, said in words.items():
            self.assertIn(said.format(*self.beside(name)), self.page)
        self.assertEqual(self.table["beside"]["mounts"], json.loads(json.dumps({name: {key: float(f"{value:.4g}") for key, value in one.items()} for name, one in tool.mounted().items()})))

    def test_how_it_was_done(self) -> None:
        self.assertIn(f"it was turned {abs(self.table['lay']['aside']):.0f}° out of the plane", self.page)

    def test_what_agrees(self) -> None:
        fossils, otherwise, shaken, body = self.table["beside"]["fossils"], self.table["otherwise"], self.table["shaken"], self.table["body"]
        self.assertIn(f"the middle elbow is {fossils['elbow']:.0f}° open and the middle wrist {fossils['wrist']:.0f}°. The mean of their elbows is {fossils['mean']:.0f}°, give or take {fossils['within']:.0f}°, and this one's is inside that.", self.page)
        self.assertLess(abs(self.table["found"]["open"][0] - fossils["mean"]), fossils["within"])
        self.assertIn(f"the wing would be {otherwise['fossils']['off']:.1f} mm off the photograph and pressed {-max(otherwise['fossils']['lies']):.0f} to {-min(otherwise['fossils']['lies']):.0f} mm into the body.", self.page)
        self.assertLess(max(abs(one) for one in otherwise["free"]["lies"]), 1.0)
        self.assertIn("the forearm and the hand lie within 1 mm of it.", self.page)
        self.assertIn(f"moved about by {shaken['by']:.0f} of its dots, which is {shaken['by'] / self.table['found']['dots']:.1f} mm, the elbow comes out {shaken['elbow'][1]:.0f}° otherwise and the wrist {shaken['wrist'][1]:.0f}°.", self.page)
        self.assertEqual(96 // tool.SELDOM, 6)
        self.assertIn(f"at six others the elbow is {body['elbow'][0]:.0f}° to {body['elbow'][1]:.0f}° open and the wrist {body['wrist'][0]:.0f}° to {body['wrist'][1]:.0f}°.", self.page)
        arm, fore, hand = (self.table["bones"][name] for name in ("RHumerus", "RForearm", "RHand"))
        self.assertIn(f"More than {tool.JOINT:.0f} mm from the shoulder the upper arm comes no nearer to the trunk's bones than {arm:.1f} mm, the forearm than {fore:.1f} mm and the hand than {hand:.1f} mm.", self.page)

    def test_what_it_does_not_show(self) -> None:
        skin, before = self.table["skin"]["now"], saved("v47", "steady.json")["skin"]["walk"]
        (was_elbow, elbow), (was_wrist, wrist) = self.table["ends"]["elbow"], self.table["ends"]["wrist"]
        self.assertIn(f"by about {elbow:.1f} mm at the elbow and {wrist:.1f} mm at the wrist, where as scanned they did by about {was_elbow:.1f} and {was_wrist:.1f}.", self.page)
        self.assertIn(f"{self.table['pressed']['RHumerus'][1]:.0f} ml of it would be in the side of the body.", self.page)
        self.assertIn(f"The body keeps {part(skin['room'][0], 1)} to {part(skin['room'][1], 1)} of its volume, where it kept {part(before['room'][0], 1)} to {part(before['room'][1], 1)}, and the skin runs through itself by up to {skin['twice'][1]:.1f} ml of 960, where it did by {before['twice'][1]:.1f}.", self.page)
        self.assertIn(f"the left forearm and hand stay {self.table['left'][0]:.1f} and {self.table['left'][1]:.1f} mm off the body.", self.page)
        self.assertIn(f"lie up to {self.table['unlike']:.1f} mm from where they did.", self.page)
        self.assertIn("No specialist has reviewed this.", self.page)

    def test_the_walk_is_the_one_before(self) -> None:
        # With the wings as they lay the skin does as it did in Bones V47.
        before, now = saved("v47", "steady.json")["skin"]["walk"], self.table["skin"]["before"]
        for name in ("room", "twice"):
            for one, other in zip(now[name], before[name], strict=True):
                self.assertLess(abs(one / other - 1.0), 0.05)

    def test_the_pages_it_corrects(self) -> None:
        for study, said in (("v47", "A walking chicken folds its wings. *Note, 1 January 2027: in [Bones V48](../v48/README.md) this one does too.*"), ("v43", "[Bones V48](../v48/README.md) folds the wings.*")):
            self.assertIn(said, flat(ROOT / "docs" / "bones" / study / "README.md"))
        self.assertIn("[Bones V48](../bones/v48/README.md) folds its wings as a photographed chicken's are, and is the bird's rig to build on.", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["wing.webp", "proof.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        (elbow, wrist), fossils = self.table["found"]["open"], self.table["beside"]["fossils"]
        said = f"Elbow: fossil birds {fossils['elbow']:.0f}, this one {elbow:.0f}. Wrist: {fossils['wrist']:.0f} and {wrist:.0f}. Upper arm: two skeletons at {{1:.0f}} and {{2:.0f}}, this one at {{0:.0f}}."
        self.assertIn(said.format(*self.beside("upper arm")), found["proof.webp"])
        for name in ("Forearm", "Hand"):
            self.assertIn("{3}: {1:.0f} and {2:.0f}, this one {0:.0f}.".format(*self.beside(name.lower()), name), found["proof.webp"])

    def test_the_front_pages(self) -> None:
        was, now = self.table["wide"]
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v48/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        for line in lines.values():
            self.assertIn(f"is {now / 10:.0f} cm wide, where it was {was / 10:.0f}", line)
            self.assertIn(f"keeps at least {self.girth()} of its girth", line)
        self.assertIn(f"The elbow is {self.table['found']['open'][0]:.0f}° open, inside what fossil birds have.", lines["README.md"])
        road = lines["ROADMAP.md"]
        self.assertIn(f"They now close at the elbow {self.closed().format('at ')}", road)
        self.assertIn(f"and the body at least {part(self.table['skin']['now']['room'][0], 1)} of its volume.", road)
        fore, hand = self.beside("forearm"), self.beside("hand")
        self.assertIn(f"the forearm flatter by {fore[0] - max(fore[1:]):.0f}° or more and the hand steeper by {min(hand[1:]) - hand[0]:.0f}° or more, and that is not explained.", road)
        self.assertIn(f"stays {max(self.table['left']):.0f} mm off the body, and at the closed wrist the bones' ends go about {self.table['ends']['wrist'][1]:.1f} mm into each other.", road)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_wing.py", "test_bones_wing_tool.py"), ("test_bones_wing_saved.py",)))
        self.assertIn(f"**The sums** have {sums} tests, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN", self.page))
        # Three bones for each wing and seven helpers: four along the upper arm and one at each joint.
        self.assertEqual(tool.hang.HELPERS + 3, 7)
        self.assertIn("the 62 bones of Bones V47, three for each wing and seven helpers for each.", self.page)

    def test_what_it_was_made_from(self) -> None:
        source, credits = self.table["source"], flat(ROOT / "CREDITS.md")
        for name in ("photograph", "fossils"):
            for page in (self.page, credits):
                self.assertIn(f"[doi:{source[name]['doi']}](https://doi.org/{source[name]['doi']}), {source[name]['licence']}", page)
        for one in source["mounts"]["from"]:
            for page in (self.page, credits):
                self.assertIn(one, page)
        self.assertEqual(len(source["mounts"]["from"]), len(tool.MOUNTS))
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", "supposed", *(name for name in self.table if name not in ("about", "version", "source", "chosen"))]))


if __name__ == "__main__":
    unittest.main()
