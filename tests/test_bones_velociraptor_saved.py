"""What Bones V50's page, the pages that link to it, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_velociraptor as tool

FOLDER = ROOT / "docs" / "bones" / "v50"
ROWS = {"Neck": "neck", "Trunk": "trunk", "Upper arm": "upper arm", "Forearm": "forearm", "Hand, to the knuckles": "hand", "Thigh": "thigh", "Shank": "shank", "Foot, to the toes": "foot"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def part(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    skin: dict[str, Any]
    trial: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "velociraptor.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.skin, cls.trial = cls.table["skin"], cls.table["trial"]

    def behind(self) -> str:
        """How far behind its toes the animal's middle is with all of a crocodilian's tail."""
        far = -self.table["tails"]["whole"] * (self.skin["tip"] - self.skin["base"])
        self.assertGreater(far, 0.0)
        return f"{far:.0f} mm"

    def test_the_result(self) -> None:
        one, kinds = self.skin, self.skin["kinds"]
        self.assertIn(f"The animal stands {one['hip'] / 10:.0f} cm high at the hip, is {one['long'] / 1000:.1f} m long with its neck bent, and holds {one['litres']:.1f} litres. The chicken's skin covers {part(kinds['carried'])} of it. Another {part(kinds['outline'])} is the outlines themselves under an even skin, and {part(kinds['guessed'])} is guessed. It has no feathers, and the real animal had them.", self.page)
        self.assertAlmostEqual(sum(kinds.values()), 1.0, places=3)
        self.assertEqual(sum(int(part(kinds[kind])[:-1]) for kind in tool.KINDS), 100)

    def test_the_trial(self) -> None:
        (near, most), (known, worst) = (self.trial[way]["all"]["off"] for way in ("outlines", "bones"))
        self.assertIn(f"Half of its skin is then within {near:.1f} mm of the carried one, and nine tenths within {most:.1f} mm. With its bones known it is {known:.1f} mm and {worst:.1f} mm.", self.page)
        self.assertIn(f"With each bone stretched as a whole it is {self.trial['straight']['all']['off'][0]:.1f} mm off. With its breast not filled it is {self.trial['bare']['all']['off'][0]:.1f} mm.", self.page)

        def pair(one: str) -> str:
            return "{:.1f} and {:.1f} mm".format(*(self.trial[way][one]["off"][0] for way in ("bones", "outlines")))

        words = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertIn(f"The front of the breast is the worst, at {pair('front')}, then the tail at {pair('tail')} and the neck at {pair('neck')}. All of it is {pair('all')}.", words["trial.webp"])
        worst_ = sorted((one for one in self.trial["bones"] if one not in ("all", "trunk")), key=lambda one: -max(self.trial[way][one]["off"][0] for way in ("bones", "outlines")))[:3]
        self.assertEqual(worst_, ["front", "tail", "neck"])
        self.assertEqual(list(words), ["velociraptor.webp", "trial.webp", "kinds.webp"])
        for name, one in words.items():
            self.assertGreater(len(one), 150)
            self.assertTrue((FOLDER / name).is_file())

    def test_what_was_chosen(self) -> None:
        chosen, flesh = self.table["chosen"], self.table["flesh"]
        self.assertIn(f"under an even skin of {chosen['over']:.1f} mm.", self.page)
        self.assertEqual((chosen["tail"], chosen["toes"]["II"][1]), (0.5, 55.0))
        self.assertIn(f"The authors' crocodilians have skin of {flesh['Tail'][1]:.1f} times the room of their tail bones' hulls, by the middle one.", self.page)
        self.assertIn("So the tail was given half of a crocodilian's. Half is our number and not theirs.", self.page)
        self.assertIn(f"The even skin gives them {flesh['Hand'][0]:.1f} and {flesh['Pes'][0]:.1f} times the room of their outlines, where the middle one of the birds has {flesh['Hand'][1]:.1f} and {flesh['Pes'][1]:.1f}.", self.page)

    def test_the_sizes(self) -> None:
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in self.page.splitlines() if line.startswith("| ") and not line.startswith(("| Bone", "| ---"))]
        self.assertEqual(rows, [[name, *(f"{one:.2f}" for one in self.table["laid"][bone])] for name, bone in ROWS.items()])
        self.assertEqual(set(ROWS.values()), set(self.table["laid"]))

    def test_whether_it_stands(self) -> None:
        self.assertIn(f"its middle is over its toes, {part(self.skin['under'])} of the way along the longest.", self.page)
        self.assertIn(f"With no flesh beyond the tail's outline it is {part(self.table['tails']['none'])} of the way along. With all of a crocodilian's tail muscle it is {self.behind()} behind where the toe begins", self.page)
        low, middle, high = self.table["rule"]["all"]
        self.assertIn(f"it would hold {middle:.1f} litres. By the leaner quarter of them it would be {low:.1f} and by the fuller quarter {high:.1f}.", self.page)
        self.assertLess(self.skin["litres"], low)

    def test_how_it_was_made(self) -> None:
        (middle, most), (_, out) = self.skin["moved"], self.skin["let"]
        self.assertIn(f"That moved the skin by {middle:.1f} mm at the middle corner and {most:.1f} mm at most.", self.page)
        self.assertIn(f"the skin was let out over it, by up to {out:.1f} mm at the side of the trunk. No corner of an outline is now outside the skin.", self.page)
        self.assertEqual(self.table["out"][0], 0.0)
        self.assertLess(self.table["out"][1], 0.0)
        self.assertLess(max(self.table["stood"].values()), 0.5)
        self.assertIn("Each is then within 0.5 mm of the corners of the bone that lay there.", self.page)
        why = json.loads(flat(ROOT / "docs" / "bones" / "v49" / "tinamou.json"))
        self.assertAlmostEqual(why["ways"]["full"]["all"]["off"][0], self.trial["bones"]["all"]["off"][0], delta=0.02)

    def test_what_it_says_of_itself(self) -> None:
        for said in ("**It is not what a Velociraptor looked like.**", "**Nothing here can be held to the animal.**", "**It does not move.**", "The outline of this trunk shows no keel for such a muscle", "only their abstracts were read", "No specialist has reviewed this."):
            self.assertIn(said, self.page)
        stopped = flat(ROOT / "docs" / "second-skeleton" / "v1" / "README.md")
        self.assertIn("as its hand would be scaled 6.29 times.", self.page)
        self.assertIn("| Velociraptor | 1.78 m | 2 | the first refit | `the hand.L would be scaled 6.29 times` |", stopped)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_outlined.py", "test_bones_soft.py", "test_bones_velociraptor.py"), ("test_bones_velociraptor_saved.py",)))
        self.assertIn(f"**The sums** have {sums} tests on made-up animals whose answer is known, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN", self.page))

    def test_the_front_pages(self) -> None:
        lines = {name: next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v50/README.md" in one) for name in ("README.md", "ROADMAP.md")}
        kinds, near = self.skin["kinds"], self.trial["outlines"]["all"]["off"][0]
        for line in lines.values():
            self.assertIn(f"{self.skin['litres']:.1f} litres", line)
            self.assertIn(f"{self.behind()} behind", line)
            self.assertIn("feathers", line)
        self.assertIn(f"The chicken's skin covers {part(kinds['carried'])} of it, {part(kinds['outline'])} is the outlines themselves and {part(kinds['guessed'])} is guessed", lines["README.md"])
        self.assertIn(f"laying skin by outlines is {near:.1f} mm off by the middle place", lines["README.md"])
        self.assertIn(f"{part(kinds['carried'])} the chicken's, {part(kinds['outline'])} outlines and {part(kinds['guessed'])} guessed.", lines["ROADMAP.md"])
        self.assertIn(f"half of its skin is within {near:.1f} mm of the carried one", lines["ROADMAP.md"])
        self.assertIn(f"It is {self.skin['long'] / 1000:.1f} m long and {self.skin['hip'] / 10:.0f} cm high at the hip and holds {self.skin['litres']:.1f} litres, where the birds' middle one would give {self.table['rule']['all'][1]:.1f}.", lines["ROADMAP.md"])
        self.assertIn(f"Its middle is {part(self.skin['under'])} of the way along its longest toe", lines["ROADMAP.md"])

    def test_the_pages_that_link_to_it(self) -> None:
        self.assertIn("[Bones V50: the same skin over a Velociraptor's outlines](../v50/README.md)", flat(ROOT / "docs" / "bones" / "v49" / "README.md"))
        self.assertIn("[Bones V50](../bones/v50/README.md) lays it over the published outlines of a Velociraptor's bones, as a first draft without feathers", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/bones/v50/README.md" in one)
        source = self.table["source"]
        for page in (self.page, credits):
            for doi in (f"{source['outlines']['doi']}.v2", source["trial"]["doi"]):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), CC BY 4.0", page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, json.loads(json.dumps(tool.SOURCES))))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
