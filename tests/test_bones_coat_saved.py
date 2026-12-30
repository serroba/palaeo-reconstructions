"""What Bones V39's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v39"
WAYS = ("blend", "dual", "strung")


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def share(value: float) -> str:
    return f"{100 * value:.0f}%"


def between(ends: Sequence[float]) -> str:
    low, high = share(ends[0]), share(ends[1])
    return low if low == high else f"{low} to {high}"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "coat.json"))
        cls.page = flat(FOLDER / "README.md")

    def least(self, way: str) -> float:
        return float(min(low for low, _ in self.table["ways"][way]["girth"].values()))

    def most(self, way: str) -> float:
        return float(max(high for _, high in self.table["ways"][way]["girth"].values()))

    def test_the_result(self) -> None:
        best = self.table["ways"]["strung"]
        self.assertEqual({share(one) for one in best["room"]}, {"99%"})
        self.assertIn("The body keeps 99% of its volume at every moment measured.", self.page)
        self.assertIn(f"Its joints stay at {share(self.least('strung'))} or more of their thickness in the scan.", self.page)
        self.assertIn(f"At most {100 * best['out'][1]:.1f}% of the points on its bones come out of the skin, and {100 * self.table['scan']['out']:.1f}% do in the scan itself.", self.page)

    def test_the_tail(self) -> None:
        tail = self.table["tail"]
        self.assertIn(f"Behind the legs {share(tail['published'])} of the points on the tail's bones were outside it.", self.page)
        self.assertIn(f"the bones are {tail['bones']:.1f} mm long and the line through the skin {tail['skin']:.1f} mm, and at the tip both lean {tail['lean']['skin'][1]:.0f}°.", self.page)
        self.assertEqual(f"{tail['lean']['skin'][1]:.0f}", f"{tail['lean']['bones'][1]:.0f}")
        self.assertIn(f"That leaves {100 * tail['laid']:.1f}% outside, most of it at the tip.", self.page)
        self.assertIn(f"{share(tail['high'])} of the way up, as they do just behind the legs", self.page)
        self.assertIn(f"They are at most {tail['lean']['apart']:.0f}° apart along the whole tail.", self.page)
        last = f"tail.{self.table['chosen']['lengths']}"
        self.assertEqual(next(iter(self.table["scan"]["worst"])), last)
        self.assertIn(f"{share(self.table['scan']['worst'][last])} of the points on the bones are outside.", self.page)
        self.assertEqual(self.table["chosen"]["lengths"], 12)

    def test_the_three_ways(self) -> None:
        ways = [self.table["ways"][way] for way in WAYS]
        rows = {"The body's volume against the scan": [between(way["room"]) for way in ways]}
        rows |= {joint.capitalize(): [between(way["girth"][joint]) for way in ways] for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
        rows["Skin over one and a half times as long some way"] = [f"{100 * way['long'][0]:.1f}% to {100 * way['long'][1]:.1f}%" for way in ways]
        rows["Volume the skin goes round twice"] = [f"{way['twice'][0]:.0f} to {way['twice'][1]:.0f} ml" for way in ways]
        for name, cells in rows.items():
            self.assertIn(f"| {name} | {' | '.join(cells)} |", self.page)
        self.assertEqual(self.page.count("\n| "), len(rows) + 1)
        self.assertEqual((self.table["chosen"]["moments"], self.table["chosen"]["helpers"], self.table["chosen"]["keep"]), (12, 4, 4))
        dual = self.table["ways"]["dual"]
        self.assertIn(f"swell the knee by up to {100 * dual['girth']['knee'][1] - 100:.0f}% and the whole body by up to {100 * dual['room'][1] - 100:.0f}%", self.page)

    def test_how_far_a_hand_is_turned(self) -> None:
        low, high = self.table["turns"]["hand.palm"]
        self.assertIn(f"the hand is turned {low:.0f}° to {high:.0f}° from where it lay on the forearm, and up to {self.table['twists']['RForearm'][1]:.0f}° of that goes round the forearm's own line", self.page)

    def test_the_one_skin(self) -> None:
        told, chosen = self.table["skin"], self.table["chosen"]
        self.assertIn(f"on a grid of {chosen['cell']:.1f} mm. The pieces hold {told['pieces']:,.0f} ml and the one skin {told['whole']:,.0f} ml.", self.page)
        self.assertIn(f"within {told['off']['middle']:.1f} mm of it and 99 in 100 within {told['off']['most']:.1f} mm", self.page)
        self.assertEqual(sorted(told["leaned"]), ["Tail left.RSole", "Tail left.RTibFib"])
        self.assertIn(f"a gap of {chosen['gap']:.0f} mm was left there", self.page)
        self.assertIn(f"filled with cubes of {chosen['cube']:.0f} mm", self.page)

    def test_the_limits(self) -> None:
        best, ground = self.table["ways"]["strung"], self.table["ground"]
        self.assertIn(f"at least {best['hundredth'][0]:.1f} to {best['hundredth'][1]:.1f} times as long some way as it was", self.page)
        low, high = ground["sole"]
        self.assertIn(f"The skin of the feet is {low:.1f} to {high:.1f} mm lower, so the ground is drawn {0.5 * (low + high):.1f} mm lower", self.page)
        self.assertLess(0.5 * (high - low), 0.6)
        self.assertGreater(ground["belly"][0], 0.0)
        self.assertIn("No specialist has reviewed this.", self.page)
        self.assertNotIn("MUTATIONS", self.page)

    def test_the_pictures_words(self) -> None:
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["coat.webp", "joints.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        plain = self.table["ways"]["blend"]["girth"]
        self.assertEqual(sorted(plain, key=lambda one: plain[one][0])[:2], ["wrist", "shoulder"])
        self.assertIn(f"The plain way goes down to {share(plain['wrist'][0])} at the wrist and {share(plain['shoulder'][0])} at the shoulder.", found[1][0])
        self.assertIn(f"Dual quaternions stay between {share(self.least('dual'))} and {share(self.most('dual'))}. Helpers stay between {share(self.least('strung'))} and {share(self.most('strung'))}.", found[1][0])

    def test_the_two_front_pages(self) -> None:
        tail = self.table["tail"]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v39/README.md" in one)
            for said in ("The body keeps 99% of its volume", f"at least {share(self.least('strung'))} of its thickness", share(self.least("blend")), f"{share(tail['published'])} of the points on", f"{100 * tail['laid']:.1f}% are"):
                self.assertIn(said, line)
        self.assertLess(abs(tail["bones"] - tail["skin"]), 0.5)
        self.assertIn("as long as each other to half a millimetre", flat(ROOT / "ROADMAP.md"))
        for name in ("docs/bones/v37/README.md", "docs/handoffs/alligator-v7.md"):
            self.assertIn("v39/README.md", flat(ROOT / name))

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_coat.py", "test_bones_coat_saved.py"))
        self.assertIn(f"have {sums} tests on made-up shapes whose answers are known, and {pages} more hold", self.page)

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        self.assertEqual(sorted(source), ["dual", "scan", "shares"])
        for doi in (source["scan"]["doi"], *source["dual"]["doi"], *source["shares"]["doi"]):
            self.assertIn(f"https://doi.org/{doi}", self.page)
        self.assertEqual(self.table["version"], "bones-v39")


if __name__ == "__main__":
    unittest.main()
