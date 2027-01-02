"""What Bones V52's page, the pages that link to it, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_velociraptor as draft
import bones_velociraptor_neck as tool

FOLDER = ROOT / "docs" / "bones" / "v52"


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def part(share: float) -> str:
    return f"{100 * share:.0f}%"


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    skin: dict[str, Any]
    was: dict[str, Any]
    wider: float

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "velociraptor.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.skin, cls.was = cls.table["skin"], cls.table["before"]["skin"]
        cls.wider = cls.table["laid"]["neck"][1] / cls.table["before"]["neck"][1]

    def past(self, column: int) -> tuple[str, str]:
        """The least and the most that one of the tails is deep for its bones, past the root."""
        some = [row[column] for row in self.table["tail"] if row[0] >= tool.ROOT_ENDS]
        return f"{min(some):.1f}", f"{max(some):.1f}"

    def test_the_result(self) -> None:
        neck = self.table["neck"]
        self.assertIn(f"The neck is now {self.wider:.2f} times as wide. It has {neck['now']:.1f} times the room of its bones' outlines, as the chicken's has and as the middle one of the authors' birds does.", self.page)
        self.assertIn(f"The animal's middle moves ahead, from {part(self.was['under'])} to {part(self.skin['under'])} of the way along its longest toe. It holds {self.skin['litres']:.1f} litres, as before.", self.page)
        self.assertEqual(f"{self.was['litres']:.1f}", f"{self.skin['litres']:.1f}")
        for name in ("long", "high", "hip", "base", "tip", "ground"):
            self.assertEqual(self.was[name], self.skin[name], name)

    def test_the_neck(self) -> None:
        neck = self.table["neck"]
        rows = dict(re.findall(r"^\| ([^|]+) \| ([^|]+) \|$", self.page, re.MULTILINE))
        low, middle, high = (f"{one:.1f}" for one in neck["birds"])
        self.assertEqual([rows[name] for name in ("The chicken", "Bones V50", "Bones V52")], [f"{neck[name]:.1f}" for name in ("chicken", "before", "now")])
        self.assertEqual(rows["The authors' birds, the leaner quarter, the middle one and the fuller quarter"], f"{low}, {middle} and {high}")
        # As the chicken's has: within a twentieth. And as much fuller as it is wider and deeper.
        self.assertLess(abs(neck["now"] / neck["chicken"] - 1.0), 0.05)
        self.assertAlmostEqual(neck["now"] / neck["before"] / self.wider**2, 1.0, delta=0.06)

    def test_the_root(self) -> None:
        rows = {place: (fossil, before, now) for place, fossil, before, now in self.table["root"]}
        self.assertEqual(list(rows), [place for place, _, _ in tool.FOSSIL if place <= tool.ROOT_ENDS])
        fossil, before, _ = rows[0.07]
        self.assertIn(f"Seven hundredths of the way along, the skin of *Anchiornis* is {fossil:.1f} times as deep as a fifth of the way along. Bones V50 had {before:.1f} times.", self.page)
        self.assertEqual(rows[tool.ROOT_ENDS], (1.0, 1.0, 1.0))
        self.assertTrue(all(abs(now / fossil - 1.0) < 0.02 for fossil, _, now in rows.values()))
        self.assertTrue(all(before > 1.1 * fossil for place, (fossil, before, _) in rows.items() if place < tool.ROOT_ENDS))
        for (place, skin, bones), row in zip(tool.FOSSIL, self.table["tail"], strict=True):
            self.assertEqual(row[0], place)
            self.assertAlmostEqual(row[1], skin / bones, places=2)

    def test_the_rest_of_the_tail(self) -> None:
        fossil, before, now, other = (self.past(n) for n in range(1, 5))
        self.assertEqual(before, now)
        self.assertIn(f"the skin of the fossil is {fossil[0]} to {fossil[1]} times as deep as its bones. The draft, with half of a crocodilian's flesh, has {now[0]} to {now[1]}.", self.page)
        self.assertIn(f"It has {other[0]} to {other[1]} times.", self.page)
        self.assertEqual(self.table["chosen"]["tail"], 0.5)
        self.assertIn(f"has {now[0]} to {now[1]} times and the fossil {fossil[0]} to {fossil[1]}. By the same measure the Microraptor's tail, with {other[0]} to {other[1]}, is too thin.", flat(ROOT / "ROADMAP.md"))
        third = next(row for row in self.table["tail"] if row[0] == 0.055)
        self.assertIn(f"at {third[3]:.1f} times against {third[1]:.1f} about the third tail bone.", self.page)
        self.assertIn(f"On the slab itself the skin is {min(self.table['slab']):.1f} to {max(self.table['slab']):.1f} times as deep as the bones at three places", self.page)
        for (skin, bones), one in zip(tool.SLAB, self.table["slab"], strict=True):
            self.assertAlmostEqual(one, skin / bones, places=2)

    def test_the_pictures(self) -> None:
        words = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(words), ["velociraptor.webp", "close.webp", "tail.webp"])
        for name, one in words.items():
            self.assertGreater(len(one), 150)
            self.assertTrue((FOLDER / name).is_file())
        _, fossil, before, _ = self.table["root"][0]
        self.assertIn(f"The orange dots of Anchiornis fall in a curve from {fossil:.1f} to 1. The thick grey line of Bones V50 falls nearly straight from {before:.1f} to 1", words["tail.webp"])
        (low, high), (least, most), other = self.past(1), self.past(3), self.past(4)
        self.assertIn(f"The dots lie between {low} and {high}. The two drafts are one line there, rising from {least} to {most}. The Microraptor of Bones V51 is a pale line at {other[0]}, under them all.", words["tail.webp"])

    def test_whether_it_stands(self) -> None:
        tails, were = self.table["tails"], self.table["before"]["tails"]
        behind = -were["whole"] * (self.was["tip"] - self.was["base"])
        self.assertIn(f"its middle is over its toes, {part(self.skin['under'])} of the way along the longest, where Bones V50 had {part(self.was['under'])}. With no flesh on the tail it would be {part(tails['none'])} of the way along. With all of a crocodilian's tail muscle it would be {part(tails['whole'])}, just over the toe's beginning, where Bones V50 was {behind:.0f} mm behind it.", self.page)
        self.assertIn(f"it would hold {self.table['rule']['all'][1]:.1f} litres.", self.page)

    def test_how_it_was_made(self) -> None:
        apart, (middle, most), (_, out) = self.table["apart"], self.skin["moved"], self.skin["let"]
        self.assertEqual(apart["other"], ["root"])
        self.assertIn(f"Of the {apart['parts']} parts that are not the chicken's skin, only the root is otherwise than in Bones V50. Of the chicken's skin, {part(apart['went'])} moved by more than a tenth of a millimetre, all of it {(apart['back'] - self.table['joints']['hip'][0]) / 10:.0f} cm or more ahead of the hip", self.page)
        self.assertIn(f"Taking the edges off moved the skin by {middle:.1f} mm at the middle corner and {most:.1f} mm at most. It was let out by up to {out:.1f} mm where an outline came through, as in Bones V50.", self.page)
        self.assertEqual(f"{self.was['let'][1]:.1f}", f"{out:.1f}")
        self.assertEqual(self.table["out"][0], 0.0)
        self.assertLess(self.table["out"][1], 0.0)
        # Everything chosen is as it was but what the page tells.
        before = json.loads(flat(ROOT / "docs" / "bones" / "v50" / "velociraptor.json"))["chosen"]
        self.assertEqual({name for name in self.table["chosen"] if self.table["chosen"][name] != before.get(name)}, {"filling", "sweep"})
        self.assertEqual(self.table["chosen"]["filling"], [*tool.HIPS])
        self.assertEqual(len(self.table["chosen"]["sweep"]), 8)
        self.assertIn("how deep the tail is at eight places behind the hips", self.page)
        self.assertGreater(min(tool.HIPS), min(draft.VELOCIRAPTOR.hips))

    def test_what_it_says_of_itself(self) -> None:
        for said in ("**It is not what a Velociraptor looked like.**", "**One fossil gave the curve.**", "**How wide the root is, is guessed.**", "**Correction.** Bones V51 said that *Anchiornis* makes the whole tail of Bones V50 look too thick. That does not hold.", "Only the summary was read", "No specialist has reviewed this."):
            self.assertIn(said, self.page)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_velociraptor_neck.py", "test_bones_velociraptor_neck_saved.py"))
        self.assertIn(f"have {sums} tests on made-up shapes whose answer is known, and {pages} more hold this page", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN", self.page))

    def test_the_front_pages(self) -> None:
        readme, roadmap = (next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v52/README.md" in one) for name in ("README.md", "ROADMAP.md"))
        neck, moved = self.table["neck"], (part(self.was["under"]), part(self.skin["under"]))
        self.assertIn(f"It is now {self.wider:.2f} times as wide and has {neck['now']:.1f} times the room of its bones, as living birds have.", readme)
        self.assertIn(f"Its middle moved from {moved[0]} to {moved[1]} of the way along its longest toe.", readme)
        self.assertIn(f"so the neck is {self.wider:.2f} times as wide. Its flesh is {neck['now']:.1f} times the room of its bones' outlines, where it was {neck['before']:.1f}, the chicken has {neck['chicken']:.1f} and the middle one of the birds {neck['birds'][1]:.1f}.", roadmap)
        self.assertIn(f"The animal holds {self.skin['litres']:.1f} litres as before, and its middle is {moved[1]} of the way along its longest toe, from {moved[0]}. With all of a crocodilian's tail muscle it is at {part(self.table['tails']['whole'])}, where it was behind the toe.", roadmap)

    def test_the_pages_that_link_to_it(self) -> None:
        folder = ROOT / "docs" / "bones"
        self.assertIn("[Bones V52: this animal with a wider neck and a curved root to its tail](../v52/README.md)", flat(folder / "v50" / "README.md"))
        self.assertIn("(Correction, same day: [Bones V52](../v52/README.md#the-tail) held both to the depth of their own bones, and by that only the root of the Velociraptor's tail is too thick, and this tail is too thin.)", flat(folder / "v51" / "README.md"))
        self.assertIn("[Bones V52](../bones/v52/README.md) gives the Velociraptor a wider neck and a curved root to its tail", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_what_it_was_made_from(self) -> None:
        credits = next(one for one in flat(ROOT / "CREDITS.md").splitlines() if "docs/bones/v52/README.md" in one)
        source = self.table["source"]
        for page in (self.page, credits):
            for doi in (f"{source['outlines']['doi']}.v2", source["anchiornis"]["doi"], "10.1038/s41467-023-37317-y"):
                self.assertIn(f"[doi:{doi}](https://doi.org/{doi}), CC BY 4.0", page)
        self.assertEqual((self.table["version"], source, self.table["about"]), (tool.VERSION, json.loads(json.dumps(tool.SOURCES)), tool.ABOUT))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
