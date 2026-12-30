"""What Bones V38's page, the notes it left in Alligator V7, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v38"
OLD, NEW = "v7", "recorded"


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def span(ends: list[float], signed: bool = False) -> str:
    """The least and the most, as the page writes them."""
    if signed:
        return " to ".join(f"{one:+.0f}%".replace("-", "−") for one in ends)
    return " to ".join(f"{one:.0f}°" for one in ends)


def line_with(path: Path, words: str) -> str:
    return next(one for one in flat(path).splitlines() if words in one)


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "thigh.json"))
        cls.page = flat(FOLDER / "README.md")

    def test_the_result(self) -> None:
        turned, long, fold = self.table["turned"], self.table["muscle"]["brevis"]["length"], self.table["fold"]
        self.assertIn(f"V7's thigh is {turned['middle']:.0f}° from the recorded one halfway through the step and up to {turned['most']:.0f}° from it late on.", self.page)
        self.assertEqual(turned["through"][10], turned["middle"])
        self.assertGreater(turned["through"].index(turned["most"]), 15)
        self.assertIn(f"The same animal's recorded steps are {self.table['others']['apart']:.0f}° from each other.", self.page)
        self.assertIn(f"the knee comes to fold {max(fold[NEW]):.0f}° back of straight down. In V7 it never passes {max(fold[OLD]):.0f}°.", self.page)
        self.assertIn(f"{long[OLD][0]:.0f}% to {long[OLD][1]:.0f}% longer than in the scan all through the step", self.page)
        self.assertIn(f"the same muscle goes from {long['ground'][1]:.0f}% longer to {-long['ground'][0]:.0f}% shorter while the foot is down", self.page)
        # It stops shortening halfway: from there it grows longer again before the foot goes up.
        old = self.table["muscle"]["brevis"]["through"][OLD]
        self.assertGreater(max(old[11:]), old[10] + 4.0)
        self.assertLess(old[10], old[0] - 10.0)

    def test_the_table_of_what_stands(self) -> None:
        low, fold = self.table["low"], self.table["fold"]
        hung = [", ".join(f"{low[way][n]:.0f}°" for n in (0, 10, 20)) for way in (OLD, NEW)]
        self.assertIn(row("Thigh below level at foot down, halfway and foot up", *hung, span([min(low["air"]), max(low["air"])])), self.page)
        self.assertIn(row("Knee folds back of straight down, least and most", *(span([min(one), max(one)]) for one in (fold[OLD], fold[NEW], fold["air"]))), self.page)
        for name, group in (("Short", "brevis"), ("Long", "longus")):
            for what, said in (("length", "length against the scan"), ("section", "section near the hip")):
                got = self.table["muscle"][group][what]
                self.assertIn(row(f"{name} muscle's {said}", *(span(got[key], True) for key in (OLD, "ground", "air"))), self.page)
            got = self.table["faces"][group]
            self.assertIn(row(f"Bone at the {name.lower()} muscle's place, against its pull", *(span(got[key]) for key in (OLD, NEW, "air"))), self.page)
            self.assertGreater(got[OLD][1], 90.0)
            self.assertLess(max(got[NEW][1], got["air"][1]), 90.0)

    def test_what_stands_and_what_does_not(self) -> None:
        steps = [*self.table["steps"].values(), {key: self.table[key][NEW] for key in ("low", "fold")}]
        self.assertEqual(len(steps), 13)
        self.assertEqual(self.table["others"]["steps"], 12)
        low = sorted(one["low"][10] for one in steps)
        self.assertIn(f"V7's hangs {self.table['low'][OLD][10]:.0f}° below level. The animal's thirteen recorded steps have it at {low[0]:.0f}° to {low[-1]:.0f}°, with the middle one at {low[6]:.0f}°.", self.page)
        self.assertIn(f"no nearer than {self.table['gap'][NEW][0]:.2f} mm to the trunk's bones in the recorded stride, and {self.table['gap'][OLD][0]:.2f} mm in V7", self.page)
        self.assertIn(f"at any of the {sum(self.table['stride']['moments'].values())} moments", self.page)
        old = self.table["fold"][OLD]
        under = [n for n in range(21) if old[n] < min(one["fold"][n] for one in steps)]
        self.assertTrue(set(range(6, 21)) <= set(under))
        self.assertNotIn(5, under)
        self.assertIn("From three tenths of the way through the step to its end", self.page)
        for one in steps:
            self.assertGreater(max(one["fold"]), 2.5 * max(old))

    def test_how_the_bones_lie(self) -> None:
        hip, thigh = self.table["laid"]["pelvis"], self.table["laid"]["thigh"]
        self.assertIn(row("Size against the recorded animal's", f"{hip['size']:.2f}", f"{thigh['size']:.2f}"), self.page)
        self.assertIn(row("How far apart the surfaces lie, the middle point", f"{hip['off']:.1f} mm", f"{thigh['off']:.1f} mm"), self.page)
        self.assertIn(row("Nine points in ten are within", f"{hip['off_most']:.1f} mm", f"{thigh['off_most']:.1f} mm"), self.page)
        self.assertIn(row("Its hip from the fitted one", f"{hip['hip']:.1f} mm right, {hip['other_hip']:.1f} mm left", f"{thigh['head']:.1f} mm"), self.page)
        self.assertIn(f"| Its knee from the fitted one | | {thigh['knee']:.1f} mm |", self.page)
        self.assertIn(f"The recorded knee's hinge is {thigh['hinge']:.0f}° from the one", self.page)
        self.assertIn(f"It folds within {thigh['shin']:.1f}° of the way the laid thigh says at the middle moment, and within {thigh['shin_most']:.1f}° at the worst.", self.page)
        self.assertIn(f"a pose would turn by up to {self.table['laid']['moved_by_choice']:.1f}°. That is small beside {self.table['turned']['middle']:.0f}° and {self.table['turned']['most']:.0f}°.", self.page)

    def test_the_stride_and_the_pictures(self) -> None:
        stride, fold, long = self.table["stride"], self.table["fold"], self.table["muscle"]["brevis"]["through"]
        self.assertIn(f"The record is {stride['seconds']:.2f} seconds of a stride of {stride['whole_seconds']:.2f}, and the thigh is {stride['closes']:.0f}° from its first pose at the last one.", self.page)
        self.assertIn(f"rises from {fold[NEW][0]:.0f} degrees back of straight down to {max(fold[NEW]):.0f}, and then falls to {fold[NEW][-1]:.0f}.", self.page)
        self.assertIn(f"From three tenths of the way on Alligator V7 stays under all of them. It goes from {fold[OLD][0]:.0f} to {fold[OLD][-1]:.0f} degrees", self.page)
        self.assertIn(f"In V7 it is {long[OLD][0]:.0f}% longer than in the scan at first and {long[OLD][-1]:.0f}% longer at the end.", self.page)
        self.assertIn(f"it goes from {long[NEW][0]:.0f}% longer to {-min(long[NEW]):.0f}% shorter, and ends {long[NEW][-1]:.0f}% longer.", self.page)

    def test_the_notes_elsewhere(self) -> None:
        turned, long, fold = self.table["turned"], self.table["muscle"]["brevis"]["length"], self.table["fold"]
        note = line_with(ROOT / "docs/alligator-v7/README.md", "> **Correction")
        self.assertIn("(../bones/v38/README.md)", note)
        self.assertIn(f"up to {turned['most']:.0f}° wrong late in the step", note)
        self.assertIn(f"{long[OLD][0]:.0f}% to {long[OLD][1]:.0f}% longer than in the scan here, goes from {long['ground'][1]:.0f}% longer to {-long['ground'][0]:.0f}% shorter there", note)
        self.assertIn("(../bones/v38/README.md)", flat(ROOT / "docs/handoffs/alligator-v7.md"))
        self.assertIn("(../v38/README.md)", flat(ROOT / "docs/bones/v35/README.md"))
        readme = line_with(ROOT / "README.md", "docs/bones/v38/README.md")
        self.assertIn(f"the knee folds {max(fold[NEW]):.0f}° back of straight down, and Alligator V7's never passed {max(fold[OLD]):.0f}°", readme)
        self.assertIn(f"from {long['ground'][1]:.0f}% longer than in the scan to {-long['ground'][0]:.0f}% shorter, where V7 kept it at least {long[OLD][0]:.0f}% longer", readme)
        roadmap = line_with(ROOT / "ROADMAP.md", "docs/bones/v38/README.md")
        self.assertIn(f"It is {turned['middle']:.0f}° from the recorded one halfway through the step and up to {turned['most']:.0f}° late on, where the animal's own steps are {self.table['others']['apart']:.0f}° apart.", roadmap)

    def test_what_was_checked_and_by_whom(self) -> None:
        for said in ("Specialist review pending", "- No specialist has reviewed this."):
            self.assertIn(said, self.page)
        sums, saved = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / f"test_bones_thigh{end}.py"), re.MULTILINE)) for end in ("", "_saved"))
        self.assertIn(f"have {sums} tests on made-up bones and a made-up recording, and {saved} more hold this page", self.page)

    def test_what_the_page_links_to_is_there(self) -> None:
        for name in re.findall(r"\]\(([^)#]+)\)", self.page):
            if not name.startswith("http"):
                self.assertTrue((FOLDER / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
