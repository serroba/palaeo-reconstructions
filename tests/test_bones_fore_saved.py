"""What Bones V36's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v36"
SMALL = ("al10", "al11", "al12")


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def signed(value: float) -> str:
    return f"{value:.0f}".replace("-", "−")


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "fore.json"))
        cls.page = flat(FOLDER / "README.md")

    def middle(self, joint: str, how: str) -> str:
        return f"{self.table[joint][how]['middle']:.2f}"

    def test_the_result(self) -> None:
        self.assertIn(f"puts the middle animal's elbow {self.middle('elbow', 'rule')} of an upper arm off. A guess made without any rule is {self.middle('elbow', 'none')} off.", self.page)
        self.assertIn(f"The back leg asked the same way is {self.middle('knee', 'rule')} off, against {self.middle('knee', 'none')}.", self.page)
        self.assertIn(f"An elbow straight out to the side is {self.middle('elbow', 'side')} off.", self.page)
        out = self.table["elbow"]["out"]
        self.assertEqual(len(out), 7)
        self.assertIn(f"In all seven animals the elbow is within {max(abs(one) for one in out.values()):.0f}° of straight behind", self.page)
        rule, straight = (self.table["elbow"][how]["animals"] for how in ("rule", "straight"))
        self.assertEqual(sum(rule[name] < straight[name] for name in rule), 5)
        self.assertTrue(all(rule[name] < straight[name] for name in SMALL))
        self.assertIn(f"That alone is {self.middle('elbow', 'straight')} off. The rule is nearer in five of the seven animals", self.page)

    def test_the_table(self) -> None:
        for said, how in (("By the leg rule, told the other animals' ranges", "rule"), ("Straight behind for the elbow, straight ahead for the knee", "straight"), ("As far round as the other animals' middle one", "others"), ("Straight out to the side", "side"), ("Anywhere on its ring", "none")):
            self.assertIn(f"| {said} | {self.middle('elbow', how)} | {self.middle('knee', how)} |", self.page)
        self.assertIn(f"a back leg's knee is itself {self.table['seen']['middle']:.2f} of a thigh from the recorded one", self.page)

    def test_the_pictures_words(self) -> None:
        for joint, hows in (("elbow", ("rule", "straight", "side")), ("knee", ("rule", "straight"))):
            for how in hows:
                off = self.table[joint][how]["animals"].values()
                self.assertRegex(self.page, rf"between {min(off):.2f} and {max(off):.2f}")
        self.assertIn(f"Left, the elbow of {'seven' if len(self.table['elbow']['out']) == 7 else '?'} animals.", self.page)
        self.assertIn(f"Right, the knee of {'eight' if len(self.table['knee']['out']) == 8 else '?'} animals.", self.page)

    def test_what_the_base_has(self) -> None:
        scan, base = self.table["scan"], self.table["base"]
        steps = sum(one["steps"] for one in self.table["animals"].values())
        self.assertEqual(steps, 72)
        self.assertIn(f"{scan['socket']:.1f} mm from the middle of the shoulder blade's hollow", self.page)
        self.assertIn(f"{scan['upper']:.1f} mm and {scan['lower']:.1f} mm from joint to joint, so the upper one is {scan['share']:.2f} of the limb", self.page)
        self.assertEqual(round(scan["square"]), 90)
        low, high = base["low"], base["high"]
        self.assertIn(f"back {signed(low[0])}° to {signed(high[0])}°, leaning {signed(low[1])}° to {signed(high[1])}°, facing {signed(low[2])}° to {signed(high[2])}° | {steps} living steps", self.page)
        back, down = [one[1] for one in base["path"]], [one[2] for one in base["path"]]
        self.assertEqual(len(back), 21)
        self.assertIn(f"from {-back[0]:.2f} of the limb ahead of the shoulder to {max(back):.2f} behind it, {min(down):.2f} to {max(down):.2f} below", self.page)
        self.assertEqual(back[0], min(back))
        moved = scan["moved"]
        self.assertIn(f"the shoulder moves by at most {moved['shoulder']:.1f} mm, the elbow by {moved['elbow']:.1f} mm and the elbow's hinge by {moved['axis']:.0f}°", self.page)
        self.assertEqual(base["share"], scan["share"])

    def test_the_guessed_step_and_what_could_change_it(self) -> None:
        kin = {what: f"{one['middle']:.2f}" for what, one in self.table["kin"].items()}
        self.assertIn(f"the wrist is {kin['wrist']} of an upper arm off and the elbow {kin['elbow']}. A wrist held still at the middle of that path is {kin['still']} off.", self.page)
        left = self.table["elbow"]["left"]
        self.assertIn(f"taken into a range, the elbow is {left['0']:.2f} off", self.page)
        rest = [one for name, one in left.items() if name != "0"]
        self.assertEqual(sorted(left, key=float), ["0", "1", "5", "10", "25"])
        self.assertIn(f"Leaving out from 1% to 25% gives {min(rest):.2f} to {max(rest):.2f}", self.page)
        shares = self.table["shares"]
        self.assertIn(f"the rule's elbow is {shares['0.5']['rule']:.2f} or {shares['0.6']['rule']:.2f} off, and stays the nearest", self.page)
        for one in shares.values():
            self.assertEqual(min(one, key=lambda how, one=one: one[how]), "rule")

    def test_the_small_and_the_large(self) -> None:
        out, weights = self.table["elbow"]["out"], self.table["weights"]
        small, large = ([out[name] for name in out if (name in SMALL) == which] for which in (True, False))
        self.assertIn(f"hold the elbow {min(small):.0f}° to {max(small):.0f}° out from straight behind", self.page)
        heavy = [weights[name] for name in out if name not in SMALL]
        self.assertIn(f"The four of {min(heavy):.1f} to {max(heavy):.1f} kg hold it {signed(min(large))}° to {signed(max(large))}° out", self.page)
        self.assertEqual({round(weights[name], 1) for name in SMALL}, {0.2})

    def test_the_two_front_pages(self) -> None:
        for name, text in (("README.md", "puts its elbow {} of an upper arm off, where a guess made without any rule is {} off"), ("ROADMAP.md", "puts the elbow {} of an upper arm off, where no rule has it {} off")):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v36/README.md" in one)
            self.assertIn(text.format(self.middle("elbow", "rule"), self.middle("elbow", "none")), line)
        self.assertIn(f"an elbow straight out to the side is {self.middle('elbow', 'side')} off. Putting it straight behind does nearly as well, at {self.middle('elbow', 'straight')}.", flat(ROOT / "ROADMAP.md"))

    def test_the_pictures_are_described_and_there(self) -> None:
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["arm.webp", "off.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())

    def test_it_says_what_it_is_not(self) -> None:
        self.assertIn("No specialist has reviewed this.", self.page)
        self.assertEqual(sorted(self.table["source"]), ["alligator", "angles", "scan", "sizes"])
        for source in self.table["source"].values():
            # A figshare record is named with its version in one place and without in another.
            self.assertIn(re.sub(r"\.v\d+$", "", source.get("doi") or source["record"].removeprefix("https://doi.org/")), self.page)


if __name__ == "__main__":
    unittest.main()
