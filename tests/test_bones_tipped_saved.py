"""What Bones V35's page, Alligator V7's correction, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v35"


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "tipped.json"))
        cls.page = flat(FOLDER / "README.md")

    def test_the_result(self) -> None:
        turned, tipped = (self.table["angle"]["rotation"][how]["off"] for how in ("turned", "tipped"))
        ankle = {how: self.table["leg"][how]["ankle"] for how in ("turned", "tipped")}
        self.assertIn(f"Over {self.table['steps']['both']} steps found in both", self.page)
        self.assertIn(f"the published rotation of the thigh is {tipped:.0f}° from the recorded one. Read as turns it is {turned:.0f}° from it.", self.page)
        self.assertIn(f"The ankle comes out {ankle['tipped']:.2f} of the leg's length off and not {ankle['turned']:.2f}.", self.page)
        speed = self.table["speed"]
        self.assertIn(f"for {self.table['steps']['front']} steps, and no front leg", self.page)
        self.assertIn(f"carry the wrist back at {speed['front']['tipped']['share'][1]:.2f} of the walking speed, as the ankle goes at {speed['hind']['tipped']['share'][1]:.2f}.", self.page)

    def test_the_tables(self) -> None:
        for name, one in self.table["angle"].items():
            self.assertIn(row(name.capitalize(), f"{one['turned']['off']:.1f}°", f"{one['tipped']['off']:.1f}°", f"{one['turned']['alike']:.2f}", f"{one['tipped']['alike']:.2f}"), self.page)
        leg = self.table["leg"]
        for name, how in (("Turns", "turned"), ("Tilts", "tipped")):
            self.assertIn(row(name, f"{leg[how]['knee']:.2f}", f"{leg[how]['ankle']:.2f}", f"{leg[how]['travel']:.2f}"), self.page)
        self.assertIn(f"| Recorded | | | {leg['recorded']['travel']:.2f} |", self.page)
        for size, one in self.table["thigh"].items():
            turned, tipped = one["turned"], one["tipped"]
            self.assertIn(row(size, f"{one['steps']} of {one['played']}", f"{turned['whole']:.0f}° and {turned['whole_most']:.0f}°", f"{tipped['whole']:.0f}° and {tipped['whole_most']:.0f}°", f"{turned['bone']:.0f}° and {turned['bone_most']:.0f}°"), self.page)
        self.assertEqual(sum(one["steps"] for one in self.table["thigh"].values()), self.table["steps"]["both"])
        self.assertEqual(sum(one["played"] for one in self.table["thigh"].values()), self.table["steps"]["hind"])
        speed = self.table["speed"]
        self.assertIn(row("Ankle, share of the walking speed", *(f"{one:.2f}" for one in (speed["hind"]["turned"]["share"][1], speed["hind"]["tipped"]["share"][1], speed["hind"]["recorded"][1]))), self.page)
        self.assertIn(row("Wrist, share of the walking speed", *(f"{speed['front'][how]['share'][1]:.2f}" for how in ("turned", "tipped"))) + " |", self.page)

    def test_the_rest_of_the_numbers(self) -> None:
        leg, front = self.table["leg"]["tipped"], self.table["path"]["front"]["far"]
        self.assertIn(f"It came out as recorded at {100 * leg['over']:.0f}% of moments. Were it known, the ankle would be {leg['known']:.2f} off and not {leg['ankle']:.2f}.", self.page)
        likely = self.table["speed"]["front"]["tipped"]["likely"]
        self.assertIn(f"With the upper bone a half or three fifths of the arm, the wrist's share as tilts is {likely[0]:.2f} or {likely[1]:.2f}.", self.page)
        self.assertIn(f"goes from {-front[0][1]:.2f} of the arm's length ahead of the shoulder to {max(one[1] for one in front):.2f} behind it, and stays {min(one[2] for one in front):.2f} to {max(one[2] for one in front):.2f} below it", self.page)
        self.assertEqual(front[0][1], min(one[1] for one in front))
        drawn = self.table["drawn"]
        self.assertIn(f"it comes out better than most, {drawn['tipped']:.2f} of a leg off where the middle step of all is {leg['ankle']:.2f}", self.page)
        self.assertLess(drawn["tipped"], leg["ankle"])

    def test_the_pictures_words(self) -> None:
        turned, tipped = (self.table["leg"][how]["through"] for how in ("turned", "tipped"))
        self.assertIn(f"Read as turns it is {turned[0]:.2f} of a leg off at first and rises to {max(turned):.2f} near the end. Read as tilts it stays between {min(tipped):.2f} and {max(tipped):.2f}.", self.page)
        speed = self.table["speed"]
        hind = [speed["hind"]["turned"]["share"][1], speed["hind"]["tipped"]["share"][1], speed["hind"]["recorded"][1]]
        self.assertIn("is at {:.2f} read as turns, {:.2f} read as tilts and {:.2f} as recorded".format(*hind), self.page)
        self.assertIn("is at {:.2f} read as turns and {:.2f} read as tilts".format(*(speed["front"][how]["share"][1] for how in ("turned", "tipped"))), self.page)

    def test_the_study_it_corrects_says_so(self) -> None:
        note = next(line for line in flat(ROOT / "docs/alligator-v7/README.md").splitlines() if line.startswith("> **Correction"))
        most = max(one["turned"]["bone_most"] for name, one in self.table["thigh"].items() if name == "Large")
        for text in (note, self.page):
            self.assertIn(f"up to {most:.0f}°", text)
        self.assertIn("(../bones/v35/README.md)", note)
        self.assertIn(f"full recordings of {self.table['steps']['both']} of the same steps", note)
        self.assertIn("(../bones/v35/README.md)", flat(ROOT / "docs/handoffs/alligator-v7.md"))
        self.assertIn("(../../alligator-v7/README.md)", self.page)
        # Both readings say the same of how low the thigh hangs, so V7's own figure for it stands.
        low = self.table["angle"]["abduction"]
        self.assertEqual(low["turned"], low["tipped"])

    def test_the_readme_and_the_roadmap(self) -> None:
        ankle = {how: f"{self.table['leg'][how]['ankle']:.2f}" for how in ("turned", "tipped")}
        steps = self.table["steps"]
        readme = next(line for line in flat(ROOT / "README.md").splitlines() if "docs/bones/v35/README.md" in line)
        self.assertIn(f"over {steps['both']} steps recorded in full. Read so, the ankle comes out {ankle['tipped']} of the leg's length off where it was {ankle['turned']}.", readme)
        roadmap = next(line for line in flat(ROOT / "ROADMAP.md").splitlines() if "docs/bones/v35/README.md" in line)
        self.assertIn(f"full recordings of {steps['both']} of the same steps they fit as tilts, and the ankle comes out {ankle['tipped']} of the leg's length off and not {ankle['turned']}.", roadmap)
        self.assertIn(f"The front leg's {steps['front']} steps", roadmap)

    def test_what_the_page_links_to_is_there(self) -> None:
        for name in re.findall(r"\]\(([^)#]+)\)", self.page):
            if not name.startswith("http"):
                self.assertTrue((FOLDER / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
