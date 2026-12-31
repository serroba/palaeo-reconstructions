"""What Bones V43's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_chicken as tool
from bones.table import tidy

FOLDER = ROOT / "docs" / "bones" / "v43"
FOWL = "jungle_fowl"
BONES = {"Thigh": tool.LEG[0], "Shin": tool.LEG[1], "Foot": tool.LEG[2]}
# The page's rows of how it walks: where each is in the table, here and among living birds, its unit, what it is divided by and how it is rounded.
WALKS = {
    "Sways from side to side": ("sway", "sway", " mm", 1.0, 0), "Bobs up and down": ("bob", "bob", " mm", 1.0, 1), "One stride": ("millimetres", "stride", " mm", 1.0, 0), "Speed": ("speed", "speed", " m/s", 1000.0, 2),
    "A foot is down for": ("stands", "stands", "%", 1.0, 0), "A stride takes": ("seconds", "seconds", " s", 1.0, 2),
}  # fmt: skip


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    best: dict[str, Any]
    walk: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "chicken.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.best = cls.table["skin"]["ways"][tool.STRUNG]
        cls.walk = cls.table["stride"]

    def rows(self, names: Any) -> list[str]:
        return [line for line in self.page.splitlines() if line.startswith("| ") and line.split(" |")[0][2:] in names]

    def test_the_result(self) -> None:
        thin = 100 * min(low for low, _ in self.best["girth"].values())
        self.assertIn(f"It walks at {self.walk['speed'] / 1000:.2f} m/s, and its skin keeps {100 * self.best['room'][0]:.0f}% of its volume and at least {thin:.0f}% of its thickness at every joint of the leg.", self.page)
        other = json.loads(flat(ROOT / "docs" / "bones" / "v39" / "coat.json"))["ways"][tool.STRUNG]["girth"]
        self.assertIn(f"The alligator's worst joint kept {100 * min(low for low, _ in other.values()):.0f}%.", self.page)
        self.assertGreater(min(self.best["room"]), 0.99)

    def test_the_leg(self) -> None:
        lines = self.rows(BONES)
        self.assertEqual(len(lines), 3)
        for line, (called, name) in zip(lines, BONES.items(), strict=True):
            told = [self.table["angles"][kind][when][name] for when in ("down", "up") for kind in ("carried", "asked", "walked")]
            self.assertEqual(line, f"| {called} | {' | '.join(f'{one:.0f}°' for one in told)} |")
        planted = self.table["planted"]
        self.assertIn("slide by {:.1f} mm, and by {:.1f} mm at worst.".format(*planted["slid"]), self.page)
        self.assertIn(f"No bone is turned by more than {max(planted['turned'].values()):.1f}° to stop that.", self.page)

    def test_beside_living_birds(self) -> None:
        lines = self.rows(WALKS)
        self.assertEqual(len(lines), len(WALKS))
        within = []
        for line, (called, (mine, theirs, unit, by, digits)) in zip(lines, WALKS.items(), strict=True):
            here = self.walk[mine] / by
            birds = [[one / by for one in self.walk["published"][kind][theirs]] for kind in (FOWL, "broilers")]
            self.assertEqual(line, f"| {called} | {here:.{digits}f}{unit} | {' | '.join(f'{middle:.{digits}f} ± {spread:.{digits}f}{unit}' for middle, spread in birds)} |")
            if abs(here - birds[0][0]) <= birds[0][1]:
                within.append(called)
        # The three that the page's opening says are within the spread, and no others.
        self.assertEqual(within, ["Sways from side to side", "Bobs up and down", "Speed"])
        fowl, broilers = (self.walk["published"][kind] for kind in (FOWL, "broilers"))
        self.assertIn("The other three things asked are not: its stride is shorter and quicker than theirs, and each foot is down for less of it.", self.page)
        for mine, theirs in (("millimetres", "stride"), ("seconds", "seconds"), ("stands", "stands")):
            self.assertLess(self.walk[mine], fowl[theirs][0] - fowl[theirs][1])
        for name in ("sway", "bob"):
            self.assertGreater(broilers[name][0] - broilers[name][1], self.walk[name])

    def test_what_was_found_and_what_was_carried(self) -> None:
        bones = self.table["bones"].values()
        longer = sum(one[1] for one in bones) / sum(one[0] for one in bones)
        self.assertIn(f"The chicken's leg is {longer:.2f} times as long, and so are the sway and the bob.", self.page)
        self.assertAlmostEqual(self.walk["seconds"], self.walk["tinamou"] * longer**0.5, 3)
        self.assertAlmostEqual(self.walk["speed"], self.walk["millimetres"] / self.walk["seconds"], delta=0.2)

    def test_how_the_walk_was_made(self) -> None:
        laid, toes = self.table["laid"], self.table["toes"]
        self.assertTrue(all(0.4 < laid[name]["off"][0] < 0.5 for name in tool.LEG))
        self.assertIn("The middle one of their corners is within 0.5 mm of the chicken's bone.", self.page)
        self.assertIn(f"The two bones at the knee put it {laid['joints']['knee']:.1f} mm apart, and the two at the ankle {laid['joints']['ankle']:.1f} mm.", self.page)
        self.assertIn(f"The heel lifts at {100 * toes['lifts']:.0f}% of the stand,", self.page)
        self.assertIn(f"The hind toe is bent up by {toes['bent']:.0f}° at most,", self.page)
        self.assertIn(f"laid in the chicken's to {laid['hips']['off']:.1f} mm.", self.page)
        self.assertIn(f"no toe leaves it by more than {max(toes['parted'].values()):.1f} mm.", self.page)

    def test_the_skin(self) -> None:
        lines = self.rows(("Hip", "Knee", "Ankle", "Toes"))
        self.assertEqual(len(lines), 4)
        ways = self.table["skin"]["ways"]
        for line, joint in zip(lines, tool.RINGS, strict=True):
            told = [100 * ways[way]["girth"][joint][0] for way in (tool.BLEND, tool.DUAL, tool.STRUNG)]
            self.assertEqual(line, f"| {joint.capitalize()} | {' | '.join(f'{one:.0f}%' for one in told)} |")
        out = self.table["drawn_out"]
        self.assertIn(f"threads of skin were drawn out to {out['touching']:.3g} times their length.", self.page)
        self.assertIn(f"the most it is drawn out is now {out['apart']:.3g} times,", self.page)
        scan = self.table["skin"]["scan"]
        self.assertIn(f"{100 * scan['out']:.1f}% of the bones' corners are outside the skin at rest, most of them in the toes, and {100 * self.best['out'][1]:.1f}% at most as it walks.", self.page)
        self.assertTrue(all("RHD" in name for name in scan["worst"]))

    def test_the_ground(self) -> None:
        # The lowest skin is over the ground at every moment asked after, and by less than a third of a millimetre.
        low, high = self.table["ground"]["sole"]
        self.assertTrue(-0.34 < low <= high <= 0.0)
        self.assertIn("Its feet stay where they stand.", self.page)

    def test_the_pictures_words(self) -> None:
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["walk.webp", "leg.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        fowl = self.walk["published"][FOWL]
        self.assertIn(f"it sways {self.walk['sway']:.0f} mm where they sway {fowl['sway'][0]:.0f} plus or minus {fowl['sway'][1]:.0f}, bobs {self.walk['bob']:.1f} mm against {fowl['bob'][0]:.1f} plus or minus {fowl['bob'][1]:.1f},", found[0][0])
        self.assertIn(f"goes {self.walk['speed'] / 1000:.2f} metres a second against {fowl['speed'][0] / 1000:.2f} plus or minus {fowl['speed'][1] / 1000:.2f}.", found[0][0])
        ways = self.table["skin"]["ways"]
        plain = ways[tool.BLEND]["girth"]
        self.assertIn(f"Mixed the plain way the toes thin to {100 * plain['toes'][0]:.0f}% and the ankle to {100 * plain['ankle'][0]:.0f}%.", found[1][0])
        self.assertIn("no joint goes below 95%.", found[1][0])
        self.assertGreater(min(low for way in (tool.DUAL, tool.STRUNG) for low, _ in ways[way]["girth"].values()), 0.95)

    def test_the_front_pages(self) -> None:
        thin = 100 * min(low for low, _ in self.best["girth"].values())
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v43/README.md" in one)
            self.assertIn(f"keeps {100 * self.best['room'][0]:.0f}% of its volume and at least {thin:.0f}% of its thickness at every joint of the leg", line)
            self.assertIn("a tinamou's", line)
            self.assertIn("shorter and quicker", line)
        self.assertIn(f"It walks at {self.walk['speed'] / 1000:.2f} m/s", line)
        self.assertIn("v43/README.md", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_counts_it_gives(self) -> None:
        tests = {name: len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_gait.py", "test_bones_chicken.py", "test_bones_chicken_saved.py")}
        pages = tests.pop("test_bones_chicken_saved.py")
        self.assertIn(f"have {sum(tests.values())} tests on a made-up bird and a made-up chicken whose answers are known, and {pages} more hold", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|AFTER", self.page))

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        self.assertEqual(sorted(source), ["angles", "beside", "scan", "stride"])
        for name in ("angles", "beside", "scan"):
            self.assertIn(f"https://doi.org/{source[name]['doi']}", self.page)
        self.assertTrue(source["stride"]["record"].startswith("https://doi.org/10.1371/journal.pcbi.1008843"))
        self.assertIn("https://doi.org/10.1371/journal.pcbi.1008843)", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, tool.SOURCES))
        self.assertEqual(self.table["about"], tool.ABOUT)
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source", "chosen")), "supposed"]))
        self.assertEqual(self.walk["published"], tidy(tool.BESIDE, tool.WRITTEN))
        self.assertEqual({name: tuple(self.table["angles"]["asked"][when][name] for when in ("down", "up")) for name in tool.LEG}, tool.PUBLISHED)
        for said in ("No chicken was filmed for this.", "It is a made-up walk with two real birds behind it, and not a recording.", "No specialist has reviewed this."):
            self.assertIn(said, self.page)


if __name__ == "__main__":
    unittest.main()
