"""What Bones V42's page, the README and the roadmap say, held to the saved table."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_mend as tool

FOLDER = ROOT / "docs" / "bones" / "v42"
# The page's name for each cut, in its order.
ROWS = {
    "Neck on trunk": "Neck4 on Torso", "Neck, third piece": "Neck3 on Neck4", "Neck, second piece": "Neck2 on Neck3", "Neck, first piece": "Neck1 on Neck2", "Head on neck": "Skull on Neck1", "Tail on trunk": "Tail on Torso",
    "Upper arm on trunk": "RHumerus on Torso", "Forearm on upper arm": "RForearm on RHumerus", "Hand on forearm": "RHand on RForearm", "Thigh on trunk": "RFemur on Torso", "Shank on thigh": "RTibiotarsus on RFemur",
    "Foot on shank": "RTarsometatarsus on RTibiotarsus", "Hind toe on foot": "RHDIb on RTarsometatarsus", "Inner toe on foot": "RHDIIa on RTarsometatarsus", "Middle toe on foot": "RHDIIIa on RTarsometatarsus",
    "Outer toe on foot": "RHDIVa on RTarsometatarsus", "Inner toe, end": "RHDIIb on RHDIIa", "Middle toe, second piece": "RHDIIIb on RHDIIIa", "Middle toe, end": "RHDIIIc on RHDIIIb", "Outer toe, end": "RHDIVb on RHDIVa",
}  # fmt: skip
WORDS = {4: "four", 10: "ten", 14: "14"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    cuts: dict[str, Any]
    touching: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(flat(FOLDER / "mend.json"))
        cls.page = flat(FOLDER / "README.md")
        cls.cuts = cls.table["cuts"] | {f"{name} on {tool.FOOT}": one for name, one in cls.table["toes"].items() if name != "all"}
        cls.touching = {name: one for name, one in cls.table["bones"].items() if one["matched"][0]}

    def test_the_result(self) -> None:
        self.assertEqual((len(self.table["turned"]), len(self.cuts)), (21, 20))
        self.assertIn(f"All 21 pieces go back on the ones they were cut from, and the skin over them is one closed surface of {self.table['skin']['whole']:.0f} ml. At each of the 20 cuts there is one place", self.page)
        for name, one in self.cuts.items():
            self.assertGreater(one["matched"][0], one["matched"][1], name)
        self.assertIn(f"The faces of no cut are more than {max(one['off'][0] for one in self.cuts.values()):.2f} mm apart there", self.page)

    def test_the_part_whose_answer_is_known(self) -> None:
        self.assertLess(self.table["blind"], 0.01)
        self.assertIn(f"puts the tail {self.table['blind']:.3f} mm from where they published it.", self.page)

    def test_the_rows(self) -> None:
        self.assertEqual(sorted(ROWS.values()), sorted(self.cuts))
        lines = [line for line in self.page.splitlines() if line.startswith("| ") and line.split(" |")[0][2:] in ROWS]
        self.assertEqual([line.split(" |")[0][2:] for line in lines], list(ROWS))
        for line, (called, name) in zip(lines, ROWS.items(), strict=True):
            one, bones = self.cuts[name], self.table["bones"].get(name)
            said = "– | –" if bones is None else f"{bones['matched'][0]} | {bones['matched'][1]}" if bones["matched"][0] else "do not touch |"
            self.assertEqual(line, f"| {called} | {one['turned']:.0f}° | {one['matched'][0]} | {one['matched'][1]} | {said} |")

    def test_how_a_piece_tells_where_it_was(self) -> None:
        self.assertIn("here {} by {} by {:.3f} mm,".format(*self.table["voxel"]), self.page)
        moved = [one["moved"] for one in self.cuts.values()]
        self.assertIn(f"moved the pieces by {min(moved):.2f} to {max(moved):.2f} mm from where the faces had put them.", self.page)
        carried = self.table["carried"]
        self.assertEqual(len(carried["alone"]), 1)
        self.assertIn(f"Of {carried['read']} lumps of bone that are large enough to ask, all but one lie on the grid of the skin round them, turned by {carried['turned']:.2f}° at most.", self.page)
        self.assertGreater(carried["agree"], 0.999)

    def test_the_bones_which_were_only_asked(self) -> None:
        behind = [name for name, one in self.touching.items() if one["matched"][0] < one["matched"][1]]
        ahead, all_ = len(self.touching) - len(behind), len(self.touching)
        self.assertIn(f"Bones touch at {all_} cuts. At {WORDS[ahead]} of them they have the most corners in common where the skin has. At the other {WORDS[len(behind)]} another place has more, and there more of the one bone is inside the other as well.", self.page)
        for name in behind:
            self.assertLess(self.table["bones"][name]["sunk"][0], self.table["bones"][name]["sunk"][1], name)
        self.assertEqual({called for called, name in ROWS.items() if name in behind}, {"Neck, third piece", "Thigh on trunk", "Inner toe, end", "Middle toe, second piece"})
        self.assertIn("Orange is ahead at ten and behind at four: the third piece of the neck, the thigh, the end of the inner toe and the second piece of the middle toe.", self.page)
        self.assertIn("At the thigh so few corners are shared, {} and {}, that they say little.".format(*self.touching["RFemur on Torso"]["matched"]), self.page)
        # They touch where they are nearer than a hundredth of a millimetre, and nowhere else.
        for name, one in self.table["bones"].items():
            self.assertEqual(one["gap"][1] < 0.01, name in self.touching, name)

    def test_the_edges_by_themselves(self) -> None:
        alone = [one["alone"] for one in self.table["cuts"].values()]
        self.assertIn(f"they give the same turn to within {max(alone):.1f}°, and to within 1° at {WORDS[sum(one < 1.0 for one in alone)]} of the {len(alone)} cuts", self.page)

    def test_what_is_in_the_way(self) -> None:
        enter = self.table["enter"]
        self.assertEqual(enter["Torso and RTibiotarsus"][1], 0)
        toes = [one for name, one in enter.items() if "Torso" not in name]
        self.assertEqual(len(toes), 2)
        self.assertIn(f"the shank is partly inside the trunk, with {enter['Torso and RTibiotarsus'][0]} corners. Put back, none are. Two pairs of toes that crossed with {toes[0][0]} and {toes[1][0]} corners cross with {toes[0][1]} and {toes[1][1]}.", self.page)

    def test_the_one_skin(self) -> None:
        skin, mirror = self.table["skin"], self.table["mirror"]
        self.assertIn(f"on a finer grid of {skin['how'][0]:.0f} mm,", self.page)
        self.assertIn(f"hold {skin['pieces']:.0f} ml together, and the one skin holds {skin['whole']:.0f}.", self.page)
        out = {file: one for file, one in skin["out"].items() if file != "all"}
        most = sorted(out, key=lambda file: -out[file])[:3]
        self.assertEqual(set(most), {"Manus", "Humerus", "Pes"})
        self.assertIn(f"{100 * skin['out']['all']:.1f}% of their corners are outside. The hand, the upper arm and the toes have the most, at {100 * out[most[2]]:.1f}% to {100 * out[most[0]]:.1f}%.", self.page)
        self.assertIn(f"the two lean {mirror['leans']:.0f}° to each other. The mirrored thigh lies {mirror['hips']['cut'][0]:.1f} mm from the face the authors cut on the left of the trunk. The upper arm lies {mirror['shoulders']['cut'][0]:.1f} mm from its own.", self.page)
        self.assertIn(f"by a gap of {skin['how'][2]} mm where they only lean on each other.", self.page)
        self.assertTrue(skin["parted"] and all("RHD" in one.split(" ")[0] and "RHD" in one.split(" ")[1] for one in skin["parted"]))

    def test_what_it_does_not_show(self) -> None:
        ((file, skin, _, turned),) = self.table["carried"]["alone"]
        self.assertEqual((file, skin), ("Pes", tool.FOOT))
        self.assertIn(f"It was moved by itself, by some {turned:.0f}°, and where it lay was looked for and not found.", self.page)
        closest = min(self.cuts, key=lambda name: self.cuts[name]["matched"][0] / self.cuts[name]["matched"][1])
        self.assertEqual(closest, ROWS["Neck on trunk"])
        self.assertIn("is the closest call**, with {} corners against {}.".format(*self.cuts[closest]["matched"]), self.page)
        self.assertNotIn("Neck2", {name for inside in (one.split(" on ") for one in self.table["bones"]) for name in inside})

    def test_the_toes(self) -> None:
        every = self.table["toes"]["all"]
        self.assertIn(f"From {every['starts']} starts the toes were found in the same places {every['found']} times, {every['off']:.2f} mm off, and the best other answer is {every['next']:.2f} mm off.", self.page)
        self.assertGreater(min(every[name] for name in tool.TOES), every["off"])

    def test_the_pictures_words(self) -> None:
        found = re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)
        self.assertEqual([name for _, name in found], ["mend.webp", "match.webp"])
        for words, name in found:
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        ahead = {name: one["matched"][0] - one["matched"][1] for name, one in self.cuts.items()}
        self.assertEqual(max(ahead, key=lambda name: ahead[name]), ROWS["Thigh on trunk"])
        self.assertIn("by most at the thigh with {} against {}. The closest for its size is where the neck meets the trunk, with {} against {}.".format(*self.cuts["RFemur on Torso"]["matched"], *self.cuts["Neck4 on Torso"]["matched"]), found[1][0])

    def test_the_front_pages(self) -> None:
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v42/README.md" in one)
            self.assertIn(f"the skin over them is one closed surface of {self.table['skin']['whole']:.0f} ml.", line)
            self.assertIn(f"is put {self.table['blind']:.3f} mm from where they published it", line)
        self.assertIn(f"agree at ten of the {len(self.touching)} cuts where they touch.", line)
        self.assertIn("v42/README.md", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in ("test_bones_mend.py", "test_bones_mend_saved.py"))
        self.assertIn(f"have {sums} tests on made-up solids that were cut, turned and put back, and {pages} more hold", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|AFTER", self.page))

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        self.assertEqual(sorted(source), ["cuts", "scan"])
        for one in source.values():
            self.assertIn(f"https://doi.org/{one['doi']}", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, tool.SOURCES))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", *(name for name in self.table if name not in ("about", "version", "source", "voxel")), "supposed"]))
        self.assertEqual(self.table["voxel"], list(tool.VOXEL))
        self.assertEqual(sorted(self.table["cuts"]), sorted(f"{one} on {other}" for one, other in tool.CUTS))
        self.assertIn("No specialist has reviewed this.", self.page)


if __name__ == "__main__":
    unittest.main()
