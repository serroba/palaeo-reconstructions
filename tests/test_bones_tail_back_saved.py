"""What Bones V44's page, the pages it corrects, the README and the roadmap say, held to the saved tables."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_tail_back as tool

FOLDER = ROOT / "docs" / "bones" / "v44"
# The page's name for each length, in its order.
ROWS = {"First": "Tail7", "Second": "Tail8", "Third": "Tail9", "Fourth": "Tail10", "Fifth": "Tail11", "Last": "Tail6"}
WORDS = {4: "four", 5: "five", 6: "six", 7: "seven", 9: "nine"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def saved(study: str, name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(flat(ROOT / "docs" / "bones" / study / name))
    return out


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    lengths: dict[str, Any]
    tried: dict[str, Any]
    walked: dict[str, Any]
    skins: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = saved("v44", "tail.json")
        cls.page = flat(FOLDER / "README.md")
        cls.lengths, cls.tried = cls.table["lengths"], cls.table["tried"]
        cls.walked = saved("v39", "coat.json")
        cls.skins = saved("v41", "lean.json")["skins"]

    def off(self) -> tuple[str, str]:
        every = [one["was"]["off"] for one in self.lengths.values()]
        return f"{min(every):.1f}", f"{max(every):.1f}"

    def test_the_result(self) -> None:
        least, most = self.off()
        self.assertIn(f"The authors cut the tail's bones into {WORDS[len(self.lengths)]} lengths, and for each there is one place where its corners fall on those of the length before it. Bones V39 had the lengths {least} to {most} mm from there, mostly too low.", self.page)
        self.assertIn(f"Now {100 * self.table['out']['back']:.2f}% of the corners of those bones are outside the skin, where {100 * self.table['out']['was']:.2f}% were, and the skin was not used to place them.", self.page)
        self.assertIn(f"This project has had the tail {self.table['file']['far']:.1f} mm from its place since", self.page)
        for name, one in self.lengths.items():
            self.assertGreater(one["shared"][0], max(one["shared"][1:]), name)
            self.assertGreater(one["stands"][0], one["stands"][1], name)
        self.assertIn(f"It has {WORDS[self.lengths['Tail6']['shared'][0]]} corners to go by, where the first has {self.lengths['Tail7']['shared'][0]}.", self.page)
        # Up is the second way of the scan, and most of the move.
        self.assertGreater(self.table["file"]["moved"][1], 0.95 * self.table["file"]["far"])
        for front, back in zip(self.table["high"]["was"]["high"], self.table["high"]["back"]["high"], strict=True):
            self.assertLess(front, back)

    def test_the_rows(self) -> None:
        self.assertEqual(list(ROWS.values()), list(self.lengths))
        lines = [line for line in self.page.splitlines() if line.startswith("| ") and line.split(" |")[0][2:] in ROWS]
        self.assertEqual([line.split(" |")[0][2:] for line in lines], list(ROWS))
        for line, (called, name) in zip(lines, ROWS.items(), strict=True):
            one = self.lengths[name]
            self.assertEqual(line, f"| {called} | {one['turned']:.1f}° | {one['shared'][0]} | {one['shared'][2]} | {one['was']['off']:.1f} mm |")
        self.assertIn(f"at the best other place within {self.table['chosen']['nearby']:.0f} mm.", self.page)

    def test_the_grid(self) -> None:
        on = [one["on"] for one in self.lengths.values()]
        self.assertIn(f"{100 * min(on):.0f}% to {100 * max(on):.0f}% of them here, once put back, and fewer than 0.01% as published.", self.page)
        self.assertLess(self.table["stood"]["straight"], 1e-4)
        stood = self.table["stood"]
        self.assertIn(f"All {stood['alligator']['files']} other files of the alligator's skin and bones, and all {stood['caiman']['files']} of the caiman's, still lie on their scan's grid as published.", self.page)
        for name in ("alligator", "caiman"):
            self.assertGreater(stood[name]["on"][0], 100.0 * stood["straight"], name)

    def test_the_tail_whose_place_is_known(self) -> None:
        back, lost = ([one for one in self.tried.values() if (one["off"] < 0.01) == found] for found in (True, False))
        self.assertEqual([one["off"] < 0.01 for one in self.tried.values()], [True] * len(back) + [False] * len(lost))
        turned = [one["turned"] for one in self.tried.values()]
        self.assertIn(f"Each of its {WORDS[len(self.tried)]} lengths was turned by {min(turned):.0f}° to {max(turned):.0f}° and moved at random, and put back by the same rule. The first {WORDS[len(back)]} came back to within 0.001 mm.", self.page)
        self.assertLessEqual(max(one["off"] for one in back), 0.001)
        self.assertEqual(len(lost), 2)
        self.assertIn(f"The caiman's last two lengths came back {lost[0]['off']:.0f} and {lost[1]['off']:.0f} mm off, with {WORDS[lost[0]['shared'][0]]} and {WORDS[lost[1]['shared'][0]]} corners shared.", self.page)
        last = self.lengths["Tail6"]
        self.assertIn(f"The alligator's last length has {WORDS[last['shared'][0]]}, and a place that stands out by {last['stands'][0]:.1f} where the next best has {last['stands'][1]:.1f}.", self.page)

    def test_the_turns_alone(self) -> None:
        self.assertNotIn("hinge", self.lengths["Tail7"])
        hinges = [one["hinge"] for one in self.lengths.values() if "hinge" in one]
        still = sum(one["slid"] < 1e-4 for one in hinges)
        self.assertIn(f"{WORDS[still].capitalize()} of the {WORDS[len(hinges)]} lengths behind the first had slid by less than 0.0001 mm where they were put, and the last by {hinges[-1]['slid']:.3f} mm.", self.page)
        self.assertIn(f"It was slid by {hinges[-1]['slid']:.3f} mm as well, which the others were not.", self.page)
        self.assertEqual({one["alike"][1] for one in hinges}, {174267})
        self.assertEqual({one["alike"][0] for one in hinges}, {1, 2})
        self.assertEqual(self.lengths["Tail6"]["hinge"]["alike"][0], 1)
        self.assertEqual(self.page.count("174,267"), 2)
        self.assertIn(f"It rests on its {self.lengths['Tail7']['shared'][0]} corners.", self.page)

    def test_another_crocodilian(self) -> None:
        high = {name: [f"{100 * one:.0f}%" for one in self.table["high"][name]["high"]] for name in ("was", "back", "caiman")}
        self.assertIn("In the caiman the bones lie {} of the way up in the front half of the tail and {} in the back half. Here it is now {} and {}. Bones V39 had {} and {}.".format(*high["caiman"], *high["back"], *high["was"]), self.page)
        ends = {name: self.table["high"][name]["ends"] for name in ("back", "caiman")}
        self.assertIn(f"In the last eighth of the tail the alligator's bones lie {100 * ends['back'][2]:.0f}% to {100 * ends['back'][3]:.0f}% of the way up and the caiman's {100 * ends['caiman'][2]:.0f}% to {100 * ends['caiman'][3]:.0f}%.", self.page)

    def test_the_walk(self) -> None:
        now, before = self.table["walk"], self.walked["ways"]["strung"]
        self.assertIn(f"at most {100 * max(now['out']):.2f}% of the corners of all the bones come out of the skin, where {100 * max(before['out']):.2f}% did, and {100 * now['still']:.2f}% do in the scan, where {100 * self.walked['scan']['out']:.2f}% did.", self.page)
        self.assertEqual({round(100 * one) for one in now["room"]}, {99})
        self.assertGreaterEqual(min(one[0] for one in now["girth"].values()), 0.8)
        self.assertIn("still keeps 99% of its volume and every joint at least 80% of its thickness.", self.page)

    def test_the_skin_on_a_caimans_bones(self) -> None:
        now, base = self.table["caiman"], self.skins["base"]
        self.assertIn(f"{now['tail']['off'][0]:.1f} mm off by the middle place, where it was {base['tail']['off'][0]:.1f}. The tail is still {100 * now['tail']['room'] - 100:.0f}% too full, where it was {100 * base['tail']['room'] - 100:.0f}%, and the whole animal still takes {100 * now['whole']['room']:.0f}% of the room.", self.page)
        self.assertAlmostEqual(now["whole"]["room"], base["all"]["room"], delta=0.005)
        told = next(one for one in self.skins.values() if abs(one["tail"]["room"] - 1.0) < 0.01 and abs(one["neck"]["room"] - 1.0) < 0.01)
        part, whole = now["set"]["tail"]["off"][0], now["set"]["whole"]["off"][0]
        self.assertIn(f"the skin lies {whole:.1f} mm off, where it was {told['all']['off'][0]:.1f}, and {part:.1f} mm at the tail, where it was {told['tail']['off'][0]:.1f}. So more than half of what V41", self.page)
        self.assertLess(part, 0.5 * told["tail"]["off"][0])

    def test_the_pages_it_corrects(self) -> None:
        least, most = self.off()
        now = self.table["caiman"]
        for study, said in {
            "bones/v39": f"They were {least} to {most} mm from where this study laid them, mostly higher.",
            "bones/v40": f"up to {most} mm from where this study has them. With them put back the skin lies {now['tail']['off'][0]:.1f} mm from the caiman's own at the tail and not {self.skins['base']['tail']['off'][0]:.1f}.",
            "bones/v41": f"the skin lies {now['set']['tail']['off'][0]:.1f} mm from the caiman's own at the tail and not 5.4.",
            "alligator": f"the tail begins {self.table['file']['far']:.1f} mm from there, {self.table['file']['moved'][1]:.1f} mm of it higher.",
        }.items():
            line = next(one for one in flat(ROOT / "docs" / study / "README.md").splitlines() if "v44/README.md" in one)
            self.assertIn("*Note, 1 January 2027: ", line)
            self.assertIn(said, line)
        self.assertIn(f"The tail had begun {self.table['file']['far']:.1f} mm from its place", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["tail.webp", "step.webp", "proof.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        out = {name: f"{100 * one:.{1 if name == 'published' else 2}f}%" for name, one in self.table["out"].items()}
        for said in ("{published} of their corners are outside.", "low in it: {was}.", "without a step: {back}."):
            self.assertIn(said.format(**out), found["tail.webp"])
        self.assertIn(f"the tail begins {self.table['file']['moved'][1]:.1f} mm higher", found["step.webp"])
        stands = [[one["stands"][n] for one in self.lengths.values()] for n in range(2)]
        self.assertIn(f"in blue, it is {min(stands[0]):.0f} to {max(stands[0]):.0f}, and the next best place, in grey, {min(stands[1]):.0f} to {max(stands[1]):.0f}.", found["proof.webp"])
        theirs = [one["stands"][0] for one in self.tried.values()]
        self.assertIn(f"in orange, it is {min(theirs[:7]):.0f} to {max(theirs[:7]):.0f} at the first seven, which came back 0.001 mm off, and {theirs[7]:.0f} and {theirs[8]:.0f} at the last two, which came back {self.tried['Tail8']['off']:.0f} and {self.tried['Tail9']['off']:.0f} mm off.", found["proof.webp"])
        ends = self.table["high"]["back"]["ends"]
        self.assertIn(f"the alligator's fall from {100 * ends[0]:.0f}% to {100 * ends[1]:.0f}% along with the caiman's", found["proof.webp"])

    def test_the_front_pages(self) -> None:
        least, most = self.off()
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v44/README.md" in one)
            self.assertIn(f"V39 had them {least} to {most} mm off", line)
            self.assertIn(f"{100 * self.table['out']['back']:.2f}% ", line)
            self.assertIn(f"{100 * self.table['out']['was']:.2f}% were", line)
        self.assertIn(f"begun {self.table['file']['far']:.1f} mm from its place", line)
        self.assertIn(f"{self.tried['Tail8']['off']:.0f} and {self.tried['Tail9']['off']:.0f} mm off for the last two", line)
        self.assertIn(f"the tail lies {self.table['caiman']['tail']['off'][0]:.1f} mm from the caiman's skin and not {self.skins['base']['tail']['off'][0]:.1f}.", line)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_lattice.py", "test_bones_tail_back.py"), ("test_bones_tail_back_saved.py",)))
        self.assertIn(f"have {sums} tests on made-up pieces whose corners were put on a made-up grid, and {pages} more hold", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|AFTER|LOW|TOP", self.page))

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        self.assertEqual(sorted(source), ["other", "scan"])
        for one in source.values():
            self.assertIn(f"https://doi.org/{one['doi']}", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, tool.SOURCES))
        chosen = self.table["chosen"]
        self.assertEqual((chosen["asked"], chosen["nearby"], tuple(chosen["thrown"]), chosen["halves"]), (tool.ASKED, tool.NEARBY, (tool.THROWN, tool.AWAY), tool.HALVES))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", "supposed", "joints", "hinge", "was", *(name for name in self.table if name not in ("about", "version", "source", "chosen"))]))
        self.assertIn("No specialist has reviewed this.", self.page)


if __name__ == "__main__":
    unittest.main()
