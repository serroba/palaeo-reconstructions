"""What Bones V45's page, the pages it corrects, the README and the roadmap say, held to the saved tables."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_wave as tool

FOLDER = ROOT / "docs" / "bones" / "v45"
WORDS = {8: "eight"}


def flat(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def saved(study: str, name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(flat(ROOT / "docs" / "bones" / study / name))
    return out


class Saved(unittest.TestCase):
    page: str
    table: dict[str, Any]
    hips: dict[str, Any]
    walk: dict[str, Any]
    tail: dict[str, Any]
    skin: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = saved("v45", "wave.json")
        cls.page = flat(FOLDER / "README.md")
        cls.hips, cls.walk, cls.tail, cls.skin = (cls.table[name] for name in ("hips", "walk", "tail", "skin"))

    def nearer(self) -> int:
        return sum(one["nearer"] for one in self.hips["animals"].values())

    def test_the_result(self) -> None:
        steps, (size, peak) = self.hips["steps"][0], self.hips["wave"]
        self.assertIn(f"In {steps} recorded steps of {WORDS[len(self.hips['animals'])]} living alligators the hips swing {size:.1f}° each way, and point furthest right just after the left back foot comes down.", self.page)
        # The left foot comes down half a stride after the right one.
        self.assertTrue(0.5 < peak < 0.55)
        self.assertEqual(sum(one["steps"] for one in self.hips["animals"].values()), steps)
        self.assertIn(f"Told only by the other animals, {self.nearer()} of the {steps} steps are nearer that swing than none.", self.page)
        slide = self.walk["slide"]
        self.assertIn(f"the shoulder blade has to slide {slide['middle']:.0f} mm on the ribs where it slid {slide['straight']:.0f} mm.", self.page)
        self.assertIn(f"The scanned animal's head pointed {self.table['neck']['head']:.1f}° to its right", self.page)
        self.assertIn("**Only the hips are recorded.**", self.page)

    def test_the_living_animals(self) -> None:
        hips, waves = self.hips, [one["wave"][0] for one in self.hips["animals"].values()]
        self.assertIn(f"Of {hips['steps'][1]} steps, {hips['steps'][0]} have a timed stride and are seen for at least half of it. The other three were left out.", self.page)
        self.assertEqual(hips["steps"][1] - hips["steps"][0], 3)
        self.assertIn(f"tells a step to within {hips['left']:.1f}° by the middle one of them. The animals' own waves are {min(waves):.1f}° to {max(waves):.1f}° each way.", self.page)
        self.assertIn(f"as far one way as the other, to within {hips['opposite']['off']:.2f}°.", self.page)
        self.assertIn(f"on the hips and the loins, give {hips['markers'][0]:.1f}° at the same moment of the stride.", self.page)
        self.assertAlmostEqual(hips["markers"][1], hips["wave"][1], delta=0.005)

    def test_the_weights(self) -> None:
        weights = {name: float(kg) for name, kg in saved("v36", "fore.json")["weights"].items()}
        weights = {name: kg for name, kg in weights.items() if name in self.hips["animals"]}
        self.assertEqual(len(weights), len(self.hips["animals"]))
        *rest, large = sorted(weights, key=lambda name: weights[name])
        self.assertIn(f"of American alligators of {weights[rest[0]]:.1f} to {weights[large]:.0f} kg", self.page)
        one = self.hips["animals"][large]
        self.assertEqual(one["steps"], 1)
        self.assertIn(f"Seven of the eight weigh {weights[rest[-1]]:.1f} kg or less. The eighth weighs {weights[large]:.0f} kg and gives one step. Its hips swing {one['wave'][0]:.1f}° each way, nearly twice as far", self.page)
        self.assertTrue(1.8 < one["wave"][0] / self.hips["wave"][0] < 2.0)

    def test_how_the_rest_follows(self) -> None:
        shoulders, bend = self.table["shoulders"], self.table["bend"]
        self.assertIn(f"swing the other way from the hips, by {shoulders['by'][1]:.1f}° each way.", self.page)
        self.assertIn(f"makes it {shoulders['by'][0]:.0f}° to {shoulders['by'][2]:.0f}°. Asked of the scan alone, {shoulders['on line']:.1f}° would keep", self.page)
        most, many = bend["joint"], bend["joints"]
        self.assertIn(f"bends as much at each of its {many} joints from the hips to the shoulders, by at most {most:.1f}° to one side.", self.page)
        part, give = (100 * self.table["source"]["xray"][name] for name in ("backbone", "give"))
        self.assertIn(f"by {part:.1f}% of the body's way over a planted hand", self.page)
        self.assertIn(f"Its spread there, {give:.1f}%, makes it", self.page)
        used = self.tail["used"]
        self.assertIn(f"bends evenly along its twelve lengths, by at most {used['joint']:.1f}° at each joint", self.page)
        self.assertIn(f"Its middle sways {used['most']:.0f} mm each way.", self.page)
        self.assertLess(used["tip"], 0.01)
        self.assertLess(self.walk["firm"], 1e-9)

    def test_what_agrees(self) -> None:
        bend, thigh, slide, longest = self.table["bend"], self.walk["thigh"], self.walk["slide"], self.walk["longest"]
        self.assertEqual(bend["published"], [20.0, 30.0])
        self.assertIn(f"Here the trunk bends by {bend['middle']:.0f}° from end to end and by {bend['halves']:.0f}° between the middles of its two halves.", self.page)
        self.assertIn(f"The most used here is {bend['joint']:.1f}°.", self.page)
        allowed = self.table["source"]["joints"]["degrees"]
        self.assertIn(f"let a joint bend {min(allowed):.0f}° to {max(allowed):.0f}° to one side.", self.page)
        self.assertIn("give 20° to 30° for walking crocodilians, left and right together", self.page)
        self.assertIn(f"{slide['middle']:.0f} mm, where it slid {slide['straight']:.0f} mm, and {slide['most']:.0f} to {slide['least']:.0f} mm with the most and the least", self.page)
        self.assertIn(f"It swings {thigh['bent']:.0f}° in the hips while its foot is down, where it swung {thigh['straight']:.0f}°. The recorded animals' does {thigh['recorded'][1]:.0f}° by the middle one.", self.page)
        self.assertIn(f"The most used of the front leg is {100 * longest['bent']['front']:.0f}% of its length and of the back leg {100 * longest['bent']['back']:.0f}%, as before.", self.page)
        self.assertEqual([round(100 * longest["straight"][name]) for name in ("front", "back")], [round(100 * longest["bent"][name]) for name in ("front", "back")])

    def test_the_skin(self) -> None:
        now, before = self.skin["bent"], self.skin["straight"]
        self.assertIn(f"At most {100 * max(now['out']):.2f}% of the corners of all the bones come out of it in the walk, where {100 * max(before['out']):.2f}% did. The body keeps {100 * now['room'][0]:.0f}% to {100 * now['room'][1]:.0f}% of its volume and every joint at least 80% of its thickness.", self.page)
        self.assertGreaterEqual(min(one[0] for one in now["girth"].values()), 0.8)
        worst, share = max(now["worst"].items(), key=lambda one: one[1])
        self.assertEqual(worst, "tail.12")
        self.assertIn(f"In the last length of the tail up to {100 * share:.1f}% of the bones' corners are outside the skin.", self.page)
        # The straight walk is the one Bones V44 saved.
        self.assertAlmostEqual(max(before["out"]), max(saved("v44", "tail.json")["walk"]["out"]), delta=1e-4)

    def test_the_other_tails(self) -> None:
        limp, stiff = self.tail["limp"], self.tail["stiff"]
        self.assertIn(f"It needs a kink of {limp['joint']:.1f}° at its root and hardly sways, {limp['most']:.0f} mm each way.", self.page)
        self.assertIn(f"Its tip would swing {stiff['tip']:.0f} mm each way, wider than the back feet are apart.", self.page)
        self.assertGreater(2.0 * stiff["tip"], self.tail["apart"])

    def test_the_neck(self) -> None:
        neck = self.table["neck"]
        self.assertIn(f"in a plane that points {neck['head']:.1f}° to the right and is tipped {neck['tipped']:.1f}° down on that side.", self.page)
        self.assertIn(f"the back behind them is straight to within {neck['back']:.1f}°. Each joint of the neck was turned back, by {neck['joint']:.1f}° at most, and the skull by {neck['skull']:.1f}° on the first vertebra.", self.page)

    def test_what_it_does_not_show(self) -> None:
        whole, about = self.hips["whole"], self.hips["about"]
        self.assertGreater(whole["by the others"], whole["by none"])
        self.assertAlmostEqual(whole["from"], -1.0 / 7.0, delta=0.005)
        self.assertIn(f"In its last seventh before the foot comes down, the other animals' wave is no nearer to it than no turn is: {whole['by the others']:.1f}° off, and {whole['by none']:.1f}°.", self.page)
        self.assertIn(f"In the middle recorded step they point {about[0]:.1f}° off the way it goes, and in one in ten by more than {about[1]:.1f}°.", self.page)
        self.assertIn("It is still held level.", self.page)
        self.assertIn("No specialist has reviewed this.", self.page)

    def test_the_pages_it_corrects(self) -> None:
        slide, head = self.walk["slide"], f"{self.table['neck']['head']:.1f}°"
        for study, said in {
            "v37": f"The feet stay where this study put them, and the shoulder blade slides {slide['middle']:.0f} mm where it slid {slide['straight']:.0f}.",
            "v39": f"the head points {head} to the animal's right all through this walk.",
            "v44": f"the head points {head} to the right all through the walk here.",
        }.items():
            line = next(one for one in flat(ROOT / "docs" / "bones" / study / "README.md").splitlines() if "v45/README.md" in one)
            self.assertIn("*Note, 1 January 2027: ", line)
            self.assertIn(said, line)
        self.assertIn("[Bones V45](../bones/v45/README.md) lays its neck straight", flat(ROOT / "docs" / "handoffs" / "alligator-v7.md"))

    def test_the_pictures_words(self) -> None:
        found = {name: words for words, name in re.findall(r"!\[([^\]]+)\]\((\w+\.webp)\)", self.page)}
        self.assertEqual(list(found), ["wave.webp", "proof.webp"])
        for name, words in found.items():
            self.assertGreater(len(words), 150)
            self.assertTrue((FOLDER / name).is_file())
        size, animals, whole = self.hips["wave"][0], self.hips["animals"].values(), self.hips["whole"]
        self.assertIn(f"which way the hips point in {self.hips['steps'][0]} recorded steps", found["proof.webp"])
        self.assertIn(f"They begin about {size:.0f} degrees to the left", found["proof.webp"])
        by, none = ([one[name] for one in animals] for name in ("by the others", "by none"))
        self.assertIn(f"{min(by):.0f} to {max(by):.0f} degrees with their wave and {min(none):.0f} to {max(none):.0f} with no turn at all.", found["proof.webp"])
        self.assertIn(f"it is the other way about, {whole['by the others']:.1f} and {whole['by none']:.1f} degrees.", found["proof.webp"])

    def test_the_front_pages(self) -> None:
        slide, size = self.walk["slide"], self.hips["wave"][0]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in flat(ROOT / name).splitlines() if "docs/bones/v45/README.md" in one)
            self.assertIn(f"n {self.hips['steps'][0]} recorded steps of eight living alligators the hips swing {size:.1f}° each way", line)
            self.assertIn(f"{slide['middle']:.0f} mm ", line)
            self.assertIn(f"and not {slide['straight']:.0f}", line)
            self.assertIn(f"{self.table['neck']['head']:.1f}° to the right in every version", line)
            self.assertIn("Only the hips are recorded", line)
        self.assertIn(f"{self.nearer()} of the steps are nearer that than no swing.", line)
        self.assertIn(f"trunk bends by {self.table['bend']['middle']:.0f}° from one side to the other and its tail curves the other way, by {self.tail['used']['joint']:.1f}° at a joint at most.", line)
        self.assertIn(f"at most {100 * max(self.skin['bent']['out']):.2f}% of the bones' corners come out of the skin, where {100 * max(self.skin['straight']['out']):.2f}% did.", line)

    def test_the_counts_it_gives(self) -> None:
        sums, pages = (sum(len(re.findall(r"^    def test_", flat(ROOT / "tests" / name), re.MULTILINE)) for name in names) for names in (("test_bones_wave.py", "test_bones_wave_tool.py"), ("test_bones_wave_saved.py",)))
        self.assertIn(f"have {sums} tests, on waves and rows of joints worked out by hand and on a made-up animal, and {pages} more hold", self.page)
        self.assertIsNone(re.search(r"SUMS|PAGES|BREAKS|UNSEEN|NOTICED", self.page))

    def test_what_it_was_made_from(self) -> None:
        source = self.table["source"]
        for one in source.values():
            self.assertIn(one.get("record") or f"https://doi.org/{one['doi']}", self.page)
        self.assertEqual((self.table["version"], source), (tool.VERSION, tool.SOURCES))
        self.assertEqual(sorted(self.table["about"]), sorted(["units", "supposed", *(name for name in self.table if name not in ("about", "version", "source"))]))


if __name__ == "__main__":
    unittest.main()
