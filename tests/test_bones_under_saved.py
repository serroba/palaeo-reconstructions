"""The saved table of feet set under the weight against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v30"
GAITS = ("walk", "run")
OWN, BACK = "own", "pressed farther back"
ADULTS = ("MOR 555", "Carnegie", "Stan", "Sue")


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def whole(value: float, unit: str) -> str:
    return f"{value:.0f}{unit}".replace("-", "−")


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v30/under.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def bird(self, part: str, key: str) -> list[float]:
        return [self.table["bird"][gait][part][key] for gait in GAITS]

    @property
    def walks(self) -> dict[str, Any]:
        return dict(self.table["tyrannosaurus"]["walks"])

    def builds(self, *which: str) -> list[dict[str, Any]]:
        return [self.walks[f"{who} {one}"] for who in ADULTS for one in which]

    def test_it_stands_on_the_last_studys_bird_and_the_walk_in_use(self) -> None:
        few, fell = read("v29/few.json"), read("v24/fall.json")
        self.assertEqual(self.table["source"]["walk"], {"table": fell["version"], "walk": "strides", "poses_sha256": fell["source"]["poses_sha256"]})
        for gait in GAITS:
            legs, numbers = few["legs"][f"tinamou.{gait}.down"], few["numbers"][f"tinamou.{gait}"]
            row = self.table["bird"][gait]
            # Each leg by its own number, and both by the Tyrannosaurus's, are what the last study found.
            self.assertAlmostEqual(row["knee"]["own"], legs["told"]["knee"], delta=1e-4)
            self.assertAlmostEqual(row["knee"]["lent"], legs["supposed_ahead"]["knee"], delta=1e-4)
            self.assertAlmostEqual(row["set"]["recorded"], numbers["ahead"], delta=1e-3)
            self.assertAlmostEqual(row["set"]["lent"], few["numbers"]["tyrannosaurus"]["ahead"], delta=1e-4)
            self.assertEqual(sorted(row["set"]["legs"]), sorted(numbers["between"]["ahead"]))

    def test_the_result_on_the_bird_is_the_tables(self) -> None:
        recorded, weighed = self.bird("set", "recorded"), self.bird("set", "weighed")
        own, pair, by, lent = (self.bird("knee", way) for way in ("own", "pair", "weighed", "lent"))
        none = [read("v29/few.json")["legs"][f"tinamou.{gait}.down"]["none"]["knee"] for gait in GAITS]
        self.assertLessEqual(max(abs(one - other) for one, other in zip(recorded, weighed, strict=True)), 0.05)
        self.assertIn("to within 0.05 of a hip's height", self.page)
        self.assertIn(f"the foot comes out {weighed[0]:.2f} hip heights ahead of the hip when it walks, where it was {recorded[0]:.2f}, and {weighed[1]:.2f} when it runs, where it was {recorded[1]:.2f}", self.page)
        self.assertIn(f"The knee is then {by[0]:.2f} and {by[1]:.2f} of a thigh off, where our Tyrannosaurus's own number put it {lent[0]:.2f} and {lent[1]:.2f} off", self.page)
        self.assertIn(f"nearer than a pose by no rule**, {none[0]:.2f} walking and {none[1]:.2f} running by Bones V29", self.page)
        self.assertLess(by[0], none[0] - 0.05)
        self.assertLess(by[1], none[1])
        self.assertIn(f"with each foot set where it was filmed, {own[0]:.2f}. For the running one it is little better than chance, and so is the leg told where its feet were set, {own[1]:.2f}", self.page)
        self.assertLess(by[0] - own[0], 0.02)
        walk, run = (self.table["bird"][gait]["set"]["legs"] for gait in GAITS)
        self.assertLess(abs(walk[0] - walk[1]), 0.02)
        self.assertGreater(abs(run[0] - run[1]), 0.1)
        self.assertIn("The running one's two legs do not agree", self.page)
        self.assertIn("With the stride put right the two feet are set alike", self.page)
        for name, knees in {"Each leg set as it was filmed": own, "Both set by the middle of the two": pair, "Both set by the weight": by, "Both as our Tyrannosaurus sets its own": lent, "A pose by no rule, from Bones V29": none}.items():
            self.assertIn(row(name, *(f"{knee:.2f}" for knee in knees)), self.page)
        self.assertIn(f"The knee is {lent[0] - by[0]:.2f} nearer than with it", self.page)

    def test_where_the_bird_pressed_is_the_tables(self) -> None:
        said = {"Weight ahead of the hip, as filmed": "weight", "Feet pressed ahead of the base of the toes": "press", "Feet pressed ahead of the weight": "press_ahead_of_weight", "Counted by how hard it pressed": "feet"}
        for name, key in said.items():
            self.assertIn(row(name, *(f"{one:.2f}" for one in self.bird("filmed", key))), self.page)
        self.assertIn(row("As a share of the toes' length", *(f"{100 * one:.0f}%" for one in self.bird("filmed", "press_of_toes"))), self.page)
        self.assertIn(row("Base of the toes ahead of the hip, halfway through its time down", *(f"{one:.2f}" for one in self.bird("set", "recorded"))), self.page)
        self.assertIn(row("Each leg, right and left", *("{:.2f} and {:.2f}".format(*self.table["bird"][gait]["set"]["legs"]) for gait in GAITS)), self.page)
        self.assertIn(row("Worked out from the weight", *(f"{one:.2f}" for one in self.bird("set", "weighed"))), self.page)
        walk, run = (abs(self.table["bird"][gait]["filmed"]["feet"] - self.table["bird"][gait]["set"]["recorded"]) for gait in GAITS)
        self.assertIn(f"so the two differ by {run:.2f}", self.page)
        # Where the foot would go were the press at the base of the longest toe, or at its tip.
        ends = [(by, by - 2 * press) for by, press in zip(self.bird("set", "weight"), self.bird("set", "press"), strict=True)]
        self.assertIn(f"would go from about {ends[0][0]:.2f} to {ends[0][1]:.2f} hip heights ahead of the hip, and the running one's from {ends[1][0]:.2f} to {ends[1][1]:.2f}", self.page)
        self.assertLess(walk, 0.01)
        # What the feet, the press and the weight are ahead of each other adds up.
        for gait in GAITS:
            one = self.table["bird"][gait]["filmed"]
            self.assertAlmostEqual(one["feet"] + one["press"] - one["weight"], one["press_ahead_of_weight"], delta=1e-3)
            by = self.table["bird"][gait]["set"]
            self.assertAlmostEqual(by["weighed"] + by["press"], by["weight"], delta=2e-4)
            self.assertLess(abs(by["weight"] - one["weight"]), 0.01)
        self.assertIn(f"{self.bird('set', 'weight')[0]:.2f} and {self.bird('set', 'weight')[1]:.2f} hip heights ahead of the hip, is what it was as filmed to within 0.01", self.page)

    def test_how_near_it_came_is_what_was_said_of_what_was_expected(self) -> None:
        filmed = [abs(self.table["bird"][gait]["filmed"]["weight"] - self.table["bird"][gait]["filmed"]["press"] - self.table["bird"][gait]["set"]["recorded"]) for gait in GAITS]
        self.assertIn(f"Walking yes, {filmed[0]:.2f}. **No** running, {filmed[1]:.2f}", self.page)
        self.assertTrue(filmed[0] < 0.03 and filmed[1] > 0.06)
        alone = [abs(one - other) for one, other in zip(self.bird("set", "recorded"), self.bird("set", "weighed"), strict=True)]
        self.assertIn(f"Yes: {alone[0]:.2f} and {alone[1]:.2f} |", self.page)
        self.assertTrue(alone[0] < 0.06 and alone[1] < 0.08)
        knee = self.bird("knee", "weighed")
        self.assertIn(f"**Nearer** walking, {knee[0]:.2f}. Yes running, {knee[1]:.2f} |", self.page)
        self.assertTrue(knee[0] < 0.24 and 0.36 <= knee[1] <= 0.42)

    def test_every_weight_in_the_page_is_the_tables(self) -> None:
        said = {"As now": OWN, "As now, pressing farther back": BACK, **{f"{who}, {which}": f"{who} {which}" for who in ADULTS for which in ("heaviest", "lightest")}}
        for name, key in said.items():
            one = self.walks[key]
            lower, knee = one["lower"], one.get("knee_m", 0.0)
            cells = (f"{one['weight']:.2f} m", whole(100 * one["set"], " cm"), whole(one["thigh_ahead_deg"], "°"), whole(one["bent_deg"], "°"), whole(100 * lower, " cm") if lower else 0, whole(100 * knee, " cm") if knee else 0)
            self.assertIn(row(name, *cells), self.page)
        self.assertEqual(set(self.walks), {OWN, BACK, *(f"{who} {which}" for who in ADULTS for which in ("most ahead", "lightest", "heaviest", "most behind"))})
        self.assertIn(f"All {len(self.walks)} are in the table", self.page)

    def test_the_weights_are_the_others_brought_to_this_leg(self) -> None:
        given = self.table["published"]
        size = 0.881 / 28.8
        self.assertEqual(given["MOR 555"]["most ahead"], [0.881, 28.8])
        self.assertAlmostEqual(self.table["tyrannosaurus"]["leg_length"], 100 * size, delta=1e-3)
        for who in ADULTS:
            # Their places in metres and in hundredths of the leg go together, but for one slip or rounding of theirs.
            for which, (_, hundredths) in given[who].items():
                self.assertAlmostEqual(self.walks[f"{who} {which}"]["at"], hundredths * size, delta=1e-3)
                self.assertEqual(self.walks[f"{who} {which}"]["back"], 0.0)
        low, high = self.table["tyrannosaurus"]["likeliest"]
        self.assertAlmostEqual(high / low, 1.5, places=3)
        self.assertIn(f"which on these bones is {low:.2f} to {high:.2f} m", self.page)
        rests = self.table["tyrannosaurus"]["rests"]
        self.assertTrue(0.0 < low - rests < 0.03)
        self.assertIn(f"Ours is at {rests:.2f} m, just behind that", self.page)
        self.assertIn(f"A place {100 * (low - rests):.0f} cm behind their likeliest", self.page)
        self.assertIn(f"**No**, {100 * (self.walks['MOR 555 heaviest']['at'] - rests):.0f} cm behind the heaviest", self.page)
        ends = [one["at"] for one in self.builds("lightest", "heaviest")]
        self.assertIn(f"to some {10 * round(10 * (high - low))} cm by the likeliest and {10 * round(10 * (max(ends) - min(ends)))} by the builds", self.page)
        self.assertIn(f"The weight then lies {min(ends):.2f} to {max(ends):.2f} m ahead of the hip", self.page)

    def test_how_far_the_weights_move_the_knee_is_the_tables(self) -> None:
        builds = {name: one["knee_m"] for name, one in self.walks.items() if name.endswith(("lightest", "heaviest"))}
        self.assertEqual(max(builds, key=lambda name: builds[name]), "Sue lightest")
        self.assertIn(f"move the standing knee by {100 * min(builds.values()):.0f} to {100 * max(builds.values()):.0f} cm, and all but Sue's lightest by {100 * sorted(builds.values())[-2]:.0f} cm or less", self.page)
        ends = self.builds("most ahead", "most behind")
        knees, lower = [100 * one["knee_m"] for one in ends], [100 * one["lower"] for one in ends]
        self.assertIn(f"The knee then goes {min(knees):.0f} to {max(knees):.0f} cm, and the hips have to be {min(lower):.0f} to {max(lower):.0f} cm lower", self.page)
        for which in ("most ahead", "most behind"):
            self.assertEqual(round(100 * self.walks[f"MOR 555 {which}"]["knee_m"]), 27)
        self.assertEqual({one["lower"] for one in self.builds("lightest", "heaviest")}, {0.0, 0.2})
        self.assertIn("Sue, the hips have to be held 20 cm lower", self.page)
        self.assertIn(f"Up to {max(one['weight'] for one in self.walks.values() if one['lower'] == 0.0):.2f} m the knee bends as now", self.page)
        # The rule's own miss, by the two that walk.
        told = [100 * self.table["tyrannosaurus"]["thigh"] * read("v29/few.json")["legs"][f"{kind}.down"]["told"]["knee"] for kind in ("tinamou.walk", "alligator")]
        self.assertIn(f"The leg rule itself may be off by {told[0]:.0f} to {told[1]:.0f} cm", self.page)
        # What ten centimetres of weight do, from the walks whose hips are as high as now.
        slopes = [one["knee_m"] / (one["weight"] - self.walks[OWN]["weight"]) for name, one in self.walks.items() if one["lower"] == 0.0 and one.get("knee_m", 0.0) > 0.05]
        self.assertEqual(len(slopes), 5)
        self.assertEqual({round(10 * slope) for slope in slopes}, {6})
        self.assertIn(row("10 cm of weight moves the standing knee by 3 to 7 cm", "Yes, 6 cm"), self.page)
        self.assertTrue(all(one["thigh_ahead_deg"] > self.walks[OWN]["thigh_ahead_deg"] for name, one in self.walks.items() if name.endswith("lightest")))

    def test_where_it_presses_is_the_tables(self) -> None:
        got, own, birds = self.table["tyrannosaurus"]["presses"], self.walks[OWN], self.walks[BACK]
        self.assertAlmostEqual(got["press"] / got["toes"], got["press_of_toes"], delta=1e-3)
        self.assertIn(f"our walk the foot presses {100 * got['press_of_toes']:.0f}% of the way along its toes from their base", self.page)
        for share in self.bird("filmed", "press_of_toes"):
            self.assertIn(f"In the birds' file it is {100 * share:.0f}%", self.page)
        self.assertAlmostEqual(birds["back"], got["press"] - 0.41 * got["toes"], delta=1e-3)
        self.assertEqual(birds["at"], own["at"])
        self.assertIn(f"its foot would stand {100 * birds['set']:.0f} cm ahead of the hip and not {-100 * own['set']:.0f} cm behind it", self.page)
        self.assertIn(f"The thigh would lean {birds['thigh_ahead_deg']:.0f}° forward and not {own['thigh_ahead_deg']:.0f}°, the knee would be {100 * birds['knee_m']:.0f} cm from where it is, and the hips would have to be {100 * birds['lower']:.0f} cm lower", self.page)

    def test_the_control_is_the_saved_walk(self) -> None:
        middle, most = self.table["tyrannosaurus"]["off_saved_m"]
        self.assertIn(f"within {100 * middle:.1f} cm of the saved walk in the middle frame, and {100 * most:.0f} cm at the most", self.page)
        self.assertLess(middle, 0.01)

    def test_the_other_pages_say_the_same(self) -> None:
        weighed, recorded = self.bird("set", "weighed"), self.bird("set", "recorded")
        by, lent = self.bird("knee", "weighed"), self.bird("knee", "lent")
        press, own, back = 100 * self.table["tyrannosaurus"]["presses"]["press_of_toes"], self.walks[OWN], self.walks[BACK]
        roadmap, readme = ((ROOT / path).read_text(encoding="utf-8") for path in ("ROADMAP.md", "README.md"))
        self.assertIn(f"the foot comes out {weighed[0]:.2f} hip heights ahead of the hip walking, where it was {recorded[0]:.2f}, and {weighed[1]:.2f} running, where it was {recorded[1]:.2f}", roadmap)
        self.assertIn(f"The knee is then {by[0]:.2f} and {by[1]:.2f} of a thigh off, where our Tyrannosaurus's own number put it {lent[0]:.2f} and {lent[1]:.2f} off", roadmap)
        self.assertIn(f"Our Tyrannosaurus's press at {press:.0f}%, by the points of contact in the leg's file. At 41%, as in the birds' file, its foot would stand {100 * back['set']:.0f} cm ahead of the hip and not {-100 * own['set']:.0f} cm behind it", roadmap)
        for text in (roadmap, readme):
            self.assertIn("docs/bones/v30/README.md", text)
            self.assertIn("move the standing knee by 1 to 23 cm", text)
        for path in ("CREDITS.md", "REUSE.toml"):
            self.assertIn("docs/bones/v30/", (ROOT / path).read_text(encoding="utf-8"), path)
        for older in ("v23", "v24", "v29"):
            self.assertIn("(../v30/README.md)", (BONES / older / "README.md").read_text(encoding="utf-8"), older)

    def test_every_picture_and_link_is_there(self) -> None:
        self.assertEqual({path.name for path in FOLDER.glob("*.webp")}, {"legs.webp", "birds.webp", "weights.webp"})
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)

    def test_nothing_in_the_table_is_missing_or_past_all_measure(self) -> None:
        def looked(one: Any) -> None:
            for more in one.values() if isinstance(one, dict) else one if isinstance(one, list) else ():
                looked(more)
            if isinstance(one, float):
                self.assertTrue(math.isfinite(one))

        looked(self.table)
        self.assertTrue(all(one["lower"] is not None for one in self.walks.values()))
        self.assertIn("Every one of these weights can be walked with", self.page)


if __name__ == "__main__":
    unittest.main()
