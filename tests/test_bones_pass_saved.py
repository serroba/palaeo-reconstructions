"""The saved table of one foot carried past the other against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from bones.table import differing

BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v28"
WAS, NOW, HIGH = WALKS = ("straight", "passes", "higher")


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


def cm(metres: float, places: int = 0) -> str:
    return f"{100 * metres:.{places}f} cm"


def outward(share: float) -> str:
    return "none" if not share else f"{100 * abs(share):.0f}% {'outward' if share > 0 else 'inward'}"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v28/pass.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def test_the_works_and_the_walk_are_the_last_studies_own(self) -> None:
        source = self.table["source"]
        for what in ("leg", "adult"):
            self.assertEqual(source[what], read("v27/room.json")["source"][what])
        self.assertEqual(source["bird"], read("v20/bird.json")["source"])
        self.assertEqual(source["tables"], {"stood": "bones-v3", "walked": "bones-v11", "joined": "bones-v10", "fell": "bones-v24", "room": "bones-v27"})
        was, theirs = self.table["walks"][WAS], read("v24/fall.json")["walks"]["strides"]
        for key in ("asked", "found", "quickest", "joints", "felt"):
            self.assertIsNone(differing(was[key], theirs[key], within=1e-4), key)
        # Bones V27 asked this walk with the same skin, and found the same feet in each other and the same knees out of the belly.
        mended = read("v27/room.json")
        self.assertEqual(self.table["skin"][WAS]["meets"]["set_out"], mended["through"]["now"])
        self.assertEqual(self.table["skin"][WAS]["sunk"], {case: mended["sunk"]["now"][case]["now"] for case in ("as_scanned", "set_out")})

    def test_the_feet_pass_and_nothing_else_is_given_up(self) -> None:
        now, was = self.table["walks"][NOW], self.table["walks"][WAS]
        self.assertEqual((now["asked"], now["found"]), (509, 509))
        self.assertLess(now["off_target_m"], 1e-6)
        self.assertEqual(self.table["skin"][NOW]["meets"]["set_out"], {"any": 0, "thighs": 0, "shanks": 0, "feet": 0})
        self.assertEqual(self.table["skin"][NOW]["sunk"]["set_out"]["sunk"], 0)
        for walk in WALKS:
            self.assertEqual(self.table["walks"][walk]["crossing"], {"legs": 0, "pelvis": 0})
            ends = {name for name, one in self.table["walks"][walk]["joints"].items() if one["at_an_end"]}
            self.assertEqual(ends, {name for name, one in was["joints"].items() if one["at_an_end"]})
        for bone, one in self.table["skin"][NOW]["bones"].items():
            self.assertLess(one["far_m"] - self.table["skin"][WAS]["bones"][bone]["far_m"], 1e-3)

    def test_the_choice_is_what_its_rule_says(self) -> None:
        rows, now = self.table["searched"]["rows"], self.table["walks"][WAS]["lift_m"]
        for one in rows:
            met = dict(map(tuple, one["meets"]))
            self.assertEqual({met[far] for far in met if far >= one["least_m"]}, {0})
            self.assertGreater(met[max(far for far in met if far < one["least_m"])], 0)
        best = min(rows, key=lambda one: math.hypot(one["lift_m"] - now, one["least_m"]))
        for name, one in ((NOW, best), (HIGH, max(rows, key=lambda one: one["lift_m"]))):
            walk = self.table["walks"][name]
            self.assertAlmostEqual(walk["lift_m"], one["lift_m"])
            self.assertAlmostEqual(walk["out_m"], one["least_m"] + self.table["searched"]["fine_m"])
        self.assertEqual((self.table["chosen"]["lift_m"], self.table["chosen"]["out_m"]), (self.table["walks"][NOW]["lift_m"], self.table["walks"][NOW]["out_m"]))

    def test_the_page_gives_how_living_animals_do_it(self) -> None:
        living, ours = self.table["living"], self.table["chosen"]["in_hip_heights"]
        told = {
            "Tinamou walking, right foot": living["tinamou.walk.right"][0],
            "Tinamou walking, left foot": living["tinamou.walk.left"][0],
            "Tinamou running, right foot": living["tinamou.run.right"][0],
            "Tinamou running, left foot": living["tinamou.run.left"][1],
            "Alligator walking, seen in part": living["alligator.walk.right"][0],
            "Our Tyrannosaurus now": ours[WAS],
            "Our Tyrannosaurus, up and around": ours[NOW],
            "Our Tyrannosaurus, mostly up": ours[HIGH],
        }
        for said, one in told.items():
            self.assertIn(row(said, f"{100 * one['lift']:.0f}%", outward(one["out"])), self.page)
            self.assertEqual(one.get("whole", True), "in part" not in said)
        cut = [one for swings in living.values() for one in swings if not one["whole"]]
        self.assertEqual((len(cut), sum(map(len, living.values()))), (3, 7))
        walking = [one for name, swings in living.items() if "walk" in name for one in swings]
        self.assertGreater(min(one["lift"] for one in walking), 2 * ours[NOW]["lift"])
        self.assertLess(max(one["out"] for one in walking), 0)

    def test_the_page_gives_how_far_out_is_enough(self) -> None:
        for one in self.table["searched"]["rows"]:
            self.assertEqual(one["meets"][0][0], 0.0)
            self.assertIn(row(cm(one["lift_m"]), cm(one["least_m"]), one["meets"][0][1]), self.page)
        self.assertIn(f"with {cm(self.table['searched']['fine_m'])} to spare", self.page)
        self.assertIn("Three of four: " + " and ".join(", ".join(f"{100 * one['least_m']:.0f}" for one in self.table["searched"]["rows"]).rsplit(", ", 1)) + " cm", self.page)

    def test_the_page_gives_what_it_costs(self) -> None:
        walks, worn = ([self.table[what][name] for name in WALKS] for what in ("walks", "skin"))
        sunk = [one["sunk"]["set_out"] for one in worn]
        for said, cells in (
            ("Lifted, and out", [f"{cm(one['lift_m'])}, {cm(one['out_m'])}" for one in walks]),
            ("Frames in which the feet's skins meet", [one["meets"]["set_out"]["feet"] for one in worn]),
            ("Frames with a knee, shank or foot in the belly", [one["sunk"] for one in sunk]),
            ("Deepest in the belly", [cm(one["deep_m"][1], 1) if one["sunk"] else "none" for one in sunk]),
            ("Frames in which bones cross", [one["crossing"]["legs"] + one["crossing"]["pelvis"] for one in walks]),
            ("The quickest any joint turns, degrees a second", [round(one["quickest"]["deg_a_second"]) for one in walks]),
            ("The farthest the hip swings a leg outward", [f"{max(one['joints'][f'hip_abduction{side}']['used'][1] for side in ('', '_L')):.1f}°" for one in walks]),
            ("The most a knee bends", [f"{max(one['joints'][f'knee_angle{side}']['used'][1] for side in ('', '_L')):.0f}°" for one in walks]),
            ("Frames in which the ground has to press outside the foot's bones", [one["felt"]["outside"] for one in walks]),
            ("How far outside, at the most", [cm(-one["felt"]["inside_m"][1], 1) for one in walks]),
        ):
            self.assertIn(row(said, *cells), self.page)
        was, now, high = walks
        self.assertIn(f"up to {cm(now['felt']['off_aside_m'][1], 1)} to one side of where the rule has it, where it was {cm(was['felt']['off_aside_m'][1], 1)}. In {now['felt']['outside']} frames", self.page)
        thigh = [one["bones"]["thigh.R"]["far_m"] for one in worn]
        self.assertEqual(thigh[:2], [0.0, 0.0])
        self.assertIn(f"the right thigh bone comes out by {cm(thigh[2], 1)}", self.page)
        self.assertLess(now["felt"]["off_aside_m"][0] - was["felt"]["off_aside_m"][0], 0.02)
        scanned = [one["meets"]["as_scanned"] for one in worn]
        self.assertIn(f"in {scanned[1]['feet']} frames where it was {scanned[0]['feet']}, the thighs in all {scanned[1]['thighs']} as before, and a knee is in the belly in {worn[1]['sunk']['as_scanned']['sunk']} where it was {worn[0]['sunk']['as_scanned']['sunk']}", self.page)
        self.assertIn(f"**No**: in {now['felt']['outside']} where it was {was['felt']['outside']}", self.page)
        self.assertIn(f"Yes, {now['quickest']['deg_a_second']:.0f} |", self.page)
        self.assertIn(f"**No**: {high['quickest']['deg_a_second']:.0f} |", self.page)

    def test_the_result_is_the_tables(self) -> None:
        now, was = self.table["walks"][NOW], self.table["walks"][WAS]
        self.assertIn(f"carried {cm(now['lift_m'])} up and {cm(now['out_m'])} out", self.page.splitlines()[0])
        self.assertIn(f"a foot is lifted {cm(was['lift_m'])} and goes straight ahead. Its skin goes through the skin of the standing foot in {self.table['skin'][WAS]['meets']['set_out']['feet']} of a stride's 157 frames", self.page)
        self.assertIn(f"Lifted {cm(now['lift_m'])} and carried {cm(now['out_m'])} out of its straight way", self.page)
        self.assertIn(f"a knee is in the belly in {self.table['skin'][HIGH]['sunk']['set_out']['sunk']} frames", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        now, high = self.table["walks"][NOW], self.table["walks"][HIGH]
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v28/README.md" in one)
            self.assertIn(f"ifted {cm(now['lift_m'])} and carried {cm(now['out_m'])} out", line)
            self.assertIn(f"in {self.table['skin'][WAS]['meets']['set_out']['feet']} of a stride's 157 frames", line)
            self.assertIn("no finding about", line)
            self.assertIn("The walk in use is unchanged", line)
        self.assertIn(f"in {now['felt']['outside']} frames where it was {self.table['walks'][WAS]['felt']['outside']}, by {cm(-now['felt']['inside_m'][1], 1)}", line)
        self.assertIn(f"Lifted {cm(high['lift_m'])} it needs only {cm(high['out_m'])} out, but a knee is in the belly in {self.table['skin'][HIGH]['sunk']['set_out']['sunk']} frames", line)
        self.assertIn(f"at {now['quickest']['deg_a_second']:.0f} degrees a second where it was {self.table['walks'][WAS]['quickest']['deg_a_second']:.0f}", line)
        living = {name: [one for one in swings if one["whole"] or "alligator" in name] for name, swings in self.table["living"].items()}
        walking, running = ([one for name, swings in living.items() if gait in name for one in swings] for gait in ("walk", "run"))
        lifts, ins, outs = sorted(one["lift"] for one in walking), sorted(-one["out"] for one in walking), sorted(one["out"] for one in running)
        self.assertIn(f"lift theirs by {100 * lifts[0]:.0f}% to {100 * lifts[-1]:.0f}% of the height of the hip and swing them {100 * ins[0]:.0f}% to {100 * ins[-1]:.0f}% inward, and a running tinamou swings its {100 * outs[0]:.0f}% to {100 * outs[-1]:.0f}% outward", line)
        ours = self.table["chosen"]["in_hip_heights"][NOW]
        self.assertIn(f"goes {100 * ours['lift']:.0f}% up and {100 * ours['out']:.0f}% out", line)
        self.assertIn("[Bones V28](../v28/README.md)", (BONES / "v27" / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v28/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v28/*.json", "docs/bones/v28/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("ways", "front"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
