"""The saved table of the Tyrannosaurus gone over to the walk that keeps going against the tables it stands on, and what the pages say of it."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BONES = ROOT / "docs" / "bones"
FOLDER = BONES / "v26"
WAS, NOW = WALKS = ("was", "now")
FELL = {WAS: "stands", NOW: "strides"}


def read(path: str) -> Any:
    return json.loads((BONES / path).read_text(encoding="utf-8"))


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(one) for one in cells) + " |"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = read("v26/go_over.json")
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")

    def sunk(self, case: str, what: str, k: int | None = None) -> list[Any]:
        rows = [self.table["sunk"][case][name] for name in (*WALKS, "straight")]
        return [one[what] if k is None else one[what][k] for one in rows]

    def test_the_walks_are_the_last_studies_own(self) -> None:
        fell, told = read("v24/fall.json"), read("v25/fall_skin.json")
        self.assertEqual({self.table["source"]["poses_sha256"], fell["source"]["poses_sha256"]}, {told["source"]["poses_sha256"]})
        self.assertEqual((self.table["source"]["adult"], self.table["source"]["leg"]), (told["source"]["adult"], told["source"]["leg"]))
        for name, one in FELL.items():
            self.assertEqual([self.table["walks"][name][what] for what in ("step_m", "steps_a_second")], [fell["walks"][one][what] for what in ("step_m", "steps_a_second")])
        self.assertEqual([self.table["walks"][name]["study"] for name in WALKS], ["bones-v21", "bones-v24"])

    def test_the_page_gives_what_changed(self) -> None:
        walks = [read("v24/fall.json")["walks"][one] for one in FELL.values()]
        for said, cells in (
            ("A step", [f"{one['step_m']:.2f} m" for one in walks]),
            ("Steps in a second", [f"{one['steps_a_second']:.2f}" for one in walks]),
            ("Speed", [f"{one['stride']['speed_m_s']:.2f} m/s" for one in walks]),
            ("The body's sway from side to side", [f"{100 * one['stride']['sway_m']:.0f} cm" for one in walks]),
            ("Frames of a stride's 157 in which the ground would have to press outside the feet", [one["felt"]["outside"] for one in walks]),
            ("Frames of 157 in which a leg bone passes through the pubis", [one["crossing"]["pelvis"] for one in walks]),
        ):
            self.assertIn(row(said, *cells), self.page)

    def test_the_page_gives_what_is_in_the_belly(self) -> None:
        for said, case in (("Hips as scanned", "as_scanned"), ("Each leg 12 cm out", "set_out")):
            frames = [f"{one} of 157" for one in self.sunk(case, "sunk")[:2]]
            self.assertEqual((self.sunk(case, "frames"), self.sunk(case, "sunk")[2]), ([157, 157, 1], 1))
            self.assertIn(row(f"{said}: frames", *frames, "yes", "0 of 73"), self.page)
            self.assertIn(row(f"{said}: deepest", *(f"{100 * one:.1f} cm" for one in self.sunk(case, "deep_m", 1)), "none"), self.page)
            self.assertIn(row(f"{said}: most skin inside", *(f"{one:.2f} m²" for one in self.sunk(case, "area_m2", 1)), "none"), self.page)
        self.assertEqual({(one["sunk"], one["deep_m"][1]) for one in self.table["sunk"]["artist"].values()}, {(0, 0.0)})
        self.assertEqual(self.table["sunk"]["artist"]["walk"]["frames"], 73)
        was, now = self.sunk("set_out", "deep_m", 1)[:2]
        self.assertIn("in {} of a stride's 157 frames on the old walk and in {} on the new one, but the deepest is {:.1f} cm where it was {:.1f}".format(*self.sunk("set_out", "sunk")[:2], 100 * now, 100 * was), self.page)
        self.assertTrue(self.page.splitlines()[0].endswith(f"now up to {100 * (now - was):.0f} cm deeper"))

    def test_the_page_says_where_it_is(self) -> None:
        behind, ahead = self.table["sunk"]["set_out"][NOW]["from_to_m"]
        self.assertIn(f"from {-behind:.1f} m behind the hips to {ahead:.1f} m ahead of them with the legs set out", self.page)
        self.assertEqual(self.sunk("set_out", "tail"), [0, 0, 0])
        was, now, straight = self.sunk("as_scanned", "tail")
        self.assertEqual((was, straight), (0, 0))
        self.assertIn(f"in {now} frames of the new walk and in none of the old", self.page)
        for case in ("as_scanned", "set_out"):
            self.assertEqual(self.sunk(case, "belly"), self.sunk(case, "sunk"))

    def test_the_page_says_why_it_is_there(self) -> None:
        bones, rig = (self.table["stand"][name] for name in ("bones", "rig"))
        apart = [round(100 * sum(one["knee_out_m"].values())) for one in (bones, rig)]
        self.assertIn("put the knees {} cm apart and this skin was made for knees {} cm apart".format(*apart), self.page)
        self.assertIn(f"by {100 * (bones['knee_up_m']['R'] - bones['belly_up_m']):.0f} cm on these bones", self.page)
        self.assertIn(f"each knee {bones['knee_out_m']['R']:.2f} m from the animal's middle. The artist's own rig has it at {rig['knee_out_m']['R']:.2f} m", self.page)
        self.assertLess(rig["belly_up_m"], min(rig["knee_up_m"].values()))

    def test_the_page_gives_what_is_folded(self) -> None:
        was, now, artist = (100 * one[1] for one in (self.table["folded"][WAS], self.table["folded"][NOW], self.table["folded"]["artist"]["walk"]))
        self.assertIn(f"At the worst frame {now:.1f}% of it is inside the animal on the new walk, where it was {was:.1f}%, and {artist:.1f}% in the artist's own walk", self.page)

    def test_the_tail_does_what_it_did(self) -> None:
        tail = self.table["tail"]
        self.assertEqual(tail[WAS], read("v22/new_walk.json")["tail"]["now"])
        self.assertAlmostEqual(tail[NOW]["inside_m"], tail[WAS]["inside_m"], delta=3e-3)
        for way, one in tail[WAS]["ways"].items():
            for a, b in zip(one["weight_moved_m"], tail[NOW]["ways"][way]["weight_moved_m"], strict=True):
                self.assertAlmostEqual(a, b, delta=3e-3)
        right, left = (abs(tail[NOW]["ways"][way]["weight_moved_m"][2]) for way in ("right", "left"))
        self.assertIn(f"carries it {right:.2f} m to the right or {left:.2f} m to the left, where one foot is {tail[NOW]['inside_m']:.2f} m away", self.page)
        self.assertIn(f"their bones {1000 * tail['starts_m']:.0f} mm apart at the most", self.page)

    def test_the_other_pages_say_the_same(self) -> None:
        for name in ("README.md", "ROADMAP.md"):
            line = next(one for one in (ROOT / name).read_text(encoding="utf-8").splitlines() if "docs/bones/v26/README.md" in one)
            for count in self.sunk("set_out", "sunk")[:2]:
                self.assertRegex(line, rf"\b{count}\b")
            for deep in self.sunk("set_out", "deep_m", 1)[:2]:
                self.assertIn(f"{100 * deep:.1f}", line)
        for page in ("v22", "v23", "v24", "v25"):
            self.assertIn("[Bones V26](../v26/README.md)", (BONES / page / "README.md").read_text(encoding="utf-8"))
        self.assertIn("docs/bones/v26/README.md", (ROOT / "CREDITS.md").read_text(encoding="utf-8"))
        self.assertIn('path = ["docs/bones/v26/*.json", "docs/bones/v26/*.webp"]', (ROOT / "REUSE.toml").read_text(encoding="utf-8"))

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("stride", "belly"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
