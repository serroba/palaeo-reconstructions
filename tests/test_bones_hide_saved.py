"""The saved table of the hide study against itself, the last study's table and what the pages say."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v17"


class Saved(unittest.TestCase):
    table: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((FOLDER / "hide.json").read_text(encoding="utf-8"))
        cls.page = (FOLDER / "README.md").read_text(encoding="utf-8")
        cls.last = json.loads((ROOT / "docs" / "bones" / "v16" / "skin.json").read_text(encoding="utf-8"))

    def test_it_is_the_last_studys_skin_and_walk(self) -> None:
        source, walk = self.table["source"], self.table["walk"]
        self.assertEqual(source["adult_sha256"], self.last["source"]["adult"]["sha256"])
        self.assertEqual((source["poses_sha256_of_matrices"], walk["name"]), (self.last["source"]["poses"]["sha256_of_matrices"], self.last["source"]["poses"]["walk"]))
        self.assertAlmostEqual(walk["each_leg_out_m"], self.last["cases"]["set_out"]["set_out_m"], places=4)
        self.assertEqual(walk["frames"], self.last["cases"]["set_out"]["through"]["frames"])
        self.assertIn(f"set {walk['each_leg_out_m']:.2f} m out each", self.page)

    def test_the_opened_scene_held(self) -> None:
        opened = self.table["reopened"]
        self.assertEqual((opened["skins"], opened["bones"], len(opened["at_frames"])), (4, 5, 4))
        self.assertLess(max(opened["skin_m"], opened["bones_m"]), 1e-6)
        self.assertLess(opened["skin_m"], opened["stops_above_m"])

    def test_the_page_gives_the_tables_numbers(self) -> None:
        for said, row in zip(("Body, legs and tail", "Head and neck"), self.table["artist"], strict=True):
            low, middle, high = row["scales_mm"]
            self.assertIn(
                f"| {said} | {row['skin_m2']:.1f} m² | {row['texel_mm']:.1f} mm | {middle:.0f} mm, {low:.0f} to {high:.0f} | {row['roughness']:.2f} | {row['metal']:.2f} |",
                self.page,
            )
        body, head = self.table["artist"]
        dry, leather = self.table["dry"], self.table["leather"]
        for said in (
            f"at {body['asked_at']} places on the body and {head['asked_at']} on the head",
            f"over {100 * body['relief_inward']:.1f}% of the body",
            f"gone from {100 * leather['bared_share']:.0f}% of the skin",
            f"come back over {leather['fade_m']:.2f} m at the neck",
            f"between {dry['rough_to'][0] - dry['rough_mottle'] / 2:.2f} and 1, unevenly",
            f"under {self.table['fossil']['scales_under_mm']:.0f} mm",
        ):
            self.assertIn(said, self.page)
        self.assertEqual(head["relief_inward"], 0.0)

    def test_the_artists_scales_are_far_larger_than_the_fossils(self) -> None:
        body, head = self.table["artist"]
        under = self.table["fossil"]["scales_under_mm"]
        self.assertTrue(25 < body["scales_mm"][1] / under < 35)
        self.assertGreater(min(body["texel_mm"], head["texel_mm"]), under)

    def test_the_other_pages_say_the_same(self) -> None:
        body = self.table["artist"][0]["scales_mm"][1]
        for name in ("README.md", "ROADMAP.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            line = next(one for one in text.splitlines() if "docs/bones/v17/README.md" in one)
            self.assertIn("under 1 mm", line)
            self.assertIn(f"{body:.0f} mm", line)
        pointer = (ROOT / "docs" / "bones" / "v16" / "README.md").read_text(encoding="utf-8")
        self.assertIn("[Bones V17](../v17/README.md)", pointer)

    def test_the_pictures_are_what_their_names_say_and_small(self) -> None:
        for name in ("walk", "near"):
            held = (FOLDER / f"{name}.webp").read_bytes()
            self.assertEqual((held[:4], held[8:12]), (b"RIFF", b"WEBP"))
            self.assertLess(len(held), 600_000)

    def test_every_file_the_page_names_is_there(self) -> None:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.page):
            self.assertTrue((FOLDER / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
