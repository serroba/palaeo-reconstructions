"""How lean an animal is told as one number, and a skin drawn in or let out over its bones, on made-up tables, shapes and animals."""

from __future__ import annotations

import dataclasses
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import bones_lean as tool
import bones_tailor as cut
import test_bones_tailor as made
from bodyvolume import source
from bodyvolume.estimate import Animal
from bones import coat, lean, tailor

FOLLOWS = np.array([True, True, False, True])
MIDDLE = np.array([2.0, 1.0, 0.3, 1.5])


def ball(radius: float, middle: Any = (0.0, 0.0, 0.0), count: int = 4000) -> Any:
    """Places spread evenly over a ball."""
    n = np.arange(count) + 0.5
    high, round_ = 1.0 - 2.0 * n / count, np.pi * (1.0 + 5.0**0.5) * n
    flat = np.sqrt(1.0 - high**2)
    return radius * np.column_stack([flat * np.cos(round_), flat * np.sin(round_), high]) + np.array(middle)


class Number(unittest.TestCase):
    def test_how_alike_the_parts_rank_the_animals(self) -> None:
        one = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(lean.agreement(np.column_stack([one, one**3, np.exp(one)])), 1.0)
        self.assertAlmostEqual(lean.agreement(np.column_stack([one, -one])), -1.0)
        rough = np.random.default_rng(1).normal(size=(9, 5))
        pairs = spearmanr(rough).statistic[np.triu_indices(5, 1)]
        self.assertAlmostEqual(lean.agreement(rough), float(pairs.mean()))
        # Two alike share a rank.
        tied = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 5.0]])
        self.assertAlmostEqual(lean.agreement(tied), float(spearmanr(tied).statistic))

    def test_how_often_chance_does_as_well(self) -> None:
        one = np.arange(8.0)
        self.assertAlmostEqual(lean.chance(np.column_stack([one] * 4), 500, 1), 1 / 501)
        rough = np.random.default_rng(4).normal(size=(6, 3))
        dealt = np.random.default_rng(9)
        found = lean.agreement(rough)
        slow = np.mean([lean.agreement(np.column_stack([dealt.permutation(part) for part in rough.T])) >= found - 1e-12 for _ in range(4000)])
        self.assertAlmostEqual(lean.chance(rough, 40_000, 2), float(slow), delta=0.03)
        # What agrees as little as can be is always done as well as.
        self.assertAlmostEqual(lean.chance(np.column_stack([one, -one]), 50, 3), 1.0)

    def test_how_often_a_few_of_many_agree_as_well(self) -> None:
        one = np.arange(12.0)
        self.assertAlmostEqual(lean.as_well(np.column_stack([one, one, one]), 5, 1.0, 300, 1), 1.0)
        # Of four animals the parts agree about three and are at odds over the fourth. Three drawn from them agree in one draw of four.
        table = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 1.0]])
        self.assertAlmostEqual(lean.as_well(table, 3, 1.0, 20_000, 1), 0.25, delta=0.015)
        self.assertEqual(lean.as_well(table, 4, 1.0, 100, 1), 0.0)

    def test_with_any_one_left_out(self) -> None:
        one = np.arange(6.0)
        table = np.column_stack([one, one])
        table[5, 1] = -1.0
        low, high = lean.without_each(table)
        self.assertAlmostEqual(high, 1.0)
        self.assertAlmostEqual(low, min(lean.agreement(np.delete(table, row, axis=0)) for row in range(6)))
        self.assertLess(low, lean.agreement(table))

    def test_a_dial_is_read_and_told(self) -> None:
        kind = lean.dial(np.array([MIDDLE - 0.2, MIDDLE + 0.2]), FOLLOWS)
        np.testing.assert_allclose(kind.middle, MIDDLE)
        np.testing.assert_allclose(kind.told(0.5), [2.5, 1.5, 0.3, 2.0])
        self.assertAlmostEqual(kind.read(MIDDLE + [0.1, 0.2, 9.0, 0.6]), 0.3)
        self.assertAlmostEqual(kind.read(MIDDLE + [0.1, np.nan, 9.0, 0.6]), 0.35)
        with self.assertRaisesRegex(ValueError, "no part"):
            kind.read(np.array([np.nan, np.nan, 0.3, np.nan]))

    def test_each_animal_is_guessed_from_the_others(self) -> None:
        numbers = np.array([-0.4, 0.1, 0.0, 0.5])
        plain, told = lean.left_out(MIDDLE + numbers[:, None] * FOLLOWS, FOLLOWS)
        np.testing.assert_allclose(told, 0.0, atol=1e-12)
        for row, number in enumerate(numbers):
            np.testing.assert_allclose(plain[row], (number - np.delete(numbers, row).mean()) * FOLLOWS, atol=1e-12)
        # An animal that is odd in one part is told wrong there by all of it, and elsewhere by its share in the number.
        odd = np.tile(MIDDLE, (4, 1))
        odd[2, 0] += 0.6
        plain, told = lean.left_out(odd, FOLLOWS)
        np.testing.assert_allclose(plain[2], [0.6, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(told[2], [0.6, -0.3, 0.0, -0.3], atol=1e-12)

    def test_a_typical_error(self) -> None:
        off = np.log(np.array([[1.0, 1 / 1.1], [1.2, 1.3], [1 / 1.4, 1.0]]))
        middle, most = lean.typical(off)
        self.assertAlmostEqual(middle, (1.1 * 1.2) ** 0.5 - 1.0)
        self.assertAlmostEqual(most, (1.3 * 1.4) ** 0.5 - 1.0)


class Skins(unittest.TestCase):
    def test_the_way_from_the_bone(self) -> None:
        skin, bone = ball(20.0), ball(5.0)
        under = lean.under(skin, bone, 0)
        out = ball(20.0, count=333)
        np.testing.assert_allclose(under.at(out), 0.75 * out, atol=0.9)
        np.testing.assert_allclose(under.at(out).mean(axis=0), 0.0, atol=0.1)
        # The skin is told at places so far apart, and no fewer.
        self.assertGreater(len(under.way), 4 * np.pi * 20.0**2 / (lean.GRID**2 * 2.0))
        self.assertLess(len(under.way), len(skin))

    def test_the_way_is_evened_out(self) -> None:
        # Two bones under a flat skin: half way between them the way jumps from one to the other.
        x, y = np.meshgrid(np.arange(-20.0, 20.5, 0.5), np.arange(-10.0, 10.5, 0.5))
        skin = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 10.0)])
        bones = np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        across = np.column_stack([np.arange(-6.0, 6.5, 0.5), np.zeros(25), np.full(25, 10.0)])
        jumps = [np.abs(np.diff(lean.under(skin, bones, times).at(across)[:, 0])).max() for times in (0, 1, lean.TIMES)]
        self.assertGreater(jumps[0], 3.0)
        self.assertLess(jumps[1], 0.6 * jumps[0])
        self.assertLess(jumps[2], 0.6 * jumps[1])
        np.testing.assert_allclose(lean.under(skin, bones).at(across), lean.under(skin, bones, lean.TIMES).at(across))
        # Far from the jump it changes little.
        np.testing.assert_allclose(lean.under(skin, bones).at(np.array([[10.0, 0.0, 10.0]])), [[0.0, 0.0, 10.0]], atol=0.8)

    def test_a_skin_is_drawn_in_and_let_out(self) -> None:
        points, way = np.array([[0.0, 0.0, 10.0], [0.0, 5.0, 0.0]]), np.array([[0.0, 0.0, 6.0], [0.0, 2.0, 0.0]])
        shares = np.array([[1.0, 0.0], [0.5, 0.5]])
        np.testing.assert_allclose(lean.drawn(points, way, shares, np.zeros(2)), points)
        # Half of what was between, over the first part. The bone stays 4 up.
        out = lean.drawn(points, way, shares, np.log([0.5, 2.0]))
        np.testing.assert_allclose(out, [[0.0, 0.0, 7.0], [0.0, 5.0, 0.0]], atol=1e-12)

    def test_shares_are_handed_over_gradually(self) -> None:
        shares = np.tile([0.6, 0.2, 0.2], (5, 1))
        out = lean.eased(shares, np.array([0.0, 1.0, 2.5, 4.0, 9.0]), 0, 1, 1.0, 3.0)
        np.testing.assert_allclose(out[:, 0], [0.0, 0.0, 0.3, 0.6, 0.6])
        np.testing.assert_allclose(out[:, 1], [0.8, 0.8, 0.5, 0.2, 0.2])
        np.testing.assert_allclose(out[:, 2], 0.2)
        np.testing.assert_allclose(shares[0], [0.6, 0.2, 0.2])
        near = lean.eased(shares, np.array([1.3, 1.0, 1.0, 1.0, 3.7]), 0, 1, 1.0, 3.0)[:, 0]
        self.assertAlmostEqual(near[0], 0.6 * 0.028)
        self.assertAlmostEqual(near[4], 0.6 * 0.972)

    def test_each_part_is_settled_at_its_room(self) -> None:
        asked = []

        def rooms(grown: Any) -> Any:
            """One part is mostly bone, one follows as a tube does, and the third takes a little of the second."""
            asked.append(grown)
            return np.array([5.0 + np.exp(grown[0]), 10.0 * np.exp(2.0 * grown[1]), 3.0 * np.exp(1.5 * grown[2] + 0.1 * grown[1])])

        wanted = np.array([5.5, 14.0, 2.0])
        grown = lean.settled(rooms, wanted)
        self.assertLess(np.abs(np.log(wanted / rooms(grown))).max(), lean.CLOSE)
        self.assertAlmostEqual(grown[0], np.log(0.5), delta=0.05)
        self.assertLess(len(asked), 15)
        self.assertEqual(np.sign(asked[1]).tolist(), [-1.0, 1.0, -1.0])
        self.assertEqual(lean.settled(rooms, rooms(np.zeros(3))).tolist(), [0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, f"in {lean.STEPS} steps"):
            lean.settled(rooms, np.array([4.0, 10.0, 3.0]))


# What a made-up table lists: how full each part is in the middle of a kind, in logarithms, and each crocodilian's number.
REGIONS = ("Neck", "Torso", "Tail", "Humeral", "Forearm", "Thigh", "Shank", "MT", "Hand")
FULL = dict(zip(REGIONS, (2.0, 0.3, 2.3, 1.3, 0.9, 1.6, 1.2, 1.4, 1.0), strict=True))
# The leanest is not very lean, as the made-up animal's tail is mostly bone and cannot be drawn in far.
NUMBERS = {"Alligator_mississippiensis": 0.05, "Melanosuchus_niger": 0.3, "Crocodylus_niloticus": -0.05, "Osteolaemus_tetraspis": -0.13, "Crocodylus_moreletii": -0.09, "Crocodylus_johnsoni": -0.08}
OWN = -0.06
# How full each one's trunk is over the middle, which has nothing to do with the number.
TRUNKS = dict(zip(NUMBERS, (0.0, -0.01, 0.03, 0.02, -0.03, -0.01), strict=True))


def listed(rows: dict[str, dict[str, float]]) -> str:
    """The table as the deposit has it. A hull holds more from part to part, and so the numbers must be told by the skin over it."""
    head = "TreeNames," + ",".join(f"{part}_{kind}" for part in REGIONS for kind in ("SkinVol", "CVHVol"))
    return "\n".join([head, *(",".join([name, *(f"{np.exp(full[part]) * (n + 1):.12f},{n + 1}" for n, part in enumerate(REGIONS))]) for name, full in rows.items())]) + "\n"


def crocodilian(number: float, trunk: float = 0.0) -> dict[str, float]:
    return {part: full + (trunk if part == "Torso" else number) for part, full in FULL.items()}


def tables() -> dict[str, str]:
    dealt = np.random.default_rng(12)
    own = crocodilian(OWN)
    # The caiman's tail is not to be read, nor its trunk.
    own["Tail"], own["Torso"] = own["Tail"] - 2.0, own["Torso"] + 1.0
    crocodilians = {name: crocodilian(number, TRUNKS[name]) for name, number in NUMBERS.items()} | {tool.LEFT_OUT: own}
    lizards = {f"Varanus_{n}": {part: float(dealt.normal()) for part in REGIONS} for n in range(8)}
    birds = {}
    for n in range(12):
        wing = float(dealt.normal())
        birds[f"Bird_{n}"] = {part: wing if part in ("Humeral", "Forearm", "Hand") else float(dealt.normal()) for part in REGIONS}
    return {source.OTHERS: listed({**crocodilians, **lizards}), source.BIRDS: listed(birds)}


class Kept(tool.Skin):
    """The tool's skin, with what it was made from and what was asked of it kept."""

    last: Kept

    def __init__(self, here: cut.Laid, worn: cut.Dressed) -> None:
        super().__init__(here, worn)
        self.before, self.asks = worn, []
        type(self).last = self

    def made(self, wanted: Any, ways: Any = None) -> Any:
        self.asks.append((dict(wanted), ways))
        return super().made(wanted, ways)


class Tool(unittest.TestCase):
    home: made.Tool
    said: str
    table: dict[str, Any]
    film: dict[str, Any]
    skin: Kept

    @classmethod
    def setUpClass(cls) -> None:
        made.Tool.setUpClass()
        cls.home = made.Tool()
        with patch.object(tool, "Skin", Kept):
            cls.said, path = cls.run_it()
        cls.skin = Kept.last
        cls.table = json.loads(path.read_text())
        with np.load(cls.home.at / "lean.npz") as opened:
            cls.film = {name: opened[name] for name in opened.files}

    @classmethod
    def tearDownClass(cls) -> None:
        made.Tool.tearDownClass()

    @classmethod
    def run_it(cls, *more: str) -> tuple[str, Path]:
        out = cls.home.at / "lean.json"
        with cls.home.staged(0.5, tables()) as (common, said):
            tool.main([*common, "--volumes", "listed.zip", "--out", str(out), "--film", str(cls.home.at / "lean.npz"), *more])
        return said.getvalue(), out

    def test_the_kinds(self) -> None:
        kinds = self.table["kinds"]
        self.assertEqual({name: one["animals"] for name, one in kinds.items()}, {"bird": 12, "crocodilian": 7, "lepidosaur": 8})
        # The caiman's trunk alone is odd: the other fifteen pairs of parts are at one, or nearly.
        self.assertGreater(kinds["crocodilian"]["agreement"], 0.5)
        self.assertGreater(kinds["crocodilian"]["agreement"], kinds["bird"]["agreement"])
        self.assertLess(kinds["crocodilian"]["told"][0], kinds["crocodilian"]["plain"][0])
        for one in kinds.values():
            self.assertLessEqual(one["without"][0], one["agreement"])
            self.assertGreaterEqual(one["without"][1], one["agreement"])
        self.assertAlmostEqual(self.table["wing"]["wing"], 1.0)
        birds = [tool.full(one, ("Neck", "Torso", "Shank", "MT")) for one in source.animals(tables()[source.BIRDS], source.BIRD)]
        self.assertAlmostEqual(self.table["wing"]["rest"], lean.agreement(np.array(birds)), places=3)
        self.assertLess(self.table["as_well"], 0.05)

    def test_the_number(self) -> None:
        dial = self.table["dial"]
        self.assertEqual({name: round(number, 6) for name, number in dial["animals"].items()}, NUMBERS)
        self.assertAlmostEqual(dial["own"], OWN)
        self.assertAlmostEqual(dial["six"]["told"][0], 0.0, places=6)
        self.assertGreater(dial["six"]["plain"][0], 0.05)
        # The trunk does not follow, so with it the number is read a little wrong.
        self.assertGreater(dial["six"]["trunk too"][0], 0.001)
        self.assertLess(dial["six"]["trunk too"][0], 0.5 * dial["six"]["plain"][0])
        # The caiman's trunk is the only part told wrong, one of seven.
        self.assertAlmostEqual(dial["caiman"]["told"][0], 0.0, places=6)
        self.assertGreater(dial["caiman"]["told"][1], 0.4)
        self.assertAlmostEqual(dial["caiman"]["plain"][0], np.exp(0.06) - 1.0, places=3)
        self.assertAlmostEqual(dial["bigger"], 1.0)

    def test_the_skin_at_each_setting(self) -> None:
        skins, mine = self.table["skins"], NUMBERS["Alligator_mississippiensis"]
        self.assertEqual(list(skins), ["base", *tool.ROW])
        for name, number in (("lean", -0.13), ("middle", 0.0), ("full", 0.3), (tool.OWN, OWN)):
            self.assertAlmostEqual(skins[name]["number"], number)
            for part in tool.PARTS:
                # The caiman is the alligator made smaller, so it is as full. The number moves every part but the trunk.
                wanted = 1.0 if part == tool.STILL else float(np.exp(number - mine))
                self.assertAlmostEqual(skins[name][part]["room"] / wanted, 1.0, delta=0.08, msg=f"{name} {part}")
        for part in tool.PARTS:
            self.assertAlmostEqual(skins[tool.TOLD][part]["room"], 1.0, delta=0.0035)
            self.assertAlmostEqual(self.table["squeezed"][part]["room"], 1.0, delta=0.0035)
            self.assertAlmostEqual(skins["base"][part]["room"], 1.0, delta=0.06)
        self.assertNotIn("number", skins["base"])
        self.assertNotIn("number", skins[tool.TOLD])
        for name in tool.ROW:
            between = skins[name]["between"]
            for part in tool.PARTS:
                if abs(skins[name][part]["room"] / skins["base"][part]["room"] - 1.0) > 0.02:
                    self.assertEqual(between[part] > 1.0, skins[name][part]["room"] > skins["base"][part]["room"], f"{name} {part}")
        self.assertLess(skins[tool.TOLD]["all"]["off"][0], skins["lean"]["all"]["off"][0])
        self.assertLess(skins[tool.TOLD]["all"]["off"][0], skins["full"]["all"]["off"][0])
        self.assertEqual(self.table["inside"], [part for part in tool.PARTS if skins["lean"][part]["room"] <= 1.0 <= skins["full"][part]["room"]])
        self.assertIn("neck", self.table["inside"])

    def test_what_is_asked_of_each_part(self) -> None:
        skin, mine = self.skin, NUMBERS["Alligator_mississippiensis"]
        guess = cut.by_hulls(skin.here, skin.worn, skin.worn.rooms(skin.worn.mine, skin.here.base.told, 0), skin.wanted)[0]
        for number in (-0.13, 0.0, 0.3, OWN):
            wanted = {part: guess[part] * (1.0 if part == "trunk" else np.exp(number - mine)) for part in tool.PARTS}
            self.assertTrue(any(all(abs(one[part] / wanted[part] - 1.0) < 1e-6 for part in tool.PARTS) for one, _ in skin.asks), number)
        # Each part told, by the way from the bone and by three others.
        told = [ways for one, ways in skin.asks if one == skin.wanted]
        self.assertEqual((len(told), sum(ways is None for ways in told)), (4, 1))

    def test_what_the_skin_is_made_of(self) -> None:
        skin, base = self.skin, self.skin.here.base.told
        for points, shares, before in ((skin.here.whole[0], skin.worn.shares, skin.before.shares), *((skin.before.solid[name][0], skin.worn.solid[name][2], skin.before.solid[name][2]) for name in skin.before.solid)):
            np.testing.assert_allclose(shares, lean.eased(before, base.count(points[:, 2]), 0, 1, 1.0, 3.5), atol=1e-9)
        self.assertGreater(np.abs(skin.worn.shares - skin.before.shares).max(), 0.05)
        # The made-up throat is flat. Tilted by a tenth, it is told as steep as that.
        self.assertEqual(self.table["throat"]["alligator"], 0.0)
        points, faces = skin.here.whole
        tilted = points + (points[:, 2:] - base.place(1.0)) * [0.0, 0.1, 0.0]
        self.assertAlmostEqual(tool.Skin(dataclasses.replace(skin.here, whole=(tilted, faces)), skin.before).rough["alligator"], 0.1, delta=0.01)
        # The bones asked after are those behind the head.
        self.assertLess(skin.asked[:, 2].max(), skin.here.other.told.place(cut.AHEAD))
        self.assertLess(len(skin.asked), len(skin.bones))
        self.assertGreater(len(skin.asked), 0.5 * len(skin.bones))
        theirs = skin.worn.theirs
        self.assertAlmostEqual(self.table["caiman"], skin.out(theirs["points"], coat.halved(theirs["faces"])), delta=1e-3)
        got = skin.worn.rooms({name: one[:2] for name, one in skin.solid.items()}, skin.here.other.told, 0)
        for part in tool.PARTS:
            self.assertAlmostEqual(self.table["skins"]["base"][part]["room"], got[part] / skin.wanted[part], delta=1e-3)

    def test_the_whole_skin_is_drawn_in_as_its_pieces_are(self) -> None:
        for name in tool.SETTINGS:
            grown = np.log([self.table["skins"][name]["between"][part] for part in tool.PARTS])
            np.testing.assert_allclose(self.film[name], lean.drawn(self.skin.points, self.skin.under[tool.JOINED], self.skin.shares, tool.spread(grown)), atol=0.02)

    def test_what_else_was_tried(self) -> None:
        tried = self.table["tried"]
        self.assertEqual(list(tried), list(tool.TRIED))
        self.assertLess(tried["lean, trunk too"]["room"], self.table["skins"]["lean"]["all"]["room"] - 0.04)
        for times in tool.EVENED:
            self.assertAlmostEqual(tried[f"evened {times}"]["room"], 1.0, delta=0.004)
        self.assertNotEqual(tried["evened 1"]["off"], tried["evened 5"]["off"])
        self.assertNotEqual(self.table["squeezed"]["all"]["off"], self.table["skins"][tool.TOLD]["all"]["off"])

    def test_what_is_written_for_the_pictures(self) -> None:
        film, drawn = self.film, self.table["drawn"]
        self.assertEqual(drawn["corners"], [len(film["lean"]), len(film["caiman.points"])])
        self.assertAlmostEqual(drawn["apart"], float(np.linalg.norm(film["lean"] - film["full"], axis=1).mean()), delta=1e-3)
        for number in cut.SLICES:
            wide = [np.ptp(film[f"slice.{number}.{name}"].reshape(-1, 2)[:, 1]) for name in tool.SETTINGS]
            # The trunk does not follow the number, and is only let out a little to make up for what hangs on it.
            if cut.NECK < number < cut.TRUNK:
                self.assertLess(np.ptp(wide), 0.03 * wide[1])
            else:
                self.assertEqual(wide, sorted(wide), number)
                self.assertGreater(np.ptp(wide), 0.05 * wide[1])
            self.assertAlmostEqual(np.ptp(film[f"slice.{number}.caiman"].reshape(-1, 2)[:, 1]), wide[1], delta=0.35 * wide[1])
        self.assertEqual(sorted(name for name in film if not name.startswith("slice")), sorted(["faces", "caiman.points", "caiman.faces", "other.line", "number", "bones.points", "bones.faces", *tool.SETTINGS]))

    def test_it_is_held_to_the_saved_table(self) -> None:
        self.assertIn("(part by part)", self.said)
        said, path = self.run_it("--verify")
        self.assertIn("agrees with", said)
        before = path.read_text()
        path.write_text(before.replace('"version": "bones-v41"', '"version": "bones-v0"'))
        try:
            with self.assertRaisesRegex(SystemExit, "not what was found"):
                self.run_it("--verify")
        finally:
            path.write_text(before)


class Parts(unittest.TestCase):
    def test_a_part_that_is_not_listed_is_not_a_number(self) -> None:
        one = Animal("a", source.BIRD, {"Neck": 2.0}, {"Neck": 6.0})
        full = tool.full(one, ("Neck", "Tail"))
        self.assertAlmostEqual(full[0], np.log(3.0))
        self.assertTrue(np.isnan(full[1]))

    def test_the_six_must_have_every_part(self) -> None:
        found = source.animals(tables()[source.OTHERS])
        del found[2].skin["Shank"]
        with self.assertRaisesRegex(SystemExit, "a part that is not listed"):
            tool.set_by(found)

    def test_the_caiman_is_told_by_its_other_parts(self) -> None:
        found = source.animals(tables()[source.OTHERS])
        # Its shank alone is so much fuller. Five others are then told too full by a fifth of that, and the shank too lean by all of it.
        next(one for one in found if one.name == tool.LEFT_OUT).skin["Shank"] *= float(np.exp(0.6))
        said = tool.set_by(found)[3]
        self.assertAlmostEqual(said["own"], OWN + 0.6 / 6)
        self.assertAlmostEqual(said["caiman"]["told"][0], np.exp(0.6 / 5) - 1.0)

    def test_the_hand_is_moved_as_the_forearm(self) -> None:
        out = tool.spread(np.arange(8.0))
        self.assertEqual(out.tolist(), [*range(8), tool.PARTS.index("forearm")])

    def test_the_trunk_can_follow_too(self) -> None:
        found = source.animals(tables()[source.OTHERS])
        kind, numbers, alligator, _ = tool.set_by(found, ())
        self.assertTrue(kind.follows.all())
        self.assertAlmostEqual(numbers["Melanosuchus_niger"], (0.3 * 7 - 0.01) / 8)
        np.testing.assert_allclose(alligator, [crocodilian(0.05)[tool.REGIONS[part]] for part in tool.PARTS])
        self.assertEqual(tool.set_by(found)[0].follows.tolist(), [part != "trunk" for part in tool.PARTS])

    def test_shares_are_told_by_measured_part(self) -> None:
        told = tailor.backbone(made.spined(), 1.0, 1)
        many = len(cut.PARTS)
        z = np.array([told.place(number) for number in (5.0, cut.NECK, 18.0, cut.TRUNK, 40.0, 18.0)])
        shares = np.zeros((6, 2 + 2 * many))
        shares[:5, 0] = 1.0
        shares[5, [1, 2, 2 + many, 2 + cut.PARTS.index(cut.HAND) + many]] = [0.1, 0.2, 0.3, 0.4]
        out = tool.by_part(np.column_stack([0.0 * z, 0.0 * z, z]), shares, told)
        self.assertEqual(out.shape, (6, 3 + many))
        np.testing.assert_allclose(out[:5, :3], [[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5], [0, 0, 1]], atol=2e-3)
        # It goes over within two vertebrae or so.
        self.assertAlmostEqual(tool.by_part(np.array([[0.0, 0.0, told.place(cut.NECK + 0.7)]]), shares[:1], told)[0, 0], 1.0 / (1.0 + np.e), delta=0.02)
        # What is the skull's is no part's, and both sides' limbs are one.
        self.assertAlmostEqual(out[5].sum(), 0.9)
        self.assertAlmostEqual(out[5, 3], 0.5)
        self.assertAlmostEqual(out[5, -1], 0.4)
        self.assertEqual(cut.PARTS[-1], cut.HAND)

    def test_the_way_from_the_middle_of_a_part(self) -> None:
        told, many = tailor.backbone(made.spined(), 1.0, 1), len(cut.PARTS)
        # Every limb's bone lies along the first axis at its own place, and its mirror on the other side.
        rod = np.column_stack([np.linspace(-10.0, 10.0, 41), np.tile([0.5, -0.5], 21)[:41], np.zeros(41)])
        limbs = {part: rod + [60.0, 5.0 * n, 0.0] for n, part in enumerate(cut.LIMBS)}
        mirrors = {"fore": np.diag([-1.0, 1.0, 1.0, 1.0]), "hind": np.diag([-1.0, 1.0, 1.0, 1.0]) + np.eye(4, k=3) * 8.0}
        here: Any = SimpleNamespace(other=SimpleNamespace(told=told, limbs=limbs), fit=SimpleNamespace(mirrors=mirrors))
        at = told.place(18.0)
        points = np.array([[3.0, 9.0, at], [64.0, 7.0, 4.0], [-64.0, 7.0, 4.0], [-50.0, 18.0, 4.0], [64.0, 9.0, 4.0]])
        shares = np.zeros((5, 2 + 2 * many))
        shares[[0, 1, 2, 3, 4], [0, 2, 2 + many, 2 + cut.PARTS.index("shank") + many, 2 + cut.PARTS.index(cut.HAND)]] = 1.0
        out = tool.inwards(points, shares, here)
        middle = np.interp(-at, -told.line[:, 2], told.line[:, 1])
        np.testing.assert_allclose(out[0], [3.0 - np.interp(-at, -told.line[:, 2], told.line[:, 0]), 9.0 - middle, 0.0], atol=1e-9)
        np.testing.assert_allclose(out[1], [0.0, 7.0, 4.0], atol=0.02)
        np.testing.assert_allclose(out[2], [0.0, 7.0, 4.0], atol=0.02)
        np.testing.assert_allclose(out[3], [0.0, 18.0 - 5.0 * list(cut.LIMBS).index("shank"), 4.0], atol=0.02)
        # The hand goes by the bone of the forearm.
        np.testing.assert_allclose(out[4], [0.0, 9.0 - 5.0 * list(cut.LIMBS).index("forearm"), 4.0], atol=0.02)

    def test_both_sides_bones(self) -> None:
        limbs = {part: ball(4.0, (30.0 + 20.0 * n, 0.0, 0.0), 300) for n, part in enumerate(cut.LIMBS)}
        mirrors = {"fore": np.diag([-1.0, 1.0, 1.0, 1.0]), "hind": np.diag([-1.0, 1.0, 1.0, 1.0]) + np.eye(4, k=3) * 500.0}
        here: Any = SimpleNamespace(other=SimpleNamespace(back=ball(3.0, (0.0, 200.0, 0.0), 300), skull=ball(3.0, (0.0, 300.0, 0.0), 300), limbs=limbs), fit=SimpleNamespace(mirrors=mirrors))
        out = tool.bones_in(here)
        for n, part in enumerate(cut.LIMBS):
            x = 30.0 + 20.0 * n
            for middle in (x, -x if part in cut.FORE else 500.0 - x):
                self.assertGreater((np.abs(out - [middle, 0.0, 0.0]) < 4.5).all(axis=1).sum(), 40, f"{part} {middle}")
        for high in (200.0, 300.0):
            self.assertGreater((np.abs(out[:, 1] - high) < 4.0).sum(), 40)

    def test_the_throat(self) -> None:
        told = tailor.backbone(made.spined(), 1.0, 1)
        first, seventh = told.place(1.0), told.place(7.0)
        middle = float(told.line[0, 1])
        points = np.array([[0.0, middle - 20.0, first], [0.0, middle + 20.0, first], [7.0, middle - 20.0, first], [9.0, middle - 20.0, first], [0.0, middle - 20.0, first + 34.0], [0.0, middle - 20.0, first + 36.0], [0.0, middle - 20.0, seventh + 1.0], [0.0, middle - 20.0, seventh - 1.0]])
        self.assertEqual(tool.beneath(points, told).tolist(), [True, False, True, False, True, False, True, False])

    def test_how_steep_it_is(self) -> None:
        z = np.arange(0.0, 60.0, 0.25)
        flat = np.column_stack([0.0 * z, 0.3 * z, z])
        self.assertAlmostEqual(tool.steep(flat), 0.3)
        # A step of 20 within 16, and none of the slices from 40 to 48.
        step = np.column_stack([0.0 * z, -20.0 * np.clip((z - 12.0) / 16.0, 0.0, 1.0), z])
        self.assertAlmostEqual(tool.steep(step), 1.25, delta=0.01)
        self.assertAlmostEqual(tool.steep(step[(z < 40.0) | (z >= 48.0)]), 1.25, delta=0.01)
        self.assertAlmostEqual(tool.steep(flat[(z < 40.0) | (z >= 48.0)]), 0.3)

    def test_how_far_two_skins_are_apart(self) -> None:
        self.assertAlmostEqual(tool.apart(np.zeros((2, 3)), np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])), 3.0)

    def test_corners_outside_a_skin(self) -> None:
        points, faces = made.box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
        skin = tool.Skin.__new__(tool.Skin)
        skin.asked = Rotation.from_euler("xyz", (0.1, 0.2, 0.3)).apply(np.array([[1.0, 2.0, 3.0], [5.0, -4.0, 2.0], [40.0, 1.0, 0.0], [3.0, 3.0, 3.0]]))
        self.assertAlmostEqual(skin.out(points, faces), 0.25)


if __name__ == "__main__":
    unittest.main()
