"""A made-up animal with a tapering tail, let down to the ground and walked, and the photographed tail it is held to."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_droop as tool
from bones import droop
from bones.simm import Array
from bones.wave import Wave

# The made-up animal is told ahead, up and to the right already. Its tail begins 20 behind its hips and is eight lengths of 60; its body goes 258 ahead of them, so that every slice of 4 has one ring in its middle.
LENGTHS, LONG, ROOT_AT, HIGH, AHEAD = 8, 60.0, -20.0, 100.0, 258.0
TIP = ROOT_AT - LENGTHS * LONG
STRIDE, MOMENTS, HIPS = 240.0, 8, Wave(8.0, 0.5)
RING = 24
NAMES = ["trunk", *(f"tail.{n + 1}" for n in range(LENGTHS)), "right.RFemur", "left.RFemur"]


def size(ahead: Array) -> tuple[Array, Array]:
    """Half the width and half the depth of the body at some places along it."""
    part = np.clip((ROOT_AT - ahead) / (ROOT_AT - TIP), 0.0, 1.0)
    return 40.0 - 32.0 * part, 32.0 - 20.0 * part


def body() -> tuple[Array, Array, Array]:
    """A closed tube, its faces, and its shares: each ring goes half with each of the two lengths it is between, and wholly with one far from a joint."""
    along = np.arange(AHEAD, TIP - 1e-9, -4.0)
    turn = 2.0 * np.pi * np.arange(RING) / RING
    wide, deep = size(along)
    points = np.stack([np.repeat(along[:, None], RING, 1), HIGH + deep[:, None] * np.sin(turn), wide[:, None] * np.cos(turn)], axis=-1).reshape(-1, 3)
    tube = [[RING * n + m, RING * n + (m + 1) % RING, RING * (n + 1) + (m + 1) % RING, RING * (n + 1) + m] for n in range(len(along) - 1) for m in range(RING)]
    last = RING * (len(along) - 1)
    caps = [[n, RING - 1 - n, RING - 2 - n, n + 1] for n in range(RING // 2 - 1)]
    faces = np.array([*tube, *caps, *([last + n for n in reversed(one)] for one in caps)])
    back = (ROOT_AT - points[:, 0]) / LONG
    shares = np.zeros((len(points), len(NAMES)))
    for n in range(LENGTHS + 1):
        # The trunk is nought and holds all that is ahead; a length begins to share with the next 15 from their joint.
        begins = np.ones(len(points)) if n == 0 else np.clip(0.5 + (back - (n - 1)) * LONG / 30.0, 0.0, 1.0)
        ends = np.zeros(len(points)) if n == LENGTHS else np.clip(0.5 + (back - n) * LONG / 30.0, 0.0, 1.0)
        shares[:, n] = begins - ends
    return points, faces, shares


def joint(n: int) -> Array:
    return np.array([ROOT_AT - LONG * n, HIGH, 0.0])


def films() -> tuple[dict[str, Any], dict[str, Any]]:
    """The walk with a stiff level body, and the one whose hips swing with the tail stiff behind them."""
    points, faces, shares = body()
    heads = np.array([[0.0, HIGH, 0.0], *(joint(n) for n in range(LENGTHS)), [0.0, HIGH - 5.0, 20.0], [0.0, HIGH - 5.0, -20.0]])
    tails = np.array([[100.0, HIGH, 0.0], *(joint(n + 1) for n in range(LENGTHS)), [20.0, 50.0, 30.0], [20.0, 50.0, -30.0]])
    level = np.tile(np.eye(4), (len(NAMES), MOMENTS, 1, 1))
    level[:, :, 0, 3] = STRIDE * np.arange(MOMENTS) / MOMENTS
    swings = level.copy()
    for k in range(MOMENTS):
        swings[:, k] = tool.wave.about(np.array([level[0, k, 0, 3], HIGH, 0.0]), float(HIPS.at(k / MOMENTS))) @ level[:, k]
    bones = np.concatenate([np.linspace(a, b, 50) + np.array([[0.0, 1.0, 0.5]]) * np.tile([[-1.0], [1.0]], (25, 1)) for a, b in zip(heads, tails, strict=True)])
    film = {
        "points": points, "faces": faces, "shares": shares.astype(np.float32), "names": np.array(NAMES), "heads": heads, "tails": tails, "parents": np.array([-1, 0, *range(1, LENGTHS), 0, 0]), "stride": np.array(STRIDE),
        "sole": np.array(0.0), "bones.points": bones, "bones.faces": np.arange(len(bones) // 3 * 3).reshape(-1, 3), "bones.whose": np.repeat(np.arange(len(NAMES)), 50),
    }  # fmt: skip
    return {**film, "moves": level}, {**film, "moves": swings, "steps.hips": np.zeros(3)}


LEVEL, WALK = films()


class Tail(unittest.TestCase):
    tail: tool.Tail

    @classmethod
    def setUpClass(cls) -> None:
        cls.tail = tool.sliced(LEVEL)

    def test_its_bones(self) -> None:
        self.assertEqual(self.tail.names, NAMES[1:9])
        np.testing.assert_allclose(self.tail.joints, [joint(n) for n in range(9)], atol=1e-5)
        self.assertEqual(self.tail.hip, 0.0)
        self.assertAlmostEqual(self.tail.far, 500.0, places=4)

    def test_its_flesh(self) -> None:
        wide, deep = size(self.tail.middle[:, 0])
        # Each slice holds one ring, drawn by two dozen corners.
        np.testing.assert_allclose(self.tail.wide, 2.0 * wide, atol=0.7)
        np.testing.assert_allclose(self.tail.deep, 2.0 * deep, atol=0.7)
        np.testing.assert_allclose(self.tail.middle[:, 1], HIGH, atol=1e-3)
        np.testing.assert_allclose(self.tail.under[:, 1], HIGH - deep, atol=0.3)
        along = np.linspace(TIP, ROOT_AT, 4001)
        ahead = 40.0 * 32.0 * (AHEAD - ROOT_AT)
        tail = float(np.mean(np.prod(size(along), axis=0))) * (ROOT_AT - TIP)
        self.assertAlmostEqual(float(self.tail.weight.sum()), tail / (tail + ahead), delta=0.01)

    def test_a_limb_is_not_the_tail(self) -> None:
        shares = LEVEL["shares"].copy()
        low = (LEVEL["points"][:, 0] < -100.0) & (LEVEL["points"][:, 0] > -140.0) & (LEVEL["points"][:, 1] < HIGH - 10.0)
        shares[low] = 0.0
        shares[low, NAMES.index("left.RFemur")] = 1.0
        other = tool.sliced({**LEVEL, "shares": shares})
        there = (self.tail.middle[:, 0] < -104.0) & (self.tail.middle[:, 0] > -136.0)
        self.assertGreater(there.sum(), 5)
        # Those slices have too few corners left and are taken from the ones beside them, so nothing is lost.
        np.testing.assert_allclose(other.middle[:, 0], self.tail.middle[:, 0])
        np.testing.assert_allclose(other.deep[there], self.tail.deep[there], atol=0.3)
        self.assertAlmostEqual(float(other.weight.sum()), float(self.tail.weight.sum()), delta=1e-3)

    def test_which_length_a_place_is_of(self) -> None:
        np.testing.assert_array_equal(self.tail.of(np.array([-21.0, -79.0, -81.0, -499.0, -600.0, 5.0])), [0, 0, 1, 7, 7, 0])

    def test_along(self) -> None:
        self.assertAlmostEqual(self.tail.along(0.0), 0.04)
        self.assertAlmostEqual(self.tail.along(230.0), 0.5)

    def test_as_the_sums_ask_for_it(self) -> None:
        row, same = tool.as_row(self.tail, (1.0, 3.0)), tool.as_row(self.tail, (0.0, 0.0))
        np.testing.assert_allclose(same.stiff, [1.0 / 30.0, *[1.0 / 60.0] * 7], rtol=1e-5)
        self.assertAlmostEqual(float(row.stiff[0]), 1.0 / 30.0)
        # The first joint is as thick as the first length, and another as the middle of those beside it.
        thick = [[float(one[row.whose == n].mean()) for n in range(8)] for one in (self.tail.wide, self.tail.deep)]
        beside = [0.5 * (one[4] + one[3]) / one[0] for one in thick]
        self.assertAlmostEqual(float(row.stiff[4]), beside[0] * beside[1] ** 3 / 60.0, delta=2e-4)
        self.assertAlmostEqual(float(row.weight.sum()), float(self.tail.weight.sum()))
        self.assertTrue((np.diff(row.weight) < 0.0).all())
        np.testing.assert_allclose(row.middle[:, 0], [-50.0 - 60.0 * n for n in range(8)], atol=3.0)
        np.testing.assert_allclose(row.joints, self.tail.joints[:, :2])


class Photograph(unittest.TestCase):
    def test_it_is_read_from_the_hip(self) -> None:
        along, high = tool.photographed()
        self.assertEqual(len(along), 30)
        self.assertAlmostEqual(along[0], 435.0 / 452.0)
        self.assertAlmostEqual(high[0], 2.0 / 452.0)
        self.assertAlmostEqual(along[-1], 45.0 / 452.0)
        self.assertAlmostEqual(high[-1], 61.0 / 452.0)

    def test_off(self) -> None:
        tail = tool.sliced(LEVEL)
        along, high = tool.photographed()
        for more, want in ((0.0, 0.0), (0.01, 1.0)):
            under = np.column_stack([-along * tail.far, (high + more) * tail.far])
            self.assertAlmostEqual(tool.off(tail, droop.Posed(tail.joints[:, :2], under, under)), want, places=4)

    def test_the_stiffness_of_a_tail_is_found_from_its_outline(self) -> None:
        tail = tool.sliced(LEVEL)
        row = tool.as_row(tail, (1.0, 3.0))
        asked = np.linspace(0.06, 0.95, 40)
        for stiff, high in ((3000.0, 4.0), (6000.0, -3.0)):
            rest = droop.let_down(row.higher(high), stiff)
            made = droop.outline(rest.at, asked * tail.far - 20.0) / tail.far
            with patch.object(tool, "photographed", lambda made=made: (asked, made)):
                got = tool.nearest(tail, row)
            self.assertAlmostEqual(got[0] / stiff, 1.0, delta=0.01)
            self.assertAlmostEqual(got[1], high, delta=0.1)

    def test_a_rigid_tail_rests_on_its_tip(self) -> None:
        row = tool.as_row(tool.sliced(LEVEL), (1.0, 3.0))
        at = tool.rigid(row)
        self.assertAlmostEqual(float(at.under[:, 1].min()), 0.0, places=6)
        self.assertEqual(int(at.under[:, 1].argmin()), len(at.under) - 1)
        way = np.diff(at.joints, axis=0)
        np.testing.assert_allclose(way, np.tile(way[:1], (8, 1)), atol=1e-3)
        self.assertLess(way[0, 1], 0.0)

    def test_where_the_tails_touch(self) -> None:
        self.assertAlmostEqual(tool.touching({"hip": 100.0, "tip": 300.0, "touch": 150.0}), 0.25)
        self.assertAlmostEqual(tool.touching({"hip": 300.0, "tip": 100.0, "touch": 150.0}), 0.75)
        seen = tool.seen()
        # Between the last place on the road and the first off it.
        np.testing.assert_allclose(seen["first"], [(585.0 - 350.0) / 452.0, (585.0 - 320.0) / 452.0])
        self.assertEqual(set(seen), {"first", *tool.OTHERS})


class Load(unittest.TestCase):
    def test_what_it_says_of_a_rest(self) -> None:
        tail = tool.sliced(LEVEL)
        rest = droop.Rest(np.zeros(8), droop.Posed(tail.joints[:, :2], tail.middle, np.array([[-20.0, 50.0], [-220.0, 5.0], [-420.0, 0.0]])), 0.04, 300.0, 0.0)
        told = tool.told(tail, rest)
        self.assertEqual(told["load"], 0.04)
        self.assertAlmostEqual(told["centre"], 0.64, places=5)
        # A hundredth of 500 is five.
        self.assertAlmostEqual(told["touch"], 0.44, places=5)

    def test_what_it_would_bear_if_nothing_held_it_up(self) -> None:
        tail = tool.sliced(LEVEL)
        rest = droop.let_down(tool.as_row(tail, (1.0, 3.0)), 3000.0)
        centre, touch = tool.unheld(tail, rest)
        middle = float(np.average(-20.0 - tail.middle[:, 0], weights=tail.weight))
        self.assertAlmostEqual(centre * rest.centre, float(tail.weight.sum()) * middle, places=6)
        self.assertAlmostEqual(touch * droop.touches(rest.at, 5.0), float(tail.weight.sum()) * middle, places=3)
        self.assertGreater(centre, rest.load)
        self.assertGreater(touch, centre)


class Walked(unittest.TestCase):
    tail: tool.Tail
    rest: droop.Rest
    headings: Array
    ends: Array
    moves: Array

    @classmethod
    def setUpClass(cls) -> None:
        cls.tail = tool.sliced(LEVEL)
        cls.rest = droop.let_down(tool.as_row(cls.tail, (1.0, 3.0)), 3000.0)
        cls.headings, cls.ends = tool.trail(cls.tail, cls.rest, HIPS, 5, STRIDE, MOMENTS)
        cls.moves = tool.dragged(LEVEL, WALK, cls.tail, cls.rest, cls.headings)

    def at(self, name: str, k: int, end: str = "heads") -> Array:
        n = NAMES.index(name)
        out: Array = tool.at(self.moves[n, k], WALK[end][n])
        return out

    def test_how_far_the_hips_are_turned(self) -> None:
        np.testing.assert_allclose(tool.turning(LEVEL, WALK), HIPS.at(np.arange(MOMENTS) / MOMENTS), atol=1e-9)

    def test_only_the_tail_moves_otherwise(self) -> None:
        others = [n for n, name in enumerate(NAMES) if not name.startswith("tail.")]
        np.testing.assert_array_equal(self.moves[others], WALK["moves"][others])
        self.assertGreater(np.abs(self.moves[1:9] - WALK["moves"][1:9]).max(), 0.1)
        np.testing.assert_array_equal(WALK["moves"], films()[1]["moves"])

    def test_it_hangs_from_where_it_did(self) -> None:
        for k in range(MOMENTS):
            np.testing.assert_allclose(self.at("tail.1", k), tool.at(WALK["moves"][1, k], WALK["heads"][1]), atol=1e-9)
            for n in range(1, LENGTHS):
                np.testing.assert_allclose(self.at(f"tail.{n}", k, "tails"), self.at(f"tail.{n + 1}", k), atol=1e-4)

    def test_it_is_as_high_as_at_rest_and_goes_where_it_trails(self) -> None:
        for k in range(MOMENTS):
            there = np.array([*(self.at(f"tail.{n + 1}", k) for n in range(LENGTHS)), self.at("tail.8", k, "tails")])
            np.testing.assert_allclose(there[:, 1], self.rest.at.joints[:, 1], atol=1e-4)
            np.testing.assert_allclose(there[:, [0, 2]], self.ends[k], atol=1e-3)

    def test_the_trail_begins_at_the_hips(self) -> None:
        for k in range(MOMENTS):
            np.testing.assert_allclose(self.ends[k, 0], tool.at(WALK["moves"][1, k], WALK["heads"][1])[[0, 2]], atol=1e-4)

    def test_some_of_every_bone_s_corners(self) -> None:
        with patch.object(tool.hang, "CORNERS", 10):
            hung = tool.hung(WALK, self.moves)
        np.testing.assert_array_equal(np.bincount(hung.whose), [10] * len(NAMES))
        self.assertEqual(hung.names, NAMES)
        np.testing.assert_allclose(hung.marks[0], WALK["bones.points"][0])
        np.testing.assert_allclose(hung.marks[10], WALK["bones.points"][50])

    def test_the_skin(self) -> None:
        hung = tool.hung(WALK, self.moves)
        rings = tool.rings(hung, self.tail.names)
        self.assertEqual(list(rings), self.tail.names)
        for n, ring in enumerate(rings.values()):
            np.testing.assert_allclose(hung.points[ring, 0].mean(), ROOT_AT - LONG * n, atol=2.1)
        got = tool.worn(hung, self.tail.names)
        self.assertNotIn("girth", got)
        self.assertEqual(got["joints"], 8)
        self.assertTrue(0.97 < got["round"][0] <= got["round"][1] < 1.03)
        self.assertTrue(0.98 < got["room"][0] <= got["room"][1] < 1.02)
        self.assertLess(abs(got["sunk"]), 1.0)
        level = tool.worn(tool.hung(WALK, WALK["moves"]), self.tail.names)
        self.assertAlmostEqual(level["sunk"], -float(self.tail.under[:, 1].min()), delta=1.0)
        self.assertAlmostEqual(level["round"][0], 1.0, places=5)

    def test_too_few_joints_with_skin(self) -> None:
        shares = np.zeros_like(WALK["shares"])
        shares[:, 0] = 1.0
        with self.assertRaisesRegex(SystemExit, "only 0 joints"):
            tool.worn(tool.hung({**WALK, "shares": shares}, self.moves), self.tail.names)

    def test_the_deepest_moment_counts(self) -> None:
        moves = np.array(WALK["moves"])
        moves[:, 4, 1, 3] -= 200.0
        # Something else that goes lower is not the tail.
        moves[0, 4, 1, 3] -= 500.0
        hung = tool.hung(WALK, moves)
        mine = WALK["shares"][:, 1:9].sum(axis=1) > 0.5
        low = float(np.min((WALK["shares"][mine] @ moves[:, 4, 1, 3]) + WALK["points"][mine, 1]))
        self.assertAlmostEqual(tool.sunk(hung, self.tail.names, range(0, MOMENTS, 4)), -low, places=2)
        self.assertLess(tool.sunk(hung, self.tail.names, range(1)), 0.0)


class Studied(unittest.TestCase):
    result: dict[str, Any]
    drawn: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.place = Path(cls.folder.name)
        np.savez(cls.place / "level.npz", **LEVEL)
        np.savez(cls.place / "walk.npz", **WALK)
        cls.said = cls.run_it()
        cls.result = json.loads((cls.place / "out" / "droop.json").read_text(encoding="utf-8"))
        with np.load(cls.place / "film" / "coat.npz") as film:
            cls.drawn = {name: film[name] for name in film.files}

    @classmethod
    def run_it(cls, *more: str, level: str = "level.npz") -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            tool.main(["--level", str(cls.place / level), "--walk", str(cls.place / "walk.npz"), "--out", str(cls.place / "out" / "droop.json"), "--film", str(cls.place / "film" / "coat.npz"), *more])
        return said.getvalue()

    def test_the_tail(self) -> None:
        tail, level = self.result["tail"], self.result["level"]
        self.assertEqual(tail["published"], [0.2, 0.28])
        self.assertAlmostEqual(tail["long"], 480.0, places=3)
        np.testing.assert_allclose(tail["clear"], [68.0, 88.0], atol=0.5)
        self.assertAlmostEqual(level["read"], 200.0 / 452.0, places=3)
        # A tail held level is further off than a rigid one let down, and that further than any that sags.
        self.assertGreater(level["off"], level["rigid"])
        self.assertGreater(level["rigid"], max(one["off"] for one in self.result["laws"].values()))

    def test_the_one_used(self) -> None:
        used, bar = self.result["used"], self.result["laws"]["bar"]
        row = tool.as_row(tool.sliced(LEVEL), (1.0, 3.0))
        rest = droop.let_down(row, bar["stiff"])
        np.testing.assert_allclose(used["bends"], np.degrees(rest.bends), atol=2e-2)
        self.assertAlmostEqual(used["slope"], float(np.degrees(rest.turns.max())), delta=1e-2)
        self.assertAlmostEqual(used["load"], rest.load, places=4)
        self.assertGreaterEqual(used["off"], bar["off"])
        # Each law's best is told at the hips' height that is best for it.
        best = droop.let_down(row.higher(bar["high"]), bar["stiff"])
        self.assertAlmostEqual(bar["load"], best.load, places=4)
        self.assertEqual(used["published load"], 0.118)

    def test_softer_stiffer_and_rubbed(self) -> None:
        other, used = self.result["stiffness"], self.result["used"]
        self.assertLess(other["half"]["touch"], used["touch"])
        self.assertLess(used["touch"], other["twice"]["touch"])
        self.assertGreater(other["half"]["load"], used["load"])
        self.assertGreater(used["load"], other["twice"]["load"])
        self.assertGreater(used["load"], other["rubbed 0.5"]["load"])
        self.assertGreater(other["rubbed 0.5"]["load"], other["rubbed 1"]["load"])
        self.assertGreater(other["half"]["bend"], other["twice"]["bend"])

    def test_from_above(self) -> None:
        above, used = self.result["above"], self.result["used"]
        joints = self.drawn["rest.joints"]
        # The trail begins at the joint nearest to where the load acts.
        self.assertEqual(above["held"], int(np.abs(-joints[:, 0] / 500.0 - used["centre"]).argmin()))
        self.assertEqual(len(above["sway"]), 9)
        self.assertEqual(above["mark"], [above["sway"][above["held"]], above["sway"][-1]])
        # In the walk that it starts from the tail is as stiff as the hips.
        self.assertAlmostEqual(above["before"], 500.0 * np.sin(np.radians(8.0)), delta=0.1)
        self.assertLess(max(above["sway"]), above["before"])
        turns = np.abs(np.diff(np.column_stack([HIPS.at(np.arange(MOMENTS) / MOMENTS), tool.trail(tool.sliced(LEVEL), droop.let_down(tool.as_row(tool.sliced(LEVEL), (1.0, 3.0)), self.result["laws"]["bar"]["stiff"]), HIPS, above["held"], STRIDE, MOMENTS)[0]]), axis=1))
        self.assertAlmostEqual(above["joint"], float(turns.max()), delta=1e-2)
        joints, touch = self.drawn["rest.joints"], self.result["used"]["touch"]
        sooner = int(np.abs(-joints[:, 0] / 500.0 - touch).argmin())
        self.assertLess(sooner, above["held"])
        rest = droop.let_down(tool.as_row(tool.sliced(LEVEL), (1.0, 3.0)), self.result["laws"]["bar"]["stiff"])
        early = 0.5 * np.ptp(tool.trail(tool.sliced(LEVEL), rest, HIPS, sooner, STRIDE, MOMENTS)[1][:, :, 1], axis=0)
        np.testing.assert_allclose(above["sooner"], [early[sooner], early[-1]], atol=1e-2)

    def test_which_skin_is_which(self) -> None:
        # Level, the tail is 68 off the ground. Let down, it is on it.
        self.assertAlmostEqual(self.result["skin"]["level"]["sunk"], -68.0, delta=0.5)
        self.assertLess(abs(self.result["skin"]["dragged"]["sunk"]), 1.0)

    def test_what_the_pictures_ask_for(self) -> None:
        self.assertEqual(int(self.drawn["held"]), self.result["above"]["held"])
        np.testing.assert_allclose(0.5 * np.ptp(self.drawn["mark"][:, :, 1], axis=0), self.result["above"]["sway"], atol=1e-2)
        self.assertEqual(self.drawn["mark"].shape, (MOMENTS, 9, 2))
        self.assertAlmostEqual(float(self.drawn["far"]), 500.0, places=4)
        self.assertEqual(float(self.drawn["hip"]), 0.0)
        np.testing.assert_allclose(self.drawn["level.under"][:, 1].min(), 68.0, atol=0.5)
        self.assertLess(self.drawn["rest.under"][:, 1].min(), 0.1)
        self.assertFalse([name for name in self.drawn if name.startswith("steps.")])
        np.testing.assert_allclose(self.drawn["moves"][0], WALK["moves"][0])
        self.assertGreater(np.abs(self.drawn["moves"][5] - WALK["moves"][5]).max(), 0.1)
        np.testing.assert_allclose(self.drawn["photo.along"], tool.photographed()[0])

    def test_what_it_says(self) -> None:
        used = self.result["used"]
        self.assertIn(f"touches the ground {100 * used['touch']:.0f}% of the way", self.said)
        self.assertIn(f"puts {100 * used['load']:.1f}% of the animal on the ground", self.said)
        self.assertEqual(self.result["version"], "bones-v46")
        self.assertEqual(set(self.result["about"]) - {"units", "supposed"}, set(self.result) - {"about", "version", "source"})

    def test_verify(self) -> None:
        path = self.place / "out" / "droop.json"
        kept = path.read_text(encoding="utf-8")
        before = (self.place / "film" / "coat.npz").stat().st_mtime_ns
        self.assertIn("agrees with", self.run_it("--verify"))
        changed = copy.deepcopy(self.result)
        changed["used"]["load"] *= 1.1
        try:
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "not what was found"):
                self.run_it("--verify")
        finally:
            path.write_text(kept, encoding="utf-8")
        self.assertEqual((self.place / "film" / "coat.npz").stat().st_mtime_ns, before)

    def test_two_skins_are_refused(self) -> None:
        np.savez(self.place / "other.npz", **{**LEVEL, "points": LEVEL["points"] + 0.1})
        with self.assertRaisesRegex(SystemExit, "not of the same skin"):
            self.run_it(level="other.npz")


if __name__ == "__main__":
    unittest.main()
