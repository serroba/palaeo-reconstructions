"""Room made for the knees beside the belly, on the made-up bones and skin the skin's own tests use, with every box cut into small triangles. No deposit and no study is read.

The made-up belly is let down past the knees and is wider than the legs are
apart, so that the upper ends of both shanks are in it. A shank's box is 0.38 m
wide and its middle 0.6 m out once the legs are set out, so how far in the belly
has to come can be written out by hand.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_go_over as go
import bones_new_walk as before
import bones_room as tool
import bones_skin as worn
import test_bones_fall_skin as last
import test_bones_go_over as other
import test_bones_new_walk as rounded
import test_bones_skin as made
from bones import clear, skin, stretch
from bones.table import dump, tidy

WAS, NOW = tool.WALKS
BODY, UP, RIGHT = tool.BODY, worn.UP, worn.RIGHT
# How far out the middle of a leg's boxes is with the legs set out, and on the rig, and its inner side.
OUT = 0.6
INNER = OUT - made.WIDE
# Half the made-up belly's width here, and how far its side is past that.
BROAD = 0.55
PAST = BROAD - INNER


def finer(thicker: float = 0.0, times: int = 2, belly: int = 5, side: str = "R") -> dict[str, Any]:
    """The made-up adult with its belly let down and every box cut finely, the belly's most so that its points are 6 cm apart, and the inner side of one shank's box so much farther in."""
    out = made.adult()
    names = [str(name) for name in out["bones"]]
    corners = np.array(out["points"])
    corners[:8, 1] = np.where(corners[:8, 1] < 4.0, other.BELLY, corners[:8, 1])
    corners[:8, 2] = np.sign(corners[:8, 2]) * BROAD
    shin = np.flatnonzero(out["shares"][:, names.index(f"DEF-shin.{side}")] == 1.0)
    corners[shin[np.abs(corners[shin, 2]) < OUT], 2] -= tool.SIGNS[side] * thicker
    points, faces, shares = [], [], []
    for first in range(0, len(corners), 8):
        mine = out["faces"][first // 8 * 12 : first // 8 * 12 + 12] - first
        some, sides = other.fine(corners[first : first + 8], mine, times if first else belly)
        faces.append(sides + sum(len(one) for one in points))
        points.append(some)
        shares.append(np.repeat(out["shares"][first : first + 1], len(some), axis=0))
    return {**out, "points": np.vstack(points), "faces": np.vstack(faces), "shares": np.vstack(shares)}


def hung(adult: dict[str, Any], held: dict[str, Any]) -> worn.Hung:
    return worn.hung(adult, held, held, tool.NAMES[WAS])


def lifted(by: float = 0.3, **moves: Any) -> np.ndarray:
    """Every carrier where the rig has it, but for both shanks lifted, and some moved as they are told."""
    out = np.tile(np.eye(4), (len(worn.CARRIERS), 1, 1))
    for side in worn.SIDES:
        out[worn.CARRIERS.index(f"shin.{side}"), UP, 3] = by
    for name, move in moves.items():
        out[worn.CARRIERS.index(name.replace("_", ".")), :3, 3] += move
    return out


class Small(unittest.TestCase):
    """What the study is put together from."""

    def test_a_share_starts_and_stops_without_a_step(self) -> None:
        np.testing.assert_allclose(tool.smooth(np.array([0.0, 0.25, 0.5, 1.0])), [0.0, 0.15625, 0.5, 1.0])
        near = tool.smooth(np.array([1e-4, 1 - 1e-4]))
        self.assertLess(near[0], 1e-7)
        self.assertGreater(near[1], 1 - 1e-7)

    def test_amounts_are_evened_and_a_level_one_stays(self) -> None:
        np.testing.assert_allclose(tool.evened(np.full(30, 0.7)), 0.7)
        found = tool.evened(np.where(np.arange(60) < 30, 0.0, 1.0))
        self.assertEqual(len(found), 60)
        self.assertLess(np.diff(found).max(), 0.21)
        self.assertTrue((np.diff(found) >= 0).all())
        self.assertAlmostEqual(found[29] + found[30], 1.0)
        self.assertEqual((found[0], round(found[-1], 12)), (0.0, 1.0))

    def test_what_a_point_of_a_slice_is_in(self) -> None:
        whole, body = np.array([[0, 1, 1, 2, 2, 3]]), np.array([[False, False, True, True, False, True]])
        # Twice inside and once in the body is both; twice inside and in no body is a leg in the other leg.
        self.assertEqual(tool.kinds({"whole": whole, "body": body}).tolist(), [[0, 1, 2, 3, 1, 3]])

    def test_the_most_is_told_by_side(self) -> None:
        self.assertEqual(tool.by_side(np.array([[-np.inf, 0.2, 0.1], [0.3, -1.0, -np.inf]])), {"R": 0.2, "L": 0.3})


class Alike(unittest.TestCase):
    """Two legs of which the right shank is thicker on its inner side."""

    THICKER = 0.08

    @classmethod
    def setUpClass(cls) -> None:
        cls.film = last.film()
        cls.straight = worn.straight(cls.film, tool.NAMES[WAS])
        cls.one = hung(finer(cls.THICKER, times=4, belly=1), cls.film)
        # The boxes' points are farther from each other than the skin's, so each level is told from farther round it.
        with mock.patch.object(tool, "AROUND", 0.06):
            cls.made, cls.told = tool.alike(cls.one, cls.straight)
        cls.was, cls.now = (skin.skinned(one.points, one.shares, cls.one.carried(cls.straight)) for one in (cls.one, cls.made))
        cls.by = cls.now - cls.was

    def held(self, name: str) -> np.ndarray:
        return self.one.shares[:, worn.CARRIERS.index(name)] == 1.0

    def test_the_thicker_shank_is_drawn_in_to_the_thinner_about_the_knee(self) -> None:
        self.assertAlmostEqual(self.told["moved_m"]["R"], self.THICKER, delta=0.002)
        self.assertAlmostEqual(self.told["moved_m"]["L"], 0.0)
        knee = self.one.there["R"][tool.KNEE]
        below = knee[UP] - self.was[:, UP]
        side = self.held("shin.R") & (np.abs(self.was[:, RIGHT] - self.was[self.held("shin.R"), RIGHT].min()) < 1e-6)
        full = side & (below > 0.02) & (below < 0.2)
        self.assertGreater(full.sum(), 10)
        np.testing.assert_allclose(self.by[full, RIGHT], self.THICKER, atol=0.004)
        # Farther down than the fade goes, with a bell's breadth to spare, nothing is moved.
        self.assertGreater((side & (below > 0.65)).sum(), 10)
        self.assertLess(np.abs(self.by[side & (below > 0.65)]).max(), 1e-12)

    def test_it_is_moved_straight_outward_and_less_the_nearer_the_legs_middle(self) -> None:
        self.assertLess(np.abs(self.by[:, :2]).max(), 1e-9)
        self.assertGreaterEqual(self.by[:, RIGHT].min(), 0.0)
        half = self.one.there["R"][tool.KNEE][RIGHT] - self.was[:, RIGHT]
        below = self.one.there["R"][tool.KNEE][UP] - self.was[:, UP]
        some = self.held("shin.R") & (below > 0.02) & (below < 0.2) & (half > 0)
        np.testing.assert_allclose(self.by[some, RIGHT], self.THICKER * half[some] / half[some].max(), atol=0.004)
        self.assertLess(np.abs(self.by[self.held("shin.R") & (half <= 0)]).max(), 1e-12)

    def test_nothing_else_is_moved(self) -> None:
        for name in ("body", *(carrier for carrier in worn.CARRIERS if carrier.endswith(".L")), "metatarsus.R", "toes.R"):
            self.assertLess(np.abs(self.made.points - self.one.points)[self.held(name)].max(initial=0.0), 1e-12, name)
        np.testing.assert_array_equal(self.made.shares, self.one.shares)
        np.testing.assert_array_equal(self.made.faces, self.one.faces)

    def test_what_is_told_of_the_legs(self) -> None:
        levels, inward = self.told["below_the_knee_m"], self.told["inward_m"]
        self.assertEqual((levels[0], levels[1], len(levels)), (-1.3, -1.1, len(inward["was"]["R"])))
        at = levels.index(0.1)
        for name, side, wanted in (("was", "R", made.WIDE + self.THICKER), ("was", "L", made.WIDE), ("now", "R", made.WIDE), ("now", "L", made.WIDE)):
            self.assertAlmostEqual(inward[name][side][at], wanted, delta=0.004)
        for one, two in zip(inward["was"]["L"], inward["now"]["L"], strict=True):
            self.assertAlmostEqual(one or 0.0, two or 0.0)
        # The leg ends before the lowest level is reached or the highest is, and nothing is told there.
        # Above the knee it is the thigh's inner side that is told.
        thigh = self.one.there["R"][tool.KNEE][RIGHT] - self.was[self.held("thigh.R"), RIGHT].min()
        self.assertAlmostEqual(inward["was"]["R"][levels.index(-0.5)], thigh, delta=0.004)
        with mock.patch.object(tool, "LEVELS", np.array([-9.0, 0.1, 9.0])):
            reach = tool.inner(self.one, self.was, "R")[2]
        self.assertEqual(np.isnan(reach).tolist(), [True, False, True])


class Thicker(unittest.TestCase):
    """The same asked of other legs than a right one that hangs squarely."""

    def alike(self, side: str, turn: float) -> tuple[np.ndarray, dict[str, Any], worn.Hung]:
        """How the skin is moved where the bones carry it, with both shanks swivelled about their own upright line."""
        film = last.film()
        straight = worn.straight(film, tool.NAMES[WAS])
        one = hung(finer(Alike.THICKER, times=4, belly=1, side=side), film)
        for at in worn.SIDES:
            shin = one.order.index(worn.LEGS[at]["shin"])
            straight[shin, :3, :3] = made.about(UP, tool.SIGNS[at] * turn)[:3, :3] @ straight[shin, :3, :3]
        with mock.patch.object(tool, "AROUND", 0.06):
            found, told = tool.alike(one, straight)
        was, now = (skin.skinned(some.points, one.shares, one.carried(straight)) for some in (one, found))
        return now - was, told["moved_m"], one

    def test_a_thicker_left_leg_is_drawn_in_the_other_way(self) -> None:
        by, moved, one = self.alike("L", 0.0)
        self.assertAlmostEqual(moved["L"], Alike.THICKER, delta=0.002)
        self.assertAlmostEqual(moved["R"], 0.0)
        self.assertAlmostEqual(by[:, RIGHT].min(), -Alike.THICKER, delta=0.004)
        self.assertLessEqual(by[:, RIGHT].max(), 1e-12)
        # Nothing but the left shank, and beside it the end of the thigh and the piece at the knee.
        others = one.shares[:, [worn.CARRIERS.index(f"{part}.L") for part in ("thigh", "knee", "shin")]].sum(axis=1) == 0.0
        self.assertLess(np.abs(by[others]).max(), 1e-12)

    def test_it_is_moved_straight_outward_where_the_bones_carry_it_however_they_are_turned(self) -> None:
        by, moved, _ = self.alike("R", 25.0)
        self.assertGreater(moved["R"], 0.05)
        self.assertAlmostEqual(by[:, RIGHT].max(), moved["R"], delta=0.004)
        self.assertLess(np.abs(by[:, :2]).max(), 1e-9)


class Hollowed(unittest.TestCase):
    """The belly drawn in where the rig has it, with both shanks lifted into it and nothing else moved."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.film = last.film()
        cls.one = hung(finer(), cls.film)
        cls.asked = tool.ready(cls.one, go.parted(cls.one, -9.0))
        cls.body = cls.one.shares[:, BODY] == 1.0
        cls.lift = lifted()
        cls.made, cls.told = tool.hollowed(cls.asked, cls.one, np.array([cls.lift]), 1)

    def side(self, one: worn.Hung, ahead: float, up: float, sign: float = 1.0) -> int:
        """The point of the belly's side nearest a place."""
        some = np.flatnonzero(self.body & (np.abs(self.one.points[:, RIGHT] - sign * BROAD) < 1e-9))
        return int(some[np.hypot(self.one.points[some, 0] - ahead, self.one.points[some, UP] - up).argmin()])

    def test_what_is_asked(self) -> None:
        np.testing.assert_allclose(self.asked.middle, [0.0, 3.6, 0.0], atol=1e-12)
        self.assertEqual({side: len(faces) for side, faces in self.asked.legs.items()}, {side: 5 * 12 * 4**2 for side in worn.SIDES})
        self.assertEqual({side: len(rims) for side, (_, rims) in self.asked.closed.items()}, {"R": 0, "L": 0})
        for side, sign in tool.SIGNS.items():
            self.assertGreater((sign * self.one.points[self.asked.legs[side]][:, :, RIGHT]).min(), 0.0)
        self.assertEqual((self.asked.grid.ahead, self.asked.grid.up, self.asked.grid.shape), (-1.6, -1.9, (340, 230)))

    def test_the_belly_gives_what_the_shanks_need_and_a_little_more(self) -> None:
        for side in worn.SIDES:
            self.assertAlmostEqual(self.told["past_m"][side], PAST, delta=1e-6)
        self.assertAlmostEqual(self.told["drawn_in_m"], PAST + tool.SPARE, delta=0.005)
        self.assertEqual((self.told["frames"], self.told["reach_m"]), (1, tool.REACH))
        self.assertGreaterEqual(self.told["left_m"], tool.SPARE / 2)
        self.assertAlmostEqual(self.told["wide_m"]["was"], 2 * BROAD)
        self.assertAlmostEqual(self.told["wide_m"]["now"], 2 * (BROAD - self.told["drawn_in_m"]), delta=0.01)
        # Beside the shanks' upper ends, which are a little ahead of the hips and at the very bottom of the belly.
        self.assertTrue(-0.05 < self.told["ahead_m"] < 0.5)
        self.assertAlmostEqual(self.told["above_m"], other.BELLY - 3.6, delta=0.15)
        now = skin.skinned(self.made.points, self.one.shares, self.lift)
        self.assertGreater(go.sunk(self.asked.parts, skin.skinned(self.one.points, self.one.shares, self.lift))[0], 0.1)
        self.assertEqual(go.sunk(self.asked.parts, now)[0], 0.0)

    def test_only_the_belly_is_moved_and_only_toward_the_middle(self) -> None:
        by = self.made.points - self.one.points
        self.assertEqual(np.abs(by[~self.body]).max(), 0.0)
        self.assertEqual(np.abs(by[:, :2]).max(), 0.0)
        out = self.one.points[:, RIGHT]
        self.assertTrue((by[:, RIGHT] * np.sign(out) <= 0).all())
        self.assertTrue((self.made.points[self.body, RIGHT] * np.sign(out[self.body]) >= 0).all())
        self.assertEqual(np.abs(by[self.body & (np.abs(out) < 1e-9)]).max(), 0.0)
        # Half a metre and more from the shanks' ends the belly is what it was, high up and far behind.
        for ahead, up in ((0.3, 3.4), (-0.9, 2.5)):
            self.assertEqual(np.abs(by[self.side(self.one, ahead, up)]).max(), 0.0)

    def test_both_sides_give_alike_though_one_leg_is_nearer(self) -> None:
        frames = np.array([lifted(shin_R=(0.0, 0.0, -0.1))])
        found, told = tool.hollowed(self.asked, self.one, frames, 1)
        self.assertAlmostEqual(told["past_m"]["R"], PAST + 0.1, delta=1e-6)
        self.assertAlmostEqual(told["past_m"]["L"], PAST, delta=1e-6)
        by = np.abs(found.points - self.one.points)[:, RIGHT]
        for ahead, up in ((0.2, 2.5), (0.4, 2.5), (0.1, 2.75)):
            right, left = (self.side(self.one, ahead, up, sign) for sign in (1.0, -1.0))
            self.assertGreater(by[right], 0.0)
            self.assertAlmostEqual(by[right], by[left])

    def test_every_frame_counts(self) -> None:
        # Far ahead in one of three frames only, whichever it is.
        for k in range(3):
            frames = np.array([lifted(-1.0)] * 3)
            frames[k] = lifted(shin_R=(0.5, 0.0, 0.0), shin_L=(0.5, 0.0, 0.0))
            found, told = tool.hollowed(self.asked, self.one, frames, 1)
            self.assertEqual(told["frames"], 3)
            self.assertAlmostEqual(told["ahead_m"], self.told["ahead_m"] + 0.5, delta=0.13)
            self.assertEqual(go.sunk(self.asked.parts, skin.skinned(found.points, self.one.shares, frames[k]))[0], 0.0)

    def test_a_leg_that_only_just_touches_is_given_its_room_and_one_well_clear_is_not(self) -> None:
        for past, turns in ((tool.SPARE / 2, 1), (-tool.SPARE / 4, 1), (-tool.SPARE, 0)):
            out = PAST - past
            found, told = tool.hollowed(self.asked, self.one, np.array([lifted(shin_R=(0.0, 0.0, out), shin_L=(0.0, 0.0, -out))]), 1)
            self.assertAlmostEqual(told["past_m"]["R"], past, delta=1e-6)
            self.assertEqual(told["turns"], turns)
            self.assertGreaterEqual(told["left_m"], tool.SPARE / 2)
            self.assertEqual(bool(np.abs(found.points - self.one.points).max()), bool(turns))

    def test_how_wide_the_body_is_counts_both_its_sides(self) -> None:
        points = np.array(self.one.points)
        points[self.body & (points[:, RIGHT] < 0), RIGHT] *= 0.4
        self.assertAlmostEqual(tool.wide(self.asked, points, np.array([0.1, -0.6, 0.0])), 1.4 * BROAD)

    def test_a_belly_no_leg_is_in_is_left_alone(self) -> None:
        found, told = tool.hollowed(self.asked, self.one, np.array([lifted(-1.0)]), 1)
        np.testing.assert_array_equal(found.points, self.one.points)
        self.assertEqual((told["drawn_in_m"], told["turns"]), (0.0, 0))
        self.assertLess(max(told["past_m"].values()), 0.0)

    def test_a_point_gives_by_how_much_of_it_is_the_bodys(self) -> None:
        # Three points of the belly's side in one place, but for how much of each the thigh holds, which does not move here.
        k = self.side(self.one, 0.2, 2.5)
        moves = []
        for share in (1.0, 0.5, 0.375, 0.25, 0.1):
            shares = np.array(self.one.shares)
            shares[k] = 0.0
            shares[k, BODY], shares[k, worn.CARRIERS.index("thigh.R")] = share, 1 - share
            # Asked once and given once, whether or not that is enough.
            with mock.patch.object(tool, "TURNS", 1), mock.patch.object(tool, "by_side", side_effect=[{"R": 1.0}, {"R": -1.0}]):
                found, _ = tool.hollowed(self.asked, dataclasses.replace(self.one, shares=shares), np.array([self.lift]), 1)
            moves.append(self.one.points[k, RIGHT] - found.points[k, RIGHT])
        np.testing.assert_allclose(moves[1:], [moves[0], moves[0] / 2, 0.0, 0.0], atol=1e-9)
        self.assertGreater(moves[0], 0.1)

    def test_a_point_gives_by_where_the_walk_has_it_and_not_by_where_it_is_at_rest(self) -> None:
        # High up, where nothing is asked of the belly, but taken down beside the shank by the thigh that holds two fifths of it.
        k = self.side(self.one, 0.2, 3.5)
        shares = np.array(self.one.shares)
        shares[k] = 0.0
        shares[k, BODY], shares[k, worn.CARRIERS.index("thigh.R")] = 0.6, 0.4
        one = dataclasses.replace(self.one, shares=shares)
        self.assertEqual(np.abs(self.made.points[k] - self.one.points[k]).max(), 0.0)
        down = (2.5 - self.one.points[k, UP]) / 0.4
        found, _ = tool.hollowed(self.asked, one, np.array([lifted(thigh_R=(0.0, down, 0.0))]), 1)
        self.assertGreater(self.one.points[k, RIGHT] - found.points[k, RIGHT], 0.1)

    def test_what_a_point_needs_is_given_where_the_walk_has_it(self) -> None:
        # The shanks stay below the belly, and one point of it alone is taken down beside them.
        k = self.side(self.one, 0.2, 3.5)
        shares = np.array(self.one.shares)
        shares[k] = 0.0
        shares[k, BODY], shares[k, worn.CARRIERS.index("thigh.R")] = 0.6, 0.4
        down = (2.0 - self.one.points[k, UP]) / 0.4
        found, told = tool.hollowed(self.asked, dataclasses.replace(self.one, shares=shares), np.array([lifted(-0.05, thigh_R=(0.0, down, 0.0))]), 1)
        self.assertGreater(told["past_m"]["R"], 0.1)
        self.assertGreaterEqual(self.one.points[k, RIGHT] - found.points[k, RIGHT], told["past_m"]["R"])

    def test_a_belly_that_never_clears_is_refused(self) -> None:
        with mock.patch.object(tool, "TURNS", 0), self.assertRaisesRegex(SystemExit, f"after 0 turns the belly is still {PAST:.4f} m past a leg"):
            tool.hollowed(self.asked, self.one, np.array([self.lift]), 1)

    def test_a_leg_its_lids_do_not_close_is_refused(self) -> None:
        parts = dataclasses.replace(self.asked.parts, low=self.asked.parts.low[1:])
        first = self.one.shares.argmax(axis=1)[self.asked.parts.low[0, 0]]
        side = worn.CARRIERS[first][-1]
        with mock.patch.object(skin, "lids", return_value=(np.empty((0, 3), dtype=np.int64), [])), self.assertRaisesRegex(SystemExit, f"leg {side} is not closed by its lids"):
            tool.ready(self.one, parts)
        # With its lid on, it is asked as if nothing were missing.
        found = tool.ready(self.one, parts)
        self.assertEqual(len(found.closed[side][1]), 1)
        inside = self.one.own[side][tool.KNEE] - [0.0, 0.3, 0.0]
        self.assertEqual(tool.pierced(found, self.one.points, inside[None]), [side == "R", side == "L"])

    def test_which_leg_a_hip_bone_is_in(self) -> None:
        points = {side: self.one.own[side][tool.KNEE] - [0.05, 0.3, 0.0] for side in worn.SIDES}
        away = np.array([0.0, 3.0, 0.0])
        for bones, wanted in (([away], [False, False]), ([away, points["R"]], [True, False]), ([points["L"], away], [False, True]), ([points["L"], points["R"]], [True, True])):
            self.assertEqual(tool.pierced(self.asked, self.one.points, np.array(bones)), wanted)


class Studied(unittest.TestCase):
    """The whole study on two made-up walks."""

    # The boxes' points are farther from each other than the skin's, so each level of a leg is told from farther round it.
    THICKER, AROUND = 0.08, 0.3

    @classmethod
    def setUpClass(cls) -> None:
        cls.film = other.film()
        # One shank is thicker than the other, and the artist's own clip has both lifted into the belly.
        cls.adult = finer(cls.THICKER)
        names = [str(name) for name in cls.adult["bones"]]
        clip = np.array(cls.adult["clip.still"])
        clip[:, [names.index(f"DEF-shin.{side}") for side in worn.SIDES], UP, 3] += 0.3
        cls.adult["clip.still"] = clip
        cls.one = hung(cls.adult, cls.film)
        cls.parts = go.parted(cls.one, other.TAIL)
        cls.carried = other.carried(cls.one, cls.film)
        cls.worlds = last.tool.strides(cls.film)[tool.NAMES[NOW]].worlds
        cls.straight = worn.straight(cls.film, tool.NAMES[WAS])
        first, _ = skin.welded(cls.adult["points"], cls.adult["faces"])
        cls.own = (cls.adult["shares"][first], {"still": cls.adult["clip.still"]})
        cls.frame = 5
        # The made-up walks go from pose to pose in a few long jumps, so every frame is asked.
        with mock.patch.multiple(go, FINE=0.05), mock.patch.multiple(tool, FILM_FINE=0.1, EVERY=1, AROUND=cls.AROUND), mock.patch.object(tool, "costs", wraps=tool.costs) as cls.costed:
            cls.found, cls.shown = tool.study(cls.one, cls.parts, cls.carried, cls.worlds, cls.straight, cls.own, made.shapes(), (0.05, cls.frame))
        cls.made = dataclasses.replace(cls.one, points=cls.shown["points"])
        cls.even = dataclasses.replace(cls.one, points=cls.shown["legs"])

    def test_no_leg_is_in_the_belly_any_more_with_the_legs_set_out(self) -> None:
        for name in tool.WALKS:
            now, legs = self.found["sunk"]["now"]["set_out"][name], self.found["sunk"]["legs"][name]
            self.assertEqual((now["frames"], now["sunk"], now["deep_m"]), (9, 0, [0.0, 0.0]))
            self.assertGreater(legs["sunk"], 0)
        self.assertEqual((self.found["belly"]["frames"], self.found["belly"]["left_m"] > 0), (19, True))

    def test_every_third_frame_of_both_walks_and_the_straight_legs_are_what_room_is_made_for(self) -> None:
        self.assertEqual(tool.EVERY, 3)
        with mock.patch.object(tool, "AROUND", self.AROUND), mock.patch.object(tool, "hollowed", side_effect=KeyError("asked")) as asked, self.assertRaises(KeyError):
            tool.study(self.one, self.parts, self.carried, self.worlds, self.straight, self.own, made.shapes(), (0.05, 1))
        wanted = [*self.carried[f"{WAS}.set_out"][[0, 3, 6]], *self.carried[f"{NOW}.set_out"][[0, 3, 6]], self.one.carried(self.straight, 0.45)]
        np.testing.assert_allclose(asked.call_args.args[2], wanted, atol=1e-12)
        # The belly is asked with the legs made alike already.
        np.testing.assert_array_equal(asked.call_args.args[1].points, self.even.points)
        self.assertGreater(np.abs(self.even.points - self.one.points).max(), 0.05)

    def test_each_number_is_the_frames_own(self) -> None:
        for name in tool.WALKS:
            for one, found, case in ((self.even, self.found["sunk"]["legs"][name], "set_out"), *((self.made, self.found["sunk"]["now"][case][name], case) for case in tool.CASES)):
                rows = np.array([(*go.sunk(self.parts, now := skin.skinned(one.points, one.shares, matrices)), go.folded(self.parts, now)) for matrices in self.carried[f"{name}.{case}"]])
                self.assertEqual(found, go.told(rows))
                if case == "set_out" and one is self.made:
                    self.assertEqual(self.found["folded"][name], [float(np.median(rows[:, 5])), float(rows[:, 5].max())])
        was, clip = (np.array([go.sunk(self.parts, skin.skinned(one.points, self.own[0], matrices)) for matrices in self.adult["clip.still"]]) for one in (self.one, self.made))
        self.assertGreater(was[:, 0].min(), clip[:, 0].max())
        self.assertEqual(self.found["sunk"]["now"]["artist"], {"still": go.told(np.column_stack([clip, clip[:, 0]]))})

    def test_what_was_past_before_is_told_beside_what_is_with_the_legs_alike(self) -> None:
        was, legs = (self.found["belly"]["past_m"][name] for name in ("was", "legs"))
        self.assertAlmostEqual(was["L"], legs["L"])
        self.assertAlmostEqual(was["R"], legs["R"] + self.THICKER, delta=0.01)
        self.assertAlmostEqual(legs["R"], PAST, delta=0.06)

    def test_what_it_costs_the_bones_and_the_legs(self) -> None:
        out = (self.one.hips[0] - self.one.hips[1]) / 2
        self.assertAlmostEqual(out, 0.45)
        for name, one in (("was", self.one), ("now", self.made)):
            asked = worn.ready(one, made.shapes())
            whole = [worn.measured(asked, (world, out)) for world in self.worlds]
            for bone, found in self.found["bones"][name].items():
                self.assertEqual(found, {"outside": max(row["outside"][bone] for row in whole), "far_m": max(row["far"][bone] for row in whole)})
            self.assertEqual(set(self.found["bones"][name]), set(asked.bones))
            self.assertEqual(self.found["through"][name], worn.counted([worn.through(asked, (world, out)) for world in self.worlds]))
        self.assertEqual(self.found["hip_bones"], {"was": {"R": 0, "L": 0}, "now": {"R": 0, "L": 0}})
        # Asked as the study is on the adult, how far each bone is out is told of every third frame, and the rest of all of them.
        asked = worn.ready(self.made, made.shapes())
        found = tool.costs(tool.ready(self.one, self.parts), {"now": self.made}, self.carried[f"{NOW}.set_out"], self.worlds, made.shapes(), out, 1)
        some = [worn.measured(asked, (world, out)) for world in self.worlds[[0, 3, 6]]]
        self.assertEqual({bone: one["far_m"] for bone, one in found["bones"]["now"].items()}, {bone: max(row["far"][bone] for row in some) for bone in asked.bones})
        self.assertEqual(found["through"]["now"], self.found["through"]["now"])

    def test_the_costs_are_of_the_skin_before_and_the_mended_one_with_the_legs_set_out(self) -> None:
        _, skins, matrices, worlds, _, out, _ = self.costed.call_args.args
        np.testing.assert_array_equal(skins["was"].points, self.one.points)
        np.testing.assert_array_equal(skins["now"].points, self.made.points)
        np.testing.assert_array_equal(matrices, self.carried[f"{NOW}.set_out"])
        np.testing.assert_array_equal(worlds, self.worlds)
        self.assertAlmostEqual(out, 0.45)

    def test_each_skins_costs_are_its_own_and_the_worst_of_its_frames(self) -> None:
        # Costs that are told apart by skin and by frame: the fourth frame's are the worst, then the others in no order.
        bad, asked = (0.2, 0.9, 0.1, 0.7, 0.3, 0.9, 0.4, 0.9, 0.9), []

        def told(_: Any, some: Any, __: float, job: tuple[Any, ...]) -> dict[str, Any]:
            name, whole, _, world = job
            k = next(k for k, one in enumerate(self.worlds) if np.array_equal(one, world) and (name, k) not in asked)
            asked.append((name, k))
            more = bad[k] + (10.0 if name == "now" else 0.0)
            found = {"hips": [k < 2, name == "now"], "through": [k % 2, 0, 0, int(name == "now")]}
            return found | ({"outside": dict.fromkeys(some[name].bones, more), "far": dict.fromkeys(some[name].bones, 2 * more)} if whole else {})

        with mock.patch.object(tool, "cost", told):
            found = tool.costs(tool.ready(self.one, self.parts), {"was": self.one, "now": self.made}, self.carried[f"{NOW}.set_out"], self.worlds, made.shapes(), 0.45, 1)
        self.assertEqual(asked, [(name, k) for name in ("was", "now") for k in range(9)])
        for name, more in (("was", 0.7), ("now", 10.7)):
            for one in found["bones"][name].values():
                self.assertEqual(one, {"outside": more, "far_m": 2 * more})
        self.assertEqual(found["hip_bones"], {"was": {"R": 2, "L": 0}, "now": {"R": 2, "L": 9}})
        self.assertEqual([found["through"][name]["feet"] for name in ("was", "now")], [0, 9])

    def test_what_is_folded_is_left_untold_where_it_is_not_asked(self) -> None:
        skins = {"now": (self.made.points, self.one.shares)}
        rows = [tool.rows_of(self.parts, skins, ("now", folds, self.carried[f"{NOW}.set_out"][0])) for folds in (True, False)]
        self.assertEqual([np.isnan(row[-1]) for row in rows], [False, True])
        self.assertEqual(rows[0][:-1], rows[1][:-1])

    def test_a_slice_goes_with_the_body(self) -> None:
        skins, middle = {"now": (self.made.points, self.one.shares)}, tool.ready(self.one, self.parts).middle
        still = self.carried[f"{NOW}.set_out"][0]
        away = np.array(still)
        away[:, :3, 3] += [0.75, 0.5, -0.25]
        # A grid whose lines keep clear of the boxes' own sides.
        one, two = (tool.sliced(self.parts, skins, middle + [0.013, 0.0, 0.017], 0.063, 0.071, ("now", matrices)) for matrices in (still, away))
        self.assertTrue((one > 0).any())
        np.testing.assert_array_equal(one, two)

    def test_the_hip_bones_are_asked_where_the_walk_has_them(self) -> None:
        # One hip bone reaches down into the right shank's box where the leg hangs straight, and out of it as the leg swings.
        shapes = made.shapes()
        pelvis = self.one.order.index(worn.PELVIS)
        there = self.worlds[0][self.one.order.index(worn.LEGS["R"]["shin"])][:3, 3] + [0.0, 0.0, 0.45]
        name = f"shape.{worn.HIPS[0]}.corners"
        shapes[name] = np.vstack([shapes[name], skin.shifted(np.zeros(3))[:3, :3] @ (np.linalg.inv(self.worlds[0][pelvis]) @ [*(there - [0.0, 0.2, 0.0]), 1.0])[:3]])
        found = tool.costs(tool.ready(self.one, self.parts), {"was": self.one}, self.carried[f"{NOW}.set_out"], self.worlds, shapes, 0.45, 1)["hip_bones"]["was"]
        self.assertEqual(found["L"], 0)
        self.assertTrue(0 < found["R"] <= len(self.worlds), found)

    def test_what_the_whole_skin_holds_and_how_far_it_is_pulled(self) -> None:
        whole = self.found["whole"]
        for name, one in (("was", self.one), ("legs", self.even), ("now", self.made)):
            self.assertEqual(whole["holds_m3"][name], clear.volume(one.points, one.faces))
        self.assertLess(whole["holds_m3"]["now"], whole["holds_m3"]["was"])
        size = np.linalg.norm(np.cross(*(self.one.points[self.one.faces[:, k]] - self.one.points[self.one.faces[:, 0]] for k in (1, 2))), axis=1) / 2
        moved = (np.abs(self.made.points - self.one.points).max(axis=1) > 1e-3)[self.one.faces].any(axis=1)
        self.assertAlmostEqual(whole["moved_m2"], float(size[moved].sum()))
        self.assertAlmostEqual(whole["of_m2"], float(size.sum()))
        self.assertTrue(0 < whole["moved_m2"] < whole["of_m2"])
        self.assertTrue(0 < whole["shortest"] < 1 < whole["longest"])
        # How far each triangle is pulled and squeezed, by the turn that lays its two sides at rest on its two sides now.
        ends = []
        for face in self.one.faces:
            rest, now = ((points[face[1:]] - points[face[0]]).T for points in (self.one.points, self.made.points))
            ends.append(np.linalg.svd(now @ np.linalg.pinv(rest), compute_uv=False)[:2])
        most, least = np.array(ends).T
        self.assertAlmostEqual(whole["longest"], most.max())
        self.assertAlmostEqual(whole["shortest"], least.min())
        self.assertAlmostEqual(whole["pulled"], float(size[most > tool.PULLED].sum() / size.sum()))
        self.assertAlmostEqual(whole["squeezed"], float(size[least < 1 / tool.PULLED].sum() / size.sum()))
        self.assertNotAlmostEqual(whole["pulled"], whole["squeezed"], places=3)
        self.assertEqual((whole["pulled"], whole["squeezed"]), stretch.shares(self.one.points, self.made.points, self.one.faces, 1.1))

    def test_the_slices_and_the_film_are_of_the_skin_and_the_frame_they_say(self) -> None:
        walk = self.carried[f"{NOW}.set_out"]
        for name, one in (("was", self.one), ("legs", self.even), ("now", self.made)):
            np.testing.assert_array_equal(self.shown[f"{name}.slice"], tool.sliced(self.parts, {name: (one.points, one.shares)}, tool.ready(self.one, self.parts).middle, 0.05, 0.05, (name, walk[self.frame - 1])))
        self.assertTrue((self.shown["was.slice"] == 3).any())
        self.assertFalse((self.shown["now.slice"] == 3).any())
        middle = tool.ready(self.one, self.parts).middle
        for name, one in (("was", self.one), ("now", self.made)):
            film = self.shown[f"{name}.film"]
            self.assertEqual((len(film), film.dtype), (len(walk), np.uint8))
            for k in (0, 3, 8):
                np.testing.assert_array_equal(film[k], tool.sliced(self.parts, {name: (one.points, one.shares)}, middle, 0.05, 0.1, (name, walk[k])))


class Ran(unittest.TestCase):
    """The tool from its files to its table and back."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.adult, cls.film = other.bellied(), other.film()
        raw = worn.hung(cls.adult, cls.film, cls.film, tool.NAMES[WAS])
        cls.done = {**rounded.rounded_by(cls.adult, raw), "study_sha256": np.array("made up")}
        cls.one = before.rounded(raw, cls.done)
        cls.own = go.own_shares(cls.adult, raw, cls.done)
        cls.carried = other.carried(cls.one, cls.film)
        cls.kept = {f"{tool.NAMES[name]}.{case}.carried": cls.carried[f"{name}.{case}"] for name in tool.WALKS for case in tool.CASES}
        cls.kept |= {"marked": cls.film["marked"], "study_sha256": np.array("made up")}
        row = {"frames": 9, "sunk": 7, "deep_m": [0.01, 0.0734], "deepest_frame": 4}
        cls.told = {
            "version": "v26",
            "source": {"poses_sha256": str(cls.film["marked"]), "leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "tables": {}},
            "walks": {name: {"said": name} for name in tool.WALKS},
            "sunk": {case: dict.fromkeys(tool.WALKS, row) for case in tool.CASES},
            "folded": {WAS: [0.1, 0.2], NOW: [0.3, 0.4], "straight": [0.5, 0.6]},
            "slice": {"above_the_belly_m": 0.25},
        }
        now = {**row, "sunk": 2, "deep_m": [0.0, 0.0123456789]}
        cls.studied = ({"belly": {"drawn_in_m": 0.0567}, "sunk": {"legs": {}, "now": {"set_out": {NOW: now}}}, "folded": {WAS: [0.0, 0.1]}}, {"points": cls.one.points, "now.slice": np.zeros((2, 2), dtype=np.uint8)})
        for name, held in (("adult", cls.adult), ("round", cls.done), ("poses", cls.film), ("kept", cls.kept)):
            np.savez(cls.folder / f"{name}.npz", **held)

    def ran(self, *more: str, **swapped: Any) -> str:
        (self.folder / "told.json").write_text(json.dumps({**self.told, **swapped}), encoding="utf-8")
        files = {"adult": "adult.npz", "round": "round.npz", "poses": "poses.npz", "kept": "kept.npz", "told": "told.json", "out": "out/table.json", "mended": "made/mended.npz"}
        said = io.StringIO()
        with mock.patch.object(tool, "study", side_effect=lambda *_: ({key: dict(item) for key, item in self.studied[0].items()}, self.studied[1])) as studied, contextlib.redirect_stdout(said):
            tool.main([*(f"--{name}={self.folder / file}" for name, file in files.items()), "--jobs=1", *more])
        one, parts, matrices, worlds, straight, own, _, cut, jobs = studied.call_args.args
        np.testing.assert_array_equal(one.points, self.one.points)
        self.assertEqual((parts.tail, cut, jobs), (other.TAIL, (0.25, 4), 1))
        self.assertEqual({key: item.tolist() for key, item in matrices.items()}, {key: item.tolist() for key, item in self.carried.items()})
        np.testing.assert_array_equal(worlds, last.tool.strides(self.film)[tool.NAMES[NOW]].worlds)
        np.testing.assert_array_equal(straight, worn.straight(self.film, tool.NAMES[WAS]))
        np.testing.assert_array_equal(own[0], self.own)
        self.assertEqual(own[0].shape, (len(self.one.points), len(self.adult["bones"])))
        self.assertEqual(list(own[1]), ["still"])
        return said.getvalue()

    def test_it_writes_what_it_finds_agrees_with_it_and_sees_a_change(self) -> None:
        self.assertIn("in the belly in 7 of 9 frames, 7.3 cm deep at the most, and is now in 2, 1.2 cm deep; the belly was drawn in by 5.7 cm", self.ran())
        text = (self.folder / "out" / "table.json").read_text(encoding="utf-8")
        table = json.loads(text)
        self.assertEqual((table["version"], table["about"], table["walks"]), ("bones-v27", tool.ABOUT, self.told["walks"]))
        self.assertEqual(table["source"], {"leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "poses_sha256": str(self.film["marked"]), "tables": {"told": "v26"}})
        self.assertEqual(table["sunk"], json.loads(dump(tidy({"was": self.told["sunk"], **self.studied[0]["sunk"]}, worn.WRITTEN))))
        self.assertEqual(table["folded"], {"was": {WAS: [0.1, 0.2], NOW: [0.3, 0.4]}, "now": {WAS: [0.0, 0.1]}})
        with np.load(self.folder / "made" / "mended.npz", allow_pickle=False) as held:
            self.assertEqual((str(held["marked"]), str(held["study_sha256"])), (str(self.film["marked"]), "made up"))
            np.testing.assert_array_equal(held["points"], self.one.points)
            self.assertEqual(set(held.files), {*self.studied[1], "marked", "study_sha256"})
        (self.folder / "made" / "mended.npz").unlink()
        self.assertIn("agrees with table.json", self.ran("--verify"))
        self.assertFalse((self.folder / "made" / "mended.npz").exists())
        self.assertEqual((self.folder / "out" / "table.json").read_text(encoding="utf-8"), text)
        table["belly"]["drawn_in_m"] += 1e-4
        (self.folder / "out" / "table.json").write_text(json.dumps(table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not what was found: belly.drawn_in_m"):
            self.ran("--verify")

    def test_what_was_made_from_other_files_is_refused(self) -> None:
        for key, item, said in (("poses_sha256", "other", "not the ones the saved table"), ("adult", {"sha256": "other"}, "not the one Bones V26 asked")):
            with self.subTest(key), self.assertRaisesRegex(SystemExit, said):
                self.ran(source={**self.told["source"], key: item})
        for name, key, said in (("poses", "marked", "not the ones"), ("kept", "marked", "not the ones"), ("adult", "study_sha256", "not the one Bones"), ("round", "study_sha256", "not the one Bones"), ("kept", "study_sha256", "not the one Bones")):
            path = self.folder / f"{name}.npz"
            whole = path.read_bytes()
            np.savez(path, **{**tool.walks.held(path), key: np.array("other")})
            try:
                with self.subTest(file=name, what=key), self.assertRaisesRegex(SystemExit, said):
                    self.ran()
            finally:
                path.write_bytes(whole)


if __name__ == "__main__":
    unittest.main()
