"""What a leg's skin does to the belly, on boxes whose answers can be written out by hand and on the made-up bones and skin the skin's own tests use. No deposit and no study is read.

The made-up animal's belly is let down past its knees, so that the upper end
of each shank's box is in it once it is hung on the made-up bones, and not on
the made-up rig, whose knees are lower.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_go_over as tool
import bones_new_walk as before
import bones_skin as worn
import test_bones_fall_skin as last
import test_bones_new_walk as other
import test_bones_skin as made
from bones import skin, walks
from bones.table import dump, tidy

WAS, NOW = tool.WALKS
# How low the made-up belly hangs on the made-up rig, whose hips are at 3.6 m, and on the bones, on which the same rule puts them at 3.1.
BELLY = 2.5
LOW = BELLY - 0.5
# The upper end of a shank's box on the bones, whose knee is at 2 m, and half its width.
TOP, HALF = 2.0 + made.PAST, made.WIDE
TAIL = -0.5
# Half the made-up belly's width, which leaves room for the legs set out beside its middle.
BROAD = 0.8
# How much farther out the shanks of the new walk are, where the last study has them out of any belly's way.
MORE = 0.1


def pieces(*boxes: Any) -> tuple[np.ndarray, list[np.ndarray]]:
    """Boxes as one list of points, and the triangles of each."""
    points, faces = [], []
    for low, high in boxes:
        corners, sides = made.box(low, high)
        faces.append(sides + 8 * len(points))
        points.append(corners)
    return np.vstack(points), faces


def fine(points: np.ndarray, faces: np.ndarray, times: int) -> tuple[np.ndarray, np.ndarray]:
    """The same surface with every triangle cut into four, so many times over, each point there once."""
    for _ in range(times):
        a, b, c = (points[faces[:, k]] for k in range(3))
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        points = np.stack([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], axis=1).reshape(-1, 3)
        first, faces = skin.welded(points, np.arange(len(points)).reshape(-1, 3))
        points = points[first]
    return points, faces


def bellied() -> dict[str, Any]:
    """The made-up adult with its belly let down, a tail bone that holds nothing, and one corner of its back held by the right thigh, which leaves a hole in the body's own skin."""
    out = made.adult()
    points = np.array(out["points"])
    points[:8, 1] = np.where(points[:8, 1] < 4.0, BELLY, points[:8, 1])
    points[:8, 2] = np.sign(points[:8, 2]) * BROAD
    names = [str(name) for name in out["bones"]]
    shares = np.pad(out["shares"], ((0, 0), (0, 1)))
    corner = int(np.flatnonzero((points[:8] == [-1.0, 4.4, BROAD]).all(axis=1))[0])
    shares[corner] = 0.0
    shares[corner, names.index("DEF-thigh.R")] = 1.0
    clip = np.concatenate([out["clip.still"], np.tile(np.eye(4), (2, 1, 1, 1))], axis=1)
    more = {"bones": np.array([*names, tool.TAIL]), "heads": np.vstack([out["heads"], [TAIL, 3.6, 0.0]]), "tails": np.vstack([out["tails"], [TAIL - 1.0, 3.6, 0.0]])}
    return {**out, **more, "points": points, "shares": shares, "clip.still": clip}


def film() -> dict[str, Any]:
    with mock.patch.dict(last.OUT, {tool.NAMES[NOW]: MORE}):
        out = last.film()
    for name in out["walks"]:
        out[f"{name}.by"] = np.array([[0.0, 0.0, 0.1], [1.0, 0.0, -0.2]])
    return out


def carried(one: worn.Hung, held: dict[str, Any]) -> dict[str, np.ndarray]:
    """Every frame of both made-up walks as the last study keeps its matrices, by the names this one gives them."""
    out = (one.hips[0] - one.hips[1]) / 2
    return {f"{name}.{case}": np.array([one.carried(world, by) for world in last.tool.strides(held)[tool.NAMES[name]].worlds]) for name in tool.WALKS for case, by in zip(tool.CASES, (0.0, out), strict=True)}


class Sunk(unittest.TestCase):
    """A body 4 m long, 2 m high and 1 m wide, its underside at 1 m, and boxes standing in it from below."""

    def parts(self, *legs: Any, tail: float = -1.0) -> tuple[tool.Parts, np.ndarray]:
        points, faces = pieces(((-2.0, 1.0, -0.5), (2.0, 3.0, 0.5)), *legs)
        body_points, body = fine(points[:8], faces[0], 4)
        points = np.vstack([body_points, points[8:]])
        low = np.vstack([one - 8 + len(body_points) for one in faces[1:]])
        none = np.empty((0, 3), dtype=np.int64)
        return tool.Parts(low, low, body, none, [], points[body].mean(axis=1)[:, 0], tail, np.vstack([body, low])), points

    def test_what_stands_in_the_belly_and_what_in_the_tail(self) -> None:
        # One leg 0.2 m up in the belly, 0.4 by 0.2 across, and one 0.1 m up under the tail, 0.2 by 0.2.
        parts, points = self.parts(((0.8, 0.0, -0.1), (1.2, 1.2, 0.1)), ((-1.6, 0.0, -0.1), (-1.4, 1.1, 0.1)))
        belly, tail, deep, first, end = tool.sunk(parts, points)
        self.assertAlmostEqual(belly, 0.08)
        self.assertAlmostEqual(tail, 0.04)
        self.assertAlmostEqual(deep, 0.2)
        # Where the nearest of the body's own triangles lie, which are a sixteenth of the body long.
        self.assertAlmostEqual(first, -1.5, delta=0.25)
        self.assertAlmostEqual(end, 1.0, delta=0.25)

    def test_nothing_is_sunk_in_a_belly_the_legs_stand_under_or_beside(self) -> None:
        for leg in (((0.8, 0.0, -0.1), (1.2, 0.9, 0.1)), ((0.8, 0.0, 0.6), (1.2, 1.5, 0.8)), ((2.1, 0.0, -0.1), (2.4, 1.5, 0.1))):
            found = tool.sunk(*self.parts(leg))
            self.assertEqual(found[:3], (0.0, 0.0, 0.0))
            self.assertTrue(np.isnan(found[3]) and np.isnan(found[4]))

    def test_a_hole_in_the_body_is_closed_before_it_is_asked(self) -> None:
        parts, points = self.parts(((0.8, 0.0, -0.1), (1.2, 1.2, 0.1)))
        # One of its three pairs of sides is gone after another, each first on the one hand and then on the other: but for the underside, which the depth is told from.
        for axis, at in ((0, -2.0), (0, 2.0), (1, 3.0), (2, -0.5), (2, 0.5)):
            whole = np.abs(points[parts.body].mean(axis=1)[:, axis] - at) > 1e-9
            lids, rims = skin.lids(parts.body[whole], len(points))
            self.assertEqual(len(rims), 1)
            opened = dataclasses.replace(parts, body=parts.body[whole], lids=lids, rims=rims, ahead=parts.ahead[whole])
            with self.subTest(axis=axis, at=at):
                self.assertAlmostEqual(tool.sunk(opened, points)[0], 0.08)

    def test_a_leg_in_the_other_leg_is_not_in_the_belly(self) -> None:
        # The body has a second piece that reaches the ground, so that the two legs that cross under its belly are within its height.
        parts, points = self.parts(((0.8, 0.0, -0.1), (1.2, 0.9, 0.1)), ((0.9, 0.2, -0.2), (1.1, 0.7, 0.2)))
        more, sides = made.box((3.0, 0.0, -0.5), (4.0, 3.0, 0.5))
        body = np.vstack([parts.body, sides + len(points)])
        ahead = np.concatenate([parts.ahead, np.full(12, 3.5)])
        self.assertEqual(tool.sunk(dataclasses.replace(parts, body=body, ahead=ahead, whole=np.vstack([body, parts.low])), np.vstack([points, more]))[:3], (0.0, 0.0, 0.0))

    def test_the_deepest_is_found_among_many_that_are_not(self) -> None:
        shallow = [((-1.8 + 0.3 * k, 0.0, -0.1), (-1.7 + 0.3 * k, 1.01, 0.1)) for k in range(8)]
        parts, points = self.parts(*shallow, ((1.0, 0.0, -0.1), (1.2, 1.3, 0.1)))
        with mock.patch.object(tool, "DEEPEST", 2):
            self.assertAlmostEqual(tool.sunk(parts, points)[2], 0.3)

    def test_what_of_the_thighs_is_folded_in(self) -> None:
        # Of a box 1.2 m high and 0.4 by 0.2 across its upper end is in the body, and its own inside does not count.
        parts, points = self.parts(((0.8, 0.0, -0.1), (1.2, 1.2, 0.1)))
        self.assertAlmostEqual(tool.folded(dataclasses.replace(parts, low=parts.body), points), 0.08 / (2 * 0.08 + 2 * 1.2 * 0.6))
        parts, points = self.parts(((0.8, 0.0, -0.1), (1.2, 0.9, 0.1)))
        self.assertEqual(tool.folded(parts, points), 0.0)


class Told(unittest.TestCase):
    def test_what_a_walks_frames_come_to(self) -> None:
        nothing = [0.0, 0.0, 0.0, np.nan, np.nan]
        rows = np.array([nothing, [0.3, 0.0, 0.10, -0.2, 0.5], [0.1, 0.4, 0.30, -0.9, 0.4], [0.0, 0.1, 0.05, -1.1, -1.0], [0.7, 0.0, 0.2, 0.0, 0.7]])
        found = tool.told(rows)
        self.assertEqual((found["frames"], found["sunk"], found["belly"], found["tail"], found["deepest_frame"]), (5, 4, 3, 2, 3))
        np.testing.assert_allclose(found["area_m2"], [0.3, 0.7])
        np.testing.assert_allclose(found["deep_m"], [0.1, 0.3])
        self.assertEqual(found["from_to_m"], [-1.1, 0.7])
        found = tool.told(np.array([nothing, nothing]))
        self.assertEqual((found["frames"], found["sunk"], found["deepest_frame"], found["from_to_m"], found["deep_m"]), (2, 0, None, None, [0.0, 0.0]))


class Studied(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adult, cls.film = bellied(), film()
        cls.one = worn.hung(cls.adult, cls.film, cls.film, tool.NAMES[WAS])
        first, _ = skin.welded(cls.adult["points"], cls.adult["faces"])
        cls.own = (cls.one.points, cls.adult["shares"][first])
        cls.carried = carried(cls.one, cls.film)
        cls.straight = worn.straight(cls.film, tool.NAMES[WAS])
        with mock.patch.multiple(tool, FINE=0.05):
            cls.found, cls.shown = tool.study(cls.one, cls.own, {"still": cls.adult["clip.still"]}, cls.carried, cls.straight, TAIL)
        cls.parts = tool.parted(cls.one, TAIL)

    def test_the_skin_is_sorted_and_the_bodys_own_is_closed(self) -> None:
        # A shank, a metatarsus and toes, and the small boxes of the knee and the first toe, on each side.
        self.assertEqual(len(self.parts.low), 2 * 5 * 12)
        self.assertEqual(len(self.parts.thighs), 2 * 2 * 12)
        # The corner the thigh holds takes four of the body's twelve triangles with it.
        self.assertEqual((len(self.parts.body), skin.unmatched(self.parts.body), len(self.parts.lids)), (8, 4, 4))
        self.assertEqual(skin.unmatched(np.vstack([self.parts.body, self.parts.lids])), 0)
        self.assertEqual(len(self.parts.rims), 1)
        # The hips of the rig are at nought.
        self.assertEqual(self.parts.tail, TAIL)
        np.testing.assert_allclose(self.parts.ahead, self.one.points[self.parts.body].mean(axis=1)[:, 0])

    def test_how_far_ahead_is_told_from_the_rigs_own_hips(self) -> None:
        own = {side: joints + [0.1, 0.0, 0.0] for side, joints in self.one.own.items()}
        moved = tool.parted(dataclasses.replace(self.one, own=own), TAIL)
        self.assertAlmostEqual(moved.tail, TAIL - 0.1)
        np.testing.assert_allclose(moved.ahead, self.parts.ahead - 0.1)

    def test_a_straight_leg_has_the_upper_end_of_its_shank_in_the_belly(self) -> None:
        found = self.found["sunk"]["as_scanned"]["straight"]
        # Two ends of 0.38 by 0.38 m, and the upper halves of two small boxes about the knees, 0.04 m each way.
        self.assertAlmostEqual(found["area_m2"][0], 2 * ((2 * HALF) ** 2 + 3 * 0.04**2))
        self.assertAlmostEqual(found["deep_m"][1], TOP - LOW, delta=1e-6)
        self.assertEqual((found["frames"], found["belly"], found["tail"]), (1, 1, 0))

    def test_every_frame_of_each_walk_and_case_is_asked(self) -> None:
        for name in tool.WALKS:
            for case in tool.CASES:
                rows = np.array([tool.asked(self.parts, self.one.points, self.one.shares, matrices) for matrices in self.carried[f"{name}.{case}"]])
                with self.subTest(walk=name, case=case):
                    self.assertEqual(self.found["sunk"][case][name], tool.told(rows))
                    np.testing.assert_array_equal(self.shown[f"{name}.{case}.deep"], rows[:, 2])
                    self.assertEqual(self.found["sunk"][case][name]["frames"], len(last.THERE_AND_BACK))
                    if case == "set_out":
                        self.assertEqual(self.found["folded"][name], [float(np.median(rows[:, 5])), float(rows[:, 5].max())])
        for case, by in zip(tool.CASES, (0.0, 0.45), strict=True):
            row = np.array([tool.asked(self.parts, self.one.points, self.one.shares, self.one.carried(self.straight, by))])
            self.assertEqual(self.found["sunk"][case]["straight"], tool.told(row))
        self.assertEqual(self.found["folded"]["straight"], [float(row[0, 5])] * 2)
        self.assertNotEqual(*(self.found["sunk"]["set_out"][name]["deep_m"] for name in tool.WALKS))

    def test_each_number_is_put_under_its_own_walk_and_case(self) -> None:
        # In place of the skin, where a frame's matrices put the right thigh, which no two of the cases have in one place.
        def thigh(matrices: np.ndarray) -> float:
            return 10.0 + float(matrices[worn.CARRIERS.index("thigh.R"), worn.RIGHT, 3])

        with mock.patch.multiple(tool, FINE=0.2, asked=lambda _parts, _points, _shares, matrices: (1.0, 0.0, thigh(matrices), 0.0, 0.0, 2 * thigh(matrices))):
            found, _ = tool.study(self.one, self.own, {}, self.carried, self.straight, TAIL)
        still = [thigh(self.one.carried(self.straight, by)) for by in (0.0, 0.45)]
        self.assertGreater(still[1] - still[0], 0.4)
        self.assertEqual([found["sunk"][case]["straight"]["deep_m"][0] for case in tool.CASES], still)
        self.assertEqual(found["folded"]["straight"], [2 * still[1]] * 2)
        for name in tool.WALKS:
            for case in tool.CASES:
                self.assertEqual(found["sunk"][case][name]["deep_m"][1], max(thigh(matrices) for matrices in self.carried[f"{name}.{case}"]))
            self.assertEqual(found["folded"][name][1], 2 * found["sunk"]["set_out"][name]["deep_m"][1])

    def test_the_artists_own_clip_is_moved_by_the_artists_own_bones(self) -> None:
        self.assertEqual(self.found["sunk"]["artist"]["still"]["sunk"], 0)
        self.assertEqual(self.found["sunk"]["artist"]["still"]["frames"], 2)
        clip = np.array(self.adult["clip.still"][:1])
        clip[0, [str(name) for name in self.adult["bones"]].index("DEF-shin.R"), 1:3, 3] = 0.6, -0.1
        rows = np.array([tool.asked(self.parts, *self.own, clip[0])])
        self.assertGreater(rows[0, 0], (2 * HALF) ** 2 * 0.9)
        with mock.patch.object(tool, "FINE", 0.1):
            found, _ = tool.study(self.one, self.own, {"up": clip}, self.carried, self.straight, TAIL)
        self.assertEqual((found["sunk"]["artist"]["up"], found["folded"]["artist"]["up"]), (tool.told(rows), [float(rows[0, 5])] * 2))

    def test_where_the_knees_and_the_belly_are(self) -> None:
        bones, rig = (self.found["stand"][name] for name in ("bones", "rig"))
        # The made-up toes' boxes go under their bones. Both heights are told from the lowest skin of a foot.
        under = {}
        for name, points in (("bones", skin.skinned(self.one.points, self.one.shares, self.one.carried(self.straight))), ("rig", self.one.points)):
            under[name] = points[np.unique(self.parts.low)][:, 1].min()
        for side in worn.SIDES:
            self.assertAlmostEqual(bones["hip_out_m"][side], made.WALK_HALF)
            self.assertAlmostEqual(bones["knee_out_m"][side], made.WALK_HALF)
            self.assertAlmostEqual(rig["knee_out_m"][side], 0.6)
            self.assertAlmostEqual(rig["hip_out_m"][side], 0.6)
            self.assertAlmostEqual(bones["knee_up_m"][side], 2.0 - under["bones"])
            self.assertAlmostEqual(rig["knee_up_m"][side], 2.2 - under["rig"])
        self.assertAlmostEqual(bones["belly_up_m"], LOW - under["bones"])
        self.assertAlmostEqual(rig["belly_up_m"], BELLY - under["rig"])
        # A knee that is farther out than the joints above and below it is the one that counts.
        own = {side: joints + [[0.0, 0.0, 0.05 * sign * (k == 1)] for k in range(len(joints))] for (side, joints), sign in zip(self.one.own.items(), (1.0, -1.0), strict=True)}
        found = tool.stand(dataclasses.replace(self.one, own=own), self.parts, self.straight)["rig"]
        self.assertAlmostEqual(found["knee_out_m"]["R"], 0.65)
        self.assertAlmostEqual(found["hip_out_m"]["R"], 0.6)

    def test_the_slices_are_cut_where_the_new_walks_legs_are_deepest(self) -> None:
        level = self.found["slice"]["above_the_belly_m"]
        # The old walk's legs lift as high at that frame, and are nowhere near the body's sides.
        self.assertTrue(0.0 < level < self.found["sunk"]["set_out"][WAS]["deep_m"][1])
        for name in (*tool.WALKS, "artist"):
            whole, body = self.shown[f"{name}.slice.whole"], self.shown[f"{name}.slice.body"]
            self.assertEqual((whole.shape, body.shape), ((54, 38), (54, 38)))
            # The body is a box 1.6 m wide that goes 1 m ahead of the hips and 1 m behind, and the picture starts 1.2 m behind them and 0.95 m to the left. A corner of its back is the thigh's, which this level is far under.
            ahead, right = np.argwhere(body).T * 0.05 + [[-1.2], [-0.95]]
            if name == "artist":
                np.testing.assert_allclose([ahead.min(), ahead.max(), right.min(), right.max()], [-1.0, 1.0, -BROAD, BROAD], atol=0.051)
                self.assertAlmostEqual(body.mean(), 2.0 * 2 * BROAD / (2.7 * 1.9), delta=0.06)
            # The legs are 0.6 m to each side of its middle and 0.38 m wide, so they are in it from 0.41 m on, and only the new walk's shanks go past its side.
            # The hole's lid cuts the body short at its hind end, which is left out.
            cells = np.arange(54)[:, None] * 0.05 - 1.2 > -0.85
            within, past = (np.argwhere(legs & cells)[:, 1] * 0.05 - 0.95 for legs in ((whole > 1) & body, (whole > 0) & ~body))
            for side in (-1, 1):
                np.testing.assert_allclose([(side * within[within * side > 0]).min(), (side * within[within * side > 0]).max()], [0.41, BROAD], atol=0.06)
                # A row of the picture's points lies on the body's very side, where the last digit says whether they are in it, and that is not the same on every machine. Only those beyond it are asked.
                self.assertEqual(bool((past * side > BROAD + 0.025).any()), name == NOW, name)

    def test_the_deepest_frame_is_the_one_cut(self) -> None:
        deepest = {name: self.carried[f"{name}.set_out"][self.found["sunk"]["set_out"][name]["deepest_frame"] - 1] for name in tool.WALKS}
        with mock.patch.object(tool, "FINE", 0.05):
            level, cut = tool.slices(self.one, self.parts, deepest)
        self.assertEqual(level, self.found["slice"]["above_the_belly_m"])
        for key, item in cut.items():
            np.testing.assert_array_equal(self.shown[key], item)
        self.assertGreater(self.found["sunk"]["set_out"][NOW]["deepest_frame"], 1)
        first = {name: self.carried[f"{name}.set_out"][0] for name in tool.WALKS}
        with mock.patch.object(tool, "FINE", 0.2):
            # The level is the new walk's to say.
            self.assertEqual(tool.slices(self.one, self.parts, {**deepest, WAS: first[WAS]})[0], level)
            self.assertNotEqual(tool.slices(self.one, self.parts, {**deepest, NOW: first[NOW]})[0], level)
            # With the leg straight, the end of the shank's box is 0.12 m up in the belly, the top of the knee's small one 0.02 and the middles of its sides' upper triangles a third of that, but for the knee's small box being turned a little.
            level, _ = tool.slices(self.one, self.parts, dict.fromkeys(tool.WALKS, self.one.carried(self.straight)))
        end, small = (2 * HALF) ** 2, 0.04**2
        self.assertAlmostEqual(level or 0.0, (end * (TOP - LOW) + small * 0.02 + 2 * small * 0.02 / 3) / (end + 3 * small), delta=1e-5)

    def test_a_slice_is_cut_as_high_as_it_is_asked(self) -> None:
        # The body goes from 2.5 m to 4.4.
        with mock.patch.object(tool, "FINE", 0.2):
            for level, there in ((-0.1, False), (0.1, True), (1.0, True), (2.0, False)):
                self.assertEqual(bool(tool.slice_of(self.parts, self.one.points, np.zeros(3), level)["body"].any()), there, level)

    def test_no_slice_is_cut_where_no_leg_is_in_the_belly(self) -> None:
        away = {name: self.one.carried(self.straight, 2.0) for name in tool.WALKS}
        self.assertEqual(tool.slices(self.one, self.parts, away), (None, {}))

    def test_a_body_its_lids_do_not_close_is_refused(self) -> None:
        with mock.patch.object(skin, "lids", return_value=(np.empty((0, 3), dtype=np.int64), [])), self.assertRaisesRegex(SystemExit, "not closed by its lids"):
            tool.parted(self.one, TAIL)


class Ran(unittest.TestCase):
    """The tool from its files to its table and back."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.adult, cls.film = bellied(), film()
        raw = worn.hung(cls.adult, cls.film, cls.film, tool.NAMES[WAS])
        cls.done = {**other.rounded_by(cls.adult, raw), "study_sha256": np.array("made up")}
        one = before.rounded(raw, cls.done)
        cls.counted = (len(one.points), len(one.faces))
        cls.carried = carried(one, cls.film)
        with mock.patch.object(tool, "FINE", 0.1):
            cls.studied = tool.study(raw, (raw.points, cls.adult["shares"][skin.welded(cls.adult["points"], cls.adult["faces"])[0]]), {}, carried(raw, cls.film), worn.straight(cls.film, tool.NAMES[WAS]), TAIL)
        cls.kept = {f"{tool.NAMES[name]}.{case}.carried": cls.carried[f"{name}.{case}"] for name in tool.WALKS for case in tool.CASES}
        cls.kept |= {"marked": cls.film["marked"], "study_sha256": np.array("made up")}
        source = {"poses_sha256": str(cls.film["marked"])}
        cls.tables = {
            "fell": {"version": "v24", "source": source, "walks": {name: {"step_m": k + 1.0, "steps_a_second": k + 0.5} for k, name in enumerate(last.tool.WALKS)}},
            "told": {"version": "v25", "source": {**source, "leg": {"what": "a leg"}, "adult": {"sha256": "made up"}}},
            "moved": {"version": "v22", "tail": {"before": {"inside_m": 3.0}, "now": {"inside_m": 1.0}}},
        }
        for name, held in (("adult", cls.adult), ("round", cls.done), ("poses", cls.film), ("kept", cls.kept)):
            np.savez(cls.folder / f"{name}.npz", **held)

    def ran(self, *more: str, starts: float = MORE + 1e-6, **swapped: Any) -> str:
        for name, table in {**self.tables, **swapped}.items():
            (self.folder / f"{name}.json").write_text(json.dumps(table), encoding="utf-8")
        files = {"adult": "adult.npz", "round": "round.npz", "poses": "poses.npz", "kept": "kept.npz", "fell": "fell.json", "told": "told.json", "moved": "moved.json", "out": "out/table.json", "shown": "shown/shown.npz"}
        said = io.StringIO()
        with (
            mock.patch.object(tool, "study", side_effect=lambda *_: (dict(self.studied[0]), self.studied[1])) as studied,
            mock.patch.object(before, "tail_on", return_value={"inside_m": 2.0}) as tail,
            mock.patch.object(tool, "ProcessPoolExecutor", ThreadPoolExecutor),
            mock.patch.object(tool, "STARTS", starts),
            contextlib.redirect_stdout(said),
        ):
            tool.main([*(f"--{name}={self.folder / file}" for name, file in files.items()), "--jobs=1", *more])
        one, own, clips, matrices, straight, begins, jobs = studied.call_args.args
        self.assertEqual((len(one.points), len(one.faces), len(own[0]), own[1].shape), (*self.counted, self.counted[0], (self.counted[0], len(self.adult["bones"]))))
        self.assertEqual((list(clips), begins, jobs), (["still"], TAIL, 1))
        self.assertEqual({key: item.tolist() for key, item in matrices.items()}, {key: item.tolist() for key, item in self.carried.items()})
        np.testing.assert_array_equal(straight, worn.straight(self.film, tool.NAMES[WAS]))
        # The tail is asked of the new walk, whose weight goes 0.3 m from side to side.
        self.assertEqual(tail.call_args.args[0], walks.KEEPS_GOING)
        self.assertAlmostEqual(tail.call_args.args[1]["carried_m"], 0.3)
        return said.getvalue()

    def test_it_writes_what_it_finds_agrees_with_it_and_sees_a_change(self) -> None:
        said = self.ran()
        was, now = (self.studied[0]["sunk"]["as_scanned"][name] for name in tool.WALKS)
        self.assertIn(f"in {was['sunk']} of 9 frames as it walked and in {now['sunk']} now, {100 * was['deep_m'][1]:.1f} cm deep at the most and now {100 * now['deep_m'][1]:.1f}", said)
        text = (self.folder / "out" / "table.json").read_text(encoding="utf-8")
        table = json.loads(text)
        self.assertEqual((table["version"], table["about"]), ("bones-v26", tool.ABOUT))
        self.assertEqual(table["source"], {"leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "poses_sha256": str(self.film["marked"]), "tables": {"fell": "v24", "told": "v25", "moved": "v22"}})
        self.assertEqual(table["walks"][WAS], {"said": "let_out", "study": "bones-v21", "name": "own.under", "step_m": 1.0, "steps_a_second": 0.5})
        self.assertEqual(table["walks"][NOW], {"said": "keeps_going", "study": "bones-v24", "name": "strides", "step_m": 3.0, "steps_a_second": 2.5})
        self.assertEqual(table["sunk"], json.loads(dump(tidy(self.studied[0]["sunk"], worn.WRITTEN))))
        self.assertEqual((table["tail"][WAS], table["tail"][NOW]), ({"inside_m": 1.0}, {"inside_m": 2.0}))
        self.assertAlmostEqual(table["tail"]["starts_m"], MORE)
        with np.load(self.folder / "shown" / "shown.npz", allow_pickle=False) as held:
            self.assertEqual((str(held["marked"]), str(held["study_sha256"])), (str(self.film["marked"]), "made up"))
            self.assertEqual(set(held.files), {*self.studied[1], "marked", "study_sha256"})
        (self.folder / "shown" / "shown.npz").unlink()
        self.assertIn("agrees with table.json", self.ran("--verify"))
        self.assertFalse((self.folder / "shown" / "shown.npz").exists())
        self.assertEqual((self.folder / "out" / "table.json").read_text(encoding="utf-8"), text)
        table["folded"][NOW][1] += 1e-3
        (self.folder / "out" / "table.json").write_text(json.dumps(table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not what was found: folded.now.1"):
            self.ran("--verify")

    def test_what_was_made_from_other_files_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "not the ones the saved tables"):
            self.ran(fell={**self.tables["fell"], "source": {"poses_sha256": "other"}})
        for key, item, said in (("poses_sha256", "other", "not the ones the saved tables"), ("adult", {"sha256": "other"}, "not the one Bones V25 hung")):
            with self.subTest(key), self.assertRaisesRegex(SystemExit, said):
                self.ran(told={**self.tables["told"], "source": {**self.tables["told"]["source"], key: item}})

    def test_arrays_of_another_walk_or_another_skin_are_refused(self) -> None:
        moved = np.array(self.film["likeliest.world"])
        moved[3, 2, 0, 3] += 1e-9
        for name, key, item, said in (
            ("poses", "likeliest.world", moved, "not the ones the saved tables"),
            ("poses", "marked", np.array("other"), "not the ones the saved tables"),
            ("kept", "marked", np.array("other"), "not the ones the saved tables"),
            ("adult", "study_sha256", np.array("other"), "not the one Bones V25 hung"),
            ("round", "study_sha256", np.array("other"), "not the one Bones V25 hung"),
            ("kept", "study_sha256", np.array("other"), "not the one Bones V25 hung"),
        ):
            path = self.folder / f"{name}.npz"
            whole = path.read_bytes()
            np.savez(path, **{**walks.held(path), key: item})
            try:
                with self.subTest(file=name, what=key), self.assertRaisesRegex(SystemExit, said):
                    self.ran()
            finally:
                path.write_bytes(whole)

    def test_two_walks_that_start_from_two_poses_are_refused(self) -> None:
        self.assertLess(tool.STARTS, 0.01)
        with self.assertRaisesRegex(SystemExit, "do not start from one pose: a bone is 0.100 m away"):
            self.ran(starts=tool.STARTS)


if __name__ == "__main__":
    unittest.main()
