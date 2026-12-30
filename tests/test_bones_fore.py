"""Where a limb told only its two ends has its middle joint, on limbs worked out by hand, and a made-up scan of a front leg."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_fore as tool
from bones import fore
from bones.simm import Mesh
from bones_fore import Limb, Scanned
from bones_tipped import Step

OUT, BACK, DOWN = np.eye(3)
SIN, COS = 0.5, math.sqrt(0.75)


def limb(animal: str, turn: float, count: int = 21, weight: float = 1.0, name: str = "", way: float = fore.BACK, over: float = 0.0) -> Limb:
    """A step whose far joint goes back along a line under the near one, and whose middle joint is so far round from straight behind."""
    at = np.linspace(-0.4, 0.4, count) + over
    far = np.stack([np.full(count, 0.1), at, np.full(count, 0.6)], axis=1)
    return Limb(animal, name or f"{animal}.1", weight, 0.5, 0.5, np.arange(count), fore.folded(far, 0.5, 0.5, turn, way), far)


class Rings(unittest.TestCase):
    def test_swivel_by_hand(self) -> None:
        far = np.array([0.0, 0.0, 2.0])
        for middle, behind, ahead in (([0, 1, 1], 0, 180), ([1, 0, 1], 90, 90), ([-1, 0, 1], -90, -90), ([1, 1, 1], 45, 135), ([1, -1, 1], 135, 45)):
            for way, wanted in ((fore.BACK, behind), (fore.AHEAD, ahead)):
                got = float(fore.swivel(np.array(middle, dtype=float), far, way))
                self.assertAlmostEqual(abs(got) if abs(wanted) == 180 else got, wanted, places=9, msg=f"{middle} {way}")

    def test_out_is_out_whichever_way_the_far_joint_lies(self) -> None:
        for far in ([0.3, 0.6, 0.7], [0.3, -0.6, 0.7], [-0.3, 0.1, 0.7]):
            for way in (fore.BACK, fore.AHEAD):
                along, first, second = fore.ring(np.array(far), way)
                self.assertGreater(second[0], 0.0)
                self.assertGreater(way * first[1], 0.0)
                np.testing.assert_allclose(np.stack([along, first, second]) @ np.stack([along, first, second]).T, np.eye(3), atol=1e-12)

    def test_folded_by_hand(self) -> None:
        # Bones of three and four across a gap of five: the middle joint is 1.8 along and 2.4 out.
        far = np.array([[0.0, 0.0, 5.0]])
        for turn, way, wanted in ((0.0, fore.BACK, [0, 2.4, 1.8]), (90.0, fore.BACK, [2.4, 0, 1.8]), (0.0, fore.AHEAD, [0, -2.4, 1.8]), (90.0, fore.AHEAD, [2.4, 0, 1.8]), (180.0, fore.BACK, [0, -2.4, 1.8])):
            np.testing.assert_allclose(fore.folded(far, 3.0, 4.0, turn, way)[0], wanted, atol=1e-12)

    def test_a_limb_too_short_is_straight(self) -> None:
        np.testing.assert_allclose(fore.folded(np.array([[0.0, 0.0, 8.0]]), 3.0, 4.0, 70.0)[0], [0, 0, 3.0], atol=1e-12)

    def test_folded_keeps_both_bones_and_its_swivel(self) -> None:
        rng = np.random.default_rng(3)
        far = rng.normal(size=(40, 3))
        far *= rng.uniform(0.3, 0.95, 40)[:, None] / np.linalg.norm(far, axis=1, keepdims=True)
        turn = rng.uniform(-170.0, 170.0, 40)
        for way in (fore.BACK, fore.AHEAD):
            middle = fore.folded(far, 0.45, 0.55, turn, way)
            np.testing.assert_allclose(np.linalg.norm(middle, axis=1), 0.45, atol=1e-9)
            np.testing.assert_allclose(np.linalg.norm(far - middle, axis=1), 0.55, atol=1e-9)
            np.testing.assert_allclose(fore.swivel(middle, far, way), turn, atol=1e-6)

    def test_turns_by_hand(self) -> None:
        # Out, back and down, and what they are as the shoulder's extension, abduction and rotation.
        for middle, lower, wanted in (
            (DOWN, -BACK, (0, 0, 0)),
            (SIN * OUT + COS * DOWN, -BACK, (0, 30, 0)),
            (SIN * BACK + COS * DOWN, SIN * DOWN - COS * BACK, (30, 0, 0)),
            (DOWN, OUT, (0, 0, 90)),
            (DOWN, -OUT - BACK, (0, 0, -45)),
            # How far it is folded is no turn of the shoulder's.
            (DOWN, 0.2 * DOWN - 3.0 * BACK, (0, 0, 0)),
        ):
            np.testing.assert_allclose(fore.turns(middle[None], (middle + lower)[None])[0], wanted, atol=1e-9)
        # A back leg folds its shank back, and hangs at nought with its knee ahead of nothing.
        np.testing.assert_allclose(fore.turns(DOWN[None], (DOWN + BACK)[None], fore.AHEAD)[0], (0, 0, 0), atol=1e-9)
        np.testing.assert_allclose(fore.turns((COS * DOWN - SIN * BACK)[None], (COS * DOWN - SIN * BACK + BACK)[None], fore.AHEAD)[0], (-30, 0, 0), atol=1e-9)

    def test_what_the_three_angles_say_of_the_plane_a_limb_folds_in(self) -> None:
        # Over its far joint a limb only faces another way as its ring turns: it neither swings nor leans.
        far = np.array([[0.0, 0.0, 0.7]])
        for turn in (0.0, 30.0, 90.0, -60.0):
            got = fore.turns(fore.folded(far, 0.5, 0.5, turn), far)[0]
            np.testing.assert_allclose(got, [math.degrees(math.acos(0.7)), 0.0, -turn], atol=1e-9)

    def test_the_rule_finds_the_pose_it_leans_to(self) -> None:
        far = np.array([[0.1, -0.2, 0.7], [0.0, 0.3, 0.6]])
        for way in (fore.BACK, fore.AHEAD):
            for turn in (-60.0, 0.0, 34.0):
                for n in range(2):
                    at = fore.turns(fore.folded(far[n : n + 1], 0.5, 0.5, turn, way), far[n : n + 1], way)[0]
                    self.assertEqual(fore.nearest(far[n : n + 1], 0.5, 0.5, at - 20.0, at + 20.0, way)[0], turn)

    def test_the_rule_weighs_each_angle_by_its_range(self) -> None:
        far = np.array([[0.4, -0.3, 0.5]])
        middles = {turn: fore.turns(fore.folded(far, 0.5, 0.5, turn), far)[0] for turn in (0.0, 60.0)}
        want = np.array([middles[0.0][0], middles[0.0][1], middles[60.0][2]])
        for tight, sooner in (([1.0, 1.0, 1e4], 0.0), ([1e4, 1e4, 1.0], 60.0)):
            half = np.array(tight)
            self.assertAlmostEqual(fore.nearest(far, 0.5, 0.5, want - half, want + half)[0], sooner, delta=2.0)


class Rules(unittest.TestCase):
    def rows(self) -> list[Limb]:
        # The heavier first, so that the order is seen to be made.
        return [limb("c", 40.0, weight=9.0), limb("b", 10.0, weight=2.0), limb("a", 0.0, weight=1.0), limb("a", 0.0, weight=3.0, name="a.2"), limb("a", 0.0, weight=1.2, name="a.3")]

    def test_the_animals_are_in_order_of_weight(self) -> None:
        got = tool.by_animal(self.rows())
        self.assertEqual({name: [one.name for one in rows] for name, rows in got.items()}, {"a": ["a.1", "a.2", "a.3"], "b": ["b.1"], "c": ["c.1"]})
        self.assertEqual(list(got), ["a", "b", "c"])
        # By the middle of its steps and not by the least.
        self.assertEqual(list(tool.by_animal([limb("x", 0.0, weight=one) for one in (1.0, 6.0, 7.0)] + [limb("y", 0.0, weight=5.0)])), ["y", "x"])

    def test_every_rule_on_made_up_elbows(self) -> None:
        rows = self.rows()
        got = tool.ruled(rows, fore.BACK)
        self.assertEqual([round(got["out"][one], 9) for one in "abc"], [0.0, 10.0, 40.0])
        self.assertAlmostEqual(got["straight"]["animals"]["a"], 0.0, places=12)
        far = rows[1]
        for how, name, by, own in (("straight", "b", 0.0, 10.0), ("side", "b", 90.0, 10.0), ("others", "b", 20.0, 10.0), ("others", "a", 25.0, 0.0), ("others", "c", 5.0, 40.0)):
            gone = np.linalg.norm(fore.folded(far.far, 0.5, 0.5, by) - fore.folded(far.far, 0.5, 0.5, own), axis=1) / 0.5
            self.assertAlmostEqual(got[how]["animals"][name], float(np.median(gone)), places=9, msg=f"{how} {name}")
        for how in tool.WAYS:
            self.assertEqual(got[how]["middle"], sorted(got[how]["animals"].values())[1], how)
        self.assertGreater(got["none"]["middle"], got["side"]["middle"])
        # The leg rule is told the others' ranges and never the animal's own.
        turns = tool.turned(tool.by_animal(rows), fore.BACK)
        low, high = tool.ranges(turns, "b")
        want = np.percentile(np.concatenate([turns["a"], turns["c"]]), (2.5, 97.5), axis=0)
        np.testing.assert_allclose([low, high], want)
        by = fore.nearest(far.far, 0.5, 0.5, low, high)
        self.assertAlmostEqual(got["rule"]["animals"]["b"], float(np.median(np.linalg.norm(fore.folded(far.far, 0.5, 0.5, by) - far.middle, axis=1)) / 0.5), places=12)

    def test_the_rule_is_tried_with_more_and_less_left_out(self) -> None:
        rows = self.rows()
        got = tool.ruled(rows, fore.BACK)
        turns = tool.turned(tool.by_animal(rows), fore.BACK)
        self.assertEqual(list(got["left"]), ["0", "1", "5", "10", "25"])
        self.assertGreater(len(set(got["left"].values())), 2)
        for left in (0.0, 25.0):
            off = []
            for name in "abc":
                gone = []
                for one in (row for row in rows if row.animal == name):
                    by = fore.nearest(one.far, 0.5, 0.5, *tool.ranges(turns, name, left))
                    gone.append(np.linalg.norm(fore.folded(one.far, 0.5, 0.5, by) - one.middle, axis=1) / 0.5)
                off.append(float(np.median(np.concatenate(gone))))
            self.assertAlmostEqual(got["left"][f"{left:g}"], sorted(off)[1], places=12)

    def test_no_rule_is_the_middle_of_every_place(self) -> None:
        one = Limb("a", "a", 1.0, 3.0, 4.0, np.arange(1), np.array([[0.0, 2.4, 1.8]]), np.array([[0.0, 0.0, 5.0]]))
        got = tool.ruled([one, limb("b", 0.0), limb("c", 0.0)], fore.BACK)
        # Two places on a ring of 2.4 a quarter of a turn apart are 2.4 roots of two apart, and as many are nearer as are farther.
        self.assertAlmostEqual(got["none"]["animals"]["a"], 2.4 * math.sqrt(2.0) / 3.0, places=9)

    def test_ranges_leave_out_so_much_at_each_end(self) -> None:
        turns = {"a": np.arange(101.0)[:, None] * np.ones(3), "b": np.full((5, 3), 900.0)}
        low, high = tool.ranges(turns, "b")
        np.testing.assert_allclose([low, high], [[2.5] * 3, [97.5] * 3])
        np.testing.assert_allclose(tool.ranges(turns, "b", 0.0), [[0.0] * 3, [100.0] * 3])
        self.assertEqual(tool.ranges(turns, "")[1][0], 900.0)

    def test_knees_are_ruled_the_other_way_about(self) -> None:
        rows = [limb(name, turn, way=fore.AHEAD) for name, turn in (("a", 20.0), ("b", 20.0), ("c", 20.0))]
        got = tool.ruled(rows, fore.AHEAD)
        self.assertAlmostEqual(got["others"]["middle"], 0.0, places=9)
        self.assertAlmostEqual(got["out"]["a"], 20.0, places=9)
        self.assertLess(got["straight"]["middle"], got["side"]["middle"])
        # All three are held alike, so the rule finds them nearly as the others' middle does.
        self.assertLess(got["rule"]["middle"], 0.5 * got["straight"]["middle"])

    def test_a_path_is_the_middle_of_an_animals_steps_moment_by_moment(self) -> None:
        full = limb("a", 0.0)
        part = Limb("a", "p", 1.0, 0.5, 0.5, np.array([0, 3]), full.middle[[0, 3]], full.far[[0, 3]] + [0.2, 0.0, 0.0])
        got = tool.path_of([full, part])
        np.testing.assert_allclose(got[1], full.far[1])
        np.testing.assert_allclose(got[3], full.far[3] + [0.1, 0.0, 0.0])
        gone = tool.path_of([part])
        self.assertEqual(np.flatnonzero(np.isfinite(gone[:, 0])).tolist(), [0, 3])

    def test_a_walk_guessed_from_the_others(self) -> None:
        rows = [limb("a", 0.0), limb("b", 30.0, over=0.05), limb("c", 50.0, over=0.2)]
        got = tool.guessed(rows)
        # Told the middle of the other two's wrists, which is so far from its own, in upper bones half as long as the limb.
        for name, off in (("a", 0.125), ("b", 0.05), ("c", 0.175)):
            self.assertAlmostEqual(got["wrist"]["animals"][name], off / 0.5, places=9)
        self.assertAlmostEqual(got["wrist"]["middle"], 0.25, places=9)
        # Held still at the middle of the path it is off by how far the wrist has gone, half of the time more than so much.
        still = np.median(np.abs(np.linspace(-0.4, 0.4, 21) - 0.125)) / 0.5
        self.assertAlmostEqual(got["still"]["animals"]["a"], still, places=9)
        turns = tool.turned(tool.by_animal(rows), fore.BACK)
        far = rows[0].far + [0.0, 0.125, 0.0]
        by = fore.nearest(far, 0.5, 0.5, *tool.ranges(turns, "a"))
        self.assertGreater(np.abs(by).min(), 5.0)
        self.assertAlmostEqual(got["elbow"]["animals"]["a"], float(np.median(np.linalg.norm(fore.folded(far, 0.5, 0.5, by) - rows[0].middle, axis=1)) / 0.5), places=12)

    def test_what_the_base_is_given(self) -> None:
        rows = [limb("a", 0.0), limb("b", 0.0, over=0.1), limb("c", 20.0, over=0.3)]
        got = tool.based(rows)
        self.assertEqual(got["share"], 0.5)
        np.testing.assert_allclose(got["path"], rows[1].far)
        every = np.concatenate([fore.turns(one.middle, one.far) for one in rows])
        np.testing.assert_allclose([got["low"], got["high"]], np.percentile(every, (2.5, 97.5), axis=0))

    def test_published_steps_as_places(self) -> None:
        angles, bend = np.tile([30.0, -40.0, 0.0], (21, 1)), np.full(21, 90.0)
        angles[4] = math.nan
        steps = [Step("s", "a", "Small", angles, bend, 1.0, 1.0, 1.0), Step("t", "b", "Small", np.full((21, 3), math.nan), bend, 1.0, 1.0, 1.0)]
        got = tool.fronts(steps, {"s": 2.5, "t": 1.0}, 0.4)
        self.assertEqual([(one.animal, one.name, one.weight, one.upper) for one in got], [("a", "s", 2.5, 0.4)])
        self.assertAlmostEqual(got[0].lower, 0.6)
        self.assertEqual(got[0].moments.tolist(), [k for k in range(21) if k != 4])
        np.testing.assert_allclose(np.linalg.norm(got[0].middle, axis=1), 0.4)
        np.testing.assert_allclose(np.linalg.norm(got[0].far - got[0].middle, axis=1), 0.6)
        # Back by the sine of thirty degrees, and as far down as the sine of forty.
        np.testing.assert_allclose(got[0].middle[0, 1:], [0.4 * 0.5, 0.4 * math.sin(math.radians(40.0))], atol=1e-9)

    def test_recorded_steps_as_places(self) -> None:
        joints = np.stack([np.zeros((21, 3)), np.tile([0.0, 0.0, 3.0], (21, 1)), np.tile([0.0, 5.0, 3.0], (21, 1))], axis=1)
        with mock.patch.object(tool.published, "seen", return_value=mock.Mock(upper=3.0, lower=5.0, joints=joints)):
            got = tool.hinds([mock.Mock(animal="a", trial="t", weight=4.0)])[0]
        self.assertEqual((got.animal, got.name, got.weight, got.upper, got.lower), ("a", "t", 4.0, 0.375, 0.625))
        np.testing.assert_allclose([got.middle[7], got.far[7]], [[0, 0, 0.375], [0, 0.625, 0.375]])

    def test_how_well_a_published_angle_puts_a_joint(self) -> None:
        angles, bend = np.tile([0.0, -60.0, 0.0], (21, 1)), np.full(21, 90.0)
        steps = [Step(name, name[0], "Small", angles, bend, 1.0, 1.0, 1.0) for name in ("a1", "b1", "b2", "c1")]
        # The bone sixty degrees below level, and recorded as a tenth and three tenths of itself off that.
        joints = {name: np.stack([np.zeros((21, 3)), np.tile([1.0, off, 2.0 * COS], (21, 1)), np.zeros((21, 3))], axis=1) for name, off in (("a1", 0.2), ("b1", 0.6), ("b2", 0.6))}
        with mock.patch.object(tool.published, "seen", side_effect=lambda one: mock.Mock(upper=2.0, lower=2.0, joints=joints[one.trial])):
            got = tool.seen_off(steps, [mock.Mock(trial=name) for name in joints])
        self.assertEqual(got["steps"], 3)
        self.assertAlmostEqual(got["animals"]["a"], 0.1, places=6)
        self.assertAlmostEqual(got["animals"]["b"], 0.3, places=6)
        self.assertAlmostEqual(got["middle"], 0.2, places=6)

    def test_which_step_is_drawn(self) -> None:
        rows = [limb("a", turn, name=name) for turn, name in ((50.0, "far"), (10.0, "near"), (30.0, "middle"))]
        rows += [limb("a", 29.0, count=20, name="short"), limb("b", 30.0, name="other")]
        self.assertEqual(tool.pictured(rows, "a").name, "middle")
        # Of an even number, the nearer of the two in the middle.
        self.assertEqual(tool.pictured(rows[:2], "a").name, "near")
        with self.assertRaisesRegex(SystemExit, "no step of c has every moment"):
            tool.pictured(rows, "c")


# A made-up scan, the right leg, with its axes as the real one's: the first to the left, the second up and the third to the head.


def sphere(centre: np.ndarray, radius: float) -> np.ndarray:
    n = np.arange(400) + 0.5
    up, round_ = 1.0 - 2.0 * n / 400.0, n * math.pi * (3.0 - math.sqrt(5.0))
    return centre + radius * np.stack([np.sqrt(1.0 - up**2) * np.cos(round_), np.sqrt(1.0 - up**2) * np.sin(round_), up], axis=1)


def tube(centre: np.ndarray, axis: np.ndarray, radius: float, long: float) -> np.ndarray:
    one = np.cross(axis, [0.3, 0.5, 0.81])
    one /= np.linalg.norm(one)
    two = np.cross(axis, one)
    return np.array([centre + at * axis + radius * (math.cos(by) * one + math.sin(by) * two) for at in np.linspace(-long / 2, long / 2, 9) for by in np.linspace(0, 2 * math.pi, 40, endpoint=False)])


def cube(centre: Any, half: float, count: int = 1) -> Mesh:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half + np.asarray(centre, dtype=float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return Mesh(corners, faces * count)


SHOULDER, ELBOW, WRIST = np.array([-40.0, -80.0, 10.0]), np.array([-40.0, -120.0, -20.0]), np.array([-40.0, -150.0, 20.0])
AXIS = np.array([-1.0, 0.0, 0.0])


def boned() -> dict[str, Mesh]:
    """An upper bone of fifty with a ball at its head and a roller at its elbow, a forearm of fifty, and a hand of five fingers pointing ahead."""
    along = (ELBOW - SHOULDER) / 50.0
    shaft = SHOULDER + np.linspace(6.0, 40.0, 60)[:, None] * along
    down = (WRIST - ELBOW) / 50.0
    arm = np.concatenate([ELBOW + at * down + cube([0, 0, 0], 1.0).points for at in np.linspace(5.0, 47.0, 40)])
    meshes = {
        "RHumerus": Mesh(np.concatenate([sphere(SHOULDER, 4.0), shaft, tube(ELBOW, AXIS, 4.0, 16.0)]), [(0, 1, 2)]),
        "RForearm": Mesh(arm, [(0, 1, 2)]),
        "RCarpals": cube(WRIST + 2.0 * down, 1.0),
        "Torso": cube([0, 0, 0], 1.0),
    }
    for n, digit in enumerate(tool.DIGITS, 1):
        side = np.array([-4.0 * (n - 1), 0.0, 0.0])
        meshes[f"RMC{n}"] = Mesh(np.concatenate([WRIST + side + [0, 0, at] + cube([0, 0, 0], 0.5).points for at in (4.0, 9.0, 14.0, 19.5)]), [(0, 1, 2)])
        for m, one in enumerate(tool.DIGITS[digit]):
            # Curled: each finger goes on from its hand bone downward.
            meshes[f"RFD{digit}{one}"] = cube(WRIST + side + [0.0, -3.0 - 5.0 * m, 20.0], 0.5)
    return meshes


class Scans(unittest.TestCase):
    def test_faces_as_triangles(self) -> None:
        mesh = Mesh(np.zeros((6, 3)), [(0, 1, 2), (0, 1, 2, 3), (1, 2, 3, 4, 5)])
        self.assertEqual(tool.cornered(mesh).tolist(), [[0, 1, 2], [0, 1, 2], [0, 2, 3], [1, 2, 3], [1, 3, 4], [1, 4, 5]])

    def test_pieces_are_the_largest_first_and_hang_together_by_place(self) -> None:
        # Two triangles that share an edge by place and not by number, and one by itself.
        points = np.array([[9, 9, 9], [9, 9, 8], [9, 8, 9], [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
        got = tool.pieces(points, np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]]))
        self.assertEqual([one.tolist() for one in got], [[3, 4, 5, 6, 7, 8], [0, 1, 2]])

    def test_the_end_of_a_bone(self) -> None:
        points = np.arange(11.0)[:, None] * [0.0, 0.0, 1.0]
        self.assertEqual(tool.end_of(points, DOWN, 2.5)[:, 2].tolist(), [8.0, 9.0, 10.0])
        self.assertEqual(tool.end_of(points, -DOWN, 2.5)[:, 2].tolist(), [0.0, 1.0, 2.0])
        for toward in (30.0, -30.0):
            np.testing.assert_allclose(tool.long_way(points, np.array([1.0, 0.0, toward])), [0, 0, math.copysign(1.0, toward)], atol=1e-12)

    def test_joints_of_a_made_up_front_leg(self) -> None:
        with mock.patch.object(tool.shapes, "fit_socket", return_value={"centre": SHOULDER + [0.0, 3.0, 0.0]}) as socket:
            arm, about = tool.fitted(boned())
        np.testing.assert_allclose(arm.shoulder, SHOULDER, atol=1e-6)
        np.testing.assert_allclose(arm.elbow, ELBOW, atol=0.02)
        np.testing.assert_allclose(arm.axis, AXIS, atol=1e-3)
        self.assertLess(np.linalg.norm(arm.wrist - WRIST), 2.5)
        self.assertAlmostEqual(about["upper"], 50.0, delta=0.05)
        self.assertAlmostEqual(about["lower"], float(np.linalg.norm(arm.wrist - arm.elbow)))
        self.assertAlmostEqual(about["share"], about["upper"] / (about["upper"] + about["lower"]))
        self.assertAlmostEqual(about["socket"], 3.0, places=6)
        self.assertAlmostEqual(about["square"], 90.0, delta=0.1)
        self.assertLess(about["moved"]["shoulder"], 1e-6)
        self.assertLess(about["moved"]["elbow"], 0.05)
        # The trunk's own corners point outward, as its faces go round.
        points, normals = socket.call_args.args[:2]
        self.assertTrue(((points * normals).sum(axis=1) > 0.9).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)

    def test_the_elbows_axis_points_out_to_the_right(self) -> None:
        for axis in (AXIS, -AXIS):
            points = tube(ELBOW, axis, 4.0, 16.0)
            self.assertLess(tool.elbow_at(points, np.array([0.0, -0.8, -0.6]), 8.0)[1][0], -0.99)

    def test_a_turn_from_one_way_to_another(self) -> None:
        np.testing.assert_allclose(tool.turn_to(OUT, BACK) @ np.stack([OUT, BACK, DOWN], axis=1), np.stack([BACK, -OUT, DOWN], axis=1), atol=1e-12)
        np.testing.assert_allclose(tool.turn_to(BACK, DOWN) @ np.stack([OUT, BACK, DOWN], axis=1), np.stack([OUT, DOWN, -BACK], axis=1), atol=1e-12)
        way = np.array([0.6, 0.0, 0.8])
        turn = tool.turn_to(way, DOWN)
        np.testing.assert_allclose(turn @ way, DOWN, atol=1e-12)
        np.testing.assert_allclose(turn @ BACK, BACK, atol=1e-12)
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)

    def test_the_hand_is_laid_flat_with_its_fingers_out(self) -> None:
        points, faces, palm = tool.flat_hand(boned(), WRIST)
        self.assertAlmostEqual(palm, math.hypot(20.0, 8.0), places=9)
        self.assertEqual(len(faces), 12 + 5 + 12 * 11)
        self.assertEqual(faces.max(), len(points) - 1)
        # The last finger is to the right of the first, and every finger goes on ahead of its hand bone.
        first, last = points[8 : 8 + 32], points[-(32 + 8) : -8]
        self.assertGreater(last[:, 2].mean(), first[:, 2].mean() + 10.0)
        self.assertGreater(points[-8:, 0].min(), last[:, 0].max())
        # The wrist bones hang under the wrist in the scan, and still do.
        self.assertLess(points[:8, 1].mean(), -0.5)
        # Laid down, the hand's own bones keep their shape.
        meshes = boned()
        was, now = np.concatenate([meshes["RCarpals"].points, meshes["RMC1"].points]), points[:40]
        np.testing.assert_allclose(np.linalg.norm(now[:, None] - now, axis=2), np.linalg.norm(was[:, None] - was, axis=2), atol=1e-9)
        # A finger curled straight down lies level.
        self.assertLess(np.abs(points[-8:, 1]).max(), 2.0)

    def test_a_bones_frame(self) -> None:
        got = tool.framed(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 7.0]), np.array([0.0, 5.0, 9.0]))
        np.testing.assert_allclose(got[:3, 3], [1, 2, 3])
        np.testing.assert_allclose(got[:3, :3].T, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(got[:3, :3])), 1.0)

    def scanned(self) -> Scanned:
        meshes = boned()
        # Two shoulder blades and two coracoids, a backbone too large, a scrap too small and a rib too far back.
        rows = [((0, 40, 20), 1000), ((0, 60, 20), 5)] + [((10 * n, 0, 20), 100) for n in range(4)] + [((0, 80, -90), 100)]
        points, faces, count = [], [], 0
        for centre, many in rows:
            by = np.linspace(0.0, 2.0 * math.pi, many, endpoint=False)
            points.append(np.array(centre) + np.stack([np.cos(by), np.sin(by), 0 * by], axis=1))
            faces += [(count, count + n, count + n + 1) for n in range(1, many - 1)]
            count += many
        meshes["Torso"] = Mesh(np.concatenate(points), faces)
        return Scanned(meshes, SHOULDER, ELBOW, AXIS, WRIST)

    def drawn(self) -> tuple[Limb, Scanned, dict[str, np.ndarray]]:
        step, arm = limb("a", 30.0), self.scanned()
        with mock.patch.object(tool, "PIECES", (50, 500)):
            return step, arm, tool.shown(step, arm, {"side": np.full(21, 90.0), "rule": np.linspace(0.0, 40.0, 21)}, 1.5)

    def test_the_scanned_bones_in_a_living_step(self) -> None:
        step, arm, got = self.drawn()
        self.assertEqual((arm.upper, arm.lower), (50.0, 50.0))
        joints = got["recorded.joints"]
        np.testing.assert_allclose(np.linalg.norm(joints[:, 1] - joints[:, 0], axis=1), 50.0)
        np.testing.assert_allclose(np.linalg.norm(joints[:, 2] - joints[:, 1], axis=1), 50.0)
        # Ahead by one and a half limbs over the step, and the wrist where the step has it from the shoulder: ahead, up and to the right.
        np.testing.assert_allclose(joints[[0, 10, 20], 0, 0], [0.0, 75.0, 150.0])
        np.testing.assert_allclose(joints[0, 2] - joints[0, 0], [40.0, -60.0, 10.0], atol=1e-9)
        for how in ("side", "rule"):
            np.testing.assert_allclose(got[f"{how}.joints"][:, [0, 2, 3]], joints[:, [0, 2, 3]])
        np.testing.assert_allclose((got["side.joints"][5, 1] - got["side.joints"][5, 0]), fore.folded(step.far[5:6], 0.5, 0.5, 90.0)[0] @ fore.TURNED.T * 100.0)

    def test_every_bone_begins_at_its_joint_and_ends_at_the_next(self) -> None:
        _, arm, got = self.drawn()
        self.assertEqual(got["bodies"].tolist(), ["Body", "Humerus", "Forearm", "Hand"])
        for how in ("recorded", "side", "rule"):
            world, joints = got[f"{how}.world"], got[f"{how}.joints"]
            for body, joint in ((0, 0), (1, 0), (2, 1), (3, 2)):
                np.testing.assert_allclose(world[:, body, :3, 3], joints[:, joint], atol=1e-9)
            for body in (1, 2):
                np.testing.assert_allclose(world[:, body, :3, :3] @ [50.0, 0.0, 0.0] + world[:, body, :3, 3], joints[:, body], atol=1e-9)
            np.testing.assert_allclose(np.linalg.det(world[:, :, :3, :3]), 1.0)
            # The elbow's axis is square to both bones, and points out to the right.
            np.testing.assert_allclose(world[:, 1, :3, 2], world[:, 2, :3, 2], atol=1e-9)
            if how != "side":
                self.assertGreater(world[:, 1, 2, 2].min(), 0.5)
            # No bone spins about its own length from one moment to the next.
            self.assertGreater((world[1:, 1:3, :3, 2] * world[:-1, 1:3, :3, 2]).sum(axis=-1).min(), 0.9)
        # With the elbow straight out the axis has gone round to point ahead.
        self.assertGreater(got["side.world"][:, 1, 0, 2].min(), 0.5)
        # A bone in its own frame has its own joints at nought and along the first axis.
        humerus = got["bone.Humerus.all.points"]
        np.testing.assert_allclose(humerus[:400].mean(axis=0), 0.0, atol=0.05)
        np.testing.assert_allclose(humerus[-360:].mean(axis=0), [50.0, 0.0, 0.0], atol=0.05)
        # The trunk keeps its own way up, and its shoulder is at the shoulder.
        np.testing.assert_allclose(got["recorded.world"][3, 0, :3, :3] @ [[0, 0, -1], [0, 1, 0], [1, 0, 0]], np.diag([1.0, 1.0, 1.0]), atol=1e-12)
        np.testing.assert_allclose(got["skin.Body.all.points"], arm.meshes["Torso"].points - SHOULDER)

    def test_the_hand_stays_over_the_ground(self) -> None:
        step, _, got = self.drawn()
        hand, world = got["bone.Hand.all.points"], got["recorded.world"][:, 3]
        up = (hand @ world[:, :3, :3].transpose(0, 2, 1) + world[:, None, :3, 3])[..., 1]
        # This step's wrist is as low all through, so the hand lies flat and its lowest corner is on the ground.
        np.testing.assert_allclose(up.min(axis=1), 0.0, atol=1e-9)
        far = step.far.copy()
        far[:5, 2] -= np.linspace(0.15, 0.0, 5)
        raised = Limb("a", "r", 1.0, 0.5, 0.5, step.moments, fore.folded(far, 0.5, 0.5, 0.0), far)
        with mock.patch.object(tool, "PIECES", (50, 500)):
            got = tool.shown(raised, self.scanned(), {}, 1.0)
        world = got["recorded.world"][:, 3]
        up = (hand @ world[:, :3, :3].transpose(0, 2, 1) + world[:, None, :3, 3])[..., 1]
        self.assertGreater(up.min(), -0.2)
        self.assertGreater(got["recorded.joints"][0, 2, 1], got["recorded.joints"][0, 3, 1])
        self.assertLess(up[0].min(), 3.0)

    def test_the_shoulder_blades_are_picked_out(self) -> None:
        _, _, got = self.drawn()
        points, faces = got["bone.Body.all.points"], got["bone.Body.all.faces"]
        self.assertEqual((len(points), len(faces), faces.min(), faces.max()), (400, 4 * 98, 0, 399))
        self.assertLess(np.abs(points + SHOULDER - np.array([15.0, 0.0, 20.0])).max(axis=0)[1], 1.1)
        self.assertEqual(len(got["skin.Body.all.points"]), 1505)
        with self.assertRaisesRegex(SystemExit, "0 pieces of the trunk"):
            tool.shown(limb("a", 0.0), self.scanned(), {}, 1.0)


class Files(unittest.TestCase):
    def test_a_scan_that_is_another_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Alligator.zip"
            path.write_bytes(b"not the scan")
            with self.assertRaisesRegex(SystemExit, r"Alligator\.zip is not the scan this study read"):
                tool.opened(path)

    def test_the_bones_that_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.zip"
            names = ["RHumerus", "RForearm", "RCarpals", "Torso", *(f"RMC{n}" for n in range(1, 6)), "RFDIa", "RFDIb", "RFDIIa", "RFDIIb", "RFDIIIa", "RFDIIIb", "RFDIIIc", "RFDIVa", "RFDIVb", "RFDIVc", "RFDV"]
            with zipfile.ZipFile(path, "w") as archive:
                for n, name in enumerate(names):
                    archive.writestr(f"Alligator/Bones/{name}.obj", f"v {n} 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            with mock.patch.dict(tool.SCAN, sha256=hashlib.sha256(path.read_bytes()).hexdigest()):
                got = tool.opened(path)
        self.assertEqual({name: one.points[0, 0] for name, one in got.items()}, {name: float(n) for n, name in enumerate(names)})

    def test_the_whole_study_on_made_up_steps(self) -> None:
        angles, bend = np.tile([20.0, -40.0, 0.0], (21, 1)), np.full(21, 80.0)
        angles[:, 0] = np.linspace(-20.0, 50.0, 21)
        # Seven animals with one step each, the drawn one among them, each held a little differently.
        names = ["al10", "al11", "al12", "al07", "al08", "al09", "al05"]
        steps = [Step(f"{name}f01", name, "Small", angles + [0.0, float(n), 0.0], bend, 0.2, 0.1, 1.0) for n, name in enumerate(names)]
        sizes = {tool.SIZES[tool.FRONT]: {n: {2: step.name, 3: 1.0 + n} for n, step in enumerate(steps)} | {90: {2: "Trial", 3: "Weight (kg)"}}}
        legs = [limb(name, 20.0, way=fore.AHEAD, weight=9.0) for name in ("al05", "Flounder", "al07")]
        arm = Scans().scanned()
        with tempfile.TemporaryDirectory() as folder:
            out, film = Path(folder) / "deep" / "fore.json", Path(folder) / "far" / "arm.npz"
            argv = ["--angles", "a", "--sizes", "s", "--steps", "g", "--scan", "z", "--out", str(out), "--film", str(film)]
            said = io.StringIO()
            patches = (
                mock.patch.object(tool.published, "checked", side_effect=lambda path, wanted: sizes if wanted is tool.SOURCES["sizes"] else {}),
                mock.patch.object(tool.published, "steps_of", return_value=steps),
                mock.patch.object(tool.gator, "opened", return_value=([], None, None)),
                mock.patch.object(tool, "opened", return_value=arm.meshes),
                mock.patch.object(tool, "fitted", return_value=(arm, {"share": 0.5})),
                mock.patch.object(tool, "hinds", return_value=legs),
                mock.patch.object(tool, "seen_off", return_value={"middle": 0.1}),
                mock.patch.object(tool, "PIECES", (50, 500)),
            )
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(said):
                for one in patches:
                    stack.enter_context(one)
                tool.main(argv)
                table = json.loads(out.read_text(encoding="utf-8"))
                self.assertIn("7 alligators' elbows are", said.getvalue())
                self.assertEqual(table["version"], "bones-v36")
                self.assertEqual(table["weights"], {"al10": 1.0, "al11": 2.0, "al12": 3.0, "al07": 4.0, "al08": 5.0, "al09": 6.0, "al05": 7.0, "Flounder": 9.0})
                self.assertEqual((table["drawn"]["step"], table["drawn"]["moments"]), ("al05f01", 21))
                self.assertEqual(sorted(table["shares"]), ["0.5", "0.6"])
                self.assertEqual(table["shares"]["0.5"]["rule"], table["elbow"]["rule"]["middle"])
                with np.load(film) as held:
                    joints = {how: held[f"{how}.joints"] for how in ("recorded", "side", "rule")}
                    # The walking speed for as long as the hand is down, in this limb's lengths.
                    self.assertAlmostEqual(float(joints["recorded"][-1, 0, 0]), 200.0)
                for how in ("side", "rule"):
                    self.assertAlmostEqual(table["drawn"][how], float(np.median(np.linalg.norm(joints[how][:, 1] - joints["recorded"][:, 1], axis=1)) / 50.0), places=4)
                self.assertGreater(table["drawn"]["side"], table["drawn"]["rule"])
                elbow, wrist = ((joints["side"][:, n] - joints["side"][:, 0]) @ fore.TURNED for n in (1, 2))
                np.testing.assert_allclose(fore.swivel(elbow, wrist), 90.0, atol=1e-6)
                before = out.stat().st_mtime_ns
                tool.main([*argv, "--verify"])
                self.assertEqual(out.stat().st_mtime_ns, before)
                self.assertIn("agrees with", said.getvalue())
                table["elbow"]["rule"]["middle"] += 0.01
                out.write_text(json.dumps(table), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "the saved table is not what was found"):
                    tool.main([*argv, "--verify"])


if __name__ == "__main__":
    unittest.main()
