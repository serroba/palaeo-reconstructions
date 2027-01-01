"""A chicken that holds its head still: the tool on a made-up chicken whose neck is a wavy rod, bent aside and wrung, with a piece missing."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import tempfile
import unittest
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import bones_chicken as stiff
import bones_mend as mended
import bones_steady as tool
import test_bones_chicken as model
from bones import steady

# The line of the made-up neck as it lay, from the trunk's front end: how far to the right, up, and back it goes, and how far apart the waves of its bones are.
WAVE = 14.0
CORNERS = np.array([[0.0, 0.0, 0.0], [2.0, 8.0, -44.0], [14.0, 26.0, -80.0], [16.0, 42.0, -94.0], [12.0, 62.0, -104.0]])
# How far the head lay wrung about its own length.
WRUNG = 25.0


@cache
def line() -> Any:
    scan, _ = model.large()
    middle = scan.trunk.mean(axis=0)
    return CORNERS + [middle[0], middle[1], scan.trunk[:, 2].min() - 1.0]


def wavy(begin: Any, end: Any, seed: int) -> Any:
    """The corners of a rod whose width goes up and down along it, wider one way than the other."""
    some = np.random.default_rng(seed)
    long = float(np.linalg.norm(end - begin))
    way = (end - begin) / long
    along, round_ = some.uniform(0.0, long, 4000), some.uniform(0.0, 2.0 * np.pi, 4000)
    side = np.cross(way, [0.0, 1.0, 0.0]) / np.linalg.norm(np.cross(way, [0.0, 1.0, 0.0]))
    wide = 4.0 + 1.2 * np.cos(2.0 * np.pi * along / WAVE)
    return begin + along[:, None] * way + (1.3 * wide * np.cos(round_))[:, None] * side + (wide * np.sin(round_))[:, None] * np.cross(side, way)


@cache
def skull() -> tuple[Any, Any]:
    """The skull's corners as published, ahead of where the neck meets it, and what puts it where it lay."""
    joint = tool.EYE + [0.0, -6.0, 26.0]
    points = np.random.default_rng(3).uniform(joint + [-7.0, -6.0, -50.0], joint + [7.0, 8.0, -1.0], (3000, 3))
    c, s = np.cos(np.radians(WRUNG)), np.sin(np.radians(WRUNG))
    return points, mended.matrix(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), line()[-1] - np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ joint)


@cache
def lumps() -> dict[str, Any]:
    """The neck's bones where they lay, by the piece of skin each is in. There are none between the third corner and the fourth."""
    at = line()
    return {"Neck4": wavy(at[0] + 0.02 * (at[1] - at[0]), at[1], 1), "Neck3": wavy(at[1], at[2], 2), "Neck1": wavy(at[3], at[4], 4)}


def sheet(points: Any) -> Any:
    """Triangles between neighbours along the neck."""
    order = np.argsort(points[:, 2] - points[:, 1])
    return np.stack([order[:-2], order[1:-1], order[2:]], axis=1).astype(np.int64)


def kept(**other: Any) -> dict[str, Any]:
    """What tools/bones_mend.py would write of it."""
    out = model.kept()
    names = [str(one) for one in out["pieces"]]
    at = np.array(out["at"])
    at[names.index("Skull")] = skull()[1]
    sheets = [(points, sheet(points)) for points in (other or lumps()).values()]
    out["bone.Neck.points"], out["bone.Neck.faces"] = stiff.hang.together(sheets)
    out["bone.Neck.piece"] = np.concatenate([np.full(len(points), names.index(name)) for name, (points, _) in zip(other or lumps(), sheets, strict=True)])
    out["bone.Skull.points"], out["bone.Skull.faces"], out["bone.Skull.piece"] = skull()[0], model.hull(skull()[0]), np.full(len(skull()[0]), names.index("Skull"))
    return out | {"at": at}


@cache
def coated() -> dict[str, Any]:
    at = [tuple(one) for one in line().tolist()]
    rods = [(f"Neck{5 - n}", (one, other), 11.0, "trunk" if n == 1 else f"Neck{6 - n}") for n, (one, other) in enumerate(itertools.pairwise(at), 1)]
    ahead = tuple((line()[-1] - [0.0, 0.0, 30.0]).tolist())
    made = model.coated(False, (*rods, ("Skull", (at[-1], ahead), 12.0, "Neck1")))
    return made | {"names": np.array(["Torso" if name == "trunk" else name for name in made["parts"]])}


@cache
def apart() -> tool.Apart:
    return tool.parted(kept())


@cache
def neck() -> tool.Jointed:
    return tool.jointed(apart(), skull()[1], line()[0])


class Film(unittest.TestCase):
    def test_the_course_of_a_made_up_head_is_found_again(self) -> None:
        at = np.arange(33.0)
        starts, steps, lasts, sharp = (-1.0, 12.0, 24.6), (120.0, 142.0, 130.0), 9.0, 0.75
        eye = 250.0 + sum(far * steady.thrust((at - one) / lasts, sharp) for one, far in zip(starts, steps, strict=True))
        seen = np.column_stack([eye, np.full(33, 190.0), 160.0 + 11.0 * at])
        with mock.patch.object(tool, "SEEN", seen):
            bob = tool.bobbed()
        self.assertAlmostEqual(bob.period, 12.8, places=3)
        self.assertAlmostEqual(bob.step, 142.0, places=2)
        self.assertAlmostEqual(bob.share, 1.0 - 9.0 / 12.8, places=3)
        self.assertAlmostEqual(bob.sharp, 0.75, places=3)
        # A foot lands at 14 and at 26.5.
        self.assertAlmostEqual(bob.begins, -0.5 * (2.0 + 1.9) / 12.8, places=3)
        self.assertLess(bob.said["off"], 1e-4)
        self.assertEqual(bob.said["holds"], 2)
        # The body goes on by eleven dots a picture. The eye is foremost over it in the end of a thrust and hindmost early in the next, told here a hundred times as finely.
        fine = np.linspace(0.0, 32.0, 3201)
        over = sum(far * steady.thrust((fine - one) / lasts, sharp) for one, far in zip(starts, steps, strict=True)) - 11.0 * fine
        for one, begun, next_ in zip(bob.said["swing"], starts[:2], starts[1:], strict=True):
            ahead = over[(fine > begun + 0.5 * lasts) & (fine < next_)].max()
            behind = over[(fine > next_ - 1.0) & (fine < next_ + 0.5 * lasts)].min()
            self.assertAlmostEqual(one, (ahead - behind) / 142.0, delta=0.02)
            self.assertLess(one, (ahead - behind) / 142.0 + 1e-3)
        np.testing.assert_allclose(bob.seen[12], [0.0, 0.0], atol=1e-4)

    def test_the_filmed_chicken(self) -> None:
        bob = tool.bobbed()
        self.assertLess(bob.said["off"], 0.01)
        # Its eye is seen still in the pictures in which its course has it nearly so, and a thrust starts more sharply than it ends.
        self.assertGreater(bob.said["seen"], bob.share)
        self.assertLess(bob.sharp, 1.0)
        self.assertTrue(-0.2 < bob.begins < 0.0)

    def test_how_long_an_eye_is_seen_still(self) -> None:
        # It rests for the second half of each of two steps, and goes on evenly in the first.
        at = np.arange(200) / 100.0
        eye = 50.0 * (np.floor(at) + np.minimum(2.0 * (at % 1.0), 1.0))
        # A picture every twentieth of a step: nothing is gone from a picture to the next from a half to nineteen twentieths.
        self.assertAlmostEqual(tool.seen_still(eye, 100.0, 20.0), 0.45, delta=0.011)
        # One that creeps on by a hundredth and a half of a step from picture to picture is never seen still, and one that creeps by half a hundredth is.
        for creeps, still in ((0.015, 0.0), (0.005, 0.65)):
            rest = 20.0 * creeps
            eye = 50.0 * (np.floor(at) + np.interp(at % 1.0, [0.0, 0.3, 1.0], [0.0, 1.0 - 0.7 * rest, 1.0]))
            self.assertAlmostEqual(tool.seen_still(eye, 100.0, 20.0), still, delta=0.011)

    def test_the_eyes_of_living_chickens(self) -> None:
        told = tool.eyes()
        # The first hold, by hand: 191.1 of 347 dots down, over a back that is 144 high.
        self.assertAlmostEqual(told["film"]["high"][1], (347.0 - 191.0) / 144.0, places=2)
        self.assertAlmostEqual(told["film"]["foot"][0], (365.7 - 230.0) / 144.0, places=2)
        self.assertEqual(len(told["photographs"]["high"]), 9)
        self.assertEqual(told["photographs"]["high"], sorted(told["photographs"]["high"]))
        self.assertAlmostEqual(told["photographs"]["middle"], 60.7 / 48.0, places=6)

    def test_how_the_beak_points(self) -> None:
        self.assertAlmostEqual(tool.beak(), np.degrees(np.arctan2(14.7 - 1.5, 321.6 - 284.6)), places=6)
        # The beak's tip is 25 dots ahead of the eye and 16.4 under it, on the average of four pictures.
        self.assertAlmostEqual(tool.beak(skull=False), np.degrees(np.arctan2(16.375, 25.0)), places=6)


class Cut(unittest.TestCase):
    def test_the_pieces(self) -> None:
        got = apart()
        self.assertEqual(list(got.lumps), ["Neck4", "Neck3", "Neck1"])
        for name, points in lumps().items():
            np.testing.assert_allclose(got.lumps[name][0], points, atol=1e-9)
        np.testing.assert_allclose(got.skull[0], mended.moved(skull()[0], skull()[1]), atol=1e-9)
        # What is left is the trunk, a speck of the tail, and three of the wing on both sides: all of what the stiff walk has but the neck and the head.
        whole = stiff.scanned(kept()).trunk
        self.assertEqual(len(got.torso[0]), len(whole) - len(skull()[0]) - sum(len(one) for one in lumps().values()))
        self.assertTrue({tuple(one) for one in np.round(got.torso[0], 6)} <= {tuple(one) for one in np.round(whole, 6)})
        # The wing's three pieces here have one triangle each, and the last six are theirs: a mirror turns the way it faces as it turns any other way.
        sides = got.torso[0][got.torso[1][-6:]]
        faced = np.cross(sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0])
        self.assertGreater(np.linalg.norm(faced, axis=1).min(), 0.1)
        np.testing.assert_allclose(faced[1::2], faced[::2] @ kept()["fore"][:3, :3].T, atol=1e-6)

    def test_a_neck_in_other_pieces_is_refused(self) -> None:
        for other in ({"Neck4": lumps()["Neck4"], "Neck3": lumps()["Neck3"]}, {**lumps(), "Neck2": lumps()["Neck3"]}):
            with self.assertRaisesRegex(SystemExit, "not in the lumps"):
                tool.parted(kept(**other))

    def test_it_is_cut_by_the_waves_of_its_bones(self) -> None:
        got, at = neck(), line()
        for name in tool.WAVY:
            for far, strong in got.said["bone"][name]:
                self.assertAlmostEqual(far, WAVE, delta=1.01)
                self.assertGreater(strong, 0.2)
        long = float(np.linalg.norm(np.diff(at, axis=0), axis=1).sum())
        # The line begins and ends in the middle of six millimetres of bone.
        self.assertAlmostEqual(got.said["neck"]["long"], long - 2.0 * tool.WIDE, delta=3.0)
        many = got.said["neck"]["lengths"]
        self.assertEqual(many, round(got.said["neck"]["long"] / got.said["bone"]["long"]))
        self.assertEqual((len(got.joints), len(got.frames), len(got.bones), len(got.neck.long)), (many + 1, many, many, many))
        # Every joint is on the line, the first at the trunk and the last at the skull.
        for joint in got.joints:
            self.assertLess(min(float(tool.away_from(joint[None], one, other)[0]) for one, other in itertools.pairwise(at)), 1.5)
        self.assertLess(float(np.linalg.norm(got.joints[0] - at[0])), 5.0)
        self.assertLess(float(np.linalg.norm(got.joints[-1] - at[-1])), 5.0)

    def test_as_many_lengths_as_are_asked_for(self) -> None:
        got = tool.jointed(apart(), skull()[1], line()[0], 12)
        self.assertEqual((len(got.joints), got.said["neck"]["lengths"]), (13, 12))
        np.testing.assert_allclose(got.joints[[0, -1]], neck().joints[[0, -1]], atol=1e-9)

    def test_a_length_with_no_bone_is_told(self) -> None:
        got, at = neck(), line()
        gap = 0.5 * (at[2] + at[3])
        nearest = int(np.argmin([tool.away_from(gap[None], one, other)[0] for one, other in itertools.pairwise(got.joints)]))
        with mock.patch.object(tool, "BARE", 1200):
            got = tool.jointed(apart(), skull()[1], at[0])
        self.assertIn(nearest, got.bare)
        self.assertEqual(got.said["neck"]["bare"], [n + 1 for n in got.bare])
        for n, (points, faces) in enumerate(got.bones):
            self.assertEqual(len(faces) == 0, n in got.bare)
            if n in got.bare:
                self.assertEqual(len(points), tool.ROD)
                self.assertLess(float(tool.away_from(points, got.joints[n], got.joints[n + 1]).max()), 1e-9)

    def test_it_bends_as_a_turkeys_does(self) -> None:
        got = tool.jointed(apart(), skull()[1], line()[0], 8).neck
        # The eighth joint is the one between the second bone and the third, which has what the one behind it has, and the seventh is that one.
        self.assertEqual((got.middle[-1], got.reach[-1]), (-19.0, 32.0))
        self.assertEqual((got.middle[-2], got.reach[-2]), (-19.0, 32.0))
        # The one between the seventh and the eighth is midway between two that were measured.
        self.assertAlmostEqual(got.middle[2], 0.5 * (28.0 + 23.5))
        self.assertAlmostEqual(got.reach[2], 0.25 * (74.0 + 55.0))

    def test_what_wrung_it(self) -> None:
        self.assertTrue(5.0 < abs(neck().said["neck"]["wrung"]) < 60.0)
        straight = mended.matrix(np.eye(3), line()[-1] - (tool.EYE + [0.0, -6.0, 26.0]))
        both = [tool.jointed(apart(), one, line()[0]).said["neck"]["wrung"] for one in (skull()[1], straight)]
        self.assertAlmostEqual(abs(both[0] - both[1]), WRUNG, delta=6.0)


class Back(unittest.TestCase):
    def test_how_high_the_back_is(self) -> None:
        z = np.repeat(np.linspace(-120.0, 60.0, 400), 3)
        points = np.column_stack([np.tile([-5.0, 0.0, 5.0], 400), 20.0 - 0.1 * z, z])
        # What is far from the middle is not the back.
        got = tool.tops(np.vstack([points, points - [0.0, 30.0, 0.0], [[60.0, 200.0, 0.0]]]))
        self.assertEqual(len(got), tool.SPANS)
        # Nor is what is under it: in each span its top is the back's own, at the end further behind.
        np.testing.assert_allclose(got[:, 1], 20.0 - 0.1 * (got[:, 0] - 0.5 * (tool.OVER[1] - tool.OVER[0]) / tool.SPANS), atol=0.06)
        self.assertAlmostEqual(float(np.polyfit(got[:, 0], got[:, 1], 1)[0]), -0.1, delta=0.01)

    def test_a_back_that_slopes_is_made_level(self) -> None:
        # It rises ahead by five degrees in the scan, and the trunk is tipped up by ten and then by fourteen: 17 on the average.
        z = np.repeat(np.linspace(-120.0, 60.0, 400), 3)
        points = np.column_stack([np.tile([-5.0, 0.0, 5.0], 400), 20.0 - np.tan(np.radians(5.0)) * z, z])
        was = np.tile(np.eye(4), (2, 1, 1))
        was[:, :3, :3] = [tool.upright(up) @ tool.AXES.T for up in (10.0, 14.0)]
        slope, down = tool.sloped(points, was)
        self.assertAlmostEqual(slope, 5.0, places=2)
        self.assertAlmostEqual(down, 17.0, places=2)
        now = tool.levelled(was, np.zeros(3), down)
        for one, left in zip(now, (-2.0, 2.0), strict=True):
            at = points @ one[:3, :3].T + one[:3, 3]
            self.assertAlmostEqual(np.degrees(np.arctan(np.polyfit(at[:, 0], at[:, 1], 1)[0])), left, places=2)

    def test_the_trunk_is_tipped_about_the_hips(self) -> None:
        was = model.walk()[1].moves["trunk"]
        hip = np.array([1.0, 4.0, 10.0])
        got = tool.levelled(was, hip, 12.0)
        np.testing.assert_allclose(tool.rises(got), tool.rises(was) - 12.0, atol=0.2)
        for k in (0, 30):
            np.testing.assert_allclose(mended.moved(hip[None], got[k]), mended.moved(hip[None], was[k]), atol=1e-9)
            # It is turned as one thing, and about the line from side to side alone.
            np.testing.assert_allclose(got[k, :3, :3].T @ got[k, :3, :3], np.eye(3), atol=1e-12)
            np.testing.assert_allclose((got[k, :3, :3] @ was[k, :3, :3].T)[2], [0.0, 0.0, 1.0], atol=1e-12)


class Head(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stride = model.walk()[1].stride
        cls.trunk = tool.levelled(model.walk()[1].moves["trunk"], line()[0], 0.0)
        cls.bob = tool.bobbed()
        cls.tilt = -12.0
        cls.held = tool.headed(neck().neck, cls.trunk, neck().joints[0], cls.bob, cls.stride, cls.tilt)
        cls.moves = tool.necked(neck(), skull()[1], cls.held)

    def test_the_bones_stay_in_their_joints(self) -> None:
        rows = [self.trunk, *self.moves]
        for joint, (before, behind) in zip(neck().joints, itertools.pairwise(rows), strict=True):
            one, other = (np.einsum("kij,j->ki", row[:, :3, :3], joint) + row[:, :3, 3] for row in (before, behind))
            np.testing.assert_allclose(one, other, atol=2e-3)
        for row in self.moves:
            np.testing.assert_allclose(np.linalg.det(row[:, :3, :3]), 1.0, atol=1e-9)

    def test_the_head_waits_for_the_body(self) -> None:
        eye = mended.moved(tool.EYE[None], skull()[1])[0]
        at = np.einsum("kij,j->ki", self.moves[-1][:, :3, :3], eye) + self.moves[-1][:, :3, 3]
        rest = np.flatnonzero(self.held.rests)
        self.assertGreater(len(rest), 10)
        rest = rest[rest < len(at) // 2]
        self.assertLess(float(np.ptp(at[rest, 0])), 1e-3)
        # It stays as high the whole stride, and goes from side to side with the neck's first joint.
        self.assertLess(float(np.ptp(at[:, 1])), 1e-3)
        np.testing.assert_allclose(at[:, 2] - self.held.root[:, 2], at[0, 2] - self.held.root[0, 2], atol=1e-9)
        # And it gets on by a step in a step.
        half = len(at) // 2
        np.testing.assert_allclose(at[half:, 0] - at[:half, 0], 0.5 * self.stride, atol=1e-3)

    def test_the_head_keeps_its_tilt_and_looks_ahead(self) -> None:
        turn = self.moves[-1][:, :3, :3] @ skull()[1][:3, :3]
        # Ahead, up and to the right of the skull as published.
        np.testing.assert_allclose(turn @ [0.0, 0.0, -1.0], np.tile([np.cos(np.radians(self.tilt)), np.sin(np.radians(self.tilt)), 0.0], (len(turn), 1)), atol=1e-9)
        np.testing.assert_allclose(turn @ [1.0, 0.0, 0.0], np.tile([0.0, 0.0, 1.0], (len(turn), 1)), atol=1e-9)

    def test_no_other_place_bends_the_neck_less(self) -> None:
        some = slice(0, len(self.trunk), tool.SPARSE)
        base = tool.rises(self.trunk)[some]

        def effort(way: Any) -> float:
            bends, reached = steady.bent(neck().neck, base, self.held.goal[some] + way)
            return steady.effort(neck().neck, bends) if reached.all() else float("inf")

        best = effort(0.0)
        for way in ([6.0, 0.0], [-6.0, 0.0], [0.0, 6.0], [0.0, -6.0]):
            self.assertGreater(effort(np.array(way)), best)

    def test_a_neck_too_short_for_it_is_refused(self) -> None:
        short = steady.Neck(0.05 * neck().neck.long, neck().neck.middle, neck().neck.reach)
        with self.assertRaisesRegex(SystemExit, "does not reach"), mock.patch.object(tool, "SPARSE", 48):
            tool.headed(short, self.trunk, neck().joints[0], self.bob, self.stride, self.tilt)

    def test_where_the_eye_is(self) -> None:
        """By hand, over a body that is a box and goes straight on."""
        many = 8
        trunk = np.tile(np.eye(4), (many, 1, 1))
        # Ahead, up and right are the walk's first, second and third ways.
        trunk[:, :3, :3] = tool.AXES.T
        trunk[:, 0, 3] = 10.0 * np.arange(many)
        points = np.array([[x, y, z] for x in (-5.0, 5.0) for y in (-20.0, 30.0) for z in (-60.0, -50.0, 0.0, 10.0)])
        rests = np.array([False, True, True, False] * 2)
        root = np.column_stack([trunk[:, 0, 3] + 40.0, np.full(many, 20.0), np.zeros(many)])
        goal = np.column_stack([[0.0, 30.0, 20.0, 10.0] * 2, np.full(many, 25.0)])
        held = tool.Headed(root, goal, np.zeros(many), np.zeros((many, 1)), rests, 0.0, 0.5)
        got = tool.looked(held, trunk, points, np.column_stack([[10.0, 70.0, 70.0, 10.0] * 2, np.zeros((many, 2))]), np.array([8.0, 3.0]), 40.0)
        self.assertAlmostEqual(got["back"], 30.0)
        # The eye is 48 up, and is held 88 ahead: eighteen ahead of the foot. The breast is 60 ahead of a body that is 10 on and then 20.
        self.assertAlmostEqual(got["eye"]["high"], 48.0 / 30.0)
        self.assertAlmostEqual(got["eye"]["foot"], 18.0 / 30.0)
        np.testing.assert_allclose(got["eye"]["breast"], [18.0 / 30.0, 8.0 / 30.0])
        self.assertAlmostEqual(got["swing"], 30.0 / 40.0)
        self.assertEqual((got["effort"], got["ahead"], got["up"]), (0.5, [0.0, 30.0], 25.0))


class Skin(unittest.TestCase):
    def test_the_skin_round_each_joint(self) -> None:
        # Fifty corners from the trunk to the head, each with a share of two.
        at = np.linspace(0.0, 2.999, 300)
        shares = np.zeros((300, 4))
        whole = np.floor(at).astype(int)
        shares[np.arange(300), whole], shares[np.arange(300), whole + 1] = 1.0 - (at - whole), at - whole
        names = ["trunk", "neck.1", "neck.2", "head"]
        hung = tool.Hung(np.zeros((300, 3)), np.zeros((0, 3), dtype=np.int64), shares, np.zeros((0, 3)), np.zeros(0, dtype=np.int64), names, np.zeros((4, 1, 4, 4)))
        got = tool.neck_rings(hung, 2)
        self.assertEqual(list(got), ["1", "2", "3"])
        for n, ring in enumerate(got.values()):
            np.testing.assert_allclose([at[ring].min(), at[ring].max()], [n + tool.RING, n + 1.0 - tool.RING], atol=0.02)
        with self.assertRaisesRegex(SystemExit, "round joint 1 of the neck"), mock.patch.object(tool, "RING", 0.49):
            tool.neck_rings(hung, 2)


class Whole(unittest.TestCase):
    """The tool from end to end."""

    def run_on(self, folder: Path, *more: str) -> str:
        for name, one in (("apart", coated()), ("mend", kept())):
            if not (folder / f"{name}.npz").exists():
                np.savez(folder / f"{name}.npz", **one)
        said = io.StringIO()
        flags = [f"--{flag}={folder / file}" for flag, file in (("bird", "bird.zip"), ("joined", "apart.npz"), ("mended", "mend.npz"), ("out", "said.json"), ("film", "film.npz"))]
        with mock.patch.multiple(stiff, **model.Whole.COARSE), mock.patch.multiple(tool.hang, APART=3.0, RING=0.1), mock.patch.multiple(tool, RING=0.1, OTHERS=(9,), OVER=(-40.0, 20.0)), mock.patch.object(tool.bird, "opened"), mock.patch.object(stiff, "filmed", lambda _: model.small()), contextlib.redirect_stdout(said):
            tool.main([*flags, *more])
        return said.getvalue()

    def test_a_table_is_written_and_held_to(self) -> None:
        with tempfile.TemporaryDirectory() as where:
            folder = Path(where)
            said = self.run_on(folder)
            table = json.loads((folder / "said.json").read_text(encoding="utf-8"))
            with np.load(folder / "film.npz") as held:
                film = {name: held[name] for name in held.files}
            self.assertIn("agrees with", self.run_on(folder, "--verify"))
            wrong = json.loads(json.dumps(table))
            wrong["place"]["eye"]["high"] *= 1.02
            (folder / "said.json").write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "not what was found: .*high"):
                self.run_on(folder, "--verify")
        self.assertIn(f"it is held {table['place']['eye']['high']:.2f} heights of the back", said)
        self.assertEqual(sorted(table["about"]), sorted(["units", *(name for name in table if name not in ("about", "version", "source", "chosen")), "supposed"]))
        self.check_table(table)
        self.check_film(film, table)

    def check_table(self, table: Any) -> None:
        self.assertLess(table["still"]["here"], 0.01)
        self.assertGreater(table["still"]["stiff"], 5.0)
        self.assertEqual(len(table["used"]), table["neck"]["lengths"])
        self.assertLessEqual(max(table["used"]), 1.0)
        # The back is level.
        self.assertAlmostEqual(table["trunk"]["here"], 0.0, delta=0.1)
        self.assertEqual(len(table["skin"]["neck"]), table["neck"]["lengths"] + 1)
        self.assertEqual(sorted(table["skin"]["girth"]), sorted(stiff.RINGS))
        self.assertEqual(list(table["otherwise"]), ["9"])
        self.assertGreater(table["skin"]["walk"]["room"][0], 0.85)

    def check_film(self, film: Any, table: Any) -> None:
        names, many = film["names"].tolist(), table["neck"]["lengths"]
        self.assertEqual(names[: many + 2], ["trunk", *(f"neck.{n + 1}" for n in range(many)), "head"])
        self.assertEqual(film["parents"][: many + 2].tolist(), list(range(-1, many + 1)))
        self.assertEqual(film["moves"].shape, (len(names), stiff.MOMENTS, 4, 4))
        self.assertEqual(len(set(names)), len(names))
        np.testing.assert_allclose(film["shares"].sum(axis=1), 1.0, atol=1e-6)
        # Each of the neck's bones begins where the one before it ends.
        np.testing.assert_allclose(film["heads"][1 : many + 2], film["joints"], atol=1e-9)
        np.testing.assert_allclose(film["tails"][1 : many + 1], film["joints"][1:], atol=1e-9)
        # The neck and the head have skin.
        for name in ("neck.1", f"neck.{many}", "head"):
            self.assertGreater(float(film["shares"][:, names.index(name)].sum()), 3.0)
        # While it is held this eye stands at a whole number of steps, and the stiff one goes on past it.
        rest = film["rests"]
        # How far it sways is told of one hold, and not of the whole stride.
        once = np.flatnonzero(rest)[np.flatnonzero(rest) < stiff.MOMENTS // 2]
        for told, eye in zip(table["still"]["aside"], (film["eye"], film["stiff_eye"]), strict=True):
            self.assertAlmostEqual(told, float(np.ptp(eye[once, 2])), delta=0.01)
            self.assertLess(told, 0.9 * float(np.ptp(eye[:, 2])))
        told = film["seen.here"][rest, 1]
        np.testing.assert_allclose(told, np.round(told), atol=1e-4)
        # The head has got as far as it is held for when the next thrust begins, as in the film.
        np.testing.assert_allclose(told, np.ceil(film["seen.here"][rest, 0]), atol=1e-4)
        self.assertEqual(len(set(np.round(told).tolist())), 2)
        self.assertGreater(float(np.ptp(film["seen.stiff"][np.flatnonzero(rest)[:8], 1])), 0.05)
        # Time is told from where a thrust begins, so a head at rest has gone past the thrust it made.
        self.assertGreater(float((film["seen.here"][rest, 0] % 1.0).min()), 1.0 - tool.bobbed().share - 0.02)
        self.assertEqual(film["seen.film"].shape, (33, 2))
        # Every bone that is drawn is one of the rig's, and the lengths with no bone draw none.
        drawn = set(np.unique(film["bones.whose"]).tolist())
        self.assertLess(max(drawn), len(names))
        self.assertTrue(drawn.isdisjoint({1 + n for n in film["bare"].tolist()}))


if __name__ == "__main__":
    unittest.main()
