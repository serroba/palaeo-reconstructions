"""Hips that swing in made-up steps, a made-up back broken at its joints, and the made-up animal of `test_bones_four` walked with it swinging."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_wave as tool
from bones import tailor, wave
from bones.four import Gait
from bones.simm import Array
from bones.wave import Wave
from bones_coat import Bone, matrix
from bones_fore import Scanned

HOW = tool.walk.SLIDING
# A ground whose way ahead is the world's second axis, up its third and to the right its first.
GROUND = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def heading(degrees: Any) -> Array:
    """Ways ahead that point so far to the right, in the world."""
    by = np.radians(np.asarray(degrees, dtype=float))
    out: Array = np.column_stack([np.cos(by), np.zeros(len(by)), np.sin(by)]) @ GROUND.T
    return out


def recorded(animal: str, trial: str, hips: Any, seconds: float = 1.0, line: float = 0.0, thigh: Any = None) -> Any:
    """A step whose hips point so at even moments, with the two markers on the back `line` degrees off them."""
    moments = len(hips)
    ahead = heading(hips)
    body = np.zeros((moments, 4, 4))
    # The body's own ways are given so that what the gator's axes call ahead comes out ahead.
    for k in range(moments):
        ways = np.column_stack([ahead[k], GROUND[:, 1], np.cross(ahead[k], GROUND[:, 1])])
        body[k, :3, :3] = ways @ np.linalg.inv(np.array(tool.gator.BODY_AXES))
    pel = np.zeros((moments, 3))
    joints = np.zeros((moments, 4, 3))
    if thigh is not None:
        joints[:, 1] = heading(thigh)
    markers = np.stack([pel, np.ones((moments, 3)), pel + 0.2 * heading(np.asarray(hips) + line)], axis=1)
    return SimpleNamespace(animal=animal, trial=trial, times=3.0 + np.linspace(0.0, seconds, moments), body=body, ground=np.tile(np.block([[GROUND, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]]), (moments, 1, 1)), markers=markers, names=("pel", "knee", "lumber"), joints=joints)


class Steps(unittest.TestCase):
    def test_a_step_as_it_was_recorded(self) -> None:
        hips = np.array([170.0, 178.0, 186.0, 192.0])
        got = tool.swing(recorded("a", "a1", hips, 1.5, 5.0), 2.0)
        np.testing.assert_allclose(got.share, [0.0, 0.25, 0.5, 0.75])
        np.testing.assert_allclose(got.hips, hips)
        np.testing.assert_allclose(got.line, [175.0, 183.0 - 360.0, 191.0 - 360.0, 197.0 - 360.0] if got.line[1] < 0 else hips + 5.0)
        # Told from when the foot comes down.
        np.testing.assert_allclose(tool.swing(recorded("a", "a1", hips, 1.5), 2.0, 1).share, [-0.25, 0.0, 0.25, 0.5])

    def test_a_step_not_timed_or_too_short_is_left_out(self) -> None:
        steps = [recorded("a", "one", np.zeros(5), 1.2), recorded("a", "two", np.zeros(5), 1.2), recorded("b", "three", np.zeros(5), 0.9), recorded("b", "four", np.zeros(5), 1.0)]
        self.assertEqual([one.trial for one in tool.swings(steps, {"one": 2.0, "three": 2.0, "four": 2.0})], ["one", "four"])

    def test_how_long_a_stride_lasted(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "steps.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(f"{tool.gator.FOLDER}/stride_gait.csv", "\ufefftrial,stride_duration_s\none,2.5\ntwo,\nthree,1\n")
            self.assertEqual(tool.lasting(path), {"one": 2.5, "three": 1.0})

    def rows(self) -> list[tool.Swing]:
        share = np.linspace(0.0, 0.8, 41)
        out = []
        for animal, sizes, peak, about in (("a", (3.5, 6.0, 5.0), 0.5, 2.0), ("b", (10.0,), 0.5, -3.0), ("c", (8.0,), 0.5, 1.0), ("d", (1.0,), 0.0, 0.0)):
            for n, size in enumerate(sizes):
                angle = Wave(size, peak).at(share) + about
                out.append(tool.Swing(animal, f"{animal}{n}", share, angle, 0.5 * angle))
        return out

    def test_each_animal_is_guessed_from_the_others(self) -> None:
        share = np.linspace(-0.2, 0.8, 51)
        whole = tool.Swing("b", "b0", share, Wave(10.0, 0.5).at(share) - 3.0, np.zeros(51))
        got, told = tool.asked(self.rows(), whole)
        # Of 5, 10, 8 and one the other way about.
        self.assertAlmostEqual(got.size, 6.5)
        self.assertAlmostEqual(got.peak, 0.5)
        np.testing.assert_allclose(told["wave"], [6.5, 0.5])
        np.testing.assert_allclose(told["markers"], [3.25, 0.5])
        self.assertEqual([one["steps"] for one in told["animals"].values()], [3, 1, 1, 1])
        np.testing.assert_allclose(told["animals"]["a"]["wave"], [5.0, 0.5])
        spread = float(np.std(Wave(1.0, 0.5).at(np.linspace(0.0, 0.8, 41))))
        # The other three of a are 10, 8 and one against them: the middle is 8.
        self.assertAlmostEqual(told["animals"]["a"]["by the others"], 3.0 * spread)
        self.assertAlmostEqual(told["animals"]["a"]["by none"], 5.0 * spread)
        self.assertAlmostEqual(told["animals"]["d"]["by the others"], 9.0 * spread)
        self.assertEqual([one["nearer"] for one in told["animals"].values()], [2, 1, 1, 0])
        self.assertAlmostEqual(told["left"], 0.0)
        self.assertAlmostEqual(told["about"][0], 1.5)
        self.assertAlmostEqual(told["about"][1], 2.5)
        self.assertEqual(told["opposite"]["steps"], 6)
        self.assertAlmostEqual(told["opposite"]["off"], 0.0)
        # b is guessed from a, c and d as five each way, about where it pointed with its foot down.
        air = share < 0.0
        self.assertAlmostEqual(told["whole"]["from"], -0.2)
        off = 5.0 * np.cos(2.0 * np.pi * (share - 0.5))
        self.assertAlmostEqual(told["whole"]["by the others"], float(np.sqrt(np.mean((off[air] - off[~air].mean()) ** 2))))
        self.assertAlmostEqual(told["whole"]["by none"], 2.0 * told["whole"]["by the others"])

    def test_the_thigh_in_the_hips(self) -> None:
        # A thigh that points 30 degrees to the right of the way ahead of hips that point 10 to the left is 40 from them, so 50 ahead of the wall across them.
        steps = [recorded("a", "a0", [-10.0, 0.0], thigh=[30.0, 90.0]), recorded("a", "a1", [0.0, 0.0], thigh=[0.0, 90.0]), recorded("b", "b0", [0.0, 0.0], thigh=[70.0, 90.0]), recorded("c", "c0", [0.0, 0.0], thigh=[30.0, 90.0])]
        np.testing.assert_allclose(tool.reaching(3.0 * heading([30.0, 90.0]), heading([-10.0, 0.0])), [50.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(tool.recorded_thighs(steps), [20.0, 60.0, 70.0], atol=1e-9)


def strip(z: Array, x: float = 0.0, y: float = 0.0, wide: float = 1.0) -> tuple[Array, Any]:
    """A thin band of bone along the scan's third axis."""
    points = np.concatenate([np.column_stack([np.full(len(z), x + way * wide), np.full(len(z), y), z]) for way in (-1.0, 1.0)])
    n = np.arange(len(z) - 1)
    many = len(z)
    return points, np.concatenate([np.column_stack([n, n + 1, n + many]), np.column_stack([n + 1, n + 1 + many, n + many])])


def backbone(apart: float, at: float = 0.0) -> tailor.Backbone:
    """Twenty-seven vertebrae so far apart, with the hips' middle in the twenty-fifth and twenty-sixth."""
    number = np.arange(1.0, 28.0)
    line = np.column_stack([np.zeros(27), np.full(27, at), apart * (25.5 - number)])
    return tailor.Backbone(number, line, np.tile(np.eye(3), (27, 1, 1)), np.ones((27, 3)))


class Broken(unittest.TestCase):
    def test_a_joint_is_half_way_between_two_vertebrae(self) -> None:
        told = backbone(10.0, -4.0)
        np.testing.assert_allclose(tool.between(told, 25), [0.0, -4.0, 10.0])
        np.testing.assert_allclose(tool.between(told, 11), [0.0, -4.0, 150.0])
        # The first vertebra's is with the skull, at the front end.
        np.testing.assert_allclose(tool.between(told, 1), [0.0, -4.0, 245.0])

    def test_which_vertebra_a_piece_goes_with(self) -> None:
        told = backbone(10.0)
        column = np.column_stack([np.zeros(41), np.zeros(41), np.linspace(200.0, 0.0, 41)])
        # A rib with its head at the fourteenth, that reaches back to the nineteenth and is the lower the further back.
        rib = np.array([[8.0, 0.0, 115.0], [30.0, -20.0, 90.0], [20.0, -50.0, 60.0]])
        breastbone = np.array([[-2.0, -40.0, 190.0], [2.0, -41.0, 130.0], [0.0, -42.0, 140.0]])
        # As near the middle but not under the backbone, and as far under but to one side.
        spine = np.array([[2.0, 9.0, 100.0], [2.0, 12.0, 95.0], [2.0, 12.0, 104.0]])
        belly = np.array([[12.0, -45.0, 60.0], [16.0, -46.0, 50.0], [6.0, -47.0, 45.0]])
        points = np.concatenate([column, rib, breastbone, spine, belly])
        sheets = [np.arange(41, 44), np.arange(41), np.arange(44, 47), np.arange(47, 50), np.arange(50, 53)]
        got = tool.bone_of(points, sheets, told)
        np.testing.assert_array_equal(got[:41], np.rint(25.5 - column[:, 2] / 10.0))
        self.assertEqual(got[41:44].tolist(), [14, 14, 14])
        self.assertEqual(got[44:47].tolist(), [tool.CHEST] * 3)
        self.assertEqual(len(set(got[47:50].tolist())), 1)
        self.assertEqual(got[47], round(25.5 - 100.0 / 10.0))
        self.assertEqual(len(set(got[50:53].tolist())), 1)
        self.assertNotEqual(got[50], tool.CHEST)

    def test_called(self) -> None:
        self.assertEqual([tool.called(one) for one in (1, 24, 25, 40)], ["back.1", "back.24", "trunk", "trunk"])


class Neck(unittest.TestCase):
    """A neck that was bent in the scanner, on a chest that was not."""

    # How far to the right each vertebra of the neck points, from the chest on, and the head, whose right side was tipped down too.
    LAY = (1.0, 3.0, 6.0, 8.0, 12.0, 13.0, 13.0, 10.0, 10.0)
    HEAD, TIPPED = 15.0, 5.0

    def bent(self) -> tuple[dict[str, Bone], Array]:
        rest = matrix(tool.arms.LAID, np.array([200.0, 60.0, 0.0]))
        bones, at = {tool.HIPS: Bone(np.zeros((1, 3)), np.zeros((0, 3), dtype=int), rest, "trunk")}, np.array([0.0, -40.0, -200.0])
        for number, right in zip(range(tool.LAST, 0, -1), (*[-2.0] * 5, *[0.5] * 10, *self.LAY), strict=True):
            by = math.radians(right)
            # To the scan's left, up and headwards.
            far = at + 10.0 * np.array([-math.sin(by), 0.1, math.cos(by)])
            bones[tool.called(number)] = Bone(np.zeros((1, 3)), np.zeros((0, 3), dtype=int), rest, "", np.array([at, far]))
            at = far
        turn = Rotation.from_euler("y", -self.HEAD, degrees=True) * Rotation.from_euler("z", self.TIPPED, degrees=True)
        bones[tool.HEAD] = Bone(np.zeros((1, 3)), np.zeros((0, 3), dtype=int), rest, "", np.array([at, at + turn.apply([0.0, -2.0, 80.0])]))
        return bones, turn.apply([-1.0, 0.0, 0.0])

    def test_the_line_across_a_skull(self) -> None:
        # Lumps to both sides of the middle, no two pairs alike.
        lumps = np.random.default_rng(4).normal(size=(4000, 3)) * [0.4, 3.0, 5.0] + [6.0, 0.0, 0.0]
        lumps[:, 0] += 0.3 * np.sin(lumps[:, 1]) + 0.02 * lumps[:, 2] ** 2
        skull = np.concatenate([lumps, lumps * [-1.0, 1.0, 1.0]])
        for degrees in (14.0, -9.0):
            turn = Rotation.from_euler("yz", [degrees, 4.0], degrees=True)
            with patch.object(tool, "TENTH", 1):
                got = tool.across_of(turn.apply(skull) + [3.0, -20.0, 160.0])
            np.testing.assert_allclose(got, turn.apply([-1.0, 0.0, 0.0]), atol=2e-3)
        # Which end of the line is the right one is told by where the right side is.
        with patch.object(tool, "TENTH", 1), patch.object(tool, "RIGHT", np.array([1.0, 0.0, 0.0])):
            np.testing.assert_allclose(tool.across_of(turn.apply(skull)), -got, atol=2e-3)

    def test_the_neck_is_laid_straight_and_the_head_level(self) -> None:
        bones, across = self.bent()
        laid, told = tool.straightened(bones, across)
        self.assertEqual(list(laid), [*(f"back.{n}" for n in range(9, 0, -1)), "head"])
        self.assertAlmostEqual(told["head"], self.HEAD)
        self.assertAlmostEqual(told["tipped"], self.TIPPED)
        self.assertAlmostEqual(told["joint"], 4.0)
        self.assertAlmostEqual(told["back"], 2.0)
        # Five to the right of the vertebra behind it, and tipped by five.
        self.assertAlmostEqual(told["skull"], math.degrees(math.acos(math.cos(math.radians(5.0)) ** 2)), delta=0.02)
        moved = {name: (by[:3, :3] @ tool.ends_of(bones[name]).T).T + by[:3, 3] for name, by in laid.items()}
        end = tool.ends_of(bones["back.10"])[1]
        for name, ends in moved.items():
            np.testing.assert_allclose(ends[0], end, atol=1e-9, err_msg=name)
            end = ends[1]
        # Straight ahead of the chest's own end, a tenth of a length up in each, as it was.
        for name in list(moved)[:-1]:
            np.testing.assert_allclose(moved[name][1] - moved[name][0], [10.0, 1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(laid["head"][:3, :3] @ tool.arms.LAID @ across, [0.0, 0.0, 1.0], atol=1e-9)
        # The shortest way: the snout is straight ahead, and within a degree as far down as it was.
        ahead, up, right = moved["head"][1] - moved["head"][0]
        self.assertAlmostEqual(right, 0.0)
        self.assertAlmostEqual(math.degrees(math.atan2(up, ahead)), math.degrees(math.atan2(-2.0, 80.0)), delta=1.0)

    def test_a_straight_neck_is_left(self) -> None:
        bones, _ = self.bent()
        straight = {name: replace(one, ends=np.array([[0.0, -40.0, 10.0 * n], [0.0, -39.0, 10.0 * (n + 1)]])) if name != tool.HIPS else one for n, (name, one) in enumerate(bones.items())}
        laid, told = tool.straightened(straight, np.array([-1.0, 0.0, 0.0]))
        for by in laid.values():
            np.testing.assert_allclose(by, np.eye(4), atol=1e-9)
        self.assertEqual({name: round(one, 9) + 0.0 for name, one in told.items()}, dict.fromkeys(told, 0.0))

    def test_the_walk_swings_the_neck_once_it_is_straight(self) -> None:
        Walked.setUpClass()
        base = Walked.base
        by = {name: matrix(Rotation.from_euler("y", 2.0 + n, degrees=True).as_matrix(), np.array([0.1 * n, 0.0, 0.3])) for n, name in enumerate((*(f"back.{n}" for n in range(9, 0, -1)), "head"))}
        got = tool.swung(replace(base, laid=by), Walked.held, Wave(0.0, 0.0), Wave(0.0, 0.0))
        for name, one in by.items():
            np.testing.assert_allclose(got[f"{HOW}.{name}"], Walked.held[f"{HOW}.trunk"] @ one, atol=1e-9)
        np.testing.assert_allclose(replace(base, laid=by).begins("head"), by["head"][:3, :3] @ base.joint("head") + by["head"][:3, 3])
        np.testing.assert_allclose(base.begins("head"), base.joint("head"))
        # Where a bone begins is where it is turned about.
        bent = tool.swung(replace(base, laid=by), Walked.held, Wave(9.0, 0.53), Wave(6.0, 0.03))
        last = {name: bent[f"{HOW}.{name}"] @ np.r_[base.joint("head"), 1.0] for name in ("head", "back.1")}
        self.assertLess(float(np.abs(last["head"][:, :3] - np.einsum("kij,j->ki", bent[f"{HOW}.back.1"] @ np.linalg.inv(by["back.1"]) @ by["head"], np.r_[base.joint("head"), 1.0])[:, :3]).max()), 1e-9)


def scan(at: Any) -> Array:
    """From ahead, up and to the right to the scan's axes."""
    out: Array = np.linalg.inv(tool.arms.LAID) @ np.array(at, dtype=float)
    return out


APART = 1.3
FRONT = Scanned({}, scan([20.0, 0.0, 3.0]), scan([19.0, -2.0, 3.0]), scan([0.0, 0.0, 1.0]), scan([20.0, -4.0, 3.0]))
BACK = Scanned({}, scan([0.0, 1.0, 2.0]), scan([1.0, -2.0, 2.0]), scan([0.0, 0.0, 1.0]), scan([0.0, -5.0, 2.0]))
RANGES = (np.array([-60.0, -20.0, -20.0]), np.array([60.0, 20.0, 20.0]))
TAIL = 4


def animal() -> dict[str, Bone]:
    """A trunk with a skull of four corners at its end, a tail of four lengths, and a blade and a hand, as `bones_coat.bones_of` tells them."""
    level = matrix(tool.arms.LAID, np.array([0.0, 0.0, 2.0]) - tool.arms.LAID @ BACK.shoulder)
    column = strip(np.arange(-2.0, 32.0, 0.25), y=1.0, wide=0.5)
    skull = np.array([[1.0, 1.0, 33.0], [-1.0, 1.0, 33.0], [1.0, 1.0, 38.0], [-0.5, 2.0, 40.0]])
    many = len(column[0])
    out = {"trunk": Bone(np.vstack([column[0], skull]), np.vstack([column[1], [[many, many + 1, many + 2], [many + 1, many + 2, many + 3]]]), level, "trunk")}
    for n in range(1, TAIL + 1):
        near, far = -2.0 - 5.0 * (n - 1), -2.0 - 5.0 * n
        out[f"tail.{n}"] = Bone(*strip(np.linspace(far + 0.1, near - 0.1, 6), y=1.0, wide=0.3), level, "trunk", np.array([[0.0, 1.0, near], [0.0, 1.0, far]]))
    out["blade"] = Bone(FRONT.shoulder + [[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 1.0, 1.0]], np.array([[0, 1, 2]]), matrix(tool.arms.LAID, -tool.arms.LAID @ FRONT.shoulder), "blade")
    return out


# A walk takes about a second to work out, so each is worked out once.
REAL = tool.swung
KEPT: dict[tuple[Wave, Wave], dict[str, Any]] = {}


def swung(base: tool.Base, held: Any, hips: Wave, shoulders: Wave) -> dict[str, Any]:
    if (hips, shoulders) not in KEPT:
        KEPT[hips, shoulders] = REAL(base, held, hips, shoulders)
    return dict(KEPT[hips, shoulders])


def on_a_straight_neck(base: tool.Base, held: Any, hips: Wave, shoulders: Wave) -> dict[str, Any]:
    """The made-up animal's neck is straight, so the tool must have found nothing to lay straight but the head, which it was told points askew. The walk is then worked out as if that were straight too."""
    assert len(base.laid) == 10
    for name, one in base.laid.items():
        turn = Rotation.from_euler("y", 2.0 if name == "head" else 0.0, degrees=True).as_matrix()
        np.testing.assert_allclose(one[:3, :3], turn, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(one[:3, :3] @ base.joint(name) + one[:3, 3], base.joint(name), atol=1e-9, err_msg=name)
    return swung(base, held, hips, shoulders)


# The line across a head that points two degrees to the right.
ASKEW = Rotation.from_euler("y", -2.0, degrees=True).apply([-1.0, 0.0, 0.0])


class Walked(unittest.TestCase):
    """The made-up animal, its hips swinging nine degrees each way."""

    base: tool.Base
    held: dict[str, Any]
    now: dict[str, Any]
    hips = Wave(9.0, 0.53)
    shoulders = Wave(6.0, 0.03)

    @classmethod
    def setUpClass(cls) -> None:
        if hasattr(cls, "now"):
            return
        points = 21
        back = np.linspace(-0.5, 0.5, points)
        base = {"path": np.column_stack([np.full(points, 0.1), 0.7 * back, 0.7 + 0.1 * (2 * back) ** 2]).tolist(), "low": [-10.0, -20.0, -20.0], "high": [80.0, 20.0, 20.0]}
        foot = {"high": 0.8, "ahead": -0.05, "out": 0.2, "tip": [0.0] * 16 + [10.0, 20.0, 30.0, 40.0, 40.0], "swivel": np.linspace(0.0, 40.0, points).tolist()}
        walk = tool.walk.walked(FRONT, BACK, Gait(8.0, 0.75, 0.75, 0.5), base, foot, RANGES, (0.5, 0.25), 1.5, 2.0, True)
        cls.held = {"stride": np.array(8.0)} | {f"{HOW}.{name}": one for name, one in walk.items()} | {"still.trunk": walk["trunk"], "shape.blade.points": np.zeros((3, 3))}
        bones = animal()
        cls.base = tool.Base(FRONT, BACK, np.array(base["low"]), np.array(base["high"]), RANGES, tool.broken(bones, 4, backbone(APART, 1.0)))
        cls.now = swung(cls.base, cls.held, cls.hips, cls.shoulders)
        cls.moments = np.arange(tool.walk.MOMENTS)
        cls.share = cls.moments / tool.walk.MOMENTS

    moments: Any
    share: Any

    def place(self, name: str, end: int = 0, held: Any = None) -> Array:
        """Where a bone of the middle begins or ends at every moment."""
        held = self.now if held is None else held
        key = f"{HOW}.{name}" if f"{HOW}.{name}" in held else f"{HOW}.trunk"
        out: Array = held[key][:, :3, :3] @ self.base.joint(name, end) + held[key][:, :3, 3]
        return out

    def test_the_trunk_is_broken_at_every_joint(self) -> None:
        bones, whole = self.base.bones, animal()
        self.assertEqual([name for name in bones if name.startswith(("trunk", "back", "head"))], ["trunk", *(f"back.{n}" for n in range(24, 0, -1)), "head"])
        kept = np.concatenate([bones[name].points for name in ("trunk", *self.base.row)])
        self.assertEqual(sorted(map(tuple, kept.tolist())), sorted(map(tuple, whole["trunk"].points.tolist())))
        # The head has the skull and nothing else, and the hips all that is behind the last joint.
        np.testing.assert_allclose(bones["head"].points, whole["trunk"].points[-4:])
        self.assertLess(bones["trunk"].points[:, 2].max(), APART)
        self.assertGreater(bones["back.24"].points[:, 2].min(), APART - 0.26)
        self.assertEqual(bones["trunk"].points[:, 2].min(), -2.0)
        # Each has the faces between its own corners.
        for name in ("trunk", "back.24", "back.10", "head"):
            one = bones[name]
            self.assertLess(int(one.faces.max()), len(one.points))
            self.assertLess(float(np.ptp(one.points[one.faces][:, :, 2], axis=1).max()), 7.1)
        self.assertEqual(len(bones["head"].faces), 2)

    def test_what_each_hangs_from(self) -> None:
        bones = self.base.bones
        self.assertEqual([bones[name].after for name in ("back.24", "back.10", "back.1", "head", "blade")], ["trunk", "back.11", "back.2", "back.1", "back.10"])
        self.assertEqual([one.by for name, one in bones.items() if name != "blade"], [name for name in bones if name != "blade"])
        self.assertEqual(bones["blade"].by, "blade")
        names = tool.hang.sided(bones)
        self.assertEqual(names[-2:], ["right.blade", "left.blade"])
        heads, tails, parents = tool.hang.jointed(bones, names)
        for name in ("back.24", "back.17", "back.1", "head"):
            n = names.index(name)
            before = names[parents[n]]
            if before != "trunk":
                np.testing.assert_allclose(heads[n], tails[parents[n]])
        self.assertEqual([names[parents[names.index(name)]] for name in ("tail.1", "tail.2", "left.blade")], ["trunk", "tail.1", "back.10"])
        np.testing.assert_allclose(tails[names.index("head")], [-0.5, 2.0, 40.0])

    def test_the_hips_and_the_shoulders_point_as_the_waves_have_it(self) -> None:
        for name, by in (("trunk", self.hips), ("back.10", self.shoulders)):
            ahead = self.now[f"{HOW}.{name}"][:, :3, 0]
            np.testing.assert_allclose(np.degrees(np.arctan2(ahead[:, 2], ahead[:, 0])), by.at(self.share), atol=1e-6)
        head = self.now[f"{HOW}.head"][:, :3, :3]
        np.testing.assert_allclose(head, self.held[f"{HOW}.trunk"][:, :3, :3], atol=1e-9)
        # The hips' middle goes as it did, and every bone meets the next.
        np.testing.assert_allclose(self.now[f"{HOW}.trunk"][:, :3, 3], self.held[f"{HOW}.trunk"][:, :3, 3], atol=1e-9)
        for one, other in zip(self.base.row, self.base.row[1:], strict=False):
            np.testing.assert_allclose(self.place(one, 1), self.place(other), atol=1e-9)

    def test_every_joint_of_the_back_bends_as_much(self) -> None:
        ahead = np.stack([self.now[f"{HOW}.{name}"][:, :3, 0] for name in ("trunk", *self.base.row)], axis=1)
        bends = np.diff(np.degrees(np.arctan2(ahead[:, :, 2], ahead[:, :, 0])), axis=1)
        np.testing.assert_allclose(bends[:, :15], ((self.shoulders.at(self.share) - self.hips.at(self.share)) / 15.0)[:, None] * np.ones(15), atol=1e-6)
        np.testing.assert_allclose(bends[:, 15:], (-self.shoulders.at(self.share) / 10.0)[:, None] * np.ones(10), atol=1e-6)

    def test_the_tail_s_tip_stays_on_the_line(self) -> None:
        ends = tool.tail_ends(self.base, self.now)
        self.assertEqual(ends.shape, (48, TAIL + 1, 2))
        np.testing.assert_allclose(ends[:, -1, 1], 0.0, atol=1e-8)
        self.assertGreater(float(np.abs(ends[:, 1, 1]).max()), 0.5)
        # Seen from above, with the trunk a little raised.
        np.testing.assert_allclose(np.linalg.norm(np.diff(ends, axis=1), axis=2), 5.0, atol=1e-3)
        got = tool.in_tail(self.base, self.held, self.now, self.hips)
        self.assertLess(got["used"]["tip"], 1e-8)
        self.assertAlmostEqual(got["used"]["most"], float(0.5 * np.ptp(ends[:, :, 1], axis=0).max()))
        turn = np.column_stack([self.hips.at(self.share), wave.headings(ends)])
        self.assertAlmostEqual(got["used"]["joint"], float(np.abs(np.diff(turn, axis=1)).max()), places=6)
        # A stiff one is as far aside as its tip is behind.
        self.assertAlmostEqual(got["stiff"]["tip"], 22.0 * math.sin(math.radians(9.0)))
        self.assertAlmostEqual(got["long"], 20.0)
        self.assertGreater(got["limp"]["joint"], got["used"]["joint"])
        self.assertLess(got["limp"]["most"], got["used"]["most"])
        self.assertAlmostEqual(got["apart"], 2.0 * float(np.median(self.held[f"{HOW}.right.toes"][:, 2, 3])))

    def test_a_limp_tail_hangs_from_the_same_root(self) -> None:
        limp, used = (one[:, 0] - one[0, 0] for one in (tool.limp(self.base, self.held, self.hips), tool.tail_ends(self.base, self.now)))
        # Seen from above, with the trunk a little raised.
        np.testing.assert_allclose(limp, used, atol=1e-3)

    def test_a_tail_that_lay_crooked_is_not_bent_for_it(self) -> None:
        bones = dict(self.base.bones)
        *_, last = self.base.tail
        ends = np.array(bones[last].ends)
        ends[1] += [0.7, 0.0, 0.0]
        bones[last] = replace(bones[last], ends=ends)
        crooked, none = replace(self.base, bones=bones), Wave(0.0, 0.0)
        self.assertLess(tool.in_tail(crooked, self.held, tool.swung(crooked, self.held, none, none), none)["used"]["joint"], 0.01)

    def test_the_feet_stay_and_the_limbs_meet_them(self) -> None:
        for name in ("hand", "foot", "toes"):
            for side in tool.SIDES:
                np.testing.assert_array_equal(self.now[f"{HOW}.{side}.{name}"], self.held[f"{HOW}.{side}.{name}"])
        self.assertLess(tool.firm(self.base, self.now), 1e-9)
        joints = self.now[f"{HOW}.joints"]
        np.testing.assert_allclose(joints[:, :, [2, 5]], self.held[f"{HOW}.joints"][:, :, [2, 5]])
        for s, side in enumerate(tool.SIDES):
            for n, name in enumerate(("RHumerus", "RForearm", "hand", "RFemur", "RTibFib", "foot")):
                np.testing.assert_allclose(self.now[f"{HOW}.{side}.{name}"][:, :3, 3], joints[s, :, n], atol=1e-9)
        moved = {name: one.copy() for name, one in self.now.items()}
        moved[f"{HOW}.left.RTibFib"][3, 2, 3] += 0.25
        self.assertAlmostEqual(tool.firm(self.base, moved), 0.25)
        moved = {name: one.copy() for name, one in self.now.items()}
        moved[f"{HOW}.right.RForearm"][3, 0, 3] += 0.5
        self.assertAlmostEqual(tool.firm(self.base, moved), 0.5)
        # Each is told by its own length.
        for limb, one in (("front", FRONT), ("back", BACK)):
            self.assertAlmostEqual(tool.firm(replace(self.base, **{limb: SimpleNamespace(upper=one.upper, lower=one.lower + 0.125)}), self.now), 0.125, delta=0.02)

    def test_the_hips_carry_the_thighs(self) -> None:
        trunk = self.now[f"{HOW}.trunk"]
        for s, way in enumerate((1.0, -1.0)):
            np.testing.assert_allclose(self.now[f"{HOW}.joints"][s, :, 3], trunk[:, :3, :3] @ [0.0, 0.0, way * 2.0] + trunk[:, :3, 3], atol=1e-9)

    def test_the_shoulder_goes_as_it_did_along_the_way(self) -> None:
        before, joints = self.held[f"{HOW}.joints"], self.now[f"{HOW}.joints"]
        np.testing.assert_allclose(joints[:, :, 0, :2], before[:, :, 0, :2], atol=1e-9)
        # The blade is on the chest, only slid along it.
        chest = self.now[f"{HOW}.back.10"]
        by = chest @ np.linalg.inv(self.held[f"{HOW}.trunk"])
        level = self.base.bones["trunk"].rest
        for s, (side, way) in enumerate(tool.SIDES.items()):
            shoulder = self.held[f"{HOW}.trunk"] @ np.r_[level[:3, :3] @ (FRONT.shoulder * [way, 1.0, 1.0]) + level[:3, 3], 1.0]
            on = np.einsum("kji,kj->ki", by[:, :3, :3], joints[s, :, 0] - by[:, :3, 3]) - shoulder[:, :3]
            np.testing.assert_allclose(on[:, 1:], 0.0, atol=1e-9)
            np.testing.assert_allclose(on[:, 0], self.now[f"{HOW}.slide"][s], atol=1e-9)
            np.testing.assert_allclose(self.now[f"{HOW}.{side}.blade"][:, :3, :3], chest[:, :3, :3], atol=1e-12)

    def test_the_left_is_the_right_in_a_mirror_half_a_stride_later(self) -> None:
        for name in ("blade", "RHumerus", "RForearm", "RFemur", "RTibFib"):
            right, left = self.now[f"{HOW}.right.{name}"].copy(), tool.MIRROR @ self.now[f"{HOW}.left.{name}"] @ tool.MIRROR
            for one in (right, left):
                one[:, 0, 3] -= 8.0 * self.share
            np.testing.assert_allclose(left, np.roll(right, 24, axis=0), atol=1e-7)

    def test_no_swing_changes_nothing(self) -> None:
        got = tool.swung(self.base, self.held, Wave(0.0, 0.0), Wave(0.0, 0.0))
        for name, one in self.held.items():
            if name.startswith(f"{HOW}."):
                np.testing.assert_allclose(got[name], one, atol=1e-9, err_msg=name)
        self.assertNotIn("still.trunk", got)
        for name in (*self.base.row, *self.base.tail):
            np.testing.assert_allclose(got[f"{HOW}.{name}"], self.held[f"{HOW}.trunk"], atol=1e-9)

    def test_slid_by_hand(self) -> None:
        by = wave.about(np.array([10.0, 0.0, 0.0]), 90.0)
        by[:3, :3] = wave.about(np.zeros(3), 60.0)[:3, :3]
        by[:3, 3] = [1.0, 0.0, 0.0]
        shoulder = np.array([4.0, 5.0, 0.0])
        there, far = tool.slid(shoulder, 2.0, by)
        # The chest has the shoulder at 3 ahead and it should be at 6, by a way that goes half ahead.
        self.assertAlmostEqual(far, 6.0)
        np.testing.assert_allclose(there, [6.0, 5.0, 10.0 * math.sin(math.radians(60.0))])

    def test_how_far_the_shoulders_swing(self) -> None:
        # Six hundredths of the way the body goes over a hand that is down three quarters of eight.
        got = tool.shoulders_by(0.06, self.held, 0.75, FRONT)
        self.assertAlmostEqual(2.0 * 3.0 * math.sin(math.radians(got)), 0.06 * 6.0)

    def test_on_the_line(self) -> None:
        size = tool.on_line(self.base, self.hips)
        now = tool.swung(self.base, self.held, self.hips, self.hips.later(0.5, size))
        middle = 0.5 * (now[f"{HOW}.joints"][0, :, 0] + now[f"{HOW}.joints"][1, :, 0])
        slide = now[f"{HOW}.slide"].mean(axis=0)[:, None] * now[f"{HOW}.back.10"][:, :3, 0]
        self.assertLess(float(np.abs((middle - slide)[:, 2]).max()), 2e-3)
        self.assertGreater(size, 5.0)

    def test_what_the_walk_comes_to(self) -> None:
        tried = {name: (self.shoulders.later(0.0, size), swung(self.base, self.held, self.hips, self.shoulders.later(0.0, size))) for name, size in (("least", 3.0), ("middle", 6.0), ("most", 9.0))}
        got = tool.in_walk(self.base, self.held, self.now, tried, [1.0, 2.0, 3.0])
        self.assertAlmostEqual(got["slide"]["straight"], float(np.ptp(self.held[f"{HOW}.slide"][0])))
        self.assertAlmostEqual(got["slide"]["middle"], float(np.ptp(self.now[f"{HOW}.slide"][0])))
        self.assertGreater(got["slide"]["least"], got["slide"]["middle"])
        self.assertGreater(got["slide"]["middle"], got["slide"]["most"])
        self.assertAlmostEqual(got["aside"]["snout"], 0.5 * float(np.ptp(self.place("head", 1)[:, 2])))
        self.assertAlmostEqual(got["aside"]["shoulders"], 0.5 * float(np.ptp(self.place("back.10", 1)[:, 2])))
        self.assertEqual(got["thigh"]["recorded"], [1.0, 2.0, 3.0])
        joints, down = self.now[f"{HOW}.joints"][0], self.now[f"{HOW}.down"][0, :, 1]
        ahead = self.now[f"{HOW}.trunk"][:, :3, 0]
        told = np.degrees(np.arcsin(np.einsum("ki,ki->k", joints[:, 4] - joints[:, 3], ahead) / BACK.upper))[down]
        self.assertAlmostEqual(got["thigh"]["bent"], float(np.ptp(told)))
        self.assertNotAlmostEqual(got["thigh"]["straight"], got["thigh"]["bent"], places=1)
        for name, near, far, limb in (("front", 0, 2, FRONT), ("back", 3, 5, BACK)):
            both = self.now[f"{HOW}.joints"]
            self.assertAlmostEqual(got["longest"]["bent"][name], float(np.linalg.norm(both[:, :, far] - both[:, :, near], axis=2).max() / (limb.upper + limb.lower)))
        self.assertAlmostEqual(got["turns"]["straight"], tool.walk.quickest({name.removeprefix(f"{HOW}."): one for name, one in self.held.items() if name.startswith(HOW)}))
        self.assertAlmostEqual(got["turns"]["bent"], tool.walk.quickest({name.removeprefix(f"{HOW}."): one for name, one in self.now.items() if name.startswith(HOW)}))
        self.assertNotAlmostEqual(got["turns"]["bent"], got["turns"]["straight"], places=3)
        self.assertLess(got["firm"], 1e-9)
        moved = {name: one.copy() for name, one in self.now.items()}
        moved[f"{HOW}.left.RTibFib"][3, 2, 3] += 0.25
        self.assertAlmostEqual(tool.in_walk(self.base, self.held, moved, tried, [1.0, 2.0, 3.0])["firm"], 0.25)
        bend = tool.bend(self.hips, tried)
        self.assertAlmostEqual(bend["middle"], 2.0 * (9.0 + 6.0))
        self.assertAlmostEqual(bend["most"], 2.0 * (9.0 + 9.0))
        self.assertAlmostEqual(bend["halves"], 15.0)
        self.assertAlmostEqual(bend["joint"], 1.0)
        self.assertEqual(bend["joints"], 15)


class Skin(unittest.TestCase):
    """What `tools/bones_coat.py` learned for this: a trunk broken along its back."""

    def test_the_middle_comes_first_and_each_bone_goes_by_its_own(self) -> None:
        bones = {name: Bone(np.zeros((3, 3)), np.array([[0, 1, 2]]), np.eye(4), name) for name in ("trunk", "back.2", "head", "RFemur", "tail.1")}
        names = tool.hang.sided(bones)
        self.assertEqual(names, ["trunk", "back.2", "head", "tail.1", "right.RFemur", "left.RFemur"])
        held = {f"{HOW}.{name}": np.tile(np.diag([1.0 + n, 1.0, 1.0, 1.0]), (2, 1, 1)) for n, name in enumerate(names)}
        got = tool.hang.moves(bones, held)
        np.testing.assert_allclose(got[:4, 0, 0, 0], [1.0, 2.0, 3.0, 4.0])

    def test_the_skin_of_a_broken_trunk_is_the_trunk_s(self) -> None:
        names = ["trunk", "back.24", "head", "right.RFemur", *(name for name in ("right.blade", "right.RHumerus", "right.RForearm", "right.hand.palm", "right.RTibFib", "right.foot.palm"))]
        shares = np.zeros((200, len(names)))
        # The first of the skin is held by the hips and the thigh, the next by a vertebra and the thigh, and the rest by the pairs of the other joints.
        pairs = [("trunk", "right.RFemur"), ("back.24", "right.RFemur"), ("head", "right.RHumerus"), ("right.RHumerus", "right.RForearm"), ("right.RForearm", "right.hand.palm"), ("right.RFemur", "right.RTibFib"), ("right.RTibFib", "right.foot.palm")]
        for n, pair in enumerate(pairs):
            for name in pair:
                shares[n * 25 : (n + 1) * 25, names.index(name)] = 0.5
        got = tool.hang.rings(SimpleNamespace(shares=shares, names=names))  # type: ignore[arg-type]
        self.assertEqual(got["hip"].tolist(), list(range(50)))
        self.assertEqual(got["shoulder"].tolist(), list(range(50, 75)))


    def test_an_upper_arm_is_wrung_by_the_chest(self) -> None:
        asked: list[tuple[Any, ...]] = []

        def let_in(hung: Any, *more: Any) -> tuple[Any, Any]:
            asked.append((*more[:2], more[-1]))
            return hung, np.zeros(1)

        hung = SimpleNamespace(names=["trunk", "back.10", "right.RHumerus", "left.RHumerus", "right.hand.palm", "left.hand.palm"])
        ends = {name: (np.zeros(3), np.ones(3)) for name in ("RHumerus", "RForearm")}
        with patch.object(tool.hang, "let_in", let_in):
            tool.hang.helped(hung, ends, {"RHumerus": "back.10", "RForearm": "hand.palm"})  # type: ignore[arg-type]
        self.assertEqual(asked, [(f"{side}.{bone}", by.format(side), near) for side in ("right", "left") for bone, by, near in (("RHumerus", "back.10", True), ("RForearm", "{}.hand.palm", False))])

    def test_the_tail_s_study_passes_on_what_wrings_it(self) -> None:
        class Enough(Exception):
            pass

        asked: list[Any] = []

        def helped(_hung: Any, *more: Any) -> Any:
            asked.append(more)
            raise Enough

        ends: dict[str, Any] = {"RHumerus": (np.zeros(3), np.ones(3))}
        bones = {"trunk": Bone(np.zeros((3, 3)), np.array([[0, 1, 2]]), np.eye(4), "trunk")}
        aside = {name: patch.object(tool.hang, name, lambda *_: np.zeros((3, 1))) for name in ("fleshed", "shared", "moves", "rings")}
        with patch.object(tool.hang, "helped", helped), aside["fleshed"], aside["shared"], aside["moves"], aside["rings"], self.assertRaises(Enough):
            tool.back_there.walked(bones, {"points": np.zeros((3, 3)), "faces": np.array([[0, 1, 2, 2]])}, {}, ends, {"RHumerus": "back.10"})
        self.assertEqual(asked, [(ends, {"RHumerus": "back.10"})])


class Written(unittest.TestCase):
    def told(self, folder: Path, *more: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """The whole tool on the made-up animal, with what reads the scan and hangs the skin put aside."""
        Walked.setUpClass()
        hide = np.zeros((3, 3))
        np.savez(folder / "joined.npz", sha256=np.array(tool.arms.SCAN["sha256"]), points=hide, faces=np.array([[0, 1, 2, 2]]))
        np.savez(folder / "walk.npz", **Walked.held)
        names, count = [f"T{n}" for n in range(2)], 6
        np.savez(folder / "tail.npz", names=np.array(names), length=np.repeat([0, 1], count // 2), turns=np.tile(np.eye(3), (2, 1, 1)), moves=np.array([[0.0, 2.0, 1.0], [0.0, 2.0, 1.0]]), fronts=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 2.0]]))
        steps = [recorded(one, f"{one}1", Wave(size, 0.5).at(np.linspace(0.0, 0.8, 17)), 0.8, thigh=np.linspace(20.0, 100.0, 17)) for one, size in (("a", 7.0), ("b", 9.0), ("c", 8.0))]
        whole = recorded("a", "a1", Wave(7.0, 0.5).at(np.linspace(-0.2, 0.8, 21)), 1.0)
        meshes = {name: SimpleNamespace(points=np.zeros((2, 3))) for name in tool.SKULL}
        skin = {"out": [0.0, 0.001]}
        bones = animal()
        seen: list[Any] = []
        self.checked = checked = []

        def hung(bones_: Any, _made: Any, held: Any, ends: Any, by: Any) -> Any:
            seen.append((bones_, held, ends, by))
            return SimpleNamespace(points=hide, names=tool.hang.sided(bones_), shares=np.ones((3, 1)), moves=np.eye(4)[None, None]), skin

        put = [
            patch.object(tool.gator, "opened", lambda _: (steps, whole, {})), patch.object(tool, "lasting", lambda _: {"a1": 1.0, "b1": 1.0, "c1": 1.0}), patch.object(tool.gator, "in_the_air", lambda *_: 4),
            patch.object(tool.walk, "opened", lambda _: meshes), patch.object(tool.arms, "fitted", lambda _: (FRONT, None)), patch.object(tool.walk, "hind_leg", lambda _: BACK), patch.object(tool.hang, "as_walked", lambda *asked: checked.append(asked)),
            patch.object(tool.hang, "bones_of", lambda *asked: (seen.append(asked[-1]), (bones, {}))[1]), patch.object(tool.tailor, "backbone", lambda *asked: (seen.append(asked), backbone(APART, 1.0))[1]), patch.object(tool.back_there, "walked", hung), patch.object(tool, "swung", on_a_straight_neck), patch.object(tool, "across_of", lambda points: (seen.append(points), ASKEW)[1]),
        ]  # fmt: skip
        said = io.StringIO()
        with contextlib.ExitStack() as stack:
            for one in put:
                stack.enter_context(one)
            stack.enter_context(contextlib.redirect_stdout(said))
            tool.main(["--steps", "s.zip", "--scan", "a.zip", "--joined", str(folder / "joined.npz"), "--walk", str(folder / "walk.npz"), "--tail", str(folder / "tail.npz"), "--out", str(folder / "out" / "wave.json"), "--film", str(folder / "film" / "coat.npz"), *more])
        self.seen = seen
        with np.load(folder / "film" / "coat.npz") as kept:
            return said.getvalue(), json.loads((folder / "out" / "wave.json").read_text()), {name: kept[name] for name in kept.files}

    def test_what_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            line, table, kept = self.told(folder)
            self.assertIn("hips swing 8.0 degrees each way, and 3 of 3 steps are nearer", line)
            self.assertEqual(table["version"], "bones-v45")
            self.assertEqual(table["hips"]["steps"], [3, 3])
            self.assertEqual(table["hips"]["wave"], [8.0, 0.5])
            self.assertAlmostEqual(table["hips"]["whole"]["from"], -0.2)
            by = table["shoulders"]["by"]
            down = json.loads(tool.FOUR.read_text())["stride"]["front"]["down"]
            for size, part in zip(by, (0.025, 0.062, 0.099), strict=True):
                self.assertAlmostEqual(6.0 * math.sin(math.radians(size)), part * 8.0 * down, places=3)
            # A front foot comes down half a stride after the back one of its side, and the shoulders swing so much after the hips.
            self.assertAlmostEqual((table["shoulders"]["peak"] + 0.5) % 1.0, 0.5, places=6)
            self.assertAlmostEqual(table["bend"]["middle"], 2.0 * (8.0 + by[1]), delta=0.01)
            self.assertEqual(table["skin"]["bent"], {"out": [0.0, 0.001]})
            self.assertEqual(table["skin"]["straight"], json.loads(tool.BEFORE.read_text())["walk"])
            self.assertEqual(kept["names"].tolist()[:2], ["trunk", "back.24"])
            self.assertEqual(float(kept["stride"]), 8.0)
            # Three steps of seventeen moments and one of twenty-one that begins a fifth of a stride before the foot comes down.
            self.assertEqual(kept["steps.animal"].tolist(), ["a", "b", "c", "a"])
            self.assertEqual(np.bincount(kept["steps.whose"]).tolist(), [17, 17, 17, 21])
            self.assertAlmostEqual(float(kept["steps.share"][51]), -0.2)
            np.testing.assert_allclose(kept["steps.hips"][17:34], Wave(9.0, 0.5).at(np.linspace(0.0, 0.8, 17)), atol=1e-9)
            # The tail was put back as it was found, and the backbone read with it and without the skull.
            tail, (column, up, first), skull, (_, held, ends, wrung) = self.seen
            np.testing.assert_allclose(skull, animal()["trunk"].points[-4:])
            # The head was said to point two degrees to the right, and nothing else of the neck was bent.
            self.assertEqual({name: round(one, 3) + 0.0 for name, one in table["neck"].items()}, {"head": 2.0, "tipped": 0.0, "joint": 0.0, "skull": 2.0, "back": 0.0})
            ((mine, theirs),) = self.checked
            self.assertIn("trunk", mine)
            np.testing.assert_array_equal(theirs[f"{HOW}.trunk"], Walked.held[f"{HOW}.trunk"])
            np.testing.assert_allclose(tail.begin, [0.0, 2.0, 1.0])
            self.assertEqual([tail.whose[one].tolist() for one in ("T0", "T1")], [[0, 1, 2], [3, 4, 5]])
            self.assertEqual((up, first), (1.0, 1))
            self.assertLess(column[:, 2].max(), 32.0)
            self.assertEqual(column[:, 2].min(), -21.9)
            self.assertEqual(wrung["RHumerus"], "back.10")
            self.assertEqual(wrung["RFemur"], "trunk")
            self.assertEqual(sorted(ends), ["RFemur", "RForearm", "RHumerus"])
            # The skin was hung on the walk with the middle of the three swings.
            chest = held[f"{HOW}.back.10"][0, :3, 0]
            self.assertAlmostEqual(math.degrees(math.atan2(chest[2], chest[0])), by[1], places=3)
            again, _, _ = self.told(folder, "--verify")
            self.assertIn("agrees with", again)
            table["walk"]["slide"]["middle"] += 0.5
            (folder / "out" / "wave.json").write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found"):
                self.told(folder, "--verify")

    def test_a_skin_of_another_scan_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name, patch.dict(tool.arms.SCAN, {"sha256": "one"}):
            folder = Path(name)
            real = np.savez

            def spoiled(path: Any, **held: Any) -> None:
                real(path, **(held | ({"sha256": np.array("another")} if "sha256" in held else {})))

            with patch.object(np, "savez", spoiled), self.assertRaisesRegex(SystemExit, "another scan"):
                self.told(folder)

    def test_every_file_is_asked_for(self) -> None:
        self.assertFalse(tool.arguments(["--steps", "a", "--scan", "b"]).verify)
        for given in (["--steps", "a"], ["--scan", "b"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                tool.arguments(given)


if __name__ == "__main__":
    unittest.main()
