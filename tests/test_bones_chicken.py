"""A chicken walked in its own skin by another bird's stride, on a made-up bird and a made-up chicken with the same bones, one larger than the other."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import bones_bird as bird
import bones_chicken as tool
import bones_mend as mended
import test_bones_bird as model
from bones import gait, osim
from bones.gait import AHEAD, RIGHT, UP

FEMUR, SHIN, FOOT = tool.LEG
# The chicken's three long bones, how many times as large they are as the bird's, and its hips.
LONG, SIZE, HIPS, TILT = {FEMUR: 66.0, SHIN: 109.0, FOOT: 76.0}, {FEMUR: 1.4, SHIN: 1.3, FOOT: 1.5}, 1.2, -4.0
# From the walk's ahead, up and right to the scan's axes, in which the head is at the far end of less than nothing.
AXES = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
DOWN, MANY, SECONDS = 0.52, 60, 0.5
YAW = {"II": -24.0, "III": 1.0, "IV": 33.0}
# Each front toe: how far it is to the right of the foot's end, how long each of its pieces is, and how far its underside slopes.
FRONT = {"RHDIIa": (-9.0, 14.0, 6.0), "RHDIIIa": (0.0, 15.0, 4.0), "RHDIVa": (9.0, 13.0, -2.0)}
CELL = 3.0


def about(axis: Any, degrees: float) -> Any:
    return Rotation.from_rotvec(np.radians(degrees) * np.asarray(axis)).as_matrix()


def some_turn(seed: int) -> Any:
    return Rotation.random(random_state=seed).as_matrix()


def matrix(turn: Any, joint: Any, at: Any) -> Any:
    """What turns a thing so and puts its joint there."""
    return mended.matrix(turn, np.asarray(at) - turn @ np.asarray(joint))


def bone(long: float, seed: int) -> Any:
    """The corners of a bone that hangs down from nought, with a knob ahead at its upper end and one to the right at its lower."""
    some = np.random.default_rng(seed)
    y, t = some.uniform(-long, 0.0, 1500), some.uniform(0.0, 2.0 * np.pi, 1500)
    wide = 3.0 + 0.8 * np.cos(2.0 * t)
    out = np.stack([wide * np.cos(t), y, wide * np.sin(t)], axis=1)
    out[:, 0] += 5.0 * np.exp(-(((y + 6.0) / 6.0) ** 2))
    out[:, 2] += 4.0 * np.exp(-(((y + long - 9.0) / 5.0) ** 2))
    return out


def toe(long: float, slope: float, wide: float) -> Any:
    """The corners of a piece of a toe that hangs down, its upper side ahead: a wedge whose underside comes away from its line by so many degrees."""
    out = []
    for along, across in itertools.product(np.linspace(0.0, long, 8), np.linspace(-1.0, 1.0, 5)):
        out += [(across * wide, -along, -wide), (across * wide, -along, wide + along * np.tan(np.radians(slope)))]
    return np.array(out)


def hull(points: Any) -> Any:
    """Triangles over a cloud that face outwards."""
    found = ConvexHull(points)
    faces = found.simplices.astype(np.int64)
    a, b, c = (points[faces[:, n]] for n in range(3))
    inwards = np.einsum("ij,ij->i", np.cross(b - a, c - a), found.equations[:, :3]) < 0
    faces[inwards] = faces[inwards][:, ::-1]
    return faces


def told(first: float, last: float, at: Any) -> Any:
    """A wave that is so much as the foot comes down and so much at the end of its stand."""
    end = np.cos(2.0 * np.pi * DOWN)
    high = (first - last) / (1.0 - end)
    return first - high + high * np.cos(2.0 * np.pi * at)


@cache
def pelvis() -> Any:
    """The corners of a pelvis, ahead, up and right of the middle between its hips."""
    out = np.random.default_rng(5).uniform([-30.0, -6.0, -14.0], [40.0, 12.0, 14.0], (2500, 3))
    out[:, 1] += 8.0 * np.exp(-(((out[:, 0] - 25.0) / 8.0) ** 2))
    return np.concatenate([out, out * [1.0, 1.0, -1.0]])


@cache
def small() -> tool.Filmed:
    """The bird: its bones each in axes of their own, and its stride."""
    at = np.linspace(0.0, 1.0, MANY + 1)
    own = {name: some_turn(n) for n, name in enumerate(tool.LEG)}
    below = {FEMUR: told(32.0, 46.0, at), SHIN: told(108.0, 43.0, at), FOOT: told(50.0, 96.0, at)}
    # A bone that hangs points 90 degrees below level, and one that is told from behind is turned the other way.
    turns = {name: np.array([about(AHEAD, 2.0) @ about(RIGHT, float(tool.FACES[name] * (90.0 - one))) @ own[name].T for one in below[name]]) for name in tool.LEG}
    turns["trunk"] = np.array([about(AHEAD, 3.0 * np.sin(2.0 * np.pi * one)) @ about(RIGHT, 2.0 + 1.5 * np.sin(2.0 * np.pi * one)) for one in at])
    joints = {name: np.array([[0.0, 0.0, 0.0], [0.0, -LONG[name] / SIZE[name], 0.0]]) @ own[name].T for name in tool.LEG}
    points = {name: bone(LONG[name], n) / SIZE[name] @ own[name].T for n, name in enumerate(tool.LEG)}
    middle = np.array([3.0, -7.0, 1.0])
    pitch = np.where(at < 0.4, 8.0, 8.0 - 300.0 * (at - 0.4) * np.clip((1.0 - at) / 0.4, 0.0, 1.0))
    path = np.stack([4.0 * np.cos(4.0 * np.pi * at) + 100.0, 12.0 * np.sin(2.0 * np.pi * at)], axis=1)
    hips = np.array([middle + way * 15.0 * bird.BODY_AXES[:, 2] for way in (1.0, -1.0)])
    return tool.Filmed(turns, path, DOWN, SECONDS, joints, points, hips, pelvis() / HIPS @ bird.BODY_AXES.T + middle, YAW, pitch)


@cache
def large() -> tuple[tool.Scan, dict[str, Any]]:
    """The chicken as published, its leg straight down, with what puts every piece where it lay, and where its joints lay."""
    across = np.array([1.0, 0.06, 0.02]) / np.linalg.norm([1.0, 0.06, 0.02])
    hind = np.eye(4)
    hind[:3, :3] -= 2.0 * np.outer(across, across)
    joint, lay = np.array([22.0, 5.0, 8.0]), np.array([34.0, 3.0, -6.0])
    points, faces, at, places = {}, {}, {}, {"hip": lay}
    for n, (name, below) in enumerate(zip(tool.LEG, ("knee", "ankle", "toes"), strict=True)):
        points[name] = bone(LONG[name], n) @ AXES.T + joint
        at[name] = matrix(about([1.0, 0.0, 0.0], (50.0, -65.0, 20.0)[n]) @ about([0.0, 1.0, 0.0], 9.0 * n), joint, lay)
        joint = joint - [0.0, LONG[name], 0.0]
        lay = mended.moved(joint[None], at[name])[0]
        places[below] = lay
    hide = {}
    for n, (first, (right, long, slope)) in enumerate(FRONT.items()):
        base = joint + [right, 1.0 - n, 0.0]
        turn = about([1.0, 0.0, 0.0], 25.0 - 9.0 * n) @ at[FOOT][:3, :3]
        there = matrix(turn, base, mended.moved(base[None], at[FOOT])[0])
        for m, name in enumerate(tool.DIGITS[first]):
            along = np.array([0.0, -long * m, long * m * np.tan(np.radians(slope))])
            points[name], hide[name], at[name] = toe(long, slope, 1.5) + base + along, toe(long, slope, 3.0) + base + along, there
    base = joint + [-4.0, 6.0, 4.0]
    back = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    points[tool.FIRST], hide[tool.FIRST] = (toe(16.0, 0.0, wide) @ back.T + base for wide in (1.5, 3.0))
    at[tool.FIRST] = matrix(about([1.0, 0.0, 0.0], -15.0) @ at[FOOT][:3, :3], base, mended.moved(base[None], at[FOOT])[0])
    faces = {name: hull(one) for name, one in points.items()}
    # The bird's own pelvis, larger and tilted, midway between where the two hips lay.
    other = mended.moved(places["hip"][None], hind)[0]
    fore = np.array([0.0, 0.0, -1.0]) - across * -across[2]
    fore = fore / np.linalg.norm(fore)
    level = np.stack([fore, np.cross(across, fore), across], axis=1)
    trunk = pelvis() @ (level @ about(RIGHT, TILT)).T + 0.5 * (places["hip"] + other)
    return tool.Scan(points, faces, at, hide, hind, trunk, hull(trunk)), places


@cache
def walk() -> tuple[tool.Jointed, tool.Walk]:
    scan, _ = large()
    leg = tool.jointed(small(), scan)
    return leg, tool.walked(small(), scan, leg)


def put(name: str, points: Any, k: int) -> Any:
    """Some of a piece's published points where the walk has them at a moment."""
    scan, _ = large()
    return mended.moved(points, walk()[1].moves[name][k] @ scan.at[name])


class Bird(unittest.TestCase):
    """The bird's stride read from a made-up model of the published kind, against the same joints turned by hand."""

    COUNT, UPWARD, AGAIN = 30, 12, 22

    def deposit(self, down: Any = None) -> bird.Deposit:
        rows = model.stepped(self.COUNT, 0.0, 0.3)
        names = tuple(f"{own}_ground_force_v{axis}" for own in "LR" for axis in "xyz")
        forces, clock = np.zeros((self.COUNT, len(names))), 0.02 * np.arange(self.COUNT)
        forces[:, names.index("R_ground_force_vy")] = [5.0 * (k < self.UPWARD or k >= self.AGAIN) for k in range(self.COUNT)] if down is None else down
        shapes = {}
        for n, file in enumerate(("Pelvis", "R_Femur", "R_TBT_fibula", "R_TMT", *(f"R_Digit_{digit}" for digit in bird.DIGITS))):
            shapes[f"{file}.obj"] = osim.read_mesh(model.SQUARE.replace("0.02", f"0.0{n + 2}"), (3.0, 1.0, 1.0))
        return bird.Deposit(osim.read(model.written()), {"walk": (osim.Motion(model.COLUMNS, clock, rows), osim.Motion(names, clock, forces))}, shapes)

    def test_the_stride(self) -> None:
        deposit = self.deposit()
        film = tool.filmed(deposit)
        rows = model.stepped(self.COUNT, 0.0, 0.3)
        worlds = [model.by_hand(dict(zip(model.COLUMNS, rows[k], strict=True))) for k in range(self.AGAIN + 1)]
        self.assertEqual((film.down, len(film.path), film.pitch.shape), ((self.UPWARD - 0.5) / self.AGAIN, self.AGAIN + 1, (self.AGAIN + 1,)))
        self.assertAlmostEqual(film.seconds, 0.02 * self.AGAIN)
        gone = worlds[-1]["Body"][:3, 3] - worlds[0]["Body"][:3, 3]
        ahead = gone * [1.0, 0.0, 1.0] / np.linalg.norm(gone[[0, 2]])
        way = np.stack([ahead, UP, np.cross(ahead, UP)], axis=1)
        for name, body in ((FEMUR, "Right_thigh"), (SHIN, "Right_crus"), (FOOT, "Right_pes")):
            np.testing.assert_allclose(film.turns[name], [way.T @ world[body][:3, :3] for world in worlds], atol=1e-9)
            np.testing.assert_allclose(film.points[name], 1000.0 * deposit.shapes[tool.OF[name][1]].points)
        np.testing.assert_allclose(film.turns["trunk"], [way.T @ world["Body"][:3, :3] @ bird.BODY_AXES for world in worlds], atol=1e-9)
        np.testing.assert_allclose(film.path, [1000.0 * (world["Body"][:3, 3] @ way)[1:] for world in worlds], atol=1e-6)
        # A joint is one place, whichever of its two bones tells it, and it is the place both turn about, so it is one at every moment.
        still = model.by_hand(dict.fromkeys(model.COLUMNS, 0.0))
        bodies = ((FEMUR, "Right_thigh"), (SHIN, "Right_crus"), (FOOT, "Right_pes"))
        for world, ((one, body), (other, next_)) in itertools.product(worlds, itertools.pairwise(bodies)):
            np.testing.assert_allclose(mended.moved(film.joints[one][1:] / 1000.0, world[body]), mended.moved(film.joints[other][:1] / 1000.0, world[next_]), atol=1e-9)
        for (one, body), (other, next_) in itertools.pairwise(((FEMUR, "Right_thigh"), (SHIN, "Right_crus"), (FOOT, "Right_pes"))):
            np.testing.assert_allclose(mended.moved(film.joints[one][1:] / 1000.0, still[body]), mended.moved(film.joints[other][:1] / 1000.0, still[next_]), atol=1e-9)
        np.testing.assert_allclose(mended.moved(film.joints[FEMUR][:1] / 1000.0, still["Right_thigh"])[0], still["Right_thigh"][:3, 3], atol=1e-9)
        # The hips are told in the body's own axes, the right one first.
        back = np.linalg.inv(still["Body"])
        np.testing.assert_allclose(film.hips, [1000.0 * mended.moved(still[f"{side}_thigh"][None, :3, 3], back)[0] for side in ("Right", "Left")], atol=1e-6)

    def test_the_toes_ways(self) -> None:
        deposit = self.deposit()
        film = tool.filmed(deposit)
        rows = model.stepped(self.COUNT, 0.0, 0.3)
        still = model.by_hand(dict.fromkeys(model.COLUMNS, 0.0))
        base = mended.moved(mended.moved(film.joints[FOOT][1:] / 1000.0, still["Right_pes"]), np.linalg.inv(still["Right_digits"]))[0]
        self.assertEqual(sorted(film.yaw), ["II", "III", "IV"])
        for name in film.yaw:
            corners = deposit.shapes[f"R_Digit_{name}.obj"].points - base
            tip = corners[np.argmax(np.linalg.norm(corners, axis=1))]
            seen = []
            for k in range(self.AGAIN + 1):
                world = model.by_hand(dict(zip(model.COLUMNS, rows[k], strict=True)))
                # The way ahead, which the first test holds the thigh's turns to.
                way = world["Right_thigh"][:3, :3] @ film.turns[FEMUR][k].T
                there = way.T @ world["Right_digits"][:3, :3] @ tip
                seen.append((np.degrees(np.arctan2(there[2], there[0])), np.degrees(np.arcsin(there[1] / np.linalg.norm(tip)))))
            self.assertAlmostEqual(film.yaw[name], float(np.median(np.array(seen)[: self.UPWARD, 0])), 6)
            if name == "III":
                np.testing.assert_allclose(film.pitch, np.array(seen)[:, 1], atol=1e-6)

    def test_a_foot_that_never_leaves_the_ground_is_refused(self) -> None:
        for down in ([5.0] * 30, [0.0] * 5 + [5.0] * 10 + [0.0] * 15, [5.0] * 8 + [0.0] * 22):
            with self.assertRaisesRegex(SystemExit, "come down again"):
                tool.filmed(self.deposit(down))


class Laid(unittest.TestCase):
    def test_a_bone_is_laid_on_the_same_bone_however_it_is_turned(self) -> None:
        mine = bone(80.0, 3)
        for seed in range(4):
            turn = some_turn(20 + seed)
            # A cloud's own ways are told as a right hand has them, so that no bone is laid on its mirror image.
            self.assertAlmostEqual(float(np.linalg.det(tool.framed(mine @ turn.T)[1])), 1.0)
            one = tool.laid_on(mine, 1.3 * mine @ turn.T + [5.0, -3.0, 90.0])
            self.assertAlmostEqual(one.size, 1.3, 6)
            np.testing.assert_allclose(one.turn, turn, atol=1e-6)
            np.testing.assert_allclose(one.move, [5.0, -3.0, 90.0], atol=1e-4)

    def test_the_joints(self) -> None:
        leg, _ = walk()
        _, places = large()
        for joint, place in places.items():
            np.testing.assert_allclose(leg.joints[joint], place, atol=1e-4)
        for name in tool.LEG:
            self.assertAlmostEqual(leg.said[name]["size"], SIZE[name], 6)
            self.assertLess(leg.said[name]["off"][1], 1e-4)
        self.assertEqual(sorted(leg.said["joints"]), ["ankle", "knee"])
        self.assertLess(max(leg.said["joints"].values()), 1e-4)

    def test_a_joint_is_midway_between_what_its_two_bones_say(self) -> None:
        film = small()
        shifted = replace(film, joints={**film.joints, SHIN: film.joints[SHIN] + [[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]})
        leg = tool.jointed(shifted, large()[0])
        self.assertAlmostEqual(leg.said["joints"]["knee"], 2.0 * SIZE[SHIN], 4)
        self.assertAlmostEqual(float(np.linalg.norm(leg.joints["knee"] - large()[1]["knee"])), SIZE[SHIN], 4)

    def test_the_hips(self) -> None:
        scan, places = large()
        left = mended.moved(places["hip"][None], scan.hind)[0]
        axes, middle, said = tool.hips_in(small(), scan.trunk, places["hip"], left)
        self.assertAlmostEqual(said["size"], HIPS)
        self.assertAlmostEqual(said["tilt"], TILT)
        self.assertLess(said["off"], 1e-9)
        np.testing.assert_allclose(middle, 0.5 * (places["hip"] + left))
        # Right is from the left hip to the right one, and ahead is toward the head and a little down.
        np.testing.assert_allclose(axes[:, 2], (places["hip"] - left) / np.linalg.norm(places["hip"] - left), atol=1e-12)
        fore = np.array([0.0, 0.0, -1.0]) + axes[:, 2] * axes[2, 2]
        fore = fore / np.linalg.norm(fore)
        np.testing.assert_allclose(axes[:, 0], np.cos(np.radians(TILT)) * fore + np.sin(np.radians(TILT)) * np.cross(axes[:, 2], fore), atol=1e-12)
        self.assertLess(axes[1, 0], 0.0)
        self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0)

    def test_hips_that_fit_best_at_the_end_are_refused(self) -> None:
        scan, places = large()
        left = mended.moved(places["hip"][None], scan.hind)[0]
        for wrong in ({"SIZES": np.array([1.2, 1.3])}, {"SIZES": np.array([1.1, 1.2])}, {"TILTS": np.array([-4.0, 0.0])}, {"TILTS": np.array([-9.0, -4.0])}):
            with mock.patch.multiple(tool, **wrong), self.assertRaisesRegex(SystemExit, "at the end of what was tried"):
                tool.hips_in(small(), scan.trunk, places["hip"], left)


class Toes(unittest.TestCase):
    def test_where_a_bone_begins(self) -> None:
        points = np.array([[0.0, 5.0, 0.0], [4.0, 4.0, 2.0], [9.0, 2.9, 9.0], [1.0, -8.0, 1.0]])
        np.testing.assert_allclose(tool.begun(points, 1, 1.0), [2.0, 4.5, 1.0])
        np.testing.assert_allclose(tool.begun(points, 1, -1.0), [1.0, -8.0, 1.0])

    def test_a_thing_rests_on_the_longest_flat_of_its_underside(self) -> None:
        # Two flats below, the longer one going up by 3 in 4 ahead, and a longer still above that it cannot rest on.
        side = np.array([[0.0, 0.0], [8.0, 6.0], [-3.0, 0.0], [-3.0, 20.0], [8.0, 20.0]])
        turn, high = tool.flattest(np.column_stack([side, np.zeros(5)]))
        self.assertAlmostEqual(turn, -np.degrees(np.arctan2(3.0, 4.0)))
        self.assertAlmostEqual(high, 0.0)
        turn, high = tool.flattest(np.column_stack([side + [0.0, -5.0], np.zeros(5)]))
        self.assertAlmostEqual(high, 5.0 * 0.8)

    def test_a_toe_is_tipped_to_touch(self) -> None:
        stick = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        self.assertAlmostEqual(tool.touching(stick, np.array([0.0, 5.0, 0.0]), 0.0), -30.0, 6)
        self.assertAlmostEqual(tool.touching(stick, np.array([0.0, 7.0, 0.0]), 2.0), -30.0, 6)
        # One that points back goes down when it is turned the other way.
        self.assertAlmostEqual(tool.touching(-stick, np.array([0.0, 5.0, 0.0]), 0.0), 30.0, 6)
        # One that cannot reach is put as low as it may go, and one that is in the ground all along as high.
        self.assertAlmostEqual(tool.touching(stick, np.array([0.0, 50.0, 0.0]), 0.0), tool.TIPS[0])
        self.assertAlmostEqual(tool.touching(stick, np.array([0.0, -50.0, 0.0]), 0.0), tool.TIPS[1])

    def test_the_front_toes_stand(self) -> None:
        scan, _ = large()
        foot = about(RIGHT, 12.0) @ AXES.T
        joint = np.array([22.0, 5.0, 8.0]) - [0.0, sum(LONG.values()), 0.0]
        toes = tool.standing_toes(scan, YAW, joint, foot)
        lies = 0
        for digit, ones in tool.DIGITS.items():
            skin = np.vstack([scan.hide[name] for name in ones])
            there = mended.moved(skin, toes.flat[digit])
            self.assertAlmostEqual(float(there[:, 1].min()), -toes.high, 6)
            np.testing.assert_allclose(mended.moved(toes.base[digit][None], toes.flat[digit])[0], foot @ (toes.base[digit] - joint), atol=1e-9)
            # Down the published toe is ahead of the standing one, and it points as far to the right as the bird's.
            ahead = toes.flat[digit][:3, :3] @ [0.0, -1.0, 0.0]
            self.assertAlmostEqual(float(np.degrees(np.arctan2(ahead[2], ahead[0]))), YAW[tool.TOES[digit]], 6)
            self.assertAlmostEqual(float(np.degrees(np.arcsin(ahead[1]))), toes.pitch[digit], 6)
            self.assertAlmostEqual(float((toes.flat[digit][:3, :3] @ [0.0, 0.0, -1.0])[1]), np.cos(np.radians(toes.pitch[digit])), 9)
            slope = FRONT[digit][2]
            self.assertLess(toes.pitch[digit], slope + 1e-3)
            lies += abs(toes.pitch[digit] - slope) < 1e-3
        self.assertEqual(lies, 1)
        ends = mended.moved(np.vstack([scan.points[name] for name in tool.DIGITS["RHDIIIa"]]), toes.flat["RHDIIIa"])
        self.assertAlmostEqual(float(toes.tip[0]), float(ends[:, 0].max()))

    def test_the_first_toe_stays_out_of_the_ground(self) -> None:
        scan, _ = large()
        base = tool.begun(scan.points[tool.FIRST], 2, -1.0)
        foot = np.array([mended.matrix(AXES.T, [0.0, high, 0.0] - AXES.T @ base) for high in (20.0, 3.5, 1.0)])
        out, bent = tool.first_toe(scan, foot)
        np.testing.assert_allclose(out[:2], foot[:2])
        self.assertEqual(bent[:2].tolist(), [0.0, 0.0])
        self.assertAlmostEqual(float(mended.moved(scan.hide[tool.FIRST], out[2])[:, 1].min()), 0.0, 6)
        np.testing.assert_allclose(mended.moved(base[None], out[2])[0], [0.0, 1.0, 0.0], atol=1e-9)
        self.assertGreater(bent[2], 1.0)
        # It still points back, and is bent up.
        self.assertGreater((out[2][:3, :3] @ [0.0, 0.0, 1.0])[1], 0.0)

    def test_the_heel_lifts_late(self) -> None:
        steep = tool.tipped(small())
        stands = gait.standing(tool.MOMENTS, DOWN)
        self.assertEqual(steep.min(), 0.0)
        first = int(np.flatnonzero(steep > 0.0)[0])
        self.assertTrue(0.3 < first / tool.MOMENTS < 0.45)
        self.assertTrue((np.diff(steep[first : int(stands.sum())]) > 0.0).all())


class Walked(unittest.TestCase):
    def test_the_bones_stay_in_their_joints(self) -> None:
        leg, one = walk()
        hip = mended.moved(leg.joints["hip"][None], large()[0].hind)[0]
        for (before, behind), (n, joint) in zip(itertools.pairwise(("trunk", *tool.LEG)), enumerate(tool.JOINTS), strict=False):
            at = [np.einsum("kij,j->ki", one.moves[name], [*leg.joints[joint], 1.0])[:, :3] for name in (before, behind)]
            np.testing.assert_allclose(at[0], at[1], atol=1e-6)
            np.testing.assert_allclose(one.joints[n], at[0], atol=1e-6)
        np.testing.assert_allclose(one.joints[3], np.einsum("kij,j->ki", one.moves[FOOT], [*leg.joints["toes"], 1.0])[:, :3], atol=1e-6)
        # The left thigh is the right one in a mirror half a stride later, and its joint is where the trunk has the left hip.
        left = tool.left_of(one.moves[FEMUR], large()[0].hind, one.stride)
        np.testing.assert_allclose(np.einsum("kij,j->ki", left, [*hip, 1.0]), np.einsum("kij,j->ki", one.moves["trunk"], [*hip, 1.0]), atol=1e-5)

    def test_the_trunk_does_the_same_in_a_mirror_half_a_stride_later(self) -> None:
        _, one = walk()
        np.testing.assert_allclose(tool.left_of(one.moves["trunk"], large()[0].hind, one.stride), one.moves["trunk"], atol=1e-6)

    def test_a_standing_foot_stays_where_it_is(self) -> None:
        _, one = walk()
        scan, _ = large()
        stands = np.flatnonzero(gait.standing(tool.MOMENTS, DOWN))
        longest = np.vstack([scan.points[name] for name in tool.DIGITS[tool.LONGEST]])
        there = np.array([put("RHDIIIa", longest, k) for k in stands])
        tip = int(np.argmax(there[0][:, 0]))
        self.assertLess(float(np.ptp(there[:, tip], axis=0).max()), 1e-4)
        # With the published angles alone it would not have.
        self.assertGreater(one.said["planted"]["slid"][1], 0.5)
        self.assertGreater(one.said["planted"]["slid"][1], one.said["planted"]["slid"][0])
        # It is asked only while the foot stands. In the air it goes a stride.
        self.assertLess(one.said["planted"]["slid"][1], 0.2 * one.stride)

    def test_the_toes_lie_on_the_ground_until_the_heel_lifts(self) -> None:
        scan, _ = large()
        steep = tool.tipped(small())
        for k in range(0, tool.MOMENTS, 3):
            low = {name: float(put(name, scan.hide[name], k)[:, 1].min()) for name in tool.PIECES}
            if gait.standing(tool.MOMENTS, DOWN)[k]:
                self.assertGreater(low[tool.FIRST], -1e-6)
                self.assertGreater(min(low.values()), -1.5 if steep[k] else -1e-6)
                if not steep[k]:
                    for ones in tool.DIGITS.values():
                        self.assertAlmostEqual(min(low[name] for name in ones), 0.0, 5)

    def test_it_goes_round(self) -> None:
        _, one = walk()
        for name, moves in one.moves.items():
            after = moves[0].copy()
            after[0, 3] += one.stride
            steps = np.abs(np.diff(np.concatenate([moves, after[None]]), axis=0)).max(axis=(1, 2))
            self.assertLess(steps[-1], 1.5 * steps.max() if name == "trunk" else 1.05 * steps[:-1].max(), name)
        self.assertGreater(one.stride, 200.0)

    def test_the_angles(self) -> None:
        _, one = walk()
        end = int(gait.standing(tool.MOMENTS, DOWN).sum()) - 1
        angles = one.said["angles"]
        for n, name in enumerate(tool.LEG):
            np.testing.assert_allclose([angles["carried"]["down"][name], angles["carried"]["up"][name]], [(32.0, 108.0, 50.0)[n], (46.0, 43.0, 96.0)[n]], atol=1.0)
            # What is walked is no farther from what was published than the bone was turned to keep the foot in its place.
            turned = one.said["planted"]["turned"][name]
            self.assertGreater(turned, 0.5)
            for kind, off in (("published", 1e-6), ("walked", turned + 0.1)):
                spans = one.legs[kind][n + 1] - one.legs[kind][n]
                np.testing.assert_allclose(gait.below(spans, tool.FACES[name]), tool.PUBLISHED[name], atol=off)
                np.testing.assert_allclose(np.linalg.norm(spans, axis=1), LONG[name], atol=1e-4)
            self.assertAlmostEqual(angles["walked"]["down"][name], float(gait.below(one.joints[n + 1, 0] - one.joints[n, 0], tool.FACES[name])), 6)
            self.assertAlmostEqual(angles["walked"]["up"][name], float(gait.below(one.joints[n + 1, end] - one.joints[n, end], tool.FACES[name])), 6)
            self.assertAlmostEqual(float(one.said["bones"][name][1]), LONG[name], 4)
            self.assertAlmostEqual(float(one.said["bones"][name][0]), LONG[name] / SIZE[name], 6)
        # A knee is as open as the thigh is below level ahead and the shin below level behind, and the tilt to the side opens it no more.
        for when in ("down", "up"):
            self.assertAlmostEqual(angles["walked"][when]["knee"], sum(angles["walked"][when][name] for name in (FEMUR, SHIN)), delta=1.0)
            self.assertAlmostEqual(angles["walked"][when]["ankle"], 360.0 - 180.0 - 180.0 + sum(angles["walked"][when][name] for name in (SHIN, FOOT)), delta=1.0)

    def test_what_is_told_of_the_stride(self) -> None:
        leg, one = walk()
        said, longer = one.said["stride"], sum(LONG.values()) / sum(LONG[name] / SIZE[name] for name in tool.LEG)
        self.assertAlmostEqual(said["seconds"], SECONDS * np.sqrt(longer), 6)
        self.assertAlmostEqual(said["speed"], one.stride / said["seconds"])
        self.assertAlmostEqual(said["stands"], 100.0 * DOWN)
        self.assertAlmostEqual(said["sway"], 24.0 * longer, delta=0.1)
        self.assertAlmostEqual(said["bob"], 8.0 * longer, delta=0.1)
        self.assertAlmostEqual(said["over"]["hip"], float((one.joints[0, :, 1]).mean()), delta=0.5)
        self.assertAlmostEqual(said["over"]["toes"], float(one.joints[3, 5, 1]), 4)
        self.assertAlmostEqual(one.said["laid"]["hips"]["size"], HIPS)
        self.assertEqual(one.said["laid"][FEMUR], leg.said[FEMUR])
        toes = one.said["toes"]
        self.assertLess(max(toes["parted"][digit] for digit in tool.DIGITS), 6.0)
        self.assertTrue(0.6 < toes["lifts"] < 0.9)
        self.assertGreater(toes["steep"], 5.0)
        self.assertEqual(toes["yaw"], YAW)


class Skin(unittest.TestCase):
    def test_the_left_leg_is_the_right_one_half_a_stride_later(self) -> None:
        hind = np.diag([-1.0, 1.0, 1.0, 1.0])
        right = np.tile(np.eye(4), (6, 1, 1))
        right[:, :3, :3] = AXES.T
        right[:, 0, 3] = 10.0 * np.arange(6)
        left = tool.left_of(right, hind, 60.0)
        for k in range(6):
            # What is 5 to the left of the middle and 2 toward the head is 5 to the left, and 2 ahead of where the right one is.
            np.testing.assert_allclose(mended.moved(np.array([[-5.0, 1.0, -2.0]]), left[k])[0], [10.0 * k + 2.0, 1.0, -5.0], atol=1e-9)
        right[3, 1, 3] = 7.0
        np.testing.assert_allclose(tool.left_of(right, hind, 60.0)[:, 1, 3], [7.0, 0, 0, 0, 0, 0])

    def test_the_bones_and_their_rig(self) -> None:
        leg, one = walk()
        scan, places = large()
        names, points, faces, moves = tool.every_bone(scan, one)
        self.assertEqual((names[0], len(names), names[1], names[12]), ("trunk", 1 + 2 * 11, f"right.{FEMUR}", f"left.{FEMUR}"))
        np.testing.assert_allclose(points[12], mended.moved(points[1], scan.hind))
        self.assertEqual(faces[12].tolist(), faces[1][:, ::-1].tolist())
        self.assertEqual(moves.shape, (23, tool.MOMENTS, 4, 4))
        heads, tails, parents = tool.rig_of([*names, f"right.{FEMUR}.twist.1", f"left.{SHIN}.fold"], scan, leg)
        at = {name: n for n, name in enumerate(names)}
        np.testing.assert_allclose([heads[at[f"right.{SHIN}"]], tails[at[f"right.{SHIN}"]]], [places["knee"], places["ankle"]], atol=1e-4)
        np.testing.assert_allclose(heads[at[f"left.{FOOT}"]], mended.moved(places["ankle"][None], scan.hind)[0], atol=1e-4)
        np.testing.assert_allclose(heads[0], 0.5 * (heads[1] + heads[12]), atol=1e-9)
        above = {name: names[parents[n]] for name, n in at.items() if n}
        self.assertEqual({above[f"{side}.{FEMUR}"] for side in tool.SIDES}, {"trunk"})
        self.assertEqual((above[f"left.{SHIN}"], above["left.RHDIIIb"], above["right.RHDIb"], above["right.RHDIVa"]), (f"left.{FEMUR}", "left.RHDIIIa", f"right.{FOOT}", f"right.{FOOT}"))
        self.assertEqual((parents[0], names[parents[-2]], names[parents[-1]]), (-1, f"right.{FEMUR}", f"left.{FEMUR}"))
        self.assertAlmostEqual(float(np.linalg.norm(tails[-1] - heads[-1])), 0.25 * LONG[SHIN], 3)
        # A toe's piece begins at its upper end, and the next one where it ends.
        np.testing.assert_allclose(tails[at["right.RHDIIIa"]], heads[at["right.RHDIIIb"]], atol=2.5)

    def test_a_helper_at_a_joint(self) -> None:
        joint, moves = np.array([1.0, 2.0, 3.0]), np.tile(np.eye(4), (3, 2, 1, 1))
        moves[1, 1] = matrix(about(RIGHT, 80.0), joint, joint)
        hung = tool.Hung(np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64), np.array([[0.5, 0.5, 0.0], [0.7, 0.2, 0.1], [1.0, 0.0, 0.0]]), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), ["a", "b", "c"], moves)
        out = tool.folded(hung, "a", "b", joint)
        self.assertEqual(out.names, ["a", "b", "c", "b.fold"])
        np.testing.assert_allclose(out.shares, [[0, 0, 0, 1], [0.5, 0, 0.1, 0.4], [1, 0, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(out.moves[3], [np.eye(4), matrix(about(RIGHT, 40.0), joint, joint)], atol=1e-9)
        np.testing.assert_allclose(out.moves[:3], moves)


def far_from(cells: Any, ends: Any, wide: float) -> Any:
    """How far places are from a rod with round ends, less than nothing in it."""
    a, b = np.asarray(ends, dtype=float)
    along = np.clip((cells - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
    return np.linalg.norm(cells - a - along[..., None] * (b - a), axis=-1) - wide


@cache
def coated(touch: bool, more: tuple[tuple[str, tuple[tuple[float, ...], ...], float, str], ...] = ()) -> dict[str, Any]:
    """A skin of flat sides round the made-up chicken as it lay, told as tools/bones_coat_join.py tells one. Each front toe is joined to the foot, and where they `touch` they have grown together. `more` is rods beside these: what each is called, its two ends, how wide it is and what it is joined to."""
    scan, places = large()
    rods = {"trunk": (np.stack([scan.trunk.mean(axis=0) - [0.0, 0.0, 25.0], scan.trunk.mean(axis=0) + [0.0, 0.0, 25.0]]), 30.0)}
    line = [places[joint] for joint in tool.JOINTS]
    rods |= {name: (np.array(ends), 10.0) for name, ends in zip(tool.LEG, itertools.pairwise(line), strict=True)}
    for name in tool.PIECES:
        there = mended.moved(scan.points[name], scan.at[name])
        middle, ways, _ = tool.framed(there)
        reach = (there - middle) @ ways[:, 0]
        rods[name] = np.stack([middle + reach.min() * ways[:, 0], middle + reach.max() * ways[:, 0]]), 4.5
    every = {("trunk" if name == "trunk" else f"{side}.{name}"): (ends if side == "right" or name == "trunk" else mended.moved(ends, scan.hind), wide) for side in tool.SIDES for name, (ends, wide) in rods.items()}
    every |= {name: (np.array(ends), wide) for name, ends, wide, _ in more}
    corners = np.concatenate([ends for ends, _ in every.values()])
    low = corners.min(axis=0) - 36.0
    many = np.ceil((corners.max(axis=0) + 36.0 - low) / CELL).astype(int)
    cells = np.stack(np.meshgrid(*(np.arange(n) * CELL for n in many), indexing="ij"), axis=-1) + low
    fields = np.array([far_from(cells, ends, wide) for ends, wide in every.values()])
    field, names = fields.min(axis=0), list(every)
    joined = np.eye(len(names), dtype=bool)
    for side in tool.SIDES:
        pairs = [("trunk", f"{side}.{FEMUR}"), (f"{side}.{FEMUR}", f"{side}.{SHIN}"), (f"{side}.{SHIN}", f"{side}.{FOOT}"), (f"{side}.{FOOT}", f"{side}.{tool.FIRST}")]
        pairs += [(f"{side}.{before}", f"{side}.{name}") for ones in tool.DIGITS.values() for before, name in zip((FOOT, *ones), ones, strict=False)]
        pairs += [(f"{side}.{one}", f"{side}.{other}") for one, other in itertools.combinations(tool.DIGITS, 2)] if touch else []
        for one, other in [*pairs, *((name, onto) for name, _, _, onto in more)]:
            joined[names.index(one), names.index(other)] = joined[names.index(other), names.index(one)] = True
    # A gap is left between two pieces that are not joined, but not where the toes are to have grown together.
    for one, other in itertools.combinations(range(len(names)), 2):
        if not joined[one, other] and not (touch and "RHD" in names[one] and "RHD" in names[other]):
            field = np.where(np.maximum(fields[one], fields[other]) < 1.2 * CELL, np.maximum(field, 0.5 * CELL), field)
    # The sides of every cell within that has none beyond.
    within, quads, at = field < 0.0, [], []
    for way, sign in itertools.product(range(3), (1, -1)):
        bare = np.argwhere(within & ~np.roll(within, -sign, axis=way))
        two, three = (way + 1) % 3, (way + 2) % 3
        steps = np.zeros((4, 3))
        steps[:, way] = 0.5 * sign
        steps[:, two], steps[:, three] = (-0.5, 0.5, 0.5, -0.5), (-0.5, -0.5, 0.5, 0.5)
        at.append((bare[:, None] + (steps if sign > 0 else steps[::-1])).reshape(-1, 3))
        quads.append(np.arange(4 * len(bare)).reshape(-1, 4) + sum(len(one) for one in at[:-1]))
    places_, which = np.unique(np.concatenate(at), axis=0, return_inverse=True)
    part = np.where(field < 2.0 * CELL, fields.argmin(axis=0), -1)
    return {
        "sha256": np.array(tool.SOURCES["scan"]["sha256"]), "points": places_ * CELL + low, "faces": which.reshape(-1)[np.concatenate(quads)].astype(np.int64),
        "field": field.astype(np.float32), "part": part, "low": low, "cell": np.array(CELL), "joined": joined, "parts": np.array(names),
    }  # fmt: skip


def kept() -> dict[str, Any]:
    """The made-up chicken as tools/bones_mend.py writes one: every file's bones as published, with the piece of skin each is in."""
    scan, _ = large()
    names = [*mended.PIECES]
    at = dict.fromkeys(names, np.eye(4)) | {name: scan.at[name] for name in (*tool.LEG, *tool.PIECES)}
    at[mended.TRUNK] = matrix(some_turn(9), [1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    speck = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    out: dict[str, Any] = {"pieces": np.array(names), "at": np.array([at[name] for name in names]), "hind": scan.hind, "fore": np.diag([-1.0, 1.0, 1.0, 1.0])}
    for file, ones in mended.BONES.items():
        sheets = []
        for name in ones:
            if name == mended.TRUNK:
                sheets.append((mended.moved(scan.trunk, np.linalg.inv(at[name])), scan.trunk_faces))
            elif name not in scan.points or (file == "Pes" and name == FOOT):
                # A speck of bone beside the hips, or in the foot.
                sheets.append((speck + (scan.points[FOOT].mean(axis=0) if name == FOOT else scan.trunk.mean(axis=0)), np.array([[0, 1, 2]])))
            else:
                sheets.append((scan.points[name], scan.faces[name]))
        out[f"bone.{file}.points"], out[f"bone.{file}.faces"] = tool.hang.together(sheets)
        out[f"bone.{file}.piece"] = np.concatenate([np.full(len(points), names.index(name)) for name, (points, _) in zip(ones, sheets, strict=True)])
    return out | {f"skin.{name}.points": scan.hide[name] for name in tool.PIECES}


class Whole(unittest.TestCase):
    """The tool from end to end, with the made-up chicken in a skin of flat sides."""

    COARSE: ClassVar[Any] = {"CUBE": 3.0, "EVERY": 48, "SEEN": 24}

    def test_the_bones_by_their_pieces(self) -> None:
        wanted, _ = large()
        scan = tool.scanned(kept())
        self.assertEqual(sorted(scan.points), sorted(wanted.points))
        for name, points in wanted.points.items():
            extra = 3 if name == FOOT else 0
            np.testing.assert_allclose(scan.points[name][: len(points)], points)
            self.assertEqual((len(scan.points[name]), len(scan.faces[name])), (len(points) + extra, len(wanted.faces[name]) + extra // 3))
        # The trunk is put where it lay, with five specks of the head and the neck, and three of the one wing on both sides.
        np.testing.assert_allclose(scan.trunk[: len(wanted.trunk)], wanted.trunk, atol=1e-9)
        self.assertEqual(len(scan.trunk) - len(wanted.trunk), 3 * (5 + 2 * 3))
        self.assertEqual(int(scan.trunk_faces.max()), len(scan.trunk) - 1)
        wing = scan.trunk[-3:]
        np.testing.assert_allclose(wing, scan.trunk[-6:-3] * [-1.0, 1.0, 1.0])
        self.assertEqual(scan.trunk_faces[-1].tolist(), [len(scan.trunk) - 1, len(scan.trunk) - 2, len(scan.trunk) - 3])
        held = kept()
        with self.assertRaisesRegex(SystemExit, "not the ones the walk moves"), mock.patch.object(tool, "PIECES", (*tool.PIECES, "RHDVa")):
            tool.scanned(held)

    def run_on(self, folder: Path, *more: str) -> str:
        for name, one in (("apart", coated(touch=False)), ("touching", coated(touch=True)), ("mend", kept())):
            if not (folder / f"{name}.npz").exists():
                np.savez(folder / f"{name}.npz", **one)
        said = io.StringIO()
        flags = [f"--{flag}={folder / file}" for flag, file in (("bird", "bird.zip"), ("joined", "apart.npz"), ("touching", "touching.npz"), ("mended", "mend.npz"), ("out", "said.json"), ("film", "film.npz"))]
        with mock.patch.multiple(tool, **self.COARSE), mock.patch.multiple(tool.hang, APART=3.0, RING=0.1), mock.patch.object(tool.bird, "opened"), mock.patch.object(tool, "filmed", lambda _: small()), contextlib.redirect_stdout(said):
            tool.main([*flags, *more])
        return said.getvalue()

    def test_a_table_is_written_and_held_to(self) -> None:
        with tempfile.TemporaryDirectory() as where:
            folder = Path(where)
            said = self.run_on(folder)
            table = json.loads((folder / "said.json").read_text(encoding="utf-8"))
            self.assertIn(f"in strides of {table['stride']['millimetres']:.0f} mm; its skin keeps", said)
            with np.load(folder / "film.npz") as held:
                film = {name: held[name] for name in held.files}
            self.assertIn("agrees with", self.run_on(folder, "--verify"))
            for part, name in (("stride", "speed"), ("skin", "room")):
                wrong = json.loads(json.dumps(table))
                wrong[part][name] *= 1.02
                (folder / "said.json").write_text(json.dumps(wrong), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, f"not what was found: .*{name}"):
                    self.run_on(folder, "--verify")
        self.check_table(table)
        self.check_film(film, table)

    def check_table(self, table: Any) -> None:
        self.assertEqual(sorted(table["about"]), sorted(["units", *(name for name in table if name not in ("about", "version", "source", "chosen")), "supposed"]))
        skin, made = table["skin"], coated(touch=False)
        quads = made["points"][made["faces"]]
        by_hand = float(np.einsum("ij,ij->", quads[:, 0], np.cross(quads[:, 1], quads[:, 2])) + np.einsum("ij,ij->", quads[:, 0], np.cross(quads[:, 2], quads[:, 3]))) / 6000.0
        self.assertAlmostEqual(by_hand, float((made["field"] < 0).sum()) * CELL**3 / 1000.0, 6)
        self.assertAlmostEqual(skin["room"], by_hand, delta=0.001 * by_hand)
        self.assertEqual((skin["corners"], skin["faces"]), (len(made["points"]), len(made["faces"])))
        self.assertEqual(sorted(skin["ways"]), sorted([tool.BLEND, tool.DUAL, tool.STRUNG]))
        for way in skin["ways"].values():
            self.assertEqual(sorted(way["girth"]), sorted(tool.RINGS))
            self.assertGreater(way["room"][0], 0.9)
        thin = {way: min(low for low, _ in one["girth"].values()) for way, one in skin["ways"].items()}
        self.assertGreater(thin[tool.STRUNG], thin[tool.BLEND])
        # Each is asked of its own skin. Which is drawn out more is for the scan to say: cells of 3 mm are as wide as these toes' gaps.
        self.assertNotAlmostEqual(table["drawn_out"]["touching"], table["drawn_out"]["apart"], 1)
        self.assertGreater(min(table["drawn_out"].values()), 1.0)
        # The skin of flat sides is as thick round the foot's end as a cell and a half more than the toes it was made round.
        self.assertLess(max(table["ground"]["sole"]), 9.0)
        self.assertGreaterEqual(*table["ground"]["clear"])
        # The thigh lay turned by some fifty degrees, and the others by more than they are turned now.
        self.assertEqual(sorted(table["turns"]), sorted(tool.LEG))
        self.assertTrue(all(0.0 <= low <= high <= 180.0 for low, high in table["turns"].values()))

    def check_film(self, film: Any, table: Any) -> None:
        names = film["names"].tolist()
        self.assertEqual((len(names), len(set(names))), (23 + 2 * (tool.hang.HELPERS + 10), len(names)))
        self.assertEqual(film["moves"].shape, (len(names), tool.MOMENTS, 4, 4))
        np.testing.assert_allclose(film["shares"].sum(axis=1), 1.0, atol=1e-6)
        self.assertLessEqual(int((film["shares"] > 0).sum(axis=1).max()), tool.hang.KEEP)
        self.assertEqual((len(film["heads"]), len(film["tails"]), len(film["parents"])), (len(names),) * 3)
        self.assertAlmostEqual(float(film["stride"]), table["stride"]["millimetres"], 1)
        self.assertEqual(int(film["bones.whose"].max()), 22)
        self.assertEqual(len(film["bones.points"]), len(film["bones.whose"]))
        for kind in ("apart", "touching"):
            foot, faces = film[f"foot.{kind}.points"], film[f"foot.{kind}.faces"]
            self.assertGreater(len(foot), 100)
            self.assertLess(int(faces.max()), len(foot))
            # It is the right foot, near its joint.
            self.assertLess(float(np.linalg.norm(foot - film["foot.at"], axis=1).max()), 110.0)
        np.testing.assert_allclose(film["foot.at"], film["joints"][3, 24])
        self.assertEqual({kind: film[f"leg.{kind}"].shape for kind in ("tinamou", "published", "walked")}, dict.fromkeys(("tinamou", "published", "walked"), (4, 2, 3)))

    def test_a_skin_of_another_scan_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as where:
            folder = Path(where)
            np.savez(folder / "apart.npz", **(coated(touch=False) | {"sha256": np.array("0")}))
            with self.assertRaisesRegex(SystemExit, "another scan"):
                self.run_on(folder)

    def test_a_joint_with_next_to_no_skin_is_refused(self) -> None:
        shares = np.full((30, 2), 0.5)
        hung = tool.Hung(np.zeros((30, 3)), np.zeros((0, 3), dtype=np.int64), shares, np.zeros((0, 3)), np.zeros(0, dtype=np.int64), ["trunk", f"right.{FEMUR}"], np.zeros((2, 1, 4, 4)))
        with mock.patch.object(tool, "RINGS", {"hip": tool.RINGS["hip"]}):
            self.assertEqual(tool.rings(hung)["hip"].tolist(), list(range(30)))
            shares[19:] = [1.0, 0.0]
            with self.assertRaisesRegex(SystemExit, "only 19 corners of the skin are round the hip"):
                tool.rings(hung)

    def test_what_is_under_the_ground(self) -> None:
        moves = np.tile(np.eye(4), (2, 3, 1, 1))
        moves[1, :, 1, 3] = [-4.0, 0.0, 9.0]
        points = np.array([[0.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 4.0, 0.0]])
        hung = tool.Hung(points, np.zeros((0, 3), dtype=np.int64), np.array([[1.0, 0.0], [0.0, 1.0], [0.4, 0.6]]), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), ["trunk", "right.RHDIIa"], moves)
        # The lowest skin is the toe's at first and the trunk's at last, and the toe is highest at last.
        found = tool.stood(hung, range(3))
        np.testing.assert_allclose(found["sole"], [-2.0, 3.0])
        np.testing.assert_allclose(found["clear"], [9.4, -3.0])

    def test_how_far_each_bone_is_turned(self) -> None:
        moves = np.tile(np.eye(4), (4, 2, 1, 1))
        for n, turn in enumerate((10.0, 30.0, 90.0, 20.0)):
            moves[n, 1, :3, :3] = about(RIGHT, turn)
        hung = tool.Hung(np.zeros((1, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((1, 4)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), ["trunk", *(f"right.{name}" for name in tool.LEG)], moves)
        for name, turn in zip(tool.LEG, (20.0, 60.0, 70.0), strict=True):
            np.testing.assert_allclose(tool.turned_from(hung)[name], [0.0, turn], atol=1e-5)

    def test_what_is_drawn_out(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        moves = np.tile(np.eye(4), (2, 3, 1, 1))
        moves[1, 1, 0, 3], moves[1, 2, 0, 3] = 4.0, 1.0
        hung = tool.Hung(points, np.array([[0, 1, 2]]), np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), ["a", "b"], moves)
        self.assertAlmostEqual(tool.drawn_out(hung, range(3)), 5.0)
        self.assertAlmostEqual(tool.drawn_out(hung, [0, 2]), 2.0)


if __name__ == "__main__":
    unittest.main()
