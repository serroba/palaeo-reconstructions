"""A chicken that folds its wings: the tool on a made-up chicken with rods for wings, half open, whose fold is known."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import bones_chicken as stiff
import bones_mend as mended
import bones_wing as tool
import test_bones_chicken as model
from bones import wing

UPPER, FORE, HAND = mended.FORE
# The made-up wing's shoulder, from the middle of the trunk, and its lengths and how it lay half open: ahead, up and to the right.
SHOULDER, LONG, OPEN, ASIDE, WIDE = np.array([12.0, 12.0, 24.0]), (42.0, 40.0, 34.0), (92.0, 125.0), 40.0, 5.0
# How it is folded, as the made-up photograph shows it.
TRUE = tool.Lay(np.array([-0.9, 0.5, 0.35]), (37.0, 61.0), 18.0, 2.9, 0.0)


@cache
def middle() -> Any:
    """The middle of the made-up trunk, told ahead, up and to the right."""
    return tool.turned(model.large()[0].trunk.mean(axis=0)[None])[0]


@cache
def places() -> Any:
    """The wing's four places where it lay."""
    a, b, c = np.radians([OPEN[0], OPEN[1], ASIDE])
    flat = np.array([[LONG[0] * np.cos(a), LONG[0] * np.sin(a), 0.0], [0.0, 0.0, 0.0], [LONG[1], 0.0, 0.0], [LONG[1] - LONG[2] * np.cos(b), -LONG[2] * np.sin(b) * np.cos(c), LONG[2] * np.sin(b) * np.sin(c)]])
    flat = flat - flat[0]
    # The upper arm goes out to the right and a little up and back.
    turn = Rotation.align_vectors([[-0.25, 0.35, 0.9], [0.9, 0.3, 0.3]], [flat[1], flat[2] - flat[1]], weights=[100.0, 1.0])[0].as_matrix()
    return flat @ turn.T + middle() + SHOULDER


def rod(begin: Any, end: Any, wide: float, seed: int, many: int = 1500) -> Any:
    """Corners all over a rod with round ends."""
    some = np.random.default_rng(seed)
    way, long = wing.unit(end - begin), float(np.linalg.norm(end - begin))
    along = some.uniform(-wide, long + wide, many)
    out = some.normal(size=(many, 3))
    out = out - (out @ way)[:, None] * way
    beyond = np.maximum(np.maximum(-along, along - long), 0.0)
    return begin + along[:, None] * way + np.sqrt(wide**2 - beyond**2)[:, None] * out / np.linalg.norm(out, axis=1)[:, None]


@cache
def kept() -> dict[str, Any]:
    """What tools/bones_mend.py would write of it: a wing's bone is a thin rod that stops short of its joints, and its skin a thicker one."""
    out = model.kept()
    names = [str(one) for one in out["pieces"]]
    at = np.array(out["at"])
    for n, (file, name) in enumerate(zip(("Humerus", "Forearm", "Manus"), mended.FORE, strict=True)):
        begin, end = places()[n], places()[n + 1]
        short = 2.0 * wing.unit(end - begin)
        at[names.index(name)] = model.matrix(model.some_turn(20 + n), [3.0, 1.0, 2.0], [9.0, -4.0, n])
        home = np.linalg.inv(at[names.index(name)])
        bone = mended.moved(tool.in_scan(rod(begin + short, end - short, 1.5, n)), home)
        out |= {f"bone.{file}.points": bone, f"bone.{file}.faces": model.hull(bone), f"bone.{file}.piece": np.full(len(bone), names.index(name))}
        out[f"skin.{name}.points"] = mended.moved(tool.in_scan(rod(begin, end, WIDE, 10 + n)), home)
    return out | {"at": at}


@cache
def coated() -> dict[str, Any]:
    """Its joined skin."""
    rods, mirror = [], wings().mirror
    for side in ("right", "left"):
        ends = tool.in_scan(places() if side == "right" else wing.carried(places(), mirror))
        for n, name in enumerate(mended.FORE):
            rods.append((f"{side}.{name}", (tuple(ends[n].tolist()), tuple(ends[n + 1].tolist())), WIDE, f"{side}.{mended.FORE[n - 1]}" if n else "trunk"))
    made = model.coated(False, tuple(rods))
    return made | {"names": np.array(["Torso" if name == "trunk" else name for name in made["parts"]])}


@cache
def wings() -> tool.Wings:
    return tool.winged(kept())


@cache
def walked() -> dict[str, Any]:
    """What tools/bones_steady.py would write of it, with two bones for each leg: the trunk goes ahead and rises and falls, each thigh swings, and each foot is on the ground for half of the stride."""
    scan, where = model.large()
    made, moments, stride = coated(), 96, 120.0
    both = [scan.trunk, *(tool.in_scan(points) for name in mended.FORE for points in (wings().bones[name][0], wing.carried(wings().bones[name][0], wings().mirror)))]
    thigh = mended.moved(scan.points[stiff.LEG[0]], scan.at[stiff.LEG[0]])
    below = np.concatenate([mended.moved(scan.points[name], scan.at[name]) for name in (*stiff.LEG[1:], *stiff.PIECES)])
    hip, toe = where["hip"], below[below[:, 1].argmin()]
    names = [tool.TRUNK, f"right.{tool.THIGH}", f"right.{stiff.LONGEST}", f"left.{tool.THIGH}", f"left.{stiff.LONGEST}"]
    clouds = [np.concatenate(both), thigh, below, mended.moved(thigh, scan.hind), mended.moved(below, scan.hind)]
    shares = tool.hang.shared(tool.hang.filled(clouds, made, 3.0), made)
    at = np.arange(moments) / moments
    out = np.tile(np.eye(4), (len(names), moments, 1, 1))
    out[:, :, :3, :3] = level_axes().T
    out[0, :, :3, 3] = np.stack([stride * at, 200.0 + 3.0 * np.cos(4.0 * np.pi * at), np.zeros(moments)], axis=1)
    for side, late in (("right", 0.0), ("left", 0.5)):
        one = (at + late) % 1.0
        for name, place, swing in ((tool.THIGH, hip, 14.0), (stiff.LONGEST, toe, 0.0)):
            n, joint = names.index(f"{side}.{name}"), place if side == "right" else mended.moved(place[None], scan.hind)[0]
            for k in range(moments):
                turn = Rotation.from_euler("z", swing * np.cos(2.0 * np.pi * one[k]), degrees=True).as_matrix() @ level_axes().T
                there = out[0, k, :3, :3] @ joint + out[0, k, :3, 3]
                if name == stiff.LONGEST:
                    # Sixty ahead of the hip as it comes down, and then back with the ground; in the air it is thirty higher.
                    there = np.array([float(out[0, k, 0, 3] + (tool.level.AXES.T @ (hip if side == "right" else mended.moved(hip[None], scan.hind)[0]))[0] + 60.0 * (1.0 - 4.0 * one[k] if one[k] < 0.5 else 4.0 * one[k] - 3.0)), 0.0 if one[k] < 0.5 else 30.0, there[2]])
                out[n, k] = mended.matrix(turn, there - turn @ joint)
    heads = np.array([both[0].mean(axis=0), hip, toe, *mended.moved(np.array([hip, toe]), scan.hind)])
    held = [(scan.trunk, scan.trunk_faces)] + [(points, model.hull(points)) for points in clouds[1:]]
    points, faces = tool.hang.together(held)
    return {
        "points": made["points"], "faces": made["faces"], "shares": shares.astype(np.float32), "names": np.array(names), "moves": out, "stride": stride, "seconds": 0.5, "heads": heads, "tails": heads + [0.0, 20.0, 0.0], "parents": np.array([-1, 0, 1, 0, 3]),
        "sole": 0.0, "eye": np.zeros((moments, 3)), "rests": np.zeros(moments, dtype=bool), "joints": np.zeros((2, 3)), "bare": np.zeros(0, dtype=int),
        "bones.points": points, "bones.faces": faces, "bones.whose": np.repeat(np.arange(5), [len(one) for one, _ in held]),
    }  # fmt: skip


def level_axes() -> Any:
    """What takes the scan's ways to ahead, up and to the right, by rows."""
    return tool.level.AXES


class Flat(tool.Body):
    """A body with one flat side, which a limb laid as the true one is lies on with its last two lengths."""

    def __init__(self, point: Any, out: Any) -> None:
        self.point, self.out = point, out

    def at(self, points: Any) -> Any:
        return (points - self.point) @ self.out


@cache
def asked() -> tool.Asked:
    """What the true lay is the answer to."""
    there = TRUE.joints(places())
    out = wing.unit(np.cross(there[2] - there[1], there[3] - there[2]))
    hides = (wings().hides[FORE], wings().hides[HAND])
    one = tool.Asked(places(), wings().mirror, float(there[1, 1]) - 7.0, Flat(there[2], out), hides)
    return replace(one, body=Flat(there[2] + out * tool.resting(TRUE, one).mean(), out))


@cache
def seen() -> tool.Seen:
    """What the made-up photograph shows of the true lay."""
    there = TRUE.joints(places())
    far = wing.carried(there[1][None], wings().mirror)[0]
    ways = TRUE.dots * wing.shown(np.array([there[2] - there[1], there[3] - there[1], far - there[1]]), TRUE.looks)
    return tool.Seen(ways[0], ways[1], float(ways[2, 0]), TRUE.dots * 7.0)


class Bones(unittest.TestCase):
    def test_the_wing_is_taken_off_the_trunk(self) -> None:
        got = wings()
        self.assertEqual(list(got.bones), list(mended.FORE))
        whole = {tuple(one) for one in np.round(tool.turned(stiff.scanned(kept()).trunk), 6)}
        trunk = {tuple(one) for one in np.round(got.trunk[0], 6)}
        for points, _ in got.bones.values():
            self.assertTrue({tuple(one) for one in np.round(points, 6)} <= whole - trunk)
        self.assertTrue(trunk < whole)
        # The mirror takes the right shoulder to the left one.
        np.testing.assert_allclose(wing.carried(np.array([[1.0, 2.0, 3.0]]), got.mirror), [[1.0, 2.0, -3.0]], atol=1e-12)

    def test_how_deep_two_bones_are_in_each_other(self) -> None:
        box = np.stack([one.ravel() for one in np.meshgrid(*(np.arange(0.0, 10.5, 1.0),) * 3)], axis=1)
        box = box[(np.abs(box - 5.0) > 4.9).any(axis=1)]
        faces = model.hull(box)
        for apart, deep in ((12.0, 0.0), (7.0, 3.0)):
            for one, other in (((box, faces), (box + [apart, 0.3, 0.3], faces)), ((box + [apart, 0.3, 0.3], faces), (box, faces))):
                self.assertAlmostEqual(tool.into(one, other), deep, delta=0.5)
        # One that is wholly in a larger one is told too, whichever is asked first.
        small = box * 0.2 + 4.0
        self.assertAlmostEqual(tool.into((small, faces), (box, faces)), tool.into((box, faces), (small, faces)))
        self.assertGreater(tool.into((small, faces), (box, faces)), 4.0)

    def test_a_scan_without_a_wing_is_refused(self) -> None:
        bare = dict(kept())
        bare["bone.Manus.piece"] = bare["bone.Forearm.piece"][: len(bare["bone.Manus.piece"])]
        with self.assertRaisesRegex(SystemExit, "three bones of a wing"):
            tool.winged(bare)

    def test_ahead_up_and_right(self) -> None:
        # The scan's head is at less than nothing of its last way.
        np.testing.assert_allclose(tool.turned(np.array([[3.0, 2.0, -1.0]])), [[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(tool.in_scan(np.array([[1.0, 2.0, 3.0]])), [[3.0, 2.0, -1.0]])

    def test_where_its_joints_are(self) -> None:
        # The shoulder is in the trunk, where no bone of this one comes near. The others are between the ends of two rods.
        with mock.patch.object(tool, "MEETS", 60):
            got = tool.jointed(wings())
        np.testing.assert_allclose(got[1:3], places()[1:3], atol=1.5)
        # The tip is that of the skin, which goes on for its own thickness.
        beyond = places()[3] + WIDE * wing.unit(places()[3] - places()[2])
        self.assertLess(float(np.linalg.norm(got[3] - beyond)), tool.END)

    def test_where_two_bones_meet(self) -> None:
        one, other = (rod(np.array(a), np.array(b), 1.0, n, 4000) for n, (a, b) in enumerate((([0.0, 0.0, 0.0], [30.0, 0.0, 0.0]), ([34.0, 0.0, 0.0], [34.0, 40.0, 0.0]))))
        with mock.patch.object(tool, "MEETS", 40):
            np.testing.assert_allclose(tool.meeting(one, other), [32.0, 0.3, 0.0], atol=0.5)
            np.testing.assert_allclose(tool.meeting(one, other), tool.meeting(other, one))


class Photograph(unittest.TestCase):
    def test_what_is_read_from_it(self) -> None:
        got = tool.looked()
        # The bird looks to the left, so what is further left is nearer to its head, and what is further down is lower.
        np.testing.assert_allclose(got.wrist, [466.5 - 369.7, 307.7 - 390.5])
        np.testing.assert_allclose(got.tip, [466.5 - 494.7, 307.7 - 468.0])
        self.assertAlmostEqual(got.gap, 69.0)
        self.assertAlmostEqual(got.over, 290.0 - 307.7)

    def test_dots_that_are_moved(self) -> None:
        was, got = tool.looked(), tool.looked(np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]))
        np.testing.assert_allclose(got.wrist - was.wrist, [1.0 - 4.0, 2.0 - 8.0])
        np.testing.assert_allclose(got.tip - was.tip, [1.0 - 16.0, 2.0 - 32.0])
        self.assertAlmostEqual(got.gap - was.gap, -64.0)
        self.assertAlmostEqual(got.over - was.over, 128.0 - 2.0)

    def test_the_true_lay_misses_nothing(self) -> None:
        np.testing.assert_allclose(tool.misses(TRUE, asked(), seen()), np.zeros(6), atol=1e-9)
        np.testing.assert_allclose(tool.resting(TRUE, asked()), np.zeros(2), atol=0.2)

    def test_what_is_missed_is_told_in_millimetres(self) -> None:
        other = replace(seen(), wrist=seen().wrist + [2.9, 0.0], tip=seen().tip + [0.0, 5.8], gap=seen().gap - 2.9, over=seen().over + 8.7)
        np.testing.assert_allclose(tool.misses(TRUE, asked(), other), [-1.0, 0.0, 0.0, -2.0, 1.0, -3.0], atol=1e-9)

    def test_the_fold_is_found_again(self) -> None:
        got = tool.folded(asked(), seen())
        np.testing.assert_allclose(got.open, TRUE.open, atol=1.0)
        self.assertAlmostEqual(got.looks, TRUE.looks, delta=1.0)
        self.assertAlmostEqual(got.dots, TRUE.dots, delta=0.05)
        np.testing.assert_allclose(got.joints(places()), TRUE.joints(places()), atol=1.2)
        self.assertLess(got.cost, 0.01)

    def test_it_is_found_from_nearby_alone(self) -> None:
        near = replace(TRUE, turn=TRUE.turn + 0.1, open=(42.0, 55.0), looks=22.0)
        with mock.patch.object(tool, "begun", side_effect=AssertionError):
            got = tool.folded(asked(), seen(), near=near)
        np.testing.assert_allclose(got.open, TRUE.open, atol=1.0)

    def test_hinges_that_are_given(self) -> None:
        got = tool.folded(asked(), seen(), hinges=(50.0, 70.0))
        self.assertEqual(got.open, (50.0, 70.0))
        self.assertGreater(got.cost, 0.05)
        # With the true ones and nothing asked of the body, the photograph alone tells the rest.
        free = tool.folded(replace(asked(), body=Flat(np.array([900.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))), seen(), hinges=TRUE.open, touch=False)
        np.testing.assert_allclose(free.joints(places()), TRUE.joints(places()), atol=0.05)
        self.assertLess(free.cost, 1e-6)

    def test_where_it_is_sought_from(self) -> None:
        for rises, out, rolled in tool.FROM:
            row = places() @ np.eye(3)
            there = wing.placed(row, wing.posed(row, tool.begun(row, rises, out, rolled), OPEN))
            np.testing.assert_allclose(tool.pointed(there), (rises, out), atol=1e-6)
        one, other = (wing.placed(places(), wing.posed(places(), tool.begun(places(), 12.0, 0.0, rolled), OPEN)) for rolled in (0.0, 90.0))
        np.testing.assert_allclose(one[1], other[1], atol=1e-9)
        self.assertGreater(float(np.linalg.norm(one[2] - other[2])), 20.0)

    def test_how_an_upper_arm_points(self) -> None:
        row = np.array([[0.0, 0.0, 0.0], [-10.0, 10.0 * np.sqrt(2.0), 10.0]])
        np.testing.assert_allclose(tool.pointed(row), (45.0, 45.0))

    def test_what_is_told_of_a_lay(self) -> None:
        got = tool.told(TRUE, asked(), seen())
        self.assertAlmostEqual(got["turned"], float(np.degrees(np.linalg.norm(TRUE.turn))))
        self.assertEqual((got["open"], got["looks"], got["dots"]), ([37.0, 61.0], 18.0, 2.9))
        self.assertAlmostEqual(got["off"], 0.0, places=9)
        wrong = tool.told(TRUE, asked(), replace(seen(), gap=seen().gap + 2.9 * 6.0))
        self.assertAlmostEqual(wrong["off"], 6.0 / np.sqrt(6.0))
        np.testing.assert_allclose((got["rises"], got["out"]), tool.pointed(TRUE.joints(places())))

    def test_what_the_chart_shows(self) -> None:
        got = tool.pictured(TRUE, asked(), replace(seen(), tip=seen().tip + [2.9, 0.0]))
        np.testing.assert_allclose(got["here"]["wrist"], got["photograph"]["wrist"])
        np.testing.assert_allclose(np.subtract(got["photograph"]["tip"], got["here"]["tip"]), [1.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(got["here"]["far elbow"], got["photograph"]["far elbow"])
        self.assertAlmostEqual(got["here"]["back"], -7.0)
        self.assertAlmostEqual(got["photograph"]["back"], -7.0)
        self.assertAlmostEqual(float(np.hypot(*got["here"]["shoulder"])), float(np.linalg.norm(wing.shown(TRUE.joints(places())[0] - TRUE.joints(places())[1], TRUE.looks))))


class Beside(unittest.TestCase):
    def test_how_steep_a_line_in_a_picture_is(self) -> None:
        # To the right is towards the tail, and down is more.
        self.assertAlmostEqual(tool.line(((0, 0), (10, 10))), 45.0)
        self.assertAlmostEqual(tool.line(((10, 10), (0, 0))), 45.0)
        self.assertAlmostEqual(tool.line(((0, 0), (10, -10))), -45.0)

    def test_the_mounted_skeletons(self) -> None:
        got = tool.mounted()
        self.assertEqual(list(got), list(tool.MOUNTS))
        def steep(x: float, y: float) -> float:
            return float(np.degrees(np.arctan2(y, x)))
        back = steep(295.0, 3.0)
        # The elbow is 78 dots higher than the shoulder, the wrist 130 lower than the elbow's end, and the hand's end 190 lower than its beginning.
        self.assertAlmostEqual(got["Chicken skeleton"]["upper arm"], back + steep(593.0, 78.0))
        self.assertAlmostEqual(got["Chicken skeleton"]["forearm"], back + steep(665.0, 130.0))
        self.assertAlmostEqual(got["Chicken skeleton"]["hand"], steep(260.0, 190.0) - back)

    def test_how_far_the_back_rises(self) -> None:
        x, z = (one.ravel() for one in np.meshgrid(np.arange(30.0, 110.0, 0.5), np.arange(-20.0, 20.5, 1.0)))
        for rises in (0.0, 7.0):
            top = 50.0 - np.tan(np.radians(rises)) * x
            # Away from the middle there is something higher, which is not the back's.
            high = np.stack([x, np.where(np.abs(z) < tool.MIDDLE, top, 90.0), z], axis=1)
            self.assertAlmostEqual(tool.notarium(np.concatenate([high, high - [0.0, 30.0, 0.0]])), rises, delta=0.05)


class Rested(unittest.TestCase):
    def test_when_a_foot_is_under_its_hip(self) -> None:
        # The foot goes from sixty ahead of the hip to sixty behind in the first half of the stride.
        self.assertEqual(tool.standing(walked()), 24)
        self.assertEqual(tool.standing(walked(), "left"), 72)

    def test_the_thigh_is_where_it_stands(self) -> None:
        film, made = walked(), coated()
        names = [str(one) for one in film["names"]]
        with mock.patch.object(tool, "BODY", ("Torso",)):
            for side in ("right", "left"):
                n = names.index(f"{side}.{tool.THIGH}")
                for k in (0, 48):
                    body = tool.borne(made, film, k, side)
                    joint, knee = film["heads"][n], np.array([model.large()[1]["knee"]])
                    knee = knee if side == "right" else mended.moved(knee, model.large()[0].hind)
                    there = mended.moved(np.stack([joint, 0.5 * (joint + knee[0])]), np.linalg.inv(film["moves"][0, k]) @ film["moves"][n, k])
                    # The thigh's rod is ten thick, and its middle is so deep in it.
                    np.testing.assert_array_less(body.at(tool.turned(there)), -5.0)
                    # Near the knee it is where it was brought to, and not where it lay.
                    low = mended.moved((joint + 0.8 * (knee[0] - joint))[None], np.linalg.inv(film["moves"][0, k]) @ film["moves"][n, k])
                    self.assertLess(float(body.at(tool.turned(low))[0]), -4.5)
                lay = tool.borne(made, film, 0, side).at(tool.turned(film["points"]))
                self.assertGreater(float(lay.max()), 30.0)

    def test_places_are_asked_ahead_up_and_right(self) -> None:
        full = np.zeros((30, 30, 30), dtype=bool)
        full[20:25, 5:10, 2:6] = True
        body = tool.Body(wing.Field.of(full, np.zeros(3), 1.0, 5))
        # The scan's 22, 7 and 4 are 4 behind, 7 up and 22 to the right.
        self.assertLess(float(body.at(np.array([[-4.0, 7.0, 22.0]]))[0]), 0.0)
        self.assertGreater(float(body.at(np.array([[22.0, 7.0, 4.0]]))[0]), 2.0)
        self.assertAlmostEqual(body.rests(np.array([[-4.0, 11.5, 22.0]] * 3), 2.0), 2.0)


class Skin(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with mock.patch.multiple(stiff, **model.Whole.COARSE):
            cls.shares, cls.names = tool.shares_of(wings(), walked(), coated())

    def test_the_trunk_gives_the_wings_what_was_theirs(self) -> None:
        was = walked()["shares"].astype(float)
        self.assertEqual(self.names, [f"{side}.{name}" for side in tool.hang.SIDES for name in mended.FORE])
        self.assertEqual(self.shares.shape, (len(was), was.shape[1] + 6))
        # Everything else keeps what it had.
        np.testing.assert_allclose(self.shares[:, 1 : was.shape[1]], was[:, 1:], atol=1e-12)
        np.testing.assert_allclose(self.shares[:, 0] + self.shares[:, was.shape[1] :].sum(axis=1), was[:, 0], atol=1e-9)
        # The corners round each bone of the wings are mostly its own.
        points = tool.turned(walked()["points"])
        for side in tool.hang.SIDES:
            row = places() if side == "right" else wing.carried(places(), wings().mirror)
            for n, name in enumerate(mended.FORE):
                near = np.linalg.norm(points - 0.5 * (row[n] + row[n + 1]), axis=1) < 9.0
                self.assertGreater(int(near.sum()), 10)
                self.assertGreater(float(self.shares[near, was.shape[1] + self.names.index(f"{side}.{name}")].mean()), 0.6)

    def hung(self, gone: Any) -> Any:
        film, many = walked(), len(gone)
        moves = np.concatenate([film["moves"][:, :many], film["moves"][0, :many] @ tool.wing_moves(places(), wings().mirror, TRUE, np.asarray(gone))])
        marks = tool.in_scan(wings().bones[UPPER][0]), np.full(len(wings().bones[UPPER][0]), 5)
        return tool.strung(film, self.shares, self.names, moves, places(), wings().mirror, marks)

    def test_the_left_wing_is_the_right_one_in_a_mirror(self) -> None:
        moves = tool.wing_moves(places(), wings().mirror, TRUE, np.array([0.0, 0.4, 1.0]))
        self.assertEqual(moves.shape, (6, 3, 4, 4))
        np.testing.assert_allclose(moves[:, 0], np.tile(np.eye(4), (6, 1, 1)), atol=1e-9)
        there = wing.carried(tool.in_scan(TRUE.joints(places())[2:]), np.eye(4))
        np.testing.assert_allclose(wing.carried(tool.in_scan(places()[2:]), moves[2, 2]), there, atol=1e-9)
        for n in range(3):
            left = wing.carried(tool.in_scan(wing.carried(places()[n : n + 2], wings().mirror)), moves[3 + n, 1])
            right = tool.turned(wing.carried(tool.in_scan(places()[n : n + 2]), moves[n, 1]))
            np.testing.assert_allclose(tool.turned(left), wing.carried(right, wings().mirror), atol=1e-9)

    def test_its_helpers(self) -> None:
        hung = self.hung([0.0, 1.0])
        for side in tool.hang.SIDES:
            self.assertEqual([name for name in hung.names if name.startswith(f"{side}.{UPPER}.")], [*(f"{side}.{UPPER}.twist.{n}" for n in range(1, tool.hang.HELPERS + 1)), f"{side}.{UPPER}.fold"])
            for name in (FORE, HAND):
                self.assertEqual([one for one in hung.names if one.startswith(f"{side}.{name}.")], [f"{side}.{name}.fold"])
        np.testing.assert_allclose(hung.shares.sum(axis=1), 1.0, atol=1e-9)
        self.assertLessEqual(int((hung.shares > 0.0).sum(axis=1).max()), tool.hang.KEEP)
        # The upper arm's twist is let in at the shoulder: the helper that is turned the most holds the skin there, and the bone alone what is by the elbow.
        for side in tool.hang.SIDES:
            row = tool.in_scan(places() if side == "right" else wing.carried(places(), wings().mirror))
            along = (hung.points - row[0]) @ (row[1] - row[0]) / ((row[1] - row[0]) @ (row[1] - row[0]))
            most, alone = (hung.shares[:, hung.names.index(name)] for name in (f"{side}.{UPPER}.twist.{tool.hang.HELPERS}", f"{side}.{UPPER}"))
            self.assertLess(float(along @ most / most.sum()) + 0.2, float(along @ alone / alone.sum()))
        # A helper in the elbow is turned half as far as the elbow is closed, and stays in it.
        fold, upper, fore = (hung.moves[hung.names.index(name), 1] for name in (f"right.{FORE}.fold", f"right.{UPPER}", f"right.{FORE}"))
        whole, half = (np.degrees(Rotation.from_matrix(one[:3, :3].T @ upper[:3, :3]).magnitude()) for one in (fore, fold))
        self.assertAlmostEqual(whole, OPEN[0] - TRUE.open[0], places=5)
        self.assertAlmostEqual(half, 0.5 * whole, places=5)
        elbow = tool.in_scan(places()[1:2])
        np.testing.assert_allclose(wing.carried(elbow, fold), wing.carried(elbow, upper), atol=1e-6)

    def test_nothing_moves_while_the_wings_lie_as_they_lay(self) -> None:
        hung, film = self.hung(np.zeros(2)), {**walked(), "moves": walked()["moves"][:, :2]}
        self.assertLess(tool.unlike(hung, film), 1.5)
        # And what does is told by the corner that goes the furthest.
        self.assertGreater(tool.unlike(self.hung(np.ones(2)), film), 30.0)

    def test_how_wide_it_is(self) -> None:
        hung, trunk = self.hung([0.0, 1.0]), walked()["moves"][0]
        was, now = (tool.over(hung, k, trunk[k]) for k in (0, 1))
        self.assertAlmostEqual(was, float(np.ptp(walked()["points"][:, 0])), delta=2.0)
        self.assertNotAlmostEqual(was, now, delta=5.0)

    def test_the_skin_round_the_joints(self) -> None:
        names = [*(str(one) for one in walked()["names"]), *self.names]
        with mock.patch.object(tool, "RING", 0.1):
            rings = tool.rings(self.shares, names)
        points = tool.turned(walked()["points"])
        self.assertEqual(list(rings), ["shoulder", "elbow", "wrist"])
        for joint, n in (("elbow", 1), ("wrist", 2)):
            self.assertLess(float(np.linalg.norm(points[rings[joint]] - places()[n], axis=1).max()), 20.0)
        with mock.patch.object(tool, "RING", 0.6), self.assertRaisesRegex(SystemExit, "round the shoulder"):
            tool.rings(self.shares, names)


class Whole(unittest.TestCase):
    """The tool from end to end."""

    def run_on(self, folder: Path, *more: str) -> str:
        for name, one in (("apart", coated()), ("mend", kept()), ("steady", walked())):
            if not (folder / f"{name}.npz").exists():
                np.savez(folder / f"{name}.npz", **one)
        said = io.StringIO()
        flags = [f"--{flag}={folder / file}" for flag, file in (("joined", "apart.npz"), ("mended", "mend.npz"), ("walked", "steady.npz"), ("out", "said.json"), ("film", "film.npz"))]
        # The made-up back is asked where this one has it, and everything is done more coarsely.
        ahead = float(middle()[0])
        coarse = {"BODY": ("Torso",), "MEETS": 60, "ROOM": 12, "RING": 0.1, "TIMES": 2, "SELDOM": 48, "STEPS": 7, "SHOULDER": 12.0, "JOINT": 6.0, "OVER": (ahead - 20.0, ahead + 10.0), "NOTARIUM": (ahead - 15.0, ahead + 15.0), "FROM": tool.FROM[:2]}
        with mock.patch.multiple(tool, **coarse), mock.patch.multiple(stiff, **model.Whole.COARSE), mock.patch.multiple(tool.hang, APART=3.0), contextlib.redirect_stdout(said):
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
            wrong["found"]["open"][0] *= 1.02
            (folder / "said.json").write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "not what was found: .*open"):
                self.run_on(folder, "--verify")
            other = dict(coated())
            other["sha256"] = np.array("another")
            np.savez(folder / "apart.npz", **other)
            with self.assertRaisesRegex(SystemExit, "another scan"):
                self.run_on(folder)
        self.assertIn(f"the elbow is {table['found']['open'][0]:.0f} degrees open and the wrist {table['found']['open'][1]:.0f}", said)
        self.check_table(table)
        self.check_film(film, table)

    def check_table(self, table: Any) -> None:
        self.assertEqual(sorted(table["about"]), sorted(["units", "supposed", *(name for name in table if name not in ("about", "version", "source", "chosen"))]))
        # The shoulder is found a little off the rod's line, for the trunk's bones do not come up to it.
        np.testing.assert_allclose(table["lay"]["open"], OPEN, atol=6.0)
        np.testing.assert_allclose(table["lay"]["long"][1], LONG[1], atol=2.0)
        self.assertEqual(table["shaken"]["times"], 2)
        for name in ("elbow", "wrist", "rises"):
            low, high = table["body"][name]
            self.assertLessEqual(low, high)
        self.assertEqual(table["body"]["at"], 24)
        self.assertEqual(table["otherwise"]["fossils"]["open"], [31.3, 52.2])
        self.assertEqual(table["otherwise"]["free"]["open"], table["found"]["open"])
        self.assertEqual(sorted(table["skin"]), ["before", "folding", "now"])
        self.assertEqual(sorted(table["skin"]["now"]["girth"]), ["elbow", "shoulder", "wrist"])
        # While the wings lie as they lay their joints are as thick as they were.
        np.testing.assert_allclose(table["skin"]["before"]["girth"]["elbow"], 1.0, atol=0.01)
        for name, (before, _) in table["pressed"].items():
            self.assertLess(before, 0.5, name)
        self.assertLess(table["unlike"], 1.5)
        self.assertEqual(sorted(table["ends"]), ["elbow", "wrist"])
        # The made-up bones stop short of their joints, and meet when those are closed.
        self.assertEqual(table["ends"]["elbow"][0], 0.0)
        self.assertGreater(table["found"]["turned"], 20.0)
        # The made-up trunk is as good as even on both sides, so the left wing lies on it about as the right one does.
        for left, right in zip(table["left"], table["found"]["lies"], strict=True):
            self.assertLess(abs(left - right), 6.0)
        # Folded, the upper arm goes into the side, and as it lay it did not.
        self.assertGreater(table["pressed"][UPPER][1], table["pressed"][UPPER][0])

    def check_film(self, film: Any, table: Any) -> None:
        names = film["names"].tolist()
        was = walked()
        self.assertEqual(names[:5], was["names"].tolist())
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual((film["moves"].shape, film["open"].shape, film["folding"].shape), ((len(names), 96, 4, 4), (len(names), 96, 4, 4), (len(names), 7, 4, 4)))
        np.testing.assert_allclose(film["shares"].sum(axis=1), 1.0, atol=1e-6)
        # Nothing but the wings is changed.
        for name in ("moves", "open"):
            np.testing.assert_allclose(film[name][:5], was["moves"], atol=1e-9)
        # The folding begins as the wings lay and ends as they are folded, at the walk's first moment.
        np.testing.assert_allclose(film["folding"][:, 0], film["open"][:, 0], atol=1e-9)
        np.testing.assert_allclose(film["folding"][:, -1], film["moves"][:, 0], atol=1e-9)
        # The wings are still on the trunk all the while.
        for name in (f"{side}.{one}" for side in ("right", "left") for one in mended.FORE):
            n = names.index(name)
            still = np.linalg.inv(film["moves"][0]) @ film["moves"][n]
            np.testing.assert_allclose(still, np.tile(still[0], (96, 1, 1)), atol=1e-9)
            self.assertEqual(names[film["parents"][n]], "trunk" if name.endswith(UPPER) else name.replace(FORE, UPPER).replace(HAND, FORE))
        # Every bone begins where the one before it ends, and a helper where its own bone does.
        for name in names[5:]:
            n, parent = names.index(name), int(film["parents"][names.index(name)])
            if name.endswith((FORE, HAND)):
                np.testing.assert_allclose(film["heads"][n], film["tails"][parent], atol=1e-9)
            if name.count(".") > 1:
                own = names.index(".".join(name.split(".")[:2]))
                np.testing.assert_allclose(film["heads"][n], film["heads"][own], atol=1e-9)
                self.assertEqual(parent, int(film["parents"][own]) if name.endswith("fold") else own)
        # How steep the lengths are is told over the back's own rise, and agrees with where the film has them.
        at = [names.index(f"right.{one}") for one in mended.FORE]
        steep = []
        for n in at:
            one = np.linalg.inv(film["moves"][0, 0]) @ film["moves"][n, 0]
            way = tool.turned(wing.carried(np.stack([film["heads"][n], film["tails"][n]]), one))
            steep.append(wing.slope(way[1] - way[0]))
        here = table["beside"]["here"]
        self.assertAlmostEqual(here["upper arm"], steep[0] - here["back"], delta=0.02)
        self.assertAlmostEqual(here["forearm"], -steep[1] + here["back"], delta=0.02)
        self.assertAlmostEqual(here["hand"], -steep[2] - here["back"], delta=0.02)
        drawn = np.unique(film["bones.whose"]).tolist()
        self.assertEqual(drawn, sorted([0, 1, 2, 3, 4, *(names.index(f"{side}.{one}") for side in ("right", "left") for one in mended.FORE)]))
        # The sides of every bone of the wings face outwards, those in the mirror too.
        for side in ("right", "left"):
            for one in mended.FORE:
                own = film["bones.faces"][film["bones.whose"][film["bones.faces"][:, 0]] == names.index(f"{side}.{one}")]
                a, b, c = (film["bones.points"][own[:, n]] - film["bones.points"][own[0, 0]] for n in range(3))
                self.assertGreater(float(np.einsum("ij,ij->", a, np.cross(b, c))), 0.0)
        # A bone's corners lie round the line between its ends.
        for name in (f"left.{FORE}", f"right.{HAND}"):
            n = names.index(name)
            own = film["bones.points"][film["bones.whose"] == n]
            self.assertLess(float(np.linalg.norm(own.mean(axis=0) - 0.5 * (film["heads"][n] + film["tails"][n]))), 4.0)


if __name__ == "__main__":
    unittest.main()
