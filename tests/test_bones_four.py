"""Four legs that keep time, a shoulder that slides so a planted hand stays, and a made-up animal walked on them."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_four as tool
from bones import fore, four
from bones.four import Gait
from bones.simm import Mesh
from bones_fore import Limb, Scanned
from bones_tipped import FRONT, GRAVITY, HIND, POINTS, SIZES

SQUARE = np.array([[0, 1, 2], [0, 2, 3]])


def flat_mesh(points: Any, faces: Any = ((0, 1, 2),)) -> Mesh:
    return Mesh(np.array(points, dtype=float), tuple(tuple(one) for one in faces))


class Timing(unittest.TestCase):
    def test_when_each_foot_comes_down(self) -> None:
        gait = Gait(10.0, 0.8, 0.7, 0.3)
        self.assertEqual([round(gait.starts(front, left), 9) for front, left in ((False, False), (False, True), (True, False), (True, True))], [0.0, 0.5, 0.3, 0.8])
        self.assertAlmostEqual(Gait(10.0, 0.8, 0.7, 0.6).starts(True, True), 0.1)

    def test_through_by_hand(self) -> None:
        # Down from three tenths of the stride for half of it.
        for at, wanted in ((0.3, (True, 0.0, 0.3)), (0.55, (True, 0.5, 0.3)), (0.8, (False, 0.0, 0.3)), (0.05, (False, 0.5, -0.7)), (1.4, (True, 0.2, 1.3))):
            on, share, came = four.through(at, 0.3, 0.5)
            with self.subTest(at=at):
                if abs(at - 0.8) > 1e-9:
                    self.assertEqual(on, wanted[0])
                    self.assertAlmostEqual(share, wanted[1])
                self.assertAlmostEqual(came, wanted[2])
        self.assertFalse(four.through(0.81, 0.3, 0.5)[0])
        self.assertTrue(four.through(0.79, 0.3, 0.5)[0])

    def test_along(self) -> None:
        path = np.array([[0.0, 0.0], [2.0, 1.0], [6.0, 1.0]])
        for share, wanted in ((0.0, [0, 0]), (0.25, [1, 0.5]), (0.5, [2, 1]), (0.75, [4, 1]), (1.0, [6, 1])):
            np.testing.assert_allclose(four.along(path, share), wanted, atol=1e-12)

    def test_slides_by_hand(self) -> None:
        # The foot goes back two and the body four: the near joint falls back by the other two, from one ahead to one behind.
        np.testing.assert_allclose(four.slides(np.array([-1.0, 0.0, 1.0]), 4.0), [1.0, 0.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(four.slides(np.array([-2.0, 0.0, 2.0]), 4.0), [0.0, 0.0, 0.0], atol=1e-12)
        # Quick at first: it goes ahead before it falls back.
        np.testing.assert_allclose(four.slides(np.array([0.0, 3.0, 2.0]), 4.0), [0.5, 1.5, -1.5], atol=1e-12)

    def test_done(self) -> None:
        self.assertAlmostEqual(four.done(np.array([-0.5, 9.0, 0.7]), 2.0), 0.6)

    def test_flown(self) -> None:
        first, last = np.array([0.0, 0.0, 1.0]), np.array([4.0, 2.0, 1.0])
        np.testing.assert_allclose(four.flown(first, last, 0.0, 3.0), first, atol=1e-12)
        np.testing.assert_allclose(four.flown(first, last, 1.0, 3.0), last, atol=1e-12)
        np.testing.assert_allclose(four.flown(first, last, 0.5, 3.0), [2.0, 4.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(four.flown(first, last, 0.25, 0.0), [4 * 0.15625, 2 * 0.15625, 1.0], atol=1e-12)
        np.testing.assert_allclose(first, [0.0, 0.0, 1.0])


class Told(unittest.TestCase):
    """What is read from the living alligators."""

    def step(self, name: str, animal: str, speed: float, lasts: float) -> Any:
        return SimpleNamespace(name=name, animal=animal, speed=speed, lasts=lasts, long=2.0)

    def limb(self, name: str, animal: str, went: float, moments: tuple[int, int] = (0, 20)) -> Limb:
        at = np.arange(moments[0], moments[1] + 1)
        far = np.stack([np.zeros(len(at)), np.linspace(0.0, went, len(at)), np.ones(len(at))], axis=1)
        return Limb(animal, name, 1.0, 0.5, 0.5, at, far, far)

    def test_gone(self) -> None:
        # Four a second for a second is two lengths of a limb of two, and half of that while the wrist is known.
        step, limb = self.step("one", "a", 4.0, 1.0), self.limb("one", "a", 0.6, (5, 15))
        for over, wanted in (((0, 20), 1.0), ((5, 15), 1.0), ((0, 10), 0.5), ((10, 14), 0.4)):
            going, share = tool.gone(step, limb, over)
            self.assertAlmostEqual(going, wanted)
            self.assertAlmostEqual(share, 0.6)
        # Unless told otherwise the last moment is left out.
        self.assertAlmostEqual(tool.gone(step, self.limb("one", "a", 1.0))[0], 1.9)

    def test_shared_is_the_middle_animal_and_not_the_middle_step(self) -> None:
        steps, limbs = [], []
        for name, animal, went, lasts in (("a1", "a", 0.2, 1.0), ("a2", "a", 0.4, 1.0), ("a3", "a", 0.6, 1.0), ("a4", "a", 0.0, math.nan), ("b1", "b", 1.4, 1.0), ("c1", "c", 1.6, 1.0)):
            steps.append(self.step(name, animal, 4.0, lasts))
            limbs.append(self.limb(name, animal, went))
        got = tool.shared(steps, limbs)
        self.assertEqual({name: round(one, 9) for name, one in got["animals"].items()}, {"a": 0.2, "b": 0.7, "c": 0.8})
        self.assertAlmostEqual(got["middle"], 0.7)
        self.assertAlmostEqual(got["going"], 1.9)
        self.assertAlmostEqual(got["slide"], 0.57)
        self.assertEqual(set(got["windows"]), {"0-19", "0-20", "0-18", "1-19", "2-18", "2-16"})
        for one in got["windows"].values():
            self.assertAlmostEqual(one, 0.7)

    def test_the_parts_of_the_time_down_are_told_apart(self) -> None:
        # A wrist that goes ahead again at the last moment.
        limbs = []
        for name, went in (("a", 0.8), ("b", 1.0), ("c", 1.2)):
            one = self.limb(name, name, went)
            one.far[20, 1] = 0.5
            limbs.append(one)
        got = tool.shared([self.step(name, name, 4.0, 1.0) for name in "abc"], limbs)
        self.assertAlmostEqual(got["windows"]["0-19"], 0.5)
        self.assertAlmostEqual(got["windows"]["0-20"], 0.25)
        np.testing.assert_allclose(got["spans"]["a"], [0.25, 0.4])
        np.testing.assert_allclose(got["spans"]["c"], [0.25, 0.6])
        # And one that goes ahead a moment sooner, whose share over nine tenths of the time is the most.
        early = self.limb("a", "a", 1.0)
        early.far[19, 1] = early.far[20, 1] = 0.5
        np.testing.assert_allclose(tool.shared([self.step("a", "a", 4.0, 1.0)], [early])["spans"]["a"], [0.25, 0.5])

    def test_strides(self) -> None:
        def row(animal: str, long: float, body: float, share: Any, stride: Any) -> dict[int, Any]:
            speed = 0.5
            return {0: "Large", 1: animal, 2: "x", 3: 1.0, 4: body, 5: speed, 6: speed / math.sqrt(GRAVITY * long), 7: 1.0, 8: share, 9: stride}

        front = [row("a", 0.1, 1.0, 0.7, 0.2), row("a", 0.1, 1.0, None, 0.3), row("a", 0.1, 1.0, 0.8, 0.25), row("b", 0.2, 2.0, 0.6, 0.4), row("b", 0.2, 2.0, 0.9, "n/a"), {0: "a heading"}]
        back = [row("a", 0.1, 1.0, 0.8, 0.1)]
        got = tool.strides({SIZES[FRONT]: dict(enumerate(front)), SIZES[HIND]: dict(enumerate(back))})
        np.testing.assert_allclose(got[FRONT]["animals"]["a"], [2.5, 0.75])
        np.testing.assert_allclose(got[FRONT]["animals"]["b"], [4.0, 0.6])
        self.assertAlmostEqual(got[FRONT]["stride"], 3.25)
        self.assertAlmostEqual(got[FRONT]["down"], 0.675)
        self.assertAlmostEqual(got[HIND]["stride"], 1.0)

    def recorded(self, animal: str, turned: bool = False, heel: float = 0.0, out: float = 90.0) -> Any:
        """A leg of one and one, whose toes stay put while the hip goes two at an even pace, but for one moment ahead of it."""
        count = 41
        share = np.linspace(0.0, 1.0, count)
        hip = np.stack([2.0 * share, np.full(count, 1.5), np.zeros(count)], axis=1)
        hip[10, 0] += 0.2
        toes = np.tile([1.1, 0.0, 0.6], (count, 1))
        swivel, tip = np.radians(out * share), np.radians(np.where(share > 0.9, 30.0, heel))
        along = np.stack([np.cos(tip) * np.cos(swivel), -np.sin(tip), np.cos(tip) * np.sin(swivel)], axis=1)
        ankle = toes - 0.4 * along
        knee = hip + [0.0, -1.0, 0.0]
        joints = np.stack([hip, knee, knee + [0.0, 0.0, 1.0], toes], axis=1)
        joints[:, 2] = ankle
        # Bones as long at the first moment as they are taken to be.
        joints[0, 1] = hip[0] + [1.0, 0.0, 0.0]
        joints[0, 1] = hip[0] + (ankle[0] - hip[0]) * 0.5
        long = float(np.linalg.norm(ankle[0] - hip[0]))
        ground = np.tile(np.eye(4), (count, 1, 1))
        if turned:
            ground[:, :3, :3] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            joints = joints @ ground[0, :3, :3].T
        return SimpleNamespace(animal=animal, joints=joints, ground=ground), long

    def test_footed(self) -> None:
        for turned in (False, True):
            step, long = self.recorded("a", turned)
            got = tool.footed([step])
            self.assertAlmostEqual(got["high"], 1.5 / long)
            self.assertAlmostEqual(got["out"], 0.6 / long)
            # One of the thirty-three moments of the first four fifths has the hip a fifth too far ahead.
            self.assertAlmostEqual(got["ahead"], (0.1 - 0.2 / 33) / long)
            self.assertAlmostEqual(got["strays"], 0.2 / long)
            np.testing.assert_allclose(got["swivel"], np.linspace(0.0, 90.0, POINTS), atol=1e-9)
            np.testing.assert_allclose(got["tip"], [0.0] * 19 + [30.0] * 2, atol=1e-9)

    def test_footed_tells_the_tip_from_the_middle_of_the_time_down_and_a_turn_past_half_round(self) -> None:
        got = tool.footed([self.recorded("a", heel=-9.0, out=240.0)[0]])
        np.testing.assert_allclose(got["tip"], [0.0] * 19 + [39.0] * 2, atol=1e-9)
        # The height is over the toes, though the heel is lower.
        self.assertAlmostEqual(got["high"], 1.5 / self.recorded("a", heel=-9.0, out=240.0)[1])
        self.assertAlmostEqual(got["swivel"][-1], 240.0)

    def test_footed_is_the_middle_animal(self) -> None:
        steps = [self.recorded("a", out=10.0)[0]] * 3 + [self.recorded("b", out=50.0)[0], self.recorded("c", out=70.0)[0]]
        self.assertAlmostEqual(tool.footed(steps)["swivel"][-1], 50.0)


class Shapes(unittest.TestCase):
    def test_a_small_bone_is_left_alone(self) -> None:
        points = np.random.default_rng(1).normal(size=(50, 3))
        got = tool.coarser(points, SQUARE)
        self.assertIs(got[0], points)
        self.assertIs(got[1], SQUARE)

    def test_a_large_one_is_drawn_by_cells(self) -> None:
        # Pairs of corners in one cell each, far apart, with a triangle over three pairs and one inside a pair.
        side = 90
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2) * 2.0 * tool.GRAIN
        corners = np.column_stack([grid, np.zeros(len(grid))]) + 0.2
        points = np.concatenate([corners, corners + [0.4, 0.0, 0.0]])
        self.assertGreater(len(points), tool.MANY)
        n = len(grid)
        new, left = tool.coarser(points, np.array([[0, 1, side], [0, n, 1], [n, n + 1, n + side]]))
        self.assertEqual(len(new), n)
        self.assertEqual(len(left), 2)
        for one in left:
            np.testing.assert_allclose(sorted(map(tuple, new[one])), sorted(map(tuple, corners[[0, 1, side]] + [0.2, 0.0, 0.0])))

    def test_bent_where_the_toes_begin(self) -> None:
        meshes, points, faces = {}, [], []
        names = [tool.FOOT[0]]
        for n, (digit, ones) in enumerate(tool.TOES.items(), 1):
            names += [f"{tool.FOOT[1]}{n}", *(f"{tool.FOOT[2]}{digit}{one}" for one in ones)]
        for n, name in enumerate(names):
            at = np.array([[n, 0.0, 0.0], [n, 1.0, 0.0], [n, 0.0, 1.0]])
            meshes[name] = flat_mesh(at)
            faces.append([3 * n, 3 * n + 1, 3 * n + 2])
            points.append(at)
        (foot, foot_faces), (toes, toe_faces) = tool.bent(meshes, np.concatenate(points), np.array(faces), 100.0)
        toe_like = [name for name in names if name.startswith(tool.FOOT[2])]
        self.assertEqual((len(foot_faces), len(toe_faces)), (5, len(toe_like)))
        self.assertEqual(sorted(set(foot[:, 0])), [float(names.index(name)) for name in names if name not in toe_like])
        self.assertEqual(sorted(set(toes[:, 0])), [names.index(name) - 100.0 for name in toe_like])
        for at, ones in ((foot, foot_faces), (toes, toe_faces)):
            self.assertTrue((np.ptp(at[ones][:, :, 0], axis=1) == 0.0).all())

    def test_the_back_leg_s_joints(self) -> None:
        rng = np.random.default_rng(5)

        def tube(first: Any, last: Any, thick: float) -> Any:
            along = np.array(last, dtype=float) - first
            side = np.cross(along, [0.3, 0.9, 0.1])
            side /= np.linalg.norm(side)
            other = np.cross(along / np.linalg.norm(along), side)
            at, round_ = rng.uniform(0, 1, 4000), rng.uniform(0, 2 * math.pi, 4000)
            return first + at[:, None] * along + thick * (np.cos(round_)[:, None] * side + np.sin(round_)[:, None] * other)

        def ball(at: Any, size: float) -> Any:
            out = rng.normal(size=(3000, 3))
            return at + size * out / np.linalg.norm(out, axis=1, keepdims=True)

        hip, knee, ankle = np.array([0.0, 0.0, 0.0]), np.array([-60.0, 0.0, 0.0]), np.array([-60.0, 0.0, -60.0])
        turn = np.array([0.0, 1.0, 0.0])
        round_ = rng.uniform(0, 2 * math.pi, 4000)
        roller = knee + np.column_stack([4.0 * np.cos(round_), rng.uniform(-6.0, 6.0, 4000), 4.0 * np.sin(round_)])
        thigh = np.concatenate([ball(hip, 5.0), tube(hip + [-6.0, 0, 0], knee + [6.0, 0, 0], 2.0), roller])
        meshes = {"RFemur": flat_mesh(thigh), "RTibFib": flat_mesh(tube(knee + [0, 0, -5.0], ankle, 3.0)), "RTarsals": flat_mesh(ball(ankle, 2.0))}
        got = tool.hind_leg(meshes)
        self.assertLess(np.linalg.norm(got.shoulder - hip), 1.5)
        self.assertLess(np.linalg.norm(got.elbow - knee), 1.5)
        self.assertLess(np.linalg.norm(got.wrist - ankle), 1.5)
        self.assertGreater(abs(got.axis @ turn), 0.98)
        # The axis is the one the shank folds about, whichever way it was fitted.
        self.assertGreater(got.axis @ np.cross(got.elbow - got.shoulder, got.wrist - got.elbow), 0.0)


class Poses(unittest.TestCase):
    def test_pitched_by_hand(self) -> None:
        np.testing.assert_allclose(tool.pitched(0.0), np.eye(3))
        # Toes down: what is ahead of the wrist goes down.
        np.testing.assert_allclose(tool.pitched(0.6) @ [1.0, 0.0, 0.0], [0.8, -0.6, 0.0], atol=1e-12)
        np.testing.assert_allclose(tool.pitched(0.0, 90.0) @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(tool.pitched(0.6, 90.0) @ [1.0, 0.0, 0.0], [0.0, -0.6, 0.8], atol=1e-12)
        both = tool.pitched(0.6, 30.0)
        np.testing.assert_allclose(both @ both.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(both)), 1.0)

    def test_limbed(self) -> None:
        limb = Scanned({}, np.zeros(3), np.array([0.0, 0.0, -3.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -7.0]))
        near, far = np.array([10.0, 8.0, 2.0]), np.array([11.0, 3.0, 2.5])
        low, high = np.array([-60.0, -30.0, -30.0]), np.array([60.0, 30.0, 30.0])
        for way, sign in ((fore.BACK, -1.0), (fore.AHEAD, 1.0)):
            upper, lower, joint = tool.limbed(near, far, limb, low, high, way)
            self.assertAlmostEqual(float(np.linalg.norm(joint - near)), 3.0)
            self.assertAlmostEqual(float(np.linalg.norm(far - joint)), 4.0)
            straight = near + (far - near) * ((joint - near) @ (far - near) / ((far - near) @ (far - near)))
            self.assertGreater(sign * (joint - straight)[0], 0.5)
            np.testing.assert_allclose(upper[:3, 3], near)
            np.testing.assert_allclose(lower[:3, 3], joint)
            for one in (upper, lower):
                np.testing.assert_allclose(one[:3, :3] @ one[:3, :3].T, np.eye(3), atol=1e-9)

    def test_limbed_is_led_by_the_ranges_the_right_way_round(self) -> None:
        limb = Scanned({}, np.zeros(3), np.array([0.0, 0.0, -3.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -7.0]))
        near, far = np.zeros(3), np.array([1.0, -5.0, 0.5])
        low, high = np.array([-20.0, 5.0, 10.0]), np.array([60.0, 45.0, 60.0])
        told = (far - near)[None] @ fore.TURNED / 7.0
        for way in (fore.BACK, fore.AHEAD):
            by = fore.nearest(told, 3 / 7, 4 / 7, low, high, way)
            wanted = fore.folded(told, 3 / 7, 4 / 7, by, way)[0] @ fore.TURNED.T * 7.0
            np.testing.assert_allclose(tool.limbed(near, far, limb, low, high, way)[2], wanted, atol=1e-9)
        self.assertGreater(abs(float(np.squeeze(fore.nearest(told, 3 / 7, 4 / 7, low, high, fore.AHEAD) - fore.nearest(told, 3 / 7, 4 / 7, low, high, fore.BACK)))), 5.0)

    def test_quickest(self) -> None:
        still = np.tile(np.eye(4), (4, 1, 1))
        turned = still.copy()
        c, s = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
        turned[2, :2, :2] = [[c, -s], [s, c]]
        walk = {f"right.{name}": still for name in tool.BONES}
        self.assertAlmostEqual(tool.quickest(walk), 0.0)
        for name in ("RFemur", "toes"):
            self.assertAlmostEqual(tool.quickest(walk | {f"right.{name}": turned, "left.hand": turned}), 50.0)
        # From the last moment on to the first as well.
        self.assertAlmostEqual(tool.quickest(walk | {"right.hand": np.concatenate([still[:3], turned[2:3]])}), 50.0)

    def test_lowest(self) -> None:
        up = np.tile(np.eye(4), (2, 1, 1))
        up[:, 1, 3] = [5.0, 3.0]
        walk = {"trunk": up, "right.hand": up - 0.0, "left.hand": up * 0.0, "joints": np.zeros((2, 2, 6, 3))}
        points = {"trunk": np.array([[0.0, -2.0, 0.0], [0.0, 4.0, 0.0]]), "hand": np.array([[0.0, -4.5, 9.0]])}
        self.assertAlmostEqual(tool.lowest(walk, points, ("trunk",)), 1.0)
        self.assertAlmostEqual(tool.lowest(walk, points, ("trunk", "hand")), -1.5)


class Walked(unittest.TestCase):
    """A made-up animal whose front leg is seven long and whose back leg is eight, told a walk of round numbers."""

    walks: dict[str, Any]
    gait = Gait(10.0, 0.75, 0.75, 0.5)

    @classmethod
    def setUpClass(cls) -> None:
        # In the scan's axes the front of the animal is along the third and its back up the second against the ground's.
        def scan(at: Any) -> Any:
            return np.linalg.inv(tool.arms.LAID) @ np.array(at, dtype=float)

        cls.front = Scanned({}, scan([20.0, 0.0, 3.0]), scan([19.0, -2.0, 3.0]), scan([0.0, 0.0, 1.0]), scan([20.0, -4.0, 3.0]))
        cls.back = Scanned({}, scan([0.0, 1.0, 2.0]), scan([1.0, -2.0, 2.0]), scan([0.0, 0.0, 1.0]), scan([0.0, -5.0, 2.0]))
        cls.long, cls.leg = cls.front.upper + cls.front.lower, cls.back.upper + cls.back.lower
        back = np.linspace(-0.5, 0.5, POINTS)
        cls.base = {"path": np.column_stack([np.full(POINTS, 0.1), back, 0.7 + 0.1 * (2 * back) ** 2]).tolist(), "low": [-10.0, -20.0, -20.0], "high": [80.0, 20.0, 20.0]}
        cls.foot = {"high": 0.8, "ahead": -0.05, "out": 0.2, "tip": [-10.0] * 10 + [0.0] * 6 + [10.0, 20.0, 30.0, 40.0, 40.0], "swivel": np.linspace(0.0, 80.0, POINTS).tolist()}
        cls.ranges = (np.array([-60.0, -20.0, -20.0]), np.array([60.0, 20.0, 20.0]))
        cls.flat, cls.sole, cls.reach = (0.5, 0.25), 1.5, 2.0
        cls.walks = {how: tool.walked(cls.front, cls.back, cls.gait, cls.base, cls.foot, cls.ranges, cls.flat, cls.sole, cls.reach, how == tool.SLIDING) for how in (tool.SLIDING, tool.STILL)}
        cls.moments = np.arange(tool.MOMENTS)

    front: Scanned
    back: Scanned
    long: float
    leg: float
    base: dict[str, Any]
    foot: dict[str, Any]
    ranges: tuple[Any, Any]
    flat: tuple[float, float]
    sole: float
    reach: float
    moments: Any

    def planted(self, how: str, side: int, front: bool) -> Any:
        """Where the wrist is, or the base of the toes, along the ground at every moment the foot is down, told from one time down."""
        walk = self.walks[how]
        starts = self.gait.starts(front, bool(side))
        out = []
        for k in self.moments[walk["down"][side, :, 0 if front else 1]]:
            at = walk["joints"][side, k, 2] if front else walk[f"{'left' if side else 'right'}.toes"][k, :3, 3]
            later = 0.0 if k / tool.MOMENTS >= starts - 1e-9 else self.gait.stride
            out.append(at + [later, 0.0, 0.0])
        return np.array(out)

    def test_every_foot_stays_where_it_was_put(self) -> None:
        for side in (0, 1):
            self.assertLess(np.ptp(self.planted(tool.SLIDING, side, True)[:, 0]), 1e-9)
            for how in self.walks:
                self.assertLess(np.ptp(self.planted(how, side, False), axis=0).max(), 1e-9)
                self.assertEqual(len(self.planted(how, side, False)), 36)

    def test_with_the_shoulder_still_the_hand_goes_with_the_body(self) -> None:
        # The body goes seven and a half while the hand is down and the arm makes one limb of it.
        going = 7.5 * 35 / 36
        self.assertAlmostEqual(float(np.ptp(self.planted(tool.STILL, 0, True)[:, 0])), going - self.long * 35 / 36, places=6)

    def test_the_shoulder_slides_by_what_the_arm_does_not_make(self) -> None:
        slide = self.walks[tool.SLIDING]["slide"]
        self.assertAlmostEqual(float(slide[0].max()), 0.5 * (7.5 - self.long), places=6)
        self.assertAlmostEqual(float(slide[0].min()), -0.5 * (7.5 - self.long), places=6)
        np.testing.assert_allclose(slide[1], np.roll(slide[0], 24), atol=1e-9)
        self.assertEqual(float(np.abs(self.walks[tool.STILL]["slide"]).max()), 0.0)

    def test_every_bone_keeps_its_length_and_meets_the_next(self) -> None:
        for walk in self.walks.values():
            j = walk["joints"]
            for first, last, long in ((0, 1, self.front.upper), (1, 2, self.front.lower), (3, 4, self.back.upper), (4, 5, self.back.lower)):
                np.testing.assert_allclose(np.linalg.norm(j[:, :, last] - j[:, :, first], axis=2), long, atol=1e-6)
            for s, side in enumerate(("right", "left")):
                for n, name in enumerate(("RHumerus", "RForearm", "hand", "RFemur", "RTibFib", "foot")):
                    np.testing.assert_allclose(walk[f"{side}.{name}"][:, :3, 3], j[s, :, n], atol=1e-9)
                np.testing.assert_allclose(walk[f"{side}.blade"][:, :3, 3], j[s, :, 0], atol=1e-9)
                # The toes begin where the foot ends.
                np.testing.assert_allclose(walk[f"{side}.foot"][:, :3, 3] + self.sole * walk[f"{side}.foot"][:, :3, 0], walk[f"{side}.toes"][:, :3, 3], atol=1e-9)

    def test_the_elbow_points_back_and_the_knee_ahead(self) -> None:
        for walk in self.walks.values():
            for first, joint, last, way in ((0, 1, 2, -1.0), (3, 4, 5, 1.0)):
                near, middle, far = (walk["joints"][:, :, one] for one in (first, joint, last))
                line = far - near
                along = ((middle - near) * line).sum(axis=2, keepdims=True) / (line * line).sum(axis=2, keepdims=True)
                self.assertGreater(float((way * (middle - near - along * line)[:, :, 0]).min()), 0.0)

    def test_no_place_jumps(self) -> None:
        # The path's own length over a stride, and no moment of it more than a few times the even part.
        for walk in self.walks.values():
            j = walk["joints"] - np.array([1.0, 0.0, 0.0]) * (self.gait.stride * self.moments / tool.MOMENTS)[None, :, None, None]
            jumps = np.linalg.norm(np.roll(j, -1, axis=1) - j, axis=3)
            self.assertLess(jumps.max(), 1.7)
            for name in tool.BONES:
                turned = walk[f"right.{name}"][:, :3, :3]
                self.assertLess(np.abs(np.roll(turned, -1, axis=0) - turned).max(), 0.75, name)

    def test_the_left_is_the_right_in_a_mirror_half_a_stride_later(self) -> None:
        mirror = np.diag([1.0, 1.0, -1.0, 1.0])
        for walk in self.walks.values():
            for name in tool.BONES:
                right, left = walk[f"right.{name}"].copy(), mirror @ walk[f"left.{name}"] @ mirror
                for one in (right, left):
                    one[:, 0, 3] -= self.gait.stride * self.moments / tool.MOMENTS
                np.testing.assert_allclose(left, np.roll(right, 24, axis=0), atol=1e-9)
            right, left = walk["joints"][0].copy(), walk["joints"][1] * [1.0, 1.0, -1.0]
            for one in (right, left):
                one[:, :, 0] -= (self.gait.stride * self.moments / tool.MOMENTS)[:, None]
            np.testing.assert_allclose(left, np.roll(right, 24, axis=0), atol=1e-9)
            np.testing.assert_array_equal(walk["down"][1], np.roll(walk["down"][0], 24, axis=0))

    def test_the_heights_and_the_trunk(self) -> None:
        walk = self.walks[tool.SLIDING]
        high = 0.5 + 0.8 * self.long
        hip = 0.25 + 0.8 * self.leg
        np.testing.assert_allclose(walk["joints"][:, :, 0, 1], high, atol=1e-9)
        np.testing.assert_allclose(walk["joints"][:, :, 3, 1], hip, atol=1e-9)
        np.testing.assert_allclose(walk["joints"][0, :, 0, 2], 3.0, atol=1e-9)
        np.testing.assert_allclose(walk["joints"][1, :, 3, 2], -2.0, atol=1e-9)
        # The trunk carries the scan's own shoulder to the height the shoulder walks at, and to the middle of its slide.
        turn, at = walk["trunk"][0, :3, :3], walk["trunk"][0, :3, 3]
        shoulder = turn @ [20.0, -1.0, 0.0] + at
        self.assertAlmostEqual(shoulder[1], high)
        self.assertAlmostEqual(shoulder[0] + walk["slide"][0, 0], walk["joints"][0, 0, 0, 0])
        self.assertAlmostEqual(math.degrees(math.asin(turn[1, 0])), float(walk["raised"]))
        np.testing.assert_allclose(np.diff(walk["trunk"][:, 0, 3]), 10.0 / 48, atol=1e-9)
        np.testing.assert_allclose(walk["right.blade"][:, :3, :3], np.tile(turn, (48, 1, 1)), atol=1e-12)

    def test_the_back_foot(self) -> None:
        walk = self.walks[tool.SLIDING]
        toes = walk["right.toes"]
        down = walk["down"][0, :, 1]
        np.testing.assert_allclose(toes[down, 1, 3], 0.25, atol=1e-9)
        np.testing.assert_allclose(toes[down, 2, 3], 2.0 + 0.2 * self.leg, atol=1e-9)
        # Halfway through its time down the hip has gone three and three quarters.
        np.testing.assert_allclose(toes[down, 0, 3], 3.75 - 0.05 * self.leg, atol=1e-9)
        # Halfway through the air it is halfway to its next place, and nearly there at the last moment.
        self.assertAlmostEqual(float(toes[42, 0, 3]), 3.75 - 0.05 * self.leg + 5.0)
        self.assertAlmostEqual(float(toes[47, 0, 3]), 3.75 - 0.05 * self.leg + 10.0 * (11 / 12) ** 2 * (3 - 22 / 12))
        self.assertAlmostEqual(float(toes[~down, 1, 3].max()), 0.25 + tool.LIFT * self.leg, places=6)
        foot = walk["right.foot"][:, :3, :3]
        tip, swivel = np.degrees(np.arcsin(-foot[:, 1, 0])), np.degrees(np.arctan2(foot[:, 2, 0], foot[:, 0, 0]))
        self.assertGreater(tip.min(), -1e-9)
        self.assertAlmostEqual(float(swivel[18]), 40.0, places=6)
        self.assertAlmostEqual(float(swivel[42]), 40.0, places=6)
        self.assertAlmostEqual(float(tip[42]), 20.0, places=6)
        self.assertAlmostEqual(float(tip[34]), 30.0 + 10.0 * (20 * 34 / 36 - 18), places=6)
        np.testing.assert_allclose(toes[:, 1, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(np.degrees(np.arctan2(toes[:, 2, 0], toes[:, 0, 0])), swivel, atol=1e-6)

    def test_the_hand(self) -> None:
        walk = self.walks[tool.SLIDING]
        wrist = walk["joints"][0, :, 2, 1]
        self.assertAlmostEqual(float(wrist[walk["down"][0, :, 0]].min()), 0.5, places=2)
        # It comes down at the twenty-fourth moment, a tenth of a limb lower than it is halfway through, eighteen moments on.
        self.assertAlmostEqual(float(wrist[24]), 0.5)
        self.assertAlmostEqual(float(wrist[42]), 0.5 + 0.1 * self.long)
        np.testing.assert_allclose(-walk["right.hand"][:, 1, 0], np.clip((wrist - 0.5) / 2.0, 0.0, 1.0), atol=1e-9)
        self.assertGreater(float(wrist[~walk["down"][0, :, 0]].max()), 0.5 + 0.8 * tool.LIFT * self.long)

    def test_what_it_comes_to(self) -> None:
        points = {name: np.array([[0.0, -0.1, 0.0]]) for name in ("hand", "foot", "toes")} | {"trunk": np.array([[0.0, -2.0, 0.0]])}
        back = np.array(self.base["path"])[:, 1] * self.long
        got = tool.measured_walk(self.walks, points, self.front, self.back, back, (8.0, 12.0), self.gait)
        self.assertEqual(got["stride"], {"by_front": 8.0, "by_back": 12.0, "taken": 10.0})
        self.assertAlmostEqual(got["slips"][tool.SLIDING], 0.0)
        self.assertAlmostEqual(got["slips"][tool.STILL], (7.5 - self.long) * 35 / 36, places=6)
        self.assertAlmostEqual(got["share"], self.long / 7.5)
        self.assertGreater(got["turns"], 5.0)
        self.assertLess(got["turns"], 45.0)
        self.assertAlmostEqual(got["slide_by"][FRONT], 6.0 - self.long)
        self.assertAlmostEqual(got["slide_by"][HIND], 9.0 - self.long)
        self.assertAlmostEqual(got["slide"], 7.5 - self.long, places=6)
        self.assertAlmostEqual(got["belly"], 0.25 + 0.8 * self.leg - 2.0 * math.cos(math.radians(got["raised"])))
        self.assertAlmostEqual(got["under"], -0.15, places=2)
        # The wrist at either end of its way is half a limb along, a tenth out and four fifths down.
        self.assertAlmostEqual(got["longest"]["front"], math.sqrt(0.25 + 0.01 + 0.64), places=6)
        self.assertLess(got["longest"]["back"], 1.0)
        reach = np.linalg.norm(self.walks[tool.SLIDING]["joints"][0, :, 5] - self.walks[tool.SLIDING]["joints"][0, :, 3], axis=1).max()
        self.assertAlmostEqual(got["longest"]["back"], float(reach / self.leg), places=6)


class Asked(unittest.TestCase):
    def test_how_the_table_is_written_and_held(self) -> None:
        self.assertEqual(tool.WRITTEN, 4)
        self.assertLess(tool.AGREES, 0.01)

    def test_every_file_is_asked_for(self) -> None:
        given = ["--angles", "a", "--sizes", "b", "--steps", "c", "--scan", "d"]
        self.assertFalse(tool.arguments(given).verify)
        for n in range(0, 8, 2):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                tool.arguments(given[:n] + given[n + 2 :])


if __name__ == "__main__":
    unittest.main()
