"""One bone laid on another, and a recorded stride played on a made-up hip, on shapes whose place is worked out by hand."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import bones_gator as gator
import bones_thigh as tool
from bones import laid
from bones_thigh import OLD, RECORDED, SCAN, Scan
from gator import sections
from test_bones_gator import STEPS, by_hand, deposit

AHEAD, LEFT, UP = np.eye(3)
DOWN, RIGHT, BACK = -UP, -LEFT, -AHEAD


def about(axis: Any, degrees: float) -> np.ndarray:
    return Rotation.from_rotvec(math.radians(degrees) * np.asarray(axis) / np.linalg.norm(axis)).as_matrix()


def lump(long: tuple[float, float, float], count: int, seed: int) -> np.ndarray:
    """Points on a lump with no two sides alike."""
    rows = np.random.default_rng(seed).normal(size=(count, 3))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    x, y, z = rows.T
    return rows * (1.0 + 0.25 * x + 0.2 * x * y - 0.3 * y * z + 0.15 * z**3)[:, None] * long


def grid() -> np.ndarray:
    return np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6]])


HEAD, KNEE = np.array([10.0, -21.0, 5.0]), np.array([10.0, -81.0, 5.0])
SOCKET = np.array([10.0, -20.0, 5.0])


def scan(**other: Any) -> Scan:
    """A made-up hip. Its thigh points straight out to the right, and its knee folds down."""
    thigh = lump((9.0, 34.0, 7.0), 700, 1) + [10.0, -51.0, 5.0]
    # As far ahead of the hip as the drawn part goes and farther.
    trunk = lump((45.0, 14.0, 20.0), 1500, 2) + [35.0, 0.0, 8.0]
    told: dict[str, Any] = {
        "trunk": trunk, "thigh": thigh, "socket": SOCKET, "other": SOCKET * [1.0, -1.0, 1.0], "head": HEAD, "knee": KNEE,
        "pelvis": np.stack([AHEAD, DOWN, LEFT], axis=1), "axes": np.stack([RIGHT, DOWN, np.cross(RIGHT, DOWN)], axis=1),
    }  # fmt: skip
    return Scan(**told | other)


class Laying(unittest.TestCase):
    def test_the_size_the_turn_and_the_move_are_found_at_once(self) -> None:
        points, turn = lump((3.0, 2.0, 1.0), 40, 3), about([1, 2, 3], 130.0)
        got = laid.matched(points, 0.7 * points @ turn.T + [4.0, 5.0, 6.0])
        self.assertAlmostEqual(got.size, 0.7)
        np.testing.assert_allclose(got.turn, turn, atol=1e-12)
        np.testing.assert_allclose(got.move, [4.0, 5.0, 6.0], atol=1e-12)
        np.testing.assert_allclose(got.at(points[:1])[0], 0.7 * turn @ points[0] + [4.0, 5.0, 6.0], atol=1e-12)

    def test_a_mirror_is_never_the_answer(self) -> None:
        points = lump((3.0, 2.0, 1.0), 40, 3)
        got = laid.matched(points, points * [-1.0, 1.0, 1.0])
        self.assertAlmostEqual(float(np.linalg.det(got.turn)), 1.0)
        # The least that a turn can leave: the thinnest way is given up, and the bone made smaller for it.
        self.assertLess(got.size, 1.0)

    def test_a_bone_is_laid_from_a_wrong_first_guess(self) -> None:
        points, turn = lump((30.0, 12.0, 8.0), 900, 4), about([1, 1, 0], 25.0)
        onto = 0.8 * points @ turn.T + [5.0, -3.0, 2.0]
        for both in (True, False):
            # With more than the bone in it the surface is asked only by the bone.
            there = onto if both else np.vstack([onto, lump((9.0, 9.0, 9.0), 200, 5) + [80.0, 0.0, 0.0]])
            start = laid.Laid(0.85, about([1, 1, 0.2], 14.0), np.array([4.0, -2.0, 3.0]))
            got = laid.lay(points, there, start, 0.9, both=both)
            self.assertAlmostEqual(got.size, 0.8, places=6)
            np.testing.assert_allclose(got.turn, turn, atol=1e-6)
            np.testing.assert_allclose(got.move, [5.0, -3.0, 2.0], atol=1e-5)

    def test_the_worst_pairs_are_left_out(self) -> None:
        points, turn = lump((30.0, 12.0, 8.0), 900, 4), about([0, 0, 1], 12.0)
        onto = points @ turn.T
        spoiled = points.copy()
        spoiled[:90] += [0.0, 0.0, 25.0]
        for keep, near in ((0.8, True), (1.0, False)):
            got = laid.lay(spoiled, onto, laid.Laid(1.0, about([0, 0, 1], 6.0), np.zeros(3)), keep, both=False)
            self.assertEqual(float(laid.apart(got.turn, turn)) < 0.01, near)

    def test_it_goes_on_until_it_lies_still(self) -> None:
        # Two different handfuls of points on one shape, which come together slowly.
        points, onto = lump((30.0, 12.0, 8.0), 500, 4), lump((30.0, 12.0, 8.0), 700, 9)
        start = laid.Laid(1.0, about([1, 1, 0.2], 14.0), np.array([1.0, -2.0, 1.0]))
        got = laid.lay(points, onto, start, 0.9, both=True)
        # Laid again from where it lies, it stays there.
        again = laid.lay(points, onto, got, 0.9, both=True)
        self.assertLess(float(np.abs(got.at(points) - again.at(points)).max()), 1e-5)

    def test_what_cannot_be_laid_is_refused(self) -> None:
        points = lump((30.0, 12.0, 8.0), 300, 4)
        start = laid.Laid(1.0, about([0, 0, 1], 6.0), np.zeros(3))
        for keep in (0.0, 1.1):
            with self.assertRaisesRegex(ValueError, "no share"):
                laid.lay(points, points, start, keep, both=True)
        with mock.patch.object(laid, "ROUNDS", 1), self.assertRaisesRegex(ValueError, "still moving after 1 rounds"):
            laid.lay(points, points, start, 0.9, both=True)

    def test_the_angle_between_turns(self) -> None:
        one = np.array([np.eye(3), about([1, 0, 0], 30.0), about([0, 0, 1], 170.0)])
        np.testing.assert_allclose(laid.apart(one, np.eye(3)), [0.0, 30.0, 170.0], atol=1e-6)
        self.assertAlmostEqual(float(laid.apart(about([0, 1, 0], -20.0), about([0, 1, 0], 25.0))), 45.0)

    def test_the_shortest_road_from_one_way_to_another(self) -> None:
        np.testing.assert_allclose(laid.toward(2.0 * AHEAD, 3.0 * LEFT), about(UP, 90.0), atol=1e-12)
        np.testing.assert_allclose(laid.toward(AHEAD, AHEAD), np.eye(3), atol=1e-12)
        got = laid.toward(np.array([1.0, 2.0, 3.0]), np.array([-2.0, 0.5, 1.0]))
        np.testing.assert_allclose(got @ [1, 2, 3] / math.sqrt(14), np.array([-2.0, 0.5, 1.0]) / math.sqrt(5.25), atol=1e-12)
        np.testing.assert_allclose(got @ np.cross([1, 2, 3], [-2.0, 0.5, 1.0]), np.cross([1, 2, 3], [-2.0, 0.5, 1.0]), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "no shortest road"):
            laid.toward(AHEAD, BACK)


class Hanging(unittest.TestCase):
    def test_a_thigh_by_hand(self) -> None:
        half = math.sqrt(0.5)
        for along, folds, low, back, fold in (
            (RIGHT, DOWN, 0, 0, 0),
            (3.0 * RIGHT, BACK, 0, 0, 90),
            (RIGHT, UP, 0, 0, 180),
            (RIGHT, AHEAD, 0, 0, -90),
            (half * (RIGHT + DOWN), half * (DOWN + LEFT), 45, 0, 0),
            (half * (RIGHT + DOWN), BACK, 45, 0, 90),
            (half * (RIGHT + UP), BACK, -45, 0, 90),
            # The way it runs is asked and not how long it is.
            (0.5 * (RIGHT + DOWN), BACK, 45, 0, 90),
            (BACK, DOWN, 0, 90, 0),
            # Out behind, what is a quarter round from down is to the animal's left.
            (BACK, LEFT, 0, 90, 90),
            (half * (RIGHT + AHEAD), DOWN, 0, -45, 0),
        ):
            got = tool.hanging(np.array([along]), np.array([folds]), scan())
            self.assertAlmostEqual(float(got["low"][0]), low, places=6)
            self.assertAlmostEqual(float(got["back"][0]), back, places=6)
            self.assertAlmostEqual(abs(float(got["fold"][0])) if fold == 180 else float(got["fold"][0]), fold, places=6)

    def test_what_is_along_the_bone_says_nothing_of_the_fold(self) -> None:
        got = tool.hanging(np.array([RIGHT]), np.array([BACK + 5.0 * RIGHT]), scan())
        self.assertAlmostEqual(float(got["fold"][0]), 90.0)

    def test_the_pelvis_is_level_as_it_was_fitted(self) -> None:
        tilted = scan(pelvis=about(LEFT, 10.0) @ scan().pelvis)
        # Nose down by ten, so that what points straight ahead is ten above its level.
        self.assertAlmostEqual(float(tool.hanging(np.array([AHEAD]), np.array([RIGHT]), tilted)["low"][0]), -10.0)

    def test_the_scanned_thigh_is_turned_and_then_asked(self) -> None:
        got = tool.hung(np.array([np.eye(3), about(AHEAD, 30.0), about(RIGHT, 40.0)]), scan())
        np.testing.assert_allclose(got["low"], [0.0, 30.0, 0.0], atol=1e-9)
        # About the way right, down goes ahead and not toward the tail.
        np.testing.assert_allclose(got["fold"], [0.0, 0.0, -40.0], atol=1e-9)

    def test_the_head_stays_in_the_socket(self) -> None:
        turn = about([1, 2, 3], 50.0)
        np.testing.assert_allclose(tool.moved(turn, np.array([HEAD, KNEE]), scan()), [SOCKET, SOCKET + turn @ (KNEE - HEAD)], atol=1e-12)
        np.testing.assert_allclose(tool.moved_all(np.array([np.eye(3), turn]), KNEE, scan()), [SOCKET + KNEE - HEAD, SOCKET + turn @ (KNEE - HEAD)], atol=1e-12)

    def test_the_gap(self) -> None:
        here = scan(trunk=np.array([[10.0, -20.0, 25.0], [10.0, -60.0, 85.0]]), thigh=np.array([HEAD, KNEE]))
        # Level, the head is twenty under the first. Raised by a right angle, the knee is five below and forty aside of the second.
        np.testing.assert_allclose(tool.gaps(np.array([np.eye(3), about(AHEAD, -90.0)]), here), [20.0, 20.0], atol=1e-9)
        self.assertAlmostEqual(float(tool.gaps(np.array([about(AHEAD, -90.0)]), scan(trunk=here.trunk[1:], thigh=here.thigh))[0]), math.hypot(40.0, 20.0))


class Between(unittest.TestCase):
    def test_a_pose_between_moments(self) -> None:
        turns = np.array([np.eye(3), about(UP, 40.0), about(UP, 100.0)])
        got = tool.between(turns, np.array([-1.0, 0.25, 1.0, 1.5, 2.0, 9.0]))
        np.testing.assert_allclose(laid.apart(got, np.eye(3)), [0.0, 10.0, 40.0, 70.0, 100.0, 100.0], atol=1e-6)

    def test_the_time_down_goes_back_while_the_foot_is_up(self) -> None:
        np.testing.assert_allclose(tool.clock(2, 7), [1.0, 0.5, 0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual([tool.eased(share) for share in (0.0, 0.25, 0.5, 1.0)], [0.0, 0.15625, 0.5, 1.0])

    def test_how_alike_steps_are(self) -> None:
        def held(*degrees: float) -> np.ndarray:
            return np.array([about(UP, one) for one in degrees])

        got = tool.others_of(held(0, 0, 0), [held(10, 10, 10), held(20, 20, 24), held(-30, -30, -30)], held(40, 40, 40))
        self.assertEqual(got["steps"], 3)
        # The pairs are 10 (and once 14), 40 and 50 (and once 54) apart.
        self.assertAlmostEqual(got["apart"], 40.0)
        self.assertAlmostEqual(got["stride"], 20.0)
        # From V7: 40, 30, 20 and once 16, and 70.
        self.assertAlmostEqual(got["v7"], 35.0)
        self.assertAlmostEqual(got["v7_least"], 20.0)

    def test_the_least_and_the_most(self) -> None:
        self.assertEqual(tool.ends([3.0, -1.0, 2.0]), [-1.0, 3.0])


class Published(unittest.TestCase):
    """What Alligator V7 published, out of its own files."""

    def frames(self) -> Any:
        said = json.loads((tool.V7 / "landmarks.json").read_text())
        fit = {mine: {"centre": np.array(said[theirs]["centre"])} for mine, theirs in (("socket_r", "socket_right"), ("socket_l", "socket_left"), ("head", "femoral_head"), ("knee", "condylar_cylinder"))}
        frames = {name: np.array(said["frames"][name]) for name in ("pelvis", "femur")}
        return fit | {"frames": {name: one if one.shape == (4, 4) else np.vstack([one, [0, 0, 0, 1]]) for name, one in frames.items()}}

    def built(self, folder: Path) -> Path:
        assets = folder / "alligator-v7" / "assets"
        assets.mkdir(parents=True)
        np.savez(assets / "bone-Torso.npz", frames=np.array([[[-20.0, 3.0, 4.0], [-30.0, -5.0, 6.0]]]), f=np.zeros((1, 3), dtype=int))
        np.savez(assets / "rest-RFemur.npz", frames=np.array([[[-40.0, -30.0, 1.0], [-41.0, 30.0, 1.0]]]), f=np.zeros((1, 3), dtype=int))
        return folder

    def seen(self) -> Scan:
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tool.landmarks, "fitted", return_value=self.frames()):
            return tool.scanned(self.built(Path(folder)))

    def test_the_scan_is_told_as_the_animal_is(self) -> None:
        got = self.seen()
        np.testing.assert_allclose(got.trunk, [[20.0, 3.0, 4.0], [30.0, -5.0, 6.0]])
        # The right thigh and not the left one.
        np.testing.assert_allclose(got.thigh, [[40.0, -30.0, 1.0]])
        self.assertLess(got.socket[1], 0.0)
        self.assertGreater(got.other[1], 0.0)
        self.assertLess(got.knee[1], got.head[1] - 50.0)
        for axes in (got.pelvis, got.axes):
            np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0)
        for axis, way in zip(got.pelvis.T, (AHEAD, DOWN, LEFT), strict=True):
            self.assertGreater(float(axis @ way), 0.9)
        along = (got.knee - got.head) / np.linalg.norm(got.knee - got.head)
        np.testing.assert_allclose(got.axes[:, 0], along, atol=1e-9)

    def test_another_fit_is_refused(self) -> None:
        for name in ("socket_r", "socket_l", "head", "knee"):
            wrong = self.frames()
            wrong[name]["centre"] = wrong[name]["centre"] + [0.0, 0.0, 0.01]
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(tool.landmarks, "fitted", return_value=wrong), self.assertRaisesRegex(SystemExit, f"the {name} fitted"):
                tool.scanned(self.built(Path(folder)))

    def test_its_own_figures_come_out_again(self) -> None:
        here = self.seen()
        old = tool.old_poses(here)
        self.assertEqual(old.shape, (41, 3, 3))
        low = tool.hung(old, here)["low"]
        said = json.loads((tool.V7 / "frames.json").read_text())
        self.assertAlmostEqual(low[0], 26.8, delta=0.1)
        self.assertAlmostEqual(low[20], 58.5, delta=0.1)
        faces = tool.facing(old, here)
        for group, mark in (("longus", "01"), ("brevis", "09")):
            np.testing.assert_allclose(tool.ends(faces[group]), said["insertion_facing_vs_pull_deg"][mark][OLD], atol=1e-3)
        with self.assertRaisesRegex(SystemExit, "does not keep its head"):
            tool.old_poses(scan())

    def test_a_muscle_that_comes_out_otherwise_is_refused(self) -> None:
        rows = json.loads((tool.V7 / "deformation.json").read_text())
        again = [{group: {"length": rows[f"R Caudofemoralis {group}"][OLD][k]["length_change_pct"], "section": rows[f"R Caudofemoralis {group}"][OLD][k]["area_change_pct"]} for group in tool.MUSCLES} for k in tool.AGAIN]
        tool.as_published(again, rows)
        for group in tool.MUSCLES:
            for what in ("length", "section"):
                wrong = copy.deepcopy(again)
                wrong[3][group][what] += 0.03
                with self.assertRaisesRegex(SystemExit, f"V7's {group} at pose 31 .* for its {what}"):
                    tool.as_published(wrong, rows)


class Recorded(unittest.TestCase):
    """The made-up deposit, whose joints are worked out by SciPy's turns in another test file."""

    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "steps.zip"
            source = deposit(path)
            with mock.patch.object(gator, "SOURCE", source):
                cls.steps, cls.whole, cls.shapes = gator.opened(path)

    def world(self, k: int) -> dict[str, np.ndarray]:
        return by_hand({name: float(row[k]) for name, row in self.whole.asked.items()})

    def test_the_thigh_is_told_from_the_pelvis(self) -> None:
        turns = tool.turns_of(self.whole)
        one, two = tool.limbs(self.whole)
        # The recorded body's own axes are back, to its right and up.
        body = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(body, tool.BODY)
        for k in range(len(self.whole.times)):
            world = self.world(k)
            np.testing.assert_allclose(turns[k], body @ world["Body"][:3, :3].T @ world["Thigh_proximal"][:3, :3], atol=1e-9)
            for got, a, b in ((one[k], "Thigh_proximal", "Crus"), (two[k], "Crus", "Pes_digit")):
                np.testing.assert_allclose(got, body @ world["Body"][:3, :3].T @ (world[b][:3, 3] - world[a][:3, 3]), atol=1e-9)

    def test_the_bones_and_the_joints(self) -> None:
        got = tool.bones_of(self.whole, self.shapes)
        world = self.world(0)
        body, thigh = np.linalg.inv(world["Body"]), np.linalg.inv(world["Thigh_proximal"])
        np.testing.assert_allclose(got.hip, 1e3 * tool.BODY @ (body @ world["Thigh_proximal"])[:3, 3], atol=1e-6)
        np.testing.assert_allclose(got.knee, 1e3 * (thigh @ world["Crus"])[:3, 3], atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(got.hinge)), 1.0)
        # Both halves of the thigh bone, the far one put where it is on the near one.
        halves = [self.shapes[f"bone.{name}.points"] for name in ("Thigh_proximal.Femur_proximal.obj", "Thigh_distal.femur_distal.obj")]
        self.assertEqual(len(got.thigh), sum(map(len, halves)))
        np.testing.assert_allclose(got.thigh[: len(halves[0])], 1e3 * halves[0], atol=1e-6)
        far = thigh @ world["Thigh_distal"]
        np.testing.assert_allclose(got.thigh[len(halves[0]) :], 1e3 * (halves[1] @ far[:3, :3].T + far[:3, 3]), atol=1e-6)
        np.testing.assert_allclose(got.pelvis, 1e3 * self.shapes["bone.Body.pelvis.obj.points"] @ tool.BODY.T, atol=1e-6)

    def test_the_shin_folds_about_the_hinge(self) -> None:
        got = tool.bones_of(self.whole, self.shapes)
        for k in range(len(self.whole.times)):
            world = self.world(k)
            thigh = np.linalg.inv(world["Thigh_proximal"])
            shin = 1e3 * (thigh @ world["Pes_digit"])[:3, 3] - got.knee
            # Square to the hinge but for what the model itself has it lean, and on the side the hinge says at the first moment.
            if k == 0:
                self.assertGreater(float(got.hinge @ np.cross(got.knee, shin)), 0.0)
                first = float(got.hinge @ shin)
            self.assertAlmostEqual(float(got.hinge @ shin), first, places=6)

    def test_the_hinge_is_told_the_way_the_shin_folds(self) -> None:
        knee = tool.ALLIGATOR.fold[1]
        ways = []
        for by in (1.0, -1.0):
            step = replace(self.whole, asked={**self.whole.asked, knee: by * np.full(len(self.whole.times), 40.0)})
            got = tool.bones_of(step, self.shapes)
            world = by_hand({name: float(row[0]) for name, row in step.asked.items()})
            shin = 1e3 * (np.linalg.inv(world["Thigh_proximal"]) @ world["Pes_digit"])[:3, 3] - got.knee
            self.assertGreater(float(got.hinge @ np.cross(got.knee, shin)), 0.0)
            ways.append(got.hinge)
        # Folded the other way, it turns the other way about the same line.
        self.assertAlmostEqual(float(ways[0] @ ways[1]), -1.0, places=5)

    def test_how_long_the_stride_took(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(f"{gator.FOLDER}/stride_gait.csv", "\ufefftrial,stride_duration_s\na,1.5\nb,3.47\n")
            self.assertEqual(tool.whole_stride(path, "b"), 3.47)


def theirs(size: float = 1.25) -> tuple[tool.Bones, Scan, laid.Laid, laid.Laid]:
    """The made-up hip as another animal's, larger and lying otherwise, and what lays it back."""
    here = scan()
    end = here.trunk[:, 0].min()
    near = here.trunk[here.trunk[:, 0] < end + 60.0]
    hip = laid.Laid(1.0 / size, about([1, -2, 1], 9.0), np.array([3.0, 1.0, -2.0]))
    thigh = laid.Laid(1.0 / size, about([1, 5, 2], 100.0), HEAD)

    def back(bone: laid.Laid, points: np.ndarray) -> np.ndarray:
        return (points - bone.move) @ bone.turn / bone.size

    return tool.Bones(back(hip, near), back(hip, SOCKET), back(thigh, here.thigh), back(thigh, KNEE), here.axes[:, 2] @ thigh.turn), here, hip, thigh


class Laid(unittest.TestCase):
    def test_the_recorded_bones_are_laid_on_the_scanned_ones(self) -> None:
        bones, here, hip, thigh = theirs()
        for got, wanted in zip(tool.laid_on(bones, here), (hip, thigh), strict=True):
            self.assertAlmostEqual(got.size, 0.8, places=5)
            self.assertLess(float(laid.apart(got.turn, wanted.turn)), 0.01)
            np.testing.assert_allclose(got.move, wanted.move, atol=1e-2)

    def test_only_the_near_end_of_the_trunk_is_taken_for_the_pelvis(self) -> None:
        bones, here, *_ = theirs()
        given: list[Any] = []

        def lay(points: Any, onto: Any, start: Any, keep: float, both: bool) -> Any:
            given.append((onto, start, keep, both))
            return start

        with mock.patch.object(tool.laid, "lay", lay), mock.patch.object(tool, "PELVIS", 40.0):
            tool.laid_on(bones, here, 0.7)
        (near, first, keep, both), (whole, second, _, two) = given
        self.assertLess(float(np.ptp(near[:, 0])), 40.0)
        self.assertEqual((len(whole), keep, both, two), (len(here.thigh), 0.7, False, True))
        # The first guess of the pelvis is level, with the hips one on the other. That of the thigh has the knees one way, and their hinges.
        np.testing.assert_allclose(first.at(bones.hip), SOCKET, atol=1e-9)
        np.testing.assert_allclose(second.at(bones.knee), KNEE, atol=1e-6)
        np.testing.assert_allclose(second.turn @ bones.hinge, here.axes[:, 2], atol=1e-9)

    def test_a_pose_goes_over_with_the_bones(self) -> None:
        bones, here, hip, thigh = theirs()
        wanted = np.array([about([1, 2, 0], by) for by in (0.0, 30.0, 70.0)])
        turns = hip.turn.T @ wanted @ thigh.turn
        np.testing.assert_allclose(tool.over(turns, hip, thigh), wanted, atol=1e-12)
        # The hip on the left is the right one's mirror image in the recorded animal, not in how it is laid.
        ways = tuple((wanted @ way) @ hip.turn for way in (RIGHT, DOWN + 2.0 * RIGHT))
        said = tool.told(bones, here, turns, ways)[0]
        self.assertLess(max(said["pelvis"]["off"], said["thigh"]["off"], said["pelvis"]["hip"], said["thigh"]["head"], said["thigh"]["knee"]), 0.02)
        self.assertLess(said["pelvis"]["off"], said["pelvis"]["off_most"] + 1e-12)
        self.assertLess(max(said["thigh"]["hinge"], said["thigh"]["shin"], said["thigh"]["shin_most"], said["moved_by_choice"]), 0.1)
        other = hip.at(bones.hip * [1.0, -1.0, 1.0])
        self.assertAlmostEqual(said["pelvis"]["other_hip"], math.dist(other, here.other), places=1)
        self.assertGreater(said["pelvis"]["other_hip"], 1.0)
        # A shin that folds twenty degrees otherwise, and once the other way round, is told so.
        aside = [about(RIGHT, by) @ DOWN for by in (20.0, 20.0, 200.0)]
        ways = (ways[0], np.array([wanted[k] @ aside[k] for k in range(3)]) @ hip.turn)
        said = tool.told(bones, here, turns, ways)[0]["thigh"]
        self.assertAlmostEqual(said["shin"], 20.0, delta=0.1)
        self.assertAlmostEqual(said["shin_most"], 160.0, delta=0.1)

    def test_how_far_off_the_points_are(self) -> None:
        points = np.array([[n, 0.0, 0.0] for n in range(11)], dtype=float)
        got = tool.off(laid.Laid(2.0, np.eye(3), np.array([0.0, 0.5, 0.0])), points, 2.0 * points + np.arange(11)[:, None] * [0.0, 0.0, 0.1])
        self.assertEqual(got["size"], 2.0)
        self.assertAlmostEqual(got["off"], math.hypot(0.5, 0.5))
        self.assertAlmostEqual(got["off_most"], math.hypot(0.5, 0.9))


class Drawn(unittest.TestCase):
    def test_only_what_is_near_the_hip_is_drawn(self) -> None:
        points = np.array([[10.0 - tool.BEHIND - 1, 0, 0], [10.0 - tool.BEHIND + 1, 0, 0], [10, 0, 0], [10, 5, 0], [10 + tool.AHEAD - 1, 0, 0], [10 + tool.AHEAD + 1, 0, 0]], dtype=float)
        # At the second moment all lie far off, and it is the first that says.
        frames = np.array([points, points + 1000.0])
        got, faces = tool.cropped(frames, np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]), scan())
        np.testing.assert_allclose(got, frames[:, 1:5])
        self.assertEqual(faces.tolist(), [[2, 1, 0], [3, 2, 1]])

    def test_a_muscle_is_asked_in_the_files_own_axes(self) -> None:
        here, turn = scan(), about([1, 2, 3], 40.0)
        ((asked, shift, bend),) = tool.jobs_of(np.array([turn]), np.array([0.25]), here)
        point = np.array([3.0, -40.0, 9.0])
        np.testing.assert_allclose(asked @ (SCAN @ point) + shift, SCAN @ tool.moved(turn, point, here), atol=1e-9)
        self.assertEqual(bend, 0.15625)


class Muscles(unittest.TestCase):
    def test_what_a_muscle_needs_is_read_from_v4(self) -> None:
        def small(*corners: tuple[float, float, float]) -> np.ndarray:
            """A triangle at each place, too small to be cut up."""
            return np.array([[x + a, y + b, z] for x, y, z in corners for a, b in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5))])

        def saved(base: Path, name: str, *frames: np.ndarray) -> None:
            np.savez(base / f"{name}.npz", frames=np.array(frames), f=np.arange(len(frames[0])).reshape(-1, 3))

        with tempfile.TemporaryDirectory() as name:
            base = Path(name) / "alligator-v4" / "assets"
            base.mkdir(parents=True)
            for n, group in enumerate(("brevis", "longus")):
                saved(base, f"v4-R Caudofemoralis {group}", small((n, 0, 0)), small((n, 0, 9)))
            # The far one of each is past forty behind the hip, and only the first frame counts.
            saved(base, "bone-Torso", small((-9, 1, 2), (41, 1, 2)), small((-8, 5, 5), (-7, 5, 5)))
            saved(base, "bone-Caudal", small((39, 3, 4), (60, 3, 4)), small((30, 5, 5), (31, 5, 5)))
            saved(base, "bone-RFemur", small((0, -30, 1), (0, 30, 1)), small((0, -40, 1), (0, 40, 1)))
            with mock.patch.object(tool, "HELD", ["what an earlier run held"]):
                tool.hold(Path(name))
                (got,) = tool.HELD
        self.assertEqual(sorted(got.bellies), ["brevis", "longus"])
        for n, group in enumerate(("brevis", "longus")):
            np.testing.assert_allclose(got.bellies[group][0], [small((n, 0, 0)), small((n, 0, 9))])
            self.assertEqual(got.bellies[group][1].tolist(), [[0, 1, 2]])
        self.assertEqual(sorted(map(tuple, got.still.tolist())), sorted(map(tuple, small((-9, 1, 2), (39, 3, 4)).tolist())))
        self.assertEqual(sorted(map(tuple, got.thigh.tolist())), sorted(map(tuple, small((0, -30, 1)).tolist())))

    def test_each_muscle_is_carried_in_turn_and_measured(self) -> None:
        faces = np.array([[0, 1, 2]])
        rows = {group: np.stack([np.full((4, 3), n + t) for t in (0.0, 1.0)]) for n, group in enumerate(tool.MUSCLES)}
        held = tool.Flesh({group: (frames, faces) for group, frames in rows.items()}, np.zeros((2, 3)), np.array([[1.0, 0.0, 0.0]]))
        asked: list[Any] = []

        def carry(shape: Any, _: Any, short: bool, turn: Any, shift: Any, tree: Any, volume: float) -> Any:
            asked.append((shape[0, 0], short, len(tree.data), tree.data[2].tolist(), volume))
            return shape + 10.0, None

        def measure(shape: Any) -> Any:
            # As long as its first corner says, and every ring a hundred and a half wide in the scan and otherwise less by its number.
            return 2.0 + shape[0, 0], np.full(41, 100.0) if shape[0, 0] < 5 else 100.0 - np.arange(41)

        with (
            mock.patch.object(tool, "HELD", [held]), mock.patch.object(tool.carry, "carried", carry), mock.patch.object(tool.sections, "measure", measure),
            mock.patch.object(tool.sections, "volume", lambda shape, _: float(shape[0, 0])), mock.patch.object(tool.sections, "samples", lambda shape, _: np.zeros((5, 3))),
        ):  # fmt: skip
            got = tool.carried((about(UP, 90.0), np.array([0.0, 0.0, 7.0]), 0.5))
        # The thigh is where the pose puts it, and the second muscle keeps clear of the first one too.
        self.assertEqual([one[:3] for one in asked], [(0.5, True, 3), (1.5, False, 8)])
        np.testing.assert_allclose(asked[0][3], [0.0, 1.0, 7.0], atol=1e-12)
        self.assertEqual([one[4] for one in asked], [0.0, 1.0])
        self.assertAlmostEqual(got["brevis"]["length"], 100.0 * (12.5 / 2.0 - 1.0))
        self.assertAlmostEqual(got["longus"]["length"], 100.0 * (13.5 / 3.0 - 1.0))
        self.assertAlmostEqual(got["brevis"]["section"], -12.0)
        self.assertAlmostEqual(got["longus"]["section"], -11.0)


BENT = np.array([[[-x, y, z + 0.5 * k] for x in (0.0, 30.0, 200.0) for y in (0.0, -9.0) for z in (0.0, 4.0)] for k in range(3)])


def assets(folder: Path) -> Path:
    """A made-up build of V7, in the file's own axes."""
    new = folder / "alligator-v7" / "assets"
    new.mkdir(parents=True)
    box = np.array([[x, y, z] for x in (-20.0, -5.0) for y in (-60.0, -30.0) for z in (0.0, 9.0)])
    np.savez(new / "rest-RFemur.npz", frames=np.array([np.vstack([box * [1, -1, 1], box])]), f=np.vstack([grid(), grid() + 8]))
    np.savez(new / "bone-Torso.npz", frames=BENT[:1], f=grid())
    np.savez(new / "bone-Caudal.npz", frames=BENT, f=grid())
    for n, group in enumerate(tool.MUSCLES):
        np.savez(new / f"v7-R Caudofemoralis {group}.npz", frames=BENT + n, f=grid())
    return folder


class Whole(unittest.TestCase):
    def run_it(self, folder: Path, *more: str, **other: Any) -> tuple[str, list[Any]]:
        """The whole tool on the made-up deposit, with the made-up hip for a scan and muscles that say which pose they were asked in."""
        path = folder / "steps.zip"
        if not path.exists():
            # Written once, as an archive holds the time it was written at and its own bytes are asked after.
            self.source = deposit(path)
        built = folder / "built"
        if not built.exists():
            assets(built)
        rows = json.loads((tool.V7 / "deformation.json").read_text())
        asked: list[Any] = []

        def carried(job: Any) -> Any:
            n = len(asked)
            asked.append(job)
            out = {}
            for group in tool.MUSCLES:
                was = rows[f"R Caudofemoralis {group}"][OLD][tool.AGAIN[n]] if n < len(tool.AGAIN) else {"length_change_pct": float(n), "area_change_pct": -float(n)}
                out[group] = {"shape": BENT[0] + 0.1 * n, "length": was["length_change_pct"], "section": was["area_change_pct"]}
            return out

        class Here:
            def __init__(self, jobs: int, initializer: Any, initargs: Any) -> None:
                self.asked = (jobs, initializer, initargs)

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def map(self, do: Any, jobs: Any) -> Any:
                return [do(job) for job in jobs]

        here, still = scan(), laid.Laid(1.0, np.eye(3), np.zeros(3))
        out = io.StringIO()
        opened = gator.opened

        def more_steps(path: Path) -> Any:
            """The deposit with two more steps of the same animal, which are another's again, and its stride begun late."""
            steps, whole, shapes = opened(path)
            self.seconds = float(whole.times[-1] - whole.times[0])
            other = next(one for one in steps if one.animal != whole.animal)
            return [*steps, *(replace(other, animal=whole.animal, trial=f"more{n}") for n in range(2))], replace(whole, times=whole.times + 5.0), shapes

        patched: dict[str, Any] = {
            "scanned": lambda built: here, "old_poses": lambda scan: np.array([about(AHEAD, by) for by in np.linspace(20.0, 60.0, 41)]), "whole_stride": lambda path, trial: 3.47,
            "told": lambda bones, scan, turns, ways: ({"checked": 1.0}, still, still), "carried": carried, "ProcessPoolExecutor": Here,
        }  # fmt: skip
        with mock.patch.object(gator, "SOURCE", self.source), mock.patch.object(gator, "opened", more_steps), mock.patch.multiple(tool, **patched | other), contextlib.redirect_stdout(out):
            tool.main(["--steps", str(path), "--built", str(built), "--out", str(folder / "docs" / "thigh.json"), "--film", str(folder / "film" / "stride.npz"), "--jobs", "1", *more])
        return out.getvalue(), asked

    def test_the_whole_tool_and_its_verify(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            said, asked = self.run_it(folder)
            table = json.loads((folder / "docs" / "thigh.json").read_text())
            with np.load(folder / "film" / "stride.npz") as opened:
                film = {key: opened[key] for key in opened.files}
            stamp = (folder / "film" / "stride.npz").stat().st_mtime_ns
            again, _ = self.run_it(folder, "--verify")
            self.assertIn("agrees with", again)
            self.assertEqual((folder / "film" / "stride.npz").stat().st_mtime_ns, stamp)
            path = folder / "docs" / "thigh.json"
            table["low"][RECORDED][3] += 2.0
            path.write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found: .*low.*recorded"):
                self.run_it(folder, "--verify")
            table["low"][RECORDED][3] -= 2.0
        self.assertEqual((table["version"], table["laid"]), ("bones-v38", {"checked": 1.0}))
        air, count = table["stride"]["moments"]["air"], sum(table["stride"]["moments"].values())
        self.assertEqual((table["stride"]["trial"], table["stride"]["animal"], count, table["stride"]["whole_seconds"]), (gator.WHOLE, "al05", 9, 3.47))
        self.assertGreater(air, 0)
        # V7's five poses first, and then every recorded moment with the tail at the same share of the time down.
        self.assertEqual(len(asked), len(tool.AGAIN) + count)
        np.testing.assert_allclose([job[2] for job in asked[5:]], [tool.eased(share) for share in tool.clock(air, count)])
        np.testing.assert_allclose([job[2] for job in asked[:5]], [tool.eased(k / 40) for k in tool.AGAIN])
        # In the air the muscles were asked first. On the ground they grow by one a moment.
        for group in tool.MUSCLES:
            got = table["muscle"][group]
            self.assertEqual((got["length"]["air"], got["length"]["ground"]), ([5.0, 4.0 + air], [5.0 + air, 4.0 + count]))
            self.assertEqual((got["section"]["air"], got["section"]["ground"]), ([-4.0 - air, -5.0], [-4.0 - count, -5.0 - air]))
            self.assertEqual((got["through"][RECORDED][0], got["through"][RECORDED][-1], len(got["through"][RECORDED])), (5.0 + air, 4.0 + count, 21))
        self.assertAlmostEqual(table["muscle"]["brevis"]["length"][OLD][1], 42.0, delta=0.1)
        self.assertAlmostEqual(table["muscle"]["brevis"]["through"][OLD][0], 42.0, delta=0.1)
        np.testing.assert_allclose(table["low"][OLD], np.linspace(20.0, 60.0, 21), atol=1e-3)
        np.testing.assert_allclose(table["fold"][OLD], 0.0, atol=1e-3)
        np.testing.assert_allclose(table["turned"]["through"], laid.apart(self.of(film, RECORDED, air), np.array([about(AHEAD, by) for by in np.linspace(20.0, 60.0, 21)])), rtol=6e-4)
        self.assertAlmostEqual(table["turned"]["most"], max(table["turned"]["through"]))
        self.assertAlmostEqual(table["turned"]["middle"], sorted(table["turned"]["through"])[10])
        self.assertLessEqual(table["pointed"]["most"], table["turned"]["most"])
        self.assertIn(f"{table['turned']['middle']:.0f} degrees from the recorded one at the middle", said)
        # The animal's own other steps, and no other animal's.
        self.assertEqual(table["others"]["steps"], len(table["steps"]))
        self.assertTrue({"more0", "more1"} <= set(table["steps"]))
        self.assertFalse(set(table["steps"]) & {trial for trial, (animal, *_) in STEPS.items() if animal != "al05"})
        self.assertNotIn(gator.WHOLE, table["steps"])
        self.assertAlmostEqual(table["stride"]["closes"], float(laid.apart(film[f"{RECORDED}.turn"][-1], film[f"{RECORDED}.turn"][0])), delta=0.06)
        self.drawn(film, air, count)
        self.held(table, film, air)

    def held(self, table: dict[str, Any], film: dict[str, Any], air: int) -> None:
        """What the table says of the recorded thigh, asked of the film again."""
        here, turns = scan(), film[f"{RECORDED}.turn"]
        self.assertEqual({key: len(table[key]["air"]) for key in ("low", "back", "fold")}, dict.fromkeys(("low", "back", "fold"), air))
        np.testing.assert_allclose(table["low"]["air"], tool.hung(turns[:air], here)["low"], rtol=2e-3)
        own, was = self.of(film, RECORDED, air), np.array([about(AHEAD, by) for by in np.linspace(20.0, 60.0, 21)])
        apart = [math.degrees(math.acos(float((one @ RIGHT) @ (two @ RIGHT)))) for one, two in zip(own, was, strict=True)]
        np.testing.assert_allclose(table["pointed"]["through"], apart, rtol=2e-3)
        self.assertAlmostEqual(table["pointed"]["most"], max(table["pointed"]["through"]))
        near = tool.gaps(turns, here)
        np.testing.assert_allclose(table["gap"][RECORDED], [near.min(), near.max()], rtol=2e-3)
        self.assertEqual(table["gap"]["least_at"], int(near.argmin()))
        old = tool.gaps(np.array([about(AHEAD, by) for by in np.linspace(20.0, 60.0, 41)]), here)
        np.testing.assert_allclose(table["gap"][OLD], [old.min(), old.max()], rtol=2e-3)
        self.assertNotEqual(int(near.argmin()), int(near.argmax()))
        self.assertAlmostEqual(table["stride"]["seconds"], self.seconds, places=3)
        faces = tool.facing(turns, here)
        for group in tool.MUSCLES:
            got = table["faces"][group]
            for key, part in ((RECORDED, faces[group][air:]), ("air", faces[group][:air])):
                np.testing.assert_allclose(got[key], tool.ends(part), rtol=2e-3)
        # What the foot does in the air reaches past what it does on the ground, so that the two cannot be mistaken.
        self.assertTrue(any(tool.ends(row[:air])[0] < tool.ends(row[air:])[0] or tool.ends(row[:air])[1] > tool.ends(row[air:])[1] for row in faces.values()))

    def of(self, film: dict[str, Any], way: str, air: int) -> np.ndarray:
        turns = film[f"{way}.turn"][air:]
        return tool.between(turns, np.linspace(0.0, 1.0, 21) * (len(turns) - 1))

    def drawn(self, film: dict[str, Any], air: int, count: int) -> None:
        self.assertEqual((int(film["air"]), len(film["share"])), (air, count))
        # The right thigh of the two, the way the animal is.
        self.assertEqual(film["thigh.faces"].tolist(), grid()[:, ::-1].tolist())
        np.testing.assert_allclose(laid.apart(film[f"{OLD}.turn"], np.array([about(AHEAD, 20.0 + 40.0 * share) for share in film["share"]])), 0.0, atol=1e-5)
        np.testing.assert_allclose(film[f"{OLD}.fold"], 0.0, atol=1e-6)
        np.testing.assert_allclose(film[f"{RECORDED}.fold"], tool.hung(film[f"{RECORDED}.turn"], scan())["fold"], atol=1e-9)
        # What lies two hundred ahead is not drawn. Of three rows of corners the first two are.
        self.assertEqual((film["trunk.points"].shape, film["tail.points"].shape), ((1, 8, 3), (count, 8, 3)))
        for k, share in enumerate(film["share"]):
            np.testing.assert_allclose(film["tail.points"][k], (sections.frame({"frames": BENT}, tool.eased(float(share))) @ SCAN)[:8], atol=1e-4)
            np.testing.assert_allclose(film[f"{OLD}.longus"][k], ((sections.frame({"frames": BENT}, float(share)) + 1.0) @ SCAN)[:8], atol=1e-4)
            np.testing.assert_allclose(film[f"{RECORDED}.longus"][k], ((BENT[0] + 0.1 * (5 + k)) @ SCAN)[:8], atol=1e-4)
        self.assertEqual(film["brevis.faces"].shape[1], 3)
        np.testing.assert_allclose(film[f"{RECORDED}.brevis.length"], 5.0 + np.arange(count))
        self.assertAlmostEqual(float(film[f"{OLD}.brevis.length"][air]), 42.0, delta=0.1)

    def test_v7s_own_figures_have_to_come_out_first(self) -> None:
        with tempfile.TemporaryDirectory() as name, self.assertRaisesRegex(SystemExit, "V7's brevis at pose 1 comes out"):
            self.run_it(Path(name), carried=lambda job: {group: {"shape": BENT[0], "length": 0.0, "section": 0.0} for group in tool.MUSCLES})


if __name__ == "__main__":
    unittest.main()
