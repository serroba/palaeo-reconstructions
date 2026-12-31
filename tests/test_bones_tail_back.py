"""The alligator's tail put back, on a made-up tail that was cut into lengths, turned and set straight, and on the made-up tail of Bones V39."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]

import bones_tail_back as tool
import test_bones_coat as made_coat
from bones import coat, lattice, mend
from bones.lattice import Put
from test_bones_lattice import ON, VOXEL, traced, turned


def stops(case: unittest.TestCase, said: str) -> Any:
    return case.assertRaisesRegex(SystemExit, said)


NAMES = ("Tail7", "Tail8", "Tail6")
CUTS = (-50.0, -110.0, -165.0, -205.0)
COUNTS = (1500, 1300, 900)


class Cut:
    """A trunk and three lengths behind it as they lay, whose corners are on the scan's voxels and are shared along the cuts, and the lengths as published: turned back at each joint, and all of them moved."""

    def __init__(self) -> None:
        cuts = [traced((-12, -12, z - 2.0), (12, 12, z + 2.0), 60, 20 + n, 0.0) for n, z in enumerate(CUTS[:-1])]
        self.trunk = np.concatenate([traced((-15, -15, -50), (15, 15, 0), 1500, 30), cuts[0]])
        self.lay = [np.concatenate([traced((-15, -15, far), (15, 15, near), count, 31 + n), cuts[n], *cuts[n + 1 : n + 2]]) for n, ((near, far), count) in enumerate(zip(pairwise(CUTS), COUNTS, strict=True))]
        self.turns, self.moves, self.given, self.joints = [], [], [], []
        before, onto = np.eye(3), np.zeros(3)
        for n, (points, own) in enumerate(zip(self.lay, (turned(1.0, 2.5, -1.0), turned(-4.0, 3.0, 2.0), turned(2.0, 5.0, 1.0)), strict=True)):
            turn = before @ own
            # Each was turned about the middle of its front end, on the one before it as that was set straight; the first was moved as well.
            joint = np.array([0.5, -1.0, CUTS[n] + 2.0])
            straight = (joint - onto) @ before + ([0.0, -7.0, -2.0] if n == 0 else [0.0, 0.0, 0.0])
            move = joint - turn @ straight
            self.turns.append(turn)
            self.moves.append(move)
            self.joints.append(straight)
            self.given.append(np.round((points - move) @ turn, 3))
            before, onto = turn, move
        self.points = np.concatenate(self.given)
        ends = np.cumsum([0, *map(len, self.given)])
        self.whose = {name: np.arange(near, far) for name, (near, far) in zip(NAMES, pairwise(ends), strict=True)}


MADE = Cut()


class Files(unittest.TestCase):
    TEXT = "v 0 0 1\nv 0 0 -9\ng group1 Tail11:low part\nf 2/1/1 2//4 2\nv 1 0 -8\nf 3 2 3\nv 1 1 5\ng Tail7:up\nf 1 4 1 1"

    def test_the_lengths_from_the_trunk_on(self) -> None:
        found = tool.grouped(self.TEXT)
        self.assertEqual(list(found), ["Tail7", "Tail11"])
        self.assertEqual([one.tolist() for one in found.values()], [[0, 3], [1, 2]])

    def test_a_face_of_no_length_is_refused(self) -> None:
        for text in ("v 0 0 1\nf 1 1 1", self.TEXT + "\ng Spare\nf 1 1 1"):
            with stops(self, "bones tail back: some of the tail's faces are of no length"):
                tool.grouped(text)

    def test_what_stands_on_the_voxels(self) -> None:
        asked = np.array([[3.5, 2.0, 7.0], [3.0, 2.5, 7.0], [3.0, 2.0, 7.3], [3.5, 2.5, 7.2]]) * VOXEL + ON.start
        rows = ["\n".join(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in points) + "\nf 1 2 3\n" for points in (asked, asked + 0.02)]
        with io.BytesIO() as held:
            with zipfile.ZipFile(held, "w") as archive:
                for name, text in {"A/Bones/Skull.obj": rows[0], "A/BodyVolumes/Neck.obj": rows[1], "A/Bones/WholeTail.obj": rows[1], "A/Other/Skull.obj": rows[1], "__MACOSX/A/Bones/Skull.obj": rows[1], "A/Bones/deep/Skull.obj": rows[1], "A/Bones/notes.txt": "x"}.items():
                    archive.writestr(name, text)
            with zipfile.ZipFile(held) as archive:
                self.assertEqual(tool.stood(archive, ON, "WholeTail"), {"Bones/Skull": 0.5, "BodyVolumes/Neck": 0.0})
                self.assertEqual(len(tool.stood(archive, ON)), 3)

    def test_ends(self) -> None:
        points = np.array([[0.0, y, z] for y, z in ((1, 0), (2, -5), (9, -7), (4, -20), (5, -27), (6, -60), (7, -80), (8, -100))])
        self.assertEqual(tool.end_of(points, False)[:, 1].tolist(), [1, 2, 9, 4])
        self.assertEqual(tool.end_of(points, True)[:, 1].tolist(), [7, 8])
        self.assertEqual(tool.front_of(points).tolist(), [0.0, 1.5, 0.0])


class Back(unittest.TestCase):
    joints: dict[str, tool.Joint]

    @classmethod
    def setUpClass(cls) -> None:
        cls.joints = tool.put_back(MADE.points, MADE.whose, MADE.trunk, ON)

    def test_every_length_goes_back_where_it_lay(self) -> None:
        for name, lay, turn in zip(NAMES, MADE.lay, MADE.turns, strict=True):
            put = self.joints[name].put
            self.assertLess(mend.angle(put.turn @ turn.T), 0.003, name)
            self.assertLess(np.linalg.norm(put.of(MADE.points[MADE.whose[name]]) - lay, axis=1).max(), 0.002, name)
            self.assertAlmostEqual(put.share, ON.share(lay), delta=0.02)

    def test_what_is_said_of_a_joint(self) -> None:
        self.assertEqual(list(self.joints), list(NAMES))
        for name, cut in zip(NAMES, (60, 60, 60), strict=True):
            said = self.joints[name].said
            self.assertGreaterEqual(said["shared"][0], cut - 3)
            self.assertLess(max(said["shared"][1:]), 6)
            self.assertGreater(said["stands"][0], 4.0 * said["stands"][1])
            self.assertGreater(said["places"], 100)

    def test_the_turns_say_it_again(self) -> None:
        self.assertNotIn("hinge", self.joints["Tail7"].said)
        for n in (1, 2):
            hinge = self.joints[NAMES[n]].said["hinge"]
            self.assertLess(hinge["slid"], 0.002)
            # The line it went round runs through the joint it was made to turn at, which is not the middle of its front end.
            way = Rotation.from_matrix(MADE.turns[n - 1].T @ MADE.turns[n]).as_rotvec()
            apart = MADE.joints[n] - tool.front_of(MADE.given[n])
            self.assertAlmostEqual(hinge["off"], float(np.linalg.norm(np.cross(apart, way / np.linalg.norm(way)))), delta=0.1)
            self.assertEqual(hinge["alike"][1], 51 * 51 * 81)

    def test_how_many_places_are_as_good(self) -> None:
        put, onto = self.joints["Tail8"].put, self.joints["Tail7"].put
        points = MADE.points[MADE.whose["Tail8"]]
        turn = onto.turn.T @ put.turn
        way = Rotation.from_matrix(turn).as_rotvec()
        way /= np.linalg.norm(way)
        near, across = tool.front_of(points), np.cross(way, [1.0, 0.0, 0.0])
        for slid, aside in ((0.0, 0.0), (0.31, 0.0), (0.31, 2.0)):
            there = put.move + onto.turn @ (slid * way + aside * across)
            with patch.object(tool, "REACH", (3.1, 3.1, 3.1)):
                found = tool.hinged(points, Put(put.turn, there, 1.0), onto, ON)
            self.assertAlmostEqual(found["slid"], slid, delta=0.002)
            # Each place asked by itself: how far the joint would go along the line, and how far the line is from it.
            alike = 0
            for step in np.ndindex(11, 11, 13):
                move = (there + (np.array(step) - [5, 5, 6]) * VOXEL - onto.move) @ onto.turn
                along = way @ move
                at = np.linalg.lstsq(np.eye(3) - turn, move - along * way, rcond=None)[0]
                off = np.linalg.norm(np.cross(at - near, way))
                alike += abs(along) <= max(tool.SLID, found["slid"]) + 1e-9 and off <= found["off"] + 1e-6
            self.assertEqual(found["alike"], [alike, 11 * 11 * 13])
        self.assertGreater(alike, 10)

    def test_a_length_is_turned_back_on_a_scan_like_the_caimans(self) -> None:
        tall = lattice.Lattice(ON.start, np.array([0.43, 0.43, 1.25]))
        lay, turn = traced((-15, -10, -40), (15, 12, 10), 2500, 43, 0.45, tall, (0.05, 0.15)), turned(3.0, 6.0, -4.0)
        put = tool.turned_back(np.round((lay - 4.0) @ turn, 3), tall)
        self.assertLess(mend.angle(put.turn @ turn.T), 0.003)
        self.assertAlmostEqual(put.share, tall.share(lay), delta=0.02)

    def test_what_shares_no_corners_is_refused(self) -> None:
        put = Put(np.eye(3), np.zeros(3), 1.0)
        with stops(self, "a length shares no corners with what is before it"):
            tool.joined(MADE.lay[0], put, traced((-9, -9, -52), (9, 9, -48), 50, 40, 1.0), ON)

    def test_only_what_is_near_the_cut_is_asked(self) -> None:
        # A lump of corners that both have, far from the cut and at another place, is not seen.
        put, lump = Put(np.eye(3), np.zeros(3), 1.0), traced((-9, -9, -84), (9, 9, -80), 300, 41, 0.0)
        found = tool.joined(np.concatenate([MADE.lay[0], lump]), put, np.concatenate([MADE.trunk, lump + [0.6, 0.0, 60.0]]), ON)
        np.testing.assert_allclose(found.put.move, 0.0, atol=1e-9)

    def test_the_best_other_place_near_by(self) -> None:
        cut = traced((-12, -12, -52), (12, 12, -48), 40, 42, 0.0)
        found = tool.joined(cut, Put(np.eye(3), np.array([0.6, 0.0, 0.0]), 1.0), np.concatenate([cut, cut[:12] + [0.0, 0.0, 5.0], cut[:18] + [0.0, 0.0, 7.0], cut[:3] + [0.0, 0.6, 0.0]]), ON)
        np.testing.assert_allclose(found.put.move, 0.0, atol=1e-9)
        # Seven millimetres off is not near by.
        self.assertEqual(found.said["shared"], [40, 3, 12])


class Tried(unittest.TestCase):
    def test_a_length_is_thrown_about(self) -> None:
        points = np.random.default_rng(1).uniform(-20, 20, (50, 3))
        many = [tool.thrown(points, np.random.default_rng(seed)) for seed in range(40)]
        for given, angle in many:
            turn, _ = mend.rigid(points, given)
            self.assertAlmostEqual(mend.angle(turn), angle, delta=0.01)
            self.assertLess(np.abs(given.mean(axis=0) - points.mean(axis=0)).max(), tool.AWAY + 0.001)
            np.testing.assert_array_equal(np.round(given, 3), given)
        self.assertAlmostEqual(float(np.sqrt(np.mean([angle**2 for _, angle in many]))), tool.THROWN, delta=1.5)
        self.assertGreater(max(np.abs(given.mean(axis=0) - points.mean(axis=0)).max() for given, _ in many), 0.9 * tool.AWAY)

    def test_they_go_back_to_where_they_were(self) -> None:
        read = {tool.TRUNK: (MADE.trunk, np.zeros((0, 3))), **{name: (points, np.zeros((0, 3))) for name, points in zip(("Tail1", "Tail2"), MADE.lay, strict=False)}}
        with patch.object(tool, "CAIMAN", ("Tail1", "Tail2")):
            found = tool.tried_on(read, ON)
        self.assertEqual(list(found), ["Tail1", "Tail2"])
        for (name, one), points in zip(found.items(), MADE.lay, strict=False):
            self.assertLess(one["off"], 0.003, name)
            self.assertGreater(one["turned"], 0.5)
            self.assertEqual(one["corners"], len(points))
            self.assertGreater(one["shared"][0], 55)


class Held(unittest.TestCase):
    def test_how_high_the_bones_lie(self) -> None:
        z = np.linspace(0.0, -100.0, 21)
        lean = np.linspace(10.0, 40.0, 21)
        up = np.column_stack([np.sin(np.radians(lean)), np.cos(np.radians(lean))])
        hide = made_coat.tube(np.zeros((21, 2)), np.full(21, 6.0), np.full(21, 20.0), lean, z)
        # Four tenths of the way up, and a millimetre and a half to one side.
        bones = np.column_stack([-8.0 / 2.0 * up + 1.5 * np.column_stack([up[:, 1], -up[:, 0]]), z])
        found = tool.heights(hide, bones, z[2:-2:4])
        np.testing.assert_allclose(found[:, 0], 0.4, atol=0.003)
        np.testing.assert_allclose(found[:, 1], 1.5, atol=0.05)

    def test_a_round_tail_leans_as_the_last_cut_did(self) -> None:
        z = np.linspace(0.0, -100.0, 21)
        hide = made_coat.tube(np.zeros((21, 2)), np.where(z > -50, 6.0, 9.9), np.full(21, 10.0), np.where(z > -50, 30.0, 80.0), z)
        bones = np.column_stack([np.full(21, 3.0 * np.sin(np.radians(30.0))), np.full(21, 3.0 * np.cos(np.radians(30.0))), z])
        np.testing.assert_allclose(tool.heights(hide, bones, np.array([-25.0, -75.0])), [[0.65, 0.0], [0.65, 0.0]], atol=0.03)

    def test_halves(self) -> None:
        found = np.array([[0.5, -1.0], [0.7, 2.0], [0.6, 3.0], [0.1, 0.5], [0.2, -0.4], [0.3, 0.1], [0.4, 0.0]])
        self.assertEqual(tool.by_halves(found)["high"], [0.6, 0.25])
        self.assertEqual(tool.by_halves(found)["side"], [2.0, 0.25])
        # Seventeen cuts, of which the last two are the last eighth.
        long = np.column_stack([[0.6, 0.7, *np.linspace(0.5, 0.2, 13), 0.4, 0.3], np.zeros(17)])
        self.assertEqual(tool.by_halves(long)["ends"], [0.6, 0.2, 0.3, 0.4])

    def test_where_it_is_cut(self) -> None:
        self.assertEqual(tool.cuts_of(np.array([[0.0, 0.0, -3.0], [0.0, 0.0, -48.0]])).tolist(), [-13.0, -23.0, -33.0])

    def test_as_the_study_before_had_it(self) -> None:
        made_coat.Tail.setUpClass()
        one = made_coat.Tail
        found = tool.as_was(one.points, one.faces, one.hide)
        self.assertEqual(found.shape, one.points.shape)
        wanted = np.concatenate([one.fore[0], *(bone.points for bone in one.out.values())])
        # The beads were made from the trunk to the tip, and are laid in that order.
        np.testing.assert_allclose(found, wanted)
        self.assertGreater(np.abs(found - one.points).max(), 10.0)

    def test_the_other_animal_is_the_one_that_was_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Caiman.zip"
            path.write_bytes(b"another")
            with stops(self, "Caiman.zip is not the scan this study read"):
                tool.caiman_tail(path)


class Walked(unittest.TestCase):
    points: Any
    faces: Any
    whose: dict[str, Any]
    trunk: Any

    @classmethod
    def setUpClass(cls) -> None:
        # Beads of eight corners along a straight tail that is told in three lengths.
        beads = [made_coat.box((-1.0, -62.0, z - 4.0), (1.0, -58.0, z + 4.0)) for z in np.arange(-260.0, -560.0, -10.0)]
        cls.points, cls.faces = made_coat.tool.together(beads)
        cls.whose = {name: np.flatnonzero((cls.points[:, 2] <= near) & (cls.points[:, 2] > far)) for name, near, far in zip(NAMES, (0.0, -355.0, -475.0), (-355.0, -475.0, -900.0), strict=True)}
        cls.trunk = made_coat.turned((0, 1, 0), 90.0, (1.0, 2.0, 3.0))

    def tail(self, puts: Any, begin: Any = (0.0, 0.0, 0.0)) -> tool.Tail:
        return tool.Tail({name: tool.Joint(put, {}) for name, put in zip(NAMES, puts, strict=True)}, self.whose, np.array(begin))

    def test_no_bead_is_broken(self) -> None:
        breaks, of = self.tail([Put(np.eye(3), np.zeros(3), 1.0)] * 3).broken(self.points, self.faces)
        self.assertEqual([name for name, _, _ in breaks], [name for name in NAMES for _ in range(2)])
        for (_, _, end), (_, begin, _) in pairwise(breaks):
            np.testing.assert_allclose(end, begin)
        self.assertEqual((breaks[0][1][2], breaks[-1][2][2]), (-256.0, -554.0))
        # The first length is ten beads, and its break is half way along it.
        self.assertAlmostEqual(breaks[0][2][2], 0.5 * (-256.0 - 356.0))
        self.assertEqual(np.bincount(of).tolist(), [0, 40, 40, 48, 48, 32, 32])
        self.assertTrue((of.reshape(-1, 8) == of[::8, None]).all())
        self.assertTrue((np.diff(of) >= 0).all())

    def test_a_tail_that_sinks_is_broken_where_it_lies(self) -> None:
        # Eight beads to the first length and each a millimetre under the one before it, with a bone that hangs far under the middle one.
        sunk = self.points - np.outer(np.repeat(np.arange(len(self.points) // 8), 8), [0.0, 1.0, 0.0])
        sunk[36:40, 1] -= 50.0
        with patch.object(tool, "HALVES", 4):
            breaks, of = self.tail([Put(np.eye(3), np.zeros(3), 1.0)] * 3).broken(sunk, self.faces)
        self.assertEqual(len(breaks), 12)
        z = np.array([near[2] for _, near, _ in breaks] + [breaks[-1][2][2]])
        self.assertTrue((np.diff(z) < 0.0).all())
        np.testing.assert_allclose(np.diff(z)[:4], -25.0)
        # Each break is as low as the beads round it, and so is the very tip.
        for at, height in zip(z, [near[1] for _, near, _ in breaks] + [breaks[-1][2][1]], strict=True):
            self.assertAlmostEqual(height, -60.0 + (at + 260.0) / 10.0, delta=2.1)
        self.assertEqual(sorted(set(of.tolist())), list(range(1, 13)))

    def hide(self, lean: float = 0.0) -> Any:
        z = np.linspace(-200.0, -565.0, 74)
        return made_coat.tube(np.tile([0.0, -55.0], (74, 1)), np.full(74, 8.0), np.full(74, 25.0), lean * np.clip((-370.0 - z) / 100.0, 0.0, 1.0), z)

    def test_in_the_walk_it_is_straight_again(self) -> None:
        puts = [Put(turn, at - turn @ at + move, 1.0) for turn, at, move in zip((turned(1.0, 2.0, 0.0), turned(3.0, 5.0, 0.0), turned(3.0, 9.0, 0.0)), np.array([[0.0, -60.0, z] for z in (-300.0, -410.0, -520.0)]), np.array([[1.0, 4.0, 2.0], [4.0, 5.0, 3.0], [5.0, 6.0, 3.0]]), strict=True)]
        (left, none), bones, more = self.tail(puts, (0.5, 7.0, 2.0))(self.points, self.faces, self.hide(), self.trunk)
        self.assertEqual((left.shape, none.shape, more, list(bones)), ((0, 3), (0, 3), {}, [f"tail.{n}" for n in range(1, 7)]))
        # In the scan each is where it lay. In the walk each is as published, moved to the end of the trunk and with the trunk.
        lay = np.concatenate([put.of(self.points[some]) for put, some in zip(puts, self.whose.values(), strict=True)])
        np.testing.assert_allclose(np.concatenate([one.points for one in bones.values()]), lay)
        self.assertEqual(sum(len(one.faces) for one in bones.values()), len(self.faces))
        there = np.concatenate([one.points @ one.rest[:3, :3].T + one.rest[:3, 3] for one in bones.values()])
        np.testing.assert_allclose(there, (self.points + [0.5, 7.0, 2.0]) @ self.trunk[:3, :3].T + self.trunk[:3, 3], atol=0.02)
        for one, (name, near, far) in zip(bones.values(), self.tail(puts).broken(self.points, self.faces)[0], strict=True):
            assert one.ends is not None
            self.assertEqual(one.by, "trunk")
            put = puts[NAMES.index(name)]
            np.testing.assert_allclose(one.ends, put.of(np.array([near, far])))

    def test_in_the_walk_it_is_rolled_upright(self) -> None:
        puts = [Put(np.eye(3), np.zeros(3), 1.0)] * 3
        tail = self.tail(puts)
        _, bones, _ = tail(self.points, self.faces, self.hide(20.0), self.trunk)
        # Ahead of where the tail bends nothing is told of its lean, and it is not rolled at all.
        for name in ("tail.1", "tail.2"):
            self.assertLess(mend.angle(self.trunk[:3, :3].T @ bones[name].rest[:3, :3]), 1.0, name)
        last = self.trunk[:3, :3].T @ bones["tail.6"].rest[:3, :3]
        # The way the skin's own height leans is up in the walk.
        way = np.array([np.sin(np.radians(20.0)), np.cos(np.radians(20.0)), 0.0])
        np.testing.assert_allclose(last @ way, [0.0, 1.0, 0.0], atol=0.03)
        # It is rolled about its own bones, and not about the scan's middle.
        near = tail.broken(self.points, self.faces)[0][-1][1]
        np.testing.assert_allclose(bones["tail.6"].rest @ [*near, 1.0], self.trunk @ [*near, 1.0], atol=1e-9)

    def test_the_tails_own_skin(self) -> None:
        parts = [made_coat.box((-9.0, -20.0, -400.0), (9.0, 0.0, -270.0)), made_coat.box((20.0, -90.0, -330.0), (30.0, -40.0, -265.0)), made_coat.box((-9.0, -20.0, -260.0), (9.0, 0.0, -100.0))]
        points, faces = tool.free(*made_coat.tool.together(parts))
        self.assertAlmostEqual(coat.volume(points, faces), 18.0 * 20.0 * 130.0)
        self.assertEqual(points[:, 2].min(), -400.0)
        # What goes on ahead under the same skin is left out.
        z = np.linspace(-100.0, -400.0, 61)
        points, _ = tool.free(*made_coat.tube(np.zeros((61, 2)), np.full(61, 5.0), np.full(61, 5.0), np.zeros(61), z))
        self.assertEqual((points[:, 2].max(), points[:, 2].min()), (-265.0, -400.0))

    def test_the_base_takes_another_way_to_lay_the_tail(self) -> None:
        # Told a way, the study before asks it, with the tail in the scan's millimetres and the trunk as it stands in the walk.
        class Asked(Exception):
            pass

        def laying(points: Any, faces: Any, hide: Any, trunk: Any) -> Any:
            np.testing.assert_allclose(points, self.points)
            np.testing.assert_array_equal(faces, self.faces)
            self.assertEqual((hide, trunk.shape), ("the skin", (4, 4)))
            raise Asked

        blade, body = made_coat.box((-9.0, 5.0, -2.0), (-7.0, 6.0, 2.0)), made_coat.box((-5.0, -5.0, -40.0), (5.0, 5.0, 40.0))
        meshes: dict[str, Any] = {name: SimpleNamespace(points=points, faces=[tuple(one) for one in faces]) for name, (points, faces) in {"Torso": made_coat.tool.together([body, blade]), "WholeTail": ((self.points - tool.walk.TAIL_TO) / tool.walk.TAIL, self.faces), "Neck": body, "Skull-left": body, "Skull-right": body}.items()}
        limb: Any = SimpleNamespace(shoulder=np.zeros(3), axis=np.array([1.0, 0.0, 0.0]))
        with patch.object(tool.arms, "PIECES", (0, 99)), patch.object(tool.arms, "GIRDLE", (-3.0, 3.0)), patch.object(tool.walk, "across", lambda _: 1.0), self.assertRaises(Asked):
            tool.hang.bones_of(meshes, limb, limb, "the skin", laying)  # type: ignore[arg-type]

    def test_the_skin_on_other_bones_takes_it_too(self) -> None:
        asked = []

        def bones_of(*given: Any) -> Any:
            asked.append(given[-1])
            raise KeyError

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joined.npz"
            np.savez(path, points=np.zeros((4, 3)), faces=np.zeros((1, 4), dtype=np.int64), sha256=np.array(tool.arms.SCAN["sha256"]))
            with patch.object(tool.walk, "opened", lambda _: {}), patch.object(tool.arms, "fitted", lambda _: (None, None)), patch.object(tool.walk, "hind_leg", lambda _: None), patch.object(tool.hang, "bones_of", bones_of):
                for given in ((), (len,)):
                    with self.assertRaises(KeyError):
                        tool.cutter.laid_on(path, path, path, *given)  # type: ignore[arg-type]
        self.assertEqual(asked, [tool.hang.laid_in, len])


class Told(unittest.TestCase):
    """The whole of it on the made-up tail, with the parts that need the real animals put in by hand."""

    def told(self, folder: Path, *more: str, thick: float = 25.0) -> tuple[str, dict[str, Any], Any]:
        z = np.linspace(2.0, -210.0, 80)
        hide, faces = made_coat.tube(np.zeros((80, 2)), np.full(80, thick), np.full(80, thick + 4.0), np.zeros(80), z)
        # The skin is kept in fours, and here each three is told with one corner twice.
        fours = np.column_stack([faces, faces[:, 2]])
        np.savez(folder / "joined.npz", points=hide, faces=fours, sha256=np.array(tool.arms.SCAN["sha256"] if "--other-skin" not in more else "0"))
        np.savez(folder / "walk.npz", stride=np.array(1.0))
        with zipfile.ZipFile(folder / "scan.zip", "w") as archive:
            text = "".join(f"v {x} {y} {z_}\n" for x, y, z_ in MADE.points) + "".join(f"g {name}:x\n" + "".join(f"f {n + 1} {n + 1} {n + 1}\n" for n in some) for name, some in MADE.whose.items())
            archive.writestr(f"{tool.arms.BONES}WholeTail.obj", text)
            archive.writestr("A/Bones/Skull.obj", "".join(f"v {x} {y} {z_}\n" for x, y, z_ in MADE.trunk) + "f 1 2 3\n")
            archive.writestr("A/BodyVolumes/Neck.obj", "".join(f"v {x} {y + 0.01 * (n % 2)} {z_}\n" for n, (x, y, z_) in enumerate(MADE.trunk)) + "f 1 2 3\n")
        meshes = {
            tool.TRUNK: SimpleNamespace(points=MADE.trunk, faces=[(0, 1, 2)]),
            "WholeTail": SimpleNamespace(points=(MADE.points - tool.walk.TAIL_TO) / tool.walk.TAIL, faces=[(int(some[0]), int(some[1]), int(some[2])) for some in MADE.whose.values()]),
        }
        lay = np.concatenate(MADE.lay)
        joint = SimpleNamespace(shoulder=0, elbow=1, wrist=2)
        strung = SimpleNamespace(points=hide, names=["trunk"], shares=np.ones((len(hide), 1)), moves=np.eye(4)[None, None])
        cuts = np.column_stack([np.linspace(-60.0, -200.0, 8), np.linspace(0.6, 0.3, 8), np.zeros(8)])
        put = [
            patch.object(tool, "VOXEL", tuple(VOXEL)), patch.object(tool.walk, "opened", lambda _: meshes), patch.object(tool, "caiman_tail", lambda _: ({"a": 0.2, "b": 0.4}, cuts, {"Tail1": {"off": 0.001}})),
            patch.object(tool, "as_was", lambda points, *_: lay + [0.0, -5.0, 0.0]), patch.object(tool, "walked", lambda *_: (strung, {"still": 0.0})), patch.object(tool, "on_the_caiman", lambda *_: {"tail": {"room": 1.0}}),
            patch.object(tool.arms, "fitted", lambda _: (joint, None)), patch.object(tool.walk, "hind_leg", lambda _: joint), patch.object(tool.hang, "bones_of", lambda *_: ({}, {})), patch.object(tool.hang, "as_walked", lambda *_: None),
            patch.object(tool.hang, "tail_line", lambda *_: (None, None, {"high": 0.31})), patch.object(tool.hang, "jointed", lambda *_: (np.zeros((1, 3)),) * 3), patch.object(tool.hang, "skeleton", lambda *_: (np.zeros((3, 3)),) * 3), patch.object(tool, "free", lambda *_: (hide, faces)),
        ]  # fmt: skip
        said = io.StringIO()
        with contextlib.ExitStack() as stack:
            for one in put:
                stack.enter_context(one)
            stack.enter_context(contextlib.redirect_stdout(said))
            tool.main(["--scan", str(folder / "scan.zip"), "--other", "x.zip", "--joined", str(folder / "joined.npz"), "--walk", str(folder / "walk.npz"), "--out", str(folder / "out" / "tail.json"), "--film", str(folder / "film" / "tail.npz"), "--walked", str(folder / "film" / "coat.npz"), *(one for one in more if one != "--other-skin")])
        with np.load(folder / "film" / "tail.npz") as kept:
            return said.getvalue(), json.loads((folder / "out" / "tail.json").read_text()), {name: kept[name] for name in kept.files}

    def test_what_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            line, table, kept = self.told(folder)
            self.assertIn("where Bones V39 had them 5.0 to 5.0 mm off", line)
            self.assertEqual(list(table["lengths"]), list(NAMES))
            before = np.eye(3)
            for one, turn, points in zip(table["lengths"].values(), MADE.turns, MADE.lay, strict=True):
                self.assertEqual(one["corners"], len(points))
                self.assertAlmostEqual(one["turned"], mend.angle(turn), delta=0.01)
                self.assertAlmostEqual(one["bent"], mend.angle(before.T @ turn), delta=0.01)
                self.assertAlmostEqual(one["was"]["off"], 5.0, delta=0.01)
                self.assertLess(one["was"]["turned"], 0.02)
                before = turn
            # The front of the first length is where it is told to begin, against where it was published.
            front = tool.front_of(MADE.given[0])
            np.testing.assert_allclose(table["file"]["moved"], MADE.turns[0] @ front + MADE.moves[0] - front, atol=0.01)
            self.assertAlmostEqual(table["file"]["far"], float(np.linalg.norm(table["file"]["moved"])), delta=0.01)
            self.assertEqual(table["stood"]["alligator"]["files"], 2)
            least, most = table["stood"]["alligator"]["on"]
            self.assertGreater(most, 0.3)
            self.assertAlmostEqual(least, 0.5 * most, delta=0.05)
            self.assertEqual(table["stood"]["caiman"], {"files": 2, "on": [0.2, 0.4]})
            self.assertLess(table["stood"]["straight"], 0.02)
            self.assertEqual((table["high"]["supposed"], table["high"]["caiman"]["high"]), (0.31, [0.5357, 0.3643]))
            self.assertEqual(table["out"]["back"], 0.0)
            self.assertAlmostEqual(table["high"]["back"]["high"][0] - table["high"]["was"]["high"][0], 5.0 / (2.0 * 29.0), delta=0.01)
            np.testing.assert_allclose(kept["back"], np.concatenate(MADE.lay), atol=0.003)
            self.assertEqual(kept["length"].tolist(), np.repeat(range(3), [len(one) for one in MADE.lay]).tolist())
            self.assertEqual(kept["fronts"].shape, (3, 3))
            self.assertTrue((kept["trunk.points"][:, 2] < tool.HIND).all())
            # It is found again, and a table that is not so is refused.
            line, _, _ = self.told(folder, "--verify")
            self.assertIn("agrees with", line)
            path = folder / "out" / "tail.json"
            table["file"]["far"] += 0.5
            path.write_text(json.dumps(table))
            with stops(self, "the saved table is not what was found: .*file"):
                self.told(folder, "--verify")

    def test_bones_outside_the_skin(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            _, table, _ = self.told(Path(name), thick=8.0)
            self.assertGreater(table["out"]["back"], 0.3)
            self.assertGreater(table["out"]["was"], table["out"]["back"])

    def test_the_skin_of_another_scan_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name, stops(self, "the skin was made of another scan"):
            self.told(Path(name), "--other-skin")


if __name__ == "__main__":
    unittest.main()
