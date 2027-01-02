"""An alligator's flesh laid over a made-up Triceratops of boxes, with no scan and no published outline."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import triceratops as tool
import triceratops_flesh as flesh
from bodyvolume import estimate, source
from bones import outlined, soft, tailor


def box(low: Any, high: Any) -> Any:
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def walls(low: Any, high: Any, by: float = 0.0, apart: float = 1.0) -> Any:
    """Places all over a box's sides, so much further out."""
    points, faces = outlined.grown(box(np.array(low) - by, np.array(high) + by), 0.0)
    return flesh.sown(points, faces, apart)


# The made-up animal, as its outlines stand: ahead, up, and to the right.
BODY = {
    "Torso": ((-90.0, -130.0, -60.0), (185.0, 45.0, 60.0)), "Neck2": ((185.0, -60.0, -34.0), (225.0, -10.0, 34.0)), "Neck1": ((225.0, -60.0, -27.0), (290.0, -25.0, 27.0)), "Head": ((290.0, -120.0, -45.0), (415.0, -15.0, 45.0)),
    "Tail1": ((-145.0, -25.0, -14.0), (-90.0, 18.0, 14.0)), "Tail2": ((-195.0, -25.0, -5.0), (-145.0, 0.0, 5.0)), "Tail3": ((-230.0, -20.0, -3.0), (-195.0, -4.0, 3.0)), "Tail4": ((-280.0, -17.0, -2.0), (-230.0, -9.0, 2.0)),
    "UpperArm": ((140.0, -165.0, 25.0), (172.0, -94.0, 62.0)), "Forearm": ((128.0, -215.0, 37.0), (158.0, -160.0, 59.0)), "Wrist": ((128.0, -240.0, 34.0), (160.0, -216.0, 59.0)),
    "Thigh": ((-13.0, -106.0, 35.0), (15.0, 8.0, 83.0)), "Shank": ((-13.0, -183.0, 42.0), (15.0, -107.0, 80.0)), "MT": ((-9.0, -210.0, 38.0), (9.0, -183.0, 74.0)),
}  # fmt: skip
FINGERS = [((155.0, -253.0, 33.0), (161.0, -235.0, 42.0)), ((149.0, -257.0, 43.0), (156.0, -240.0, 52.0)), ((139.0, -259.0, 52.0), (149.0, -239.0, 58.0)), ((131.0, -246.0, 49.0), (139.0, -235.0, 54.0)), ((126.0, -240.0, 42.0), (133.0, -233.0, 48.0))]
TOES = [((-7.0, -215.0, 32.0), (1.0, -193.0, 42.0)), ((0.0, -229.0, 34.0), (8.0, -204.0, 49.0)), ((-2.0, -236.0, 50.0), (7.0, -210.0, 61.0)), ((-4.0, -231.0, 63.0), (4.0, -207.0, 72.0))]
JOINTS = {"hip": [1.0, 8.0, 60.0], "knee": [1.0, -107.0, 60.0], "ankle": [1.0, -183.0, 56.0], "toe_base": [2.0, -210.0, 55.0], "shoulder": [157.0, -94.0, 43.0], "elbow": [144.0, -160.0, 48.0], "wrist": [146.0, -215.0, 47.0], "finger_tip": [146.0, -259.0, 47.0]}
FACTOR = {name: [1.5, 3.0, 4.0] for name in estimate.REGIONS} | {"Torso": [1.1, 1.4, 1.5]}


def fossil() -> tool.Fossil:
    parts = {name: box(*ends) for name, ends in BODY.items()}
    hulls = {"Tail": sum(float(np.prod(np.ptp(parts[f"Tail{n}"], axis=0))) for n in range(1, 5)) / 1000.0}
    return tool.Fossil(parts, [box(*one) for one in FINGERS], [box(*one) for one in TOES], [parts["Head"]], {name: np.array(at) for name, at in JOINTS.items()}, dict.fromkeys(estimate.REGIONS, 100.0) | hulls)


def alligator(by: float = 2.0) -> dict[str, tuple[Any, Any]]:
    """A box for the bones of every part, and its skin so far outside it."""
    sizes: dict[str, tuple[Any, Any]] = {part: ((-20.0, -4.0, -5.0), (20.0, 4.0, 5.0)) if part not in tool.LIMBS else ((-3.0, -25.0, -4.0), (3.0, 0.0, 4.0)) for part in tool.PARTS}
    return {part: (box(*ends), walls(*ends, by)) for part, ends in sizes.items()}


def head() -> tool.Head:
    skull, jaw = walls((290.0, -80.0, -45.0), (415.0, -15.0, 45.0)), walls((300.0, -120.0, -30.0), (400.0, -85.0, 30.0))
    return tool.Head(skull, jaw, np.ones((3, 3, 3), dtype=np.float32), np.zeros(3), [1.0, 2.0, 1.0], (skull[:3], np.array([[0, 1, 2]])))


def sides(faces: Any) -> Any:
    """How often every edge of a surface is walked each way round."""
    ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(ends, axis=0, return_counts=True)


class Told(unittest.TestCase):
    """How flesh is told, evened and laid."""

    def setUp(self) -> None:
        self.ends = ((-20.0, -4.0, -5.0), (20.0, 4.0, 5.0))
        self.room = outlined.roomed(box(*self.ends), *tool.AHEAD)

    def test_an_even_skin_is_told_as_even(self) -> None:
        # Places right at a cut end are on its wall, so the ends are looked at apart.
        one = flesh.told(self.room, walls(self.ends[0], self.ends[1], 2.0))
        thick = one.over[4:-4] * self.room.wide
        self.assertGreater(thick.min(), 1.6)
        self.assertLess(thick.max(), 3.2)
        self.assertTrue(one.known[4:-4].all())
        self.assertAlmostEqual(flesh.holds(self.room) / 3200.0, 1.0, delta=0.03)

    def test_walls_inside_the_skin_are_passed_over(self) -> None:
        skin = np.concatenate([walls(self.ends[0], self.ends[1], 2.0, 0.25), walls(self.ends[0], self.ends[1], 0.5, 2.0)])
        self.assertGreater(flesh.told(self.room, skin).over[4:-4].min() * self.room.wide, 1.5)

    def test_skin_on_one_side_only_is_told_on_that_side(self) -> None:
        skin = walls(self.ends[0], self.ends[1], 1.0)
        skin[skin[:, 1] > 4.5, 1] += 6.0
        over = flesh.told(self.room, skin).over[16] * self.room.wide
        # The first way round is up, and a quarter further on to the right.
        self.assertGreater(over[[0, -1]].mean(), 5.0)
        self.assertLess(over[17:19].mean(), 2.0)

    def test_a_hole_takes_what_is_beside_it(self) -> None:
        known = np.ones((flesh.ALONG, flesh.ROUND), dtype=bool)
        known[10:22, 5:30] = False
        out = flesh.evened(np.where(known, 3.0, -50.0), known)
        np.testing.assert_allclose(out, 3.0, atol=1e-6)
        with self.assertRaises(ValueError):
            flesh.evened(np.zeros_like(known, dtype=float), np.zeros_like(known))

    def test_evening_goes_round_but_not_over_the_ends(self) -> None:
        values = np.zeros((flesh.ALONG, flesh.ROUND))
        values[16, 0], values[0, 18] = 1.0, 1.0
        out = flesh.evened(values, np.ones_like(values, dtype=bool))
        self.assertAlmostEqual(out[16, 1], out[16, -1], places=9)
        self.assertGreater(out[16, -1], 0.0)
        self.assertEqual(out[-1, 18], 0.0)

    def test_it_holds_what_is_asked(self) -> None:
        one = flesh.told(self.room, walls(self.ends[0], self.ends[1], 2.0))
        bare = flesh.holds(self.room)
        for times in (1.3, 3.0):
            put, thick = flesh.filled(self.room, one, times)
            self.assertAlmostEqual(flesh.holds(self.room, put) / bare, times, places=5)
            self.assertGreater(thick, 0.0)
        put, _ = flesh.filled(self.room, flesh.Flesh(np.where(np.arange(flesh.ROUND) < 18, 1.0, 0.0) * np.ones((flesh.ALONG, 1)), one.known), 2.0, 0.5)
        self.assertAlmostEqual(put.over.min() * self.room.wide, 0.5, places=9)
        with self.assertRaises(ValueError):
            flesh.filled(self.room, one, 0.5)

    def test_flesh_is_made_the_same_on_both_sides(self) -> None:
        skin = walls(self.ends[0], self.ends[1], 1.0)
        skin[skin[:, 2] > 5.5, 2] += 4.0
        skin[skin[:, 1] > 4.5, 1] += 2.0
        one = flesh.told(self.room, skin)
        points, _ = flesh.tube(self.room, flesh.mirrored(one))
        self.assertGreater(float(np.ptp(one.over[16, [8, 27]])) * self.room.wide, 2.0)
        self.assertAlmostEqual(float(points[:, 2].max()), -float(points[:, 2].min()), places=6)
        # What is above and below is left as it was.
        self.assertGreater(float(points[:, 1].max() + points[:, 1].min()), 1.0)

    def test_the_skin_is_never_inside_the_outline(self) -> None:
        bare = flesh.reaches(self.room, flesh.even_(0.0))
        np.testing.assert_array_equal(flesh.reaches(self.room, flesh.even_(-1.0)), bare)
        self.assertAlmostEqual(float((flesh.reaches(self.room, flesh.even_(0.5)) - bare).min()), 0.5 * self.room.wide, places=9)

    def test_a_tube_is_closed_and_faces_outwards(self) -> None:
        whole, _ = flesh.tube(self.room, flesh.even_(0.3))
        for blunt in ((0.0, 0.0), (0.3, 0.0), (0.0, 0.6)):
            points, faces = flesh.tube(self.room, flesh.even_(0.3), blunt)
            walked, often = sides(faces)
            self.assertEqual(int(often.max()), 1)
            self.assertEqual({tuple(one) for one in walked}, {(b, a) for a, b in walked})
            self.assertGreater(soft.held(points, faces)[0], 0.0)
            ahead = np.abs(points[points[:, 0] > 19.5][:, 1]).max() < np.abs(whole[whole[:, 0] > 19.5][:, 1]).max() - 1.0
            behind = np.abs(points[points[:, 0] < -19.5][:, 1]).max() < np.abs(whole[whole[:, 0] < -19.5][:, 1]).max() - 1.0
            self.assertEqual((behind, ahead), (blunt[0] > 0.0, blunt[1] > 0.0))
        points, faces = flesh.tube(self.room, flesh.even_(0.3))
        for given in (faces, faces[:, ::-1]):
            np.testing.assert_array_equal(flesh.facing(points, given), faces)
        self.assertAlmostEqual(soft.held(points, faces)[0] / flesh.holds(self.room, flesh.even_(0.3)), 1.0, delta=0.02)


class Turned(unittest.TestCase):
    """How a limb's bones are turned."""

    def test_a_bone_is_stood_up_by_the_next(self) -> None:
        bone, next_ = np.array([0.0, -2.0, 0.0]), np.array([1.0, -1.0, 0.0])
        np.testing.assert_allclose(flesh.upright(bone, next_, 1.0, True), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(flesh.upright(bone, next_, -1.0, True), np.diag([-1.0, 1.0, -1.0]), atol=1e-12)
        np.testing.assert_allclose(flesh.upright(bone, next_, 1.0, False), np.diag([1.0, 1.0, -1.0]), atol=1e-12)

    def test_the_long_way_is_on_the_side_asked(self) -> None:
        points = box((-1.0, -10.0, -2.0), (1.0, 10.0, 2.0))
        for side in (1.0, -1.0):
            np.testing.assert_allclose(flesh.longways(points, np.array([0.0, 30.0 * side, 1.0])), [0.0, side, 0.0], atol=1e-9)

    def test_the_shortest_turn(self) -> None:
        for onto in ([1.0, 0.0, 0.0], [0.3, -2.0, 0.4], [0.0, -5.0, 0.0], [0.6, 2.0, -0.3]):
            turn = flesh.swung(np.array(onto))
            np.testing.assert_allclose(turn @ flesh.DOWN, np.array(onto) / np.linalg.norm(onto), atol=1e-9)
            self.assertAlmostEqual(float(np.linalg.det(turn)), 1.0, places=9)
        with self.assertRaises(ValueError):
            flesh.swung(np.array([0.0, 1.0, 0.0]))

    def test_an_arm_is_folded_as_asked(self) -> None:
        upper, lower = flesh.folded(tool.LOW, tool.OUTWARDS, tool.ELBOW)
        for way in (upper, lower):
            self.assertAlmostEqual(float(np.linalg.norm(way)), 1.0, places=9)
        self.assertAlmostEqual(float(np.degrees(np.arcsin(-upper[1]))), tool.LOW, places=6)
        self.assertAlmostEqual(float(np.degrees(np.arctan2(upper[2], -upper[0]))), tool.OUTWARDS, places=6)
        self.assertAlmostEqual(float(np.degrees(np.arccos(-upper @ lower))), tool.ELBOW, places=6)
        self.assertEqual(lower[2], 0.0)
        self.assertLess(lower[1], 0.0)
        with self.assertRaises(ValueError):
            flesh.folded(10.0, 85.0, 5.0)

    def test_where_something_is_nought(self) -> None:
        for way in (1.0, -1.0):
            self.assertAlmostEqual(flesh.level(lambda at, way=way: way * (at - 7.5), 0.0, 50.0), 7.5, places=9)
        with self.assertRaises(ValueError):
            flesh.level(lambda at: at + 1.0, 0.0, 50.0)


class Wrapped(unittest.TestCase):
    def test_places_are_no_further_apart_than_asked(self) -> None:
        points, faces = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.2, 0.2, 5.0]]), np.array([[0, 1, 2], [0, 1, 3]])
        out = flesh.sown(points, faces, 0.5)
        for at in ([3.0, 2.0, 0.0], [5.0, 0.0, 0.0], [9.9, 0.0, 0.0]):
            self.assertLess(np.linalg.norm(out - at, axis=1).min(), 0.5)
        for at in points:
            self.assertLess(np.linalg.norm(out - at, axis=1).min(), 1e-9)
        self.assertTrue(((out[:, 2] == 0.0) | (out[:, 1] <= out[:, 2])).all())

    def test_a_shell_is_wrapped_and_its_inside_filled(self) -> None:
        ball = np.random.default_rng(1).normal(size=(20000, 3))
        ball = 15.0 * ball / np.linalg.norm(ball, axis=1, keepdims=True)
        # A hole narrower than the ball that closes it, and one that is wider.
        for wide, closed in ((1.2, True), (11.0, False)):
            some = ball[~((ball[:, 0] > 0.0) & (np.hypot(ball[:, 1], ball[:, 2]) < wide))]
            field, low = flesh.wrapped([some], 1.0, 2.0, 1.0)
            at = tuple(np.rint(np.zeros(3) - low).astype(int))
            self.assertEqual(bool(field[at] < 0.0), closed)
        room = float((field < 0.0).sum())
        field, _ = flesh.wrapped([ball], 1.0, 2.0, 1.0)
        self.assertAlmostEqual(float((field < 0.0).sum()) / (4.0 / 3.0 * np.pi * 16.0**3), 1.0, delta=0.08)
        self.assertLess(room, 0.6 * float((field < 0.0).sum()))


def packed(points: Any, faces: Any, stride: int | None = None, times: int = 1) -> bytes:
    """A small binary glTF with one surface, so many times over."""
    body = points.astype("<f4").tobytes() + faces.astype("<u4").tobytes()
    view: dict[str, Any] = {"buffer": 0, "byteOffset": 0, "byteLength": points.size * 4}
    view |= {"byteStride": stride} if stride else {}
    told = {
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3"}, {"bufferView": 1, "componentType": 5125, "count": faces.size, "type": "SCALAR"}],
        "bufferViews": [view, {"buffer": 0, "byteOffset": points.size * 4, "byteLength": faces.size * 4}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}] * times,
    }  # fmt: skip
    words = json.dumps(told).encode()
    words += b" " * (-len(words) % 4)
    whole = struct.pack("<II", len(words), 0x4E4F534A) + words + struct.pack("<II", len(body), 0x004E4942) + body
    return struct.pack("<4sII", b"glTF", 2, 12 + len(whole)) + whole


class Read(unittest.TestCase):
    """What is read from files, all of them made up."""

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def known(self, which: str, name: str, data: bytes) -> Path:
        """A file this study is told to take for one of its own."""
        path = self.folder / name
        path.write_bytes(data)
        swap = mock.patch.dict(tool.SOURCES, {which: {**tool.SOURCES[which], "sha256": hashlib.sha256(data).hexdigest()}})
        swap.start()
        self.addCleanup(swap.stop)
        return path

    def test_any_other_file_is_refused(self) -> None:
        path = self.folder / "Ornithischians.zip"
        path.write_bytes(b"something else")
        with self.assertRaisesRegex(SystemExit, "is not the file this study read"):
            tool.fossil(path)

    def test_the_scan_is_read(self) -> None:
        points, faces = outlined.grown(box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)), 0.0)
        got, flat = tool.scanned(self.known("skull", "a.glb", packed(points, faces)))
        np.testing.assert_allclose(got, points, atol=1e-6)
        np.testing.assert_array_equal(flat, faces)
        got, flat = tool.scanned(self.known("skull", "d.glb", packed(points, faces, times=2)))
        np.testing.assert_allclose(got, np.concatenate([points, points]), atol=1e-6)
        np.testing.assert_array_equal(flat, np.concatenate([faces, faces + len(points)]))
        with self.assertRaisesRegex(SystemExit, "not packed"):
            tool.scanned(self.known("skull", "b.glb", packed(points, faces, 24)))
        with self.assertRaisesRegex(SystemExit, "not a whole"):
            tool.scanned(self.known("skull", "c.glb", packed(points, faces)[:-4]))

    def test_the_outlines_are_read(self) -> None:
        there, lines, count = fossil(), [], 0
        every = [*BODY.items(), *(("MD", one) for one in FINGERS), *(("PD", one) for one in TOES), (tool.ORNAMENT, ((225.0, -80.0, -75.0), (292.0, 26.0, 75.0)))]
        last = ""
        for name, ends in every:
            points, faces = outlined.grown(box(*ends) / 100.0, 0.0)
            lines += ([] if name == last else [f"o {name}"]) + ["v {} {} {}".format(*one) for one in points] + ["f {} {} {}".format(*(one + 1 + count)) for one in faces]
            last, count = name, count + len(points)
        whole = io.BytesIO()
        with zipfile.ZipFile(whole, "w") as archive:
            archive.writestr(tool.ANIMAL, "\n".join(lines))
        got = tool.fossil(self.known("outlines", "o.zip", whole.getvalue()))
        self.assertEqual(set(got.parts), {*BODY, "MD", "PD"})
        np.testing.assert_allclose(np.ptp(got.parts["Torso"], axis=0), [275.0, 175.0, 120.0], atol=1e-4)
        for mine, wanted in ((got.fingers, there.fingers), (got.toes, there.toes)):
            np.testing.assert_allclose([one.mean(axis=0) for one in mine], [one.mean(axis=0) for one in wanted], atol=1e-4)
        self.assertEqual(len(got.head), 2)
        self.assertGreater(got.joints["shoulder"][0], got.joints["hip"][0] + 100.0)
        self.assertAlmostEqual(got.hulls["Thigh"], 28.0 * 114.0 * 48.0 / 1000.0, places=3)

    def test_the_pieces_of_a_scan(self) -> None:
        big, small = flesh.tube(outlined.roomed(box((0.0, 0.0, 0.0), (4.0, 1.0, 1.0)), *tool.AHEAD), flesh.even_(0.0)), outlined.grown(box((9.0, 0.0, 0.0), (10.0, 1.0, 1.0)), 0.0)
        # The small one is written with every corner of every triangle by itself.
        apart = small[0][small[1]].reshape(-1, 3)
        out = tool.loose(np.concatenate([apart, big[0]]), np.concatenate([np.arange(len(apart)).reshape(-1, 3), big[1] + len(apart)]))
        self.assertEqual([len(points) for points, _ in out], [len(big[0]), 8])
        self.assertAlmostEqual(soft.held(*out[1])[0], 1.0, places=6)

    def test_the_skull_is_laid_on_its_outlines(self) -> None:
        # The outlines have few corners and the scan has many.
        ends = (((290.0, -80.0, -45.0), (415.0, -15.0, 20.0)), ((240.0, -40.0, -60.0), (290.0, 26.0, 70.0)))
        own, dense = (np.concatenate([walls(*one, 0.0, apart) for one in ends]) for apart in (20.0, 1.5))
        turn = tailor.matrix(tool.TURN, tool.SLIDE)[:3, :3] @ flesh.about(np.array([0.3, 0.9, 0.1]) / np.linalg.norm([0.3, 0.9, 0.1]), 3.0)
        scan = 1.02 * dense / 100.0 @ turn.T + tool.SLIDE + 0.02
        by, (middle, most, size) = tool.fitted([own], scan)
        self.assertLess(np.abs(tailor.moved(scan, by) - dense).max(), 1.0)
        self.assertLess(most, 1.0)
        self.assertLessEqual(middle, most)
        self.assertAlmostEqual(size, 1.02, delta=0.005)

    def test_what_the_crocodilians_hold(self) -> None:
        kinds = (("Alligator a", 2.0), ("Crocodylus b", 3.0), ("Osteolaemus c", 7.0))
        some = [mock.Mock(group=source.CROCODILIAN, skin=dict.fromkeys(estimate.REGIONS, 10.0 * times), hull=dict.fromkeys(estimate.REGIONS, 10.0), has=lambda _: True) for _, times in kinds]
        for one, (name, _) in zip(some, kinds, strict=True):
            one.name = name
        bird = mock.Mock(group=source.BIRD)
        with mock.patch.object(source, "members", return_value={source.OTHERS: ""}), mock.patch.object(source, "animals", return_value=[*some, bird]):
            self.assertEqual(tool.factors(Path("x"))["Neck"], [2.0, 3.0, 7.0])
            self.assertEqual(tool.factors(Path("x"), ("Alligator",))["Neck"], [3.0, 5.0, 7.0])


class Dressed(unittest.TestCase):
    """The flesh over the made-up animal and the trial."""

    def test_every_part_holds_the_middle_amount(self) -> None:
        there = fossil()
        put, said = tool.dressed(there, alligator(), FACTOR)
        self.assertEqual(list(put), list(tool.PARTS))
        for part, one in put.items():
            held = flesh.holds(one.room, one.flesh)
            want = 1000.0 * 3.0 * there.hulls["Tail"] if part == "tail" else FACTOR[tool.PARTS[part][2]][1] * flesh.holds(one.room)
            self.assertAlmostEqual(held / want, 1.0, places=4)
            self.assertGreaterEqual(one.flesh.over.min() * one.room.wide, tool.HIDE - 1e-9)
            self.assertEqual(said[part][1:4], FACTOR[tool.PARTS[part][2]])
            self.assertEqual(said[part][4], one.times)
        self.assertLess(float(np.ptp(put["tail"].flesh.over, axis=1).max()), 1e-9)
        self.assertGreater(float(np.ptp(put["neck"].flesh.over, axis=1).max()), 1e-3)

    def test_an_animal_of_the_same_build_is_told_right(self) -> None:
        base = {part: one for part, one in alligator().items() if part != "tail"}
        bones = {part: flesh.holds(tool.worn(part, *one)[0], tool.worn(part, *one)[1]) / flesh.holds(tool.roomed(part, one[0])) for part, one in base.items()}
        factor = {tool.PARTS[part][2]: [1.0, times, 9.0] for part, times in bones.items()}
        out = tool.tried(base, {part: (3.0 * one, 3.0 * skin) for part, (one, skin) in base.items()}, factor)
        for part in tool.TRIED:
            self.assertAlmostEqual(out[part]["holds"], 1.0, delta=0.04)
            self.assertAlmostEqual(out[part]["plain"][0], 1.0, delta=0.04)
            self.assertLess(out[part]["off"][0], 0.1)
        self.assertAlmostEqual(out["all"]["holds"], 1.0, delta=0.03)

    def test_a_neck_fuller_on_one_side_is_handed_on_the_same_on_both_and_a_limb_as_it_was(self) -> None:
        for part, same in (("neck", True), ("trunk", True), ("thigh", False)):
            bones, skin = alligator()[part]
            lopsided = skin.copy()
            across = lopsided[:, 2] - 0.5 * (bones[:, 2].min() + bones[:, 2].max())
            lopsided[across > 0.4 * across.max(), 2] += 4.0
            _, one = tool.worn(part, bones, lopsided)
            self.assertEqual(bool(np.allclose(one.over, one.over[:, ::-1], atol=1e-9)), same, part)

    def test_how_much_a_bend_adds_to_an_outline(self) -> None:
        bar = flesh.sown(*outlined.grown(box((0.0, -2.0, -2.0), (80.0, 2.0, 2.0)), 0.0), 0.5)
        self.assertAlmostEqual(tool.bend(bar), 1.0, delta=0.01)
        bar[:, 2] += 6.0 * np.sin(np.pi * bar[:, 0] / 80.0)
        # The hull of the arch holds what is between it and its chord too: 2/pi of 6 more on 4.
        self.assertAlmostEqual(tool.bend(bar), 1.0 + 12.0 / np.pi / 4.0, delta=0.15)

    def test_too_little_told_is_seen_in_the_trial(self) -> None:
        base = {part: one for part, one in alligator().items() if part != "tail"}
        thicker = alligator(4.0)
        out = tool.tried(base, {part: thicker[part] for part in base}, FACTOR)
        self.assertLess(out["all"]["plain"], 0.8)
        self.assertGreater(out["thigh"]["plain"][1], 0.15)
        # A limb counts twice, as there are two of it.
        true = {part: flesh.holds(tool.roomed(part, thicker[part][0]), flesh.told(tool.roomed(part, thicker[part][0]), thicker[part][1])) * (2.0 if part in tool.LIMBS else 1.0) for part in base}
        self.assertAlmostEqual(out["all"]["holds"], sum(true[part] * out[part]["holds"] for part in base) / sum(true.values()), places=9)


class Stands(unittest.TestCase):
    """How the made-up animal stands, and what it is made of."""

    there: tool.Fossil
    pose: tool.Stood
    made: dict[str, Any]
    bare: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.there = fossil()
        cls.pose = tool.stood(cls.there)
        put, _ = tool.dressed(cls.there, alligator(), FACTOR)
        cls.made, cls.bare = tool.pieces_of(cls.there, put, cls.pose, head())

    def test_its_hands_and_feet_share_the_ground(self) -> None:
        digits = tool.bent(self.there, self.pose.places)
        low = {name: min(float(one[:, 1].min()) for key, one in digits.items() if key.startswith(name)) for name in ("finger", "toe")}
        for one in low.values():
            self.assertAlmostEqual(one - tool.DIGIT, self.pose.ground, places=6)
        self.assertEqual(len(digits), 9)
        self.assertGreater(self.pose.short, 0.0)

    def test_its_bones_hang_together(self) -> None:
        at = self.pose.joints
        for one, other in (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "toe_base")):
            self.assertAlmostEqual(float(np.linalg.norm(at[one] - at[other])), float(np.linalg.norm(np.subtract(JOINTS[one], JOINTS[other]))), places=6)
        for name in ("hip", "shoulder"):
            np.testing.assert_allclose(at[name], JOINTS[name])
        for part, joint in (("forearm", "elbow"), ("hand", "wrist"), ("shank", "knee"), ("foot", "ankle")):
            np.testing.assert_allclose(tailor.moved(np.array([JOINTS[joint]]), self.pose.places[part])[0], at[joint], atol=1e-9)

    def test_its_elbows_and_knees_point_the_right_way(self) -> None:
        at = self.pose.joints
        self.assertLess(at["elbow"][0], at["shoulder"][0])
        self.assertGreater(at["elbow"][2], at["shoulder"][2])
        self.assertGreater(at["knee"][0], at["hip"][0])
        self.assertLess(at["ankle"][0], at["knee"][0])
        self.assertAlmostEqual(self.pose.knee, 180.0 - (1.0 + tool.BACK) * self.pose.thigh, places=9)

    def test_toes_point_ahead_and_spread(self) -> None:
        digits = tool.bent(self.there, self.pose.places)
        tops = [tailor.moved(tool.knuckle(one)[None], self.pose.places["foot"])[0] for one in self.there.toes]
        ways = [digits[f"toe{n}"].mean(axis=0) - top for n, top in enumerate(tops, 1)]
        self.assertTrue(all(way[0] > 0.0 for way in ways))
        sideways = [float(way[2] / way[0]) for way in ways]
        self.assertLess(sideways[0], sideways[-1])

    def test_fingers_and_toes_are_bent_by_as_much_as_was_chosen(self) -> None:
        digits = tool.bent(self.there, self.pose.places)
        for name, before, up in (("finger", self.there.fingers, tool.FINGERS), ("toe", self.there.toes, tool.TOES)):
            for n, one in enumerate(before, 1):
                after = digits[f"{name}{n}"]
                turn = np.linalg.lstsq(one - one.mean(axis=0), after - after.mean(axis=0), rcond=None)[0].T
                self.assertAlmostEqual(float(np.degrees(np.arccos(turn[1, 1]))), up, places=5)

    def test_its_parts_are_closed_and_its_sides_alike(self) -> None:
        for name, (points, faces, kind) in self.made.items():
            self.assertIn(kind, tool.KINDS)
            self.assertGreater(soft.held(points, faces)[0], 0.0, name)
            _, often = sides(faces)
            self.assertEqual(int(often.max()), 1, name)
            if name.startswith("right."):
                other = self.made[name.replace("right.", "left.")]
                np.testing.assert_array_equal(other[0], points * [1.0, 1.0, -1.0])
                self.assertEqual(other[2], kind)
        kinds = {name.split(".")[-1]: kind for name, (_, _, kind) in self.made.items()}
        self.assertEqual({name for name, kind in kinds.items() if kind == "carried"}, set(tool.PARTS))
        self.assertEqual({name for name, kind in kinds.items() if kind == "guessed"}, {*tool.BRIDGES, *(f"{part} pad" for part in tool.PAD), *(f"{part} corner" for part in tool.CORNERS), "nose", "cheek"})
        self.assertNotIn("scan", kinds.values())

    def test_the_pads_reach_the_ground_and_no_further(self) -> None:
        for part in tool.PAD:
            self.assertAlmostEqual(self.made[f"right.{part} pad"][0][:, 1].min(), self.pose.ground, delta=0.02)
        self.assertGreaterEqual(min(points[:, 1].min() for points, _, _ in self.made.values()), self.pose.ground - 1e-6)

    def test_what_is_known_of_it_is_inside_its_flesh(self) -> None:
        for name in ("trunk", "neck", "tail", "tail root", "neck root"):
            across = self.made[name][0][:, 2]
            self.assertAlmostEqual(float(across.max()), -float(across.min()), places=6, msg=name)
        points, _, _ = self.made["trunk"]
        self.assertTrue((self.bare["Torso"].min(axis=0)[1:] > points.min(axis=0)[1:]).all())
        self.assertEqual(set(self.bare), {*BODY, *(f"finger{n}" for n in range(1, 6)), *(f"toe{n}" for n in range(1, 5))} - {"Head"})

    def test_how_its_weight_lies(self) -> None:
        ends = {name: self.bare[name][self.bare[name][:, 1] < self.pose.ground + 14.0] for name in self.bare}
        hind, fore = (np.concatenate([ends[name] for name in names]) for names in (["MT", "toe1", "toe2", "toe3", "toe4"], ["Wrist", "finger1", "finger2", "finger3"]))
        a, b = (0.5 * (one[:, 0].min() + one[:, 0].max()) for one in (hind, fore))
        # Two parts of the same room: one over the feet and one over the hands.
        parts = {"head": (100.0, np.array([b, 0.0, 0.0])), "trunk": (100.0, np.array([a, 0.0, 0.0]))}
        out = tool.balanced(parts, self.pose, self.bare, FACTOR)
        self.assertAlmostEqual(out["even"][1], 0.5, places=9)
        np.testing.assert_allclose(out["feet"], [a, b])
        self.assertAlmostEqual(out["told"][1], 1.0 / 1.85, places=9)
        self.assertAlmostEqual(out["tonnes"], 0.185, places=9)
        self.assertAlmostEqual(out["range"]["least"][0], 100.0 + 100.0 * 1.1 / 1.4, places=9)
        self.assertAlmostEqual(out["range"]["most"][1], 1.0 / (1.0 + 1.5 / 1.4), places=9)


class Measured(unittest.TestCase):
    def test_what_a_piece_is_counted_to(self) -> None:
        wanted = {"right.finger3": "hand", "left.toe1": "foot", "right.hand pad": "hand", "left.thigh corner": "thigh", "skull": "head", "cheek": "head", "tail root": "tail", "right.knee": "shank", "trunk": "trunk", "left.shank": "shank"}
        self.assertEqual({name: tool.counted(name) for name in wanted}, wanted)

    def test_the_parts_are_added_up(self) -> None:
        joined = {"names": np.array(["right.hand", "left.hand", "right.finger1", "trunk", "nose"]), "litres": np.array([2.0, 2.0, 4.0, 10.0, 0.0]), "middles": np.array([[1.0, 0.0, 5.0], [1.0, 0.0, -5.0], [3.0, 0.0, 0.0], [7.0, 1.0, 0.0], [0.0, 0.0, 0.0]])}
        out = tool.parts_of(joined)
        self.assertEqual({name: litres for name, (litres, _) in out.items()}, {"hand": 8.0, "trunk": 10.0, "head": 0.0})
        np.testing.assert_allclose(out["hand"][1], [2.0, 0.0, 0.0])

    def test_a_joined_skin_is_measured(self) -> None:
        points = box((-50.0, 0.0, -10.0), (50.0, 20.0, 10.0))
        faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        of = (points[:, 0] > 0.0).astype(int)
        joined = {"points": points, "faces": faces, "of": of, "names": np.array(["trunk", "skull"]), "moved": np.array([0.5, 2.0]), "let": np.array([0.01, 3.0])}
        kept = {"pieces": np.array(["trunk", "skull"]), "kinds": np.array(["carried", "scan"]), "bones.points": np.array([[0.0, 10.0, 0.0], [0.0, 23.0, 0.0], [1.0, 5.0, 2.0], [20.0, 12.0, 3.0]]), "joints.hip": np.array([0.0, 15.0, 5.0])}
        out = tool.measured(joined, kept)
        skin = out["skin"]
        self.assertAlmostEqual(skin["litres"], 40.0, places=6)
        np.testing.assert_allclose([skin["long"], skin["high"], skin["wide"], skin["hip"]], [100.0, 20.0, 20.0, 15.0])
        self.assertAlmostEqual(skin["kinds"]["carried"] + skin["kinds"]["scan"], 1.0, places=9)
        self.assertAlmostEqual(skin["kinds"]["carried"], 0.5, places=6)
        self.assertEqual(out["out"][0], 25.0)
        self.assertGreaterEqual(out["out"][1], 3.0)

    def test_it_says_what_is_missing(self) -> None:
        with TemporaryDirectory() as folder:
            given = [one for name in ("outlines", "skull", "alligator", "rig", "volumes") for one in (f"--{name}", f"{folder}/{name}")]
            with self.assertRaisesRegex(SystemExit, "--lay"):
                tool.main([*given, "--pieces", f"{folder}/a.npz", "--skin", f"{folder}/b.npz"])
            for name in ("a", "b"):
                np.savez(f"{folder}/{name}.npz", x=np.zeros(1))
            with self.assertRaisesRegex(SystemExit, "--caiman is needed"):
                tool.main([*given, "--pieces", f"{folder}/a.npz", "--skin", f"{folder}/b.npz"])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                tool.main(["--lay"])

    def test_the_parts_are_written_for_the_joining(self) -> None:
        with TemporaryDirectory() as folder:
            given = [one for name in ("outlines", "skull", "alligator", "rig", "volumes") for one in (f"--{name}", f"{folder}/{name}")]
            base = alligator()
            with mock.patch.object(tool, "fossil", return_value=fossil()), mock.patch.object(tool, "headed", return_value=head()), mock.patch.object(tool, "own_parts", return_value={part: one for part, one in base.items() if part != "tail"}), mock.patch.object(tool, "tailed", return_value=base["tail"]), mock.patch.object(tool, "factors", return_value=FACTOR), redirect_stdout(io.StringIO()) as said:
                tool.main([*given, "--pieces", f"{folder}/p.npz", "--lay"])
            with np.load(f"{folder}/p.npz", allow_pickle=False) as kept:
                names = [str(name) for name in kept["pieces"]]
                self.assertEqual((names[-1], str(kept["kinds"][-1])), ("skull", "scan"))
                for name in names[:-1]:
                    self.assertLess(int(kept[f"{name}.faces"].max()), len(kept[f"{name}.points"]))
                for name, kind in zip(names, kept["kinds"], strict=True):
                    if kind == "carried":
                        self.assertEqual(kept[f"{name}.bare"].shape, kept[f"{name}.points"].shape)
                self.assertEqual(len(kept["bones.points"]), len(kept["bones.whose"]))
                self.assertEqual(set(json.loads(str(kept["told"]))), {"flesh", "skull", "pose"})
            self.assertIn(f"{len(names)} parts", said.getvalue())


if __name__ == "__main__":
    unittest.main()
