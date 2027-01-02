"""One bird's skin laid on another's bones, on two made-up birds of which one is the other with every bone stretched, turned and moved by a map that is known."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_coat_join as join
import bones_tinamou as tool
from bodyvolume import source
from bones import breast, coat, cuts, tailor
from bones_tinamou import Base, Fit, Lain, Own
from test_bones_cuts import lump, moved_by
from test_bones_lattice import ON, traced, turned

QUADS = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
FORE = np.diag([-1.0, 1.0, 1.0, 1.0])
# The chicken's legs are seen in another mirror than its wings.
HIND = moved_by(np.diag([-1.0, 1.0, 1.0]), (4.0, 0.0, 0.0))
OVER = np.diag([1.0, -1.0, -1.0])
LEG, WING = ("RFemur", "RTibiotarsus", "RTarsometatarsus"), ("RHumerus", "RForearm", "RHand")


def box(low: Any, high: Any) -> Any:
    """The eight corners of a box whose sides `QUADS` tells, facing outwards."""
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def strip(count: int, first: int = 0) -> Any:
    """Triangles that hold so many corners together."""
    return np.column_stack([np.arange(count - 2), np.arange(1, count - 1), np.arange(2, count)]) + first


def tube(low: float, high: float, wide: float, count: int, seed: int) -> Any:
    some = np.random.default_rng(seed)
    t = some.uniform(0.0, 2.0 * np.pi, count)
    return np.column_stack([wide * np.cos(t), wide * np.sin(t), some.uniform(low, high, count)])


def chicken() -> Base:
    """A bird with its head at the least of the third axis, a box of skin round each bone, and two toes."""
    half = np.concatenate([lump(1, 3500) + [12.0, 0.0, 0.0], lump(2, 3500) - [0.0, 20.0, 0.0]])
    bones: dict[str, Any] = {"trunk": np.concatenate([half, half * [-1.0, 1.0, 1.0]]) - [0.0, 0.0, 50.0]}
    for n, name in enumerate(("neck.1", "neck.2")):
        bones[name] = tube(-75.0 - 30.0 * n, -45.0 - 30.0 * n, 4.0, 2000, 10 + n)
    bones["head"] = lump(3, 3500) * [1.0, 1.0, -0.6] - [0.0, 0.0, 100.0]
    for n, name in enumerate((*WING, *LEG, "RHDIIa")):
        wing = name in WING
        right = tailor.moved(lump(20 + n, 3500), moved_by(turned(20.0 * n, 15.0, 40.0), (30.0 + 4.0 * n, (40.0 if wing else -20.0) - 25.0 * (n % 3), -40.0 if wing else 20.0)))
        bones[f"right.{name}"], bones[f"left.{name}"] = right, tailor.moved(right, FORE if wing else HIND)
    names = list(bones)
    ends = {name: (one[:200].mean(axis=0), one[200:400].mean(axis=0)) for name, one in bones.items()}
    ends |= {name: (np.array([0.0, 0.0, -45.0 - 30.0 * n]), np.array([0.0, 0.0, -75.0 - 30.0 * n])) for n, name in enumerate(("neck.1", "neck.2", "head"))}
    points = np.concatenate([box(bones[name].min(axis=0) - 2.0, bones[name].max(axis=0) + 2.0) for name in names])
    faces = np.concatenate([QUADS + 8 * n for n in range(len(names))])
    above: dict[str, str | None] = {"trunk": None, "neck.1": "trunk", "neck.2": "neck.1", "head": "neck.2"}
    for side in ("right", "left"):
        above |= {f"{side}.{name}": "trunk" if n % 3 == 0 and n < 6 else f"{side}.{(*WING, *LEG)[n - 1]}" for n, name in enumerate((*WING, *LEG, "RHDIIa"))}
    return Base(points, faces, np.repeat(np.eye(len(names)), 8, axis=0), names, bones, ends, {part: 1000.0 * (n + 1) for n, part in enumerate(tool.SKINS)}, {"fore": FORE, "hind": HIND}, above)


# How each bone of the one bird lies on the other: turned over with the trunk, and then each its own way.
SIZES = {"thigh": 0.75, "shank": 0.7, "foot": 0.6, "upper arm": 0.9, "forearm": 0.85, "hand": 0.8}
ROLL = 30.0


def tinamou(base: Base) -> tuple[Lain, dict[str, Any], Any]:
    """The other bird as it lay, the map of every bone that its scan has, and the mirror its trunk is seen in."""
    known: dict[str, Any] = {"trunk": moved_by(OVER @ np.diag([0.7, 0.7, 0.7]), (3.0, 5.0, -900.0))}
    for n, (part, size) in enumerate(SIZES.items()):
        known[part] = moved_by(size * turned(150.0 + 9.0 * n, 12.0 * n, 20.0), (20.0 * n, 10.0, -950.0 + 7.0 * n))
    across = known["trunk"] @ FORE @ np.linalg.inv(known["trunk"])
    first = tailor.moved(np.array([[0.0, 0.0, -45.0]]), known["trunk"])[0]
    # The neck is half as far again as long as the chicken's 60 mm, half as wide, and goes straight on.
    known["head"] = moved_by(0.8 * turned(0.0, 0.0, ROLL) @ OVER, (0.0, 0.0, 0.0))
    known["head"][:3, 3] = first + [0.0, 0.0, 90.0] - known["head"][:3, :3] @ [0.0, 0.0, -105.0]
    bones: dict[str, Any] = {part: (tailor.moved(base.bones[name], known[part]), strip(len(base.bones[name]))) for part, name in {**tool.WHOLE, **{part: own for part, (_, _, own) in tool.LIMBS.items()}}.items()}
    neck = [tube(45.0 * n, 45.0 * (n + 1), 2.0, 3000, 30 + n) + first for n in range(2)]
    # A few corners of the cuts are in both, evenly about the line.
    ring = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    bones["trunk"] = np.concatenate([bones["trunk"][0], first + ring]), bones["trunk"][1]
    bones["head"] = np.concatenate([bones["head"][0], first + ring + [0.0, 0.0, 90.0]]), bones["head"][1]
    neck = [np.concatenate([neck[0], first + ring]), np.concatenate([neck[1], first + ring + [0.0, 0.0, 90.0]])]
    bones["neck"] = np.concatenate(neck), np.concatenate([strip(3004), strip(3004, 3004)])
    straight = moved_by(OVER, (0.0, 0.0, 0.0))
    return Lain(bones, np.repeat([0, 1], 3004), {"neck.1": straight, "neck.2": straight}, {"hull": {}, "cut": {"trunk": [47, 2, 30.0, 10.0]}, "gap": 0.1}), known, across


class Together(unittest.TestCase):
    """What is found with both birds whole."""

    base: Base
    here: Lain
    known: dict[str, Any]
    across: Any
    fit: Fit
    maps: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = chicken()
        cls.here, cls.known, cls.across = tinamou(cls.base)
        cls.fit = tool.fitted(cls.base, cls.here)
        cls.maps = {way: dict(zip(cls.base.names, tool.told(cls.base, cls.fit, way, cls.across), strict=True)) for way in tool.WAYS[:2]}

    def test_every_bone_is_laid_where_it_is_known_to_lie(self) -> None:
        self.assertEqual(sorted(self.fit.parts), sorted(self.known))
        for part, by in self.known.items():
            name = {**tool.WHOLE, **{one: own for one, (_, _, own) in tool.LIMBS.items()}}[part]
            points = self.base.bones[name]
            self.assertLess(np.abs(tailor.moved(points, self.fit.parts[part]) - tailor.moved(points, by)).max(), 0.3, part)
        self.assertAlmostEqual(self.fit.size, 0.7, places=3)

    def test_the_neck(self) -> None:
        self.assertAlmostEqual(self.fit.own.long, 60.0, places=6)
        self.assertAlmostEqual(self.fit.other.long, 90.0, delta=0.3)
        self.assertAlmostEqual(self.fit.across, 0.5, delta=0.01)
        self.assertAlmostEqual(abs(np.degrees(self.fit.roll)), ROLL, delta=1.0)
        for name, far in (("neck.1", 22.5), ("neck.2", 67.5)):
            middle = 0.5 * (self.base.ends[name][0] + self.base.ends[name][1])
            there = tailor.moved(middle[None], self.maps["own"][name])[0]
            np.testing.assert_allclose(there, self.fit.other.at[0] + [0.0, 0.0, far], atol=1.0)
            self.assertAlmostEqual(np.linalg.det(self.maps["own"][name][:3, :3]), 0.5 * 0.5 * 1.5, delta=0.02)
            self.assertAlmostEqual(np.linalg.det(self.maps["size"][name][:3, :3]), self.fit.size**3, delta=1e-6)

    def test_the_roll_is_let_in_evenly(self) -> None:
        plain = dict(zip(self.base.names, tool.told(self.base, self.fit, "own", self.across, rolled=False), strict=True))

        def rolled(name: str) -> float:
            by = tool.turn_of(self.maps["own"][name]) @ tool.turn_of(plain[name]).T
            return float(np.degrees(np.arctan2(by[1, 0], by[0, 0])))

        one, two = rolled("neck.1"), rolled("neck.2")
        self.assertAlmostEqual(one / two, 1.0 / 3.0, delta=0.03)
        self.assertAlmostEqual(abs(two), 0.75 * ROLL, delta=1.5)
        np.testing.assert_allclose(plain["head"], self.maps["own"]["head"])

    def test_what_the_scan_does_not_have_is_seen_in_the_trunks_mirror(self) -> None:
        for own, other, by in ((*(f"{side}.{name}" for side in ("right", "left")), FORE) for name in WING):
            # The chicken's own left bone must land on the mirror of where its right one does.
            there = tailor.moved(tailor.moved(self.base.bones[own], self.maps["own"][own]), self.across)
            np.testing.assert_allclose(tailor.moved(self.base.bones[other], self.maps["own"][other]), there, atol=1e-6)
            del by
        for name in (*LEG, "RHDIIa"):
            there = tailor.moved(tailor.moved(self.base.bones[f"left.{name}"], self.maps["own"][f"left.{name}"]), self.across)
            np.testing.assert_allclose(tailor.moved(self.base.bones[f"right.{name}"], self.maps["own"][f"right.{name}"]), there, atol=1e-6)

    def test_the_toes_go_with_the_foot(self) -> None:
        np.testing.assert_allclose(self.maps["own"]["left.RHDIIa"], self.maps["own"]["left.RTarsometatarsus"])

    def test_one_size_for_all(self) -> None:
        for name, by in self.maps["size"].items():
            np.testing.assert_allclose(np.linalg.svd(by[:3, :3])[1], self.fit.size, atol=1e-6, err_msg=name)
        # It is only the size that is changed: each bone's middle and turn stay.
        for part, (_, _, name) in tool.LIMBS.items():
            middle = self.base.bones[name].mean(axis=0)[None]
            np.testing.assert_allclose(tailor.moved(middle, self.maps["size"][name]), tailor.moved(middle, self.fit.parts[part]), atol=1e-6)
            np.testing.assert_allclose(tool.turn_of(self.maps["size"][name]), tool.turn_of(self.fit.parts[part]), atol=0.03)

    def test_how_the_bones_lie(self) -> None:
        found = tool.lies(self.base, self.here, self.fit)
        for part, size in SIZES.items():
            np.testing.assert_allclose([found[part]["long"], found[part]["wide"]], size, atol=5e-3)
            self.assertLess(max(found[part]["off"]), 0.05)
        np.testing.assert_allclose(found["neck"]["lengths"], [60.0, 90.0], atol=0.3)
        self.assertAlmostEqual(found["neck"]["long"], 1.5, delta=0.01)
        self.assertAlmostEqual(found["neck"]["wide"], 0.5, delta=0.01)
        self.assertAlmostEqual(abs(found["neck"]["roll"]), ROLL, delta=1.0)

    def test_how_long_and_how_wide(self) -> None:
        points = self.base.bones["left.RTibiotarsus"]
        by = tailor.restretched(self.fit.parts["shank"], points.mean(axis=0), np.linalg.eigh(np.cov(points.T))[1][:, -1], 0.9, 0.5)
        found = tool.lies(self.base, self.here, replace(self.fit, parts={**self.fit.parts, "shank": by}))["shank"]
        np.testing.assert_allclose([found["long"], found["wide"]], [0.9, 0.5], atol=1e-9)

    def test_a_bone_laid_on_a_copy_of_itself(self) -> None:
        found = tool.copied(self.base, self.fit)
        self.assertEqual(sorted(found), sorted(self.known))
        for middle, most in found.values():
            self.assertLess(middle, 0.1)
            self.assertLess(most, 0.3)
            self.assertLess(middle, most)

    def test_how_much_it_holds(self) -> None:
        own = Own(np.zeros((1, 3)), QUADS, np.zeros((1, 3)), {}, {part: 500.0 for part in tool.SKINS})
        found = tool.rooms(self.base, own, self.fit, 1.2)
        self.assertEqual(found["neck"][:2], [1.0, 0.5])
        self.assertAlmostEqual(found["neck"][2], 1000.0 * self.fit.size**3 / 500.0)
        self.assertAlmostEqual(found["neck"][3], 1000.0 * self.fit.across**2 * self.fit.other.long / self.fit.own.long / 500.0)
        thigh = self.base.rooms["thigh"]
        self.assertAlmostEqual(found["thigh"][3], thigh * SIZES["thigh"] ** 3 / 500.0, delta=0.01)
        # The tail goes with the trunk, and the limbs are counted twice.
        self.assertAlmostEqual(found["tail"][3] / found["trunk"][3], self.base.rooms["tail"] / self.base.rooms["trunk"])
        self.assertAlmostEqual(found["all"][1], (4 + 2 * 6) * 0.5)
        self.assertAlmostEqual(found["all"][0], sum(one * (2 if part in tool.LIMBS else 1) for part, one in self.base.rooms.items()) / 1000.0)
        self.assertAlmostEqual(found["all"][3], sum(found[part][3] * (2 if part in tool.LIMBS else 1) for part in tool.SKINS) / 16.0)
        # Only the trunk is filled.
        self.assertEqual({part for part in tool.SKINS if found[part][4] != found[part][3]}, {"trunk"})
        self.assertAlmostEqual(found["trunk"][4], 1.2 * found["trunk"][3])
        self.assertAlmostEqual(found["all"][4] - found["all"][3], 0.2 * found["trunk"][3] / 16.0)

    def test_a_fuller_chicken(self) -> None:
        faces, trunk = coat.halved(self.base.faces), self.base.bones["trunk"]
        below = breast.steep(self.base.points, trunk) < 0.0
        for first, last in ((breast.BACK, breast.UNDER), (None, breast.UNDER), (-60.0, -80.0)):
            if first == -60.0:
                with self.assertRaisesRegex(ValueError, "so far"):
                    # No corner of the box is so steeply below.
                    tool.fuller(self.base, 1.5, first, last)
                continue
            full, thick = tool.fuller(self.base, 1.5, first, last)
            self.assertAlmostEqual(coat.volume(full.points, faces) - coat.volume(self.base.points, faces), 0.5 * self.base.rooms["trunk"], delta=2.0)
            self.assertGreater(thick, 1.0)
            far = np.linalg.norm(full.points - self.base.points, axis=1)
            self.assertEqual(float(far[8:].max()), 0.0)
            self.assertGreater(float(far[:8][below[:8]].min()), 0.0)
            # All round, the back gets its share too.
            self.assertEqual(bool(far[:8][~below[:8]].max() > 0.5 * far[:8].max()), first is None)

    def test_on_the_way(self) -> None:
        maps = np.array(list(self.maps["own"].values()))
        np.testing.assert_allclose(tool.between(self.base, maps, 0.0), np.tile(np.eye(4), (len(maps), 1, 1)), atol=1e-9)
        np.testing.assert_allclose(tool.between(self.base, maps, 1.0), maps, atol=1e-6)
        half = tool.between(self.base, maps, 0.5)
        for name, by, last in zip(self.base.names, half, maps, strict=True):
            # Stretched by the same share of the way, as sizes are multiplied.
            self.assertAlmostEqual(np.linalg.det(by[:3, :3]), np.linalg.det(last[:3, :3]) ** 0.5, places=6, msg=name)

    def test_no_joint_comes_apart_on_the_way(self) -> None:
        """A chain whose joints meet at both ends, with each bone turned against the one it hangs on."""
        names = ["trunk", "one", "two"]
        joints = {"trunk": np.array([0.0, 0.0, 0.0]), "one": np.array([0.0, 0.0, -10.0]), "two": np.array([0.0, 6.0, -18.0])}
        maps, turn, place = [], np.eye(3), np.array([1.0, 2.0, 3.0])
        for n, name in enumerate(names):
            if n:
                before = names[n - 1]
                place = place + turn @ (joints[name] - joints[before])
            turn = turned(50.0, 20.0 * n, -30.0) @ turn
            maps.append(moved_by(turn, place - turn @ joints[name]))
        ends = {name: (one, one) for name, one in joints.items()}
        base = replace(self.base, names=names, ends=ends, above={"trunk": None, "one": "trunk", "two": "one"})
        for share in (0.2, 0.5, 0.9):
            by = tool.between(base, np.array(maps), share)
            for n in (1, 2):
                at = joints[names[n]][None]
                np.testing.assert_allclose(tailor.moved(at, by[n]), tailor.moved(at, by[n - 1]), atol=1e-9)
            # No farther from each other than they were.
            self.assertAlmostEqual(float(np.linalg.norm(tailor.moved(joints["two"][None], by[2]) - tailor.moved(joints["one"][None], by[1]))), 10.0)

    def test_the_skin_follows(self) -> None:
        maps = np.array(list(self.maps["own"].values()))
        found = tool.carried(self.base, maps)
        for n, name in enumerate(self.base.names):
            np.testing.assert_allclose(found[8 * n : 8 * n + 8], tailor.moved(self.base.points[8 * n : 8 * n + 8], self.maps["own"][name]))
        shared = replace(self.base, points=self.base.points[:1], shares=np.array([[0.25, 0.75, *np.zeros(len(self.base.names) - 2)]]))
        there = [tailor.moved(self.base.points[:1], maps[n]) for n in (0, 1)]
        np.testing.assert_allclose(tool.carried(shared, maps), 0.25 * there[0] + 0.75 * there[1])

    def test_the_whole_of_it(self) -> None:
        """The other bird's skin made the chicken's own, carried by the known maps, must be found nowhere off it, and the table must hold."""
        maps = np.array(list(self.maps["own"].values()))
        points = tool.carried(self.base, maps)
        whose = np.repeat(np.arange(len(self.base.names)), 8)
        of = {part: np.isin(whose, [n for n, name in enumerate(self.base.names) if name in names]) for part, names in (("neck", ("neck.1", "neck.2")), ("trunk", ("trunk",)), ("thigh", ("left.RFemur",)))}
        own = Own(points, self.base.faces, points, {**dict.fromkeys(tool.SKINS, np.zeros(len(points), dtype=bool)), **of}, {part: 500.0 for part in tool.SKINS})
        own = replace(own, asked={part: which if which.any() else of["trunk"] for part, which in own.asked.items()} | dict.fromkeys(("back", "sides", "front"), of["trunk"]) | {"underside": of["trunk"] & (breast.steep(self.base.points, self.base.bones["trunk"]) < -30.0)})
        # Its trunk holds what its box does.
        base = replace(self.base, rooms={**self.base.rooms, "trunk": float(np.prod(np.ptp(self.base.points[:8], axis=0)))})
        full = {part: [1.0, 1.0, 1.0, 1.0, 1.0, 1, 1, 2] for part in tool.LISTED}
        with tempfile.TemporaryDirectory() as folder:
            out, film, fitted = Path(folder) / "table.json", Path(folder) / "birds.npz", Path(folder) / "fit.npz"
            fitted.touch()
            asked = ["--scan", "a.zip", "--volumes", "b.zip", "--out", str(out), "--film", str(film), "--fitted", str(fitted)]
            patched = {"lain": self.here, "mirror": self.across, "based": base, "owned": own, "fullness": full, "fitted": self.fit, "copied": {"trunk": [0.0, 0.0]}}
            fill = {"chicken": 1.0, "others": 1.5, "quarters": [1.2, 1.8], "tinamou": 1.25, "times": 1.5}

            def ran(more: list[str]) -> str:
                said = io.StringIO()
                with contextlib.ExitStack() as stack:
                    for name, value in patched.items():
                        stack.enter_context(mock.patch.object(tool, name, return_value=value))
                    stack.enter_context(mock.patch.object(tool, "filling", side_effect=lambda _: dict(fill)))
                    fuller = stack.enter_context(mock.patch.object(tool, "fuller", wraps=tool.fuller))
                    stack.enter_context(contextlib.redirect_stdout(said))
                    tool.main([*asked, *more])
                # As is usual, as the tinamou is, all round, and with the filling ending and beginning at the side line.
                self.assertEqual([(one.args[1:], one.kwargs) for one in fuller.call_args_list], [((1.5,), {}), ((1.25,), {}), ((1.5, None), {}), ((1.5,), {"last": 0.0}), ((1.5, 0.0), {})])
                return said.getvalue()

            self.assertIn("is 0.0 mm from the tinamou's own", ran([]))
            table = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(table["ways"]["own"]["all"]["off"], [0.0, 0.0])
            self.assertGreater(table["ways"]["size"]["thigh"]["off"][0], 0.5)
            self.assertEqual((table["asked"], table["drawn"]), (int(np.any(list(of.values()), axis=0).sum()), {"corners": [len(points), len(points)]}))
            self.assertEqual(sorted(table["tried"]), ["all of it from the side line down", "filled all round", "filled as the tinamou is", "none of it above the side line", "the neck as wide as it is long", "the neck's roll left out"])
            self.assertGreater(table["tried"]["the neck as wide as it is long"]["neck"]["off"][0], 0.5)
            self.assertGreater(table["tried"]["the neck's roll left out"]["neck"]["off"][0], 0.0)
            # The trunk's box is filled, and is then outside the one it was told from. Filled half as far it is half as far off.
            full, half = (one["underside"]["side"] for one in (table["ways"]["full"], table["tried"]["filled as the tinamou is"]))
            self.assertGreater(full, 1.0)
            self.assertAlmostEqual(half / full, 0.5, delta=0.15)
            self.assertEqual((table["ways"]["full"]["thigh"], table["ways"]["full"]["neck"]), (table["ways"]["own"]["thigh"], table["ways"]["own"]["neck"]))
            self.assertEqual({name: one for name, one in table["fill"].items() if name != "thick"}, fill)
            self.assertGreater(table["fill"]["thick"], 1.0)
            # Every bone is in its own box of skin but the last few corners of a cut, which were put there by hand.
            self.assertLess(table["out"]["own"], 2.0)
            self.assertEqual(table["out"]["own"], table["out"]["other"])
            with np.load(film) as one:
                self.assertEqual(one["steps"].shape, (tool.STEPS + 1, len(maps), 4, 4))
                np.testing.assert_allclose(one["steps"][-1], maps, atol=1e-4)
                np.testing.assert_allclose(one["own"], points, atol=1e-3)
                np.testing.assert_allclose(tool.carried(replace(self.base, points=self.base.points + one["fill"]), maps), one["full"], atol=1e-3)
                self.assertGreater(float(np.abs(one["fill"]).max()), 1.0)
                # The tinamou's skin is inside the filled one, which is less than nothing, and off it nowhere else.
                self.assertLess(float(one["other.off"][:8].min()), -1.0)
                np.testing.assert_allclose(one["other.off"][8:], 0.0, atol=1e-3)
                hip = 0.5 * (self.base.ends["left.RFemur"][0] + self.base.ends["right.RFemur"][0])
                np.testing.assert_allclose(one["other.hip"], tailor.moved(hip[None], self.fit.parts["trunk"])[0], atol=1e-3)
                self.assertEqual({name.split(".")[2] for name in one.files if name.startswith("slice.hips")}, {"size", "own", "full", "other", "bones"})
            self.assertIn("agrees with", ran(["--verify"]))
            table["ways"]["own"]["trunk"]["off"][0] = 1.0
            out.write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "the saved table is not what was found: .*trunk"):
                ran(["--verify"])


class Bones(unittest.TestCase):
    """The other bird's bones as they are read and put back."""

    def test_the_necks_pieces(self) -> None:
        # Out of order, with a crumb in the last of them.
        pieces = [tube(0.0, 20.0, 3.0, 50, 1) - [0.0, 0.0, 40.0], tube(0.0, 20.0, 3.0, 60, 2), tube(0.0, 4.0, 3.0, 5, 3) - [0.0, 0.0, 72.0], tube(0.0, 20.0, 3.0, 70, 4) - [0.0, 0.0, 80.0]]
        first = np.r_[0, np.cumsum([len(one) for one in pieces])]
        faces = np.concatenate([strip(len(one), at) for one, at in zip(pieces, first, strict=False)])
        found = tool.parted(np.concatenate(pieces), faces, 3, 20)
        # The head's end is at the least, so the piece furthest along the third axis is the first.
        self.assertEqual(found.tolist(), [1] * 50 + [0] * 60 + [2] * 75)
        with self.assertRaisesRegex(ValueError, "in 4 pieces and 0 crumbs, not in 3"):
            tool.parted(np.concatenate(pieces), faces, 3, 2)

    def test_all_are_put_back(self) -> None:
        """A thigh, a foot seen in a mirror and a skull by their hulls, and a trunk and three pieces of neck by their cuts."""
        def cut(z: float, seed: int) -> Any:
            return traced((-9, -9, z - 2), (9, 9, z + 2), 90, seed, 0.0)

        def piece(low: float, high: float, seed: int, *shared: Any) -> Any:
            return np.concatenate([traced((-9, -9, low), (9, 9, high), 1400, seed), *shared])

        ends = [cut(z, 50 + n) for n, z in enumerate((0.0, 60.0, 90.0, 120.0, 150.0))]
        lay = {
            "thigh": piece(-30.0, -2.0, 1, ends[0]), "trunk": piece(2.0, 58.0, 2, ends[0], ends[1]), "neck.1": piece(62.0, 88.0, 3, ends[1], ends[2]), "neck.2": piece(92.0, 118.0, 4, ends[2], ends[3]),
            "neck.3": piece(122.0, 148.0, 5, ends[4]), "head": piece(152.0, 190.0, 6, ends[4]), "foot": piece(-70.0, -50.0, 7),
        }  # fmt: skip
        there = {name: moved_by(turned(40.0 * n, 25.0, -60.0 * n) @ (np.diag([-1.0, 1.0, 1.0]) if name == "foot" else np.eye(3)), (9.0 * n, -4.0, 3.0)) for n, name in enumerate(lay)}
        # The neck was published in one file, its pieces set one after another along the third axis.
        for n in range(3):
            there[f"neck.{n + 1}"] = moved_by(turned(4.0, 6.0 * n, 170.0), (0.0, 0.0, 400.0 + 80.0 * n))
        given = {name: np.round(tailor.moved(one, np.linalg.inv(there[name])), 5) for name, one in lay.items()}
        counts = [len(given[f"neck.{n + 1}"]) for n in range(3)]
        raw = {name: (given[name], strip(len(given[name]))) for name in ("thigh", "trunk", "head", "foot")}
        raw["neck"] = np.concatenate([given[f"neck.{n + 1}"] for n in range(3)]), np.concatenate([strip(count, at) for count, at in zip(counts, np.r_[0, np.cumsum(counts)], strict=False)])
        found = tool.returned(raw, {name: lay[name][ConvexHull(lay[name]).vertices] for name in ("thigh", "foot", "head")}, ON, 3, 100)
        for name in ("thigh", "trunk", "head", "foot"):
            self.assertLess(np.abs(found.bones[name][0] - lay[name]).max(), 0.003, name)
        for n in range(3):
            self.assertLess(np.abs(found.neck(n) - lay[f"neck.{n + 1}"]).max(), 0.003)
        # What came back through a mirror is wound the other way.
        np.testing.assert_array_equal(found.bones["foot"][1], raw["foot"][1][:, ::-1])
        np.testing.assert_array_equal(found.bones["thigh"][1], raw["thigh"][1])
        self.assertEqual(sorted(found.told["hull"]), ["foot", "head", "thigh"])
        self.assertEqual(sorted(found.told["cut"]), ["neck.1", "neck.2", "neck.3", "trunk"])
        self.assertGreater(min(one[0] for one in found.told["cut"].values()), 75)
        # The last piece was put back from the skull and the one before it from the trunk, and the cut between the two was not asked.
        last, before = lay["neck.3"], lay["neck.2"]
        self.assertAlmostEqual(found.told["gap"], min(float(np.linalg.norm(before - one, axis=1).min()) for one in last), places=2)

    def test_the_trunks_mirror(self) -> None:
        half = lump(5) * [1.5, 1.5, 1.5] + [4.0, 0.0, 0.0]
        whole = np.concatenate([half, half * [-1.0, 1.0, 1.0]]) + [2.0, 0.0, 0.0]
        by = moved_by(turned(170.0, 5.0, 8.0), (10.0, 20.0, -900.0))
        found = tool.mirror(Lain({"trunk": (tailor.moved(whole, by), strip(len(whole)))}, np.zeros(0), {"trunk": by}, {}))
        np.testing.assert_allclose(tailor.moved(tailor.moved(whole[: len(half)], by), found), tailor.moved(whole[len(half) :], by), atol=1e-6)

    def test_a_scan_that_is_another(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Tinamou.zip"
            path.write_bytes(b"another")
            with self.assertRaisesRegex(SystemExit, "Tinamou.zip is not the scan this study read"):
                tool.lain(path)

    def test_a_scan_is_read_and_its_places_kept(self) -> None:
        """What an earlier run found is used as it is, and nothing is sought again."""
        names = {**{part: own for part, (own, _, _) in tool.LIMBS.items()}, "trunk": "TorsoTail", "head": "Skull"}
        corners = box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))

        def written(points: Any, faces: Any) -> str:
            return "".join(f"v {x} {y} {z}\n" for x, y, z in points) + "".join("f " + " ".join(str(n + 1) for n in face) + "\n" for face in faces)

        neck = np.concatenate([corners - [0.0, 0.0, 10.0 * n] for n in range(tool.PIECES)])
        with tempfile.TemporaryDirectory() as folder:
            path, fitted = Path(folder) / "Tinamou.zip", Path(folder) / "fit.npz"
            with zipfile.ZipFile(path, "w") as archive:
                for name in names.values():
                    archive.writestr(f"Tinamou/Bones/{name}.obj", written(corners, QUADS))
                archive.writestr("Tinamou/Bones/Neck.obj", written(neck, np.concatenate([QUADS + 8 * n for n in range(tool.PIECES)])))
            places = {name: moved_by(np.eye(3), (float(n), 0.0, 0.0)) for n, name in enumerate((*names, *(f"neck.{n + 1}" for n in range(tool.PIECES))))}
            np.savez(fitted, told=np.array(json.dumps({"hull": {}, "cut": {}, "gap": 9.0})), fore=np.eye(4), **{f"at.{name}": by for name, by in places.items()})
            with mock.patch.dict(tool.SOURCES["other"], sha256=hashlib.sha256(path.read_bytes()).hexdigest()), mock.patch.object(tool, "CRUMB", 4):
                found = tool.lain(path, fitted)
        self.assertEqual(sorted(found.maps), sorted(places))
        for name in names:
            np.testing.assert_allclose(sorted(map(tuple, found.bones[name][0])), sorted(map(tuple, corners + places[name][:3, 3])))
            # Four-cornered faces are cut in two.
            self.assertEqual(found.bones[name][1].shape, (12, 3))
        for n in range(tool.PIECES):
            np.testing.assert_allclose(found.neck(n).min(axis=0), [places[f"neck.{n + 1}"][0, 3], 0.0, -10.0 * n])

    def test_all_the_bones_as_one(self) -> None:
        corner = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        here = Lain({"trunk": (corner, np.array([[0, 1, 2]])), "thigh": (corner + 5.0, np.array([[0, 1, 2]]))}, np.zeros(0), {}, {})
        points, faces = tool.skeleton(here, FORE)
        self.assertEqual(faces.tolist(), [[0, 1, 2], [3, 4, 5], [8, 7, 6]])
        np.testing.assert_allclose(points[6:], (corner + 5.0) * [-1.0, 1.0, 1.0])


class Read(unittest.TestCase):
    """The chicken, the other bird's skin and the authors' table as they are read."""

    def test_helpers(self) -> None:
        self.assertEqual([tool.owner(name) for name in ("right.RHumerus.twist.3", "left.RHand.fold", "neck.3", "right.RFemur")], ["right.RHumerus", "left.RHand", "neck.3", "right.RFemur"])

    def test_the_chicken(self) -> None:
        names = ["trunk", "right.RHumerus", "right.RHumerus.fold", "right.RHumerus.twist.1", "right.RForearm"]
        corners = box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
        pieces = {name for own, _ in tool.SKINS.values() for name in own}
        with tempfile.TemporaryDirectory() as folder:
            walk, other = Path(folder) / "walk.npz", Path(folder) / "pieces.npz"
            with self.assertRaisesRegex(SystemExit, r"walk\.npz is missing\. Make it with tools/bones_wing\.py"):
                tool.based(walk, other)
            np.savez(
                walk, names=np.array(names), points=np.zeros((2, 3)), faces=QUADS, shares=np.array([[0.1, 0.2, 0.3, 0.4, 0.0], [0.0, 0.0, 0.25, 0.25, 0.5]]), heads=np.arange(15.0).reshape(5, 3), tails=-np.arange(15.0).reshape(5, 3),
                parents=np.array([-1, 0, 0, 1, 2]), **{"bones.points": np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]), "bones.whose": np.array([0, 4, 1])},
            )  # fmt: skip
            with self.assertRaisesRegex(SystemExit, r"pieces\.npz is missing\. Make it with tools/bones_mend\.py"):
                tool.based(walk, other)
            triangles = coat.halved(QUADS) if coat.volume(corners, coat.halved(QUADS)) > 0 else coat.halved(QUADS)[:, ::-1]
            np.savez(other, fore=FORE, hind=HIND, **{f"skin.{name}.points": corners for name in pieces}, **{f"skin.{name}.faces": triangles for name in pieces})
            found = tool.based(walk, other)
        self.assertEqual(found.names, ["trunk", "right.RHumerus", "right.RForearm"])
        np.testing.assert_allclose(found.shares, [[0.1, 0.9, 0.0], [0.0, 0.5, 0.5]])
        # A bone that hangs on a helper hangs on the bone it helps.
        self.assertEqual(found.above, {"trunk": None, "right.RHumerus": "trunk", "right.RForearm": "right.RHumerus"})
        np.testing.assert_allclose(found.bones["right.RForearm"], [[2.0, 0.0, 0.0]])
        np.testing.assert_allclose(found.ends["right.RForearm"], [[12.0, 13.0, 14.0], [-12.0, -13.0, -14.0]])
        self.assertAlmostEqual(found.rooms["neck"], 4000.0)
        self.assertAlmostEqual(found.rooms["thigh"], 1000.0)
        np.testing.assert_allclose(found.mirrors["hind"], HIND)

    def test_the_joints_of_the_neck(self) -> None:
        ends = {name: (np.full(3, float(n)), np.zeros(3)) for name, n in (("neck.10", 10), ("neck.2", 2), ("head", 11), ("neck.1", 1), ("trunk", 0))}
        names, joints = tool.necked(Base(np.zeros((0, 3)), QUADS, np.zeros((0, 0)), list(ends), {}, ends, {}, {}, {}))
        self.assertEqual(names, ["neck.1", "neck.2", "neck.10"])
        self.assertEqual(joints[:, 0].tolist(), [1.0, 2.0, 10.0, 11.0])

    def test_which_way_a_place_is_off(self) -> None:
        corners = box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
        faces = coat.halved(QUADS) if coat.volume(corners, coat.halved(QUADS)) > 0 else coat.halved(QUADS)[:, ::-1]
        found = tool.off(np.array([[10.0, 10.0, 13.0], [9.0, 9.0, 9.0]]), corners, faces)
        # More than nothing where the skin goes round it.
        np.testing.assert_allclose(found, [-3.0, np.sqrt(3.0)])
        # Over the middle of a side it is the side that is near, and no corner is.
        middle = corners[faces[0]].mean(axis=0)
        np.testing.assert_allclose(tool.off(1.1 * middle[None], corners, faces), [-0.1 * np.linalg.norm(middle)])

    def test_part_by_part(self) -> None:
        corners = box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
        faces = coat.halved(QUADS) if coat.volume(corners, coat.halved(QUADS)) > 0 else coat.halved(QUADS)[:, ::-1]
        some = np.array([[10.0, 10.0, 11.0], [10.0, 10.0, 12.0], [10.0, 10.0, 13.0], [10.0, 10.0, 20.0]])
        which = np.array([True, True, True, False])
        found = tool.held(Own(corners, QUADS, some, {**dict.fromkeys(tool.SKINS, which), "toes": ~which}, {}), corners, faces)
        self.assertEqual(found["neck"], {"off": [2.0, 2.8], "side": -2.0})
        # All the parts together, and not what is no part.
        self.assertEqual(found["all"], found["neck"])
        self.assertEqual(found["toes"]["side"], -10.0)

    def test_the_other_birds_skin(self) -> None:
        animal = join.ANIMALS["tinamou"]
        names = ["Torso", "Neck3", "left.LFemur", "right.LFemur", "right.RHand", "left.RHand", "left.LHDII"]
        # A row of places a cell apart, each in a part of its own, and four round the trunk, one of them nearer the head.
        points = np.array([[10.0 * n, 0.0, 0.0] for n in range(7)] + [[0.0, -9.0, 0.0], [0.0, 9.0, 0.0], [8.0, 1.0, 0.0], [0.0, 9.0, 6.0]])
        part = np.zeros((70, 20, 1), dtype=int)
        for n in range(7):
            part[max(0, 10 * n - 3) : 10 * n + 4, 8:11] = n
        part[:10] = 0
        corners = box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
        here = Lain({"trunk": (np.array([[-1.0, -1.0, -10.0], [1.0, 1.0, 8.0]]), strip(3))}, np.zeros(0), {}, {})
        with tempfile.TemporaryDirectory() as folder:
            path, scan = Path(folder) / "own.npz", Path(folder) / "scan.zip"
            with self.assertRaisesRegex(SystemExit, "is missing. Make it with tools/bones_coat_join.py --animal tinamou"):
                tool.owned(path, scan, here)
            np.savez(path, points=points, faces=QUADS, low=np.array([0.0, -9.0, 0.0]), cell=1.0, part=part, names=np.array(names))
            with zipfile.ZipFile(scan, "w") as archive:
                for where in animal.files.values():
                    archive.writestr(where, "".join(f"v {x} {y} {z}\n" for x, y, z in corners) + "".join("f " + " ".join(str(n + 1) for n in face) + "\n" for face in QUADS))
            found = tool.owned(path, scan, here)
        at = {tuple(one): n for n, one in enumerate(found.some.tolist())}

        def asked(name: str) -> set[int]:
            return {round(one[0]) for one, n in at.items() if found.asked[name][n] and one[1] == 0.0}

        self.assertEqual((asked("trunk"), asked("neck"), asked("thigh"), asked("hand")), ({0}, {10}, {20}, {40}))
        # The mirrored leg and wing and the toes are of no part.
        every = np.any([found.asked[part] for part in tool.SKINS], axis=0)
        self.assertFalse(any(every[n] for one, n in at.items() if one[0] in (30.0, 50.0, 60.0)))
        # The second axis runs down.
        self.assertEqual([bool(found.asked[name][at[0.0, -9.0, 0.0]]) for name in ("back", "sides", "underside")], [True, False, False])
        self.assertEqual([bool(found.asked[name][at[0.0, 9.0, 0.0]]) for name in ("back", "sides", "underside")], [False, False, True])
        self.assertEqual([bool(found.asked[name][at[8.0, 1.0, 0.0]]) for name in ("back", "sides", "underside")], [False, True, False])
        # The head is at the most of the third axis, and the front is the last third.
        self.assertEqual([bool(found.asked["front"][at[one]]) for one in ((0.0, 9.0, 6.0), (0.0, 9.0, 0.0), (0.0, -9.0, 0.0))], [True, False, False])
        self.assertTrue(found.asked["underside"][at[0.0, 9.0, 6.0]])
        self.assertAlmostEqual(abs(found.rooms["neck"]), 7000.0)
        self.assertAlmostEqual(abs(found.rooms["hand"]), 1000.0)

    def test_how_full_the_authors_birds_are(self) -> None:
        birds = [mock.Mock(skin=dict.fromkeys(tool.LISTED.values(), 2.0 * ratio), hull=dict.fromkeys(tool.LISTED.values(), 2.0), has=lambda region, some=some: some or region != "Thigh") for ratio, some in ((1.5, True), (4.0, True), (1.0, True), (3.0, False))]
        for one, name in zip(birds, (*tool.BIRDS, "Third", "Fourth"), strict=True):
            one.name = name
        with mock.patch.object(source, "members", return_value={source.BIRDS: ""}), mock.patch.object(source, "animals", return_value=birds):
            found, fill = tool.fullness(Path("scripts.zip")), tool.filling(Path("scripts.zip"))
        self.assertEqual(found["neck"], [1.5, 4.0, 1.0, 2.25, 4.0, 2, 4, 4])
        self.assertEqual(found["thigh"], [1.5, 4.0, 1.0, 1.5, 4.0, 2, 3, 3])
        # The tinamou, which is the fullest, has no say in what is usual.
        others = sorted(one.skin["Torso"] / one.hull["Torso"] for one in birds if one.name != tool.BIRDS[1])
        self.assertEqual((fill["chicken"], fill["tinamou"], fill["others"]), (1.5, 4.0, others[1]))
        self.assertEqual(fill["quarters"], [0.5 * (others[0] + others[1]), 0.5 * (others[1] + others[2])])
        self.assertEqual(fill["times"], fill["others"] / 1.5)


class Runs(unittest.TestCase):
    def test_what_is_asked_for_first(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            fitted = Path(folder) / "fit.npz"
            with self.assertRaisesRegex(SystemExit, r"fit\.npz is missing\. Make it with --fit"):
                tool.main(["--scan", "a.zip", "--fitted", str(fitted)])
            fitted.touch()
            with mock.patch.object(tool, "lain"), mock.patch.object(tool, "mirror"), self.assertRaisesRegex(SystemExit, "--volumes is needed"):
                tool.main(["--scan", "a.zip", "--fitted", str(fitted)])

    def test_the_places_are_written_and_held_to_the_table(self) -> None:
        told = {"hull": {"thigh": 0.001}, "cut": {"trunk": [47, 2, 31.8, 13.4]}, "gap": 0.0788}
        here = Lain({}, np.zeros(0), {"trunk": moved_by(np.eye(3), (1.0, 2.0, 3.0))}, told)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tool, "lain", return_value=here) as lain, mock.patch.object(tool, "mirror", return_value=FORE):
            fitted, out = Path(folder) / "fit.npz", Path(folder) / "table.json"
            asked = ["--scan", "a.zip", "--fit", "--fitted", str(fitted), "--out", str(out)]
            with contextlib.redirect_stdout(io.StringIO()) as said:
                tool.main(asked)
            self.assertIn("the trunk shares 47 corners with the thigh, and the neck ends 0.1 mm from the skull's", said.getvalue())
            # Sought anew, and not taken from an earlier run.
            self.assertEqual(lain.call_args.args, (Path("a.zip"), None))
            with np.load(fitted) as one:
                np.testing.assert_allclose(one["at.trunk"], here.maps["trunk"])
                np.testing.assert_allclose([one["fore"], one["hind"]], [FORE, FORE])
                self.assertEqual(json.loads(str(one["told"])), told)
            out.write_text(json.dumps({"put": told}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as said:
                tool.main([*asked, "--verify"])
            self.assertIn("every bone is back where", said.getvalue())
            out.write_text(json.dumps({"put": {**told, "cut": {"trunk": [40, 2, 31.8, 13.4]}}}), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "the saved table is not what was found: .*trunk"):
                tool.main([*asked, "--verify"])


class Joined(unittest.TestCase):
    def test_the_sides_of_its_limbs(self) -> None:
        bird, chicken_, alligator = (join.ANIMALS[name] for name in ("tinamou", "chicken", "alligator"))
        self.assertEqual([bird.side_of(name) for name in ("RHumerus", "LFemur", "LHDII")], [("right", "left"), ("left", "right"), ("left", "right")])
        self.assertEqual({animal.side_of(name) for animal in (chicken_, alligator) for name in animal.limbs}, {("right", "left")})

    def test_every_piece_has_a_place(self) -> None:
        bird = join.ANIMALS["tinamou"]
        self.assertEqual(len(bird.files), 19)
        self.assertEqual(sorted(bird.files), sorted([*bird.middle, *bird.limbs]))
        self.assertEqual({name for pair in bird.joined for name in pair}, set(bird.files))
        self.assertEqual({name for _, names in tool.SKINS.values() for name in names} | set(join.LEFT[3:]), set(bird.files))
        self.assertEqual(tool.SOURCES["other"]["sha256"], bird.sha256)
        self.assertIs(cuts.WORKERS, coat.WORKERS)


if __name__ == "__main__":
    unittest.main()
