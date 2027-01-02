"""The new lower legs of a made-up Triceratops of boxes, with no scan, no rig and no published table."""

from __future__ import annotations

import io
import json
import math
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_triceratops as made
import triceratops as first
import triceratops_flesh as flesh
import triceratops_legs as tool
from bodyvolume import source


def turn(angle: float) -> Any:
    """A turn about the way across, in degrees."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


WIDE = {"knee": [60.0, 90.0, 120.0, 150.0], "elbow": [110.0, 100.0, 80.0, 60.0]}


def rig(by: float = 2.0) -> dict[str, Any]:
    """An animal of two legs, whose upper bones stay still and whose lower bones stand open by so much at each of four moments: the shin folds back from the knee, and the forearm ahead from the elbow. Each bone has its own box of skin, and a third of the lower one's hangs on a twist bone. A spur marks the front of each lower bone."""
    names, heads, tails, moves, points, shares, bones, whose = [], [], [], [], [], [], [], []
    for n, (joint, (upper, lower)) in enumerate(tool.JOINTS.items()):
        at, way = np.array([100.0 * n, 0.0, 10.0]), -1.0 if joint == "knee" else 1.0
        rest_ = way * (180.0 - WIDE[joint][0])
        for part, rest in ((upper, 0.0), (lower, rest_), (f"{lower}.twist", rest_)):
            above = part == upper
            lies = np.eye(3) if above else turn(rest)
            start = at + [0.0, 30.0, 0.0] if above else at
            names.append(f"right.{tool.BONES[part.split('.')[0]]}{'.twist1' if 'twist' in part else ''}")
            heads.append(start)
            tails.append(start + lies @ [0.0, -30.0, 0.0])
            moves.append([np.eye(4) for _ in range(4)])
            if not above:
                for moment, wide in enumerate(WIDE[joint]):
                    spin = turn(way * (180.0 - wide)) @ turn(rest).T
                    moves[-1][moment][:3, :3], moves[-1][moment][:3, 3] = spin, at - spin @ at
            own = np.concatenate([made.box((-3.0, -30.0, -2.0), (3.0, 0.0, 2.0)), [[3.0 if above else 4.5, -15.0, 0.0]]]) @ lies.T + start
            skin = made.walls((-3.0, -30.0, -2.0), (3.0, 0.0, 2.0), by) @ lies.T + start
            if "twist" not in part:
                bones.append(own)
                whose += [len(names) - 1] * len(own)
            skin = skin[2::3] if "twist" in part else skin if above else np.concatenate([skin[0::3], skin[1::3]])
            points.append(skin)
            shares += [len(names) - 1] * len(skin)
    return {"names": np.array(names), "heads": np.array(heads), "tails": np.array(tails), "moves": np.array(moves), "points": np.concatenate(points), "shares": np.eye(len(names))[shares], "bones.points": np.concatenate(bones), "bones.whose": np.array(whose)}


def even(by: float) -> Any:
    return flesh.even_(by)


class Opened(unittest.TestCase):
    """The alligator's lower legs, taken whole at the right moment of its step."""

    def test_how_wide_a_joint_is(self) -> None:
        one = rig()
        for joint, n in (("knee", 0), ("elbow", 3)):
            np.testing.assert_allclose(tool.openness(one["heads"], one["tails"], one["moves"], n, n + 1), WIDE[joint], atol=1e-6)

    def test_the_moment_nearest_to_what_is_wanted(self) -> None:
        parts, wide = tool.opened(rig(), {"knee": 131.0, "elbow": 84.0})
        np.testing.assert_allclose(wide["knee"], [60.0, 120.0, 131.0], atol=1e-6)
        np.testing.assert_allclose(wide["elbow"], [110.0, 80.0, 84.0], atol=1e-6)
        self.assertEqual(sorted(parts), sorted(tool.LOWER))

    def test_the_lower_leg_hangs_straight_with_all_its_skin(self) -> None:
        one = rig()
        parts, _ = tool.opened(one, {"knee": 120.0, "elbow": 80.0})
        for part, (bones, skin) in parts.items():
            with self.subTest(part):
                np.testing.assert_allclose(np.ptp(bones[:-1], axis=0), [6.0, 30.0, 4.0], atol=1e-6)
                # The spur on its front is ahead.
                self.assertAlmostEqual(bones[-1, 0] - bones[:-1, 0].max(), 1.5, places=6)
                # The twist bone's share of the skin is the lower leg's too, and the upper bone's is not.
                np.testing.assert_allclose(np.ptp(skin, axis=0), [10.0, 34.0, 8.0], atol=1e-3)
                self.assertEqual(len(skin), len(made.walls((-3.0, -30.0, -2.0), (3.0, 0.0, 2.0), 2.0)))
                self.assertLess(abs(bones[:, 1].mean() - skin[:, 1].mean()), 1.0)

    def test_the_skin_goes_with_the_bones(self) -> None:
        told = []
        for knee in (60.0, 150.0):
            parts, _ = tool.opened(rig(), {"knee": knee, "elbow": 80.0})
            room, one = first.worn("shank", *parts["shank"])
            told.append(flesh.holds(room, one) / flesh.holds(room))
        self.assertAlmostEqual(told[0] / told[1], 1.0, places=2)


class Shaped(unittest.TestCase):
    """How the calf runs out towards the ankle, and how much there is of it."""

    room: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.room = first.roomed("shank", made.fossil().parts["Shank"])

    def test_the_fossil_is_unsquashed(self) -> None:
        up, more = tool.excess("shank")
        self.assertEqual(len(up), len(tool.FOSSIL["shank"]))
        # A round leg 2 across is half its girth, or pi, across when it is flat.
        self.assertAlmostEqual(more[0], 0.39 * 2.0 / math.pi - 0.19, places=6)
        self.assertTrue((np.diff(more) > 0.0).all())

    def test_flesh_thins_towards_the_ankle_as_the_fossils_does(self) -> None:
        one = tool.tapered(even(0.4), "shank")
        along, up = one.over.mean(axis=1), 1.0 - flesh.places()
        _, more = tool.excess("shank")
        ends = np.interp([0.06, 0.40], up[::-1], along[::-1])
        self.assertLess(abs(ends[1] / ends[0] - more[-1] / more[1]), 0.3)
        # Above where the fossil could be read it stays as thick.
        above = along[up > 0.42]
        self.assertLess(np.ptp(above), 1e-9)
        self.assertAlmostEqual(float(above[0]), float(along.max()), places=9)
        self.assertGreater(along[0], 2.0 * along[-1])

    def test_flesh_lies_round_the_leg_as_it_did(self) -> None:
        round_ = 1.0 + 0.5 * np.cos(flesh.ways())
        own = flesh.Flesh(np.outer(np.linspace(1.0, 3.0, flesh.ALONG), round_), even(0.0).known)
        one = tool.tapered(own, "shank")
        np.testing.assert_allclose(one.over / one.over.mean(axis=1, keepdims=True), np.tile(round_ / round_.mean(), (flesh.ALONG, 1)), atol=1e-9)
        self.assertIs(one.known, own.known)

    def test_how_deep_a_leg_is(self) -> None:
        outline = tool.deep(self.room, None, [0.2, 0.5, 0.8])
        for have in outline:
            self.assertLess(abs(have - 28.0), 1.5)
        over = tool.deep(self.room, even(3.0 / self.room.wide), [0.2, 0.5, 0.8])
        for have, want in zip(over, outline, strict=True):
            self.assertLess(abs(have - want - 6.0), 0.3)

    def test_heights_are_told_from_the_ankle_up(self) -> None:
        over = np.repeat(flesh.places()[:, None], flesh.ROUND, axis=1)
        low, high = tool.deep(self.room, flesh.Flesh(over, even(0.0).known), [0.1, 0.9])
        self.assertGreater(low, high + 0.5 * self.room.wide)

    def test_an_even_leg_is_told_as_even(self) -> None:
        told = tool.steps(self.room, even(0.0))
        self.assertEqual(len(told), 8)
        np.testing.assert_allclose(told, 1.0, atol=1e-9)
        down = tool.steps(self.room, flesh.Flesh(np.repeat(flesh.places()[:, None], flesh.ROUND, axis=1), even(0.0).known))
        self.assertTrue((np.diff(down) > 0.0).all())

    def test_what_the_fossil_asks_for(self) -> None:
        one = tool.tapered(even(0.4), "shank")
        want = tool.asked(self.room, one)
        rows = np.array([row for row in tool.FOSSIL["shank"] if row[0] >= 0.0])
        have = np.mean(tool.deep(self.room, flesh.filled(self.room, one, want, first.HIDE)[0], rows[:, 0]))
        self.assertLess(abs(have - rows[:, 1].mean() * 2.0 / math.pi * self.room.long), 0.1)

    def test_the_rule_for_mammals(self) -> None:
        # A hull of one litre weighs a kilogram, whose logarithm is nought.
        self.assertAlmostEqual(tool.mammal("shank", 1.0), 10.0**0.174, places=9)
        self.assertAlmostEqual(tool.mammal("forearm", 100.0), 10.0 ** (0.244 + 2.0 * 0.91) / 100.0, places=9)
        self.assertLess(tool.mammal("shank", 50.0), tool.mammal("shank", 5.0))

    def test_what_the_birds_hold(self) -> None:
        some = [mock.Mock(skin={"Shank": times}, hull={"Shank": 1.0}, has=lambda _: True) for times in (3.0, 1.0, 2.0, 1.5, 4.0)]
        without = mock.Mock(has=lambda _: False)
        with mock.patch.object(source, "table") as table:
            table.return_value.group.side_effect = lambda which: [*some, without] if which == source.BIRD else []
            self.assertEqual(tool.birds(Path("none")), [1.0, 1.5, 2.0, 3.0, 4.0, 5.0])

    def test_what_is_taken_for_each_leg(self) -> None:
        rooms = {part: first.roomed(part, made.fossil().parts[first.PARTS[part][0][0]]) for part in tool.LOWER}
        with mock.patch.object(first, "factors", return_value=dict(made.FACTOR)), mock.patch.object(tool, "birds", return_value=[1.0, 1.5, 1.7, 2.0, 3.0, 9.0]):
            factor, others = tool.amounts(Path("none"), rooms)
        litres = flesh.holds(rooms["forearm"]) / 1000.0
        self.assertEqual(factor["Shank"], [others["shank"]["hide"], 1.7, 3.0])
        self.assertEqual(factor["Forearm"], [others["forearm"]["hide"], tool.mammal("forearm", litres), 3.0])
        self.assertNotIn("birds", others["forearm"])
        for name in made.FACTOR:
            if name not in ("Shank", "Forearm"):
                self.assertEqual(factor[name], made.FACTOR[name])
        for part in tool.LOWER:
            self.assertGreater(others[part]["hide"], 1.0)
            self.assertLess(others[part]["hide"], 1.5)


class Beside(unittest.TestCase):
    """The two versions side by side, and V1 as it was."""

    def test_only_what_is_shaped_is_laid_otherwise(self) -> None:
        there, base = made.fossil(), made.alligator()
        plain, same = first.dressed(there, base, made.FACTOR), first.dressed(there, base, made.FACTOR, {})
        new = first.dressed(there, base, made.FACTOR, tool.SHAPED)
        for part, one in plain[0].items():
            np.testing.assert_array_equal(one.flesh.over, same[0][part].flesh.over)
            off = float(np.abs(one.flesh.over - new[0][part].flesh.over).max())
            self.assertGreater(off, 0.01) if part == "shank" else self.assertEqual(off, 0.0)
        # It holds as much as before, and less of it low down.
        one, other = plain[0]["shank"], new[0]["shank"]
        self.assertAlmostEqual(flesh.holds(one.room, one.flesh) / flesh.holds(other.room, other.flesh), 1.0, places=3)
        self.assertLess(tool.deep(other.room, other.flesh, [0.1])[0], tool.deep(one.room, one.flesh, [0.1])[0] - 1.0)

    def test_the_two_beside_the_fossil(self) -> None:
        there, base = made.fossil(), made.alligator()
        before, now = (first.dressed(there, base, {**made.FACTOR, "Shank": [1.0, times, 4.0]})[0] for times in (3.0, 2.0))
        out = tool.beside(now, before)
        self.assertEqual(list(out), list(tool.LOWER))
        one = out["shank"]
        self.assertEqual(one["up"], [row[0] for row in tool.FOSSIL["shank"] if row[0] >= 0.0])
        self.assertTrue(all(a > b for a, b in zip(one["v1"], one["v2"], strict=True)))
        self.assertEqual([len(some) for some in one["every"]], [10, 10])
        self.assertGreater(one["every"][0][4], one["every"][1][4])
        self.assertAlmostEqual(one["long"][0], 0.47 * 2.0 / math.pi * now["shank"].room.long, places=6)
        self.assertAlmostEqual(one["bones"][0] / one["long"][0], tool.deep(now["shank"].room, None, [0.06])[0] / (0.185 * now["shank"].room.long), places=6)
        self.assertEqual(out["forearm"]["v1"], out["forearm"]["v2"])

    def test_a_joined_leg_is_measured_by_its_height(self) -> None:
        up = np.arange(0.0, 100.0, 0.5)
        ring = np.array([[math.cos(a), 0.0, math.sin(a)] for a in np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)])
        wide = 10.0 + 0.1 * up
        leg = np.concatenate([ring * w + [0.0, y - 200.0, 30.0] for y, w in zip(up, wide, strict=True)])
        points = np.concatenate([leg, leg * [2.0, 1.0, -1.0], leg * [3.0, 1.0, 1.0]])
        skin = {"points": points, "names": np.array(["right.shank", "left.shank", "right.forearm"]), "of": np.repeat([0, 1, 2], len(leg))}
        out = tool.sliced(skin)
        for n, at in enumerate(tool.HEIGHTS):
            self.assertLess(abs(out["hind"][n] - 2.0 * (10.0 + 0.1 * at)), 0.5)
            self.assertLess(abs(out["fore"][n] - 6.0 * (10.0 + 0.1 * at)), 1.5)

    def test_what_is_taken_from_the_first_table(self) -> None:
        table = {"skin": {"litres": 7.0}, "balance": {"tonnes": 6.0, "told": [1.0, 0.5]}, "parts": {"thigh": 1.0, "shank": 2.0, "upper arm": 3.0, "forearm": 4.0, "head": 5.0}}
        self.assertEqual(tool.compared(table), {"litres": 7.0, "tonnes": 6.0, "hands": 0.5, "thigh": 1.0, "shank": 2.0, "upper arm": 3.0, "forearm": 4.0})

    def test_the_parts_are_written_with_the_new_legs(self) -> None:
        there, base = made.fossil(), made.alligator()
        with TemporaryDirectory() as folder:
            to = Path(folder)
            np.savez(to / "coat.npz", **rig())
            args = ["--outlines", "a", "--skull", "b", "--alligator", "c", "--rig", str(to / "coat.npz"), "--volumes", "d", "--lay"]
            with mock.patch.object(first, "read", return_value=(there, made.head(), base)), mock.patch.object(first, "factors", side_effect=lambda *_: dict(made.FACTOR)), mock.patch.object(tool, "birds", return_value=[1.0, 1.5, 1.7, 2.0, 3.0, 9.0]), redirect_stdout(io.StringIO()):
                tool.main([*args, "--pieces", str(to / "new.npz")])
                first.lay(first.arguments([*args, "--pieces", str(to / "old.npz")]), first.parted(there, made.head(), base, made.FACTOR))
                with redirect_stdout(io.StringIO()):
                    whole, factor, said = tool.prepared(first.arguments(args), there, base)
            with np.load(to / "new.npz") as new, np.load(to / "old.npz") as old:
                self.assertEqual(new.files, old.files)
                differ = {str(name) for name in old["pieces"] if name != "skull" and (new[f"{name}.points"].shape != old[f"{name}.points"].shape or np.abs(new[f"{name}.points"] - old[f"{name}.points"]).max() > 1e-9)}
                flesh_ = json.loads(str(new["told"]))["flesh"]
        bare = {name.split(".", 1)[1] for name in differ}
        self.assertEqual(bare, {"shank", "forearm", "knee", "ankle", "elbow", "wrist"})
        self.assertAlmostEqual(flesh_["shank"][2], 1.7)
        # The lower legs are told from the rig, and the rest from what was published.
        self.assertEqual({part for part, one in whole.items() if one is not base.get(part)}, set(tool.LOWER))
        want = first.dressed(there, whole, factor, tool.SHAPED)[1]
        for part, row in flesh_.items():
            np.testing.assert_allclose(row, want[part], rtol=1e-9)
        self.assertEqual([round(one[2], 3) for one in said["opened"].values()], [round(first.stood(there).knee, 3), first.ELBOW])
        self.assertEqual(sorted(said["others"]["shank"]), ["birds", "crocodilians", "fossil", "hide", "mammals"])


if __name__ == "__main__":
    unittest.main()
