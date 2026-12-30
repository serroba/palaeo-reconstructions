"""The two readings of a limb's published angles, on bones whose place is worked out by hand and on made-up steps."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_gator as gator
import bones_tipped as tool
from bones import tipped
from bones_tipped import FRONT, HIND, TIPPED, TURNED, Seen, Step

OUT, BACK, DOWN = np.eye(3)
UPPER, LOWER = 0.45, 0.55


def stride(count: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """A made-up thigh, as turns, that swings back while it rolls, so that its shin comes to fold upward late on, and how far the knee is bent."""
    at = np.linspace(0.0, 1.0, count)
    return np.stack([-50.0 + 100.0 * at, -35.0 - 20.0 * np.sin(math.pi * at), -5.0 - 110.0 * at], axis=1), 60.0 + 25.0 * at


def leg(angles: np.ndarray, bend: np.ndarray) -> np.ndarray:
    """The hip, the knee and the ankle of a leg set by turns."""
    knee, ankle = tipped.limb(tipped.turned(angles), bend, UPPER, LOWER)
    return np.stack([np.zeros_like(knee), knee, ankle], axis=1)


class Readings(unittest.TestCase):
    def test_turns_by_hand(self) -> None:
        for angles, wanted in (
            ([0, 0, 0], (OUT, BACK, DOWN)),
            ([90, 0, 0], (BACK, -OUT, DOWN)),
            ([0, -90, 0], (DOWN, BACK, -OUT)),
            ([0, 0, -90], (OUT, -DOWN, BACK)),
            # First back, then down about the bone's own axis, then a quarter about itself.
            ([90, -90, 90], (DOWN, -BACK, OUT)),
        ):
            np.testing.assert_allclose(tipped.turned(np.array(angles, dtype=float)).T, wanted, atol=1e-12, err_msg=str(angles))

    def test_tilts_by_hand(self) -> None:
        half = math.sqrt(0.5)
        for angles, over, wanted in (
            ([0, 0, 0], False, (OUT, BACK, DOWN)),
            ([0, 0, 0], True, (OUT, -BACK, -DOWN)),
            ([90, 0, 0], False, (BACK, -OUT, DOWN)),
            ([0, -45, 0], False, (half * (OUT + DOWN), BACK, half * (DOWN - OUT))),
            ([0, 0, 90], False, (OUT, DOWN, -BACK)),
            # A bone half way down can have its second axis tip no farther than half way.
            ([0, -45, 45], False, (half * (OUT + DOWN), half * (DOWN - OUT), -BACK)),
        ):
            np.testing.assert_allclose(tipped.tipped(np.array(angles, dtype=float), np.array(over)).T, wanted, atol=1e-7, err_msg=str(angles))

    def test_tilts_are_read_off_and_put_back(self) -> None:
        rows = np.random.default_rng(3).normal(size=(200, 2, 3))
        rows[:, 0, 0] = np.abs(rows[:, 0, 0])
        axes = tipped.of(rows[:, 0], rows[:, 1])
        np.testing.assert_allclose(axes.transpose(0, 2, 1) @ axes, np.tile(np.eye(3), (200, 1, 1)), atol=1e-12)
        self.assertGreater(np.linalg.det(axes).min(), 0.99)
        np.testing.assert_allclose(tipped.tipped(tipped.told(axes), axes[:, 2, 2] < 0.0), axes, atol=1e-6)

    def test_the_two_are_one_for_a_level_bone_and_not_for_a_hanging_one(self) -> None:
        level = np.array([[40.0, 0.0, -30.0], [-20.0, 0.0, 50.0]])
        np.testing.assert_allclose(tipped.turned(level), tipped.tipped(level, np.array([False, False])), atol=1e-12)
        # By turns of 40 and -30 on a bone 60 degrees below level, its axes tip by half their sines.
        got = tipped.told(tipped.turned(np.array([40.0, -60.0, -30.0])))
        np.testing.assert_allclose(np.sin(np.radians(got)), [0.5 * math.sin(math.radians(40)), -math.sin(math.radians(60)), -0.25], atol=1e-12)

    def test_angles_that_no_bone_can_have_give_the_nearest(self) -> None:
        got = tipped.tipped(np.array([[80.0, -60.0, 0.0], [0.0, -60.0, 80.0]]), np.array([False, False]))
        np.testing.assert_allclose(got.transpose(0, 2, 1) @ got, np.tile(np.eye(3), (2, 1, 1)), atol=1e-9)
        self.assertAlmostEqual(got[0, 0, 0], 0.0)
        self.assertAlmostEqual(got[1, 2, 1], 0.5)

    def test_a_limb_by_hand(self) -> None:
        axes = np.stack([OUT, BACK, DOWN], axis=1)[None]
        for bend, wanted in ((0.0, [1.0, 0.0, 0.0]), (90.0, [0.4, 0.0, 0.6]), (180.0, [-0.2, 0.0, 0.0])):
            middle, far = tipped.limb(axes, np.array([bend]), 0.4, 0.6)
            np.testing.assert_allclose(middle[0], [0.4, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(far[0], wanted, atol=1e-12)

    def test_the_way_a_shin_folds_is_found_from_the_ankles_path(self) -> None:
        angles, bend = stride()
        axes = tipped.turned(angles)
        up = axes[:, 2, 2] < 0.0
        self.assertTrue(0 < up.sum() < 21)
        tilts = tipped.told(axes)
        np.testing.assert_array_equal(tipped.smoothest(tilts, bend, UPPER, LOWER), up)
        # A moment that is not known is passed over, and no passing of level allowed leaves it folding down.
        tilts[4] = np.nan
        there = np.arange(21) != 4
        np.testing.assert_array_equal(tipped.smoothest(tilts, bend, UPPER, LOWER)[there], up[there])
        self.assertFalse(tipped.smoothest(tilts, bend, UPPER, LOWER, 0).any())
        np.testing.assert_array_equal(tipped.smoothest(tilts, bend, UPPER, LOWER, 1)[there], up[there])
        # One that folds upward for a while and comes down again passes level twice.
        angles[:, 2] = -5.0 - 110.0 * np.sin(math.pi * np.linspace(0.0, 1.0, 21))
        axes = tipped.turned(angles)
        up = axes[:, 2, 2] < 0.0
        self.assertEqual((up[0], up[10], up[20]), (False, True, False))
        np.testing.assert_array_equal(tipped.smoothest(tipped.told(axes), bend, UPPER, LOWER), up)
        self.assertFalse(np.array_equal(tipped.smoothest(tipped.told(axes), bend, UPPER, LOWER, 1), up))


def published(name: str = "s1", size: str = "Small", speed: float = 0.5, long: float = 0.2, lasts: float = 0.6) -> Step:
    angles, bend = stride()
    return Step(name, f"of {name}", size, tipped.told(tipped.turned(angles)), bend, speed, long, lasts)


def recorded(scale: float = 2.0) -> Seen:
    return Seen(scale * leg(*stride()), scale * UPPER, scale * LOWER, np.arange(21))


class Steps(unittest.TestCase):
    def test_a_table_is_read_step_by_step(self) -> None:
        head = {0: "Size class", 1: "Animal", 2: "Trial", **{3 + j: j / 20 for j in range(21)}}

        def sheet(names: list[str], by: float) -> dict[int, dict[int, Any]]:
            return {2: head, **{3 + n: {0: "Small", 1: "al1", 2: name, **{3 + j: by + j for j in range(21)}} for n, name in enumerate(names)}}

        book = {name: sheet(["b", "a"], 100.0 * n) for n, name in enumerate(tool.SHEETS[FRONT])}
        book[tool.SHEETS[FRONT][1]][4][3 + 7] = "NA"
        del book[tool.SHEETS[FRONT][3]][3]
        sizes = {"forelimb": {1: {0: "Table"}, 2: {2: "Trial"}, 4: {0: "Small", 1: "al1", 2: "a", 5: 0.3, 6: 0.25, 7: 1.5, 8: 0.6}, 5: {0: "Small", 1: "al1", 2: "b"}, 6: {0: "Small", 1: "al1", 2: "c"}}}
        (only,) = tool.steps_of(book, sizes, FRONT)
        self.assertEqual((only.name, only.animal, only.size), ("a", "al1", "Small"))
        np.testing.assert_allclose(only.angles[3], [3.0, 103.0, 203.0])
        self.assertAlmostEqual(only.bend[20], 320.0)
        self.assertEqual(np.flatnonzero(np.isnan(only.angles).any(axis=1)).tolist(), [7])
        self.assertAlmostEqual(only.long, 0.3**2 / (9.81 * 0.25**2))
        self.assertAlmostEqual(only.lasts, 0.9)
        sizes["forelimb"][4][5] = "NA"
        self.assertTrue(math.isnan(tool.steps_of(book, sizes, FRONT)[0].speed))

    def test_a_recorded_leg_is_seen_from_its_hip(self) -> None:
        # Ahead, up and right are the ground's own axes, and the ground is turned.
        ways = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).T
        ground = np.tile(np.eye(4), (41, 1, 1))
        ground[:, :3, :3] = ways
        at = np.linspace(0.0, 1.0, 41)[:, None]
        hip = np.array([5.0, 6.0, 7.0]) + at * [3.0, 0.0, 0.0]
        knee, ankle, toe = (hip + np.array(one) for one in ([-1.0, -2.0, 2.0], [-1.0, -6.0, 2.0], [0.0, -6.0, 2.0]))
        joints = np.stack([hip, knee, ankle, toe], axis=1) @ ways.T
        got = tool.seen(SimpleNamespace(joints=joints, ground=ground))  # type: ignore[arg-type]
        self.assertEqual(got.joints.shape, (21, 3, 3))
        np.testing.assert_allclose(got.joints[13], [[0, 0, 0], [2, 1, 2], [2, 1, 6]], atol=1e-12)
        self.assertAlmostEqual(got.upper, 3.0)
        self.assertAlmostEqual(got.lower, 4.0)
        self.assertEqual(got.moments[[0, 1, 20]].tolist(), [0, 2, 40])

    def test_turns_are_told_back(self) -> None:
        rows = np.array([[30.0, -40.0, -170.0], [100.0, 10.0, 20.0], [-60.0, -80.0, 95.0]])
        np.testing.assert_allclose(tool.by_turns(tipped.turned(rows)), rows, atol=1e-9)

    def test_tilts_published_as_tilts_are_right_and_as_turns_are_not(self) -> None:
        both = [(published(), recorded()), (published("s2"), recorded(3.0))]
        angle = tool.angled(both)
        for name in tool.NAMES:
            self.assertAlmostEqual(angle[name][TIPPED]["off"], 0.0, places=6)
            self.assertAlmostEqual(angle[name][TIPPED]["alike"], 1.0, places=6)
        true, said = stride()[0][:, 2], both[0][0].angles[:, 2]
        self.assertAlmostEqual(angle["rotation"][TURNED]["off"], float(np.median(np.abs(true - said))))
        self.assertAlmostEqual(angle["rotation"][TURNED]["alike"], float(np.corrcoef(true, said)[0, 1]))
        self.assertLess(angle["rotation"][TURNED]["alike"], 0.999)
        self.assertAlmostEqual(angle["abduction"][TURNED]["off"], 0.0, places=6)
        got = tool.missed(both)
        self.assertAlmostEqual(got[TIPPED]["ankle"], 0.0, places=6)
        self.assertAlmostEqual(got[TIPPED]["known"], 0.0, places=6)
        self.assertEqual(got[TIPPED]["over"], 1.0)
        self.assertNotIn("known", got[TURNED])
        self.assertLess(got[TURNED]["over"], 1.0)
        self.assertGreater(got[TURNED]["ankle"], 0.05)
        self.assertEqual(len(got[TURNED]["through"]), 21)
        self.assertAlmostEqual(got["recorded"]["travel"], got[TIPPED]["travel"], places=6)
        # The knee and the ankle by hand, for the step read as turns, in lengths of the leg.
        knee, ankle = tipped.limb(tipped.turned(both[0][0].angles), both[0][0].bend, UPPER, LOWER)
        true = leg(*stride())
        self.assertAlmostEqual(got[TURNED]["knee"], float(np.median(np.linalg.norm(knee - true[:, 1], axis=1))))
        self.assertAlmostEqual(got[TURNED]["through"][9], float(np.linalg.norm(ankle[9] - true[9, 2])))
        self.assertAlmostEqual(got[TURNED]["travel"], float(np.ptp(ankle[:, 1])))
        # One step of three whose ankle was elsewhere is not the middle one.
        astray = recorded()
        astray.joints[:, 2] += [0.5, 0.0, 0.0]
        np.testing.assert_allclose(tool.missed([*both, (published("s3"), astray)])[TIPPED]["through"], 0.0, atol=1e-6)

    def test_a_turn_past_half_way_round_is_the_shorter_way(self) -> None:
        angles, bend = stride()
        step = published()
        step.angles[:, 2] = 171.0 + 0.2 * np.arange(21)
        near = Seen(leg(np.stack([angles[:, 0], angles[:, 1], -179.0 + 0.2 * np.arange(21)], axis=1), bend), UPPER, LOWER, np.arange(21))
        self.assertAlmostEqual(tool.angled([(step, near)])["rotation"][TURNED]["off"], 10.0, places=6)

    def test_the_mean_thigh_of_a_size(self) -> None:
        turns = np.array([[20.0, 0.0, 0.0], [40.0, 0.0, 0.0]])
        np.testing.assert_allclose(tool.mean_axes(tipped.turned(turns)[:, None])[0], tipped.turned(np.array([30.0, 0.0, 0.0])), atol=1e-12)
        both = [(published(name, size), recorded()) for name, size in zip("abc", tool.CLASSES, strict=True)]
        got = tool.thighs(both, [step for step, _ in both])
        for size in tool.CLASSES:
            self.assertEqual((got[size]["steps"], got[size]["played"]), (1, 1))
            self.assertLess(got[size][TIPPED]["whole_most"], 1e-3)
            self.assertGreater(got[size][TURNED]["whole_most"], got[size][TURNED]["bone_most"])
            self.assertGreater(got[size][TURNED]["bone"], 1.0)
            true, read = tipped.turned(stride()[0]), tipped.turned(published().angles)
            whole = [math.degrees(math.acos(min(1.0, (np.trace(one.T @ two) - 1.0) / 2.0))) for one, two in zip(true, read, strict=True)]
            self.assertAlmostEqual(got[size][TURNED]["whole"], float(np.median(whole)), places=4)
            self.assertAlmostEqual(got[size][TURNED]["whole_most"], max(whole), places=4)
        # One bone turned a quarter about itself is a quarter off in all and not at all in the way it runs.
        rolled = [step for step, _ in both]
        still = np.zeros((21, 3))
        rolled[0] = Step("a", "a", "Small", still + [0.0, 0.0, 90.0], np.full(21, 90.0), 1.0, 1.0, 1.0)
        true = [(rolled[0], Seen(leg(still, np.full(21, 90.0)), UPPER, LOWER, np.arange(21))), *both[1:]]
        small = tool.thighs(true, rolled)["Small"][TURNED]
        self.assertAlmostEqual(small["whole"], 90.0, places=4)
        self.assertAlmostEqual(small["bone"], 0.0, places=4)

    def test_how_fast_a_far_joint_goes_back(self) -> None:
        at = np.linspace(0.0, 1.0, 21)
        far = np.stack([at, 0.8 * at, at], axis=1)
        self.assertAlmostEqual(tool.pace(far, 0.5), 1.6)
        # What it does before a tenth and after two thirds is not looked at, nor what is not known.
        far[[0, 1, 14, 20], 1], far[5, 1] = 9.0, np.nan
        self.assertAlmostEqual(tool.pace(far, 0.5), 1.6)
        far[4:, 1] = np.nan
        self.assertTrue(math.isnan(tool.pace(far, 0.5)))
        steps = [published("a", speed=0.5), published("b", speed=1.0), published("c", speed=math.nan)]
        got = tool.speeds(steps, HIND)
        self.assertEqual(got["steps"], 2)
        ankle = tool.far_of(steps[0], TIPPED, 0.46, 0.54)[1]
        one = tool.pace(ankle, 0.6) * 0.2 / 0.5
        np.testing.assert_allclose(got[TIPPED]["share"], [one * 0.625, one * 0.75, one * 0.875])
        self.assertEqual(len(got[TURNED]["likely"]), 2)
        self.assertNotAlmostEqual(got[TIPPED]["likely"][0], got[TIPPED]["likely"][1], places=4)
        np.testing.assert_allclose(tool.pathed(steps, HIND)["far"], ankle)

    def test_which_step_is_drawn(self) -> None:
        def off(name: str, by: float, animal: str = "al05") -> tuple[Step, Seen]:
            one = published(name)
            knee, ankle = tool.far_of(one, TURNED, UPPER, LOWER)
            return Step(name, animal, one.size, one.angles, one.bend, one.speed, one.long, one.lasts), Seen(np.stack([0 * knee, knee, ankle + [by, 0.0, 0.0]], axis=1), UPPER, LOWER, np.arange(21))

        rows = [off("a", 0.6), off("b", 0.01), off("c", 0.0), off("d", 0.02, "al09"), off("e", 0.02), off("f", 0.02)]
        # One whose ankle is where the tilts have it, and so is off by the turns alone.
        ankle = tool.far_of(rows[2][0], TIPPED, UPPER, LOWER)[1]
        rows[2][1].joints[:, 2] = ankle
        rows[4][0].angles[3, 1] = rows[5][0].bend[3] = np.nan
        self.assertEqual(tool.pictured(rows, "al05"), 2)
        for n in (4, 5):
            with self.assertRaisesRegex(SystemExit, "no step of al05"):
                tool.pictured([rows[n]], "al05")
        with self.assertRaisesRegex(SystemExit, "no step of al77"):
            tool.pictured(rows, "al77")

    def test_the_bones_are_carried_with_the_limb(self) -> None:
        step, one = published(), recorded()
        # A recorded leg on ground that is turned, its bones' own axes the thigh's and the shin's.
        axes = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).T
        ways = axes @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        ground = np.tile(np.eye(4), (21, 1, 1))
        ground[:, :3, :3] = axes
        hip = np.array([1.0, 2.0, 3.0]) + np.linspace(0, 1, 21)[:, None] * axes[:, 0]
        joints = hip[:, None] + np.concatenate([one.joints, one.joints[:, 2:] + [0.1, -0.2, 0.3]], axis=1) @ ways.T
        world = np.tile(np.eye(4), (21, 5, 1, 1))
        for b, joint in enumerate((0, 0, 1, 1, 2)):
            world[:, b, :3, 3] = joints[:, joint]
        world[:, 2, :3, 3] = 0.5 * (joints[:, 0] + joints[:, 1])
        out = {"times": np.arange(21.0), "ground": ground, "recorded.world": world, "recorded.joints": joints, "bodies": np.array(["Body", "Thigh_proximal", "Thigh_distal", "Crus", "Pes_digit"])}
        with mock.patch.object(gator, "shown", lambda raw, found, shapes, ways: dict(out)):
            got = tool.drawn(step, one, SimpleNamespace(ground=ground), {})  # type: ignore[arg-type]
        # Read as tilts nothing moves; read as turns the knee and the ankle are where that reading has them, and every bone is still on its joint.
        np.testing.assert_allclose(got["tipped.world"], world, atol=1e-6)
        np.testing.assert_allclose(got["tipped.joints"], joints, atol=1e-6)
        knee, ankle = tool.far_of(step, TURNED, one.upper, one.lower)
        np.testing.assert_allclose(got["turned.joints"][:, 1], hip + knee @ ways.T, atol=1e-9)
        np.testing.assert_allclose(got["turned.joints"][:, 2], hip + ankle @ ways.T, atol=1e-9)
        for b, joint in ((1, 0), (3, 1), (4, 2)):
            np.testing.assert_allclose(got["turned.world"][:, b, :3, 3], got["turned.joints"][:, joint], atol=1e-9)
        np.testing.assert_allclose(got["turned.world"][:, 2, :3, 3], 0.5 * (got["turned.joints"][:, 0] + got["turned.joints"][:, 1]), atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(got["turned.joints"][:, 3] - got["turned.joints"][:, 2], axis=1), np.linalg.norm([0.1, -0.2, 0.3]), atol=1e-9)
        # The thigh's own second axis goes to where the reading has it.
        second = np.einsum("kij,kj->ki", got["turned.world"][:, 1, :3, :3], tipped.of(joints[:, 1] - joints[:, 0], joints[:, 2] - joints[:, 1])[:, :, 1])
        np.testing.assert_allclose(second, tipped.of(knee, ankle - knee)[:, :, 1] @ ways.T, atol=1e-9)
        self.assertEqual((got["down"].tolist(), got["lost"].any()), ([True] * 21, False))
        # Told of a knee more bent than it was, the thigh stays and the shin turns about the knee.
        more = Step(step.name, step.animal, step.size, step.angles, step.bend + 12.0, step.speed, step.long, step.lasts)
        with mock.patch.object(gator, "shown", lambda raw, found, shapes, ways: dict(out)):
            got = tool.drawn(more, one, SimpleNamespace(ground=ground), {})  # type: ignore[arg-type]
        np.testing.assert_allclose(got["tipped.world"][:, :3], world[:, :3], atol=1e-6)
        turn = got["tipped.world"][:, 3, :3, :3]
        np.testing.assert_allclose((np.trace(turn, axis1=1, axis2=2) - 1.0) / 2.0, math.cos(math.radians(12.0)), atol=1e-6)
        self.assertGreater(np.linalg.norm(got["tipped.joints"][:, 2] - joints[:, 2], axis=1).min(), 0.05)
        np.testing.assert_allclose(np.linalg.norm(got["tipped.joints"][:, 2] - joints[:, 1], axis=1), one.lower, atol=1e-6)


class Whole(unittest.TestCase):
    def test_the_whole_tool_and_its_verify(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            where = Path(folder)
            for name in ("a.xlsx", "b.xlsx", "c.zip"):
                (where / name).write_bytes(b"made up")
            hind = [Step(f"al05{n}", "al05", size, published().angles, published().bend, 0.5 + 0.1 * n, 0.2, 0.6) for n, size in enumerate(tool.CLASSES)]
            hind.append(Step("not recorded", "al06", "Small", published().angles, published().bend, 0.5, 0.2, 0.6))
            full = [SimpleNamespace(trial=one.name) for one in hind[:3]]
            args = ["--angles", str(where / "a.xlsx"), "--sizes", str(where / "b.xlsx"), "--steps", str(where / "c.zip"), "--out", str(where / "out" / "one.json"), "--film", str(where / "film" / "one.npz")]
            asked: list[Any] = []

            def shown(step: Step, one: Seen, raw: Any, shapes: Any) -> dict[str, np.ndarray]:
                asked.append((step.name, raw.trial))
                return {f"{how}.joints": np.zeros((21, 4, 3)) + (0.1 if how == TURNED else 0.0) * OUT for how in ("recorded", TURNED, TIPPED)}

            said = io.StringIO()
            with (
                mock.patch.multiple(tool, steps_of=lambda angles, sizes, leg: hind if leg == HIND else hind[:2], seen=lambda step: recorded(1.0), drawn=shown, checked=lambda path, wanted: {}),
                mock.patch.multiple(gator, opened=lambda path: (full, None, {}), SOURCE={"doi": "made up"}),
                contextlib.redirect_stdout(said),
            ):
                tool.main(args)
                table = json.loads((where / "out" / "one.json").read_text(encoding="utf-8"))
                tool.main([*args, "--verify"])
                table["leg"]["tipped"]["travel"] += 0.02
                (where / "out" / "one.json").write_text(json.dumps(table), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "not what was found"):
                    tool.main([*args, "--verify"])
                full.clear()
                with self.assertRaisesRegex(SystemExit, "no published step"):
                    tool.main(args)
            self.assertEqual(table["steps"], {"both": 3, "hind": 4, "front": 2})
            self.assertEqual(table["drawn"], {"step": "al051", "turned": 0.1, "tipped": 0.0})
            self.assertEqual(asked, [("al051", "al051")] * 3)
            self.assertEqual(table["speed"]["hind"]["steps"], 4)
            np.testing.assert_allclose(table["speed"]["hind"]["recorded"][1], tool.pace(recorded(1.0).joints[:, 2], 0.6) / 0.6, rtol=1e-3)
            self.assertIn("agrees with", said.getvalue())
            self.assertTrue((where / "film" / "one.npz").exists())

    def test_another_table_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.xlsx"
            path.write_bytes(b"x" * tool.SOURCES["angles"]["bytes"])
            with self.assertRaisesRegex(SystemExit, "not the table"):
                tool.checked(path, tool.SOURCES["angles"])
            with mock.patch.object(tool.measured, "workbook", lambda path: {"read": {}}):
                self.assertEqual(tool.checked(path, {"bytes": path.stat().st_size, "md5": __import__("hashlib").md5(path.read_bytes()).hexdigest()}), {"read": {}})


if __name__ == "__main__":
    unittest.main()
