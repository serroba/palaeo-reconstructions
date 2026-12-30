"""One foot carried past the other: the planner's sideways swing and the study's parts on a made-up pair of legs, its skin on the made-up boxes, and the tool from its files to its table. No deposit is read."""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fall as fell
import bones_go_over as go
import bones_new_walk as before
import bones_pass as tool
import bones_skin as worn
import bones_step
import test_bones_fall as legs
import test_bones_go_over as boxes
import test_bones_let_out as pair
import test_bones_new_walk as rounded
import test_bones_skin as skins
from bones import clear, skin
from bones.table import dump, tidy

WAS, NOW, HIGH = tool.WAS, tool.NOW, tool.HIGH
PACE = legs.WALKS[fell.STRIDES]
ORDER = sorted(pair.MODEL.segments)
DROP, HEIGHT = 0.2, 1.0
# How far each foot of the made-up pair is lifted and carried out here, in metres.
UP, OUT = 0.12, 0.06
REAL_WALKED = fell.walked


def ready() -> Any:
    return tool.let_out.readied(pair.ready(pair.MODEL), tool.let_out.leaned(pair.MODEL, {}, pair.LEG)[tool.let_out.OWN])


@functools.cache
def walked(up: float = PACE.lift_m, out: float = 0.0) -> tuple[dict[str, Any], dict[str, Any]]:
    with legs.small():
        return REAL_WALKED((ready(), DROP, pair.STEP, replace(PACE, lift_m=up, out_m=out), legs.ALONE, HEIGHT, ORDER))


def once(job: Any) -> Any:
    return copy.deepcopy(walked(job[3].lift_m, job[3].out_m))


@functools.cache
def held() -> dict[str, Any]:
    """The walk in use as the falling study would have saved it, with a walk that this study leaves behind."""
    _, pose = walked()
    theirs = legs.studied()[1]
    film = {
        **{key: theirs[key] for key in ("parts", "hips", *(key for key in theirs if key.startswith("shape.")))},
        "segments": np.array(ORDER),
        "pelvis": np.array("hips"),
        "rest": np.array([pair.simm.placed(pair.FILED, None, pair.RIGHT)[name] for name in ORDER]),
        "bones": np.array([bone for name in ORDER for bone in pair.boned(pair.MODEL).segments[name].bones]),
        "bone_segment": np.array([name for name in ORDER for _ in pair.boned(pair.MODEL).segments[name].bones]),
        "quickest.world": np.ones(3),
    }
    return film | {f"{tool.IN_USE.name}.{key}": item for key, item in pose.items()}


class Planned(unittest.TestCase):
    """What the planner asks of a foot that is lifted and carried out."""

    def setUp(self) -> None:
        with legs.small():
            self.w = ready()
            self.first, self.moves = bones_step.walk(self.w, pair.STEP)
            self.plans = [fell.planned(self.w, pair.STEP, pace, legs.ALONE)[0] for pace in (PACE, replace(PACE, lift_m=UP, out_m=OUT))]
        self.across = bones_step.lines(self.w)

    def test_a_foot_goes_up_and_out_by_one_round_path_and_ahead_as_it_did(self) -> None:
        was, now = self.plans
        tops: dict[str, list[tuple[float, float]]] = {pair.RIGHT: [], pair.LEFT: []}
        for (_, one), (_, two) in zip(was, now, strict=True):
            self.assertEqual((one.down, one.over), (two.down, two.over))
            for foot in one.feet:
                self.assertEqual(one.feet[foot][0], two.feet[foot][0])
                self.assertEqual(one.feet[foot][2], 0.0)
                if foot in one.down:
                    self.assertEqual(two.feet[foot][1:], (0.0, 0.0))
                else:
                    share = one.feet[foot][1] / PACE.lift_m
                    self.assertGreater(share, 0.0)
                    np.testing.assert_allclose(np.abs(two.feet[foot][1:]), [UP * share, OUT * share])
                    tops[foot].append(two.feet[foot][1:])
        # The made-up pair's right foot lies to the right, and each is carried away from the other.
        self.assertGreater(self.across[pair.RIGHT], self.across[pair.LEFT])
        self.assertTrue(all(aside > 0 for _, aside in tops[pair.RIGHT]) and all(aside < 0 for _, aside in tops[pair.LEFT]))
        self.assertTrue(tops[pair.RIGHT] and tops[pair.LEFT])

    def test_every_earlier_walk_is_planned_as_it_was(self) -> None:
        self.assertEqual((PACE.lift_m, PACE.out_m), (bones_step.CLEAR, 0.0))
        self.assertEqual({(pace.lift_m, pace.out_m) for pace in fell.WALKS.values()}, {(bones_step.CLEAR, 0.0)})
        counts = [4] * len(self.moves)
        self.assertEqual(bones_step.moments(self.first, self.moves, counts), bones_step.moments(self.first, self.moves, counts, bones_step.CLEAR, dict.fromkeys(self.across, 0.0)))

    def test_only_the_foot_that_is_told_to_is_carried_out(self) -> None:
        for _, one in bones_step.moments(self.first, self.moves, [4] * len(self.moves), 0.1, {pair.RIGHT: 0.05}):
            self.assertEqual(one.feet[pair.LEFT][2], 0.0)
            self.assertAlmostEqual(one.feet[pair.RIGHT][2], one.feet[pair.RIGHT][1] / 2)

    def test_the_legs_take_the_foot_there(self) -> None:
        (told, was), (more, now) = walked(), walked(UP, OUT)
        self.assertEqual((told["gave_out"], more["gave_out"], told["asked"]), (None, None, more["asked"]))
        np.testing.assert_array_equal(was["down"], now["down"])
        np.testing.assert_array_equal(was["stride"], now["stride"])
        for foot, (name, sign) in enumerate(((pair.RIGHT, 1.0), (pair.LEFT, -1.0))):
            k = ORDER.index(name)
            moved = now["world"][:, k, :3, 3] - was["world"][:, k, :3, 3]
            up = ~was["down"][:, foot]
            np.testing.assert_allclose(moved[~up], 0.0, atol=1e-6)
            share = was["world"][up, k, 1, 3] - was["world"][~up, k, 1, 3].mean()
            np.testing.assert_allclose(moved[up], np.stack([0 * share, (UP / PACE.lift_m - 1) * share, sign * OUT / PACE.lift_m * share], axis=1), atol=1e-6)


class Followed(unittest.TestCase):
    """The living animals' feet."""

    # Ahead is the frame's second way here, up its third and right its first.
    AXES = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def way(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        foot = np.array([[0.0, 0.1, 0.3], [0.0, 0.1, 0.3], [0.5, 0.5, 0.7], [1.5, 0.3, 0.1], [2.0, 0.1, 0.3], [2.0, 0.1, 0.3]])
        hip = np.column_stack([np.linspace(0, 1, 6), [2.0, 2.2, 2.0, 2.2, 2.0, 2.2], np.zeros(6)])
        return hip @ self.AXES.T, foot @ self.AXES.T, np.array([True, True, False, False, True, True])

    def test_a_foot_is_followed_along_the_animals_own_ways(self) -> None:
        (one,) = tool.followed(*self.way(), self.AXES, 1.0)
        self.assertAlmostEqual(one["hip_height_m"], 2.0)
        self.assertTrue(one["whole"])
        np.testing.assert_allclose([one["lift"], one["out"], one["at"]], [0.2, 0.2, 0.25])
        self.assertAlmostEqual(tool.followed(*self.way(), self.AXES, -1.0)[0]["out"], -0.2)

    def test_the_farthest_is_told_with_where_it_was(self) -> None:
        hip, foot, down = self.way()
        foot[3] += 0.1 * self.AXES[:, 2] * -3.0
        (one,) = tool.followed(hip, foot, down, self.AXES, 1.0)
        np.testing.assert_allclose([one["out"], one["at"]], [-0.25, 0.75])

    def test_every_gait_and_side_and_the_alligator_are_told(self) -> None:
        hip, foot, down = self.way()
        joints = np.stack([hip, hip + 9.0, hip - 9.0, foot], axis=1)
        ground = np.tile(np.eye(4), (6, 1, 1))
        ground[:, :3, :3] = self.AXES
        asked: list[Any] = []

        def case(read: Any, motion: Any, forces: Any, gait: str, side: str) -> Any:
            asked.append((read, motion, forces, gait, side))
            return SimpleNamespace(joints=joints, down=down, ground=ground)

        whole = SimpleNamespace(joints=joints, times=np.arange(6), ground=ground)
        deposit = SimpleNamespace(read="a bird", motions={gait: (f"{gait} moves", f"{gait} presses") for gait in tool.bird.GAITS})
        with mock.patch.object(tool.bird, "case", side_effect=case), mock.patch.object(tool.gator, "in_the_air", return_value=4) as air:
            out = tool.living(deposit, ["steps"], whole)  # type: ignore[arg-type, list-item]
        self.assertEqual(list(out), ["tinamou.walk.right", "tinamou.walk.left", "tinamou.run.right", "tinamou.run.left", "alligator.walk.right"])
        self.assertEqual(asked[1], ("a bird", "walk moves", "walk presses", "walk", "left"))
        self.assertAlmostEqual(out["tinamou.walk.right"][0]["out"], 0.2)
        self.assertAlmostEqual(out["tinamou.run.left"][0]["out"], -0.2)
        air.assert_called_once_with(whole, ["steps"])
        # The alligator's record begins with the foot in the air, and here it is down from the fifth moment.
        (one,) = out["alligator.walk.right"]
        self.assertFalse(one["whole"])
        np.testing.assert_allclose([one["lift"], one["out"], one["at"]], [0.2, 0.2, 0.25])

    def test_the_alligators_foot_is_down_from_the_moment_its_other_record_begins(self) -> None:
        joints, ground, seen = np.zeros((6, 4, 3)), np.tile(np.eye(4), (6, 1, 1)), []
        whole = SimpleNamespace(joints=joints, times=np.arange(6), ground=ground)
        deposit = SimpleNamespace(read=None, motions={})
        with mock.patch.object(tool.bird, "GAITS", {}), mock.patch.object(tool.gator, "in_the_air", return_value=4), mock.patch.object(tool, "followed", side_effect=lambda hip, foot, down, axes, way: seen.append(down.tolist())):
            tool.living(deposit, [], whole)  # type: ignore[arg-type]
        self.assertEqual(seen, [[False] * 4 + [True] * 2])


class Searched(unittest.TestCase):
    def test_the_frames_asked_are_the_strides_own_with_a_foot_in_the_air(self) -> None:
        with legs.small(), mock.patch.object(tool, "PACE", PACE):
            got = tool.swung(ready(), DROP, pair.STEP, legs.ALONE, HEIGHT, ORDER, (UP, OUT))
        assert got is not None
        _, pose = walked(UP, OUT)
        span = slice(*pose["stride"])
        up = pose["down"][span].sum(axis=1) == 1
        self.assertGreater(up.sum(), 10)
        self.assertLess(up.sum(), len(up))
        np.testing.assert_allclose(got, pose["world"][span][up], atol=1e-4)

    def test_the_first_pose_is_looked_for_from_the_animal_standing(self) -> None:
        with legs.small(), mock.patch.object(tool, "PACE", PACE), mock.patch.object(tool.bones_hip_walk, "taken", wraps=tool.bones_hip_walk.taken) as taken:
            standing: list[Any] = []
            carried = tool.fell.carried
            with mock.patch.object(tool.fell, "carried", side_effect=lambda *how: standing.append(carried(*how)[0]) or carried(*how)):
                tool.swung(ready(), DROP, pair.STEP, legs.ALONE, HEIGHT, ORDER, (UP, OUT))
        some = taken.call_args.args[1]
        self.assertEqual((some[0][1].feet, some[0][1].at), (standing[0][1].feet, standing[0][1].at))
        # The stride itself begins farther along, with the feet somewhere else.
        self.assertGreater(max(abs(some[1][1].feet[foot][0] - at[0]) for foot, at in some[0][1].feet.items()), 0.1)
        self.assertEqual({len(one[1].down) for one in some[1:]}, {1})

    def test_a_way_the_leg_does_not_reach_is_told_as_none(self) -> None:
        with legs.small(), mock.patch.object(tool, "PACE", PACE):
            self.assertIsNone(tool.swung(ready(), DROP, pair.STEP, legs.ALONE, HEIGHT, ORDER, (UP, 5.0)))

    def test_frames_that_meet_are_counted_and_not_how_much_they_do(self) -> None:
        worlds = {(0.1, 0.2): [np.array(k) for k in (0, 3, 0, 1)], (0.1, 0.9): None}
        seen: list[Any] = []

        def through(asked: Any, job: Any) -> list[int]:
            seen.append((asked, job[1]))
            return [int(job[0]), 7, 0, 0]

        with mock.patch.object(tool.worn, "through", side_effect=through):
            self.assertEqual(tool.meets("skin", 0.25, worlds.__getitem__, (0.1, 0.2)), 2)  # type: ignore[arg-type]
            self.assertIsNone(tool.meets("skin", 0.25, worlds.__getitem__, (0.1, 0.9)))  # type: ignore[arg-type]
        self.assertEqual(seen, [("skin", 0.25)] * 4)

    def test_the_way_least_longer_than_now_and_the_highest_are_taken_with_some_to_spare(self) -> None:
        # From 0.15 up and straight, those are 0.4, 0.33 and 0.45 away. The one that does not clear would have been the nearest.
        self.assertEqual(tool.chosen({0.15: 0.4, 0.2: None, 0.3: 0.3, 0.6: 0.0}, 0.15, 0.02), {NOW: (0.3, 0.32), HIGH: (0.6, 0.02)})
        self.assertEqual(tool.chosen({0.6: None, 0.3: 0.3, 0.15: 0.3}, 0.15, 0.0), {NOW: (0.15, 0.3), HIGH: (0.3, 0.3)})
        # From 0.3 up those are 0.32 and 0.3 away. From the ground the first would be the shorter.
        self.assertEqual(tool.chosen({0.15: 0.28, 0.3: 0.3}, 0.3, 0.0)[NOW], (0.3, 0.3))
        with self.assertRaisesRegex(SystemExit, "no way"):
            tool.chosen({0.15: None}, 0.15, 0.02)


class Skin(unittest.TestCase):
    """The skin on one stride, on the made-up boxes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.film = boxes.film()
        adult = boxes.bellied()
        # A belly wide enough for a knee to be in with the legs set out, so that both cases have some.
        cls.one = worn.hung(adult, cls.film, cls.film, go.NAMES[go.WAS])
        cls.asked, cls.parts = worn.ready(cls.one, skins.shapes()), go.parted(cls.one, boxes.TAIL)
        cls.out = (cls.one.hips[0] - cls.one.hips[1]) / 2
        cls.worlds = np.array([world for case in boxes.last.tool.strides(cls.film).values() for world in case.worlds])
        cls.moves = [np.array([cls.one.carried(world, by) for by in (0.0, cls.out)]) for world in cls.worlds]
        cls.found, cls.feet = tool.skinned(cls.asked, cls.parts, [(world, both, k in (0, 2)) for k, (world, both) in enumerate(zip(cls.worlds, cls.moves, strict=True))], cls.out, 1)

    def test_what_meets_is_counted_with_the_hips_as_scanned_and_with_the_legs_set_out(self) -> None:
        for case, by in zip(tool.CASES, (0.0, self.out), strict=True):
            rows = [worn.through(self.asked, (world, by)) for world in self.worlds]
            self.assertEqual(self.found["meets"][case], worn.counted(rows))
        self.assertEqual(self.feet, [row[3] for row in rows])
        self.assertNotEqual(self.found["meets"]["as_scanned"], self.found["meets"]["set_out"])

    def test_the_feets_column_is_the_feets(self) -> None:
        none = dict.fromkeys(self.asked.bones, 0.0)
        row = {"through": {"as_scanned": [0, 0, 0, 0], "set_out": [9, 1, 2, 5]}, "sunk": dict.fromkeys(tool.CASES, (0.0, 0.0, 0.0, np.nan, np.nan)), "outside": none, "far": none}
        with mock.patch.object(tool, "dressed", return_value=row):
            self.assertEqual(tool.skinned(self.asked, self.parts, [(None, None, True)] * 2, 0.1, 1)[1], [5, 5])  # type: ignore[list-item]

    def test_what_is_in_the_belly_is_told_as_the_study_before_told_it(self) -> None:
        for k, case in enumerate(tool.CASES):
            rows = np.array([go.sunk(self.parts, skin.skinned(self.one.points, self.one.shares, both[k])) for both in self.moves])
            self.assertEqual(json.dumps(self.found["sunk"][case]), json.dumps(go.told(rows)))
        self.assertGreater(self.found["sunk"]["as_scanned"]["sunk"], 0)
        self.assertNotEqual(self.found["sunk"]["as_scanned"], self.found["sunk"]["set_out"])

    def test_the_bones_are_asked_only_in_the_frames_told_and_the_worst_is_kept(self) -> None:
        rows = [worn.measured(self.asked, (self.worlds[k], self.out)) for k in (0, 2)]
        self.assertEqual(set(self.found["bones"]), set(self.asked.bones))
        for bone, one in self.found["bones"].items():
            self.assertEqual(one, {"outside": max(row["outside"][bone] for row in rows), "far_m": max(row["far"][bone] for row in rows)})

    def test_a_bones_worst_is_the_worst_of_its_frames(self) -> None:
        # The made-up bones are all inside their boxes, so how far each is out is made up here: by its place in the list, the most in the second frame asked and, of the share outside, in the first.
        def told(_: Any, job: Any) -> dict[str, Any]:
            frame, out = int(job[0][0, 0, 3]), job[1]
            self.assertEqual(out, self.out)
            return {"far": {bone: 0.1 * k + frame for k, bone in enumerate(self.asked.bones)}, "outside": {bone: 0.01 * k - frame for k, bone in enumerate(self.asked.bones)}, "never": 1}

        numbered = [np.full_like(self.worlds[0], k) for k in range(3)]
        with mock.patch.object(tool.worn, "measured", side_effect=told), mock.patch.object(tool.worn, "through", return_value=[0, 0, 0, 0]):
            found, _ = tool.skinned(self.asked, self.parts, [(world, self.moves[0], k != 1) for k, world in enumerate(numbered)], self.out, 1)
        for k, bone in enumerate(self.asked.bones):
            self.assertEqual(found["bones"][bone], {"outside": 0.01 * k, "far_m": 0.1 * k + 2})


class Crossed(unittest.TestCase):
    def test_a_frame_is_counted_once_however_many_bones_cross_in_it(self) -> None:
        film, saved = held(), legs.saved()
        worlds = saved["own.under.world"]
        want = {"legs": int((saved["own.under.crossing"] > 0).any(axis=1).sum()), "pelvis": int((saved["own.under.hips.crossing"] > 0).any(axis=1).sum())}
        self.assertGreater(want["pelvis"], 0)
        for jobs in (1, 3):
            with self.subTest(jobs=jobs), pair.named(), mock.patch.object(tool, "each", side_effect=lambda job, some, _: [job(one) for one in some]) as each:
                self.assertEqual(tool.crossed(pair.bones(), film, worlds, ORDER, jobs, pair.WHO), want)
                self.assertEqual(len(each.call_args.args[1]), jobs)

    def test_legs_through_each_other_are_told_apart_from_a_leg_through_the_pelvis(self) -> None:
        counts = [{"crossing": np.array([[0, 2], [0, 0]]), "hips.crossing": np.array([[0], [0]])}, {"crossing": np.array([[1, 1]]), "hips.crossing": np.array([[4]])}]
        with pair.named(), mock.patch.object(tool, "each", return_value=counts):
            self.assertEqual(tool.crossed(pair.bones(), held(), np.zeros((3, 1, 4, 4)), ORDER, 2, pair.WHO), {"legs": 2, "pelvis": 1})


TABLES = {"stood": {"own_height": {"drop_m": DROP, "hip_height_m": 2.0}}, "walked": {"track": {"step_m": pair.STEP}}, "fell": {"one_foot": legs.ALONE, "height_m": HEIGHT}}


class Studied(unittest.TestCase):
    """The whole study on the made-up pair, with what its skin does made up as well."""

    NEEDS: ClassVar = {0.15: 0.11, 0.2: 0.13}

    def study(self, film: dict[str, Any], walk: Any = once) -> tuple[dict[str, Any], dict[str, Any]]:
        """The feet meet unless they are far enough out, and the leg does not reach past 0.15."""
        self.dressed: list[Any] = []
        one = SimpleNamespace(hips=(0.3, 0.1), carried=lambda world, by: world[:2] + by)

        def meets(asked: Any, out: float, _: Any, way: tuple[float, float]) -> int | None:
            self.assertEqual((asked, round(out, 9)), ("ready", 0.1))
            return None if way[1] > 0.15 else int(way[1] < self.NEEDS[way[0]] - 1e-9)

        def skinned(asked: Any, parts: Any, some: Any, out: float, jobs: int) -> tuple[dict[str, Any], list[int]]:
            self.dressed.append((asked, parts, some, out, jobs))
            return {"said": len(self.dressed)}, [len(self.dressed)] * len(some)

        with (
            legs.small(),
            mock.patch.multiple(tool, PACE=PACE, LIFTS=tuple(self.NEEDS), OUTS=(0.0, 0.1, 0.15), FINE=0.01),
            mock.patch.object(tool, "meets", side_effect=meets),
            mock.patch.object(tool, "skinned", side_effect=skinned),
            mock.patch.object(tool.worn, "ready", return_value="ready"),
            mock.patch.object(fell, "walked", side_effect=walk),
        ):
            return tool.study(ready(), TABLES, film, one, "parts", pair.bones(), 1, pair.WHO, legs.FEET)  # type: ignore[arg-type]

    @functools.cached_property
    def whole(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return self.study(held())

    def test_the_search_the_choice_and_the_walks_are_one(self) -> None:
        found, poses = self.whole
        self.assertEqual(found["searched"]["fine_m"], 0.01)
        first, second = found["searched"]["rows"]
        self.assertEqual((first["lift_m"], first["least_m"]), (0.15, 0.11))
        self.assertEqual(first["meets"], [[0.0, 1], [0.1, 1], [0.11, 0], [0.12, 0], [0.13, 0], [0.14, 0], [0.15, 0]])
        self.assertEqual((second["lift_m"], second["least_m"], second["meets"][3:6]), (0.2, 0.13, [[0.12, 1], [0.13, 0], [0.14, 0]]))
        # 0.11 out is nearer than 0.13 out and 0.05 farther up.
        self.assertEqual((found["chosen"]["lift_m"], round(found["chosen"]["out_m"], 9)), (0.15, 0.12))
        shares = found["chosen"]["in_hip_heights"]
        self.assertEqual((found["chosen"]["hip_height_m"], shares[WAS]), (2.0, {"lift": 0.075, "out": 0.0}))
        np.testing.assert_allclose([shares[name][way] for name in (NOW, HIGH) for way in ("lift", "out")], [0.075, 0.06, 0.1, 0.07])
        for name, up, out in ((WAS, 0.15, 0.0), (NOW, 0.15, 0.11 + 0.01), (HIGH, 0.2, 0.13 + 0.01)):
            with self.subTest(walk=name):
                told, pose = walked(up, out)
                self.assertEqual((found["walks"][name]["lift_m"], found["walks"][name]["out_m"]), (up, out))
                for key in ("asked", "found", "off_target_m", "quickest", "joints"):
                    self.assertEqual(found["walks"][name][key], told[key])
                np.testing.assert_array_equal(poses[f"{name}.world"], pose["world"])
        self.assertLess(found["walks"][WAS]["off_m"], 1e-9)
        self.assertNotIn("off_m", found["walks"][NOW])

    def test_the_press_and_the_crossings_are_the_strides_own(self) -> None:
        found, poses = self.whole
        self.assertEqual(found["walks"][NOW]["felt"]["of"], 21)
        for name in (WAS, NOW, HIGH):
            span = slice(*poses[f"{name}.stride"])
            off = np.abs(poses[f"{name}.felt"][span.start - 1 : span.stop - 1] - poses[f"{name}.pressed"][span])
            np.testing.assert_allclose(found["walks"][name]["felt"]["off_aside_m"], [np.median(off[:, 1]), off[:, 1].max()])
            with pair.named():
                self.assertEqual(found["walks"][name]["crossing"], tool.crossed(pair.bones(), held(), poses[f"{name}.world"][span], ORDER, 1, pair.WHO))
        self.assertNotEqual(found["walks"][WAS]["felt"], found["walks"][NOW]["felt"])

    def test_the_skin_is_asked_every_frame_of_each_stride_and_the_bones_every_third(self) -> None:
        found, poses = self.study(held())
        self.assertEqual(found["skin"], {WAS: {"said": 1}, NOW: {"said": 2}, HIGH: {"said": 3}})
        for name, (asked, parts, some, out, jobs) in zip((WAS, NOW, HIGH), self.dressed, strict=True):
            worlds = poses[f"{name}.world"][slice(*poses[f"{name}.stride"])]
            self.assertEqual((asked, parts, round(out, 9), jobs, len(some)), ("ready", "parts", 0.1, 1, len(worlds)))
            self.assertEqual([whole for _, _, whole in some], [k % 3 == 0 for k in range(21)])
            for (world, both, _), real in zip(some, worlds, strict=True):
                np.testing.assert_array_equal(world, real)
                np.testing.assert_allclose(both, [real[:2], real[:2] + 0.1])
        np.testing.assert_allclose(poses[f"{NOW}.carried"], poses[f"{NOW}.world"][:, :2] + 0.1)
        self.assertAlmostEqual(float(poses["out"]), 0.1)
        self.assertEqual([poses[f"{name}.feet"] for name in (WAS, NOW, HIGH)], [[1] * 21, [2] * 21, [3] * 21])

    def test_what_a_study_reads_beside_the_poses_goes_with_them(self) -> None:
        _, poses = self.whole
        film = held()
        for key in ("segments", "pelvis", "rest", "bones", "bone_segment", "parts", "hips", "shape.foot.corners"):
            np.testing.assert_array_equal(poses[key], film[key])
        self.assertNotIn("quickest.world", poses)
        self.assertEqual(poses["walks"].tolist(), [WAS, NOW, HIGH])
        self.assertEqual(str(poses["marked"]), clear.marked(poses, [WAS, NOW, HIGH]))

    def test_a_walk_that_is_not_the_saved_one_and_one_that_loses_a_foot_are_refused(self) -> None:
        film = held()
        moved = np.array(film[f"{tool.IN_USE.name}.world"])
        moved[7, 2, 1, 3] += 1e-3
        with self.assertRaisesRegex(SystemExit, "not walked as it was saved: a bone is 0.001 m away"):
            self.study({**film, f"{tool.IN_USE.name}.world": moved})

        def losing(job: Any) -> Any:
            told, pose = once(job)
            return ({**told, "gave_out": "a step"}, {}) if job[3].out_m else (told, pose)

        with self.assertRaisesRegex(SystemExit, "does not reach in the whole walk"):
            self.study(film, losing)


class Ran(unittest.TestCase):
    """The tool from its files to its table and back."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.adult, cls.film = boxes.bellied(), boxes.film()
        raw = worn.hung(cls.adult, cls.film, cls.film, go.NAMES[go.WAS])
        cls.done = {**rounded.rounded_by(cls.adult, raw), "study_sha256": np.array("made up")}
        cls.points = before.rounded(raw, cls.done).points * [1.0, 1.0, 0.9]
        cls.film["marked"] = np.array(clear.marked(cls.film, [str(name) for name in cls.film["walks"]]))
        mark = str(cls.film["marked"])
        cls.mended = {"points": cls.points, "marked": cls.film["marked"], "study_sha256": np.array("made up")}
        for name, one in (("adult", cls.adult), ("round", cls.done), ("poses", cls.film), ("mended", cls.mended), ("shapes", {"leg.one": np.ones(2)})):
            np.savez(cls.folder / f"{name}.npz", **one)
        cls.fell = {"version": "v24", "source": {"poses_sha256": mark}}
        cls.room = {"version": "v27", "source": {"poses_sha256": mark, "adult": {"sha256": "made up"}}}
        frames = {"feet": 3}
        cls.poses = {f"{WAS}.world": np.zeros((9, 1)), f"{WAS}.stride": np.array([1, 8]), "marked": np.array("the new poses' mark")}
        cls.found = {
            "chosen": {"lift_m": 0.3, "out_m": 0.123456789},
            "walks": {WAS: {"off_m": 1e-9, "asked": 9}, NOW: {"asked": 9}},
            "skin": {WAS: {"meets": {"set_out": frames}}, NOW: {"meets": {"set_out": {"feet": 1}}}},
        }

    def ran(self, *more: str, found: Any = None, fell_table: Any = None, room_table: Any = None) -> str:
        for name, one in (("fell", fell_table or self.fell), ("room", room_table or self.room)):
            (self.folder / f"{name}.json").write_text(json.dumps(one), encoding="utf-8")
        files = {"leg": "leg.zip", "bird": "bird.zip", "steps": "steps.zip", "shapes": "shapes.npz", "adult": "adult.npz", "round": "round.npz", "mended": "mended.npz", "poses": "poses.npz", "out": "out/pass.json", "film": "made/pass.npz"}
        said = io.StringIO()
        with (
            mock.patch.object(tool, "FELL", self.folder / "fell.json"),
            mock.patch.object(tool.room, "OUT", self.folder / "room.json"),
            mock.patch.object(tool, "joints", return_value=pair.FILED) as joints,
            mock.patch.object(tool.bones_hip_walk, "shaped", return_value=pair.MODEL) as shaped,
            mock.patch.object(tool.bones_balance, "scales", return_value="weighed"),
            mock.patch.object(tool.let_out, "leaned", return_value={tool.let_out.OWN: "leaning"}),
            mock.patch.object(tool.let_out, "readied", side_effect=lambda one, lean: (one, lean)),
            mock.patch.object(tool.bird, "opened", side_effect=lambda path: ("bird", path.name)),
            mock.patch.object(tool.gator, "opened", side_effect=lambda path: (("steps", path.name), "whole", None)),
            mock.patch.object(tool, "living", side_effect=lambda *how: {"told of": [str(one) for one in how]}),
            mock.patch.object(tool, "study", side_effect=lambda *_: (copy.deepcopy(found or self.found), dict(self.poses))) as studied,
            contextlib.redirect_stdout(said),
        ):
            tool.main([*(f"--{name}={self.folder / file}" for name, file in files.items()), "--jobs=1", *more])
        self.assertEqual(joints.call_args.args[0], self.folder / "leg.zip")
        self.assertGreater(shaped.call_args.args[1], 0.3)
        self.asked = studied.call_args.args
        return said.getvalue()

    def test_it_writes_what_it_finds_agrees_with_it_and_sees_a_change(self) -> None:
        self.assertIn("the feet met in 3 of 7 frames and now meet in 1, with the foot lifted 30 cm and carried 12 cm out", self.ran())
        w, tables, film, one, parts, shapes, jobs = self.asked
        self.assertEqual((w, jobs, parts.tail), (("weighed", "leaning"), 1, boxes.TAIL))
        self.assertEqual(list(tables), ["stood", "walked", "joined", "fell", "room"])
        self.assertEqual((tables["fell"], tables["room"]), (self.fell, self.room))
        np.testing.assert_array_equal(film["rest"], self.film["rest"])
        # The skin is the mended one, hung as the rounded one is.
        np.testing.assert_array_equal(one.points, self.points)
        np.testing.assert_array_equal(shapes["leg.one"], np.ones(2))
        self.assertIn("rest", shapes)
        text = (self.folder / "out" / "pass.json").read_text(encoding="utf-8")
        table = json.loads(text)
        self.assertEqual((table["version"], table["about"]), ("bones-v28", tool.ABOUT))
        self.assertEqual(table["living"], {"told of": ["('bird', 'bird.zip')", "('steps', 'steps.zip')", "whole"]})
        for key in self.found:
            self.assertEqual(table[key], json.loads(dump(tidy(self.found[key], tool.WRITTEN))))
        self.assertEqual(table["chosen"]["out_m"], 0.123457)
        source = table["source"]
        self.assertEqual((source["poses_sha256"], source["adult"], source["bird"], source["alligator"]), ("the new poses' mark", {"sha256": "made up"}, tool.bird.SOURCE, tool.gator.SOURCE))
        self.assertEqual((source["tables"]["fell"], source["tables"]["room"], list(source["tables"])), ("v24", "v27", list(tables)))
        self.assertEqual(sorted(source["leg"]), ["bytes", "doi", "file", "licence", "paper", "sha256", "what"])
        with np.load(self.folder / "made" / "pass.npz", allow_pickle=False) as kept:
            self.assertEqual(set(kept.files), set(self.poses))
        (self.folder / "made" / "pass.npz").unlink()

        self.assertIn("agrees with", self.ran("--verify"))
        self.assertFalse((self.folder / "made" / "pass.npz").exists())
        self.assertEqual((self.folder / "out" / "pass.json").read_text(encoding="utf-8"), text)
        # The last digit a bone is off by and the poses' mark differ from one machine to the next. What is told does not.
        other = copy.deepcopy(self.found)
        other["walks"][WAS]["off_m"] = 1e-3
        with mock.patch.dict(self.poses, {"marked": np.array("another")}):
            self.assertIn("agrees with", self.ran("--verify", found=other))
        other["chosen"]["out_m"] += 1e-3
        with self.assertRaisesRegex(SystemExit, "not what was found: chosen.out_m"):
            self.ran("--verify", found=other)

    def test_what_was_made_from_other_files_is_refused(self) -> None:
        elsewhere = {"poses_sha256": "other"}
        with self.assertRaisesRegex(SystemExit, "not the ones the saved tables"):
            self.ran(fell_table={**self.fell, "source": elsewhere})
        with self.assertRaisesRegex(SystemExit, "not the ones the saved tables"):
            self.ran(room_table={**self.room, "source": {**self.room["source"], **elsewhere}})
        with self.assertRaisesRegex(SystemExit, "not the one Bones V27 mended"):
            self.ran(room_table={**self.room, "source": {**self.room["source"], "adult": {"sha256": "other"}}})
        for name, key, said in (("poses", "marked", "not the ones"), ("mended", "marked", "not the ones"), ("adult", "study_sha256", "not the one Bones"), ("round", "study_sha256", "not the one Bones"), ("mended", "study_sha256", "not the one Bones")):
            path = self.folder / f"{name}.npz"
            whole = path.read_bytes()
            np.savez(path, **{**tool.walks.held(path), key: np.array("other")})
            try:
                with self.subTest(file=name, what=key), self.assertRaisesRegex(SystemExit, said):
                    self.ran()
            finally:
                path.write_bytes(whole)


if __name__ == "__main__":
    unittest.main()
