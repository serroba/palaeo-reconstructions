"""About which point a made-up foot turns, a made-up leg stood on another point, and what the tool makes of made-up deposits."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from dataclasses import astuple, replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_far as farther
import bones_few as told
import bones_gator as gator
import bones_kin as related
import bones_roll as tool
import test_bones_bird as made_bird
import test_bones_gator as made_gator
from bones import few, kin, legs, osim, roll, simm
from bones.kin import Relative
from bones.legs import ALLIGATOR
from bones.recorded import Asked, answered
from bones_roll import CUT, HIGH, LINE, LOW, OWN, ROLLS, SIZED, TOES, Still
from test_bones_far import alike, boned
from test_bones_few import WALK, WAY
from test_bones_kin import FAMILY, LARGER, LARGEST, MID, SMALL, stepped

GAITS = {gator.WHOLE: (0.5, 0.6), "al05f07": (0.8, 0.5), "al07f01": (0.6, 0.5), "al10f04": (0.8, 0.5)}
WIDE = {name: (-120.0, 120.0) for name in ALLIGATOR.joints} | {ALLIGATOR.knee: (5.0, 130.0)}


def rolling(angles: Any, by: float, at: tuple[float, float, float] = (0.3, 0.02, -0.1)) -> tuple[np.ndarray, np.ndarray]:
    """A foot whose heel is lifted by so many degrees about a point so far ahead of the one it is told by."""
    turns = np.radians(np.asarray(angles, dtype=float))
    ahead = np.stack([np.cos(turns), -np.sin(turns), 0.0 * turns], axis=1)
    return ahead, np.asarray(at) - by * ahead


class Point(unittest.TestCase):
    def test_a_place_far_off_does_not_draw_the_middle_away(self) -> None:
        at = np.array([[1.0, 2.0, 3.0]] * 5 + [[5.0, 2.0, 0.0]] * 2)
        spot, away = roll.middle(at)
        np.testing.assert_allclose(spot, [1.0, 2.0, 3.0], atol=1e-3)
        np.testing.assert_allclose(away, [0.0] * 5 + [5.0] * 2, atol=1e-3)
        # Of three corners alike it is their middle.
        corners = np.array([[math.cos(a), 0.0, math.sin(a)] for a in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)])
        np.testing.assert_allclose(roll.middle(corners)[0], [0.0, 0.0, 0.0], atol=1e-9)

    def test_the_stillest_point_is_the_one_a_foot_turns_about(self) -> None:
        for by in (0.12, -0.08, 0.0):
            got, miss = roll.stillest(*rolling(range(0, 60, 5), by), -0.3, 0.5)
            self.assertAlmostEqual(got, by, places=6)
            self.assertLess(miss, 1e-6)

    def test_a_foot_that_leaves_the_ground_at_the_end_does_not_move_it(self) -> None:
        ahead, places = rolling(range(0, 60, 4), 0.12)
        places[-2:] += [[0.05, 0.1, 0.0], [0.15, 0.3, 0.0]]
        got, miss = roll.stillest(ahead, places, -0.3, 0.5)
        self.assertAlmostEqual(got, 0.12, delta=0.005)
        # The two that left are 0.112 and 0.335 off, of fifteen.
        self.assertAlmostEqual(miss, (math.hypot(0.05, 0.1) + math.hypot(0.15, 0.3)) / 15, delta=2e-3)

    def test_no_point_is_looked_for_outside_the_two_ends(self) -> None:
        got, miss = roll.stillest(*rolling(range(0, 60, 5), 0.4), -0.1, 0.2, 31)
        self.assertAlmostEqual(got, 0.2)
        self.assertGreater(miss, 0.01)


class Deposits(unittest.TestCase):
    """Real models' layout, on made-up deposits."""

    where: Any
    sources: Any
    walks: list[told.Walk]
    birds: list[told.Walk]

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.where = Path(folder.name)
        made_bird.archived(cls.where / "bird.zip")
        made_gator.deposit(cls.where / "first.zip")
        with zipfile.ZipFile(cls.where / "first.zip") as was, zipfile.ZipFile(cls.where / "steps.zip", "w") as now:
            for name in was.namelist():
                now.writestr(name, was.read(name))
            now.writestr(f"{gator.FOLDER}/osim/Deinosuchus_X_hind_scaled.osim", made_gator.written(4.0, 9.0))
        cls.sources = {}
        for tooled, file in ((bird, "bird.zip"), (gator, "steps.zip")):
            data = (cls.where / file).read_bytes()
            cls.sources[tooled] = {**tooled.SOURCE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with mock.patch.object(bird, "SOURCE", cls.sources[bird]), mock.patch.object(gator, "SOURCE", cls.sources[gator]), mock.patch.multiple(told, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5):
            steps, whole, cls.shapes = gator.opened(cls.where / "steps.zip")
            cls.whole = whole
            cls.walks = told.alligators(steps, whole, GAITS)
            cls.birds = told.birds(bird.opened(cls.where / "bird.zip"))

    shapes: Any
    whole: Any

    def test_both_lines_feet_are_found_and_stood_on_another_point(self) -> None:
        by = np.array([0.03, 0.01, -0.02])
        for walk in (self.walks[0], *self.birds[:2]):
            foot = roll.foot_of(walk.model, walk.leg)
            self.assertEqual(foot, gator.FOOT if walk.leg is self.walks[0].leg else f"{walk.name.rsplit('.', 1)[1].capitalize()}_pes")
            point, ways = roll.stood(walk.model, walk.leg)
            np.testing.assert_allclose(ways.T @ ways, np.eye(3), atol=1e-12)
            now = roll.about(walk.model, walk.leg, by)
            there, still_ways = roll.stood(now, walk.leg)
            np.testing.assert_allclose(there, point + ways @ by, atol=1e-12)
            np.testing.assert_allclose(still_ways, ways, atol=1e-12)
            # Only the ground is moved: with every joint turned some, each bone is where it was.
            turned = {name: 0.3 for name in walk.model.coordinates}
            was, is_ = (simm.placed(legs.wide(model), turned, walk.leg.body) for model in (walk.model, now))
            for bone in walk.leg.bones:
                np.testing.assert_allclose(is_[bone], was[bone], atol=1e-12)
            self.assertGreater(np.linalg.norm(is_[walk.leg.ground][:3, 3] - was[walk.leg.ground][:3, 3]), 0.01)

    def test_a_flat_foots_ways_are_told_in_the_foot(self) -> None:
        walk, at = self.walks[0], np.eye(4)
        at[:3, :3], at[:3, 3] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [1.0, 2.0, 3.0]
        with mock.patch.object(simm, "placed", lambda model, values, root: {walk.leg.ground: at}):
            point, ways = roll.stood(walk.model, walk.leg)
        # The first way is the ground's own first one, seen from the foot.
        np.testing.assert_array_equal(point, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(ways[:, 0], [0.0, 1.0, 0.0])

    def test_a_foot_that_is_not_where_it_was_asked_is_refused(self) -> None:
        walk = self.walks[0]
        right = roll.stood(walk.model, walk.leg)
        with mock.patch.object(roll, "stood", lambda model, leg: right), self.assertRaisesRegex(ValueError, "not stood on the point"):
            roll.about(walk.model, walk.leg, np.array([0.1, 0.0, 0.0]))

    def test_a_walk_told_by_another_point_is_the_same_walk(self) -> None:
        for walk in (*self.walks, *self.birds):
            ahead, places = tool.footed(walk)
            np.testing.assert_allclose(places, walk.joints[:, 3] @ walk.axes, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(ahead, axis=1), 1.0, atol=1e-9)
            now = tool.rolled(walk, 0.1)
            np.testing.assert_array_equal(now.joints[:, :3], walk.joints[:, :3])
            np.testing.assert_array_equal(now.angles, walk.angles)
            np.testing.assert_allclose(now.along[1] - walk.along[1], 0.1 * kin.reach(walk.joints) * ahead, atol=1e-6)
            np.testing.assert_array_equal(now.ground[:, :3, 3], now.joints[:, 3])
            np.testing.assert_array_equal(now.ground[:, :3, :3], walk.ground[:, :3, :3])
            # The recorded angles still put the ground of the model where the foot's new point is.
            free = legs.wide(now.model)
            for k in (0, len(now.body) - 1):
                world = now.body[k] @ simm.placed(free, dict(zip(now.leg.joints, map(float, now.angles[k]), strict=True)), now.leg.body)[now.leg.ground]
                np.testing.assert_allclose(world[:3, 3], now.joints[k, 3], atol=1e-6)
            np.testing.assert_allclose(tool.rolled(walk, 0.0).joints, walk.joints, atol=1e-6)

    def test_the_rule_stands_a_foot_on_its_new_point(self) -> None:
        walk = tool.rolled(replace(self.walks[0], model=osim.ranged(self.walks[0].model, WIDE)), 0.1)
        got = answered(Asked(walk.leg, walk.model, walk.body[4], walk.ground[4], leans=(told.LEAN,)))[told.LEAN]
        self.assertTrue(np.isfinite(got).all())
        np.testing.assert_allclose(got[9:12], walk.joints[4, 3], atol=1e-4 * kin.reach(walk.joints))

    def test_how_low_a_foot_goes(self) -> None:
        walk = self.walks[0]
        points = np.array([[0.0, 0.0, 0.0], [0.1, -0.3, 0.2], [0.1, 0.4, 0.0]])
        got = tool.sunk(walk, walk.angles[:3], walk.body[:3], points)
        free = legs.wide(walk.model)
        for k in range(3):
            foot = walk.body[k] @ simm.placed(free, dict(zip(walk.leg.joints, map(float, walk.angles[k]), strict=True)), walk.leg.body)[gator.FOOT]
            self.assertAlmostEqual(got[k], min(float(foot[1, :3] @ one + foot[1, 3]) for one in points))

    def test_a_step_with_its_swing(self) -> None:
        walk = replace(next(one for one in self.walks if one.kind != "alligator"), down=np.array([False] * 2 + [True] * 7))
        self.assertEqual(len(walk.body), 9)
        points, long = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.0]]), kin.reach(walk.joints)
        # The moment at which the leg does not reach is the one at which the foot is lowest.
        least = 2 + int(np.argmin(tool.sunk(walk, walk.angles, walk.body, points)[2:]))
        lost = np.array([np.arange(9) == least])
        rows = [{"x": np.concatenate([walk.joints[k].ravel(), walk.angles[k]])} for k in range(9)]
        # The rule has the recorded pose, but for the body, which it has a tenth of a leg lower.
        lower = walk.body - np.array([[0, 0, 0, 0], [0, 0, 0, 0.1 * long], [0, 0, 0, 0], [0, 0, 0, 0]])
        seen: list[Any] = []

        def played(one: Any, moments: Any, jobs: int, ways: Any, tell: Any) -> Any:
            seen.append((one, len(moments), ways, tell.args[0]))
            return [{ways[0]: row["x"]} for row in rows], {ways[0]: lower}, lost

        with mock.patch.object(told, "played", played):
            got, poses, bodies, gone = tool.stepped(walk, {TOES: (walk, WALK), ROLLS: (walk, MID)}, points, 1)
        self.assertEqual([(one[1:]) for one in seen], [(9, (TOES,), {TOES: WALK}), (9, (ROLLS,), {ROLLS: MID})])
        low = tool.sunk(walk, walk.angles, walk.body, points)[2:]
        rests = float(np.median(low[:3]))
        self.assertAlmostEqual(got["recorded"]["under"], (rests - low.min()) / long)
        there = np.delete(low, least - 2)
        self.assertGreater(there.min(), low.min())
        self.assertAlmostEqual(got[ROLLS]["under"], (rests - there.min()) / long + 0.1)
        self.assertEqual((got["moments"], got[TOES]["not_found"], got[TOES]["down"]), (9, 1, 0.0))
        self.assertAlmostEqual(got[TOES]["quickest"], got["recorded"]["quickest"])
        self.assertAlmostEqual(got["recorded"]["quickest"], farther.quickest(walk.joints, False))
        self.assertEqual((set(poses), gone.shape), ({TOES, ROLLS}, (2, 9)))
        np.testing.assert_array_equal(bodies[ROLLS], lower)

    def test_the_enlarged_leg_with_either_foot(self) -> None:
        with mock.patch.object(farther, "SCALED", "Deinosuchus_X"):
            animal = farther.enlarged(self.where / "steps.zip", WIDE)
        now = tool.stood_on(animal, 0.03)
        leg = animal.bones.leg
        was, is_ = (roll.stood(one.bones.model, leg) for one in (animal, now))
        np.testing.assert_allclose(is_[0] - was[0], 0.03 * animal.reach * was[1][:, 0], atol=1e-12)
        family = [Relative(name, long, (replace(MID, hip=0.5 + 0.5 * long, stride=1.0, aside=0.1, ahead=0.05, down=0.75),)) for name, long in (("a", 0.05), ("b", 0.1), ("c", 0.2))]
        lifted, seen = replace(MID, lift=0.07, out=-0.01), []

        def each(do: Any, jobs: Any, at_once: int) -> list[float]:
            self.assertIs(do, farther.longest)
            seen.extend(jobs)
            return [0.8, 1.4, 0.3]

        real, asked = farther.strided, []

        def strided(bones: Any, numbers: Any, count: int, jobs: int) -> np.ndarray:
            asked.append(numbers)
            rows = real(bones, numbers, count, jobs)
            if len(asked) == 2:
                rows[1], rows[7] = np.nan, np.nan
            return rows

        with mock.patch.object(tool, "each", each), mock.patch.object(farther, "strided", strided), mock.patch.object(farther, "MOMENTS", 8):
            got = tool.enlarged(now, family, lifted, 1)
        long = animal.reach
        self.assertEqual([round(job[1].hip / long, 6) for job in seen], [round(got[way]["hip"], 6) for way in (LOW, HIGH, LINE)])
        self.assertAlmostEqual(got[LOW]["hip"], 0.55)
        self.assertAlmostEqual(got[HIGH]["hip"], 0.6)
        self.assertTrue(all(job[0] is now.bones and job[2] == long for job in seen))
        # The first is cut to its reach, the second takes the others' stride, and the third is not posed.
        self.assertEqual([got[way]["longest"] for way in (LOW, HIGH, LINE)], [0.8, 1.4, 0.3])
        self.assertAlmostEqual(got[LOW]["stride_m"], 0.8 * long)
        self.assertAlmostEqual(got[HIGH]["stride"], 1.0)
        self.assertAlmostEqual(got[HIGH]["hip_m"], 0.6 * long)
        self.assertNotIn("knee", got[LINE])
        self.assertEqual([(one.lift, one.out) for one in asked], [(0.07 * long, -0.01 * long)] * 2)
        self.assertEqual([(got[way]["lost_down"], got[way]["lost_air"]) for way in (LOW, HIGH)], [(0, 0), (1, 1)])
        rows = real(now.bones, asked[0], 8, 1)
        self.assertAlmostEqual(got[LOW]["knee"], rows[3, 13])
        self.assertAlmostEqual(got[LOW]["thigh"], farther.plumb(rows[3, 3:6] - rows[3, :3])[0])
        self.assertAlmostEqual(got[LOW]["under_m"], farther.under(now, farther.carried(now, asked[0], rows)["right"], np.array([True] * 6 + [False] * 2)))
        rows = np.delete(real(now.bones, asked[1], 8, 1)[:6], 1, axis=0)
        self.assertAlmostEqual(got[HIGH]["under_m"], farther.under(now, farther.carried(now, asked[1], rows)["right"], np.ones(5, dtype=bool)))

    def test_the_whole_tool_and_its_verify(self) -> None:
        where, longs = self.where, {}
        for walk in self.walks:
            longs[walk.animal] = kin.reach(walk.joints)
        calls: list[Any] = []

        def quick(do: Any, jobs: Any, at_once: int) -> list[Any]:
            self.assertIs(do, farther.longest)
            calls.append(jobs)
            return [1.6 - numbers.hip / reach for _, numbers, reach in jobs]

        def told_by(walkers: Any, those: Any, by: float) -> Any:
            rows = [replace(walk, name=f"{walk.name}@{by:.3f}") for walk in walkers]
            return rows, [Relative(name, long, (replace(MID, hip=0.4 + long + by, stride=1.0 + 0.1 * n, aside=0.1, ahead=0.0, down=0.75),)) for n, (name, long) in enumerate(those.items())]

        kneed_of: list[Any] = []

        def kneed(rows: Any, sayings: Any, jobs: int) -> Any:
            kneed_of.append((rows, sayings))
            knee = 0.3 if "@0.000" in rows[0].name else 0.2
            return {way: {"knee": knee, "animals": dict.fromkeys({row.animal for row in rows}, knee), "not_found": 0} for way in sayings[0]}

        big: list[Any] = []

        def enlarged(animal: Any, relatives: Any, lifted: Any, jobs: int) -> Any:
            big.append((animal, relatives, lifted))
            return {way: {"stride_m": 1.5 + n} for n, way in enumerate((LOW, HIGH, LINE))}

        stills = {"al05": 0.12, "al07": 0.05, "al10": 0.07}

        def still(walk: told.Walk) -> Still:
            return Still(stills.get(walk.animal, 0.01), 0.02, 0.03)

        def played(walk: told.Walk, moments: Any, jobs: int, ways: Any, tell: Any) -> Any:
            count = len(moments)
            drawn.append((walk, tell.args[0]))
            return [{ways[0]: np.concatenate([walk.joints[k].ravel(), walk.angles[k]])} for k in moments], {ways[0]: walk.body}, np.zeros((1, count), dtype=bool)

        drawn: list[Any] = []
        args = ["--bird", str(where / "bird.zip"), "--steps", str(where / "steps.zip"), "--out", str(where / "out" / "roll.json"), "--film", str(where / "film" / "one.npz"), "--jobs", "1"]
        said = io.StringIO()
        with (
            mock.patch.object(bird, "SOURCE", self.sources[bird]), mock.patch.object(gator, "SOURCE", self.sources[gator]), mock.patch.object(farther, "SCALED", "Deinosuchus_X"),
            mock.patch.multiple(told, gaited=lambda path: GAITS, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5, played=played), mock.patch.object(gator, "ranges", lambda steps, but: WIDE),
            mock.patch.multiple(tool, each=quick, told_by=told_by, kneed=kneed, enlarged=enlarged, still=still, where=lambda *told: {"alligator": {"0.00": 0.3}}), contextlib.redirect_stdout(said),
        ):  # fmt: skip
            tool.main(args)
            self.assertEqual((len(calls), len(kneed_of), len(big), len(drawn)), (1, 2, 2, 2))
            tool.main([*args, "--verify"])
            self.assertIn("agrees with", said.getvalue())
            path = where / "out" / "roll.json"
            table = json.loads(path.read_text())
            self.assertEqual((table["version"], table["source"]), ("bones-v34", {"bird": self.sources[bird], "alligator": self.sources[gator]}))
            order = sorted(longs, key=lambda name: longs[name])
            self.assertEqual(list(table["point"]), [*order, "tinamou.walk", "tinamou.run", "middle"])
            self.assertEqual((table["point"]["middle"], table["point"]["al05"]), (0.07, {"ahead": 0.12, "strays": 0.02, "base_strays": 0.03}))
            # Each is told by the middle one of the other two, never by its own.
            by = {"al05": 0.06, "al07": 0.095, "al10": 0.085}
            rows, sayings = kneed_of[1]
            self.assertEqual([row.name.split("@")[1] for row in rows], [f"{by[row.animal]:.3f}" for row in rows])
            self.assertEqual({row.name.split("@")[1] for row in kneed_of[0][0]}, {"0.000"})
            for row, saying in zip(rows, sayings, strict=True):
                _, family = told_by([], {name: longs[name] for name in order}, by[row.animal])
                guess = kin.guessed([one for one in family if one.name != row.animal], longs[row.animal])
                alike(saying[SIZED], guess)
                alike(saying[OWN], row.numbers)
                most = (1.6 - guess.hip / longs[row.animal]) * longs[row.animal]
                self.assertAlmostEqual(saying[CUT].stride, min(guess.stride, most))
            self.assertTrue(any(one[CUT] != one[SIZED] for one in sayings))
            self.assertEqual(table["knee"]["nearer"], {SIZED: 3, CUT: 3, OWN: 3})
            one = table["stride"]["al07"]
            self.assertAlmostEqual(one["took"], 1.0 + 0.1 * order.index("al07"))
            self.assertAlmostEqual(one[ROLLS]["own"], 1.6 - (0.4 + longs["al07"] + by["al07"]), places=3)
            self.assertAlmostEqual(one[TOES]["own"], 1.6 - (0.4 + longs["al07"]), places=3)
            self.assertNotEqual(one[TOES]["own"], one[TOES]["kin"])
            # The enlarged leg is stood on all the animals' middle point, with their numbers by it and the one swing's own lift by it.
            leg = big[0][0].bones.leg
            apart = roll.stood(big[1][0].bones.model, leg)[0] - roll.stood(big[0][0].bones.model, leg)[0]
            self.assertAlmostEqual(float(np.linalg.norm(apart)), 0.07 * big[0][0].reach)
            self.assertAlmostEqual(big[1][1][0].walks[0].hip - big[0][1][0].walks[0].hip, 0.07)
            swung = next(walk for walk in self.walks if walk.kind != "alligator")
            for (_, _, lifted), far in zip(big[:2], (0.0, 0.07), strict=True):
                self.assertAlmostEqual(lifted.lift, tool.rolled(swung, far).numbers.lift / kin.reach(swung.joints))
            # The step that is drawn is told the others' walks by the others' point, and its own lift by the same.
            for (walk, tells), foot, far in zip(drawn[:2], (TOES, ROLLS), (0.0, by["al05"]), strict=True):
                np.testing.assert_allclose(walk.joints, tool.rolled(swung, far).joints)
                _, family = told_by([], {name: longs[name] for name in order}, far)
                guess = kin.guessed([one for one in family if one.name != "al05"], longs["al05"])
                self.assertEqual(tells[foot], replace(guess, lift=walk.numbers.lift, out=walk.numbers.out))
            self.assertEqual((table["step"]["leg"], table["step"]["moments"], table["deinosuchus"]["moments"]), (swung.name, 9, farther.MOMENTS))
            self.assertAlmostEqual(table["deinosuchus"]["leg_m"], big[0][0].reach, places=3)
            with np.load(where / "film" / "one.npz") as film:
                self.assertEqual((film["lost"].shape, film["down"].shape), ((2, 9), (9,)))
                np.testing.assert_allclose(film[f"{ROLLS}.joints"], drawn[1][0].joints)
                np.testing.assert_allclose(film[f"{TOES}.joints"], drawn[0][0].joints)
            table["knee"][ROLLS][CUT]["knee"] += 0.02
            path.write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found: .*rolls.*cut"):
                tool.main([*args, "--verify"])


class Sums(unittest.TestCase):
    def test_a_foots_point_is_the_middle_of_its_times_down(self) -> None:
        # Down for thirty moments, up, down for thirty more, up, and down for four, which are too few.
        walk = stepped("a", 1.0, count=104)
        self.assertEqual([(on, last - first) for on, first, last in few.spans(walk.down)], [(True, 30), (False, 20), (True, 30), (False, 20), (True, 4)])
        long = kin.reach(walk.joints)
        ahead, places = np.zeros((104, 3)), np.zeros((104, 3))
        for first, by, last in ((0, 0.1, 30), (50, 0.2, 80), (100, 0.4, 104)):
            ahead[first:last], at = rolling(np.linspace(0.0, 50.0, last - first), by * long)
            places[first:last] = at
        with mock.patch.object(tool, "footed", lambda one: (ahead, places)):
            got = tool.still(walk)
            self.assertAlmostEqual(got.ahead, 0.15, places=6)
            self.assertLess(got.strays, 1e-6)
            misses = [float(roll.middle(places[first:last] / long)[1].mean()) for first, last in ((0, 30), (50, 80))]
            self.assertAlmostEqual(got.base_strays, sum(misses) / 2)
            with self.assertRaisesRegex(SystemExit, "a.104: the foot is not down for long enough"):
                tool.still(replace(walk, down=np.zeros(104, dtype=bool)))

    def test_an_animal_is_told_by_the_others_point(self) -> None:
        points = {name: Still(by, 0.0, 0.0) for name, by in (("a", 0.1), ("b", 0.2), ("c", 0.05), ("d", 0.4))}
        self.assertAlmostEqual(tool.others(points, "d"), 0.1)
        self.assertAlmostEqual(tool.others(points, "c"), 0.2)
        self.assertEqual(tool.middle([Still(0.1, 0.5, 3.0), Still(0.2, 0.7, 1.0), Still(0.9, 0.6, 2.0)]), Still(0.2, 0.6, 2.0))

    def test_every_walk_is_told_by_one_point_and_the_leg_is_as_long_as_before(self) -> None:
        walks = [stepped("small", 0.1), stepped("large", 0.4), stepped("small", 0.1)]
        longs = {name: kin.reach(next(one for one in walks if one.animal == name).joints) for name in ("small", "large")}

        def rolled(walk: told.Walk, by: float) -> told.Walk:
            joints = walk.joints.copy()
            # The foot's point by the ground's ways: ahead, and none of it up.
            joints[:, 3] += by * kin.reach(walk.joints) * WAY[:, 0]
            return replace(walk, joints=joints)

        with mock.patch.object(tool, "rolled", rolled):
            rows, family = tool.told_by(walks, longs, 0.1)
            _, plain = tool.told_by(walks, longs, 0.0)
        self.assertEqual([(one.name, one.reach, len(one.walks)) for one in family], [("small", longs["small"], 2), ("large", longs["large"], 1)])
        for one, was in zip(plain, related.related(walks), strict=True):
            self.assertEqual((one.name, one.reach), (was.name, was.reach))
            np.testing.assert_allclose([astuple(walk) for walk in one.walks], [astuple(walk) for walk in was.walks])
        for one, was in zip(family, plain, strict=True):
            self.assertAlmostEqual(one.walks[0].ahead - was.walks[0].ahead, 0.1)
            self.assertAlmostEqual(one.walks[0].stride, was.walks[0].stride)
        self.assertEqual([row.animal for row in rows], ["small", "large", "small"])

    def test_what_a_legs_reach_is_found_from(self) -> None:
        rows = [stepped("small", 0.1), stepped("larger", 0.2), stepped("largest", 0.4)]
        with mock.patch.object(farther, "bones_of", lambda walk: walk.animal):
            self.assertEqual(tool.longest(FAMILY, rows, "larger", SIZED), ("larger", kin.guessed([SMALL, LARGEST], 0.2), 0.2))
            self.assertEqual(tool.longest(FAMILY, rows, "larger", OWN), ("larger", MID.times(0.2), 0.2))

    def test_knees_count_each_animal_once(self) -> None:
        rows = [stepped("small", 0.1), *[stepped("large", 0.4)] * 3, stepped("last", 0.2)]
        sayings = [{SIZED: WALK, CUT: MID} for _ in rows]
        rule = {(n, way): 0.1 * (n + 1) + (0.01 if way == CUT else 0.0) for n in range(5) for way in (SIZED, CUT)}
        none = {(n, SIZED): 1.0 + n for n in range(5)}
        rule[0, CUT] = math.inf
        seen: list[Any] = []

        def asked(walkers: Any, those: Any) -> Any:
            seen.append((walkers, those))
            return ["job"], ["of"]

        with mock.patch.multiple(related, asked=asked, knees=lambda walkers, of, found: (rule, none, {key: int(key[1] == CUT) for key in rule})), mock.patch.object(tool, "each", lambda do, jobs, at_once: (do, jobs)):
            got = tool.kneed(rows, sayings, 3)
        self.assertEqual(seen, [(rows, sayings)])
        self.assertAlmostEqual(got[SIZED]["animals"]["large"], 0.3)
        self.assertAlmostEqual(got[SIZED]["knee"], 0.3)
        # By no rule the middle ones are one, three and five.
        self.assertAlmostEqual(got[SIZED]["none"], 3.0)
        self.assertNotIn("none", got[CUT])
        self.assertIsNone(got[CUT]["animals"]["small"])
        self.assertAlmostEqual(got[CUT]["knee"], 0.51)
        self.assertEqual((got[SIZED]["not_found"], got[CUT]["not_found"]), (0, 5))

    def test_a_knee_that_is_not_found_is_farther_off_than_any(self) -> None:
        def of(**knees: float | None) -> Any:
            return {SIZED: {"animals": knees}}

        self.assertEqual(tool.nearer({TOES: of(a=0.3, b=None, c=0.2, d=0.1, e=None), ROLLS: of(a=0.2, b=0.9, c=None, d=0.1, e=None)}, SIZED), 2)
        self.assertEqual(tool.nearer({TOES: of(a=None), ROLLS: of(a=0.9)}, SIZED), 1)

    def test_the_knees_are_found_for_every_point(self) -> None:
        walks = [stepped("small", 0.1), stepped("larger", 0.2), stepped("largest", 0.4)]
        birds = [replace(stepped("bird", 0.1), kind=f"tinamou.{gait}", name=f"{gait}.{side}") for gait in bird.GAITS for side in ("left", "right")]
        longs = {one.name: one.reach for one in FAMILY}
        seen: list[Any] = []

        def kneed(rows: Any, sayings: Any, jobs: int) -> Any:
            seen.append((rows, sayings))
            return {"told": {"knee": 0.01 * len(seen)}}

        with mock.patch.multiple(tool, kneed=kneed, told_by=lambda walkers, those, by: (walkers, [replace(one, walks=(one.walks[0].times(1.0 + by),)) for one in FAMILY]), rolled=lambda walk, by: replace(walk, stride=100.0 * (1.0 + by))):
            got = tool.where(walks, birds, longs, 1)
        self.assertEqual(tool.AHEAD, (-0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25))
        self.assertEqual((list(got), list(got["alligator"])), (["alligator", "tinamou.walk", "tinamou.run"], [f"{by:.2f}" for by in tool.AHEAD]))
        self.assertEqual((got["alligator"]["-0.05"], got["tinamou.walk"]["-0.05"], got["tinamou.run"]["-0.05"], got["alligator"]["0.00"]), (0.01, 0.02, 0.03, 0.04))
        rows, sayings = seen[9]
        self.assertEqual(sayings[1]["told"], kin.guessed([replace(one, walks=(one.walks[0].times(1.1),)) for one in (SMALL, LARGEST)], LARGER.reach))
        rows, sayings = seen[11]
        self.assertEqual(([row.name for row in rows], rows[0].stride), (["run.left", "run.right"], 100.0 * 1.1))
        alike(sayings[0]["told"], rows[0].numbers)

    def test_a_flat_foot_is_the_first_half_of_its_time_down(self) -> None:
        self.assertEqual(tool.flat(np.array([3.0, 1.0, 2.0, -9.0, -9.0, -9.0, -9.0])), 2.0)
        self.assertEqual(tool.flat(np.array([4.0])), 4.0)


class Same(unittest.TestCase):
    def test_a_leg_without_a_walk_is_told_the_same_point(self) -> None:
        bones = boned()
        animal = farther.Enlarged(bones, 0.8, 1.0, {}, {})
        with mock.patch.object(roll, "about", lambda model, leg, by: (model, leg, by.tolist())):
            self.assertEqual(tool.stood_on(animal, 0.25).bones.model, ("no model", bones.leg, [0.2, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
