"""How long a stride a leg can take, on a made-up leg, and what the tool makes of a made-up deposit."""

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
from collections.abc import Sequence
from dataclasses import astuple, replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_far as tool
import bones_few as told
import bones_gator as gator
import test_bones_bird as made_bird
import test_bones_gator as made_gator
from bones import far, few, kin, legs, osim, simm
from bones.few import Few, Moment
from bones.kin import Relative
from bones.legs import ALLIGATOR
from bones.recorded import Asked, answered
from test_bones_few import SOCKET, WALK, WAY, leg, walked
from test_bones_kin import FAMILY, HIGH, LARGER, LARGEST, MID, SMALL, stepped

LEG = ALLIGATOR
WAYS = bird.BODY_AXES


def alike(one: few.Few, other: few.Few) -> None:
    """Hold two walks' numbers to be the same. They are not asked with ==, which says that nothing equals a number that is not known, and which a last digit rounded otherwise would fail."""
    np.testing.assert_allclose(astuple(one), astuple(other), rtol=1e-12, atol=1e-12)


def boned(outward: float = 1.0) -> far.Bones:
    return far.Bones(LEG, "no model", SOCKET, WAYS, outward)  # type: ignore[arg-type]


class Far(unittest.TestCase):
    def test_a_leg_is_told_what_a_recorded_one_is(self) -> None:
        for outward in (1.0, -1.0):
            walk = leg(*walked(WALK, 100, outward), outward)
            stands = told.prints(walk)
            for k in (0, 7, 29, 35, 48):
                at = few.phases(walk.down, walk.stride, walk.share)[k]
                body, ground = far.stands(tool.bones_of(walk), WALK, at)
                wanted, print_ = told.told(walk, WALK, told.TOLD, k, at, stands[k])
                turned = np.eye(4)
                turned[:3, :3], turned[:3, 3] = WAY, WAY @ stands[k]
                np.testing.assert_allclose(turned @ body, wanted, atol=1e-9)
                np.testing.assert_allclose(turned @ ground, print_, atol=1e-9)

    def test_a_bodys_own_ways_are_put_ahead_up_and_to_the_right(self) -> None:
        # A frame unlike either deposit's, whose turn is not its own way back.
        ways = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        body, _ = far.stands(replace(boned(), ways=ways), WALK, Moment(True, 0.3))
        np.testing.assert_allclose(body[:3, :3] @ ways, few.level(WALK.tilt), atol=1e-12)
        np.testing.assert_allclose(body[:3, :3] @ SOCKET + body[:3, 3], few.places(WALK, Moment(True, 0.3), 1.0)[0], atol=1e-12)

    def test_the_longest_is_found_by_halves(self) -> None:
        asked: list[float] = []

        def can(stride: float) -> bool:
            asked.append(stride)
            return stride <= 1.234

        got = far.longest(can, 0.3, 3.5, 0.005)
        self.assertTrue(1.229 <= got <= 1.234)
        self.assertLess(len(asked), 14)
        self.assertEqual(asked[:3], [0.3, 3.5, 1.9])
        self.assertTrue(math.isnan(far.longest(lambda stride: False, 0.3, 3.5, 0.005)))
        self.assertEqual(far.longest(lambda stride: True, 0.3, 3.5, 0.005), 3.5)

    def test_a_stride_is_in_reach_if_every_moment_of_the_time_down_is(self) -> None:
        self.assertEqual((far.ASKED[0], far.ASKED[-1], 0.5 in far.ASKED), (0.0, 1.0, True))
        seen: list[Any] = []

        def posed(a_leg: Any, model: Any, body: Any, ground: Any, toward: Any) -> Any:
            seen.append((body, toward))
            return mock.Mock(least=len(seen) % 5 != self.fails)

        with mock.patch.object(legs, "posed", posed), mock.patch.object(legs, "leaning", lambda a_leg, model: {"hips": "that way", "upright": "another"}):
            self.fails = 99
            self.assertTrue(far.reaches(boned(), WALK))
            for (body, toward), share in zip(seen, far.ASKED, strict=True):
                np.testing.assert_allclose(body, far.stands(boned(), WALK, Moment(True, share))[0])
                self.assertEqual(toward, "that way")
            for self.fails in range(5):
                seen.clear()
                self.assertFalse(far.reaches(boned(), WALK), self.fails)

    fails: int

    def test_a_made_up_leg_goes_as_far_as_it_reaches_and_no_farther(self) -> None:
        read = osim.read(made_gator.written(4.0))
        body, toe = read.markers["mt"]
        self.assertEqual(body, gator.FOOT)
        thigh = legs.hanging(LEG, read.model)
        model = osim.standing(osim.hung(read.model, gator.HIP, gator.BODY_AXES, thigh, gator.HIP_TURNS), gator.FOOT, toe, LEG.ground, gator.TURNS)
        wide = {name: (-120.0, 120.0) for name in LEG.joints} | {LEG.knee: (5.0, 130.0)}
        world = simm.placed(read.model, dict.fromkeys(read.model.coordinates, 0.0))
        joints = gator.places(world, toe)
        socket = world["Body"][:3, :3].T @ (joints[0] - world["Body"][:3, 3])
        bones, long = far.Bones(LEG, osim.ranged(model, wide), socket, gator.BODY_AXES, 1.0), kin.reach(joints[None])
        numbers = Few(hip=0.6 * long, stride=0.0, down=0.7, aside=0.1 * long, ahead=0.0, tilt=10.0, lift=0.1 * long, out=0.0)
        got = far.farthest(bones, numbers, long, 0.3, 3.5, 0.05)
        self.assertTrue(far.reaches(bones, replace(numbers, stride=got * long)))
        self.assertFalse(far.reaches(bones, replace(numbers, stride=(got + 0.06) * long)))
        # A straight leg from the hip to the print is the most there can be.
        most = 2.0 * math.sqrt(1.0 - 0.6**2 - 0.1**2) / 0.7
        self.assertTrue(0.7 * most < got <= most)


def enlarged(**more: Any) -> tool.Enlarged:
    """A made-up enlarged animal whose model says nothing."""
    return tool.Enlarged(**{"bones": boned(), "reach": 0.8, "weight": 3000.0, "scales": {"Body": 4.0}, "shapes": {}, **more})


class Sums(unittest.TestCase):
    def test_how_far_one_stride_is_from_another(self) -> None:
        self.assertAlmostEqual(tool.missed(2.0, 1.0), math.log(2.0))
        self.assertAlmostEqual(tool.missed(1.0, 2.0), math.log(2.0))

    def test_the_middle_miss_and_how_many_are_nearer(self) -> None:
        rows = {name: {"stride": 2.0, "relatives": 2.0 * math.exp(a), "longest": 2.0 * math.exp(b), "longest_own": 2.0 * math.exp(-0.5)} for name, a, b in (("a", 0.1, 0.05), ("b", -0.2, 0.3), ("c", 0.3, -0.1), ("d", 0.05, 0.05))}
        got = tool.misses(rows)
        self.assertAlmostEqual(got["relatives"], 0.15)
        self.assertAlmostEqual(got["longest"], 0.075)
        self.assertAlmostEqual(got["longest_own"], 0.5)
        # The fourth's are as far off, and neither is the nearer.
        rows["d"]["longest"] = rows["d"]["relatives"]
        self.assertEqual(tool.misses(rows)["nearer"], 2)

    def test_every_alligator_beside_the_others(self) -> None:
        got = tool.living([LARGEST, SMALL, LARGER], {"small": 1.1, "larger": 1.2, "largest": 1.3}, {"small": 2.1, "larger": 2.2, "largest": 2.3})
        self.assertEqual(list(got), ["small", "larger", "largest"])
        self.assertEqual(got["larger"], {"leg_m": 0.2, "hip": 0.5, "stride": 1.8, "relatives": 2.2, "longest": 1.2, "longest_own": 2.2})

    def test_three_heights(self) -> None:
        # The largest one's is its middle walk's and not its first.
        got = tool.heights([replace(LARGEST, walks=(MID, HIGH, HIGH)), SMALL, replace(LARGER, walks=(MID, MID, HIGH))], 0.8)
        self.assertAlmostEqual(got[tool.LOW], 0.5)
        self.assertAlmostEqual(got[tool.HIGH], 0.6)
        # A tenth higher for a leg twice as long as the largest's.
        self.assertAlmostEqual(got[tool.LINE], 0.7)

    def test_a_foot_comes_down_first_and_goes_up_for_the_rest(self) -> None:
        self.assertEqual(tool.moment(WALK, 0, 10), Moment(True, 0.0))
        self.assertAlmostEqual(tool.moment(WALK, 3, 10).share, 0.5)
        self.assertEqual([tool.moment(WALK, k, 10).down for k in range(10)], [True] * 6 + [False] * 4)
        self.assertAlmostEqual(tool.moment(WALK, 8, 10).share, 0.5)

    def test_what_a_step_is_told(self) -> None:
        walks = [stepped("small", 0.1), stepped("largest", 0.4)]
        long = [kin.reach(one.joints) for one in walks]
        got = tool.sayings(walks, FAMILY, {"small": 9.0, "largest": 1.0})
        sized = [kin.guessed([LARGER, LARGEST], long[0]), kin.guessed([SMALL, LARGER], long[1])]
        for one, by, most in zip(got, sized, (9.0 * long[0], 1.0 * long[1]), strict=True):
            self.assertEqual(tuple(one), tool.WAYS)
            self.assertEqual(one[tool.SIZED], by)
            self.assertEqual(one[tool.FAR], replace(by, stride=most))
        # A stride is cut and never drawn out.
        self.assertEqual(got[0][tool.CUT], sized[0])
        self.assertEqual(got[1][tool.CUT], replace(sized[1], stride=long[1]))

    def test_knees_count_each_animal_once(self) -> None:
        walks = [stepped("small", 0.1), stepped("larger", 0.2), *[stepped("largest", 0.4)] * 3]
        of = [(n, way, 0) for n in range(5) for way in tool.WAYS]
        rule = {(n, way): 0.1 * (n + 1) for n in range(5) for way in tool.WAYS}
        with mock.patch.object(tool.related, "knees", lambda walkers, those, found: (rule, {}, {key: int(key[1] == tool.CUT) for key in rule})):
            got = tool.kneed(walks, FAMILY, of, [])
        # The third animal's middle step is the fourth.
        for name, wanted in (("small", 0.1), ("larger", 0.2), ("largest", 0.4)):
            self.assertAlmostEqual(got[tool.FAR]["animals"][name], wanted)
        self.assertAlmostEqual(got[tool.FAR]["knee"], 0.2)
        self.assertEqual([got[way]["not_found"] for way in tool.WAYS], [0, 5, 0])

    def test_every_longest_stride_is_asked_of_its_own_leg(self) -> None:
        walks = [stepped("small", 0.1), stepped("larger", 0.2), stepped("largest", 0.4)]
        first = {one.animal: tool.bones_of(one) for one in walks}
        birds = [replace(stepped("bird", 0.1), name="tinamou.walk.left", outward=-1.0)]
        got = tool.sought(FAMILY, first, birds, enlarged(), {"low": 0.5, "high": 0.6})
        self.assertEqual(len(got), 3 * 2 + 1 + len(tool.HEIGHTS) + 2)
        bones, numbers, long = got["kin", "larger"]
        self.assertIs(bones, first["larger"])
        self.assertEqual((numbers, long), (kin.guessed([SMALL, LARGEST], 0.2), 0.2))
        # The smallest is told by its size, lower than either of the others.
        self.assertEqual(got["kin", "small"][1], kin.guessed([LARGER, LARGEST], 0.1))
        self.assertLess(got["kin", "small"][1].hip / 0.1, 0.45)
        self.assertEqual(got["own", "largest"][1:], (HIGH.times(0.4), 0.4))
        self.assertEqual(got["own", "tinamou.walk.left"][0].outward, -1.0)
        alike(got["own", "tinamou.walk.left"][1], birds[0].numbers)
        guess = kin.guessed(FAMILY, 0.8)
        self.assertEqual(got["at", "high"][1:], (replace(guess, hip=0.6 * 0.8), 0.8))
        self.assertEqual(got["curve", "0.45"][1].hip, 0.45 * 0.8)
        self.assertEqual((tool.HEIGHTS[0], tool.HEIGHTS[-1]), (0.3, 0.95))

    def test_a_bird_is_told_by_both_its_legs(self) -> None:
        birds = [replace(stepped("bird", size), kind=f"tinamou.{gait}", name=f"{gait}.{size}") for gait in ("walk", "run") for size in (0.1, 0.2)]
        got = tool.told_birds(birds, {("own", one.name): float(n) for n, one in enumerate(birds)})
        long = kin.reach(birds[0].joints)
        self.assertEqual(set(got), {"tinamou.walk", "tinamou.run"})
        self.assertAlmostEqual(got["tinamou.walk"]["leg_m"], 1.5 * long)
        self.assertAlmostEqual(got["tinamou.walk"]["hip"], 0.1 * WALK.hip / long)
        self.assertAlmostEqual(got["tinamou.run"]["stride"], 0.1 * WALK.stride / long)
        self.assertEqual((got["tinamou.walk"]["longest_own"], got["tinamou.run"]["longest_own"]), (0.5, 2.5))

    def test_how_quick_a_knee_is(self) -> None:
        # The thigh is two long and its knee goes one, three and four about the hip, while the hip itself runs ahead.
        thigh = np.array([[0.0, -2.0, 0.0], [1.0, -2.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
        hips = np.arange(4)[:, None] * [5.0, 0.0, 0.0]
        joints = np.stack([hips, hips + thigh, hips, hips], axis=1)
        self.assertAlmostEqual(tool.quickest(joints, False), 1.5)
        self.assertAlmostEqual(tool.quickest(joints, True), 2.0)

    def test_how_far_a_thigh_is_from_plumb(self) -> None:
        self.assertEqual(tool.plumb(np.array([0.0, -3.0, 0.0])), (0.0, 0.0))
        np.testing.assert_allclose(tool.plumb(np.array([0.0, -1.0, 1.0])), (45.0, 45.0))
        np.testing.assert_allclose(tool.plumb(np.array([1.0, -1.0, 0.0])), (45.0, 0.0))


class Whole(unittest.TestCase):
    """The enlarged leg and the whole tool, on made-up deposits."""

    where: Any
    sources: Any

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

    def animal(self) -> tool.Enlarged:
        wide = {name: (-120.0, 120.0) for name in LEG.joints} | {LEG.knee: (5.0, 130.0)}
        with mock.patch.object(tool, "SCALED", "Deinosuchus_X"):
            return tool.enlarged(self.where / "steps.zip", wide)

    def test_the_enlarged_leg_is_read_as_the_living_ones_are(self) -> None:
        got = self.animal()
        with mock.patch.object(gator, "SOURCE", self.sources[gator]):
            steps, _, shapes = gator.opened(self.where / "steps.zip")
        one = next(one for one in steps if one.trial == "al05f07")
        small = tool.bones_of(told.Walk("", "", "", LEG, one.model, one.body, one.ground, one.joints, one.angles, np.ones(9, dtype=bool), 1.0, 1.0, 1.0, ()))
        np.testing.assert_allclose(got.bones.socket, 4.0 * small.socket, atol=1e-9)
        self.assertAlmostEqual(got.reach, 4.0 * kin.reach(one.joints))
        self.assertEqual((got.weight, set(got.scales), got.scales["Crus"]), (3000.0, set(gator.BONES), 4.0))
        self.assertEqual((got.bones.outward, got.bones.model.coordinates["Knee_Flexion"].high), (1.0, 130.0))
        self.assertEqual(set(got.shapes), set(shapes))
        for name, item in shapes.items():
            np.testing.assert_allclose(got.shapes[name], item * (4.0 if name.endswith("points") else 1))
        with mock.patch.object(gator, "FOOT", "Crus"), self.assertRaisesRegex(SystemExit, "toe marker"):
            self.animal()

    def test_a_stride_of_it_keeps_its_feet_on_the_ground_and_is_the_same_on_both_sides(self) -> None:
        animal, count = self.animal(), 8
        long = animal.reach
        numbers = Few(hip=0.55 * long, stride=0.8 * long, down=0.75, aside=0.1 * long, ahead=0.05 * long, tilt=10.0, lift=0.1 * long, out=-0.02 * long)
        rows = tool.strided(animal.bones, numbers, count, 1)
        self.assertTrue(np.isfinite(rows).all())
        for k in (2, 7):
            alone = answered(Asked(LEG, animal.bones.model, *far.stands(animal.bones, numbers, tool.moment(numbers, k, count)), leans=(told.LEAN,)))[told.LEAN]
            np.testing.assert_allclose(rows[k], alone)
        placed = tool.carried(animal, numbers, rows)
        names = [name for name in gator.BONES if name != "Body"]
        half = float(WAYS[:, 2] @ animal.bones.socket)
        foot, toe = osim.read(made_gator.written(4.0)).markers["mt"]
        self.assertEqual(foot, gator.FOOT)
        for k in range(count):
            hip, ankle = placed["right"][k, 0], placed["right"][k, names.index(gator.FOOT)]
            # The hips stay where they are, so high and so far out from the middle.
            np.testing.assert_allclose(hip[:3, 3], [0.0, numbers.hip, half], atol=1e-9)
            should = few.places(numbers, tool.moment(numbers, k, count), 1.0)
            np.testing.assert_allclose(ankle[:3, :3] @ toe + ankle[:3, 3] - hip[:3, 3], should[1] - should[0], atol=2e-4 * long)
            # The left leg is where the right was half a stride before, on the other side: a mirrored bone lands in the mirror's place.
            point = np.array([0.1, 0.2, 0.3])
            there = placed["left"][k, 1] @ [0.1, 0.2, -0.3, 1.0]
            other = placed["right"][(k + count // 2) % count, 1] @ [*point, 1.0]
            np.testing.assert_allclose(there, other * [1.0, 1.0, -1.0, 1.0], atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(placed["left"][k, 1][:3, :3]), 1.0)
        # The body is level but for its tilt, and its own socket is at the hip.
        np.testing.assert_allclose(placed["body"][:3, :3] @ WAYS, few.level(10.0), atol=1e-12)
        np.testing.assert_allclose(placed["body"][:3, :3] @ animal.bones.socket + placed["body"][:3, 3], [0.0, numbers.hip, half], atol=1e-12)
        np.testing.assert_allclose(placed["gone"], numbers.stride * np.arange(8) / 8)

        said, film = tool.walked(animal, numbers, count, 1)
        down = np.array([True] * 6 + [False] * 2)
        np.testing.assert_array_equal(film["down"], np.stack([down, [True, True, False, False, True, True, True, True]], axis=1))
        thigh = rows[3, 3:6] - rows[3, :3]
        self.assertAlmostEqual(said["thigh"], tool.plumb(thigh)[0])
        self.assertAlmostEqual(said["thigh_out"], tool.plumb(thigh)[1])
        self.assertAlmostEqual(said["knee"], rows[3, 13])
        self.assertAlmostEqual(said["quickest"], tool.quickest(rows[:, :12].reshape(8, 4, 3), True))
        points = np.concatenate([animal.shapes[f"bone.{gator.FOOT}.{file}.points"] for file in gator.BONES[gator.FOOT]])
        lowest = min(float((points @ placed["right"][k, 3, :3, :3].T + placed["right"][k, 3, :3, 3])[:, 1].min()) for k in range(6))
        self.assertAlmostEqual(said["under_m"], -lowest)
        # By hand, joint by joint: the share of its six moments down at which it is within a tenth of a degree of an end.
        shares = [np.mean([min(at - low, high - at) < 0.1 for at in rows[:6, 12 + n]]) for n, (low, high) in enumerate((5.0, 130.0) if name == LEG.knee else (-120.0, 120.0) for name in LEG.joints)]
        self.assertAlmostEqual(said["at_an_end"], max(shares))
        # With every range far wider none is, and with one that ends where the knee is most bent, those moments it is there.
        far_off = {name: (-500.0, 500.0) for name in LEG.joints}
        for knee, wanted in (((-500.0, 500.0), 0.0), ((-500.0, float(rows[:6, 13].max())), float(np.mean(rows[:6, 13] > rows[:6, 13].max() - 0.1)))):
            other = replace(animal, bones=replace(animal.bones, model=osim.ranged(animal.bones.model, {**far_off, LEG.knee: knee})))
            with mock.patch.object(tool, "strided", lambda *told: rows):
                self.assertAlmostEqual(tool.walked(other, numbers, count, 1)[0]["at_an_end"], wanted)
        with self.assertRaisesRegex(SystemExit, "does not reach at every moment"):
            tool.walked(animal, replace(numbers, stride=4.0 * long), count, 1)

    def test_the_whole_tool_and_its_verify(self) -> None:
        where = self.where
        gaits = {gator.WHOLE: (0.5, 0.6), "al05f07": (0.8, 0.5), "al07f01": (0.6, 0.5), "al10f04": (0.8, 0.5)}
        long = {"al05": 0.2, "al07": 0.1, "al10": 0.05}
        looked: list[Any] = []
        told_of: list[Few] = []
        buts: list[str] = []
        real = tool.strided

        def related(walkers: Sequence[told.Walk]) -> list[Relative]:
            return [Relative(name, long[name], (replace(MID, hip=0.4 + long[name], stride=1.0, aside=0.1, ahead=0.0, down=0.75),)) for name in dict.fromkeys(one.animal for one in walkers)]

        def quick(do: Any, jobs: Any, at_once: int) -> list[Any]:
            looked.append((do, len(jobs)))
            if do is tool.longest:
                self.assertEqual({job[0].model.coordinates[LEG.knee].high for job in jobs if job[2] > 0.3}, {130.0})
                # A leg reaches farther the lower its hip is, and not at all from the highest.
                return [math.nan if numbers.hip / reach > 0.93 else 1.6 - numbers.hip / reach for _, numbers, reach in jobs]
            if len(jobs) == 4:
                return [do(one) for one in jobs]
            return [{told.LEAN: np.zeros(12 + len(job.leg.joints)), "none": np.zeros((0, 12 + len(job.leg.joints)))} for job in jobs]

        def strided(bones: far.Bones, numbers: Few, count: int, jobs: int) -> np.ndarray:
            told_of.append(numbers)
            return real(bones, numbers, count, jobs)

        def ranged(steps: Any, but: str) -> dict[str, tuple[float, float]]:
            buts.append(but)
            return wide

        args = ["--bird", str(where / "bird.zip"), "--steps", str(where / "steps.zip"), "--out", str(where / "out" / "far.json"), "--film", str(where / "film" / "far.npz"), "--jobs", "1"]
        said = io.StringIO()
        wide = {name: (-120.0, 120.0) for name in LEG.joints} | {LEG.knee: (5.0, 130.0)}
        with (
            mock.patch.object(bird, "SOURCE", self.sources[bird]), mock.patch.object(gator, "SOURCE", self.sources[gator]),
            mock.patch.multiple(tool, each=quick, strided=strided, MOMENTS=4, SCALED="Deinosuchus_X"), mock.patch.object(tool.related, "related", related),
            mock.patch.multiple(told, gaited=lambda path: gaits, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5),
            mock.patch.object(gator, "ranges", ranged), contextlib.redirect_stdout(said),
        ):  # fmt: skip
            tool.main(args)
            tool.main([*args, "--verify"])
            self.assertIn("agrees with", said.getvalue())
            path = where / "out" / "far.json"
            table = json.loads(path.read_text())
            self.assertEqual((table["version"], table["source"]), ("bones-v33", {"bird": self.sources[bird], "alligator": self.sources[gator]}))
            self.assertEqual(looked[0], (tool.longest, 6 + 4 + len(tool.HEIGHTS) + 3))
            self.assertEqual(list(table["living"]), ["al10", "al07", "al05", "tinamou.walk", "tinamou.run"])
            one = table["deinosuchus"]
            self.assertEqual((one["weight_kg"], one["moments"], one["relatives_stride"]), (3000.0, 4, 1.0))
            # As the middle one's, half the leg; as the largest's, six tenths. The first's longest is 1.1 legs, more than the relatives', and the second's just that.
            self.assertEqual([one[way]["hip"] for way in (tool.LOW, tool.HIGH)], [0.5, 0.6])
            self.assertEqual([(one[way]["longest"], one[way]["stride"]) for way in (tool.LOW, tool.HIGH)], [(1.1, 1.0), (1.0, 1.0)])
            self.assertAlmostEqual(one[tool.LINE]["longest"], 1.6 - one[tool.LINE]["hip"], places=3)
            self.assertAlmostEqual(one[tool.LINE]["stride"], min(one[tool.LINE]["longest"], 1.0), places=3)
            self.assertEqual({way: "thigh" in one[way] for way in (tool.LOW, tool.HIGH, tool.LINE)}, {tool.LOW: True, tool.HIGH: True, tool.LINE: False})
            self.assertAlmostEqual(one[tool.LOW]["stride_m"], one["leg_m"], places=3)
            self.assertAlmostEqual(one[tool.LOW]["hip_m"], 0.5 * one["leg_m"], places=3)
            self.assertEqual(one[tool.LOW]["uncut"], 4)
            # Each height is asked for the relatives' stride as well, however far its leg reaches.
            np.testing.assert_allclose([numbers.stride for numbers in told_of[:5]], one["leg_m"], rtol=1e-3)
            self.assertLess(one[tool.LINE]["stride"], 0.95)
            self.assertIn(tool.ANIMAL, buts)
            self.assertEqual((table["curve"]["0.30"], table["curve"]["0.95"]), (1.3, None))
            # The largest is al05, whose two steps took half a second and eight tenths: 0.65 over the root of 0.2 over 9.81.
            self.assertAlmostEqual(table["stride_seconds"]["largest"], 0.65 / math.sqrt(0.2 / 9.81), places=2)
            self.assertAlmostEqual(table["stride_seconds"]["made"], 0.65 * math.sqrt(one["leg_m"] / 0.2), places=2)
            steps, whole, _ = gator.opened(where / "steps.zip")
            every = told.alligators(steps, whole, gaits)
            thighs = [tool.plumb((walk.joints[len(walk.joints) // 2, 1] - walk.joints[len(walk.joints) // 2, 0]) @ walk.axes)[0] for walk in every if walk.kind == "alligator"]
            self.assertAlmostEqual(table["recorded_thigh"]["least"], min(thighs), places=1)
            self.assertAlmostEqual(table["recorded_thigh"]["most"], max(thighs), places=1)
            swung = next(walk for walk in every if walk.kind != "alligator")
            self.assertAlmostEqual(table["recorded_quickest"], tool.quickest(swung.joints, False) * 10.0 / 4, places=3)
            with np.load(where / "film" / "far.npz") as film:
                self.assertEqual([str(name) for name in film["bodies"]], list(gator.BONES))
                self.assertEqual(film["high.left"].shape, (4, 4, 4, 4))
                self.assertAlmostEqual(float(film["high.right"][0, 0, 1, 3]), one[tool.HIGH]["hip_m"], places=3)
                self.assertAlmostEqual(float(film["low.gone"][1]), 0.25 * one[tool.LOW]["stride_m"], places=3)
            # Its foot is lifted and swung out as the one recorded swing was, for its leg.
            for name in ("lift", "out"):
                wanted = getattr(swung.numbers, name) / kin.reach(swung.joints) * one["leg_m"]
                self.assertGreater(abs(wanted), 1e-3)
                np.testing.assert_allclose([getattr(numbers, name) for numbers in told_of], wanted, rtol=1e-3)
            table["knee"][tool.CUT]["knee"] += 0.02
            path.write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found: .*cut"):
                tool.main([*args, "--verify"])


if __name__ == "__main__":
    unittest.main()
