"""How a body goes over its feet, on made-up walks, and what the tool asks of a made-up bird."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_few as told
import bones_over as tool
import bones_sway
import test_bones_few as made_few
import test_bones_sway as made_sway
from bones import clear, few, over
from bones.few import Few, Moment
from bones.over import Way
from bones.table import dump
from test_bones_few import WALK, WAY, leg, walked

HALF = 0.5
# Its foot is down for less than half the stride, as a runner's.
RUN = Few(hip=2.0, stride=6.0, down=0.4, aside=-0.1, ahead=0.2, tilt=0.0, lift=0.3, out=0.0)


class Pressed(unittest.TestCase):
    def test_the_moments_are_the_middles_of_equal_parts(self) -> None:
        np.testing.assert_allclose(over.through(4), [0.125, 0.375, 0.625, 0.875])

    def test_one_foot_and_then_the_other(self) -> None:
        # This foot is down for the first six tenths, and the other from half a stride later: both for the first tenth, and from five to six tenths.
        spots = over.pressed(WALK, HALF, 400)
        parts = over.through(400)
        alone, other = (parts > 0.1) & (parts < 0.5), parts > 0.6
        np.testing.assert_allclose(spots[alone], np.tile([0.0, 0.6], (alone.sum(), 1)), atol=1e-12)
        np.testing.assert_allclose(spots[other], np.tile([1.5, -0.6], (other.sum(), 1)), atol=1e-12)
        # Halfway through the time both are down the weight has crossed half the way.
        across = (parts > 0.5) & (parts < 0.6)
        np.testing.assert_allclose(spots[across].mean(axis=0), [0.75, 0.0], atol=1e-9)
        self.assertTrue((np.diff(spots[across][:, 0]) > 0).all())
        # It came from the other foot's last print, half a stride behind.
        np.testing.assert_allclose(spots[parts < 0.1].mean(axis=0), [-0.75, 0.0], atol=1e-9)

    def test_a_runner_changes_feet_halfway_through_the_time_with_none_down(self) -> None:
        spots, parts = over.pressed(RUN, HALF, 400), over.through(400)
        # Down until 0.4 and the other from 0.5: it changes at 0.45, and back at 0.95.
        first, other = parts < 0.45, (parts > 0.45) & (parts < 0.95)
        np.testing.assert_allclose(spots[first], np.tile([0.0, 0.4], (first.sum(), 1)), atol=1e-12)
        np.testing.assert_allclose(spots[other], np.tile([3.0, -0.4], (other.sum(), 1)), atol=1e-12)
        np.testing.assert_allclose(spots[parts > 0.95], np.tile([6.0, 0.4], ((parts > 0.95).sum(), 1)), atol=1e-12)


class Ways(unittest.TestCase):
    def test_a_standing_body_stays_where_the_foot_is_while_an_even_pace_goes_on(self) -> None:
        way, parts = over.way(WALK, HALF, 0.0, 1.0), over.through(over.MOMENTS)
        on = parts < WALK.down
        # An even pace is over the foot's spot halfway through its time down, and goes a stride of three in the whole of it.
        alone = (parts > 0.1) & (parts < 0.5)
        np.testing.assert_allclose(way.ahead[alone], 3.0 * (0.3 - parts[alone]), atol=1e-9)
        self.assertAlmostEqual(way.ahead[on].mean(), 0.0)
        self.assertAlmostEqual(way.out[on].mean(), 0.0)
        # Over this foot while it stands alone and over the other while that does, a step's width apart.
        self.assertAlmostEqual(way.out[alone].mean() - way.out[parts > 0.6].mean(), 1.2)
        # How long the stride takes is nothing to it.
        np.testing.assert_array_equal(over.way(WALK, HALF, 0.0, 9.0).ahead, way.ahead)

    def test_a_falling_body_is_drawn_away_from_where_its_feet_press_as_gravity_has_it(self) -> None:
        height, seconds, count = 1.5, 1.2, over.MOMENTS
        way, parts, spots = over.way(WALK, HALF, height, seconds), over.through(count), over.pressed(WALK, HALF)
        for axis, row, pace in ((0, way.ahead, WALK.stride), (1, way.out, 0.0)):
            # Where it is but for one number, the same all through the stride, and what speeds it up.
            where = row + pace * (parts - 0.5 * WALK.down)
            again = np.concatenate([[where[-1] - pace], where, [where[0] + pace]])
            gains = (again[2:] - 2.0 * again[1:-1] + again[:-2]) / (seconds / count) ** 2
            from_press = gains * height / 9.81
            shift = where - spots[:, axis] - from_press
            np.testing.assert_allclose(shift, shift.mean(), atol=1e-6)

    def test_the_quicker_and_the_higher_the_less_it_strays(self) -> None:
        spread = [over.way(WALK, HALF, height, seconds).spread for height, seconds in ((0.0, 1.0), (1.5, 6.0), (1.5, 1.2), (6.0, 1.2), (1.5, 0.1))]
        for axis in (0, 1):
            got = [one[axis] for one in spread]
            self.assertEqual(got, sorted(got, reverse=True))
            self.assertLess(got[-1], 0.02)

    def test_a_falling_body_leans_out_to_the_foot_that_stands(self) -> None:
        way, parts = over.way(WALK, HALF, 1.5, 1.2), over.through(over.MOMENTS)
        self.assertGreater(way.out[np.abs(parts - 0.3) < 0.05].mean(), way.out[np.abs(parts - 0.8) < 0.05].mean() + 0.05)

    def test_a_moment_is_looked_up_by_how_far_through_its_time_down_or_in_the_air_the_foot_is(self) -> None:
        # Four moments of a stride, at one, three, five and seven eighths. The foot is down for the first half.
        way = Way(np.array([0.0, 1.0, 2.0, 5.0]), np.array([0.0, 10.0, 20.0, 50.0]), 0.5)
        for moment, ahead in ((Moment(True, 0.25), 0.0), (Moment(True, 0.5), 0.5), (Moment(True, 1.0), 1.5), (Moment(False, 0.25), 2.0), (Moment(False, 0.5), 3.5)):
            np.testing.assert_allclose(way.at(moment), (ahead, 10.0 * ahead))
        # The end of one stride is the beginning of the next.
        for moment in (Moment(True, 0.0), Moment(False, 1.0)):
            np.testing.assert_allclose(way.at(moment), (2.5, 25.0))
        # Only while the foot is down.
        self.assertEqual(way.spread, (1.0, 10.0))
        # Down for a quarter, halfway through its time in the air is five eighths of the way through the stride.
        np.testing.assert_allclose(Way(way.ahead, way.out, 0.25).at(Moment(False, 0.5)), (2.0, 20.0))


class Goings(unittest.TestCase):
    """What is made of a recorded leg."""

    def recorded(self, outward: float = 1.0) -> tuple[told.Walk, np.ndarray, np.ndarray]:
        """A leg that goes by its numbers but that its hip hurries and lingers and swings out, once in a stride, and its weight more so."""
        hip, foot, down = walked(WALK, 120, outward)
        sway = 0.1 * np.sin(2.0 * np.pi * np.arange(120) / made_few.STRIDE)
        weight = hip + np.stack([2.0 * sway + 0.3, 0.2 + 0.0 * sway, 0.0 * sway], axis=1)
        hip = hip + np.stack([sway, 0.0 * sway, 0.5 * outward * sway], axis=1)
        return leg(hip, foot, down, outward), weight, sway

    def test_the_ways_of_the_weight_and_the_hip_are_how_they_strayed(self) -> None:
        for outward in (1.0, -1.0):
            walk, weight, sway = self.recorded(outward)
            got = tool.going(walk, HALF, weight, 0.02)
            self.assertEqual(set(got.ways), set(tool.WAYS))
            on = walk.down
            for row, size in ((got.ways[tool.HIP][:, 0], 1.0), (got.ways[tool.WEIGHT][:, 0], 2.0), (got.aside, 0.5)):
                off = row - size * sway
                np.testing.assert_allclose(off, off.mean(), atol=1e-9)
            self.assertAlmostEqual(got.ways[tool.WEIGHT][on, 0].mean(), 0.0)
            np.testing.assert_allclose(got.loose, np.column_stack([-sway - 0.3, 0.5 * sway]), atol=1e-9)
            for way in (tool.HIP, tool.WEIGHT, tool.FALLS_AHEAD, tool.STANDS_AHEAD):
                self.assertFalse(got.ways[way][:, 1].any(), way)
            self.assertFalse(got.ways[tool.EVEN].any())

    def test_the_two_bodies_are_told_the_strides_time_and_the_weights_height(self) -> None:
        walk, weight, _ = self.recorded()
        got = tool.going(walk, HALF, weight, 0.02)
        high = float(weight[:, 1].mean())
        self.assertAlmostEqual(high, 2.7)
        # Fifty moments a fiftieth of a second apart.
        self.assertAlmostEqual(got.strides_in, 1.0 / math.sqrt(2.7 / 9.81), places=5)
        at = few.phases(walk.down, walk.stride, walk.share)
        for way, height in ((tool.FALLS, high), (tool.STANDS, 0.0)):
            body = over.way(walk.numbers, HALF, height, 1.0)
            np.testing.assert_allclose(got.said[way].ahead, body.ahead)
            for k in (0, 17, 40, 77):
                np.testing.assert_allclose(got.ways[way][k], body.at(at[k]))
        np.testing.assert_array_equal(got.ways[tool.FALLS_AHEAD][:, 0], got.ways[tool.FALLS][:, 0])
        np.testing.assert_array_equal(got.ways[tool.STANDS_AHEAD][:, 0], got.ways[tool.STANDS][:, 0])

    def test_the_body_is_moved_ahead_and_out_to_the_legs_own_side(self) -> None:
        for outward in (1.0, -1.0):
            walk, _, _ = self.recorded(outward)
            at, stands = few.phases(walk.down, walk.stride, walk.share), told.prints(walk)
            ways = {tool.FALLS: np.full((120, 2), [0.3, 0.05])}
            for k in (3, 44):
                even, ground = told.told(walk, walk.numbers, told.TOLD, k, at[k], stands[k])
                body, same = tool.place(ways, walk, walk.numbers, tool.FALLS, k, at[k], stands[k])
                np.testing.assert_array_equal(same, ground)
                np.testing.assert_allclose(body[:3, :3], even[:3, :3])
                np.testing.assert_allclose(WAY.T @ (body[:3, 3] - even[:3, 3]), [0.3, 0.0, 0.05 * outward], atol=1e-12)

    def test_the_birds_weight_is_found_from_its_parts(self) -> None:
        got = tool.weighed(made_sway.deposit(), "walk")
        self.assertEqual(len(got), len(made_sway.ROWS))
        for k in (0, 11, 26):
            np.testing.assert_allclose(got[k], made_sway.weighed(k), atol=1e-12)

    def test_both_legs_of_both_birds_with_half_the_way_between_their_hips(self) -> None:
        asked: list[Any] = []

        def going(walk: told.Walk, half: float, weight: Any, apart: float) -> Any:
            asked.append((walk.name, half, apart, weight.shape))
            return walk.name

        held = made_sway.deposit()
        with mock.patch.multiple(told, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5):
            walkers = told.birds(held)
            with mock.patch.object(tool, "going", going):
                got = tool.goings(held)
        self.assertEqual(got, [f"tinamou.{gait}.{side}" for gait in bird.GAITS for side in ("right", "left")])
        pair = [one.along[0][:, 2].mean() for one in walkers[:2]]
        for _, half, apart, shape in asked:
            self.assertAlmostEqual(half, 0.5 * abs(pair[0] - pair[1]), places=9)
            self.assertGreater(half, 0.0)
            self.assertAlmostEqual(apart, float(np.diff(held.motions["walk"][0].times).mean()))
            self.assertEqual(shape, (len(made_sway.ROWS), 3))

    def test_the_weight_is_told_along_the_way_the_bird_walks(self) -> None:
        walkers = [leg(*walked(WALK, 95, side), side, kind=f"tinamou.{gait}", name=f"tinamou.{gait}.{side:g}") for gait in bird.GAITS for side in (1.0, -1.0)]
        weight = np.random.default_rng(31).normal(size=(95, 3))
        told_of: list[Any] = []
        with mock.patch.object(told, "birds", lambda deposit: walkers), mock.patch.multiple(tool, weighed=lambda deposit, gait: weight, going=lambda walk, half, there, apart: told_of.append(there)):
            tool.goings(made_sway.deposit())
        self.assertEqual(len(told_of), 4)
        for there in told_of:
            np.testing.assert_allclose(there, weight @ WAY)


class Asked(unittest.TestCase):
    """What the legs answer, with the rule itself stood in for."""

    def every(self) -> list[tool.Going]:
        out = []
        for gait in bird.GAITS:
            for side in (1.0, -1.0):
                # The record ends with the foot in the air.
                hip, foot, down = walked(WALK, 95, side)
                walk = leg(hip, foot, down, side, kind=f"tinamou.{gait}", name=f"tinamou.{gait}.{side:g}", asked=(0, 10, 20, 35, 45))
                # Each way goes a different length ahead, and more for the runner and for the left leg.
                size = (1.0 if gait == "walk" else 2.0) + (0.0 if side > 0 else 0.5)
                ways = {way: np.column_stack([np.full(95, 0.01 * n * size), np.zeros(95)]) for n, way in enumerate(tool.WAYS)}
                ways[tool.FALLS] = np.column_stack([0.001 * np.arange(95), 0.002 * np.arange(95)])
                body = Way(np.array([0.0, 0.2, 0.4, 9.0]), np.array([0.0, 0.1, 0.1, 9.0]), 0.75)
                out.append(tool.Going(walk, ways, {tool.FALLS: body, tool.STANDS: body}, -0.003 * np.arange(95), np.arange(95)[:, None] * [0.004, -0.006], 4.0 * size))
        return out

    def answered(self, lost: Any = lambda n, k, way: False) -> tuple[dict[str, Any], list[Any]]:
        every, jobs = self.every(), []

        def each(do: Any, asked: Any, at_once: int) -> list[dict[str, Any]]:
            jobs.extend(asked)
            return [{told.LEAN: ("rule", one), "none": ("none", one)} for one in asked]

        def off(walk: told.Walk, found: Any, k: int) -> list[float]:
            said, one = found
            if said == "none":
                return [0.7, 0.0]
            at, stands = few.phases(walk.down, walk.stride, walk.share), told.prints(walk)
            moved = float(np.linalg.norm(one.body[:3, 3] - told.told(walk, walk.numbers, told.TOLD, k, at[k], stands[k])[0][:3, 3]))
            n = next(n for n, e in enumerate(every) if e.walk is walk)
            return [math.inf if lost(n, k, moved) else abs(moved - 0.025), 9.0]

        with mock.patch.object(tool, "each", each), mock.patch.object(told, "off", off):
            return tool.knees(every), jobs

    def test_each_kind_and_part_has_the_middle_moment_of_each_leg_and_the_mean_of_the_two(self) -> None:
        got, jobs = self.answered()
        self.assertEqual(set(got), {"walk", "run"})
        # Two legs, five moments, and every way.
        self.assertEqual(len(jobs), 4 * 5 * len(tool.WAYS))
        down, air = got["walk"]["down"], got["walk"]["air"]
        self.assertEqual((down["moments"], air["moments"]), (6, 4))
        # The rule stood in for is as far off as the body's way ahead is from 0.025. Standing goes 0.02 on the right and 0.03 on the left.
        self.assertAlmostEqual(down["off"][tool.EVEN], 0.025)
        self.assertAlmostEqual(down["off"][tool.STANDS], 0.005)
        self.assertAlmostEqual(got["run"]["down"]["off"][tool.STANDS], (0.015 + 0.025) / 2)
        self.assertAlmostEqual(down["off"]["none"], 0.7)
        # Falling goes the root of five times as far at the tenth moment as a thousandth: 0.0224, the middle one of nothing, ten and twenty.
        far = [math.sqrt(5.0) * 0.001 * k for k in (0, 10, 20, 35, 45)]
        self.assertAlmostEqual(down["off"][tool.FALLS], sorted(abs(one - 0.025) for one in far[:3])[1])
        self.assertAlmostEqual(air["off"][tool.FALLS], np.mean([abs(one - 0.025) for one in far[3:]]))
        self.assertEqual(down["nearer"][tool.FALLS], 4)
        self.assertEqual(down["nearer"][tool.STANDS], 6)
        self.assertEqual(set(down["nearer"]), set(tool.WAYS) - {tool.EVEN})
        self.assertEqual(set(down["not_found"].values()), {0})

    def test_only_an_even_pace_is_asked_for_a_pose_by_no_rule(self) -> None:
        _, jobs = self.answered()
        picks = [one.picks for one in jobs]
        self.assertEqual(sorted(set(picks)), [0, told.PICKS])
        self.assertEqual(sum(one > 0 for one in picks), 4 * 5)
        self.assertEqual({one.leans for one in jobs}, {(told.LEAN,)})
        # Every pose by no rule is picked by a seed of its own.
        self.assertEqual(len({one.seed for one in jobs if one.picks}), 4 * 5)

    def test_a_leg_that_does_not_reach_is_counted_and_not_hidden(self) -> None:
        got, _ = self.answered(lambda n, k, moved: n == 1 and k == 20 and moved > 0.029)
        # The left leg's twentieth moment, by the ways that go that far: standing's 0.03, and those after it.
        lost = got["walk"]["down"]["not_found"]
        self.assertEqual({way for way, count in lost.items() if count}, set(tool.WAYS) - {tool.EVEN})
        with self.assertRaisesRegex(SystemExit, "the walk: a leg does not reach at half its moments"):
            self.answered(lambda n, k, moved: n == 1 and k < 30 and moved > 0.029)

    def test_how_far_each_way_goes_and_how_alike_they_are(self) -> None:
        every = self.every()
        got = tool.gone(every)["walk"]
        hip = WALK.hip
        # The made-up body goes 0.4 ahead and 0.1 to the side while its foot is down.
        np.testing.assert_allclose(got[tool.FALLS], [0.4 / hip, 0.1 / hip])
        np.testing.assert_allclose(got[tool.STANDS], [0.4 / hip, 0.1 / hip])
        self.assertAlmostEqual(got[tool.WEIGHT], 0.0)
        # From the first moment down to the last, which is the eightieth of ninety-five.
        last = int(np.flatnonzero(every[0].walk.down)[-1])
        self.assertEqual(last, 79)
        self.assertAlmostEqual(got[tool.HIP][1], 0.003 * last / hip)
        np.testing.assert_allclose(got["loose"], [0.004 * last / hip, 0.006 * last / hip])
        # Falling goes ahead as the moments do and the made-up hip goes in as they do.
        np.testing.assert_allclose(got["alike"]["side"], [-1.0, -1.0])
        self.assertAlmostEqual(got["strides_in"], 4.0)
        self.assertAlmostEqual(tool.gone(every)["run"]["strides_in"], 8.0)
        for one in every:
            one.ways[tool.HIP][:, 0] = 0.5 * np.arange(95)
            one.ways[tool.WEIGHT][:, 0] = -0.5 * np.arange(95)
        got = tool.gone(every)["walk"]
        np.testing.assert_allclose(got["alike"]["ahead"], [1.0, 1.0])
        np.testing.assert_allclose(got["alike"]["weight"], [-1.0, -1.0])
        self.assertAlmostEqual(got[tool.WEIGHT], 0.5 * last / hip)
        self.assertAlmostEqual(got[tool.HIP][0], 0.5 * last / hip)

    def test_the_tyrannosaurus_at_each_pace(self) -> None:
        got = tool.rex(WALK, HALF, 1.5)
        self.assertEqual(set(got["paces"]), set(bones_sway.PACES))
        np.testing.assert_allclose(got[tool.STANDS], np.array(over.way(WALK, HALF, 0.0, 1.0).spread) / WALK.hip)
        for name, rate in bones_sway.PACES.items():
            one = got["paces"][name]
            # Two steps a stride.
            np.testing.assert_allclose(one[tool.FALLS], np.array(over.way(WALK, HALF, 1.5, 2.0 / rate).spread) / WALK.hip)
            self.assertAlmostEqual(one["strides_in"], 2.0 / rate / math.sqrt(1.5 / 9.81), places=5)
        self.assertEqual((got["hip_m"], got["paces"]["likeliest"]["steps_a_second"]), (2.0, 0.66))


class Whole(made_few.Deposits):
    """The whole tool on the made-up bird and the made-up Tyrannosaurus."""

    def test_the_whole_tool_and_its_verify(self) -> None:
        film, where = self.film(), self.where
        np.savez(where / "fall.npz", **film)
        mark = clear.marked(film, [told.IN_USE.name])
        (where / "fall.json").write_text(json.dumps({"version": "bones-v24", "height_m": 1.5, "source": {"poses_sha256": mark}}))
        (where / "joined.json").write_text(json.dumps({"both": {"hip_centres_apart": {"carried": 0.4}}}))
        asked: list[Any] = []
        bodies: list[Any] = []

        def reaches(do: Any, jobs: Any, at_once: int) -> list[dict[str, np.ndarray]]:
            asked.append(len(jobs))
            bodies.append([job.body for job in jobs])
            return [{told.LEAN: np.zeros(12 + len(job.leg.joints))} for job in jobs]

        knee = {gait: {part: {"off": {way: 0.1 * n for n, way in enumerate(tool.WAYS)}} for part in ("down", "air")} for gait in bird.GAITS}
        args = ["--bird", str(where / "bird.zip"), "--poses", str(where / "fall.npz"), "--out", str(where / "out" / "over.json"), "--film", str(where / "film" / "one.npz"), "--jobs", "1"]
        said = io.StringIO()
        with (
            mock.patch.object(bird, "SOURCE", self.sources[bird]), mock.patch.object(told, "FELL", where / "fall.json"), mock.patch.object(tool.let_out, "JOINED", where / "joined.json"),
            mock.patch.multiple(told, each=reaches, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5), mock.patch.object(tool, "knees", lambda every, jobs: knee),
            contextlib.redirect_stdout(said),
        ):  # fmt: skip
            tool.main(args)
            tool.main([*args, "--verify"])
            self.assertIn("0.00 thighs off at an even pace, 0.10 as a falling body goes and 0.20 as a standing one does in a bird that walks and", said.getvalue())
            self.assertIn("agrees with", said.getvalue())
            # Two ways at each moment that is drawn.
            self.assertEqual(asked, [2 * len(range(14)[bird.FILMED])] * 2)
            # They are the right leg's own, falling and then standing.
            shown = tool.goings(bird.opened(where / "bird.zip"))[0]
            walk, kept = shown.walk, range(14)[bird.FILMED]
            at, stands = few.phases(walk.down, walk.stride, walk.share), told.prints(walk)
            for n, way in enumerate((tool.FALLS, tool.STANDS)):
                for m, k in enumerate(kept):
                    np.testing.assert_allclose(bodies[0][n * len(kept) + m], tool.place(shown.ways, walk, walk.numbers, way, k, at[k], stands[k])[0])
            table = json.loads((where / "out" / "over.json").read_text())
            self.assertEqual((table["version"], table["stride"]["leg"], table["stride"]["moments"]), ("bones-v31", "tinamou.walk.right", 5))
            self.assertEqual(table["source"]["tyrannosaurus"]["poses_sha256"], mark)
            # The hips are 0.4 apart, so each is 0.2 from the middle.
            np.testing.assert_allclose(table["tyrannosaurus"][tool.STANDS], np.array(over.way(told.tyrannosaurus(film), 0.2, 0.0, 1.0).spread) / 2.0, atol=1e-3)
            np.testing.assert_allclose(table["tyrannosaurus"]["paces"]["slowest"][tool.FALLS], np.array(over.way(told.tyrannosaurus(film), 0.2, 1.5, 2.0 / 0.41).spread) / 2.0, atol=1e-3)
            with np.load(where / "film" / "one.npz") as held:
                self.assertEqual(held["lost"].shape, (2, 5))
                for name in ("falls.joints", "stands.joints", "falls.body", "stands.body"):
                    self.assertTrue(any(one.startswith(name.split(".")[0]) for one in held.files), name)
            table["knee"]["walk"]["down"]["off"][tool.FALLS] = 0.2
            (where / "out" / "over.json").write_text(dump(table))
            with self.assertRaisesRegex(SystemExit, "is not what was found"):
                tool.main([*args, "--verify"])
            (where / "fall.json").write_text(json.dumps({"version": "bones-v24", "height_m": 1.5, "source": {"poses_sha256": "another"}}))
            with self.assertRaisesRegex(SystemExit, "poses are not the ones"):
                tool.main(args)


# Those are tried where they are written.
for _name in [one for one in dir(made_few.Deposits) if one.startswith("test_") and one != "test_the_whole_tool_and_its_verify"]:
    setattr(Whole, _name, None)


if __name__ == "__main__":
    unittest.main()
