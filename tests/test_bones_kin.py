"""A walk guessed from an animal's relatives, on made-up animals, and what the tool asks of a made-up deposit."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import unittest
from collections.abc import Mapping, Sequence
from dataclasses import astuple, replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_few as told
import bones_gator as gator
import bones_kin as tool
import test_bones_few as made_few
from bones import few, kin
from bones.few import Few, Moment
from bones.kin import Relative
from test_bones_few import SOCKET, WALK, WAY, leg, row, walked

# Three animals' walks as shares of their legs, the second's hip a tenth higher on a leg twice as long, and so on.
LOW = Few(hip=0.4, stride=2.0, down=0.7, aside=0.30, ahead=-0.1, tilt=10.0, lift=math.nan, out=math.nan)
MID = Few(hip=0.5, stride=1.8, down=0.8, aside=0.20, ahead=0.0, tilt=12.0, lift=0.1, out=-0.02)
HIGH = Few(hip=0.6, stride=2.4, down=0.6, aside=0.25, ahead=0.1, tilt=20.0, lift=0.3, out=-0.04)
SMALL, LARGER, LARGEST = Relative("small", 0.1, (LOW,)), Relative("larger", 0.2, (MID,)), Relative("largest", 0.4, (HIGH,))
FAMILY = (SMALL, LARGER, LARGEST)
BIRD = Relative("bird", 0.17, (Few(hip=0.8, stride=1.2, down=0.6, aside=0.0, ahead=0.2, tilt=5.0, lift=0.2, out=-0.1),))


class Guessed(unittest.TestCase):
    def alike(self, one: Few, other: Few) -> None:
        np.testing.assert_allclose(astuple(one), astuple(other), atol=1e-12)

    def test_a_leg_is_as_long_as_its_pieces_middles_together(self) -> None:
        joints = np.array([[[0.0, 1.0, 0.0], [0.3, 1.0, 0.0], [0.3, 0.6, 0.0], [0.3 + foot, 0.6, 0.0]] for foot in (0.1, 0.2, 0.9)])
        self.assertAlmostEqual(kin.reach(joints), 0.3 + 0.4 + 0.2)
        self.assertAlmostEqual(kin.reach(joints[:, :2]), 0.3)

    def test_a_number_is_the_middle_of_those_that_have_it(self) -> None:
        self.alike(kin.middle([LOW, MID, HIGH]), Few(0.5, 2.0, 0.7, 0.25, 0.0, 12.0, 0.2, -0.03))
        self.assertTrue(math.isnan(kin.middle([LOW, LOW]).lift))

    def test_every_relative_counts_once(self) -> None:
        often = replace(SMALL, walks=(LOW,) * 9)
        self.alike(kin.guessed([often, LARGER, LARGEST], 1.0, sized=False), kin.guessed(FAMILY, 1.0, sized=False))
        np.testing.assert_allclose(kin.rises([often, LARGER, LARGEST]), kin.rises(FAMILY))
        # Of one relative's own walks the middle one is taken.
        varied = Relative("varied", 1.0, (LOW, MID, HIGH))
        self.alike(kin.guessed([varied], 1.0, sized=False), kin.middle([LOW, MID, HIGH]))
        np.testing.assert_allclose(kin.rises([replace(SMALL, walks=(HIGH, LOW, LOW)), LARGER, LARGEST]), kin.rises(FAMILY))

    def test_the_hip_goes_up_with_the_leg_in_steps_of_ten(self) -> None:
        # A tenth higher for a leg twice as long.
        tenfold, at_a_metre = kin.rises(FAMILY)
        self.assertAlmostEqual(tenfold, 0.1 / math.log10(2.0))
        self.assertAlmostEqual(at_a_metre, 0.4 + 0.1 * math.log2(10.0))
        with self.assertRaisesRegex(ValueError, "all of one size"):
            kin.rises([SMALL, replace(LARGER, reach=0.1)])

    def test_a_guess_is_in_metres_for_a_leg_so_long(self) -> None:
        self.alike(kin.guessed(FAMILY, 0.8), Few(0.7 * 0.8, 2.0 * 0.8, 0.7, 0.25 * 0.8, 0.0, 12.0, 0.2 * 0.8, -0.03 * 0.8))
        self.alike(kin.guessed(FAMILY, 0.8, sized=False), Few(0.5 * 0.8, 2.0 * 0.8, 0.7, 0.25 * 0.8, 0.0, 12.0, 0.2 * 0.8, -0.03 * 0.8))


def stepped(animal: str, size: float = 1.0, walk: Few = WALK, count: int = 30, **more: Any) -> told.Walk:
    """A step of an animal so many times the size, its leg in pieces of half its size, half and what is left."""
    hip, foot, down = walked(walk.times(size), count)
    one = leg(hip, foot, down, animal=animal, name=f"{animal}.{count}", **{"asked": (0, 10), **more})
    joints = np.stack([hip, hip - [0.0, 0.5 * size, 0.0], hip - [0.0, size, 0.0], foot], axis=1) @ WAY.T
    return replace(one, joints=joints)


class Told(unittest.TestCase):
    def test_an_animals_walks_are_shares_of_its_leg(self) -> None:
        got = tool.related([stepped("a"), stepped("b", 2.0), stepped("a")])
        self.assertEqual([(one.name, len(one.walks)) for one in got], [("a", 2), ("b", 1)])
        self.assertAlmostEqual(got[1].reach, 2.0 * got[0].reach)
        self.assertAlmostEqual(got[0].reach, kin.reach(stepped("a").joints))
        for one in got:
            # A leg twice as long and a walk twice as large are the same shares.
            self.assertAlmostEqual(one.walks[0].hip, 2.0 / got[0].reach)
            self.assertAlmostEqual(one.walks[0].stride, 3.0 / got[0].reach)
            self.assertAlmostEqual(one.walks[0].tilt, 10.0)
        with self.assertRaisesRegex(SystemExit, "a's leg is not one length"):
            tool.related([stepped("a"), stepped("a", 1.01)])

    def test_shares_of_the_hips_height_are_told_by_the_middle_hip(self) -> None:
        got = tool.by_hip(FAMILY, 2.0)
        # The strides are 5, 3.6 and 4 hip heights, and the middle hip half the leg.
        self.assertAlmostEqual(got.hip, 1.0)
        self.assertAlmostEqual(got.stride, 4.0)
        self.assertAlmostEqual(got.aside, 0.25 / 0.6)
        self.assertEqual(got.down, 0.7)

    def test_an_animal_is_told_nothing_of_itself(self) -> None:
        walk = stepped("larger", 0.1)
        long = kin.reach(walk.joints)
        got = tool.said(walk, FAMILY, BIRD)
        self.assertEqual(tuple(got), tool.WAYS)
        np.testing.assert_allclose(astuple(got[tool.OWN]), astuple(walk.numbers))
        others = (SMALL, LARGEST)
        for way, sized in ((tool.KIN, False), (tool.SIZED, True)):
            np.testing.assert_allclose(astuple(got[way]), astuple(kin.guessed(others, long, sized)))
        self.assertNotAlmostEqual(got[tool.SIZED].hip, got[tool.KIN].hip)
        self.assertEqual(got[tool.KNOWN], replace(got[tool.KIN], hip=walk.numbers.hip))
        self.assertEqual(got[tool.BY_HIP], tool.by_hip(others, long))
        # Another's walk is told whatever this one's was.
        stranger = replace(LARGER, walks=(HIGH,), reach=9.0)
        for way in tool.WAYS[1:]:
            self.assertEqual(tool.said(walk, (SMALL, stranger, LARGEST), BIRD)[way], got[way], way)

    def test_the_other_lines_numbers_are_taken_all_or_one_at_a_time(self) -> None:
        walk = stepped("larger", 0.1)
        long = kin.reach(walk.joints)
        got = tool.said(walk, FAMILY, BIRD)
        line, sized = got[tool.LINE], got[tool.SIZED]
        for name in ("hip", "stride", "aside", "ahead", "lift", "out"):
            self.assertAlmostEqual(getattr(line, name), long * getattr(BIRD.walks[0], name))
        # The body's tilt is counted from another rest in the bird's file.
        self.assertEqual((line.down, line.tilt), (0.6, sized.tilt))
        for way, name in tool.MIXED.items():
            self.assertEqual(got[way], replace(sized, **{name: getattr(line, name)}))
            self.assertNotEqual(got[way], sized)

    def test_the_bird_is_told_the_alligators_for_its_leg(self) -> None:
        walk = stepped("bird", 0.1)
        got = tool.said_bird(walk, FAMILY)
        self.assertEqual(tuple(got), tool.BIRDS)
        self.assertEqual(got[tool.LINE], replace(kin.guessed(FAMILY, kin.reach(walk.joints)), tilt=walk.numbers.tilt))
        self.assertNotAlmostEqual(got[tool.LINE].tilt, 12.0)
        np.testing.assert_allclose(astuple(got[tool.OWN]), astuple(walk.numbers))

    def test_the_drawn_step_lifts_its_foot_as_it_did(self) -> None:
        whole = stepped("larger", 0.1, count=120)
        got = tool.drawn(whole, FAMILY, BIRD)
        self.assertEqual(tuple(got), tool.DRAWN)
        said = tool.said(whole, FAMILY, BIRD)
        self.assertEqual(got[tool.SIZED], replace(said[tool.SIZED], lift=whole.numbers.lift, out=whole.numbers.out))
        self.assertAlmostEqual(got[tool.SIZED].lift, 0.03)
        self.assertEqual(got[tool.LINE], said[tool.LINE])


class Asked(unittest.TestCase):
    def test_every_way_is_asked_at_every_moment_the_foot_is_down(self) -> None:
        one, two = stepped("a", count=40, asked=(0, 10, 35)), stepped("b", count=30, asked=(5,))
        by = [{way: replace(WALK, hip=1.0 + 0.1 * n) for n, way in enumerate(tool.WAYS)}, {way: WALK for way in tool.BIRDS}]
        jobs, of = tool.asked([one, two], by)
        # Moment 35 of the first is in the air.
        self.assertEqual(of, [(0, way, k) for way in tool.WAYS for k in (0, 10)] + [(1, way, 5) for way in tool.BIRDS])
        for job, (n, way, k) in zip(jobs, of, strict=True):
            self.assertEqual((job.seed, job.leans, job.picks), (1000 * n + k, (told.LEAN,), tool.PICKS if way in tool.PICKED else 0))
            hip = WAY.T @ (job.body[:3, :3] @ SOCKET + job.body[:3, 3])
            self.assertAlmostEqual(hip[1], 0.5 + by[n][way].hip)
            # So far through its time down as the record says: the second is one time down, whose last moment is its end.
            self.assertAlmostEqual(hip[0], -0.2 - 1.8 * (0.5 - k / (30, 29)[n]))
        self.assertGreater(tool.PICKS, 0)

    def test_a_moment_is_told_as_its_way_says(self) -> None:
        walk = stepped("a")
        body, ground = tool.tell({"one": replace(WALK, hip=3.0), "other": WALK}, walk, WALK, "one", 3, Moment(True, 0.5), np.array([0.0, 0.5, -1.0]))
        np.testing.assert_allclose(WAY.T @ (body[:3, :3] @ SOCKET + body[:3, 3]), [-0.2, 3.5, -1.1])
        np.testing.assert_allclose(WAY.T @ ground[:3, 3], [0.0, 0.5, -1.0], atol=1e-12)


class Sums(unittest.TestCase):
    def setUp(self) -> None:
        # Two animals of one step, and one of three.
        self.walkers = [stepped("small", 0.1), stepped("larger", 0.2), stepped("largest", 0.4), stepped("largest", 0.4), stepped("largest", 0.4)]
        self.of = [(n, way, k) for n in range(5) for way in tool.WAYS for k in (0, 10, 20)]

    def answers(self, knees: Mapping[tuple[int, str], Sequence[float]], none: Mapping[tuple[int, str], float], of: Any = None) -> list[dict[str, np.ndarray]]:
        """Poses whose knees are so many thighs off at each of three moments: a tenth where none is told, and by no rule two tenths."""
        out = []
        for n, way, k in of or self.of:
            hip, knee, ankle = self.walkers[n].joints[k, :3]
            thigh = float(np.linalg.norm(knee - hip))
            by = knees.get((n, way), (0.1,) * 3)[k // 10]
            drawn = [row(hip, knee + [thigh * none.get((n, way), 0.2), 0.0, 0.0], ankle)] if way in tool.PICKED else []
            # Its hip is off as well, which is no matter to where the knee is.
            out.append({told.LEAN: np.full(21, np.nan) if math.isinf(by) else row(hip + [0.0, 0.0, 0.3 * thigh], knee + [thigh * by, 0.0, 0.0], ankle), "none": np.array(drawn).reshape(-1, 21)})
        return out

    def test_a_walk_is_told_by_its_middle_moment(self) -> None:
        rule, none, lost = tool.knees(self.walkers, self.of, self.answers({(0, tool.SIZED): (0.5, 0.2, math.inf)}, {(1, tool.OWN): 0.7}))
        self.assertAlmostEqual(rule[0, tool.SIZED], 0.5)
        self.assertAlmostEqual(rule[1, tool.SIZED], 0.1)
        self.assertAlmostEqual(none[1, tool.OWN], 0.7)
        self.assertEqual(set(none), {(n, way) for n in range(5) for way in tool.PICKED})
        self.assertEqual((lost[0, tool.SIZED], lost[1, tool.SIZED]), (1, 0))

    def test_every_animal_counts_once_by_its_middle_step(self) -> None:
        never = (math.inf,) * 3
        knees = {
            (0, tool.SIZED): (0.3,) * 3, (1, tool.SIZED): (0.5,) * 3, (2, tool.SIZED): (0.6,) * 3, (3, tool.SIZED): (0.8,) * 3, (4, tool.SIZED): (0.9,) * 3,
            (0, tool.KIN): (0.4,) * 3, (1, tool.KIN): (0.4,) * 3, (2, tool.KIN): (0.85,) * 3, (3, tool.KIN): (0.85,) * 3,
            (0, "line_hip"): never, (1, "line_hip"): never,
        }  # fmt: skip
        none = {(0, tool.SIZED): 0.35, (1, tool.SIZED): 0.45, (2, tool.SIZED): 0.95, (3, tool.SIZED): 0.9, (4, tool.SIZED): 0.7}
        family = [LARGEST, SMALL, LARGER]
        got = tool.summed(self.walkers, family, {"small": 1.0, "larger": 2.0, "largest": 3.0}, self.of, self.answers(knees, none))
        # The smallest first.
        self.assertEqual([(name, one["weight_kg"], one["leg_m"], one["steps"]) for name, one in got["animals"].items()], [("small", 1.0, 0.1, 1), ("larger", 2.0, 0.2, 1), ("largest", 3.0, 0.4, 3)])
        self.assertAlmostEqual(got["animals"]["largest"]["knee"][tool.SIZED], 0.8)
        self.assertAlmostEqual(got["animals"]["largest"]["none"][tool.SIZED], 0.9)
        self.assertAlmostEqual(got["all"][tool.SIZED]["knee"], 0.5)
        self.assertAlmostEqual(got["all"][tool.SIZED]["steps"], 0.6)
        self.assertAlmostEqual(got["none"][tool.SIZED], 0.45)
        self.assertEqual((got["moments"], got["steps"]), (15, 5))
        # Nearer than without its size for the first and the third, and than no rule likewise.
        self.assertEqual({way: got["nearer"][way] for way in (tool.KIN, "none", tool.OWN, "line_hip")}, {tool.KIN: 2, "none": 2, tool.OWN: 0, "line_hip": 2})
        self.assertEqual(set(got["nearer"]), {*tool.WAYS, "none"} - {tool.SIZED})
        # Where most legs do not reach there is no number.
        self.assertEqual((got["animals"]["small"]["knee"]["line_hip"], got["all"]["line_hip"]), (None, {"knee": None, "steps": got["all"]["line_hip"]["steps"], "not_found": 6}))
        self.assertAlmostEqual(got["all"]["line_hip"]["steps"], 0.1)
        # An animal's hip is put where the others and its size put it.
        self.assertAlmostEqual(got["animals"]["larger"]["hip_by_size"], 0.5)
        self.assertAlmostEqual(got["animals"]["small"]["hip_by_size"], 0.4)
        self.assertAlmostEqual(got["animals"]["small"]["hip_by_kin"], 0.55)
        self.assertEqual(got["animals"]["small"]["numbers"], {"hip": 0.4, "stride": 2.0, "down": 0.7, "aside": 0.3, "ahead": -0.1, "tilt": 10.0})

    def test_two_that_do_not_reach_are_neither_the_nearer(self) -> None:
        never = (math.inf,) * 3
        knees = {(0, tool.SIZED): never, (0, tool.KIN): never, **{(n, tool.SIZED): (0.05,) * 3 for n in range(1, 5)}}
        got = tool.summed(self.walkers, FAMILY, {"small": 1.0, "larger": 2.0, "largest": 3.0}, self.of, self.answers(knees, {}))
        self.assertEqual((got["nearer"][tool.KIN], got["nearer"][tool.OWN], got["nearer"]["none"]), (2, 2, 2))

    def test_how_unlike_the_animals_are_by_the_leg_and_by_the_hip(self) -> None:
        got = tool.unlike(FAMILY)
        self.assertEqual({name: set(one) for name, one in got.items()}, {"hip": {"leg"}, "stride": {"leg", "hip"}, "aside": {"leg", "hip"}})
        self.assertAlmostEqual(got["hip"]["leg"], 1.5)
        self.assertAlmostEqual(got["stride"]["leg"], 2.4 / 1.8)
        self.assertAlmostEqual(got["stride"]["hip"], 5.0 / 3.6)
        self.assertAlmostEqual(got["aside"]["hip"], 0.75 / 0.4)

    def test_the_line_is_drawn_with_the_largest_and_without(self) -> None:
        bent = replace(LARGEST, walks=(replace(HIGH, hip=0.9),))
        got = tool.rising([bent, SMALL, LARGER])
        self.assertAlmostEqual(got["but_the_largest"]["tenfold"], 0.1 / math.log10(2.0))
        self.assertAlmostEqual(got["all"]["tenfold"], 0.25 / math.log10(2.0))
        self.assertAlmostEqual(got["but_the_largest"]["at_a_metre"], 0.4 + 0.1 * math.log2(10.0))

    def test_the_bird_is_told_by_both_its_legs(self) -> None:
        of = [(n, way, k) for n in range(2) for way in tool.BIRDS for k in (0, 10, 20)]
        found = self.answers({(0, tool.LINE): (1.0, 1.2, math.inf), (1, tool.LINE): (0.8,) * 3}, {(0, tool.OWN): 0.3, (1, tool.OWN): 0.5}, of)
        got = tool.birded(self.walkers[:2], of, found, BIRD)
        self.assertAlmostEqual(got["knee"][tool.LINE], 1.0)
        self.assertAlmostEqual(got["knee"][tool.OWN], 0.1)
        self.assertAlmostEqual(got["none"][tool.OWN], 0.4)
        self.assertEqual((got["not_found"], got["moments"], got["leg_m"]), ({tool.OWN: 0, tool.LINE: 1}, 6, 0.17))
        self.assertEqual(got["numbers"], {"hip": 0.8, "stride": 1.2, "down": 0.6, "aside": 0.0, "ahead": 0.2})


class Whole(unittest.TestCase):
    """The whole tool on the made-up deposits."""

    where: Any
    sources: Any

    @classmethod
    def setUpClass(cls) -> None:
        made_few.Deposits.setUpClass.__func__(cls)  # type: ignore[attr-defined]

    def test_the_whole_tool_and_its_verify(self) -> None:
        where, asked, played = self.where, [], []
        # Of the last step nobody timed the stride.
        gaits = {gator.WHOLE: (0.5, 0.6), "al05f07": (0.8, 0.5), "al07f01": (0.8, 0.5), "al10f04": (0.8, 0.5)}
        long = {"al05": 0.2, "al07": 0.1, "al10": 0.05}

        def related(walkers: Sequence[told.Walk]) -> list[Relative]:
            names = list(dict.fromkeys(one.animal for one in walkers))
            return [BIRD] if len(names) == 1 else [Relative(name, long[name], (replace(MID, hip=0.4 + long[name]),)) for name in names]

        def reaches(do: Any, jobs: Any, at_once: int) -> list[dict[str, np.ndarray]]:
            asked.append(jobs)
            return [{told.LEAN: np.zeros(12 + len(job.leg.joints)), "none": np.zeros((min(job.picks, 1), 12 + len(job.leg.joints)))} for job in jobs]

        def plays(do: Any, jobs: Any, at_once: int) -> list[dict[str, np.ndarray]]:
            played.append([job.body for job in jobs])
            return [{told.LEAN: np.zeros(12 + len(job.leg.joints))} for job in jobs]

        args = ["--bird", str(where / "bird.zip"), "--steps", str(where / "steps.zip"), "--out", str(where / "out" / "kin.json"), "--film", str(where / "film" / "alligator.npz"), "--jobs", "1"]
        said = io.StringIO()
        with (
            mock.patch.object(bird, "SOURCE", self.sources[bird]), mock.patch.object(gator, "SOURCE", self.sources[gator]),
            mock.patch.multiple(tool, each=reaches, related=related), mock.patch.multiple(told, each=plays, gaited=lambda path: gaits, paces=lambda deposit, gait: 20.0, timed=lambda down, stride: 0.5),
            contextlib.redirect_stdout(said),
        ):  # fmt: skip
            tool.main(args)
            deposit, (steps, whole, _) = bird.opened(where / "bird.zip"), gator.opened(where / "steps.zip")
            every = told.alligators(steps, whole, gaits)
            legs = [one for one in told.birds(deposit) if one.kind == "tinamou.walk"]
            tool.main([*args, "--verify"])
            self.assertIn("agrees with", said.getvalue())
            stand = [one for one in every if one.kind == "alligator"]
            self.assertEqual([one.animal for one in stand], ["al05", "al05", "al07", "al10"])
            # Each step is told what the others of its own animals' relatives give, and each of the bird's legs what the alligators do.
            family = related(stand)
            wanted, _ = tool.asked(stand, [tool.said(one, family, BIRD) for one in stand])
            more, _ = tool.asked(legs, [tool.said_bird(one, family) for one in legs])
            self.assertEqual([len(jobs) for jobs in asked], [len(tool.WAYS) * sum(len(one.asked) for one in stand) + len(tool.BIRDS) * sum(int(one.down[list(one.asked)].sum()) for one in legs)] * 2)
            for job, one in zip(asked[0], [*wanted, *more], strict=True):
                np.testing.assert_allclose(job.body, one.body)
            table = json.loads((where / "out" / "kin.json").read_text())
            self.assertEqual((table["version"], table["source"]), ("bones-v32", {"bird": self.sources[bird], "alligator": self.sources[gator]}))
            self.assertEqual([(name, one["steps"]) for name, one in table["animals"].items()], [("al10", 1), ("al07", 1), ("al05", 2)])
            self.assertEqual({name: one["weight_kg"] for name, one in table["animals"].items()}, {one.animal: one.weight for one in steps})
            self.assertEqual((table["steps"], table["stride"]["leg"], table["stride"]["moments"]), (4, f"alligator.air.{gator.WHOLE}", 9))
            self.assertEqual(table["tinamou"]["leg_m"], 0.17)
            # The drawn step's body is put where the other alligators' numbers put it, and then where the bird's do.
            swung = next(one for one in every if one.name == tool.SHOWN)
            sayings = tool.drawn(swung, related(stand), BIRD)
            at, stands = few.phases(swung.down, swung.stride, swung.share), told.prints(swung)
            for n, way in enumerate(tool.DRAWN):
                for k in range(9):
                    np.testing.assert_allclose(played[0][9 * n + k], tool.tell(sayings, swung, swung.numbers, way, k, at[k], stands[k])[0])
                self.assertEqual(table["stride"]["told"][way]["stride"], float(f"{sayings[way].stride:.4g}"))
            table["all"][tool.SIZED]["knee"] += 0.01
            (where / "out" / "kin.json").write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "not what was found: .*sized"):
                tool.main([*args, "--verify"])
        with np.load(where / "film" / "alligator.npz", allow_pickle=False) as drawn:
            self.assertEqual((len(drawn["times"]), drawn["lost"].shape, drawn["down"].tolist()), (9, (2, 9), [False] * 3 + [True] * 6))
            for n, way in enumerate(tool.DRAWN):
                np.testing.assert_allclose(drawn[f"{way}.world"][:, 0], np.array(played[0][9 * n : 9 * n + 9]))


if __name__ == "__main__":
    unittest.main()
