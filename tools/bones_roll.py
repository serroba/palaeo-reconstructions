"""Find about which point a living foot turns while it stands, and stand the rule's foot on that point.

    build/env/.venv/bin/python -I tools/bones_roll.py --bird pcbi.1008843.s006.zip --steps osim_analysis.zip

Until now the rule turned every foot about the base of its toes. That is a
joint in the bird's model. In the alligator's the foot and its toes are one
stiff piece, and a living one rolls on to its toes. Here
`tools/bones/roll.py` finds the point of each recorded foot that moves least
while the foot is down.

Every alligator is then told only the others' numbers and the others' point,
as Bones V32 told it their numbers, and its knee is held against the recorded
one. The bird is asked the same, told its own numbers since it has no
relatives here. Last, the enlarged leg of Bones V33 is stood on such a foot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_far as farther
import bones_few as told
import bones_gator as gator
import bones_kin as related
import numpy as np
from bones import few, kin, legs, roll, simm
from bones.few import Few
from bones.kin import Relative
from bones.recorded import answered, each
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_far import CUT, HIGH, LINE, LOW, Enlarged
from bones_few import Walk
from bones_kin import OWN, SIZED

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v34"
OUT = ROOT / "docs" / "bones" / "v34" / "roll.json"
FILM = ROOT / "build" / "bones" / "v34" / "alligator.npz"
# What the rule's foot turns about: the base of the toes, as until now, or a point under them.
TOES, ROLLS = "toes", "rolls"
FEET = (TOES, ROLLS)
WAYS = (SIZED, CUT, OWN)
# How far ahead of the base of the toes a point is looked for, and those the knees are found for, in lengths of the leg.
LOOKED = (-0.3, 0.5)
AHEAD = tuple(round(0.05 * n, 2) for n in range(-1, 6))
# The fewest moments a time down has to have for its point to be found.
FEWEST = 6
JOBS = 8
AGREES, WRITTEN = 6e-3, 4

ABOUT = {
    "units": "lengths of the animal's leg, from the hip by way of the knee and the ankle to the base of the toes, for points, strides and heights; the animal's own thighs for knees; metres and degrees where named",
    "point": "for each animal, its middle step's. ahead: how far ahead of the base of the toes, along the foot as it lies flat, the point is that moves least while the foot is down. strays: how far that point is from its own middle place, on the average. base_strays: the same for the base of the toes. middle: the middle one of the eight alligators' ahead."
    " A bird's are the middle ones of its two legs",
    "feet": "toes: the rule's foot turns about the base of its toes, as in every study before. rolls: about the point as far ahead as the middle one of the other alligators'. Every number of a walk is read, and told, by the same point",
    "knee": "how far off the knee is with the foot on the ground, each of the eight alligators counted once. sized: told the others' numbers and its size, as in docs/bones/v32. cut: the same but the stride no longer than the leg reaches, as in docs/bones/v33. own: told its own numbers, and still the others' point."
    " none: the same for a pose picked by no rule. not_found: moments at which the leg does not reach. nearer: for how many of the eight the knee is nearer when the foot rolls",
    "where": "how far off the knee is with the foot turning about a point so far ahead of the base of the toes. alligator: the middle one of eight, told the others' numbers and its size. The bird is told its own numbers, and the middle one of its two legs is given. No number: at half the moments or more the leg does not reach",
    "stride": "the stride each alligator took, and the longest its leg reaches with each foot. kin: told the others' numbers. own: told its own",
    "deinosuchus": "the enlarged leg of docs/bones/v33, told all eight alligators' numbers, with each foot. hip: low, as the middle alligator's; high, as the largest one's; line, by its size alone. longest: the longest stride it reaches. stride: that or the alligators' middle one, whichever is shorter."
    " lost_down, lost_air: moments of 68 at which the leg does not reach, with the foot down and in the air. thigh, knee: halfway through the foot's time down, how far from plumb and how far bent. under: how far the lowest point of the foot goes below the ground while it is down",
    "step": "the one alligator recorded with its swing, told the others' numbers and its own lift, as drawn. under: how far the lowest point of the foot goes below where it is with the foot flat, in legs. quickest: the most the knee moves about the hip from one moment to the next, in thighs",
    "not_measured": "toes that bend, which these alligators' models do not have; whether a Deinosuchus's foot rolled so",
}  # fmt: skip


@dataclass(frozen=True)
class Still:
    """The point of a foot that moves least while it is down, in lengths of the leg."""

    ahead: float
    strays: float
    base_strays: float


def fail(message: str) -> None:
    raise SystemExit(f"bones roll: {message}")


def footed(walk: Walk) -> tuple[Array, Array]:
    """The way ahead of the foot as it lies flat, and where the point the ground is under is, at every moment and along the ground's axes."""
    free, foot = legs.wide(walk.model), roll.foot_of(walk.model, walk.leg)
    point, ways = roll.stood(walk.model, walk.leg)
    ahead, places = [], []
    for body, row in zip(walk.body, walk.angles, strict=True):
        world = body @ simm.placed(free, dict(zip(walk.leg.joints, (float(v) for v in row), strict=True)), walk.leg.body)[foot]
        ahead.append(walk.axes.T @ world[:3, :3] @ ways[:, 0])
        places.append(walk.axes.T @ simm.moved(point[None], world)[0])
    return np.array(ahead), np.array(places)


def still(walk: Walk) -> Still:
    """The stillest point of a walk's foot: the middle one of its times down."""
    long = kin.reach(walk.joints)
    ahead, places = footed(walk)
    found = []
    for on, first, last in few.spans(walk.down):
        if on and last - first >= FEWEST:
            at = places[first:last] / long
            found.append((*roll.stillest(ahead[first:last], at, *LOOKED), float(roll.middle(at)[1].mean())))
    if not found:
        fail(f"{walk.name}: the foot is not down for long enough")
    return Still(*(float(np.median(row)) for row in zip(*found, strict=True)))


def middle(points: Sequence[Still]) -> Still:
    return Still(*(float(np.median(row)) for row in zip(*((one.ahead, one.strays, one.base_strays) for one in points), strict=True)))


def others(points: Mapping[str, Still], but: str) -> float:
    """How far ahead of the base of its toes an animal's foot turns, by the other animals' only."""
    return float(np.median([one.ahead for name, one in points.items() if name != but]))


def rolled(walk: Walk, by: float) -> Walk:
    """The same recorded walk, told by the point of the foot so far ahead of the one it was told by, in lengths of the leg. No bone is moved."""
    metres = by * kin.reach(walk.joints)
    ahead, places = footed(walk)
    at = (places + metres * ahead) @ walk.axes.T
    ground, joints = walk.ground.copy(), walk.joints.copy()
    ground[:, :3, 3] = joints[:, 3] = at
    return replace(walk, model=roll.about(walk.model, walk.leg, np.array([metres, 0.0, 0.0])), ground=ground, joints=joints)


def told_by(walkers: Sequence[Walk], longs: Mapping[str, float], by: float) -> tuple[list[Walk], list[Relative]]:
    """Every walk told by one point of the foot, and the animals with their numbers read by it. A leg is still as long as to the base of the toes."""
    rows = [rolled(walk, by) for walk in walkers]
    return rows, [Relative(name, long, tuple(row.numbers.times(1.0 / long) for row in rows if row.animal == name)) for name, long in longs.items()]


def longest(relatives: Sequence[Relative], rows: Sequence[Walk], name: str, how: str) -> tuple[Any, Few, float]:
    """What is asked to find how far an animal's leg reaches, told the others' numbers or its own."""
    me = next(one for one in relatives if one.name == name)
    numbers = kin.middle(me.walks).times(me.reach) if how == OWN else kin.guessed([one for one in relatives if one is not me], me.reach)
    return farther.bones_of(next(row for row in rows if row.animal == name)), numbers, me.reach


def kneed(rows: Sequence[Walk], sayings: Sequence[Mapping[str, Few]], jobs: int) -> dict[str, dict[str, Any]]:
    """How far off the knee is by each way of telling, every animal counted once by its middle step, by the rule and by none, with the foot down."""
    asked, of = related.asked(rows, sayings)
    rule, none, lost = related.knees(rows, of, each(answered, asked, jobs))
    names = list(dict.fromkeys(row.animal for row in rows))
    out = {}
    for way in sayings[0]:
        by = {name: [float(np.median([found[n, way] for n, row in enumerate(rows) if row.animal == name])) for found in (rule, none) if (0, way) in found] for name in names}
        out[way] = {"knee": related.reached(np.median([one[0] for one in by.values()])), "animals": {name: related.reached(one[0]) for name, one in by.items()}, "not_found": sum(lost[n, way] for n in range(len(rows)))}
        if len(by[names[0]]) > 1:
            out[way]["none"] = float(np.median([one[1] for one in by.values()]))
    return out


def nearer(knees: Mapping[str, Mapping[str, Mapping[str, Any]]], way: str) -> int:
    """For how many animals the knee is nearer when the foot rolls. One that is not found is farther off than any."""
    toes, rolls = ({name: math.inf if knee is None else knee for name, knee in knees[foot][way]["animals"].items()} for foot in FEET)
    return sum(rolls[name] < toes[name] for name in toes)


def where(walkers: Sequence[Walk], birds: Sequence[Walk], longs: Mapping[str, float], jobs: int) -> dict[str, dict[str, float | None]]:
    """How far off the knee is with the foot turning about each of several points."""
    out: dict[str, dict[str, float | None]] = {"alligator": {}, **{f"tinamou.{gait}": {} for gait in bird.GAITS}}
    for by in AHEAD:
        rows, relatives = told_by(walkers, longs, by)
        out["alligator"][f"{by:.2f}"] = kneed(rows, [{"told": kin.guessed([one for one in relatives if one.name != row.animal], longs[row.animal])} for row in rows], jobs)["told"]["knee"]
        for gait in bird.GAITS:
            legs_of = [rolled(walk, by) for walk in birds if walk.kind == f"tinamou.{gait}"]
            out[f"tinamou.{gait}"][f"{by:.2f}"] = kneed(legs_of, [{"told": row.numbers} for row in legs_of], jobs)["told"]["knee"]
    return out


def stood_on(animal: Enlarged, by: float) -> Enlarged:
    """The enlarged leg with its foot turning about a point so far ahead of the base of its toes, in lengths of the leg."""
    bones = animal.bones
    return replace(animal, bones=replace(bones, model=roll.about(bones.model, bones.leg, np.array([by * animal.reach, 0.0, 0.0]))))


def enlarged(animal: Enlarged, relatives: Sequence[Relative], lifted: Few, jobs: int) -> dict[str, Any]:
    """The enlarged leg at three heights of its hip, with whichever foot it and the relatives were told by."""
    long, guess = animal.reach, kin.guessed(relatives, animal.reach)
    high = farther.heights(relatives, long)
    most = dict(zip(high, each(farther.longest, [(animal.bones, replace(guess, hip=share * long), long) for share in high.values()], jobs), strict=True))
    out: dict[str, Any] = {}
    for way, share in high.items():
        numbers = replace(guess, hip=share * long, stride=min(guess.stride, most[way] * long), lift=lifted.lift * long, out=lifted.out * long)
        out[way] = {"hip": share, "hip_m": share * long, "longest": most[way], "stride": numbers.stride / long, "stride_m": numbers.stride}
        if way == LINE:
            continue
        rows = farther.strided(animal.bones, numbers, farther.MOMENTS, jobs)
        down, there = np.array([farther.moment(numbers, k, farther.MOMENTS).down for k in range(farther.MOMENTS)]), np.isfinite(rows).all(axis=1)
        stands, middle_one = rows[down & there], rows[int(down.sum()) // 2]
        joints = middle_one[:12].reshape(4, 3)
        out[way] |= {
            "lost_down": int((down & ~there).sum()), "lost_air": int((~down & ~there).sum()),
            "thigh": farther.plumb(joints[1] - joints[0])[0], "knee": float(middle_one[12 + animal.bones.leg.joints.index(animal.bones.leg.knee)]),
            "under_m": farther.under(animal, farther.carried(animal, numbers, stands)["right"], np.ones(len(stands), dtype=bool)),
        }  # fmt: skip
    return out


def sunk(walk: Walk, angles: Array, bodies: Array, points: Array) -> Array:
    """How high the lowest of a foot's points is over the ground's axes at every moment of a walk, posed so."""
    free, foot = legs.wide(walk.model), roll.foot_of(walk.model, walk.leg)
    worlds = [body @ simm.placed(free, dict(zip(walk.leg.joints, (float(v) for v in row), strict=True)), walk.leg.body)[foot] for body, row in zip(bodies, angles, strict=True)]
    return np.array([(simm.moved(points, world) @ walk.axes)[:, 1].min() for world in worlds])


def flat(low: Array) -> float:
    """How high the lowest point of a recorded foot is while it lies flat: the middle one of the first half of its time down."""
    return float(np.median(low[: max(1, len(low) // 2)]))


def stepped(swung: Walk, sayings: Mapping[str, tuple[Walk, Few]], points: Array, jobs: int) -> tuple[dict[str, Any], dict[str, list[dict[str, Array]]], dict[str, Array], Array]:
    """The step with its swing, with each foot: how far off the knee is, how deep the toes go and how the knee jumps, and the poses."""
    moments, long = range(len(swung.down)), kin.reach(swung.joints)
    down = swung.down
    recorded = sunk(swung, swung.angles, swung.body, points)[down]
    rests = flat(recorded)
    out: dict[str, Any] = {"moments": len(moments), "recorded": {"under": (rests - float(recorded.min())) / long, "quickest": farther.quickest(swung.joints @ swung.axes, False)}}
    poses, bodies, lost = {}, {}, []
    for foot, (walk, numbers) in sayings.items():
        rows, by, gone = told.played(walk, moments, jobs, (foot,), partial(related.tell, {foot: numbers}))
        angles = np.array([row[foot][12:] for row in rows])
        joints = np.array([row[foot][:12].reshape(4, 3) for row in rows])
        low = sunk(walk, angles, by[foot], points)[down & ~gone[0]]
        out[foot] = {**told.strode(walk, moments, rows, gone, (foot,))[foot], "under": (rests - float(low.min())) / long, "quickest": farther.quickest(joints @ walk.axes, False)}
        poses[foot], bodies[foot] = rows, by[foot]
        lost.append(gone[0])
    return out, poses, bodies, np.array(lost)


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the drawn step's poses are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many moments are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    birds = told.birds(bird.opened(args.bird))
    steps, whole, shapes = gator.opened(args.steps)
    every = told.alligators(steps, whole, told.gaited(args.steps))
    walkers, swung = [one for one in every if one.kind == "alligator"], next(one for one in every if one.kind != "alligator")
    longs = {name: kin.reach(next(one for one in walkers if one.animal == name).joints) for name in dict.fromkeys(one.animal for one in walkers)}
    longs = dict(sorted(longs.items(), key=lambda one: one[1]))
    points = {name: middle([still(one) for one in walkers if one.animal == name]) for name in longs}
    ours = middle(list(points.values())).ahead

    # Each animal's walk and the others' numbers, all told by the one point it is to be told by.
    by_foot = {TOES: dict.fromkeys(longs, told_by(walkers, longs, 0.0)), ROLLS: {name: told_by(walkers, longs, others(points, name)) for name in longs}}
    asked = {(foot, name, how): longest(by_foot[foot][name][1], by_foot[foot][name][0], name, how) for foot in FEET for name in longs for how in (SIZED, OWN)}
    most = dict(zip(asked, each(farther.longest, list(asked.values()), args.jobs), strict=True))
    knees: dict[str, Any] = {}
    for foot in FEET:
        rows, sayings = [], []
        for name in longs:
            mine, relatives = by_foot[foot][name]
            guess = kin.guessed([one for one in relatives if one.name != name], longs[name])
            for row in (one for one in mine if one.animal == name):
                rows.append(row)
                sayings.append({SIZED: guess, CUT: replace(guess, stride=min(guess.stride, most[foot, name, SIZED] * longs[name])), OWN: row.numbers})
        knees[foot] = kneed(rows, sayings, args.jobs)

    animal = farther.enlarged(args.steps, gator.ranges(steps, farther.ANIMAL))
    large = {}
    for foot, by in ((TOES, 0.0), (ROLLS, ours)):
        lifted = rolled(swung, by).numbers.times(1.0 / kin.reach(swung.joints))
        large[foot] = enlarged(stood_on(animal, by), told_by(walkers, longs, by)[1], lifted, args.jobs)

    drawn = {}
    for foot, by in ((TOES, 0.0), (ROLLS, others(points, swung.animal))):
        walk, relatives = rolled(swung, by), by_foot[foot][swung.animal][1]
        guess = kin.guessed([one for one in relatives if one.name != swung.animal], longs[swung.animal])
        drawn[foot] = (walk, replace(guess, lift=walk.numbers.lift, out=walk.numbers.out))
    sole = np.concatenate([shapes[f"bone.{gator.FOOT}.{file}.points"] for file in gator.BONES[gator.FOOT]])
    step, poses, bodies, lost = stepped(swung, drawn, sole, args.jobs)

    result: dict[str, Any] = {
        "point": {
            **{name: vars(one) for name, one in points.items()},
            **{f"tinamou.{gait}": vars(middle([still(one) for one in birds if one.kind == f"tinamou.{gait}"])) for gait in bird.GAITS},
            "middle": ours,
        },
        "knee": {**knees, "nearer": {way: nearer(knees, way) for way in WAYS}},
        "where": where(walkers, birds, longs, args.jobs),
        "stride": {
            name: {"took": kin.middle(next(one for one in by_foot[TOES][name][1] if one.name == name).walks).stride, **{foot: {"kin": most[foot, name, SIZED], "own": most[foot, name, OWN]} for foot in FEET}}
            for name in longs
        },
        "deinosuchus": {"leg_m": animal.reach, "moments": farther.MOMENTS, **large},
        "step": {"leg": swung.name, **step},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": {"bird": bird.SOURCE, "alligator": gator.SOURCE}, **tidy(result, WRITTEN)}
    line = (
        f"bones roll: living alligators' feet turn {ours:.2f} of a leg ahead of the base of the toes; turned there, their knees are {knees[ROLLS][SIZED]['knee']:.2f} thighs off and not {knees[TOES][SIZED]['knee']:.2f}, nearer in {nearer(knees, SIZED)} of {len(longs)}"
        f"; {farther.ANIMAL} strides {large[ROLLS][LOW]['stride_m']:.2f} and {large[ROLLS][HIGH]['stride_m']:.2f} m and not {large[TOES][LOW]['stride_m']:.2f} and {large[TOES][HIGH]['stride_m']:.2f}"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    rows_of = [{foot: poses[foot][k][foot] for foot in FEET} for k in range(len(swung.down))]
    np.savez_compressed(args.film, **{**gator.shown(whole, rows_of, shapes, FEET, bodies), "down": swung.down, "lost": lost})  # type: ignore[arg-type]
    print(line)


if __name__ == "__main__":
    main()
