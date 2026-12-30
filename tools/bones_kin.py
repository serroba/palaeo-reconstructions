"""Tell each alligator only what the other alligators do, and see how far off its leg then is.

    build/env/.venv/bin/python -I tools/bones_kin.py --bird pcbi.1008843.s006.zip --steps osim_analysis.zip

Bones V29 told the rule eight numbers of the very walk it was to pose. An
animal that is only bones has none. Here every alligator is told the numbers
of the others, by `tools/bones/kin.py`, and its own bones. The ranges of its
joints come from the others too, as they always have here.

It is also told a living bird's numbers, all of them and one at a time, which
says whether the numbers have to come from an animal's own line. And the bird
is told the alligators'.

Only the time the foot is on the ground is asked. One alligator's swing was
recorded, and no other could be told of it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import astuple, replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_few as told
import bones_gator as gator
import numpy as np
from bones import few, kin
from bones.few import Few
from bones.kin import Relative
from bones.recorded import Asked, answered, each
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_few import Walk

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v32"
OUT = ROOT / "docs" / "bones" / "v32" / "kin.json"
FILM = ROOT / "build" / "bones" / "v32" / "alligator.npz"
# What an animal is told: its own numbers; the others' as shares of the leg, without and with its size; as shares of the hip's height; the others' but its own hip's height; and those of an animal of the other line.
OWN, KIN, SIZED, BY_HIP, KNOWN, LINE = "own", "kin", "sized", "by_hip", "known", "line"
# The others' with its size, but one number from the other line.
MIXED = {f"line_{name}": name for name in ("hip", "stride", "down", "aside", "ahead")}
WAYS = (OWN, KIN, SIZED, BY_HIP, KNOWN, LINE, *MIXED)
# Those a pose picked by no rule is found for as well, and those the bird is told, which has no recorded relative.
PICKED, BIRDS = (OWN, SIZED, LINE), (OWN, LINE)
PICKS, JOBS = 8, 8
# The step that is drawn, and the two ways of telling drawn on it.
SHOWN, DRAWN = f"alligator.air.{gator.WHOLE}", (SIZED, LINE)
TINAMOU = "tinamou"
AGREES, WRITTEN = 2e-3, 4

ABOUT = {
    "units": "shares of the animal's own thigh from hip to knee for the knee; shares of the leg, from the hip by way of the knee and the ankle to the base of the toes, for the numbers; metres for the leg, kilograms, and degrees",
    "ways": "own: the eight numbers of that very step, as in docs/bones/v29. kin: each number the middle one of the other alligators', as a share of the leg. sized: the same, but the hip's height by the length of the leg, on a straight line through the others."
    " by_hip: the others' as shares of the hip's height, which is the middle one of the others'. known: kin, but the hip's height its own. line: a walking tinamou's numbers as shares of the leg, for an alligator, and the alligators' with its size, for the tinamou."
    " line_hip, line_stride, line_down, line_aside, line_ahead: sized, but that one number the tinamou's",
    "tilt": "every file counts the body's tilt from a rest of its own, so an alligator told the tinamou's numbers keeps the other alligators' tilt, and the tinamou its own",
    "animals": "numbers: the middle one of the animal's steps. hip_by_kin and hip_by_size: how high the others put its hip. knee: how far off the knee is by each way, the middle step's middle moment. none: the same for a pose picked by no rule that was told as the way named",
    "all": "each way's knee: the middle one of the eight animals, each counted once. steps: the middle one of all the steps. not_found: moments at which the leg does not reach, which count as farther off than any. No number: at half of them or more it does not",
    "nearer": "for how many of the eight animals the knee is nearer when told sized than by each other way",
    "rises": "the hip's height as a share of the leg: how much higher for a leg ten times as long, and how high for a leg of a metre; through all eight animals, and through all but the largest",
    "unlike": "how many times the least the most is, among the animals' middles, by the leg's length and by the hip's height",
    "tinamou": "the walking bird told its own numbers and the alligators'",
    "stride": "the one step recorded with its swing, as drawn. How high the foot is lifted and how far out are its own when it is told sized, since no other alligator's were recorded",
    "not_measured": "a swing told from relatives; an animal of the line that is not an alligator; anything of an extinct one",
}  # fmt: skip


def fail(message: str) -> None:
    raise SystemExit(f"bones kin: {message}")


def related(walkers: Sequence[Walk]) -> list[Relative]:
    """Each animal once, with every walk of it as shares of its leg."""
    out = []
    for name in dict.fromkeys(one.animal for one in walkers):
        mine = [one for one in walkers if one.animal == name]
        longs = [kin.reach(one.joints) for one in mine]
        if max(longs) - min(longs) > 1e-3 * min(longs):
            fail(f"{name}'s leg is not one length in all its steps")
        out.append(Relative(name, longs[0], tuple(one.numbers.times(1.0 / longs[0]) for one in mine)))
    return out


def by_hip(relatives: Sequence[Relative], long: float) -> Few:
    """The relatives' numbers taken as shares of the hip's height and not of the leg."""
    shares = kin.middle([kin.middle([walk.shared for walk in one.walks]) for one in relatives])
    return shares.times(kin.guessed(relatives, long, sized=False).hip)


def said(walk: Walk, relatives: Sequence[Relative], other: Relative) -> dict[str, Few]:
    """All an alligator is told, by every way: from the other animals only, and from one of the other line."""
    others = [one for one in relatives if one.name != walk.animal]
    long = kin.reach(walk.joints)
    middle, sized = (kin.guessed(others, long, sized) for sized in (False, True))
    line = replace(kin.guessed([other], long, sized=False), tilt=sized.tilt)
    return {
        OWN: walk.numbers, KIN: middle, SIZED: sized, BY_HIP: by_hip(others, long), KNOWN: replace(middle, hip=walk.numbers.hip), LINE: line,
        **{way: replace(sized, **{name: getattr(line, name)}) for way, name in MIXED.items()},
    }  # fmt: skip


def said_bird(walk: Walk, relatives: Sequence[Relative]) -> dict[str, Few]:
    """What the bird is told: its own numbers, and the alligators' for a leg as long as its."""
    return {OWN: walk.numbers, LINE: replace(kin.guessed(relatives, kin.reach(walk.joints)), tilt=walk.numbers.tilt)}


def tell(sayings: Mapping[str, Few], walk: Walk, numbers: Few, way: str, k: int, at: few.Moment, stands: Array) -> tuple[Array, Array]:
    """Where the body and the ground are at a moment of a stride told one way."""
    return told.told(walk, sayings[way], told.TOLD, k, at, stands)


def asked(walkers: Sequence[Walk], sayings: Sequence[Mapping[str, Few]]) -> tuple[list[Asked], list[tuple[int, str, int]]]:
    """Every pose that is asked for, and which walk, which way and which moment each is of. Only moments with the foot down."""
    jobs, of = [], []
    for n, (one, by) in enumerate(zip(walkers, sayings, strict=True)):
        at, stands = few.phases(one.down, one.stride, one.share), told.prints(one)
        for way in by:
            for k in (k for k in one.asked if one.down[k]):
                body, ground = tell(by, one, one.numbers, way, k, at[k], stands[k])
                jobs.append(Asked(one.leg, one.model, body, ground, 1000 * n + k, PICKS if way in PICKED else 0, (told.LEAN,)))
                of.append((n, way, k))
    return jobs, of


def knees(walkers: Sequence[Walk], of: Sequence[tuple[int, str, int]], found: Sequence[Mapping[str, Array]]) -> tuple[dict[tuple[int, str], float], dict[tuple[int, str], float], dict[tuple[int, str], int]]:
    """For each walk and each way: how far off the knee is at the middle moment, by the rule and by none, and at how many moments the leg does not reach."""
    rule: dict[tuple[int, str], list[float]] = {}
    none: dict[tuple[int, str], list[float]] = {}
    for (n, way, k), answer in zip(of, found, strict=True):
        rule.setdefault((n, way), []).append(told.off(walkers[n], answer[told.LEAN], k)[0])
        if len(answer["none"]):
            none.setdefault((n, way), []).append(told.off(walkers[n], answer["none"], k)[0])
    middles = [{key: float(np.median(rows)) for key, rows in one.items()} for one in (rule, none)]
    return middles[0], middles[1], {key: sum(math.isinf(one) for one in rows) for key, rows in rule.items()}


def reached(knee: float) -> float | None:
    """How far off a knee is, or nothing where the leg did not reach."""
    return float(knee) if math.isfinite(knee) else None


def summed(walkers: Sequence[Walk], relatives: Sequence[Relative], weights: Mapping[str, float], of: Sequence[tuple[int, str, int]], found: Sequence[Mapping[str, Array]]) -> dict[str, Any]:
    """How far off each animal's knee is by each way of telling, every animal counted once by its middle step."""
    rule, none, lost = knees(walkers, of, found)
    animals: dict[str, Any] = {}
    for one in sorted(relatives, key=lambda one: one.reach):
        mine = [n for n, walk in enumerate(walkers) if walk.animal == one.name]
        others = [other for other in relatives if other is not one]
        shares = kin.middle(one.walks)
        animals[one.name] = {
            "weight_kg": weights[one.name], "leg_m": one.reach, "steps": len(mine),
            "numbers": {name: getattr(shares, name) for name in ("hip", *MIXED.values(), "tilt")},
            **{f"hip_by_{said}": kin.guessed(others, one.reach, sized).hip / one.reach for said, sized in (("kin", False), ("size", True))},
            "knee": {way: float(np.median([rule[n, way] for n in mine])) for way in WAYS},
            "none": {way: float(np.median([none[n, way] for n in mine])) for way in PICKED},
        }  # fmt: skip
    every = {way: [one["knee"][way] for one in animals.values()] for way in WAYS}
    chance = {way: [one["none"][way] for one in animals.values()] for way in PICKED}
    for one in animals.values():
        one["knee"] = {way: reached(knee) for way, knee in one["knee"].items()}
    return {
        "animals": animals,
        "all": {way: {"knee": reached(np.median(every[way])), "steps": reached(np.median([rule[n, way] for n in range(len(walkers))])), "not_found": sum(lost[n, way] for n in range(len(walkers)))} for way in WAYS},
        "none": {way: float(np.median(chance[way])) for way in PICKED},
        "nearer": {**{way: sum(a < b for a, b in zip(every[SIZED], every[way], strict=True)) for way in WAYS if way != SIZED}, "none": sum(a < b for a, b in zip(every[SIZED], chance[SIZED], strict=True))},
        "moments": len({(n, k) for n, _, k in of}),
        "steps": len(walkers),
    }


def unlike(relatives: Sequence[Relative]) -> dict[str, dict[str, float]]:
    """How many times the least the most is, among the animals, when a number is told by the leg's length and when by the hip's height."""
    out = {}
    for name in ("hip", "stride", "aside"):
        rows = {"leg": [getattr(kin.middle(one.walks), name) for one in relatives], "hip": [getattr(kin.middle([walk.shared for walk in one.walks]), name) for one in relatives]}
        out[name] = {by: max(row) / min(row) for by, row in rows.items() if (name, by) != ("hip", "hip")}
    return out


def birded(walkers: Sequence[Walk], of: Sequence[tuple[int, str, int]], found: Sequence[Mapping[str, Array]], bird_as: Relative) -> dict[str, Any]:
    """The walking bird told its own numbers and the other line's, both legs."""
    rule, none, lost = knees(walkers, of, found)
    legs = range(len(walkers))
    shares = kin.middle(bird_as.walks)
    return {
        "leg_m": bird_as.reach,
        "numbers": {name: getattr(shares, name) for name in ("hip", *MIXED.values())},
        "knee": {way: float(np.median([rule[n, way] for n in legs])) for way in BIRDS},
        "none": {way: float(np.median([none[n, way] for n in legs])) for way in BIRDS},
        "not_found": {way: sum(lost[n, way] for n in legs) for way in BIRDS},
        "moments": len({(n, k) for n, _, k in of}),
    }


def rising(relatives: Sequence[Relative]) -> dict[str, dict[str, float]]:
    """How the hip's height goes with size, with the largest animal and without it."""
    largest = max(relatives, key=lambda one: one.reach)
    return {said: dict(zip(("tenfold", "at_a_metre"), kin.rises(those), strict=True)) for said, those in (("all", relatives), ("but_the_largest", [one for one in relatives if one is not largest]))}


def drawn(whole: Walk, relatives: Sequence[Relative], other: Relative) -> dict[str, Few]:
    """What the step with its swing is told. No other alligator's swing was recorded, so its foot is lifted as it was itself."""
    by = said(whole, relatives, other)
    own = whole.numbers
    return {SIZED: replace(by[SIZED], lift=own.lift, out=own.out), LINE: by[LINE]}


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
    birds = [one for one in told.birds(bird.opened(args.bird)) if one.kind == f"{TINAMOU}.walk"]
    steps, whole, shapes = gator.opened(args.steps)
    every = told.alligators(steps, whole, told.gaited(args.steps))
    walkers, swung = [one for one in every if one.kind == "alligator"], next(one for one in every if one.name == SHOWN)
    relatives, other = related(walkers), related(birds)[0]
    jobs, of = asked(walkers, [said(one, relatives, other) for one in walkers])
    more, of_birds = asked(birds, [said_bird(one, relatives) for one in birds])
    found = each(answered, [*jobs, *more], args.jobs)
    sayings = drawn(swung, relatives, other)
    moments = range(len(swung.down))
    rows, bodies, lost = told.played(swung, moments, args.jobs, DRAWN, partial(tell, sayings))
    result = {
        **summed(walkers, relatives, {one.animal: one.weight for one in steps}, of, found[: len(jobs)]),
        "rises": rising(relatives),
        "unlike": unlike(relatives),
        TINAMOU: birded(birds, of_birds, found[len(jobs) :], other),
        "stride": {**told.strode(swung, moments, rows, lost, DRAWN), "told": {way: dict(zip(Few.__dataclass_fields__, astuple(one), strict=True)) for way, one in sayings.items()}},
    }
    table = {"about": ABOUT, "version": VERSION, "source": {"bird": bird.SOURCE, "alligator": gator.SOURCE}, **tidy(result, WRITTEN)}
    all_of, own_bird = result["all"], result[TINAMOU]["knee"]
    line = (
        f"bones kin: an alligator's knee is {all_of[OWN]['knee']:.2f} thighs off told its own numbers, {all_of[SIZED]['knee']:.2f} told the others' and its size, {all_of[KIN]['knee']:.2f} without its size"
        f" and {all_of[LINE]['knee']:.2f} told a bird's; a bird's {own_bird[OWN]:.2f} told its own and {own_bird[LINE]:.2f} told the alligators'"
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
    np.savez_compressed(args.film, **{**gator.shown(whole, rows, shapes, DRAWN, bodies), "down": swung.down, "lost": lost})  # type: ignore[arg-type]
    print(line)


if __name__ == "__main__":
    main()
