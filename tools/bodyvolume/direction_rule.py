"""A trunk's skin predicted from the hull of its bones, tested on living animals held out in turn.

`direction.py` and `direction_scans.py` measured how far skin stands off
the hull of its bones, by direction, in three scanned animals. This asks
what that is worth as a rule: given only the hull of a trunk's bones,
how well do the other animals say where its skin lies?

A trunk is cut into slabs across its length as before. In each slab the
hull and the skin are each known by how far they reach from the middle
of the hull's outline in directions that divide a full turn evenly, the
support function of a convex outline. A rule is a factor for each slab
and direction, learned from some animals as the mean of the logarithms
of their skin's reach over their hull's. Five rules are tried, from no
flesh at all to a factor for every slab and direction.

Each animal is held out in turn, the rules are learned from the others,
and the held-out animal's skin is predicted from its hull. That is the
leave-one-out test the held-out volume study already uses. The error is
the predicted reach over the true one, less one.

The rule with the least error is then applied to the hull of the
Tyrannosaurus trunk as the first refit placed it, and the refit's skin
is set beside the prediction in metres. How far the bones would have to
slide up or down inside the skin to leave as much unexplained above as
below is kept apart from how tall and how wide the skin is, because only
the slide depends on where this project placed the hull.

    python tools/bodyvolume/direction_rule.py --scan alligator=Alligator.zip \\
        --scan caiman=Caiman.zip --scan chicken=Chicken.zip \\
        --skins build/body-volume/direction-v1 --out docs/body-volume/direction-v3

A later refit is set beside the same rule with `--animal`, once for each
animal of the folder `--skins` names. Then only the fossil's part of the
study is made, and it is written as `beside-rule.json`.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bodyvolume import direction, envelope

Array = NDArray[np.float64]

REGION = "Torso"
# Directions round a slab, from the animal's right going round by way of up.
WAYS = 48
RIGHT, UP, LEFT, DOWN = 0, WAYS // 4, WAYS // 2, 3 * WAYS // 4
# The rules, from least to most detailed, and what each learns from an animal.
RULES = {
    "none": "no flesh: the skin lies on the hull",
    "even": "one factor all round and all along: the middle value of every slab and direction",
    "three": "three factors: above, below and to the sides, blended round the outline",
    "round": f"a factor for each of {WAYS} directions, the same all along",
    "place": f"a factor for each slab and each of {WAYS} directions",
}
# The animals of the Blender study the prediction is set beside, and the
# least weight by which a point of skin is the trunk's own.
FOSSIL = (("original", direction.OWN), ("knees", direction.OWN), ("knees", 0.98))
# Which share of the reach errors is reported beside the middle one.
FAR = 0.9
# The part of a trunk called its hind two thirds.
HIND = 2 / 3


def outward(ways: int = WAYS) -> Array:
    """Unit vectors that divide a full turn evenly, the first to the right and going round by way of up."""
    angles = 2 * math.pi * np.arange(ways) / ways
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


@dataclass(frozen=True)
class Field:
    """A region known by its reaches: one row a slab, tail end first, one column a direction.

    `hull` and `skin` are how far each reaches from the middle of the
    hull's outline, in metres. `middle` is where that middle lies, across
    and up, and `length` how long each slab is.
    """

    hull: Array
    skin: Array
    middle: Array
    length: Array

    @property
    def half(self) -> Array:
        """Half the hull's height in each slab."""
        found: Array = 0.5 * (self.hull[:, UP] + self.hull[:, DOWN])
        return found

    @property
    def along(self) -> Array:
        """How far each slab's middle lies from the tail end of the hull, in metres."""
        found: Array = np.cumsum(self.length) - 0.5 * self.length
        return found


def field(found: Sequence[direction.Slab | None], unit: float = 1.0, ways: int = WAYS) -> Field:
    """The reaches of every slab of a region. `unit` is metres for one of the slabs' own units."""
    kept = [slab for slab in found if slab is not None]
    if len(kept) != len(found):
        raise ValueError("a slab of the region could not be measured")
    round_ = outward(ways)
    return Field(
        np.array([envelope.reach(slab.bone, round_) for slab in kept]) * unit,
        np.array([envelope.reach(slab.flesh, round_) for slab in kept]) * unit,
        np.array([slab.middle for slab in kept]) * unit,
        np.array([slab.length for slab in kept]) * unit,
    )


def mirrored(values: Array) -> Array:
    """Values round a slab made the same on the animal's two sides: each is averaged with the one across the upright."""
    ways = values.shape[-1]
    across = (ways // 2 - np.arange(ways)) % ways
    found: Array = 0.5 * (values + values[..., across])
    return found


def flesh(known: Field) -> Array:
    """The logarithm of the skin's reach over the hull's, the same on both sides."""
    return mirrored(np.log(known.skin / known.hull))


def blend(ways: int = WAYS) -> Array:
    """How much of above, below and the sides each direction takes: a row a direction, summing to one."""
    angles = 2 * math.pi * np.arange(ways) / ways
    rise = np.sin(angles)
    return np.stack([np.clip(rise, 0, None) ** 2, np.clip(-rise, 0, None) ** 2, np.cos(angles) ** 2], axis=1)


def learned(known: Field, rule: str) -> Array:
    """What one animal teaches a rule: a logarithm of a factor for each slab and direction."""
    own = flesh(known)
    if rule == "none":
        return np.zeros_like(own)
    if rule == "even":
        return np.full_like(own, float(np.median(own)))
    if rule == "three":
        ways = own.shape[1]
        three = np.array(
            [
                float(np.median(own[:, ways // 4])),
                float(np.median(own[:, 3 * ways // 4])),
                float(np.median(0.5 * (own[:, 0] + own[:, ways // 2]))),
            ]
        )
        return np.broadcast_to(blend(ways) @ three, own.shape).copy()
    if rule == "round":
        return np.broadcast_to(np.median(own, axis=0), own.shape).copy()
    if rule == "place":
        return own
    raise ValueError(f"no rule called {rule}")


def rule_of(animals: Sequence[Field], rule: str) -> Array:
    """A rule learned from several animals: the mean of what each teaches, so that no animal counts for more."""
    if not animals:
        raise ValueError("a rule needs an animal to learn from")
    found: Array = np.mean([learned(known, rule) for known in animals], axis=0)
    return found


def predicted(known: Field, rule: Array) -> Array:
    """Where a rule puts the skin: the hull's reach times the rule's factor."""
    found: Array = known.hull * np.exp(rule)
    return found


def volume(reaches: Array, length: Array) -> float:
    """The space inside a region's outlines, each outline the polygon its reaches make."""
    round_ = outward(reaches.shape[1])
    return float(sum(direction.area(envelope.polygon(row, round_)) * long for row, long in zip(reaches, length, strict=True)))


def slide(known: Field, guess: Array) -> Array:
    """How far the bones lie below where a prediction would centre them, slab by slab, in metres.

    It is the rise of the hull inside the skin that would leave as much
    of the skin unexplained above as below. It depends on where the hull
    was placed. The skin's height against the predicted height does not.
    """
    found: Array = 0.5 * ((known.skin[:, UP] - guess[:, UP]) - (known.skin[:, DOWN] - guess[:, DOWN]))
    return found


def ends(values: Array, along: Array) -> tuple[float, float]:
    """A straight line through some values along a region, read at its tail end and at its head end."""
    slope, start = np.polyfit(along, values, 1)
    low, high = float(along[0] - 0.5 * (along[1] - along[0])), float(along[-1] + 0.5 * (along[-1] - along[-2]))
    return float(start + slope * low), float(start + slope * high)


def scored(known: Field, guess: Array) -> dict[str, float]:
    """How well a prediction matches a skin. Every error is the predicted over the true, less one.

    The middle and the far errors of reach are of their sizes, over
    every slab and direction. The others are signed: the middle slab's
    error in height, in width, above and below, and the error of the
    volume inside the outlines. The slide is in units of half the hull's
    height: its middle slab, and a line through it read at both ends.
    """
    off = np.abs(guess / known.skin - 1)

    def middle(numerator: Array, denominator: Array) -> float:
        return float(np.median(numerator / denominator - 1))

    slid = slide(known, guess) / known.half
    hips, shoulders = ends(slid, known.along)
    return {
        "reach": float(np.median(off)),
        "reach_far": float(np.quantile(off, FAR)),
        "height": middle(guess[:, UP] + guess[:, DOWN], known.skin[:, UP] + known.skin[:, DOWN]),
        "width": middle(guess[:, RIGHT] + guess[:, LEFT], known.skin[:, RIGHT] + known.skin[:, LEFT]),
        "above": middle(guess[:, UP], known.skin[:, UP]),
        "below": middle(guess[:, DOWN], known.skin[:, DOWN]),
        "volume": volume(guess, known.length) / volume(known.skin, known.length) - 1,
        "slide": float(np.median(slid)),
        "slide_tail_end": hips,
        "slide_head_end": shoulders,
    }


def sections(known: Field, guess: Array, by_half: bool) -> dict[str, Any]:
    """The hull's outline, the skin's and a predicted one in a slab of each third, seen from behind.

    Each is the polygon its reaches make about the middle of the hull's
    outline. With `by_half` the unit is half the hull's height in that
    slab, and otherwise it is a metre.
    """
    round_ = outward(known.hull.shape[1])
    out: dict[str, Any] = {}
    for name, at in direction.STATIONS:
        unit = float(known.half[at]) if by_half else 1.0
        out[name] = {
            which: np.round(envelope.polygon(reaches[at], round_) / unit, direction.OUTLINE_PLACES).tolist()
            for which, reaches in (("hull", known.hull), ("skin", known.skin), ("predicted", guess))
        }
    return out


def factors(rule: Array) -> dict[str, float]:
    """What a rule multiplies a hull's reach by above, below and to the sides, in the middle slab of them all."""
    ways = rule.shape[1]
    grown = np.exp(rule)
    return {
        "above": float(np.median(grown[:, ways // 4])),
        "below": float(np.median(grown[:, 3 * ways // 4])),
        "sides": float(np.median(np.sqrt(grown[:, 0] * grown[:, ways // 2]))),
    }


def held_out(animals: Mapping[str, Field]) -> dict[str, dict[str, dict[str, float]]]:
    """Each animal predicted by each rule learned from all the others."""
    if len(animals) < 2:
        raise ValueError("holding one animal out needs at least two")
    return {
        key: {rule: scored(known, predicted(known, rule_of([other for name, other in animals.items() if name != key], rule))) for rule in RULES}
        for key, known in animals.items()
    }


def mean_error(held: Mapping[str, Mapping[str, Mapping[str, float]]], measure: str = "reach") -> dict[str, float]:
    """For each rule, the mean over the held-out animals of one of their errors' sizes."""
    return {rule: float(np.mean([abs(found[rule][measure]) for found in held.values()])) for rule in RULES}


def best(held: Mapping[str, Mapping[str, Mapping[str, float]]]) -> str:
    """The rule whose middle error of reach is least on average over the held-out animals."""
    errors = mean_error(held)
    return min(RULES, key=lambda rule: errors[rule])


def beside(known: Field, animals: Mapping[str, Field], rule: str) -> dict[str, Any]:
    """A skin set beside what a rule learned from every animal predicts for its hull, slab by slab, in metres.

    `short` is the predicted less the skin's: positive where the skin
    does not reach as far as predicted. The least and the most are of the
    rule learned from each animal alone, which says how far three animals
    disagree. Heights are about the middle of the hull's points.
    """
    guess = predicted(known, rule_of(list(animals.values()), rule))
    alone = np.array([predicted(known, learned(other, rule)) for other in animals.values()])
    low, high = alone.min(axis=0), alone.max(axis=0)
    up = known.middle[:, 1]
    slid = slide(known, guess)
    hind = known.along <= HIND * float(known.length.sum())

    def row(values: Array) -> list[float]:
        return [float(value) for value in values]

    return {
        "along_m": row(known.along),
        "side": {
            "hull_top": row(up + known.hull[:, UP]),
            "hull_bottom": row(up - known.hull[:, DOWN]),
            "skin_top": row(up + known.skin[:, UP]),
            "skin_bottom": row(up - known.skin[:, DOWN]),
            "predicted_top": row(up + guess[:, UP]),
            "predicted_bottom": row(up - guess[:, DOWN]),
            "least_top": row(up + low[:, UP]),
            "most_top": row(up + high[:, UP]),
            "least_bottom": row(up - low[:, DOWN]),
            "most_bottom": row(up - high[:, DOWN]),
        },
        "top": {
            "hull": row(known.hull[:, RIGHT] + known.hull[:, LEFT]),
            "skin": row(known.skin[:, RIGHT] + known.skin[:, LEFT]),
            "predicted": row(guess[:, RIGHT] + guess[:, LEFT]),
            "least": row(low[:, RIGHT] + low[:, LEFT]),
            "most": row(high[:, RIGHT] + high[:, LEFT]),
        },
        "short_m": {
            "below": row(guess[:, DOWN] - known.skin[:, DOWN]),
            "above": row(guess[:, UP] - known.skin[:, UP]),
            "height": row((guess[:, UP] + guess[:, DOWN]) - (known.skin[:, UP] + known.skin[:, DOWN])),
            "width": row((guess[:, RIGHT] + guess[:, LEFT]) - (known.skin[:, RIGHT] + known.skin[:, LEFT])),
        },
        "slide_m": row(slid),
        "lowest_bone": lowest(known),
        "slabs_below_every_animal": int((known.skin[:, DOWN] < low[:, DOWN]).sum()),
        "slabs_above_every_animal": int((known.skin[:, UP] > high[:, UP]).sum()),
        "slabs_wider_than_every_animal": int(((known.skin[:, RIGHT] + known.skin[:, LEFT]) > (high[:, RIGHT] + high[:, LEFT])).sum()),
        "slabs_narrower_than_every_animal": int(((known.skin[:, RIGHT] + known.skin[:, LEFT]) < (low[:, RIGHT] + low[:, LEFT])).sum()),
        "hind_two_thirds": {
            "slabs": int(hind.sum()),
            "belly_short_m": float(np.median((guess[:, DOWN] - known.skin[:, DOWN])[hind])),
            "back_over_m": float(np.median((known.skin[:, UP] - guess[:, UP])[hind])),
            "height_short_m": float(np.median(((guess[:, UP] + guess[:, DOWN]) - (known.skin[:, UP] + known.skin[:, DOWN]))[hind])),
            "slide_m": float(np.median(slid[hind])),
        },
        "volume_m3": {
            "hull": volume(known.hull, known.length),
            "skin": volume(known.skin, known.length),
            "predicted": volume(guess, known.length),
            "least": min(volume(one, known.length) for one in alone),
            "most": max(volume(one, known.length) for one in alone),
        },
        "sections": sections(known, guess, False),
    }


def lowest(known: Field) -> dict[str, Any]:
    """Where a region's hull reaches lowest, and how its skin lies there.

    A hull's lowest point is a corner of it, and a corner of a convex
    hull is a point of what the hull was drawn round. So here, unlike
    along a flat side that bridges a hollow, a hull outside the skin is
    bone outside the skin. `bone_outside_m` is how far the hull reaches
    below the skin in that slab, and is negative where the skin covers
    it.
    """
    at = int(np.argmin(known.middle[:, 1] - known.hull[:, DOWN]))
    outside = float(known.hull[at, DOWN] - known.skin[at, DOWN])
    return {
        "slab": at,
        "along": (at + 0.5) / len(known.length),
        "skin_over_hull_below": float(known.skin[at, DOWN] / known.hull[at, DOWN]),
        "bone_outside_m": outside,
        "bone_outside_in_half_heights": outside / float(known.half[at]),
    }


def corners(points: Array) -> dict[str, int]:
    """How many of some points are corners of their own convex hull.

    A published hull whose points are nearly all corners is a plain
    convex hull and was not smoothed or cut again, so each corner is a
    point of what it was drawn round.
    """
    return {"points": len(points), "corners": len(ConvexHull(points).vertices)}


def described(known: Field) -> dict[str, Any]:
    """What one living trunk is: its size, and the one factor it would teach."""
    return {
        "slabs": len(known.length),
        "hull_length_m": float(known.length.sum()),
        "hull_height_m": float(np.median(2 * known.half)),
        "factor_all_round": float(np.exp(np.median(flesh(known)))),
        "volume_over_hull": volume(known.skin, known.length) / volume(known.hull, known.length),
        "lowest_bone": lowest(known),
    }


def about() -> dict[str, Any]:
    """What the study's numbers mean, as its record says it."""
    return {
        "region": "the trunk only, cut into slabs as in the two studies before",
        "reach": "how far a hull or a skin reaches from the middle of the hull's outline in one direction",
        "rules": RULES,
        "error": "the predicted over the true, less one. reach and reach_far are sizes, the middle one and the one"
        f" that {FAR:.0%} are under, over every slab and direction. The rest are signed and of the middle slab",
        "slide": "how far the hull would have to rise inside the skin to leave as much unexplained above as below,"
        " in units of half the hull's height. Only this depends on where a hull was placed",
        "short_m": "the predicted less the skin's, in metres: positive where the skin does not reach as far",
        "least_and_most": "of the chosen rule learned from each living animal alone",
        "lowest_bone": "the slab where the hull reaches lowest. A hull's lowest point is a point of bone, so there a"
        " hull outside the skin is bone outside the skin. bone_outside_m is negative where the skin covers it",
        "sections": "outlines seen from behind in a slab of each third, about the middle of the hull's outline:"
        " with half the hull's height as the unit for a living animal, and in metres for the fossil",
        "ways_round_a_slab": WAYS,
        "slabs_a_region": direction.SLABS,
    }


def living(scans: Mapping[str, Path], work: Path | None) -> dict[str, Field]:
    """The scanned animals' trunks, each known by its reaches in metres."""
    return {
        key: field(direction.scan_slabs(path, direction.SCANS[key], REGION, work), direction.SCANS[key].unit)
        for key, path in scans.items()
    }


def fossils(animals: Mapping[str, Field], skins: Path, wanted: Sequence[tuple[str, float]], chosen: str) -> dict[str, Any]:
    """Animals of the Blender study beside a rule the living animals teach: the study they are of, and each measured.

    `wanted` names each animal and the least share of a point the
    body's own bones must hold for it to count as the trunk's skin.
    """
    told = json.loads((skins / "skins.json").read_text(encoding="utf-8"))
    study: dict[str, Any] = {kept: told[kept] for kept in ("study", "study_sha256", "blender") if kept in told}
    with np.load(skins / f"{wanted[-1][0]}.npz") as held:
        study["trunk_hull"] = corners(np.vstack([held[f"hull {part}"] for part in dict(direction.FOSSIL)[REGION]]))
    every = list(animals.values())
    found: dict[str, Any] = {}
    for key, least in wanted:
        known = field(direction.fossil_slabs(skins / f"{key}.npz", REGION, least))
        found[f"{key} at {least:g}"] = {
            "animal": key,
            "least_weight": least,
            "by_rule": {rule: scored(known, predicted(known, rule_of(every, rule))) for rule in RULES},
            **beside(known, animals, chosen),
        }
    return {"study": study, "fossil": found}


def another(scans: Mapping[str, Path], skins: Path, work: Path | None, wanted: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """Other animals of the Blender study beside the rule the living animals choose: the fossil's part of the study alone."""
    animals = living(scans, work)
    chosen = best(held_out(animals))
    told = about()
    results: dict[str, Any] = {
        "about": {
            **{key: told[key] for key in ("region", "reach", "rules", "error", "slide", "short_m", "least_and_most", "lowest_bone")},
            "sections": "outlines seen from behind in a slab of each third, about the middle of the hull's outline, in metres",
            "ways_round_a_slab": WAYS,
            "slabs_a_region": direction.SLABS,
        },
        "living": {key: direction.SCANS[key].label for key in animals},
        "chosen_rule": chosen,
        "factors_of_the_chosen_rule": {"from_all": factors(rule_of(list(animals.values()), chosen))},
        **fossils(animals, skins, wanted, chosen),
    }
    made: dict[str, Any] = direction.rounded(results)
    return made


def build(scans: Mapping[str, Path], skins: Path | None, work: Path | None) -> dict[str, Any]:
    """Everything the study holds: the held-out test, the rule it chooses, and the fossil beside that rule."""
    animals = living(scans, work)
    held = held_out(animals)
    chosen = best(held)
    results: dict[str, Any] = {
        "about": about(),
        "living": {key: {"label": direction.SCANS[key].label, **described(known)} for key, known in animals.items()},
        "held_out": held,
        "mean_error_of_reach": mean_error(held),
        "mean_error_of_height": mean_error(held, "height"),
        "mean_error_of_width": mean_error(held, "width"),
        "mean_size_of_slide": mean_error(held, "slide"),
        "chosen_rule": chosen,
        "factors_of_the_chosen_rule": {
            "from_all": factors(rule_of(list(animals.values()), chosen)),
            **{key: factors(learned(known, chosen)) for key, known in animals.items()},
        },
        "held_out_sections": {
            key: sections(known, predicted(known, rule_of([other for name, other in animals.items() if name != key], chosen)), True)
            for key, known in animals.items()
        },
    }
    if skins is not None:
        results.update(fossils(animals, skins, FOSSIL, chosen))
    made: dict[str, Any] = direction.rounded(results)
    return made


def main() -> None:
    from bodyvolume import direction_rule_chart

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", action="append", default=[], metavar="KEY=ARCHIVE", help=f"one of {', '.join(direction.SCANS)} and its archive")
    parser.add_argument("--skins", type=Path, help="folder of arrays tools/rex_skins.py wrote, for the fossil")
    parser.add_argument("--work", type=Path, help="folder to keep the archives' surfaces in as arrays")
    parser.add_argument("--out", type=Path, help="folder for results.json and the two pictures")
    parser.add_argument(
        "--animal",
        action="append",
        default=[],
        metavar="KEY[=LEAST]",
        help="measure this animal of --skins beside the chosen rule and write only that, as beside-rule.json. May be given more than once",
    )
    parser.add_argument("--verify", action="store_true", help="measure again and compare with the saved numbers")
    args = parser.parse_args()
    scans: dict[str, Path] = {}
    for given in args.scan:
        key, _, path = given.partition("=")
        if key not in direction.SCANS or not path:
            parser.error(f"--scan takes one of {', '.join(direction.SCANS)}, an equals sign and an archive: {given!r}")
        scans[key] = Path(path)
    if len(scans) < 2:
        parser.error("give at least two --scan")
    wanted: list[tuple[str, float]] = []
    for given in args.animal:
        key, _, least = given.partition("=")
        wanted.append((key, float(least) if least else direction.OWN))
    if wanted:
        if args.skins is None:
            parser.error("--animal needs --skins")
        results = another(scans, args.skins, args.work, wanted)
        for name, found in results["fossil"].items():
            print(f"{name}: reach {found['by_rule'][results['chosen_rule']]['reach']:.1%} from the rule of {results['chosen_rule']}")
    else:
        results = build(scans, args.skins, args.work)
        for key, found in results["held_out"].items():
            print(f"{key} held out: " + ", ".join(f"{rule} {found[rule]['reach']:.1%}" for rule in RULES))
        print(f"chosen rule: {results['chosen_rule']}")
    if args.out is None:
        return
    saved = args.out / ("beside-rule.json" if wanted else "results.json")
    if args.verify:
        apart = direction.differences(json.loads(saved.read_text(encoding="utf-8")), results)
        if apart:
            raise SystemExit(f"the numbers differ from {saved.name}:\n  " + "\n  ".join(apart[:20]))
        print(f"the numbers agree with {saved}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    saved.write_text(direction.dump(results) + "\n", encoding="utf-8")
    if not wanted:
        for name, drawn in direction_rule_chart.figures(results).items():
            (args.out / name).write_text(drawn, encoding="utf-8")
    print(f"wrote {saved}")


if __name__ == "__main__":
    main()
