"""The third limit of the bending experiment: how far the facets of the zygapophyses may slide.

Jones, Brocklehurst & Pierce (2021, doi:10.1093/iob/obab026) put two marks
on the zygapophyseal joint of one side of two vertebrae: one at the front
end of the prezygapophysis of the vertebra behind, and one at the back end
of the postzygapophysis of the vertebra in front. What lies between the two
marks along the bone is how far the two processes overlap. A bend down
draws them apart, and stops when the overlap has shrunk by more than a
share of what it was at rest. A bend up slides them over each other, and
stops when it has grown by more than the same share. Their published code
looks at this limit in those two bends and in no other turn, and measures
the overlap along the long axis of the vertebra that turns. So does this.
`bend.py` holds their other two limits.

The experiment's authors place the two marks by hand, on the left side.
Here they are found, on each side. The process is every corner of the bone
behind a joint that reaches forward past the joint's centre, above the top
of its own centrum end, on one side: in a tail nothing else of a vertebra
reaches past the gap in front of it. Its foremost corner is the first
mark. The second is the rearmost corner of the bone in front among those
that lie near the process. A side whose two marks overlap by less than a
share of the gap is taken to have no pair that can be measured, and the
limit is not applied on it.

Each side found is run in its own right, eight times as the other limits
are, with the run's strain for the rims used for the facets too.

Nothing here says whether a process is short or broken, and marks found
are not marks placed by someone who knows the bone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import bend
from .chain import Shapes
from .simm import Array

# The two sides of a joint, and which way each lies along the joint's third axis, the animal's right.
SIDES = (("left", -1), ("right", 1))
# How near the bone in front must come to the process for one of its corners to be taken for the facet's, as a share of the gap.
NEAR = 0.5
# The least that two marks may overlap, as a share of the gap, for them to be taken for a pair of facets. A run with
# the gap a tenth wider draws the marks that much apart before anything is turned, so the least must be more than that.
LEAST = 0.25
# What may stop a run once the facets are looked at, in the order the counts are kept.
STOPS = (*bend.STOPS[:3], "facets", bend.STOPS[3])
# The two bends the limit is looked at in, and the order each looks at its limits after a step, as the published code
# has it: a bend down looks at the facets before the rims, and a bend up after them.
BENDS = ("down", "up")
ORDER = {"down": ("overlap", "facets", "squeezed", "stretched"), "up": ("overlap", "squeezed", "stretched", "facets")}
# The answers kept for each bend: with every limit, the facets alone, and with the chevrons counted.
KINDS = ("reach", "facets_alone", "with_chevrons")
# Other settings of the two shares above that the answer is tried with, to see how far it hangs on them.
TRIED = {"near": (0.25, 1.0), "least": (0.125, 0.5)}


@dataclass(frozen=True)
class Facets:
    """The two marks of one side of a joint."""

    # The foremost corner of the process of the bone behind.
    tip: Array
    # The rearmost corner of the bone in front that lies near that process.
    rear: Array
    # How many corners the process has.
    corners: int


def way(name: str) -> bend.Way:
    """One of the two bends the facets are looked at in."""
    if name not in BENDS:
        raise ValueError("the facets are looked at in a bend down or up")
    return next(one for one in bend.WAYS if one.name == name)


def process(hind: Array, centre: Array, axes: Array, above: float, side: int) -> Array:
    """The corners of the bone behind a joint that reach forward past its centre, higher than `above` it, on one side."""
    if side not in (-1, 1):
        raise ValueError("a side is -1, the animal's left, or 1, its right")
    own = (np.asarray(hind, dtype=np.float64) - centre) @ axes
    out: Array = np.asarray(hind, dtype=np.float64)[(own[:, 0] > 0) & (own[:, 1] > above) & (side * own[:, 2] > 0)]
    return out


def close(points: Array, to: Array, within: float) -> Array:
    """Those of some points that lie within a distance of any of some others."""
    points, to = np.asarray(points, dtype=np.float64), np.asarray(to, dtype=np.float64)
    near = np.zeros(len(points), dtype=bool)
    for one in to:
        near |= np.einsum("ij,ij->i", points - one, points - one) <= within * within
    out: Array = points[near]
    return out


def lap(found: Facets, axes: Array) -> float:
    """How far two marks overlap along the tail before anything is turned."""
    return float((found.tip - found.rear) @ axes[:, 0])


def marks(front: Array, hind: Array, centre: Array, axes: Array, gap: float, above: float, side: int, near: float = NEAR, least: float = LEAST) -> Facets | None:
    """The two marks of one side of a joint, or None where no pair of facets is found."""
    if gap <= 0 or near <= 0 or least < 0:
        raise ValueError("a joint has a gap, and what is near it and the least overlap are shares of that gap")
    reaching = process(hind, centre, axes, above, side)
    if not len(reaching):
        return None
    facing = close(front, reaching, near * gap)
    if not len(facing):
        return None
    fore = axes[:, 0]
    found = Facets(reaching[int(np.argmax(reaching @ fore))], facing[int(np.argmin(facing @ fore))], len(reaching))
    return found if lap(found, axes) >= least * gap else None


def top(pair: bend.Pair) -> float:
    """How high the top of the centrum end behind a joint lies above the joint's centre."""
    return float((pair.hind_marks[0] - pair.centre) @ pair.axes[:, 1])


def sought(pair: bend.Pair, shapes: Shapes, near: float = NEAR, least: float = LEAST) -> dict[str, Facets | None]:
    """The marks of each side of a joint, between its two vertebrae: what hangs from them has no part."""
    front, hind = shapes[pair.front[0]][0], shapes[pair.hind[0]][0]
    return {name: marks(front, hind, pair.centre, pair.axes, pair.gap, top(pair), side, near, least) for name, side in SIDES}


def laps(turn: bend.Way, found: Facets, centre: Array, axes: Array, count: int, step: float = bend.STEP) -> Array:
    """How far the facets overlap at each step of a bend, rest first, along the long axis of the bone that turns."""
    if turn.name not in BENDS:
        raise ValueError("the facets are looked at in a bend down or up")
    fore, across = axes[:, 0], axes[:, bend.ABOUT[turn.turn]]
    tip, rear = (found.tip - centre) @ fore, found.rear - centre
    out = np.zeros(count + 1)
    for k in range(count + 1):
        # The bone behind turns and its long axis with it: seen from that bone, the mark on the bone in front turns back.
        out[k] = float(tip - (rear @ bend.about(across, turn.sign * step * k)) @ fore)
    return out


def held(turn: bend.Way, overlap: Array, strain: float, step: float = bend.STEP) -> float | None:
    """The last angle of a bend at which the facets have not slid too far, or None if they never do.

    A bend down is stopped by the facets drawing apart and a bend up by
    their sliding over each other, each by more than a share of the overlap
    at rest.
    """
    if turn.name not in BENDS:
        raise ValueError("the facets are looked at in a bend down or up")
    if len(overlap) < 1 or overlap[0] <= 0:
        raise ValueError("facets overlap at rest, or they are not a pair")
    for k in range(1, len(overlap)):
        if (overlap[k] < (1.0 - strain) * overlap[0]) if turn.name == "down" else (overlap[k] > (1.0 + strain) * overlap[0]):
            return step * (k - 1)
    return None


def reach(turn: bend.Way, swept: bend.Swept, overlap: Array | None, allowance: float | None, strain: float | None, step: float = bend.STEP) -> tuple[float, str]:
    """How far a bend goes before something stops it, the facets included, and what stops it.

    The answer is the last angle at which nothing has gone too far. Where
    two limits are passed at one step, the one the published code looks at
    first is what is said to stop the bend. Without an overlap of the
    facets, or without a strain, the facets are not looked at.
    """
    if turn.name not in BENDS:
        raise ValueError("the facets are looked at in a bend down or up")
    stopped = {}
    if allowance is not None:
        angle, stop = bend.reach(swept, allowance, None, step)
        if stop != bend.STOPS[3]:
            stopped[stop] = angle
    if strain is not None:
        angle, stop = bend.reach(swept, None, strain, step)
        if stop != bend.STOPS[3]:
            stopped[stop] = angle
        mine = held(turn, overlap, strain, step) if overlap is not None else None
        if mine is not None:
            stopped["facets"] = mine
    if not stopped:
        return step * (len(swept.squeeze) - 1), STOPS[4]
    first = min(stopped.values())
    return first, next(stop for stop in ORDER[turn.name] if stopped.get(stop) == first)


def summed(reached: Sequence[tuple[float, str]]) -> list[float | int]:
    """What several runs of one bend come to: the least, the mean and the greatest, and how many each thing stopped."""
    if not reached:
        raise ValueError("no runs to sum")
    angles = [angle for angle, _ in reached]
    return [min(angles), float(np.mean(angles)), max(angles), *(sum(1 for _, stop in reached if stop == one) for one in STOPS)]


def slid(found: Facets, slide: Array) -> Facets:
    """A side's marks once the bone behind has been slid along the tail: its own mark goes with it."""
    return replace(found, tip=found.tip + slide)


def bent(pair: bend.Pair, found: Mapping[str, Facets | None], turns: Mapping[str, Mapping[float, tuple[bend.Swept, bend.Swept]]], midway: float = 0.5) -> dict[str, dict[str, Any]]:
    """What the runs of one joint come to for each of the two bends.

    `turns` gives, for each bend and each change of the gap, the turn as
    it was measured between the vertebrae alone and with the chevrons. A
    side with a pair of facets is run eight times, so a joint has sixteen
    runs, eight, or, with no pair on either side, the eight runs of the
    other two limits alone. The facets alone are run four times a side,
    and a bend they never stop is given as the last step.
    """
    out: dict[str, dict[str, Any]] = {kind: {} for kind in (*KINDS, "by_side")}
    sides = {name: one for name, one in found.items() if one is not None}
    for name in BENDS:
        turn = way(name)
        count = len(next(iter(turns[name].values()))[0].squeeze) - 1
        cap = bend.STEP * count
        over: dict[tuple[str, float], Array] = {}
        for side, one in sides.items():
            for wider in bend.SPACINGS:
                slide = bend.spaced(wider, pair.gap, pair.axes[:, 0])
                over[side, wider] = laps(turn, slid(one, slide), pair.centre + midway * slide, pair.axes, count)
        each = {
            side: [reach(turn, turns[name][wider][0], over[side, wider], allowance, strain) for wider, allowance, strain in bend.runs()]
            for side in sides
        }
        hung = [reach(turn, turns[name][wider][1], over[side, wider], allowance, strain) for side in sides for wider, allowance, strain in bend.runs()]
        if not sides:
            none = [(turns[name][wider], allowance, strain) for wider, allowance, strain in bend.runs()]
            out["reach"][name] = summed([reach(turn, both[0], None, allowance, strain) for both, allowance, strain in none])
            out["with_chevrons"][name] = summed([reach(turn, both[1], None, allowance, strain) for both, allowance, strain in none])
            out["facets_alone"][name] = None
        else:
            out["reach"][name] = summed([run for runs in each.values() for run in runs])
            out["with_chevrons"][name] = summed(hung)
            alone = [held(turn, over[side, wider], strain) for side in sides for wider in bend.SPACINGS for strain in bend.STRAINS]
            angles = [cap if angle is None else angle for angle in alone]
            out["facets_alone"][name] = [min(angles), float(np.mean(angles)), max(angles), sum(1 for angle in alone if angle is None)]
        out["by_side"][name] = [float(np.mean([angle for angle, _ in each[side]])) if side in each else None for side, _ in SIDES]
    return out


def rested(pair: bend.Pair, found: Mapping[str, Facets | None]) -> list[list[float] | None]:
    """A joint's marks before anything is turned, a row to a side: the overlap, how many corners the process has, and where the two marks lie."""
    out: list[list[float] | None] = []
    for side, _ in SIDES:
        one = found[side]
        out.append(None if one is None else [lap(one, pair.axes), one.corners, *one.tip.tolist(), *one.rear.tolist()])
    return out


def along(rest: Sequence[Sequence[Sequence[float] | None]], rows: Mapping[str, Mapping[str, Sequence[Any]]], before: Mapping[str, Mapping[str, Sequence[Sequence[float]]]], gaps: Sequence[float]) -> dict[str, Any]:
    """What the joints' rows come to along a tail.

    `rest` and each bend's rows have a row to a joint, as
    `tools/bones_tail_facets.py` writes them. `before` gives the rows of
    the same joints with the facets not looked at: between the vertebrae
    alone under `reach`, and with the chevrons under `with_chevrons`.
    """
    joints = len(rest)
    if not joints or len(gaps) != joints or any(len(table) != joints for kind in (*rows.values(), *before.values()) for table in kind.values()):
        raise ValueError("every joint has a row at rest, a gap, and a row for each bend with the facets and without")
    sides = [sum(1 for one in row if one is not None) for row in rest]
    over = [(one[0] / gap, number) for number, (row, gap) in enumerate(zip(rest, gaps, strict=True), start=1) for one in row if one is not None]
    series: dict[str, Any] = {
        "joints": joints,
        "sides_found": [sum(1 for found in sides if found == wanted) for wanted in (2, 1, 0)],
        "none_found_at": [number for number, found in enumerate(sides, start=1) if found == 0],
        "one_found_at": [number for number, found in enumerate(sides, start=1) if found == 1],
        "runs": 8 * sum(max(found, 1) for found in sides),
        "least_overlap_at_rest": list(min(over)) if over else None,
        "greatest_overlap_at_rest": list(max(over)) if over else None,
    }
    for kind in ("reach", "with_chevrons"):
        series[f"{kind}_summed"] = {name: [float(sum(row[column] for row in table)) for column in range(3)] for name, table in rows[kind].items()}
        series[f"{kind}_summed_before"] = {name: [float(sum(row[column] for row in before[kind][name])) for column in range(3)] for name in rows[kind]}
        series[f"{kind}_stopped_by"] = {name: [int(sum(row[column] for row in table)) for column in range(3, 8)] for name, table in rows[kind].items()}
    means = {name: [float(row[1]) for row in table] for name, table in rows["reach"].items()}
    was = {name: [float(row[1]) for row in before["reach"][name]] for name in means}
    series["median_reach"] = {name: float(np.median(mean)) for name, mean in means.items()}
    series["median_reach_before"] = {name: float(np.median(mean)) for name, mean in was.items()}
    series["least_reach"] = {name: [min(mean), int(np.argmin(mean)) + 1] for name, mean in means.items()}
    series["greatest_reach"] = {name: [max(mean), int(np.argmax(mean)) + 1] for name, mean in means.items()}
    series["fewer_degrees"] = {name: sum(1 for now, then in zip(mean, was[name], strict=True) if now < then) for name, mean in means.items()}
    series["most_taken_off"] = {}
    for name, mean in means.items():
        off = np.array(was[name]) - np.array(mean)
        series["most_taken_off"][name] = [float(off.max()), int(np.argmax(off)) + 1]
    # The facets stop a joint where they stop more of its runs than anything else does.
    series["stopped_mostly_by_facets"] = {name: sum(1 for row in table if row[6] > max(row[3], row[4], row[5], row[7])) for name, table in rows["reach"].items()}
    alone = {name: [row for row in table if row is not None] for name, table in rows["facets_alone"].items()}
    series["facets_alone_summed"] = {name: [float(sum(row[column] for row in table)) for column in range(3)] for name, table in alone.items()}
    series["facets_alone_unstopped"] = {name: int(sum(row[3] for row in table)) for name, table in alone.items()}
    # An animal is the same on both sides, so how far a joint's two sides differ says how far the answer hangs on where the marks fell.
    series["sides_differ"] = {}
    for name, table in rows["by_side"].items():
        differ = [(abs(row[0] - row[1]), number) for number, row in enumerate(table, start=1) if row[0] is not None and row[1] is not None]
        series["sides_differ"][name] = [float(np.median([gap for gap, _ in differ])), *max(differ)] if differ else None
    # Had one side alone been marked, as the experiment's authors mark the left: that side where it has a pair, and else the other.
    series["summed_by_side"] = {}
    for name, table in rows["by_side"].items():
        series["summed_by_side"][name] = [
            float(sum(row[first] if row[first] is not None else row[other] if row[other] is not None else mean for row, mean in zip(table, means[name], strict=True)))
            for first, other in ((0, 1), (1, 0))
        ]
    return series
