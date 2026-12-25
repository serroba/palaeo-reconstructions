"""The arithmetic of bringing a skin towards its bones by one amount for each region.

`tools/rex_wrap.py` asks Blender's Shrinkwrap where each point of a skin
would lie on a solid drawn round a region's bones, and keeps that move as a
shape key. A key's value is how far along the move the skin is taken: at
nothing the skin is as it was, at one it lies on the solid. This is what is
worked out from those moves. No Blender in it.

`blended` is the skin at some amounts and `enclosed` what a closed skin
holds. `reached` finds the amount at which a measure that falls as the skin
goes in comes down to the value wanted. It stops at the solid: a skin is
never taken past its bones. `settled` does that for several regions that
share skin where they meet, each in turn until none of them changes.

`tools/rex_parts.py` fits the neck and the tail on their own, and for that
`low_side` and `slab` give what a closed skin holds on one side of a plane
across the body and between two of them. They take some of a skin's faces
too, where those are closed off by the cut, and `wound` says which way the
whole skin faces. `handed_over` shares points among the stretches between
such planes, each stretch giving way smoothly to the next. `steps` is how
sharply a move changes from one point of a skin to the next.

`tools/rex_seat.py` seats the thighs on the hips. `beside` is how much of a
point goes with something a distance away, easing out to nothing at a
reach. `evened` takes each point's move part of the way to the mean of its
neighbours' and repeats that: the arithmetic of Blender's Smooth modifier,
done to a move and not to a skin. `welded` is the skin both `steps` and
`evened` work on: points that lie in one place counted as one.
"""

from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]

# How many times the search for an amount is halved.
HALVINGS = 40


def blended(rest: Array, moves: Mapping[str, Array], amounts: Mapping[str, float]) -> Array:
    """Every point of a skin after each region's move is taken by its amount."""
    points: Array = rest.copy()
    for name, amount in amounts.items():
        if amount:
            points += amount * moves[name]
    return points


def enclosed(points: Array, faces: Faces) -> float:
    """What a closed skin of triangles holds, whichever way its faces are wound."""
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return abs(float((a * np.cross(b, c)).sum())) / 6


def wound(points: Array, faces: Faces) -> float:
    """One where a closed skin's faces are wound to face outward, minus one where they face inward."""
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return 1.0 if float((a * np.cross(b, c)).sum()) >= 0 else -1.0


def low_side(points: Array, faces: Faces, cut: float, axis: int = 1, facing: float | None = None) -> float:
    """What a closed skin holds on the low side of a plane across one axis, whichever way its faces are wound.

    Each triangle is cut at the plane and the part on the low side kept.
    The flat face a cut leaves open faces along the axis, so a measure
    taken across the axis gets nothing from it: the cut skin gives its
    volume without being closed again.

    `faces` may be some of a skin's faces, as long as the plane closes
    what it cuts off them: a foot that stands behind the cut, without the
    body it belongs to. Then `facing` must say which way the whole skin
    is wound, from `wound`.
    """
    across, other = (axis + 1) % 3, (axis + 2) % 3

    def flow(corners: Array) -> float:
        first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        facing = (first[:, other] * second[:, axis] - first[:, axis] * second[:, other]) / 2
        return float((corners[:, :, across].mean(axis=1) * facing).sum())

    corners: Array = points[faces]
    if facing is None:
        whole = flow(corners)
        if whole == 0.0:
            return 0.0
        facing = 1.0 if whole > 0 else -1.0
    height = corners[:, :, axis] - cut
    low = height <= 0
    count = low.sum(axis=1)
    kept = flow(corners[count == 3])
    for lone in range(3):
        following, last = (lone + 1) % 3, (lone + 2) % 3
        for alone_below in (True, False):
            mine = ((count == 1) & low[:, lone]) if alone_below else ((count == 2) & ~low[:, lone])
            a, b, c = corners[mine, lone], corners[mine, following], corners[mine, last]
            ha, hb, hc = height[mine, lone], height[mine, following], height[mine, last]
            # Where the plane crosses the two edges that leave the corner on its own side.
            to_b = a + (b - a) * (ha / (ha - hb))[:, None]
            to_c = a + (c - a) * (ha / (ha - hc))[:, None]
            if alone_below:
                kept += flow(np.stack([a, to_b, to_c], axis=1))
            else:
                kept += flow(np.stack([to_b, b, c], axis=1)) + flow(np.stack([to_b, c, to_c], axis=1))
    return facing * kept


def slab(points: Array, faces: Faces, low: float, high: float, axis: int = 1, facing: float | None = None) -> float:
    """What a closed skin, or faces of one that the planes close off, holds between two planes across one axis."""
    return low_side(points, faces, high, axis, facing) - low_side(points, faces, low, axis, facing)


def handed_over(along: Array, cuts: Sequence[float], ramp: float) -> Array:
    """How much of each point is each stretch's, where the stretches between cuts along a line give way smoothly.

    One row for each point and one column for each stretch, one more than
    there are cuts. Every row adds up to one. Half a ramp before a cut a
    point is wholly the stretch's on the low side, half a ramp after it
    wholly the next one's, and at the cut half of each. Between them the
    share eases in and out, so it changes nowhere suddenly. Cuts closer
    together than one ramp would leave a stretch that is nowhere wholly
    its own, and are refused.
    """
    if ramp <= 0:
        raise ValueError("a ramp must have some length")
    if any(following - cut < ramp for cut, following in pairwise(cuts)):
        raise ValueError("the cuts must be in order and at least one ramp apart")
    # How far past each cut a point is: nothing before its ramp, one after it. Every point is past the start.
    past: list[Array] = [np.ones_like(along, dtype=np.float64)]
    for cut in cuts:
        part: Array = np.clip((along - cut) / ramp + 0.5, 0.0, 1.0)
        past.append(part * part * (3.0 - 2.0 * part))
    past.append(np.zeros_like(past[0]))
    shares: Array = np.stack([here - beyond for here, beyond in pairwise(past)], axis=1)
    return shares


def welded(rest: Array, faces: Faces, places: int = 5) -> tuple[Faces, Faces]:
    """A skin with points that lie in one place counted as one: a place for each point, and each edge once.

    Points are in one place where they agree at rest to `places` decimals.
    A skin made of many loose parts whose rims meet is one surface here.
    Returns the number of each point's place, and the edges as pairs of
    those numbers, an edge two parts share given once.
    """
    _, found = np.unique(np.round(rest, places), axis=0, return_inverse=True)
    place: Faces = np.asarray(found, dtype=np.int64).reshape(-1)
    pairs = np.vstack([place[faces[:, [first, second]]] for first, second in ((0, 1), (1, 2), (2, 0))])
    edges: Faces = np.unique(np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1), axis=0)
    return place, edges


def steps(rest: Array, move: Array, faces: Faces, places: int = 5) -> Array:
    """How much a move changes along each edge of a skin: one length for each edge of `welded`.

    Points that lie in the same place at rest, to `places` decimals, count
    as one. A skin made of many loose parts whose rims meet is one surface
    here, and an edge two parts share is counted once.
    """
    place, edges = welded(rest, faces, places)
    went = np.zeros((int(place.max()) + 1, 3))
    went[place] = move
    apart: Array = np.linalg.norm(went[edges[:, 0]] - went[edges[:, 1]], axis=1)
    return apart


def beside(distance: Array, reach: float) -> Array:
    """How much of a point goes with something that lies `distance` from it.

    All of it at nothing, none of it at `reach` and beyond, and easing in
    and out between: the ease `handed_over` uses, and the one Blender calls
    Smooth in its Vertex Weight Proximity modifier.
    """
    if reach <= 0:
        raise ValueError("a reach must have some length")
    part: Array = np.clip(np.asarray(distance, dtype=np.float64) / reach, 0.0, 1.0)
    share: Array = 1.0 - part * part * (3.0 - 2.0 * part)
    return share


def evened(rest: Array, move: Array, faces: Faces, free: npt.NDArray[np.bool_], passes: int, by: float = 0.5, places: int = 5) -> Array:
    """A move made more even: each free point's move taken part of the way to the mean of its neighbours', `passes` times.

    `by` is how far it is taken in one pass. Neighbours are the points an
    edge of `welded` joins, so points in one place at rest move as one, by
    the mean of their moves. A point that is not `free` keeps its move, and
    its neighbours are still evened against it. A place is free only where
    every point in it is.

    What is evened is the move and not the skin. Where a move is the same
    at a point and all round it nothing changes, whatever shape the skin
    has. One pass at `by` is what Blender's Smooth modifier does to a skin
    at a factor of twice `by`, and as that is the same sum for every
    point, evening a move is smoothing the moved skin and taking away the
    smoothed skin it started from.
    """
    if passes < 0 or not 0.0 <= by <= 1.0:
        raise ValueError("a move is evened a whole number of times, by a share between nothing and one")
    place, edges = welded(rest, faces, places)
    count = int(place.max()) + 1
    together = np.bincount(place, minlength=count).astype(np.float64)
    loose = np.bincount(place, weights=free.astype(np.float64), minlength=count) >= together
    went = np.zeros((count, 3))
    np.add.at(went, place, move)
    went /= together[:, None]
    joined = np.bincount(edges.ravel(), minlength=count).astype(np.float64)
    takes = by * (loose & (joined > 0))
    for _ in range(passes):
        round_about = np.zeros_like(went)
        np.add.at(round_about, edges[:, 0], went[edges[:, 1]])
        np.add.at(round_about, edges[:, 1], went[edges[:, 0]])
        went = went + takes[:, None] * (round_about / np.maximum(joined, 1.0)[:, None] - went)
    after: Array = np.where(loose[place][:, None], went[place], move)
    return after


def reached(measure: Callable[[float], float], wanted: float, halvings: int = HALVINGS) -> float:
    """The amount between nothing and one at which a falling measure comes down to `wanted`.

    Nothing where the measure is no more than that before anything is
    moved. One where it is still more with the skin on the solid: the
    bones are reached first.
    """
    if measure(0.0) <= wanted:
        return 0.0
    if measure(1.0) >= wanted:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(halvings):
        middle = (low + high) / 2
        if measure(middle) > wanted:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def settled(
    measures: Mapping[str, Callable[[Mapping[str, float]], float]],
    wanted: Mapping[str, float],
    rounds: int = 8,
    near: float = 1e-6,
) -> tuple[dict[str, float], int]:
    """An amount for each region at which its own measure comes down to what is wanted.

    A region's measure takes every region's amount, because regions share
    skin where they meet. Each is fitted in the order given with the others
    as they stand, again and again until no amount changes by more than
    `near`. Returns the amounts and how many rounds that took.
    """
    amounts = dict.fromkeys(measures, 0.0)
    for count in range(1, rounds + 1):
        most = 0.0
        for name, measure in measures.items():

            def alone(amount: float, name: str = name, measure: Callable[[Mapping[str, float]], float] = measure) -> float:
                return measure({**amounts, name: amount})

            found = reached(alone, wanted[name])
            most = max(most, abs(found - amounts[name]))
            amounts[name] = found
        if most <= near:
            return amounts, count
    raise ValueError(f"the amounts had not settled after {rounds} rounds")


def missed(found: float, wanted: float, amount: float) -> float:
    """By what share a measure misses what was wanted, where its amount was free to bring it there.

    A region left as it was because it already held less, and one taken
    all the way to its bones, were never free: they miss by nothing here.
    """
    if amount <= 0.0 and found <= wanted:
        return 0.0
    if amount >= 1.0 and found >= wanted:
        return 0.0
    return abs(found / wanted - 1)
