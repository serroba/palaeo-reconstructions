"""Bring a flank out to where the hull of its bones says its skin lies: the arithmetic.

`tools/rex_flank.py` runs this inside Blender, whose Python has NumPy and
no SciPy. The trunk is cut and its rule applied by
`refit_belly_maths.py`, which makes the by-direction studies' cuts
without SciPy and is held to them by a test. This adds the move
sideways, as that module has the move downward.

A trunk is cut into slabs across its length. In each slab the hull of
the bones and the skin are known by how far each reaches from the middle
of the hull's outline in each of a ring of directions. The third
by-direction study learned three factors from three living animals, and
the hull's reach straight to a side times the factor for the sides is
where that rule puts the skin's.

Each side of a slab is taken by itself, because an animal at rest need
not stand the same on both: a leg that is forward lies beside the flank
on one side and not on the other. Where a side's skin does not reach as
far as the rule gives, that side of the slab is made wider: every
distance across from the middle of the hull's outline, on that side, is
multiplied by one number, the reach wanted over the reach the skin has.
A reach straight to a side is a distance across, so that number brings
the widest point exactly to where it is wanted, moves nothing on the
line through the middle, and moves nothing up, down or along. The number
is taken between the slabs on either side of a point.

The skin that moves is the skin that was measured, and the moves are
evened and the numbers found again as `refit_belly_maths.fitted` does
it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from refit_belly_maths import (
    OWN,
    SLABS,
    WAYS,
    Array,
    Cut,
    Index,
    Mask,
    fade,
    hull_cut,
    laid,
    own_skin,
    predicted,
    skin_cut,
)
from refit_wrap_maths import evened

# The two directions straight to a side, as a ring of WAYS directions has them: the animal's right and its left.
RIGHT, LEFT = 0, WAYS // 2
SIDES = (RIGHT, LEFT)


def sides(ways: int = WAYS) -> tuple[int, int]:
    """Which two of a ring of directions point straight to the right and straight to the left."""
    if ways % 2:
        raise ValueError("a ring with an odd number of directions has none straight to the left")
    return 0, ways // 2


def widened(points: Array, cut: Cut, wider: Array, ramp: float, by_direction: bool = False) -> Array:
    """How each point of a region moves when its slabs are made wider about the middle of the hull's outline.

    `wider` is two numbers a slab, for the right and for the left: what
    distances across from that middle are multiplied by on each side. A
    point takes the numbers and the middle that lie between the slabs on
    either side of it, and those of the end slab beyond the middle of an
    end slab. It moves straight across, away from the middle, by its own
    distance from it times its side's number less one. A point on the
    line through the middle does not move. With `by_direction` the move
    is that times the share of the sides in the point's direction from
    the middle, as the rule blends its factors: whole straight to a
    side, half at 45 degrees and nothing straight above or below. The
    points are in the region's own axes and so are the moves.
    """
    slabs = len(wider)
    place = np.clip((points[:, 1] - cut.bounds[0]) / (cut.bounds[-1] - cut.bounds[0]) * slabs - 0.5, 0.0, slabs - 1.0)
    centres = np.arange(slabs, dtype=np.float64)
    across = points[:, 0] - np.interp(place, centres, cut.middle[:, 0])
    number = np.where(across >= 0, np.interp(place, centres, wider[:, 0]), np.interp(place, centres, wider[:, 1]))
    much = (number - 1.0) * across
    if by_direction:
        rise = points[:, 2] - np.interp(place, centres, cut.middle[:, 1])
        far = across**2 + rise**2
        much = much * np.divide(across**2, far, out=np.zeros_like(far), where=far > 0)
    moves = np.zeros_like(points)
    moves[:, 0] = much * fade(points[:, 1], cut.bounds, ramp)
    return moves


@dataclass(frozen=True)
class Fit:
    """What a fit found: the move of every point in the scene's axes, and how it went.

    `before` and `after` are the region as the skin stood and as it
    stands moved, and `guess` the reaches the factors give. `asked` says
    which sides of which slabs were made wider, a row a slab with the
    right first, `wider` by what number each, and `left` the largest of
    what is still missing or over straight to a side there, as a share
    of the guess, after each round. The moves are those of the round
    that left least.
    """

    moves: Array
    before: Cut
    after: Cut
    guess: Array
    asked: Mask
    wider: Array
    left: tuple[float, ...]


def fitted(
    points: Array,
    faces: Index,
    share: Array,
    weld: Array,
    hulls: Sequence[Array],
    hull_edges: Sequence[Index],
    head: Array,
    factors: tuple[float, float, float],
    ramp: float,
    passes: int,
    by: float = 0.5,
    rounds: int = 12,
    near: float = 0.002,
    least: float = OWN,
    count: int = SLABS,
    ways: int = WAYS,
    by_share: bool = False,
    by_direction: bool = False,
    stays: Array | None = None,
) -> Fit:
    """Make a skin's flanks as wide as three factors say they are for the hull of its bones.

    `points`, `hulls` and `head` are in the scene's axes, with Z up.
    `share` is how much of each point the body's own bones hold: a
    point they hold by `least` or more is measured and moved, and the
    rest moves only as evening carries. With `by_share` every point
    moves by its share instead, and with `by_direction` by the share of
    the sides in its direction from the middle of the hull's outline.
    `stays` is how much of each point is kept where it is, from nothing
    to all of it: a point's move is taken by what is left. Points of the skin that agree
    in `weld` lie in one place and move as one: it is the skin as the
    file keeps it at rest. `factors` are those for above, below and the
    sides. Only the sides of slabs whose skin does not reach as far
    straight to that side as the factors give are made wider. The fit
    ends when what is missing or over there is nowhere more than `near`
    of the guess, or after `rounds`, and keeps the round that left
    least.
    """
    about, axes = laid(np.vstack(hulls), head)
    pieces = [((corners - about) @ axes, edges) for corners, edges in zip(hulls, hull_edges, strict=True)]
    own = (points - about) @ axes
    everywhere = np.ones(len(own), dtype=np.bool_)
    reaches, middles, bounds = hull_cut(pieces, count, ways)
    to = list(sides(ways))
    before = Cut(reaches, skin_cut(own_skin(own, faces, share, least), middles, bounds, ways), middles, bounds)
    guess = predicted(before.hull, *factors)
    has, wanted = before.skin[:, to], guess[:, to]
    asked: Mask = has < wanted
    if not asked.any():
        raise ValueError("the skin reaches as far straight to each side as the factors give in every slab")
    trial = np.where(asked, wanted / has, 1.0)
    left: list[float] = []
    moves, after, wider = np.zeros_like(own), before, trial
    its_own = share[:, None] if by_share else (share >= least)[:, None].astype(np.float64)
    if stays is not None:
        if stays.shape != share.shape or float(stays.min()) < 0 or float(stays.max()) > 1:
            raise ValueError("what stays is a share of each point, from nothing to all of it")
        its_own = its_own * (1.0 - stays)[:, None]
    for _ in range(rounds):
        raw = widened(own, before, trial, ramp, by_direction) * its_own
        tried = evened(weld, raw, faces, everywhere, passes, by)
        now = Cut(reaches, skin_cut(own_skin(own + tried, faces, share, least), middles, bounds, ways), middles, bounds)
        off = float(np.abs(now.skin[:, to][asked] / wanted[asked] - 1.0).max())
        if not left or off < min(left):
            moves, after, wider = tried, now, trial.copy()
        left.append(off)
        if off <= near:
            break
        trial = np.where(asked, np.maximum(1.0, trial + (wanted - now.skin[:, to]) / has), 1.0)
    return Fit(moves @ axes.T, before, after, guess, asked, wider, tuple(left))


def beside(cut: Cut, ways: int = WAYS) -> Array:
    """How far a region's skin stands off the hull of its bones straight to each side: the skin's reach over the hull's, a row a slab, the right first."""
    to = list(sides(ways))
    found: Array = cut.skin[:, to] / cut.hull[:, to]
    return found
