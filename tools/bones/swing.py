"""How a lifted foot is carried from where it left the ground to where it comes down: how high, and how far out of the straight way.

Seen from above, the straight way is the line from the one place to the other.
A foot that is carried out goes round the outside of it, away from the other
foot, and one that is carried in crosses to the other foot's side. How high is
told from where the foot is while it is down. Both are told as shares of how
high the hip is, so that a small animal can be set beside a large one.

The second half finds how far out a foot has to go: it asks at a few distances
first, and then more finely between the last at which the feet met and the
first from which on they never did.

The module knows of no animal and reads no file.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .simm import Array

AHEAD, UP, RIGHT = 0, 1, 2


@dataclass(frozen=True)
class Swing:
    """One foot's way through the air, moment by moment: what share of its way ahead it has made, and how far out and how high it is, in hip heights."""

    first: int
    last: int
    # Whether the foot was seen to leave the ground and to come down again.
    whole: bool
    ahead: Array
    out: Array
    up: Array

    @property
    def aside(self) -> float:
        """How far out it is where it is farthest from its straight way, less than nothing if that is inward."""
        return float(self.out[np.abs(self.out).argmax()])

    @property
    def lift(self) -> float:
        return float(self.up.max())


def swings(foot: Array, down: NDArray[np.bool_], hip_height: float, outward: float) -> list[Swing]:
    """Every swing of one foot, from its places ahead, up and to the right and when it is down. `outward` is one for a right foot and one less than nothing for a left."""
    if not down.any():
        raise ValueError("a foot that is never down has no ground to be lifted from")
    ground = float(np.median(foot[down, UP]))
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ~down, [False]]).astype(np.int64)))
    out = []
    for begins, ends in edges.reshape(-1, 2):
        # From the last moment it is down to the first it is down again, where those were seen.
        first, last = max(int(begins) - 1, 0), min(int(ends), len(down) - 1)
        way = foot[first : last + 1]
        ahead = (way[:, AHEAD] - way[0, AHEAD]) / (way[-1, AHEAD] - way[0, AHEAD])
        straight = way[0, RIGHT] + ahead * (way[-1, RIGHT] - way[0, RIGHT])
        out.append(Swing(first, last, bool(begins > 0 and ends < len(down)), ahead, outward * (way[:, RIGHT] - straight) / hip_height, (way[:, UP] - ground) / hip_height))
    return out


def clear_from(met: Mapping[float, int | None]) -> float | None:
    """The least of the distances asked from which on the feet meet in no frame, or None. One the leg does not reach is told as None, and is not clear."""
    out = None
    for far in sorted(met, reverse=True):
        if met[far] != 0:
            break
        out = far
    return out


def between(met: Mapping[float, int | None], fine: float) -> list[float]:
    """The distances still to be asked, `fine` apart, between the least that is clear and the one asked before it."""
    least = clear_from(met)
    if least is None or least == min(met):
        return []
    before = max(far for far in met if far < least)
    return [round(before + k * fine, 6) for k in range(1, round((least - before) / fine))]


def least_out(ask: Callable[[Sequence[tuple[float, float]]], Sequence[int | None]], lifts: Sequence[float], outs: Sequence[float], fine: float) -> tuple[dict[float, dict[float, int | None]], dict[float, float | None]]:
    """In how many frames the feet meet for each lift and each distance out, and from what distance on they never do. `ask` is given all the pairs of a round at once."""
    first = [(lift, far) for lift in lifts for far in outs]
    met: dict[float, dict[float, int | None]] = {lift: {} for lift in lifts}
    for (lift, far), count in zip(first, ask(first), strict=True):
        met[lift][far] = count
    then = [(lift, far) for lift in lifts for far in between(met[lift], fine)]
    for (lift, far), count in zip(then, ask(then), strict=True):
        met[lift][far] = count
    return met, {lift: clear_from(met[lift]) for lift in lifts}
